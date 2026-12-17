"""
src/stage3_inventory_audit.py - Stage 3 Pre-Execution Inventory Audit & CI Validation
====================================================================================
Generates all 8 Stage 3 deliverables under ``outputs/runs/stage3_test_inventory/``
across all 4 primary projects without modifying models, ``FEATURE_COLS``, conformal
calibration, labels, or any previous run directory:

  1. candidate_inventory_summary.csv
  2. candidate_inventory_by_commit.csv
  3. candidate_inventory_excluded.csv
  4. candidate_inventory_unobserved.csv
  5. inventory_validation_against_ci.csv
  6. wicket_rating_config_audit.csv
  7. build_configuration_audit.csv
  8. stage3_inventory_report.md
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import os
from pathlib import Path
import sys
import time
from typing import Any, Dict, List, Optional, Set, Tuple

import numpy as np
import pandas as pd

_THIS_DIR = Path(__file__).resolve().parent
_ROOT_DIR = _THIS_DIR.parent
sys.path.insert(0, str(_THIS_DIR))
sys.path.insert(0, str(_ROOT_DIR))

from features import build_features  # noqa: E402
from simulator import CIHistorySimulator  # noqa: E402
from static_inventory import (  # noqa: E402
    COMMIT_STATUS_COMPLETE,
    COMMIT_STATUS_PARTIAL,
    COMMIT_STATUS_UNRESOLVED,
    CandidateInventoryRecord,
    STATUS_EXCLUDED_BY_BUILD_CONFIG,
    STATUS_EXCLUDED_MARKER_OR_NON_TEST,
    STATUS_OBSERVED_HISTORICAL,
    STATUS_UNOBSERVED_CANDIDATE,
    STATUS_UNRESOLVED_INVENTORY,
    STATUS_VERIFIED_CANDIDATE,
)

PROJECTS = [
    "apache@sling",
    "l0rdn1kk0n@wicket-bootstrap",
    "SonarSource@sonarqube",
    "deeplearning4j@deeplearning4j",
]

RTP_ROOT = _ROOT_DIR / "rtp-torrent"
STAGE2_2_DIR = _ROOT_DIR / "outputs" / "runs" / "stage2_2_temporal_integrity"
OUT_DIR = _ROOT_DIR / "outputs" / "runs" / "stage3_test_inventory"

WICKET_B812_SHA = "b812dc909fe6257364dabe8301c45b6d2a7b8264"
WICKET_RATING_FQCN = "de.agilecoders.wicket.extensions.markup.html.bootstrap.form.rating.RatingConfigTest"
WICKET_INTEGRATION_FQCN = "de.agilecoders.wicket.core.test.IntegrationTest"


def _compute_legacy_baseline_candidates(
    sim: CIHistorySimulator,
    commit_sha: str,
) -> Set[str]:
    """Recompute legacy Stage 0 history-window + patch-diff candidate set for comparison."""
    from simulator import _extract_test_class_from_path

    if not sim.is_commit_evaluable(commit_sha):
        return set()
    as_of_order = sim.get_commit_min_job(commit_sha)
    pos = sim._evaluable_list_pos.get(commit_sha)
    cands: Set[str] = set()
    if pos is not None:
        prior_shas = list(sim._commit_list[max(0, pos - sim.inventory_window):pos])
        p_sha = sim._parent_sha.get(commit_sha)
        if p_sha is not None and p_sha != commit_sha and p_sha not in prior_shas:
            prior_shas.append(p_sha)
        for prev_sha in prior_shas:
            tmap = sim._commit_test_min_job.get(prev_sha)
            if not tmap:
                continue
            for tname, m_ord in tmap.items():
                if m_ord < as_of_order:
                    cands.add(tname)
    for fpath in sim._patches.get(commit_sha, []):
        cls_name = _extract_test_class_from_path(fpath)
        if cls_name:
            cands.add(cls_name)
    return cands


def audit_project(project: str) -> Dict[str, Any]:
    """Run complete pre-exec static inventory + CI validation audit for one project."""
    t0 = time.time()
    print(f"\n=== Stage 3 Audit: {project} ===", flush=True)
    sim = CIHistorySimulator(RTP_ROOT, project)
    timeline = sim.get_full_timeline_commits()
    phase_map = sim.get_commit_phase_map(include_fallback_parents=False)
    print(
        f"  Loaded {len(timeline)} timeline commits "
        f"({len(sim.get_all_commits())} evaluable), warming git deltas...",
        flush=True,
    )
    sim.warm_static_inventory(timeline)
    print(f"  Git deltas warmed ({time.time() - t0:.1f}s), auditing commits...", flush=True)

    commit_rows: List[Dict[str, Any]] = []
    excluded_agg: Dict[Tuple[str, str, str, str, str, str], Dict[str, Any]] = {}
    excluded_snap_counts: Dict[Tuple[Tuple[str, str, str, str, str, str], ...], Dict[str, Any]] = {}
    unobserved_rows: List[Dict[str, Any]] = []
    build_config_sigs: Dict[Tuple[Any, ...], Dict[str, Any]] = {}

    fw_counts: Counter[str] = Counter()
    unique_modules: Set[str] = set()
    unique_fqcns: Set[str] = set()
    unique_cids: Set[str] = set()
    ever_obs_ci: Set[str] = set()

    # Totals over git_parent evaluable commits (standard evaluation population)
    s3_totals_eval = Counter()
    b0_totals_eval = Counter()
    # Totals over all timeline commits (static inventory reach)
    s3_totals_all = Counter()

    # Track Wicket special missing pairs & stratified validation metrics
    wicket_audit_rows: List[Dict[str, Any]] = []
    missed_ci_pair_rows: List[Dict[str, Any]] = []
    stratified_eval: Dict[Tuple[str, bool, str], Counter] = defaultdict(Counter)
    missing_fqcns_counter: Counter[str] = Counter()
    missing_reasons_counter: Counter[str] = Counter()

    for t_idx, sha in enumerate(timeline):
        if (t_idx + 1) % 500 == 0:
            print(f"    {project}: {t_idx + 1}/{len(timeline)} commits ({time.time() - t0:.1f}s)", flush=True)

        p_sha = sim._parent_sha.get(sha)
        p_src = sim.get_parent_source(sha)
        phase = phase_map.get(sha, "non_git_parent")
        is_eval = sim.is_commit_evaluable(sha)

        # Strictly pre-execution static + prior-history inventory
        diag = sim.get_full_inventory_diagnostics(sha)
        inc_recs = diag.included_records
        exc_recs = diag.excluded_records
        unr_recs = diag.unresolved_records
        audit = diag.build_audit
        c_status = diag.commit_inventory_status
        tree_avail = bool(diag.source_tree_available)

        n_inc = len(inc_recs)
        n_obs_hist = sum(1 for r in inc_recs if r.inventory_status == STATUS_OBSERVED_HISTORICAL)
        n_unobs_pre = sum(1 for r in inc_recs if r.inventory_status == STATUS_UNOBSERVED_CANDIDATE)
        n_exc_marker = sum(1 for r in exc_recs if r.static_status == STATUS_EXCLUDED_MARKER_OR_NON_TEST)
        n_exc_cfg = sum(1 for r in exc_recs if r.static_status == STATUS_EXCLUDED_BY_BUILD_CONFIG)
        n_unres = len(unr_recs)

        s3_totals_all["static_included_pairs"] += n_inc
        s3_totals_all["observed_historical_pairs"] += n_obs_hist
        s3_totals_all["unobserved_candidate_pairs"] += n_unobs_pre
        s3_totals_all["excluded_marker_or_non_test_pairs"] += n_exc_marker
        s3_totals_all["excluded_by_build_config_pairs"] += n_exc_cfg
        s3_totals_all["unresolved_inventory_pairs"] += n_unres

        for r in inc_recs:
            unique_modules.add(r.module)
            unique_fqcns.add(r.fqcn)
            unique_cids.add(r.candidate_id)
            fw_counts[r.test_framework] += 1

        # Aggregate excluded & unresolved diagnostics compactly once per unique static snapshot
        # plus any newly-deleted or dynamically-detected unresolved entries (e.g. external depsToScan, no_source_tree).
        static_inv = sim.get_static_inventory(sha)
        static_excl_sig = (id(static_inv.excluded_records), id(static_inv.unresolved_records)) if static_inv is not None else None
        base_unr_cids = {r.candidate_id for r in static_inv.unresolved_records} if static_inv is not None else set()
        dyn_unr_recs = [r for r in unr_recs if r.candidate_id not in base_unr_cids]
        dyn_del_recs = [r for r in exc_recs if r.exclusion_reason == "deleted_or_absent_in_commit_tree"]

        if static_excl_sig is None or static_excl_sig not in excluded_snap_counts:
            if static_excl_sig is not None:
                excluded_snap_counts[static_excl_sig] = {
                    "keep_excl": static_inv.excluded_records,
                    "keep_unres": static_inv.unresolved_records,
                    "n_commits": 0,
                    "first_t": t_idx,
                    "last_t": t_idx,
                    "first_sha": sha,
                    "last_sha": sha,
                    "samples": [],
                }
            recs_to_agg = exc_recs + unr_recs if static_excl_sig is None else dyn_del_recs + dyn_unr_recs
        else:
            recs_to_agg = dyn_del_recs + dyn_unr_recs

        if static_excl_sig is not None:
            snap = excluded_snap_counts[static_excl_sig]
            snap["n_commits"] += 1
            snap["last_t"] = t_idx
            snap["last_sha"] = sha
            if len(snap["samples"]) < 3:
                snap["samples"].append(sha[:10])

        for r in recs_to_agg:
            key = (r.module, r.fqcn, r.candidate_id, r.static_status, r.exclusion_reason, r.source_path)
            entry = excluded_agg.get(key)
            if entry is None:
                excluded_agg[key] = {
                    "project": project,
                    "module": r.module,
                    "fqcn": r.fqcn,
                    "candidate_id": r.candidate_id,
                    "test_framework": r.test_framework,
                    "static_status": r.static_status,
                    "exclusion_reason": r.exclusion_reason,
                    "uncertainty_reason": r.uncertainty_reason,
                    "source_path": r.source_path,
                    "n_commits": 1,
                    "first_timeline_idx": t_idx,
                    "last_timeline_idx": t_idx,
                    "first_commit_sha": sha,
                    "last_commit_sha": sha,
                    "sample_commit_shas": sha[:10],
                }
            else:
                entry["n_commits"] += 1
                entry["last_timeline_idx"] = t_idx
                entry["last_commit_sha"] = sha
                if entry["n_commits"] <= 3:
                    entry["sample_commit_shas"] += f";{sha[:10]}"

        # Track build configuration transitions cleanly
        cfg_sig = (
            audit.ci_command,
            audit.active_profiles,
            len(audit.active_modules),
            len(audit.inactive_modules),
            audit.n_surefire_configs,
            audit.n_failsafe_configs,
            audit.n_excluded_group_rules,
            audit.custom_test_source_modules,
            audit.custom_test_classes_modules,
            audit.uncertainty_reasons,
            audit.source_tree_available,
            audit.commit_inventory_status,
        )
        cfg_entry = build_config_sigs.get(cfg_sig)
        if cfg_entry is None:
            build_config_sigs[cfg_sig] = {
                "project": project,
                "first_commit_sha": sha,
                "last_commit_sha": sha,
                "first_timeline_idx": t_idx,
                "last_timeline_idx": t_idx,
                "n_commits": 1,
                "source_tree_available": audit.source_tree_available,
                "commit_inventory_status": audit.commit_inventory_status,
                "execution_contexts": ";".join(audit.execution_contexts),
                "ci_command": audit.ci_command,
                "active_profiles": ";".join(audit.active_profiles),
                "n_poms": audit.n_poms,
                "n_active_modules": len(audit.active_modules),
                "n_inactive_modules": len(audit.inactive_modules),
                "n_surefire_configs": audit.n_surefire_configs,
                "n_failsafe_configs": audit.n_failsafe_configs,
                "n_excluded_group_rules": audit.n_excluded_group_rules,
                "custom_test_source_modules": ";".join(audit.custom_test_source_modules),
                "custom_test_classes_modules": ";".join(audit.custom_test_classes_modules),
                "uncertainty_reasons": ";".join(audit.uncertainty_reasons),
            }
        else:
            cfg_entry["n_commits"] += 1
            cfg_entry["last_commit_sha"] = sha
            cfg_entry["last_timeline_idx"] = t_idx
            cfg_entry["n_poms"] = max(cfg_entry["n_poms"], audit.n_poms)

        # Post-inventory validation strictly AFTER pre-exec inventory is fixed
        n_ci_obs = 0
        n_b0_cands = 0
        n_b0_miss = 0
        n_s3_miss = 0
        n_s3_miss_unres = 0
        n_s3_miss_res_fn = 0
        n_s3_unobs_ci = 0
        n_l1_tot = 0
        n_l1_miss_b0 = 0
        n_l1_miss_s3 = 0
        n_l1_miss_s3_unres = 0
        n_l1_miss_s3_res_fn = 0

        if is_eval and p_src == "git_parent":
            gt = sim.reveal_ground_truth(sha, policy="confirmed_new_fail")
            obs_map = gt.test_results
            for tn in obs_map:
                ever_obs_ci.add(tn)

            s3_cand_fqcns = {r.fqcn for r in inc_recs}
            s3_cid_map = {r.fqcn: r for r in inc_recs}
            b0_cands = _compute_legacy_baseline_candidates(sim, sha)

            n_ci_obs = len(obs_map)
            n_b0_cands = len(b0_cands)

            s3_tp = sum(1 for tn in obs_map if tn in s3_cand_fqcns)
            b0_tp = sum(1 for tn in obs_map if tn in b0_cands)
            n_s3_miss = n_ci_obs - s3_tp
            n_b0_miss = n_ci_obs - b0_tp
            n_s3_unobs_ci = len(s3_cand_fqcns - set(obs_map.keys()))
            b0_unobs_ci = len(b0_cands - set(obs_map.keys()))

            st_key = (c_status, tree_avail, phase)
            st_cnt = stratified_eval[st_key]

            s3_totals_eval["n_commits"] += 1
            s3_totals_eval["observed_classes"] += n_ci_obs
            s3_totals_eval["inventory_candidates"] += len(s3_cand_fqcns)
            s3_totals_eval["true_positives"] += s3_tp
            s3_totals_eval["missing_candidates"] += n_s3_miss
            s3_totals_eval["unobserved_in_current_ci"] += n_s3_unobs_ci
            s3_totals_eval["preexec_observed_historical"] += n_obs_hist
            s3_totals_eval["preexec_unobserved_candidate"] += n_unobs_pre

            st_cnt["n_commits"] += 1
            st_cnt["observed_classes"] += n_ci_obs
            st_cnt["inventory_candidates"] += len(s3_cand_fqcns)
            st_cnt["true_positives"] += s3_tp
            st_cnt["missing_candidates"] += n_s3_miss
            st_cnt["unobserved_in_current_ci"] += n_s3_unobs_ci
            st_cnt["b0_candidates"] += len(b0_cands)
            st_cnt["b0_tp"] += b0_tp
            st_cnt["b0_missing"] += n_b0_miss

            b0_totals_eval["n_commits"] += 1
            b0_totals_eval["observed_classes"] += n_ci_obs
            b0_totals_eval["inventory_candidates"] += len(b0_cands)
            b0_totals_eval["true_positives"] += b0_tp
            b0_totals_eval["missing_candidates"] += n_b0_miss
            b0_totals_eval["unobserved_in_current_ci"] += b0_unobs_ci

            for tn, tr in obs_map.items():
                is_miss_s3 = tn not in s3_cand_fqcns
                in_exc = diag.fqcn_to_records.get(tn, [])
                diag_stat = in_exc[0].inventory_status if in_exc else (
                    STATUS_UNRESOLVED_INVENTORY if not tree_avail or c_status == COMMIT_STATUS_UNRESOLVED else "absent"
                )
                is_unres_miss = is_miss_s3 and (diag_stat == STATUS_UNRESOLVED_INVENTORY or not tree_avail or c_status == COMMIT_STATUS_UNRESOLVED)

                if tr.label == 1:
                    n_l1_tot += 1
                    s3_totals_eval["confirmed_label_1_total"] += 1
                    b0_totals_eval["confirmed_label_1_total"] += 1
                    st_cnt["confirmed_label_1_total"] += 1
                    if is_miss_s3:
                        n_l1_miss_s3 += 1
                        s3_totals_eval["confirmed_label_1_missed"] += 1
                        st_cnt["confirmed_label_1_missed"] += 1
                        if is_unres_miss:
                            n_l1_miss_s3_unres += 1
                            s3_totals_eval["confirmed_label_1_missed_unresolved"] += 1
                            st_cnt["confirmed_label_1_missed_unresolved"] += 1
                        else:
                            n_l1_miss_s3_res_fn += 1
                            s3_totals_eval["confirmed_label_1_missed_resolved"] += 1
                            st_cnt["confirmed_label_1_missed_resolved"] += 1
                    else:
                        s3_totals_eval["confirmed_label_1_captured"] += 1
                        st_cnt["confirmed_label_1_captured"] += 1
                    if tn not in b0_cands:
                        n_l1_miss_b0 += 1
                        b0_totals_eval["confirmed_label_1_missed"] += 1
                        st_cnt["b0_l1_missed"] += 1
                    else:
                        b0_totals_eval["confirmed_label_1_captured"] += 1
                        st_cnt["b0_l1_captured"] += 1

                if is_miss_s3:
                    missing_fqcns_counter[tn] += 1
                    reason = (
                        in_exc[0].exclusion_reason
                        if in_exc and in_exc[0].exclusion_reason
                        else ("no_source_tree_available" if not tree_avail else "absent_from_git_tree_or_test_source_dir")
                    )
                    missing_reasons_counter[reason] += 1
                    if is_unres_miss:
                        n_s3_miss_unres += 1
                        s3_totals_eval["missing_unresolved"] += 1
                        st_cnt["missing_unresolved"] += 1
                    else:
                        n_s3_miss_res_fn += 1
                        s3_totals_eval["missing_resolved_fn"] += 1
                        st_cnt["missing_resolved_fn"] += 1
                    missed_ci_pair_rows.append({
                        "project": project,
                        "timeline_idx": t_idx,
                        "commit_sha": sha,
                        "phase": phase,
                        "source_tree_available": tree_avail,
                        "commit_inventory_status": c_status,
                        "test_fqcn": tn,
                        "label": tr.label,
                        "label_status": tr.label_status,
                        "in_legacy_inventory": tn in b0_cands,
                        "diag_module": in_exc[0].module if in_exc else ".",
                        "diag_inventory_status": diag_stat,
                        "diag_plugin_scope": in_exc[0].plugin_scope if in_exc else "absent",
                        "diag_exclusion_reason": reason,
                        "diag_uncertainty_reason": in_exc[0].uncertainty_reason if in_exc else ";".join(audit.uncertainty_reasons),
                    })

                # Record Wicket outside-baseline audit
                if project == "l0rdn1kk0n@wicket-bootstrap" and tn not in b0_cands:
                    s3_rec = s3_cid_map.get(tn)
                    exc_rec_l = diag.fqcn_to_records.get(tn, [])
                    wicket_audit_rows.append({
                        "audit_group": "outside_legacy_inventory_pair",
                        "timeline_idx": t_idx,
                        "commit_sha": sha,
                        "test_name": tn,
                        "module": s3_rec.module if s3_rec else (exc_rec_l[0].module if exc_rec_l else "unknown"),
                        "label": tr.label,
                        "label_status": tr.label_status,
                        "actual_duration": tr.actual_duration,
                        "legacy_in_inventory": False,
                        "stage3_in_inventory": bool(s3_rec is not None),
                        "stage3_inventory_status": s3_rec.inventory_status if s3_rec else (exc_rec_l[0].inventory_status if exc_rec_l else "absent"),
                        "stage3_test_framework": s3_rec.test_framework if s3_rec else "unknown",
                        "has_prior_history": s3_rec.has_prior_history if s3_rec else False,
                        "changed_in_commit": s3_rec.changed_in_commit if s3_rec else False,
                        "exclusion_or_note": "" if s3_rec else (exc_rec_l[0].exclusion_reason if exc_rec_l else "absent"),
                    })

            # Track pre-exec unobserved_candidate pairs cleanly
            for rec in inc_recs:
                if rec.inventory_status == STATUS_UNOBSERVED_CANDIDATE:
                    tr_cur = obs_map.get(rec.fqcn)
                    obs_now = tr_cur is not None
                    if obs_now:
                        s3_totals_eval["unobs_pre_executed_now"] += 1
                    else:
                        s3_totals_eval["unobs_pre_not_executed_now"] += 1

                    keep_detail = (
                        obs_now
                        or project in ("l0rdn1kk0n@wicket-bootstrap", "deeplearning4j@deeplearning4j")
                        or len(unobserved_rows) < 6000
                    )
                    if keep_detail:
                        unobserved_rows.append({
                            "project": project,
                            "timeline_idx": t_idx,
                            "commit_sha": sha,
                            "module": rec.module,
                            "fqcn": rec.fqcn,
                            "candidate_id": rec.candidate_id,
                            "test_framework": rec.test_framework,
                            "plugin_scope": rec.plugin_scope,
                            "preexec_inventory_status": rec.inventory_status,
                            "changed_in_commit": rec.changed_in_commit,
                            "has_prior_history": rec.has_prior_history,
                            "observed_in_current_ci": obs_now,
                            "current_ci_label": tr_cur.label if tr_cur else np.nan,
                            "current_ci_label_status": tr_cur.label_status if tr_cur else "unobserved_candidate",
                            "current_ci_duration": tr_cur.actual_duration if tr_cur else np.nan,
                            "selector_history_duration_known": 0,
                            "selector_duration_median_20": np.nan,
                            "selector_last_observed_status": -1,
                        })

        commit_rows.append({
            "project": project,
            "timeline_idx": t_idx,
            "commit_sha": sha,
            "parent_sha": p_sha or "",
            "phase": phase,
            "is_evaluable": is_eval,
            "parent_source": p_src,
            "source_tree_available": tree_avail,
            "commit_inventory_status": c_status,
            "n_static_included": n_inc,
            "n_observed_historical_test": n_obs_hist,
            "n_unobserved_candidate": n_unobs_pre,
            "n_excluded_marker_or_non_test": n_exc_marker,
            "n_excluded_by_build_config": n_exc_cfg,
            "n_unresolved_inventory_status": n_unres,
            "n_ci_observed_classes": n_ci_obs,
            "n_baseline_candidates": n_b0_cands,
            "n_baseline_missing": n_b0_miss,
            "n_stage3_missing": n_s3_miss,
            "n_stage3_missing_unresolved": n_s3_miss_unres,
            "n_stage3_missing_resolved_fn": n_s3_miss_res_fn,
            "n_stage3_unobserved_in_ci": n_s3_unobs_ci,
            "n_confirmed_label_1_total": n_l1_tot,
            "n_confirmed_label_1_missed_baseline": n_l1_miss_b0,
            "n_confirmed_label_1_missed_stage3": n_l1_miss_s3,
            "n_confirmed_label_1_missed_unresolved": n_l1_miss_s3_unres,
            "n_confirmed_label_1_missed_resolved_fn": n_l1_miss_s3_res_fn,
            "active_profiles": ";".join(audit.active_profiles),
            "execution_contexts": ";".join(audit.execution_contexts),
            "uncertainty_reasons": ";".join(audit.uncertainty_reasons),
        })

    # Merge cached static excluded/unresolved snapshots into excluded_agg cleanly
    for snap in excluded_snap_counts.values():
        s_cnt = snap["n_commits"]
        if s_cnt <= 0:
            continue
        f_t, l_t = snap["first_t"], snap["last_t"]
        f_s, l_s = snap["first_sha"], snap["last_sha"]
        samps = ";".join(snap["samples"])
        for r in snap["keep_excl"] + snap["keep_unres"]:
            key = (r.module, r.fqcn, r.candidate_id, r.static_status, r.exclusion_reason, r.source_path)
            entry = excluded_agg.get(key)
            if entry is None:
                excluded_agg[key] = {
                    "project": project,
                    "module": r.module,
                    "fqcn": r.fqcn,
                    "candidate_id": r.candidate_id,
                    "test_framework": r.test_framework,
                    "static_status": r.static_status,
                    "exclusion_reason": r.exclusion_reason,
                    "uncertainty_reason": r.uncertainty_reason,
                    "source_path": r.source_path,
                    "n_commits": s_cnt,
                    "first_timeline_idx": f_t,
                    "last_timeline_idx": l_t,
                    "first_commit_sha": f_s,
                    "last_commit_sha": l_s,
                    "sample_commit_shas": samps,
                }
            else:
                entry["n_commits"] += s_cnt
                if f_t < entry["first_timeline_idx"]:
                    entry["first_timeline_idx"] = f_t
                    entry["first_commit_sha"] = f_s
                if l_t > entry["last_timeline_idx"]:
                    entry["last_timeline_idx"] = l_t
                    entry["last_commit_sha"] = l_s

    # Annotate excluded summary rows with whether the class EVER appeared in resolved CI logs
    for rec in excluded_agg.values():
        rec["ever_observed_in_resolved_ci"] = rec["fqcn"] in ever_obs_ci

    # Special Wicket b812dc90 control commit audit
    if project == "l0rdn1kk0n@wicket-bootstrap":
        diag_b812 = sim.get_full_inventory_diagnostics(WICKET_B812_SHA)
        feat_b812 = build_features(sim, WICKET_B812_SHA, allow_unresolved=True).set_index("testName")
        b812_idx = sim.get_timeline_order(WICKET_B812_SHA)

        # Control tests on b812dc90
        ctrl_fqcns = [
            WICKET_RATING_FQCN,
            WICKET_INTEGRATION_FQCN,
            "de.agilecoders.wicket.core.markup.html.bootstrap.navbar.NavbarTest",
            "de.agilecoders.wicket.core.WicketApplicationTest",
            "de.agilecoders.wicket.core.request.resource.caching.version.ChecksumResourceVersionTest",
        ]
        for fq in ctrl_fqcns:
            recs = diag_b812.fqcn_to_records.get(fq, [])
            for rec in recs:
                has_feat = fq in feat_b812.index
                f_row = feat_b812.loc[fq] if has_feat else None
                wicket_audit_rows.append({
                    "audit_group": "control_commit_b812dc90",
                    "timeline_idx": b812_idx,
                    "commit_sha": WICKET_B812_SHA,
                    "test_name": fq,
                    "module": rec.module,
                    "label": np.nan,
                    "label_status": "unobserved_candidate" if rec.included_in_inventory else rec.inventory_status,
                    "actual_duration": np.nan,
                    "legacy_in_inventory": False,
                    "stage3_in_inventory": rec.included_in_inventory,
                    "stage3_inventory_status": rec.inventory_status,
                    "stage3_test_framework": rec.test_framework,
                    "has_prior_history": rec.has_prior_history,
                    "changed_in_commit": rec.changed_in_commit,
                    "exclusion_or_note": (
                        f"run_count_total={int(f_row['run_count_total'])},dur_known={int(f_row['duration_history_known'])},last_obs={int(f_row['last_observed_status'])}"
                        if f_row is not None else rec.exclusion_reason
                    ),
                })

        # Ensure RatingConfigTest at b812dc90 is also in candidate_inventory_unobserved.csv
        r_b812 = diag_b812.fqcn_to_records[WICKET_RATING_FQCN][0]
        unobserved_rows.append({
            "project": project,
            "timeline_idx": b812_idx,
            "commit_sha": WICKET_B812_SHA,
            "module": r_b812.module,
            "fqcn": r_b812.fqcn,
            "candidate_id": r_b812.candidate_id,
            "test_framework": r_b812.test_framework,
            "plugin_scope": r_b812.plugin_scope,
            "preexec_inventory_status": r_b812.inventory_status,
            "changed_in_commit": r_b812.changed_in_commit,
            "has_prior_history": r_b812.has_prior_history,
            "observed_in_current_ci": False,  # unresolved mapping at Stage 2 -> not fabricated as ground truth!
            "current_ci_label": np.nan,
            "current_ci_label_status": "unobserved_candidate_unresolved_commit_mapping",
            "current_ci_duration": np.nan,
            "selector_history_duration_known": int(feat_b812.loc[WICKET_RATING_FQCN, "duration_history_known"]),
            "selector_duration_median_20": float(feat_b812.loc[WICKET_RATING_FQCN, "duration_median_20"]),
            "selector_last_observed_status": int(feat_b812.loc[WICKET_RATING_FQCN, "last_observed_status"]),
        })

    if sim._static_tree_store is not None and hasattr(sim._static_tree_store, "close"):
        sim._static_tree_store.close()

    print(
        f"  Finished {project} in {time.time() - t0:.1f}s | "
        f"eval_obs={s3_totals_eval['observed_classes']} | "
        f"b0_miss={b0_totals_eval['missing_candidates']} -> s3_miss={s3_totals_eval['missing_candidates']} | "
        f"b0_l1_miss={b0_totals_eval['confirmed_label_1_missed']} -> s3_l1_miss={s3_totals_eval['confirmed_label_1_missed']}",
        flush=True,
    )

    return {
        "project": project,
        "n_timeline": len(timeline),
        "n_eval_all": len(sim.get_all_commits()),
        "n_eval_gp": s3_totals_eval["n_commits"],
        "unique_modules": len(unique_modules),
        "unique_fqcns": len(unique_fqcns),
        "unique_cids": len(unique_cids),
        "fw_counts": dict(fw_counts),
        "s3_all": dict(s3_totals_all),
        "s3_eval": dict(s3_totals_eval),
        "b0_eval": dict(b0_totals_eval),
        "stratified_eval": [
            {
                "project": project,
                "commit_inventory_status": k[0],
                "source_tree_available": k[1],
                "phase": k[2],
                **dict(v),
            }
            for k, v in sorted(stratified_eval.items())
        ],
        "commit_rows": commit_rows,
        "excluded_rows": list(excluded_agg.values()),
        "unobserved_rows": unobserved_rows,
        "build_cfg_rows": list(build_config_sigs.values()),
        "wicket_audit_rows": wicket_audit_rows,
        "missed_ci_pair_rows": missed_ci_pair_rows,
        "missing_top_fqcns": missing_fqcns_counter.most_common(15),
        "missing_top_reasons": missing_reasons_counter.most_common(10),
    }


def _safe_div(num: float, den: float) -> float:
    return float(num / den) if den > 0 else 0.0


def main(out_dir: Optional[Path] = None) -> None:
    t_start = time.time()
    target_out = out_dir if out_dir is not None else OUT_DIR
    target_out.mkdir(parents=True, exist_ok=True)

    results = [audit_project(p) for p in PROJECTS]

    # 1. candidate_inventory_summary.csv
    summary_rows: List[Dict[str, Any]] = []
    tot_all = Counter()
    tot_s3_ev = Counter()
    tot_b0_ev = Counter()
    for res in results:
        s3a = res["s3_all"]
        s3e = res["s3_eval"]
        b0e = res["b0_eval"]
        for k, v in s3a.items():
            tot_all[k] += v
        for k, v in s3e.items():
            tot_s3_ev[k] += v
        for k, v in b0e.items():
            tot_b0_ev[k] += v

        summary_rows.append({
            "project": res["project"],
            "n_timeline_commits": res["n_timeline"],
            "n_evaluable_commits": res["n_eval_all"],
            "n_git_parent_evaluable_commits": res["n_eval_gp"],
            "unique_modules_included": res["unique_modules"],
            "unique_fqcns_included": res["unique_fqcns"],
            "unique_candidate_ids_included": res["unique_cids"],
            "unique_excluded_entries": sum(1 for r in res["excluded_rows"] if r["static_status"] != STATUS_UNRESOLVED_INVENTORY),
            "unique_unresolved_entries": sum(1 for r in res["excluded_rows"] if r["static_status"] == STATUS_UNRESOLVED_INVENTORY),
            "timeline_included_pairs": s3a.get("static_included_pairs", 0),
            "timeline_observed_historical_pairs": s3a.get("observed_historical_pairs", 0),
            "timeline_unobserved_candidate_pairs": s3a.get("unobserved_candidate_pairs", 0),
            "timeline_excluded_marker_pairs": s3a.get("excluded_marker_or_non_test_pairs", 0),
            "timeline_excluded_build_cfg_pairs": s3a.get("excluded_by_build_config_pairs", 0),
            "timeline_unresolved_pairs": s3a.get("unresolved_inventory_pairs", 0),
            "eval_observed_ci_pairs": s3e.get("observed_classes", 0),
            "baseline_candidate_pairs": b0e.get("inventory_candidates", 0),
            "baseline_missing_pairs": b0e.get("missing_candidates", 0),
            "baseline_coverage": round(_safe_div(b0e.get("true_positives", 0), b0e.get("observed_classes", 0)), 6),
            "baseline_missing_label1_pairs": b0e.get("confirmed_label_1_missed", 0),
            "stage3_candidate_pairs": s3e.get("inventory_candidates", 0),
            "stage3_missing_pairs": s3e.get("missing_candidates", 0),
            "stage3_coverage": round(_safe_div(s3e.get("true_positives", 0), s3e.get("observed_classes", 0)), 6),
            "stage3_missing_label1_pairs": s3e.get("confirmed_label_1_missed", 0),
            "frameworks_breakdown": str(res["fw_counts"]),
        })

    summary_rows.append({
        "project": "ALL_4_PROJECTS",
        "n_timeline_commits": sum(r["n_timeline"] for r in results),
        "n_evaluable_commits": sum(r["n_eval_all"] for r in results),
        "n_git_parent_evaluable_commits": sum(r["n_eval_gp"] for r in results),
        "unique_modules_included": sum(r["unique_modules"] for r in results),
        "unique_fqcns_included": sum(r["unique_fqcns"] for r in results),
        "unique_candidate_ids_included": sum(r["unique_cids"] for r in results),
        "unique_excluded_entries": sum(sum(1 for x in r["excluded_rows"] if x["static_status"] != STATUS_UNRESOLVED_INVENTORY) for r in results),
        "unique_unresolved_entries": sum(sum(1 for x in r["excluded_rows"] if x["static_status"] == STATUS_UNRESOLVED_INVENTORY) for r in results),
        "timeline_included_pairs": tot_all["static_included_pairs"],
        "timeline_observed_historical_pairs": tot_all["observed_historical_pairs"],
        "timeline_unobserved_candidate_pairs": tot_all["unobserved_candidate_pairs"],
        "timeline_excluded_marker_pairs": tot_all["excluded_marker_or_non_test_pairs"],
        "timeline_excluded_build_cfg_pairs": tot_all["excluded_by_build_config_pairs"],
        "timeline_unresolved_pairs": tot_all["unresolved_inventory_pairs"],
        "eval_observed_ci_pairs": tot_s3_ev["observed_classes"],
        "baseline_candidate_pairs": tot_b0_ev["inventory_candidates"],
        "baseline_missing_pairs": tot_b0_ev["missing_candidates"],
        "baseline_coverage": round(_safe_div(tot_b0_ev["true_positives"], tot_b0_ev["observed_classes"]), 6),
        "baseline_missing_label1_pairs": tot_b0_ev["confirmed_label_1_missed"],
        "stage3_candidate_pairs": tot_s3_ev["inventory_candidates"],
        "stage3_missing_pairs": tot_s3_ev["missing_candidates"],
        "stage3_coverage": round(_safe_div(tot_s3_ev["true_positives"], tot_s3_ev["observed_classes"]), 6),
        "stage3_missing_label1_pairs": tot_s3_ev["confirmed_label_1_missed"],
        "frameworks_breakdown": "ALL",
    })
    df_sum = pd.DataFrame(summary_rows)
    df_sum.to_csv(target_out / "candidate_inventory_summary.csv", index=False)

    # 2. candidate_inventory_by_commit.csv
    all_commit_rows = [row for r in results for row in r["commit_rows"]]
    pd.DataFrame(all_commit_rows).to_csv(target_out / "candidate_inventory_by_commit.csv", index=False)

    # 3. candidate_inventory_excluded.csv
    all_excl_rows = [row for r in results for row in r["excluded_rows"]]
    pd.DataFrame(all_excl_rows).to_csv(target_out / "candidate_inventory_excluded.csv", index=False)

    # 4. candidate_inventory_unobserved.csv
    all_unobs_rows = [row for r in results for row in r["unobserved_rows"]]
    pd.DataFrame(all_unobs_rows).to_csv(target_out / "candidate_inventory_unobserved.csv", index=False)

    # 5. inventory_validation_against_ci.csv
    val_rows: List[Dict[str, Any]] = []
    for res in results:
        for method_name, stats in (
            ("baseline_history_window10", res["b0_eval"]),
            ("stage3_static_git_pom", res["s3_eval"]),
        ):
            obs = stats.get("observed_classes", 0)
            inv_c = stats.get("inventory_candidates", 0)
            tp = stats.get("true_positives", 0)
            fn = stats.get("missing_candidates", 0)
            fp = stats.get("unobserved_in_current_ci", 0)
            prec = _safe_div(tp, inv_c)
            rec = _safe_div(tp, obs)
            l1_tot = stats.get("confirmed_label_1_total", 0)
            l1_cap = stats.get("confirmed_label_1_captured", 0)
            l1_miss = stats.get("confirmed_label_1_missed", 0)
            val_rows.append({
                "project": res["project"],
                "inventory_method": method_name,
                "n_eval_git_parent_commits": stats.get("n_commits", 0),
                "observed_classes": obs,
                "inventory_candidates": inv_c,
                "true_positives_in_ci_and_inv": tp,
                "missing_candidates_false_negatives": fn,
                "missing_unresolved_candidates": stats.get("missing_unresolved", 0) if method_name == "stage3_static_git_pom" else 0,
                "missing_resolved_false_negatives": stats.get("missing_resolved_fn", 0) if method_name == "stage3_static_git_pom" else fn,
                "unobserved_candidates_in_current_ci": fp,
                "precision": round(prec, 6),
                "recall": round(rec, 6),
                "candidate_coverage": round(rec, 6),
                "confirmed_regressions_total": l1_tot,
                "detected_and_captured_regressions": l1_cap,
                "not_detected_regressions_outside_inventory": l1_miss,
                "not_detected_regressions_unresolved": stats.get("confirmed_label_1_missed_unresolved", 0) if method_name == "stage3_static_git_pom" else 0,
                "not_detected_regressions_resolved_fn": stats.get("confirmed_label_1_missed_resolved", 0) if method_name == "stage3_static_git_pom" else l1_miss,
                "regression_candidate_coverage": round(_safe_div(l1_cap, l1_tot), 6),
                "preexec_unobserved_executed_in_ci": stats.get("unobs_pre_executed_now", 0) if method_name == "stage3_static_git_pom" else np.nan,
                "preexec_unobserved_not_executed_in_ci": stats.get("unobs_pre_not_executed_now", 0) if method_name == "stage3_static_git_pom" else np.nan,
                "notes": (
                    "Stage 3 static inventory covers pre-execution tree across inactive/fail-fast modules; "
                    f"top missing reasons: {res['missing_top_reasons'][:3]}"
                    if method_name == "stage3_static_git_pom"
                    else "Legacy 10-commit rolling history window + current patch diff"
                ),
            })
    df_val = pd.DataFrame(val_rows)
    df_val.to_csv(target_out / "inventory_validation_against_ci.csv", index=False)

    # Extra Stage 3.2 helper outputs: stratified_validation.csv + missed_ci_pairs.csv
    all_strat_rows = [row for r in results for row in r["stratified_eval"]]
    pd.DataFrame(all_strat_rows).to_csv(target_out / "stratified_validation.csv", index=False)
    all_missed_rows = [row for r in results for row in r["missed_ci_pair_rows"]]
    pd.DataFrame(all_missed_rows).to_csv(target_out / "missed_ci_pairs.csv", index=False)

    # 6. wicket_rating_config_audit.csv
    wicket_res = next(r for r in results if r["project"] == "l0rdn1kk0n@wicket-bootstrap")
    df_wa = pd.DataFrame(wicket_res["wicket_audit_rows"])
    df_wa.to_csv(target_out / "wicket_rating_config_audit.csv", index=False)

    # 7. build_configuration_audit.csv
    all_cfg_rows = [row for r in results for row in r["build_cfg_rows"]]
    pd.DataFrame(all_cfg_rows).to_csv(target_out / "build_configuration_audit.csv", index=False)

    # 8. stage3_inventory_report.md
    lines: List[str] = [
        "# Stage 3 Report: Commit-Level Static Git-Tree & Maven Build Candidate Inventory",
        "",
        f"Generated by `src/stage3_inventory_audit.py` in {time.time() - t_start:.1f}s without modifying classifiers, `FEATURE_COLS`, conformal thresholds, `alpha`, `CMR`, flaky rules, or prior run outputs.",
        "",
        "## 1. Per-Project Static & History-Aware Candidate Inventory Summary",
        "",
        "| Project | Timeline Commits | Git-Parent Eval | Unique Modules | Unique Candidate IDs | Observed Hist Pairs | Unobserved Cand Pairs | Excluded Marker Pairs | Excluded BuildCfg Pairs | Unresolved Pairs |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for r in summary_rows:
        lines.append(
            f"| {r['project']} | {r['n_timeline_commits']} | {r['n_git_parent_evaluable_commits']} | "
            f"{r['unique_modules_included']} | {r['unique_candidate_ids_included']} | "
            f"{r['timeline_observed_historical_pairs']} | {r['timeline_unobserved_candidate_pairs']} | "
            f"{r['timeline_excluded_marker_pairs']} | {r['timeline_excluded_build_cfg_pairs']} | {r['timeline_unresolved_pairs']} |"
        )

    lines.extend([
        "",
        "## 2. Historical CI Validation (Baseline History-Window vs Stage 3 Git+POM Static Inventory)",
        "",
        "| Project | Method | Observed CI Pairs | Inventory Candidates | Missing (`FN`) | Unobserved in Current CI | Precision | Recall / Coverage | Confirmed Regressions (`label=1`) Captured / Total |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ])
    for vr in val_rows:
        lines.append(
            f"| {vr['project']} | {vr['inventory_method']} | {vr['observed_classes']} | {vr['inventory_candidates']} | "
            f"{vr['missing_candidates_false_negatives']} | {vr['unobserved_candidates_in_current_ci']} | "
            f"{vr['precision']:.4f} | {vr['recall']:.4f} | {vr['detected_and_captured_regressions']} / {vr['confirmed_regressions_total']} |"
        )

    lines.extend([
        "",
        "## 3. Wicket Bootstrap Control Cases (`RatingConfigTest` & `IntegrationTest` & Outside-Inventory Pairs)",
        "",
    ])
    w_ctrl = df_wa[df_wa["audit_group"] == "control_commit_b812dc90"]
    w_miss = df_wa[df_wa["audit_group"] == "outside_legacy_inventory_pair"]
    n_w_miss = len(w_miss)
    n_w_fixed = int(w_miss["stage3_in_inventory"].sum()) if n_w_miss > 0 else 0
    lines.append(f"- Legacy outside-inventory CI pairs in Stage 2/2.2 evaluable Wicket: **{n_w_miss}** -> recovered by Stage 3 static inventory: **{n_w_fixed} / {n_w_miss}** ({100.0 * n_w_fixed / max(1, n_w_miss):.2f}%).")
    for _, cw in w_ctrl.iterrows():
        lines.append(
            f"- `b812dc90` `{cw['test_name'].split('.')[-1]}` (module=`{cw['module']}`): "
            f"`included={cw['stage3_in_inventory']}`, `status={cw['stage3_inventory_status']}`, `changed={cw['changed_in_commit']}`, `note={cw['exclusion_or_note']}`."
        )

    lines.extend([
        "",
        "## 4. Residual Missing Candidates & Build Uncertainty Disclosure",
        "",
    ])
    for res in results:
        lines.append(f"### {res['project']}")
        lines.append(f"- Frameworks across active inventory: `{res['fw_counts']}`.")
        lines.append(f"- Top remaining CI-observed / static-missed reasons: `{res['missing_top_reasons'][:5]}`.")
        if res["missing_top_fqcns"]:
            lines.append(f"- Sample remaining outside-inventory CI names: `{res['missing_top_fqcns'][:5]}`.")
        uncs = sorted({u for row in res["build_cfg_rows"] for u in row["uncertainty_reasons"].split(";") if u})
        if uncs:
            lines.append(f"- Explicit CI build configuration uncertainties recorded: `{uncs}`.")
        lines.append("")

    (target_out / "stage3_inventory_report.md").write_text("\n".join(lines), encoding="utf-8")
    print(f"\nSaved all Stage 3 audit outputs to {target_out} in {time.time() - t_start:.1f}s!", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Stage 3 pre-execution static inventory audit")
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=OUT_DIR,
        help="Target output directory (default: outputs/runs/stage3_test_inventory)",
    )
    args = parser.parse_args()
    main(out_dir=args.out_dir)

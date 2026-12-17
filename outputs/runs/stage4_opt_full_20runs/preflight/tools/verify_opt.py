from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
import subprocess
import sys
from typing import Any, Dict, List

import numpy as np
import pandas as pd

ROOT = Path(r"C:\Users\Bogdan\Desktop\ВУЗ\data maga\Code_opt")
import os
RUN_DIR = Path(os.environ.get("STAGE4_RUN_DIR", str(ROOT / "outputs" / "runs" / "stage4_opt_full_20runs")))
OUT_DIR = RUN_DIR / "final"
PRE_DIR = RUN_DIR / "preflight"
CKPT_DIR = RUN_DIR / "checkpoints"

sys.path.insert(0, str(ROOT / "src"))
from run_experiment import BEST_PROJECTS


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _size_only_eq(actual, expected):
    if set(actual) != set(expected): return False
    for k, e in expected.items():
        a = actual[k]
        if e["sha256"] == "SIZE_ONLY":
            if a["size"] != e["size"]: return False
        elif a != e: return False
    return True


def check(checks: List[Dict[str, Any]], cid: str, ok: bool, detail: str) -> None:
    checks.append({"check_id": cid, "passed": bool(ok), "detail": detail})


def main() -> None:
    checks: List[Dict[str, Any]] = []
    n_done = {p: sorted(int(f.name.split("_")[1]) for f in (CKPT_DIR / p.replace("@", "__")).glob("seed_*_done.flag")) for p in BEST_PROJECTS}
    total_done = sum(len(v_) for v_ in n_done.values())
    check(checks, "V0_all_20_checkpoints_present", total_done == 20, f"completed={total_done}/20 missing={20 - total_done}; per_project={n_done}")
    if total_done != 20 or not (OUT_DIR / "results_raw.csv").exists():
        report = {"all_passed": False, "n_checks": len(checks), "n_passed": 0, "checks": checks, "note": "incomplete run: aggregate checks not executed"}
        OUT_DIR.mkdir(parents=True, exist_ok=True)
        (OUT_DIR / "post_execution_audit.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(json.dumps(report, indent=2)); raise SystemExit(1)

    raw_df = pd.read_csv(OUT_DIR / "results_raw.csv")
    table_df = pd.read_csv(OUT_DIR / "results_table.csv")
    roll_df = pd.read_csv(OUT_DIR / "results_rolling.csv")
    roll_pool_df = pd.read_csv(OUT_DIR / "results_rolling_pooled.csv")
    sav_df = pd.read_csv(OUT_DIR / "savings_summary.csv")
    phase_df = pd.read_csv(OUT_DIR / "phase_commit_applicability_summary.csv")
    ord_df = pd.read_csv(OUT_DIR / "ordering_strategies_comparison.csv")
    bins_df = pd.read_csv(OUT_DIR / "reliability_bins.csv")

    # 1. Completed projects & seeds count
    expected_seeds = {0, 1, 2, 3, 4}
    seeds_ok = True
    seed_detail = []
    for p in BEST_PROJECTS:
        s_raw = set(raw_df.loc[raw_df["project"] == p, "seed"].unique().tolist())
        s_roll = set(roll_df.loc[roll_df["project"] == p, "seed"].unique().tolist())
        if s_raw != expected_seeds or s_roll != expected_seeds:
            seeds_ok = False
        seed_detail.append(f"{p}:raw={sorted(s_raw)},roll={sorted(s_roll)}")
    check(
        checks,
        "V1_completed_seeds",
        seeds_ok and len(raw_df) == 1280 and len(roll_df) == 480,
        f"raw_rows={len(raw_df)}, roll_rows={len(roll_df)}; " + "; ".join(seed_detail),
    )

    # 2. Phase commit counts identity
    p_sum_ok = bool(
        ((phase_df["n_applicable_commits"] + phase_df["n_inapplicable_commits"]) == phase_df["n_total_commits"]).all()
        and (
            (
                phase_df["n_resolved_full_commits"]
                + phase_df["n_resolved_partial_commits"]
                + phase_df["n_unresolved_commits"]
                + phase_df["n_missing_tree_commits"]
            )
            == phase_df["n_total_commits"]
        ).all()
    )
    check(checks, "V2_phase_commit_identities", p_sum_ok, f"phase_rows={len(phase_df)}")

    # 3. Zero duplicates
    dup_raw = int(raw_df.duplicated(subset=["project", "seed", "alpha", "method"]).sum())
    dup_roll = int(roll_df.duplicated(subset=["project", "seed", "window", "alpha", "method"]).sum())
    check(checks, "V3_zero_duplicates", dup_raw == 0 and dup_roll == 0, f"dup_raw={dup_raw}, dup_roll={dup_roll}")

    # 4. Zero NaN-to-zero coercions on unavailable thresholds & unknown durations
    global_methods = ["global_conformal", "global_conformal_cost_aware", "global_conformal_qtf"]
    residual_methods = ["residual_risk", "residual_risk_cost_aware"]
    conformal_methods = set(global_methods + residual_methods)
    sub_conf_raw = raw_df[
        raw_df["method"].isin(conformal_methods)
        | (raw_df["selection_status"] == "unavailable_threshold")
    ]
    unav_raw = sub_conf_raw[~sub_conf_raw["threshold_available"].fillna(False).astype(bool)]
    raw_unav_ok = True
    if len(unav_raw) > 0:
        raw_unav_ok = bool(
            unav_raw["cmr"].isna().all()
            and unav_raw["pct_duration_saved"].isna().all()
            and unav_raw["exact_budget_saving"].isna().all()
            and unav_raw["cmr_clopper_pearson_one_sided_upper_95"].isna().all()
            and (unav_raw["n_selected"] == 0).all()
            and (~unav_raw["fallback_executed"].fillna(False).astype(bool)).all()
            and (unav_raw["selection_status"] == "unavailable_threshold").all()
        )
    unav_roll = roll_df[~roll_df["threshold_available"].fillna(False).astype(bool)]
    roll_unav_ok = True
    if len(unav_roll) > 0:
        roll_unav_ok = bool(
            unav_roll["cmr"].isna().all()
            and unav_roll["cmr_worst_case_full_ci"].isna().all()
            and unav_roll["exact_budget_saving"].isna().all()
            and unav_roll["cmr_clopper_pearson_one_sided_upper_95"].isna().all()
            and (~unav_roll["fallback_executed"].fillna(False).astype(bool)).all()
            and (unav_roll["selection_status"] == "unavailable_threshold").all()
        )
    # Duration coverage < 1 must block exact_budget_saving
    dur_partial = raw_df[pd.to_numeric(raw_df["duration_coverage"], errors="coerce") < (1.0 - 1e-12)]
    exact_guard_ok = bool(dur_partial["exact_budget_saving"].isna().all()) if len(dur_partial) > 0 else True
    # Aggregate table must not synthesize CI when cmr_mean is NaN
    tab_nan = table_df[table_df["cmr_mean"].isna()]
    tab_nan_ok = bool(
        tab_nan["worst_seed_upper_95"].isna().all()
        and tab_nan["worst_seed_clopper_pearson_one_sided_upper_95"].isna().all()
    ) if len(tab_nan) > 0 else True
    check(
        checks,
        "V4_no_nan_to_zero_coercion",
        raw_unav_ok and roll_unav_ok and exact_guard_ok and tab_nan_ok,
        f"unav_raw={len(unav_raw)} (ok={raw_unav_ok}), unav_roll={len(unav_roll)} (ok={roll_unav_ok}), "
        f"dur_partial={len(dur_partial)} (exact_nan={exact_guard_ok}), tab_nan_ok={tab_nan_ok}",
    )

    # 5. Threshold availability formula & finiteness consistency
    # When threshold_available == True in holdout/rolling: global must have finite lambda, residual must have finite tau
    av_g = raw_df[raw_df["method"].isin(global_methods) & raw_df["threshold_available"].fillna(False).astype(bool)]
    av_r = raw_df[raw_df["method"].isin(residual_methods) & raw_df["threshold_available"].fillna(False).astype(bool)]
    thresh_ok = bool(av_g["lambda"].notna().all() and av_r["tau"].notna().all())
    if len(unav_raw) > 0:
        ug = unav_raw[unav_raw["method"].isin(global_methods)]
        ur = unav_raw[unav_raw["method"].isin(residual_methods)]
        thresh_ok = thresh_ok and bool(ug["lambda"].isna().all() and ur["tau"].isna().all())
    check(checks, "V5_threshold_availability_finiteness", thresh_ok, f"av_g={len(av_g)}, av_r={len(av_r)}, unav_raw={len(unav_raw)}")

    # 6. CMR denominator & worst-case bounds
    ev_raw = raw_df[raw_df["cmr"].notna() & (raw_df["n_defective_commits"] > 0)].copy()
    cmr_calc = ev_raw["n_missed_defective_commits"] / ev_raw["n_defective_commits"]
    cmr_match = bool(np.allclose(ev_raw["cmr"].values, cmr_calc.values, atol=1e-12))
    wc_valid = ev_raw[ev_raw["cmr_worst_case_full_ci"].notna()]
    wc_ge_ok = bool((wc_valid["cmr_worst_case_full_ci"] + 1e-12 >= wc_valid["cmr"]).all()) if len(wc_valid) > 0 else True
    check(checks, "V6_cmr_denominators_and_worstcase", cmr_match and wc_ge_ok, f"checked={len(ev_raw)}, cmr_match={cmr_match}, wc_ge_ok={wc_ge_ok}")

    # 7. Ordering consistency on identical selected sets
    ord_pairs = ord_df[ord_df["selected_set_group"].isin(["global_conformal_set", "residual_risk_set"])]
    ord_ok = bool(ord_pairs["identical_selected_set_verified"].all()) if len(ord_pairs) > 0 else False
    check(checks, "V7_ordering_identical_sets", ord_ok, f"checked_groups={len(ord_pairs)}")

    # 8. Zero guarantee-scope mixing in savings_summary.csv
    mixed_sav = sav_df[sav_df["guarantee_scope"] == "mixed"]
    scope_mix_ok = True
    if len(mixed_sav) > 0:
        scope_mix_ok = bool(
            mixed_sav["cmr"].isna().all()
            and (mixed_sav["cmr_aggregation_scope"] == "refused_incompatible_guarantee_scopes").all()
        )
    check(checks, "V8_no_guarantee_scope_mixing", scope_mix_ok, f"mixed_rows={len(mixed_sav)}")

    # 9. Immutability of src/, tests/, git diff, and all 13 historical outputs/runs/
    pre_manifest = json.loads((PRE_DIR / "preflight_manifest.json").read_text(encoding="utf-8"))
    hist_snap = json.loads((PRE_DIR / "historical_outputs_snapshot.json").read_text(encoding="utf-8"))
    src_hashes_ok = True
    src_bad = []
    for rel, expected_h in pre_manifest["source_file_sha256"].items():
        actual_h = sha256_file(ROOT / rel)
        if actual_h != expected_h:
            src_hashes_ok = False
            src_bad.append(rel)

    diff_bytes = subprocess.check_output(["git", "diff", "HEAD"], cwd=str(ROOT))
    diff_sha = hashlib.sha256(diff_bytes).hexdigest()
    diff_ok = (diff_sha == pre_manifest["diff_head_sha256"])
    diff_check_rc = subprocess.run(["git", "diff", "--check"], cwd=str(ROOT)).returncode

    hist_ok = True
    hist_bad = []
    for dname, expected_files in hist_snap.items():
        dpath = ROOT / "outputs" / "runs" / dname
        if not dpath.exists():
            hist_ok = False
            hist_bad.append(f"missing_dir:{dname}")
            continue
        actual_files = {
            f.relative_to(dpath).as_posix(): {"size": f.stat().st_size, "sha256": (sha256_file(f) if f.stat().st_size < 500_000_000 else "SIZE_ONLY")}
            for f in sorted(p for p in dpath.rglob("*") if p.is_file())
        }
        if not _size_only_eq(actual_files, expected_files):
            hist_ok = False
            hist_bad.append(f"changed:{dname}")

    check(
        checks,
        "V9_immutability_and_git_clean",
        src_hashes_ok and diff_ok and (diff_check_rc == 0) and hist_ok,
        f"src_hashes_ok={src_hashes_ok} bad={src_bad}; diff_ok={diff_ok}; diff_check_rc={diff_check_rc}; hist_ok={hist_ok} bad={hist_bad}",
    )

    # 10. full_ci_guarantee_claimed must only be True for guarantee_type == conformal_marginal_guarantee
    cl = raw_df[raw_df["full_ci_guarantee_claimed"].fillna(False).astype(bool)]
    bad_claims = cl[cl["guarantee_type"] != "conformal_marginal_guarantee"]
    check(checks, "V10_claim_paired_with_conformal_guarantee_type", len(bad_claims) == 0,
          f"claimed_rows={len(cl)}, claimed_but_not_conformal_marginal={len(bad_claims)} methods={sorted(bad_claims['method'].unique().tolist())}")
    # 11. no Code/ contamination: all checkpoint metas must point to Code_opt
    import glob
    contam = []
    for mp in glob.glob(str(CKPT_DIR / "*" / "seed_*_meta.json")):
        m = json.loads(Path(mp).read_text(encoding="utf-8"))
        if "Code_opt" not in str(m.get("code_root", "Code_opt")) or str(m.get("code_root", "")).rstrip("\\").endswith("\\Code"):
            contam.append(mp)
    check(checks, "V11_no_original_Code_mixing", not contam, f"contaminated={contam}")

    all_passed = all(c["passed"] for c in checks)
    report = {
        "all_passed": all_passed,
        "n_checks": len(checks),
        "n_passed": sum(1 for c in checks if c["passed"]),
        "checks": checks,
    }
    (OUT_DIR / "post_execution_audit.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    if not all_passed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()

from __future__ import annotations

import json
from pathlib import Path
import pickle
import sys
from typing import Any, Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(r"C:\Users\Bogdan\Desktop\ВУЗ\data maga\Code_opt")
import os
RUN_DIR = Path(os.environ.get("STAGE4_RUN_DIR", str(ROOT / "outputs" / "runs" / "stage4_opt_full_20runs")))
OUT_DIR = RUN_DIR / "final"
CKPT_DIR = RUN_DIR / "checkpoints"
sys.path.insert(0, str(Path(__file__).parent))
from runner_opt import CACHE_DIRS  # read-only input caches
FIG_DIR = OUT_DIR / "figures"
BASE_RUN_DIR = ROOT / "outputs" / "runs" / "2026-12-04_17-59_all4_seeds5"  # absent in Code_opt working tree; comparison skipped if missing
RUN_ID = "stage4_full_experiment"

sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))

from conformal import get_commit_applicability_map
from models import chrono_split_4, rolling_time_splits
from simulator import CIHistorySimulator
from static_inventory import (
    SCOPE_CONDITIONAL_STATIC,
    SCOPE_FULL_CI,
    SCOPE_INAPPLICABLE_MISSING_TREE,
    SCOPE_INAPPLICABLE_UNRESOLVED,
)
from run_experiment import (
    BEST_PROJECTS,
    CONF_CALIB_FRAC,
    PROB_CALIB_FRAC,
    TRAIN_FRAC,
    _apply_phase_label_cutoffs,
    aggregate_results,
    aggregate_rolling_per_seed,
    aggregate_rolling_results,
    build_calibration_summary,
    build_savings_summary,
    make_figures,
    make_reliability_diagram_multi,
    make_rolling_figure,
    write_run_manifest,
)

SEEDS = [0, 1, 2, 3, 4]
POLICY = "confirmed_new_fail"
INCLUDE_FALLBACK_PARENTS = False
CALIBRATION_METHOD = "auto"
ROLLING_SPLITS = 3
STRICT_MIN_DEFECTIVE = 0


def project_slug(project: str) -> str:
    return project.replace("@", "__").replace("/", "_")


def safe_mean_std(series: pd.Series) -> tuple[float, float, int]:
    vals = pd.to_numeric(series, errors="coerce").dropna().values
    if len(vals) == 0:
        return float("nan"), float("nan"), 0
    return float(np.mean(vals)), float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0, int(len(vals))


def compute_reliability_bins(
    y_true: np.ndarray,
    probs: np.ndarray,
    n_bins: int = 10,
) -> tuple[List[Dict[str, Any]], float]:
    y = np.asarray(y_true, dtype=float)
    p = np.asarray(probs, dtype=float)
    valid = np.isfinite(y) & np.isfinite(p)
    y = y[valid]
    p = np.clip(p[valid], 0.0, 1.0)
    n_tot = len(y)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    rows: List[Dict[str, Any]] = []
    ece = 0.0
    for b in range(n_bins):
        lo, hi = float(edges[b]), float(edges[b + 1])
        if b < n_bins - 1:
            mask = (p >= lo) & (p < hi)
        else:
            mask = (p >= lo) & (p <= hi)
        n_obs = int(mask.sum())
        if n_obs > 0:
            n_pos = int(y[mask].sum())
            frac_pos = float(y[mask].mean())
            mean_pred = float(p[mask].mean())
            gap = abs(frac_pos - mean_pred)
            ece_contrib = float((n_obs / n_tot) * gap) if n_tot > 0 else 0.0
            ece += ece_contrib
        else:
            n_pos = 0
            frac_pos = float("nan")
            mean_pred = float("nan")
            gap = float("nan")
            ece_contrib = 0.0
        rows.append(
            {
                "bin_idx": b,
                "bin_low": round(lo, 4),
                "bin_high": round(hi, 4),
                "n_obs": n_obs,
                "n_pos": n_pos,
                "frac_pos": frac_pos,
                "mean_pred": mean_pred,
                "abs_gap": gap,
                "ece_contrib": ece_contrib,
            }
        )
    return rows, float(ece)


def plot_reliability_with_counts(bins_df: pd.DataFrame, rel_summary_df: pd.DataFrame, fig_dir: Path) -> None:
    fig_dir.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(2, 2, figsize=(13, 10))
    axes_flat = axes.flatten()
    for ax, project in zip(axes_flat, BEST_PROJECTS):
        sub_sel = bins_df[
            (bins_df["project"] == project)
            & (bins_df["pool_mode"] == "pooled_seeds_0_4")
            & (bins_df["calibrator_key"] == "selected")
            & (bins_df["n_obs"] > 0)
        ].sort_values("bin_idx")
        sub_iso = bins_df[
            (bins_df["project"] == project)
            & (bins_df["pool_mode"] == "pooled_seeds_0_4")
            & (bins_df["calibrator_key"] == "isotonic")
            & (bins_df["n_obs"] > 0)
        ].sort_values("bin_idx")
        sub_sig = bins_df[
            (bins_df["project"] == project)
            & (bins_df["pool_mode"] == "pooled_seeds_0_4")
            & (bins_df["calibrator_key"] == "sigmoid")
            & (bins_df["n_obs"] > 0)
        ].sort_values("bin_idx")

        ax.plot([0, 1], [0, 1], "k--", lw=1.0, alpha=0.6, label="Perfect")
        if len(sub_iso) > 0:
            ax.plot(sub_iso["mean_pred"], sub_iso["frac_pos"], "s--", color="#4daf4a", alpha=0.7, lw=1.2, ms=4, label="Isotonic")
        if len(sub_sig) > 0:
            ax.plot(sub_sig["mean_pred"], sub_sig["frac_pos"], "^:", color="#377eb8", alpha=0.7, lw=1.2, ms=4, label="Sigmoid")
        if len(sub_sel) > 0:
            ax.plot(sub_sel["mean_pred"], sub_sel["frac_pos"], "o-", color="#d95f02", lw=2.0, ms=6, label="Selected")
            for _, r in sub_sel.iterrows():
                ax.annotate(
                    f"n={int(r['n_obs'])}\n(+{int(r['n_pos'])})",
                    (r["mean_pred"], r["frac_pos"]),
                    textcoords="offset points",
                    xytext=(4, 5),
                    fontsize=7,
                    color="#222222",
                )

        srow = rel_summary_df[
            (rel_summary_df["project"] == project)
            & (rel_summary_df["pool_mode"] == "pooled_seeds_0_4")
            & (rel_summary_df["calibrator_key"] == "selected")
        ]
        ece_txt = f"ECE={srow['ece'].iloc[0]:.5f}, n={int(srow['total_obs'].iloc[0])}" if len(srow) > 0 else ""
        short_name = project.split("@")[-1]
        ax.set_title(f"{short_name} ({ece_txt})", fontsize=10)
        ax.set_xlabel("Mean predicted probability")
        ax.set_ylabel("Empirical fraction positive")
        ax.set_xlim(-0.03, 1.03)
        ax.set_ylim(-0.03, 1.03)
        ax.grid(True, alpha=0.25)
        ax.legend(loc="upper left", fontsize=8)

    fig.suptitle("Stage 4 Reliability Diagrams (Pooled Seeds 0-4) with Bin Observation Counts", fontsize=12)
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(fig_dir / "fig4_reliability_with_counts.png", dpi=180)
    fig.savefig(fig_dir / "fig4_reliability_with_counts.pdf")
    plt.close(fig)


def plot_ordering_comparison(ord_df: pd.DataFrame, fig_dir: Path) -> None:
    if len(ord_df) == 0:
        return
    fig_dir.mkdir(parents=True, exist_ok=True)
    sub = ord_df[ord_df["alpha"] == 0.10].copy()
    if len(sub) == 0:
        sub = ord_df.copy()
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.5))
    for ax, metric, title in [
        (axes[0], "apfdc_mean", "Conditional APFDc (alpha=0.10, Identical Selected Sets)"),
        (axes[1], "ttff_mean", "Mean TTFF [s] (alpha=0.10, Identical Selected Sets)"),
    ]:
        projs = [p for p in BEST_PROJECTS if p in sub["project"].values]
        x = np.arange(len(projs))
        width = 0.2
        order_keys = [
            ("global_conformal", "Global (prob)", "#1b9e77"),
            ("global_conformal_cost_aware", "Global (cost-aware)", "#66a61e"),
            ("global_conformal_qtf", "Global (QTF)", "#a6d854"),
            ("residual_risk", "Residual (prob)", "#7570b3"),
            ("residual_risk_cost_aware", "Residual (cost-aware)", "#e7298a"),
        ]
        # Map actual names dynamically
        for idx, (mname, label, color) in enumerate(order_keys):
            vals = []
            for p in projs:
                row = sub[(sub["project"] == p) & (sub["method"] == mname)]
                vals.append(float(row[metric].iloc[0]) if len(row) > 0 and pd.notna(row[metric].iloc[0]) else np.nan)
            ax.bar(x + (idx - 2.0) * (width * 0.78), vals, width=width * 0.78, label=label, color=color, alpha=0.88)
        ax.set_xticks(x)
        ax.set_xticklabels([p.split("@")[-1] for p in projs], rotation=15)
        ax.set_title(title, fontsize=10)
        ax.grid(True, axis="y", alpha=0.25)
        ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(fig_dir / "fig7_ordering_comparison.png", dpi=180)
    fig.savefig(fig_dir / "fig7_ordering_comparison.pdf")
    plt.close(fig)


def summarize_phase_commits_exact(
    project: str,
    protocol: str,
    window: int,
    phase_name: str,
    phase_df: pd.DataFrame,
) -> Dict[str, Any]:
    app_map = get_commit_applicability_map(phase_df)
    pos_shas = set()
    if len(phase_df) > 0 and "label" in phase_df.columns:
        pos_shas = set(phase_df.loc[phase_df["label"] == 1, "commit"].astype(str).unique())

    n_total = len(app_map)
    n_app = 0
    n_full = 0
    n_partial = 0
    n_unres = 0
    n_missing_tree = 0
    n_def_app = 0
    n_def_full = 0
    n_def_partial = 0
    n_def_unres = 0
    n_def_missing = 0

    for key, info in app_map.items():
        sha = str(info.get("commit", key))
        scope = str(info.get("guarantee_scope", ""))
        is_app = bool(info.get("is_applicable", False))
        is_def = sha in pos_shas
        if is_app:
            n_app += 1
        if scope == SCOPE_FULL_CI:
            n_full += 1
            if is_def:
                n_def_full += 1
        elif scope == SCOPE_CONDITIONAL_STATIC:
            n_partial += 1
            if is_def:
                n_def_partial += 1
        elif scope == SCOPE_INAPPLICABLE_UNRESOLVED:
            n_unres += 1
            if is_def:
                n_def_unres += 1
        elif scope == SCOPE_INAPPLICABLE_MISSING_TREE:
            n_missing_tree += 1
            if is_def:
                n_def_missing += 1
        if is_app and is_def:
            n_def_app += 1

    n_pairs = int(len(phase_df))
    cand_mask = (
        phase_df["in_candidate_inventory"].fillna(False).astype(bool)
        if ("in_candidate_inventory" in phase_df.columns and n_pairs > 0)
        else pd.Series(dtype=bool)
    )
    n_pairs_cand = int(cand_mask.sum()) if n_pairs > 0 else 0
    n_pairs_non_cand = int((~cand_mask).sum()) if n_pairs > 0 else 0
    n_pos_pairs = int((phase_df["label"] == 1).sum()) if n_pairs > 0 else 0
    n_pos_cand = int(((phase_df["label"] == 1) & cand_mask).sum()) if n_pairs > 0 else 0
    n_pos_non_cand = int(((phase_df["label"] == 1) & (~cand_mask)).sum()) if n_pairs > 0 else 0

    return {
        "project": project,
        "protocol": protocol,
        "window": int(window),
        "phase": phase_name,
        "n_total_commits": int(n_total),
        "n_applicable_commits": int(n_app),
        "n_inapplicable_commits": int(n_total - n_app),
        "n_resolved_full_commits": int(n_full),
        "n_resolved_partial_commits": int(n_partial),
        "n_unresolved_commits": int(n_unres),
        "n_missing_tree_commits": int(n_missing_tree),
        "n_defective_all_commits": int(len(pos_shas)),
        "n_defective_applicable_commits": int(n_def_app),
        "n_defective_full_ci_commits": int(n_def_full),
        "n_defective_partial_commits": int(n_def_partial),
        "n_defective_unresolved_commits": int(n_def_unres),
        "n_defective_missing_tree_commits": int(n_def_missing),
        "n_pairs_total": n_pairs,
        "n_pairs_candidate": n_pairs_cand,
        "n_pairs_non_candidate": n_pairs_non_cand,
        "n_pos_pairs_total": n_pos_pairs,
        "n_pos_pairs_candidate": n_pos_cand,
        "n_pos_pairs_non_candidate": n_pos_non_cand,
    }


def compute_project_phase_counts(project: str, proj_ckpt: Path) -> pd.DataFrame:
    with (CACHE_DIRS[project] / "df_clean.pkl").open("rb") as f:
        df_clean = pickle.load(f)
    with (CACHE_DIRS[project] / "df_attrs.pkl").open("rb") as f:
        df_clean.attrs = pickle.load(f)
    sim = CIHistorySimulator(ROOT / "rtp-torrent", project, label_policy=POLICY)

    rows: List[Dict[str, Any]] = []
    tr, pr, co, te = chrono_split_4(
        df_clean,
        TRAIN_FRAC,
        PROB_CALIB_FRAC,
        CONF_CALIB_FRAC,
        timeline_indices=df_clean.attrs.get("timeline_indices"),
    )
    tr, pr, co, te = _apply_phase_label_cutoffs(sim, POLICY, tr, pr, co, te)
    for pname, pdf in [("Train", tr), ("ProbCalib", pr), ("ConfCalib", co), ("Test", te)]:
        rows.append(summarize_phase_commits_exact(project, "holdout_50_15_15_20", -1, pname, pdf))

    splits = rolling_time_splits(
        df_clean,
        n_splits=ROLLING_SPLITS,
        min_train_frac=0.25,
        prob_calib_frac=PROB_CALIB_FRAC,
        conf_calib_frac=CONF_CALIB_FRAC,
        test_frac=0.15,
        timeline_indices=df_clean.attrs.get("timeline_indices"),
    )
    for w_idx, (w_tr, w_pr, w_co, w_te) in enumerate(splits):
        w_tr, w_pr, w_co, w_te = _apply_phase_label_cutoffs(sim, POLICY, w_tr, w_pr, w_co, w_te)
        for pname, pdf in [("Train", w_tr), ("ProbCalib", w_pr), ("ConfCalib", w_co), ("Test", w_te)]:
            rows.append(summarize_phase_commits_exact(project, "rolling_expanding", w_idx, pname, pdf))

    out_df = pd.DataFrame(rows)
    proj_ckpt.mkdir(parents=True, exist_ok=True)
    out_df.to_csv(proj_ckpt / "phase_commit_counts_exact.csv", index=False)
    return out_df


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    all_results: List[Dict[str, Any]] = []
    rolling_results: List[Dict[str, Any]] = []
    miss_records: List[Dict[str, Any]] = []
    phase_frames: List[pd.DataFrame] = []
    reliability_data: Dict[str, Dict[str, Any]] = {}
    bins_rows: List[Dict[str, Any]] = []
    rel_sum_rows: List[Dict[str, Any]] = []

    for project in BEST_PROJECTS:
        slug = project_slug(project)
        proj_ckpt = CKPT_DIR / slug
        phase_frames.append(compute_project_phase_counts(project, proj_ckpt))

        pooled_y, pooled_p, pooled_iso, pooled_sig = [], [], [], []
        seed0_diag = None
        for seed in SEEDS:
            done_flag = proj_ckpt / f"seed_{seed}_done.flag"
            if not done_flag.exists():
                raise FileNotFoundError(f"Missing checkpoint {done_flag}! Cannot finalize incomplete Stage 4 run.")
            with (proj_ckpt / f"seed_{seed}_holdout.pkl").open("rb") as f:
                hrows = pickle.load(f)
            with (proj_ckpt / f"seed_{seed}_rolling.pkl").open("rb") as f:
                rrows = pickle.load(f)
            with (proj_ckpt / f"seed_{seed}_miss.pkl").open("rb") as f:
                mrows = pickle.load(f)
            for r in hrows:
                r["run_id"] = RUN_ID
            for r in rrows:
                r["run_id"] = RUN_ID
            all_results.extend(hrows)
            rolling_results.extend(rrows)
            miss_records.extend(mrows)

            npz = np.load(proj_ckpt / f"seed_{seed}_diag.npz", allow_pickle=False)
            y_s = npz["y_true"]
            p_s = npz["probs"]
            pi_s = npz["probs_iso"]
            ps_s = npz["probs_sigmoid"]
            pooled_y.append(y_s)
            pooled_p.append(p_s)
            pooled_iso.append(pi_s)
            pooled_sig.append(ps_s)
            if seed == 0:
                seed0_diag = {
                    "y_true": y_s,
                    "probs": p_s,
                    "probs_iso": pi_s,
                    "probs_sigmoid": ps_s,
                    "bss_iso": float(npz["bss_iso"][0]),
                    "bss_sigmoid": float(npz["bss_sigmoid"][0]),
                    "selected_calibrator": str(npz["selected_calibrator"][0]),
                }

        y_pool = np.concatenate(pooled_y) if pooled_y else np.array([], dtype=float)
        p_pool = np.concatenate(pooled_p) if pooled_p else np.array([], dtype=float)
        pi_pool = np.concatenate(pooled_iso) if pooled_iso else np.array([], dtype=float)
        ps_pool = np.concatenate(pooled_sig) if pooled_sig else np.array([], dtype=float)

        if seed0_diag is not None:
            reliability_data[project] = seed0_diag

        for pool_mode, arr_map in [
            ("pooled_seeds_0_4", {"selected": p_pool, "isotonic": pi_pool, "sigmoid": ps_pool, "y": y_pool}),
            ("seed_0", {
                "selected": seed0_diag["probs"],
                "isotonic": seed0_diag["probs_iso"],
                "sigmoid": seed0_diag["probs_sigmoid"],
                "y": seed0_diag["y_true"],
            } if seed0_diag else None),
        ]:
            if arr_map is None or len(arr_map["y"]) == 0:
                continue
            y_arr = arr_map["y"]
            for cal_key in ["selected", "isotonic", "sigmoid"]:
                p_arr = arr_map[cal_key]
                brows, ece = compute_reliability_bins(y_arr, p_arr, n_bins=10)
                for br in brows:
                    br.update({"project": project, "pool_mode": pool_mode, "calibrator_key": cal_key})
                    bins_rows.append(br)
                valid_mask = np.isfinite(y_arr) & np.isfinite(p_arr)
                yv, pv = y_arr[valid_mask], p_arr[valid_mask]
                brier = float(np.mean((pv - yv) ** 2)) if len(yv) > 0 else float("nan")
                pos_rate = float(np.mean(yv)) if len(yv) > 0 else float("nan")
                brier_base = float(np.mean((pos_rate - yv) ** 2)) if len(yv) > 0 else float("nan")
                bss = float(1.0 - brier / brier_base) if (np.isfinite(brier_base) and brier_base > 0) else float("nan")
                rel_sum_rows.append(
                    {
                        "project": project,
                        "pool_mode": pool_mode,
                        "calibrator_key": cal_key,
                        "total_obs": int(len(yv)),
                        "total_pos": int(np.sum(yv)),
                        "pos_rate": pos_rate,
                        "mean_pred": float(np.mean(pv)) if len(pv) > 0 else float("nan"),
                        "brier": brier,
                        "brier_baseline": brier_base,
                        "bss": bss,
                        "ece": ece,
                        "n_nonempty_bins": int(sum(1 for br in brows if br["n_obs"] > 0)),
                    }
                )

    # full_ci_guarantee_claimed is computed by run_experiment for EVERY method; a guarantee may only be
    # claimed for methods whose guarantee_type == 'conformal_marginal_guarantee'. Keep the unfiltered value separately.
    for _r in all_results:
        _raw = bool(_r.get("full_ci_guarantee_claimed", False))
        _r["full_ci_guarantee_claimed_unfiltered"] = _raw
        _r["full_ci_guarantee_claimed"] = bool(_raw and _r.get("guarantee_type") == "conformal_marginal_guarantee")
    raw_df = pd.DataFrame(all_results)
    raw_df.to_csv(OUT_DIR / "results_raw.csv", index=False)

    table_df = aggregate_results(all_results)
    table_df.to_csv(OUT_DIR / "results_table.csv", index=False)

    cal_df = build_calibration_summary(raw_df)
    cal_df.to_csv(OUT_DIR / "calibration_summary.csv", index=False)

    sav_df = build_savings_summary(raw_df)
    sav_df.to_csv(OUT_DIR / "savings_summary.csv", index=False)

    miss_df = pd.DataFrame(miss_records)
    miss_df.to_csv(OUT_DIR / "miss_analysis.csv", index=False)

    rolling_df = pd.DataFrame(rolling_results)
    rolling_df.to_csv(OUT_DIR / "results_rolling.csv", index=False)

    roll_seed_df = aggregate_rolling_per_seed(rolling_df)
    roll_seed_df.to_csv(OUT_DIR / "results_rolling_pooled_per_seed.csv", index=False)

    roll_pool_df = aggregate_rolling_results(rolling_df)
    roll_pool_df.to_csv(OUT_DIR / "results_rolling_pooled.csv", index=False)

    write_run_manifest(
        OUT_DIR,
        RUN_ID,
        list(BEST_PROJECTS),
        len(SEEDS),
        POLICY,
        INCLUDE_FALLBACK_PARENTS,
        True,
        ROLLING_SPLITS,
        STRICT_MIN_DEFECTIVE,
        list(BEST_PROJECTS),
        calibration_method=CALIBRATION_METHOD,
    )

    # Extended deliverables
    if phase_frames:
        phase_df = pd.concat(phase_frames, ignore_index=True)
        phase_df.to_csv(OUT_DIR / "phase_commit_applicability_summary.csv", index=False)

    bins_df = pd.DataFrame(bins_rows)
    bins_df.to_csv(OUT_DIR / "reliability_bins.csv", index=False)
    rel_summary_df = pd.DataFrame(rel_sum_rows)
    rel_summary_df.to_csv(OUT_DIR / "reliability_summary.csv", index=False)

    # Threshold availability summary (holdout & rolling)
    thresh_rows: List[Dict[str, Any]] = []
    conf_methods = [m for m in ["global_conformal", "global_conformal_cost_aware", "global_conformal_qtf", "residual_risk", "residual_risk_cost_aware"] if m in raw_df["method"].unique()]
    for (proj, alpha, method), grp in raw_df[raw_df["method"].isin(conf_methods)].groupby(["project", "alpha", "method"], sort=False):
        avail_col = grp["threshold_available"].fillna(False).astype(bool) if "threshold_available" in grp.columns else pd.Series(False, index=grp.index)
        fb_col = grp["fallback_executed"].fillna(False).astype(bool) if "fallback_executed" in grp.columns else pd.Series(False, index=grp.index)
        lam_m, lam_s, _ = safe_mean_std(grp["lambda"]) if "lambda" in grp.columns else (float("nan"), float("nan"), 0)
        tau_m, tau_s, _ = safe_mean_std(grp["tau"]) if "tau" in grp.columns else (float("nan"), float("nan"), 0)
        thresh_rows.append(
            {
                "protocol": "holdout_50_15_15_20",
                "window": -1,
                "project": proj,
                "alpha": float(alpha),
                "method": method,
                "n_runs": int(len(grp)),
                "n_threshold_available": int(avail_col.sum()),
                "n_threshold_unavailable": int((~avail_col).sum()),
                "n_fallback_executed": int(fb_col.sum()),
                "selection_statuses": "|".join(sorted(set(str(x) for x in grp.get("selection_status", pd.Series(dtype=str)).dropna()))),
                "calibration_statuses": "|".join(sorted(set(str(x) for x in grp.get("calibration_status", pd.Series(dtype=str)).dropna()))),
                "abstention_reasons": "|".join(sorted(set(str(x) for x in grp.get("abstention_reason", pd.Series(dtype=str)).dropna() if str(x) != ""))),
                "n_def_conf_mean": float(pd.to_numeric(grp.get("n_def_conf_calib", np.nan), errors="coerce").mean()),
                "n_def_conf_valid_mean": float(pd.to_numeric(grp.get("n_def_conf_valid", np.nan), errors="coerce").mean()) if "n_def_conf_valid" in grp.columns else float("nan"),
                "lambda_mean": lam_m,
                "lambda_std": lam_s,
                "tau_mean": tau_m,
                "tau_std": tau_s,
            }
        )
    for (proj, win, alpha, method), grp in rolling_df.groupby(["project", "window", "alpha", "method"], sort=False):
        avail_col = grp["threshold_available"].fillna(False).astype(bool) if "threshold_available" in grp.columns else pd.Series(False, index=grp.index)
        fb_col = grp["fallback_executed"].fillna(False).astype(bool) if "fallback_executed" in grp.columns else pd.Series(False, index=grp.index)
        lam_m, lam_s, _ = safe_mean_std(grp["lambda"]) if "lambda" in grp.columns else (float("nan"), float("nan"), 0)
        tau_m, tau_s, _ = safe_mean_std(grp["tau"]) if "tau" in grp.columns else (float("nan"), float("nan"), 0)
        thresh_rows.append(
            {
                "protocol": "rolling_expanding",
                "window": int(win),
                "project": proj,
                "alpha": float(alpha),
                "method": method,
                "n_runs": int(len(grp)),
                "n_threshold_available": int(avail_col.sum()),
                "n_threshold_unavailable": int((~avail_col).sum()),
                "n_fallback_executed": int(fb_col.sum()),
                "selection_statuses": "|".join(sorted(set(str(x) for x in grp.get("selection_status", pd.Series(dtype=str)).dropna()))),
                "calibration_statuses": "|".join(sorted(set(str(x) for x in grp.get("calibration_status", pd.Series(dtype=str)).dropna()))),
                "abstention_reasons": "|".join(sorted(set(str(x) for x in grp.get("abstention_reason", pd.Series(dtype=str)).dropna() if str(x) != ""))),
                "n_def_conf_mean": float(pd.to_numeric(grp.get("n_def_conf", np.nan), errors="coerce").mean()),
                "n_def_conf_valid_mean": float(pd.to_numeric(grp.get("n_def_conf_valid", np.nan), errors="coerce").mean()) if "n_def_conf_valid" in grp.columns else float("nan"),
                "lambda_mean": lam_m,
                "lambda_std": lam_s,
                "tau_mean": tau_m,
                "tau_std": tau_s,
            }
        )
    pd.DataFrame(thresh_rows).to_csv(OUT_DIR / "threshold_availability_summary.csv", index=False)

    # Conditional vs worst-case CMR summary & budget breakdown & baseline comparison
    cmr_rows: List[Dict[str, Any]] = []
    budget_rows: List[Dict[str, Any]] = []
    base_rows: List[Dict[str, Any]] = []
    for (proj, alpha, method), grp in raw_df.groupby(["project", "alpha", "method"], sort=False):
        cmr_m, cmr_s, n_cmr = safe_mean_std(grp["cmr"])
        wc_m, wc_s, n_wc = safe_mean_std(grp["cmr_worst_case_full_ci"]) if "cmr_worst_case_full_ci" in grp.columns else (float("nan"), float("nan"), 0)
        app_m, app_s, _ = safe_mean_std(grp["cmr_applicable"]) if "cmr_applicable" in grp.columns else (cmr_m, cmr_s, n_cmr)
        full_m, _, _ = safe_mean_std(grp["cmr_full_ci_applicable"]) if "cmr_full_ci_applicable" in grp.columns else (float("nan"), float("nan"), 0)
        cond_m, _, _ = safe_mean_std(grp["cmr_conditional_static_subset"]) if "cmr_conditional_static_subset" in grp.columns else (float("nan"), float("nan"), 0)
        up_m, _, _ = safe_mean_std(grp["cmr_clopper_pearson_one_sided_upper_95"])
        pct_sel_m, pct_sel_s, _ = safe_mean_std(grp["pct_tests_selected"])
        pct_dur_m, pct_dur_s, _ = safe_mean_std(grp["pct_duration_saved"])
        ex_sav_m, ex_sav_s, n_ex = safe_mean_std(grp["exact_budget_saving"]) if "exact_budget_saving" in grp.columns else (float("nan"), float("nan"), 0)
        part_sav_m, part_sav_s, n_part = safe_mean_std(grp["partial_observed_budget_saving"]) if "partial_observed_budget_saving" in grp.columns else (float("nan"), float("nan"), 0)
        dcov_m, _, _ = safe_mean_std(grp["duration_coverage"]) if "duration_coverage" in grp.columns else (float("nan"), float("nan"), 0)
        ap_m, ap_s, _ = safe_mean_std(grp["apfdc"])
        cap_m, cap_s, _ = safe_mean_std(grp["conditional_apfdc"])
        ttff_m, ttff_s, _ = safe_mean_std(grp["ttff"])
        ttff_med_m, _, _ = safe_mean_std(grp["ttff_median"])
        ttff_p90_m, _, _ = safe_mean_std(grp["ttff_p90"])
        scopes = "|".join(sorted(set(str(x) for x in grp.get("guarantee_scope", pd.Series(dtype=str)).dropna())))
        cmr_rows.append(
            {
                "protocol": "holdout_50_15_15_20",
                "project": proj,
                "alpha": float(alpha),
                "method": method,
                "guarantee_scopes": scopes,
                "n_seeds_total": int(len(grp)),
                "n_seeds_evaluated_cmr": n_cmr,
                "n_seeds_abstained": int(len(grp) - n_cmr),
                "cmr_mean": cmr_m,
                "cmr_std": cmr_s,
                "cmr_applicable_mean": app_m,
                "cmr_applicable_std": app_s,
                "cmr_full_ci_applicable_mean": full_m,
                "cmr_conditional_static_subset_mean": cond_m,
                "cmr_worst_case_full_ci_mean": wc_m,
                "cmr_worst_case_full_ci_std": wc_s,
                "cmr_cp_upper_95_mean": up_m,
                "n_def_test_mean": float(pd.to_numeric(grp["n_def_test"], errors="coerce").mean()),
                "n_inapplicable_defective_mean": float(pd.to_numeric(grp.get("n_inapplicable_defective_commits", np.nan), errors="coerce").mean()) if "n_inapplicable_defective_commits" in grp.columns else float("nan"),
            }
        )
        budget_rows.append(
            {
                "protocol": "holdout_50_15_15_20",
                "project": proj,
                "alpha": float(alpha),
                "method": method,
                "guarantee_scopes": scopes,
                "n_seeds_total": int(len(grp)),
                "n_seeds_exact_saving": n_ex,
                "n_seeds_partial_saving": n_part,
                "pct_tests_selected_mean": pct_sel_m,
                "pct_tests_selected_std": pct_sel_s,
                "pct_duration_saved_mean": pct_dur_m,
                "pct_duration_saved_std": pct_dur_s,
                "exact_budget_saving_mean": ex_sav_m,
                "exact_budget_saving_std": ex_sav_s,
                "partial_observed_budget_saving_mean": part_sav_m,
                "partial_observed_budget_saving_std": part_sav_s,
                "duration_coverage_mean": dcov_m,
                "n_selected_unknown_duration_mean": float(pd.to_numeric(grp.get("n_selected_unknown_duration", np.nan), errors="coerce").mean()),
                "n_selected_partial_unknown_duration_mean": float(pd.to_numeric(grp.get("n_selected_partial_unknown_duration", np.nan), errors="coerce").mean()),
                "applicable_unknown_runtime_count_mean": float(pd.to_numeric(grp.get("applicable_unknown_runtime_count", np.nan), errors="coerce").mean()) if "applicable_unknown_runtime_count" in grp.columns else float("nan"),
            }
        )
        base_rows.append(
            {
                "project": proj,
                "alpha": float(alpha),
                "method": method,
                "guarantee_type": str(grp["guarantee_type"].iloc[0]),
                "guarantee_scopes": scopes,
                "n_available_seeds": n_cmr,
                "n_abstained_seeds": int(len(grp) - n_cmr),
                "cmr_mean": cmr_m,
                "cmr_std": cmr_s,
                "cmr_worst_case_full_ci_mean": wc_m,
                "pct_tests_selected_mean": pct_sel_m,
                "pct_duration_saved_mean": pct_dur_m,
                "exact_budget_saving_mean": ex_sav_m,
                "partial_observed_budget_saving_mean": part_sav_m,
                "apfdc_mean": ap_m,
                "apfdc_std": ap_s,
                "conditional_apfdc_mean": cap_m,
                "ttff_mean": ttff_m,
                "ttff_std": ttff_s,
                "ttff_median_mean": ttff_med_m,
                "ttff_p90_mean": ttff_p90_m,
            }
        )
    pd.DataFrame(cmr_rows).to_csv(OUT_DIR / "conditional_vs_worstcase_cmr_summary.csv", index=False)
    pd.DataFrame(budget_rows).to_csv(OUT_DIR / "budget_saving_breakdown.csv", index=False)
    base_df = pd.DataFrame(base_rows)
    base_df.to_csv(OUT_DIR / "baseline_comparison_summary.csv", index=False)

    # Ordering strategies comparison on identical selected sets
    ord_groups = [
        ("global_conformal_set", ["global_conformal", "global_conformal_cost_aware", "global_conformal_qtf"]),
        ("residual_risk_set", ["residual_risk", "residual_risk_cost_aware"]),
        ("full_suite_set", ["retest_all", "qtf", "latest_fail_cc"]),
    ]
    ord_rows: List[Dict[str, Any]] = []
    avail_methods = set(raw_df["method"].unique())
    for group_label, group_methods in ord_groups:
        present = [m for m in group_methods if m in avail_methods]
        if len(present) < 2:
            continue
        ref_m = present[0]
        for proj in BEST_PROJECTS:
            for alpha in sorted(raw_df["alpha"].unique()):
                g_ref = raw_df[(raw_df["project"] == proj) & (raw_df["alpha"] == alpha) & (raw_df["method"] == ref_m)].sort_values("seed")
                if len(g_ref) == 0:
                    continue
                same_set_verified = True
                grps = []
                for mname in present:
                    g_m = raw_df[(raw_df["project"] == proj) & (raw_df["alpha"] == alpha) & (raw_df["method"] == mname)].sort_values("seed")
                    if len(g_m) != len(g_ref) or not (
                        np.allclose(g_ref["pct_tests_selected"].fillna(-1).values, g_m["pct_tests_selected"].fillna(-1).values)
                        and np.allclose(g_ref["cmr"].fillna(-1).values, g_m["cmr"].fillna(-1).values)
                        and np.array_equal(g_ref["n_selected"].values, g_m["n_selected"].values)
                    ):
                        same_set_verified = False
                    grps.append((mname, g_m))
                for mname, grp in grps:
                    ap_m, ap_s, n_ap = safe_mean_std(grp["apfdc"])
                    cap_m, cap_s, _ = safe_mean_std(grp["conditional_apfdc"])
                    tf_m, tf_s, _ = safe_mean_std(grp["ttff"])
                    tfm_m, _, _ = safe_mean_std(grp["ttff_median"])
                    tfp_m, _, _ = safe_mean_std(grp["ttff_p90"])
                    cmr_m, _, _ = safe_mean_std(grp["cmr"])
                    sel_m, _, _ = safe_mean_std(grp["pct_tests_selected"])
                    ord_rows.append(
                        {
                            "selected_set_group": group_label,
                            "project": proj,
                            "alpha": float(alpha),
                            "method": mname,
                            "identical_selected_set_verified": same_set_verified,
                            "n_seeds_available": n_ap,
                            "cmr_mean": cmr_m,
                            "pct_tests_selected_mean": sel_m,
                            "apfdc_mean": ap_m,
                            "apfdc_std": ap_s,
                            "conditional_apfdc_mean": cap_m,
                            "conditional_apfdc_std": cap_s,
                            "ttff_mean": tf_m,
                            "ttff_std": tf_s,
                            "ttff_median_mean": tfm_m,
                            "ttff_p90_mean": tfp_m,
                        }
                    )
    ord_df = pd.DataFrame(ord_rows)
    ord_df.to_csv(OUT_DIR / "ordering_strategies_comparison.csv", index=False)

    # (comparison with old 2026-12-04 run removed: different code/labels; never mix runs)

    # Figures (standard + Stage 4 custom)
    make_figures(raw_df, fig_dir=FIG_DIR)
    make_reliability_diagram_multi(reliability_data, FIG_DIR, n_bins=10)
    make_rolling_figure(rolling_df, FIG_DIR)
    plot_reliability_with_counts(bins_df, rel_summary_df, FIG_DIR)
    plot_ordering_comparison(ord_df, FIG_DIR)
    print(f"[POSTPROCESS_DONE] All Stage 4 tables and figures generated in {OUT_DIR}", flush=True)


if __name__ == "__main__":
    main()

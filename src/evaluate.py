"""
evaluate.py — Metrics & Baseline Comparisons (v2.1)
===================================================
Implements:
  - CMR  (Change Miss Rate) with Wilson score 95% CI and moving block bootstrap CI
  - Budget saved (% tests, % duration)
  - TTFF (simulated sequential cumulative actual duration to first failure)
  - Conditional APFDc (standard cost-cognizant formula computed over selected
    tests on detected defective commits, no clip)
  - Baselines: retest-all, top-k%, fixed threshold, random matched budget,
               recently failed, naive residual risk, threshold by target recall
  - Cost-aware prioritization comparison (probability order vs p/duration order)
  - compare_all_methods() aggregator

NOTE:
  1. TTFF measures *simulated sequential execution time* (sum of individual test
     durations in execution order) without modeling parallel CI workers.
  2. TTFF and APFDc are *conditional* metrics — computed only on detected
     defective commits, and APFDc uses the total duration of the *selected*
     test subset as denominator T. They **must** always be reported alongside
     CMR and test budget.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from typing import Any, Dict, List, Optional, Tuple

try:
    from .conformal import get_commit_applicability_map, inspect_commit_applicability
    from .static_inventory import (
        COMMIT_STATUS_COMPLETE,
        COMMIT_STATUS_PARTIAL,
        COMMIT_STATUS_UNRESOLVED,
        INAPPLICABLE_SCOPES,
        SCOPE_CONDITIONAL_STATIC,
        SCOPE_FULL_CI,
        SCOPE_INAPPLICABLE_MISSING_TREE,
        SCOPE_INAPPLICABLE_UNRESOLVED,
        SELECTION_ABSTAINED,
        SELECTION_CONFIRMED_EMPTY,
        SELECTION_UNAVAILABLE_THRESHOLD,
        STATUS_UNRESOLVED_INVENTORY,
    )
except ImportError:
    from conformal import get_commit_applicability_map, inspect_commit_applicability
    from static_inventory import (
        COMMIT_STATUS_COMPLETE,
        COMMIT_STATUS_PARTIAL,
        COMMIT_STATUS_UNRESOLVED,
        INAPPLICABLE_SCOPES,
        SCOPE_CONDITIONAL_STATIC,
        SCOPE_FULL_CI,
        SCOPE_INAPPLICABLE_MISSING_TREE,
        SCOPE_INAPPLICABLE_UNRESOLVED,
        SELECTION_ABSTAINED,
        SELECTION_CONFIRMED_EMPTY,
        SELECTION_UNAVAILABLE_THRESHOLD,
        STATUS_UNRESOLVED_INVENTORY,
    )


def _drop_missing_labels(
    df: pd.DataFrame,
    selected_mask: Optional[np.ndarray] = None,
) -> Tuple[pd.DataFrame, Optional[np.ndarray]]:
    """Safely filter out rows with None/NaN labels before binary metric evaluation."""
    if "label" not in df.columns:
        return df, selected_mask
    valid = df["label"].notna().values
    if valid.all():
        return df, selected_mask
    df_valid = df.loc[valid].copy()
    mask_valid = selected_mask[valid] if selected_mask is not None else None
    return df_valid, mask_valid


def _candidate_mask(df: pd.DataFrame) -> np.ndarray:
    """Boolean mask of tests present in the pre-execution candidate inventory.

    Rows with ``in_candidate_inventory == False`` may exist in full ground truth
    for CMR evaluation, but selectors must never select them.
    """
    if "in_candidate_inventory" in df.columns:
        return df["in_candidate_inventory"].fillna(False).astype(bool).values
    return np.ones(len(df), dtype=bool)


# ---------------------------------------------------------------------------
# Core Metrics
# ---------------------------------------------------------------------------

def compute_cmr(
    df: pd.DataFrame,
    selected_mask: np.ndarray,
) -> float:
    """Change Miss Rate = fraction of defective commits where NO selected
    test has ``label == 1``.

    Rows with ``label`` equal to ``None``/``NaN`` are excluded.
    """
    df_valid, mask_valid = _drop_missing_labels(df, selected_mask)
    if len(df_valid) == 0:
        return 0.0

    df_work = df_valid.copy()
    df_work["_sel"] = mask_valid

    defective_commits = df_work.groupby("commit_idx")["label"].transform("max")
    defective_df = df_work[defective_commits == 1]

    unique_defective = defective_df["commit_idx"].unique()
    if len(unique_defective) == 0:
        return 0.0

    misses = 0
    for cid in unique_defective:
        grp = defective_df[defective_df["commit_idx"] == cid]
        selected_and_failed = grp[grp["_sel"] & (grp["label"] == 1)]
        if len(selected_and_failed) == 0:
            misses += 1

    return misses / len(unique_defective)


def _commit_miss_indicators(
    df: pd.DataFrame,
    selected_mask: np.ndarray,
) -> np.ndarray:
    """Return chronological binary array of miss indicators (1=missed, 0=detected)
    over defective commits.
    """
    df_valid, mask_valid = _drop_missing_labels(df, selected_mask)
    if len(df_valid) == 0:
        return np.array([], dtype=int)

    labels = df_valid["label"].to_numpy()
    fail_pos = np.flatnonzero(labels == 1)
    if len(fail_pos) == 0:
        return np.array([], dtype=int)

    sel_arr = np.asarray(mask_valid, dtype=bool)
    fail_cids = df_valid["commit_idx"].to_numpy()[fail_pos]
    fail_sel = sel_arr[fail_pos]

    order = np.argsort(fail_cids, kind="mergesort")
    cids_s = fail_cids[order]
    sel_s = fail_sel[order]

    is_new = np.empty(len(cids_s), dtype=bool)
    is_new[0] = True
    if len(cids_s) > 1:
        is_new[1:] = cids_s[1:] != cids_s[:-1]
    starts = np.flatnonzero(is_new)
    any_det = np.maximum.reduceat(sel_s.astype(np.int8), starts)
    return (1 - any_det).astype(int)


def compute_exact_binomial_ci_counts(
    n_missed: int,
    n_defective: int,
    confidence: float = 0.95,
) -> Tuple[float, float, float, float]:
    """Clopper-Pearson two-sided exact binomial CI and one-sided 95% upper bound.

    At ``n_missed == 0``, the one-sided 95% upper bound equals ``1 - 0.05**(1/n)``.
    Returns ``(cmr, exact_low, exact_high, one_sided_upper)`` in ``[0, 1]``.
    """
    if n_defective <= 0:
        return (0.0, 0.0, 0.0, 0.0)

    k = int(n_missed)
    n = int(n_defective)
    p_hat = k / n

    from scipy.stats import beta as _beta
    alpha_c = 1.0 - confidence
    ci_low = 0.0 if k == 0 else float(_beta.ppf(alpha_c / 2.0, k, n - k + 1))
    ci_high = 1.0 if k >= n else float(_beta.ppf(1.0 - alpha_c / 2.0, k + 1, n - k))

    if k == 0:
        upper_1s = float(1.0 - alpha_c ** (1.0 / n))
    elif k >= n:
        upper_1s = 1.0
    else:
        upper_1s = float(_beta.ppf(confidence, k + 1, n - k))

    return (
        float(p_hat),
        float(np.clip(ci_low, 0.0, 1.0)),
        float(np.clip(ci_high, 0.0, 1.0)),
        float(np.clip(upper_1s, 0.0, 1.0)),
    )


def compute_wilson_ci_counts(
    n_missed: int,
    n_defective: int,
    confidence: float = 0.95,
) -> Tuple[float, float, float]:
    """Wilson score interval from aggregated integer counts."""
    if n_defective <= 0:
        return (0.0, 0.0, 0.0)
    k = int(n_missed)
    n = int(n_defective)
    p_hat = k / n
    from scipy.stats import norm as _norm
    z = float(_norm.ppf((1.0 + confidence) / 2.0))
    z2 = z * z
    denom = 1.0 + z2 / n
    centre = (p_hat + z2 / (2.0 * n)) / denom
    spread = z * np.sqrt(p_hat * (1.0 - p_hat) / n + z2 / (4.0 * n * n)) / denom
    return (
        float(p_hat),
        float(np.clip(centre - spread, 0.0, 1.0)),
        float(np.clip(centre + spread, 0.0, 1.0)),
    )


def compute_cmr_exact_ci(
    df: pd.DataFrame,
    selected_mask: np.ndarray,
    confidence: float = 0.95,
) -> Tuple[float, float, float, float]:
    """Clopper-Pearson exact binomial CI + one-sided upper bound for CMR.

    Returns ``(cmr, exact_low, exact_high, one_sided_upper)``.
    """
    indicators = _commit_miss_indicators(df, selected_mask)
    return compute_exact_binomial_ci_counts(
        int(indicators.sum()), len(indicators), confidence=confidence
    )


def compute_cmr_wilson_ci(
    df: pd.DataFrame,
    selected_mask: np.ndarray,
    confidence: float = 0.95,
) -> Tuple[float, float, float]:
    """Wilson score confidence interval for CMR (descriptive, assumes i.i.d. commits).

    Returns ``(cmr, ci_low, ci_high)`` tuple, all in ``[0, 1]``.
    """
    indicators = _commit_miss_indicators(df, selected_mask)
    return compute_wilson_ci_counts(
        int(indicators.sum()), len(indicators), confidence=confidence
    )


def _block_bootstrap_from_indicators(
    indicators: np.ndarray,
    block_size: int = 5,
    n_bootstrap: int = 1000,
    confidence: float = 0.95,
    rng: Optional[np.random.Generator] = None,
) -> Tuple[float, float, float]:
    n = len(indicators)
    if n == 0:
        return (0.0, 0.0, 0.0)
    p_hat = float(indicators.mean())
    if n == 1:
        return (p_hat, p_hat, p_hat)
    gen = rng if rng is not None else np.random.default_rng(42)
    b = max(1, min(block_size, n))
    n_blocks = int(np.ceil(n / b))
    max_start = n - b + 1
    boot_means = np.empty(n_bootstrap, dtype=float)
    for k in range(n_bootstrap):
        starts = gen.integers(0, max_start, size=n_blocks)
        sampled = np.concatenate([indicators[s:s + b] for s in starts])[:n]
        boot_means[k] = sampled.mean()
    alpha_tail = (1.0 - confidence) / 2.0
    ci_low = float(np.clip(np.quantile(boot_means, alpha_tail), 0.0, 1.0))
    ci_high = float(np.clip(np.quantile(boot_means, 1.0 - alpha_tail), 0.0, 1.0))
    return (p_hat, ci_low, ci_high)


def compute_cmr_block_bootstrap_ci(
    df: pd.DataFrame,
    selected_mask: np.ndarray,
    block_size: int = 5,
    n_bootstrap: int = 1000,
    confidence: float = 0.95,
    rng: Optional[np.random.Generator] = None,
) -> Tuple[float, float, float]:
    """Moving block bootstrap confidence interval for CMR over chronological
    defective commits, accounting for temporal dependence across adjacent commits.

    Returns ``(cmr, ci_low, ci_high)`` tuple, all in ``[0, 1]``.
    """
    indicators = _commit_miss_indicators(df, selected_mask)
    return _block_bootstrap_from_indicators(
        indicators, block_size=block_size, n_bootstrap=n_bootstrap, confidence=confidence, rng=rng
    )


def _commit_unknown_full_ci_runtime(
    grp: pd.DataFrame,
    app_info: Dict[str, Any],
    duration_col: str,
) -> bool:
    """Return True if the full CI runtime for a commit is unknown/unverifiable."""
    if not app_info.get("is_applicable", True):
        return True
    if len(grp) == 0:
        return not bool(app_info.get("is_confirmed_empty", False))
    if duration_col not in grp.columns:
        return False
    obs = grp
    if "current_status" in grp.columns:
        obs = grp[grp["current_status"] != "unobserved"]
    if len(obs) == 0:
        return True
    if not obs[duration_col].notna().any():
        return True
    if "duration_total_known" in obs.columns and not obs["duration_total_known"].fillna(False).astype(bool).all():
        return True
    return False


def compute_budget_saved(
    df: pd.DataFrame,
    selected_mask: np.ndarray,
    duration_col: str = "actual_duration",
    is_retest_all: bool = False,
    threshold_unavailable: bool = False,
    abstained_commit_ids: Optional[set] = None,
    app_map: Optional[Dict[Any, Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    """Budget usage over APPLICABLE commit rows with strict inapplicable/abstained separation.

    Stage 3.4 guarantees:
    - Never credits ``commit_inventory_unresolved`` or ``source_tree_available == False``
      commits with 0-test selection / 100% duration savings.
    - Never replaces unknown (NaN) durations with ``0.0`` and tracks commits
      with unknown full-CI runtime via ``unknown_full_ci_runtime_count``.
    - Separately exposes ``valid_selection_commits``, ``inapplicable_commits``,
      ``abstained_commits``, ``budget_saving_on_applicable``, and
      ``inapplicable_commit_rate``.
    """
    mask_arr = np.asarray(selected_mask, dtype=bool)
    if app_map is None:
        app_map = get_commit_applicability_map(df)

    n_df = len(df)
    has_cidx = n_df > 0 and "commit_idx" in df.columns
    if has_cidx:
        row_cids = df["commit_idx"].to_numpy()
        app_lookup = {k: bool(v.get("is_applicable", True)) for k, v in app_map.items()}
        row_app = np.array(
            [app_lookup.get(int(c) if isinstance(c, (int, np.integer)) else c, True) for c in row_cids],
            dtype=bool,
        )
    else:
        row_cids = None
        row_app = np.ones(n_df, dtype=bool)

    unk_runtime_by_cid: Dict[Any, bool] = {}
    has_obs_unk_by_cid: Dict[Any, bool] = {}
    if has_cidx:
        if duration_col in df.columns:
            obs_flag = (df["current_status"].to_numpy() != "unobserved") if "current_status" in df.columns else np.ones(n_df, dtype=bool)
            dur_ok = df[duration_col].notna().to_numpy()
            dtk_ok = df["duration_total_known"].fillna(False).to_numpy(dtype=bool, copy=False) if "duration_total_known" in df.columns else np.ones(n_df, dtype=bool)
            part_flag = (df["duration_total_status"].to_numpy() == "partial_unknown") if "duration_total_status" in df.columns else np.zeros(n_df, dtype=bool)

            obs_i = obs_flag.astype(np.int64)
            obs_dur_ok_i = (obs_flag & dur_ok).astype(np.int64)
            obs_dur_bad_i = (obs_flag & ((~dur_ok) | (~dtk_ok) | part_flag)).astype(np.int64)

            order = np.argsort(row_cids, kind="mergesort")
            cids_s = row_cids[order]
            is_new = np.empty(n_df, dtype=bool)
            is_new[0] = True
            if n_df > 1:
                is_new[1:] = cids_s[1:] != cids_s[:-1]
            starts = np.flatnonzero(is_new)

            sum_obs = np.add.reduceat(obs_i[order], starts)
            sum_ok = np.add.reduceat(obs_dur_ok_i[order], starts)
            sum_bad = np.add.reduceat(obs_dur_bad_i[order], starts)

            for g_i, st in enumerate(starts):
                cid = cids_s[st]
                cid_k = int(cid) if isinstance(cid, (int, np.integer)) else cid
                o_cnt = int(sum_obs[g_i])
                ok_cnt = int(sum_ok[g_i])
                bad_cnt = int(sum_bad[g_i])
                unk_runtime_by_cid[cid_k] = bool(o_cnt == 0 or ok_cnt == 0 or bad_cnt > 0)
                has_obs_unk_by_cid[cid_k] = bool(o_cnt > 0 and bad_cnt > 0)
        else:
            for cid in np.unique(row_cids):
                cid_k = int(cid) if isinstance(cid, (int, np.integer)) else cid
                unk_runtime_by_cid[cid_k] = False
                has_obs_unk_by_cid[cid_k] = False

    n_valid_commits = 0
    n_inapp_commits = 0
    n_abstained_commits = 0
    n_confirmed_empty_commits = 0
    n_unknown_runtime_commits = 0
    n_app_unknown_runtime_commits = 0
    abstained_set = set(abstained_commit_ids or ())

    for cid_key, info in app_map.items():
        commit_active = False
        if info["is_applicable"]:
            if (not is_retest_all) and (threshold_unavailable or cid_key in abstained_set):
                n_abstained_commits += 1
            else:
                commit_active = True
                n_valid_commits += 1
                if info.get("is_confirmed_empty", False):
                    n_confirmed_empty_commits += 1
        else:
            n_inapp_commits += 1
            if not is_retest_all:
                n_abstained_commits += 1
            elif cid_key not in abstained_set:
                commit_active = True

        if not info.get("is_applicable", True):
            n_unknown_runtime_commits += 1
            if commit_active and has_cidx and has_obs_unk_by_cid.get(cid_key, False):
                n_app_unknown_runtime_commits += 1
        elif info.get("is_confirmed_empty", False):
            if has_cidx and has_obs_unk_by_cid.get(cid_key, False):
                n_unknown_runtime_commits += 1
                if commit_active:
                    n_app_unknown_runtime_commits += 1
        elif has_cidx:
            if cid_key not in unk_runtime_by_cid or unk_runtime_by_cid[cid_key]:
                n_unknown_runtime_commits += 1
                if commit_active:
                    n_app_unknown_runtime_commits += 1
        elif _commit_unknown_full_ci_runtime(df, info, duration_col):
            n_unknown_runtime_commits += 1
            if commit_active:
                n_app_unknown_runtime_commits += 1

    n_total_commits = n_valid_commits + n_inapp_commits + (n_abstained_commits - n_inapp_commits if not is_retest_all and threshold_unavailable else 0)
    if not is_retest_all and threshold_unavailable:
        n_total_commits = len(app_map)
    else:
        n_total_commits = len(app_map)
    inapp_rate = float(n_inapp_commits / n_total_commits) if n_total_commits > 0 else 0.0

    # Selective budget accounting must evaluate strictly over valid applicable rows
    if is_retest_all:
        eval_mask = np.ones(len(df), dtype=bool)
        sel_eff = mask_arr
    elif threshold_unavailable and len(abstained_set) == 0:
        eval_mask = np.zeros(len(df), dtype=bool)
        sel_eff = np.zeros(len(df), dtype=bool)
    else:
        eval_mask = row_app
        if abstained_set and has_cidx:
            not_abst = ~df["commit_idx"].isin(abstained_set).values
            eval_mask = eval_mask & not_abst
        sel_eff = mask_arr & eval_mask

    # Direct full-suite mask call (e.g. compute_budget_saved(df, np.ones(...))) keeps
    # retry attempt & unknown-duration accounting accurate on explicitly executed rows,
    # while never attributing selective savings to inapplicable commits.
    direct_full_exec = (len(df) > 0 and mask_arr.all() and not threshold_unavailable and len(abstained_set) == 0)
    df_eval = df.loc[eval_mask] if len(df) > 0 else df
    mask_eval = sel_eff[eval_mask] if len(df) > 0 else sel_eff

    n_total = len(df_eval)
    n_selected = int(mask_eval.sum())
    if n_valid_commits == 0 and not is_retest_all:
        pct_tests_selected = float("nan")
    elif n_total > 0:
        pct_tests_selected = n_selected / n_total
    elif n_confirmed_empty_commits > 0 and n_valid_commits == n_confirmed_empty_commits:
        pct_tests_selected = 0.0
    else:
        pct_tests_selected = float("nan")

    # Retry attempt accounting
    if "attempt_count" in df.columns and len(df) > 0 and (is_retest_all or direct_full_exec):
        att_vals = df["attempt_count"].fillna(0).astype(int)
        total_attempts = int(att_vals.sum())
        selected_attempts = int(att_vals[mask_arr].sum())
        extra_retry_attempts = int((att_vals[mask_arr] - 1).clip(lower=0).sum())
        pct_attempts_selected = float(selected_attempts / total_attempts) if total_attempts > 0 else float("nan")
    elif "attempt_count" in df_eval.columns and n_total > 0:
        att_vals = df_eval["attempt_count"].fillna(0).astype(int)
        total_attempts = int(att_vals.sum())
        selected_attempts = int(att_vals[mask_eval].sum())
        extra_retry_attempts = int((att_vals[mask_eval] - 1).clip(lower=0).sum())
        pct_attempts_selected = float(selected_attempts / total_attempts) if total_attempts > 0 else float("nan")
    elif n_valid_commits == 0 and not is_retest_all:
        total_attempts = 0
        selected_attempts = 0
        extra_retry_attempts = 0
        pct_attempts_selected = float("nan")
    else:
        total_attempts = n_total
        selected_attempts = n_selected
        extra_retry_attempts = 0
        pct_attempts_selected = pct_tests_selected

    dur_accounting_df = df if (is_retest_all or direct_full_exec) else df_eval
    dur_accounting_mask = mask_arr if (is_retest_all or direct_full_exec) else mask_eval

    if duration_col in dur_accounting_df.columns:
        acc_len = len(dur_accounting_df)
        acc_sel = int(dur_accounting_mask.sum())
        acc_dur = dur_accounting_df[duration_col]
        acc_known = acc_dur.notna().values if acc_len > 0 else np.array([], dtype=bool)
        n_sel_unk = int((dur_accounting_mask & (~acc_known)).sum()) if acc_len > 0 else 0
        pct_sel_unk_dur = float(n_sel_unk / acc_sel) if acc_sel > 0 else 0.0
        if "duration_total_status" in dur_accounting_df.columns and acc_len > 0:
            part_mask = (dur_accounting_df["duration_total_status"] == "partial_unknown").values
            n_sel_part_unk = int((dur_accounting_mask & part_mask).sum())
            n_tot_part_unk = int(part_mask.sum())
        else:
            n_sel_part_unk = 0
            n_tot_part_unk = 0

        # Budget savings strictly over applicable slice (`df_eval` / `mask_eval`)
        dur_series = df_eval[duration_col] if n_total > 0 else pd.Series(dtype=float)
        known = dur_series.notna().values if n_total > 0 else np.array([], dtype=bool)
        if "duration_total_known" in df_eval.columns and n_total > 0:
            dtk_eval = df_eval["duration_total_known"].fillna(False).astype(bool).values
        else:
            dtk_eval = np.ones(n_total, dtype=bool)

        obs_eval_mask = (
            (df_eval["current_status"].values != "unobserved")
            if ("current_status" in df_eval.columns and n_total > 0)
            else np.ones(n_total, dtype=bool)
        )
        n_obs_exec = int(obs_eval_mask.sum())
        obs_known_mask = obs_eval_mask & known & dtk_eval
        if n_valid_commits == 0 and not is_retest_all:
            duration_coverage = float("nan")
        elif n_obs_exec > 0:
            duration_coverage = float(obs_known_mask.sum() / n_obs_exec)
        elif n_confirmed_empty_commits > 0 and n_valid_commits == n_confirmed_empty_commits:
            duration_coverage = 1.0
        else:
            duration_coverage = float("nan")

        if (n_valid_commits > 0 or is_retest_all) and n_total > 0 and known.any():
            total_dur = float(dur_series[known].astype(float).sum())
            sel_dur = float(dur_series[known & mask_eval].astype(float).sum())
            if total_dur > 0:
                partial_pct_dur_sel = sel_dur / total_dur
                partial_observed_saving = 1.0 - partial_pct_dur_sel
                runtime_complete = bool(
                    n_app_unknown_runtime_commits == 0
                    and n_tot_part_unk == 0
                    and (n_obs_exec == 0 or int(obs_known_mask.sum()) == n_obs_exec)
                )
                if runtime_complete:
                    exact_budget_saving = float(partial_observed_saving)
                    pct_dur_sel = float(partial_pct_dur_sel)
                    pct_dur_saved = float(partial_observed_saving)
                else:
                    # Unknown/partial runtime: never report incomplete duration sum as exact saving
                    exact_budget_saving = float("nan")
                    pct_dur_sel = float("nan")
                    pct_dur_saved = float("nan")
            else:
                # Zero known duration must NOT fabricate 100% saving
                partial_observed_saving = float("nan")
                exact_budget_saving = float("nan")
                pct_dur_sel = float("nan")
                pct_dur_saved = float("nan")
        else:
            total_dur = float("nan")
            sel_dur = float("nan")
            partial_observed_saving = float("nan")
            exact_budget_saving = float("nan")
            pct_dur_sel = float("nan")
            pct_dur_saved = float("nan")
    else:
        n_sel_unk = 0
        pct_sel_unk_dur = 0.0
        n_sel_part_unk = 0
        n_tot_part_unk = 0
        duration_coverage = 1.0 if (n_valid_commits > 0 or is_retest_all) else float("nan")
        if n_valid_commits > 0 or is_retest_all:
            total_dur = float(n_total)
            sel_dur = float(n_selected)
            pct_dur_sel = pct_tests_selected
            pct_dur_saved = (1.0 - pct_tests_selected) if np.isfinite(pct_tests_selected) else float("nan")
            exact_budget_saving = pct_dur_saved
            partial_observed_saving = pct_dur_saved
        else:
            total_dur = float("nan")
            sel_dur = float("nan")
            pct_dur_sel = float("nan")
            pct_dur_saved = float("nan")
            exact_budget_saving = float("nan")
            partial_observed_saving = float("nan")

    return {
        "pct_tests_selected": pct_tests_selected,
        "pct_duration_selected": pct_dur_sel,
        "pct_duration_saved": pct_dur_saved,
        "exact_budget_saving": exact_budget_saving,
        "partial_observed_budget_saving": partial_observed_saving,
        "duration_coverage": duration_coverage,
        "budget_saving_on_applicable": exact_budget_saving,
        "valid_selection_commits": int(n_valid_commits),
        "inapplicable_commits": int(n_inapp_commits),
        "abstained_commits": int(n_abstained_commits),
        "confirmed_empty_commits": int(n_confirmed_empty_commits),
        "inapplicable_commit_rate": inapp_rate,
        "unknown_full_ci_runtime_count": int(n_unknown_runtime_commits),
        "applicable_unknown_runtime_count": int(n_app_unknown_runtime_commits),
        "n_applicable_obs_pairs": int(n_total),
        "n_selected_applicable_obs_pairs": int(n_selected),
        "n_selected_unknown_duration": n_sel_unk,
        "pct_selected_unknown_duration": pct_sel_unk_dur,
        "n_selected_partial_unknown_duration": n_sel_part_unk,
        "n_total_partial_unknown_duration": n_tot_part_unk,
        "total_known_duration": total_dur,
        "selected_known_duration": sel_dur,
        "total_attempts": total_attempts,
        "selected_attempts": selected_attempts,
        "extra_retry_attempts_selected": extra_retry_attempts,
        "pct_attempts_selected": pct_attempts_selected,
    }


def compute_ttff_stats(
    df: pd.DataFrame,
    duration_col: str = "actual_duration",
) -> Dict[str, float]:
    """Compute mean, median, and 90th percentile of Time-To-First-Failure (TTFF)
    over detected defective commits (simulated sequential execution in ``_rank`` order).

    Uses all executed tests (including ``label = None`` / ``0``) for cumulative
    duration up to the first confirmed failure (``label == 1``), without
    substituting unknown (NaN) durations with 0.0.
    """
    if len(df) == 0:
        return {"mean": float("nan"), "median": float("nan"), "p90": float("nan")}

    cids = df["commit_idx"].to_numpy()
    labels = df["label"].to_numpy()
    ranks = df["_rank"].to_numpy()
    has_dur = duration_col in df.columns
    durs = df[duration_col].to_numpy(dtype=np.float64, copy=False) if has_dur else None

    order = np.argsort(cids, kind="mergesort")
    cids_s = cids[order]
    labels_s = labels[order]
    ranks_s = ranks[order]
    durs_s = durs[order] if durs is not None else None

    n = len(cids_s)
    is_new = np.empty(n, dtype=bool)
    is_new[0] = True
    if n > 1:
        is_new[1:] = cids_s[1:] != cids_s[:-1]
    starts = np.flatnonzero(is_new)
    ends = np.empty(len(starts), dtype=np.int64)
    ends[:-1] = starts[1:]
    ends[-1] = n

    scores: list[float] = []
    for g_i in range(len(starts)):
        s_i, e_i = int(starts[g_i]), int(ends[g_i])
        g_lbl = labels_s[s_i:e_i]
        fail_idx = np.flatnonzero(g_lbl == 1)
        if len(fail_idx) == 0:
            continue
        g_rnk = ranks_s[s_i:e_i]
        first_fail_rank = g_rnk[fail_idx].min()
        if has_dur:
            g_dur = durs_s[s_i:e_i]
            up_to = g_dur[g_rnk <= first_fail_rank]
            known = up_to[~np.isnan(up_to)]
            if len(known) == 0:
                continue
            ttff_c = float(np.sum(known))
        else:
            ttff_c = float(first_fail_rank)
        scores.append(ttff_c)

    if not scores:
        return {"mean": float("nan"), "median": float("nan"), "p90": float("nan")}
    arr = np.asarray(scores, dtype=float)
    return {
        "mean": float(np.mean(arr)),
        "median": float(np.median(arr)),
        "p90": float(np.percentile(arr, 90)),
    }


def compute_ttff(
    df: pd.DataFrame,
    duration_col: str = "actual_duration",
) -> float:
    """Mean Time-To-First-Failure (simulated sequential execution time in seconds).

    **Conditional metric** — always report alongside CMR.
    """
    return compute_ttff_stats(df, duration_col=duration_col)["mean"]


def compute_apfdc(
    df: pd.DataFrame,
    duration_col: str = "actual_duration",
) -> float:
    """Conditional APFDc — cost-cognizant fault detection rate within the
    *selected* test subset on detected defective commits.

    ``Conditional APFDc = 1 - sum_{i=1}^{m} (C_i - t_i / 2) / (m * T)``

    where ``T`` sums finite durations over ALL executed selected tests
    (including ``label = 0`` / ``None`` without substituting NaN with 0.0)
    and faults *i* are confirmed regressions (``label == 1``).
    """
    if len(df) == 0:
        return float("nan")

    cids = df["commit_idx"].to_numpy()
    labels = df["label"].to_numpy()
    ranks = df["_rank"].to_numpy()
    has_dur = duration_col in df.columns
    durs = df[duration_col].to_numpy(dtype=np.float64, copy=False) if has_dur else None

    order = np.argsort(cids, kind="mergesort")
    cids_s = cids[order]
    labels_s = labels[order]
    ranks_s = ranks[order]
    durs_s = durs[order] if durs is not None else None

    n = len(cids_s)
    is_new = np.empty(n, dtype=bool)
    is_new[0] = True
    if n > 1:
        is_new[1:] = cids_s[1:] != cids_s[:-1]
    starts = np.flatnonzero(is_new)
    ends = np.empty(len(starts), dtype=np.int64)
    ends[:-1] = starts[1:]
    ends[-1] = n

    scores: list[float] = []
    for g_i in range(len(starts)):
        s_i, e_i = int(starts[g_i]), int(ends[g_i])
        g_lbl = labels_s[s_i:e_i]
        if not np.any(g_lbl == 1):
            continue
        g_rnk = ranks_s[s_i:e_i]
        if len(g_rnk) > 1 and not np.all(g_rnk[1:] >= g_rnk[:-1]):
            r_ord = np.argsort(g_rnk, kind="mergesort")
            g_lbl = g_lbl[r_ord]
            g_dur = durs_s[s_i:e_i][r_ord] if has_dur else None
        else:
            g_dur = durs_s[s_i:e_i] if has_dur else None

        if has_dur:
            valid = ~np.isnan(g_dur)
            if not np.any(valid):
                continue
            durations = g_dur[valid]
            is_fault = (g_lbl[valid] == 1)
        else:
            durations = np.ones(len(g_lbl), dtype=np.float64)
            is_fault = (g_lbl == 1)

        T = float(np.sum(durations))
        if T <= 0:
            continue

        cum_dur = np.cumsum(durations)
        fault_indices = np.flatnonzero(is_fault)
        m = len(fault_indices)
        if m == 0:
            continue

        weighted_sum = float(np.sum(cum_dur[fault_indices] - durations[fault_indices] / 2.0))
        apfdc_c = 1.0 - weighted_sum / (m * T)
        scores.append(apfdc_c)

    return float(np.mean(scores)) if scores else float("nan")


def compute_conditional_apfdc(
    df: pd.DataFrame,
    duration_col: str = "actual_duration",
) -> float:
    """Explicit alias for ``compute_apfdc`` emphasizing conditional evaluation
    over the selected test subset on detected defective commits.
    """
    return compute_apfdc(df, duration_col=duration_col)


# ---------------------------------------------------------------------------
# Baseline Selectors
# ---------------------------------------------------------------------------

def baseline_retest_all(df: pd.DataFrame) -> np.ndarray:
    """Full-suite CI reference (100% of executed tests, 0% savings, 0% misses)."""
    return np.ones(len(df), dtype=bool)


def baseline_fixed_threshold(
    df: pd.DataFrame,
    probs: np.ndarray,
    threshold: float = 0.5,
) -> np.ndarray:
    """Select candidate tests with p_hat >= threshold (no conformal calibration)."""
    cand = _candidate_mask(df)
    eff_probs = np.where(cand, np.asarray(probs, dtype=float), 0.0)
    return (eff_probs >= threshold) & cand


def baseline_top_k_pct(
    df: pd.DataFrame,
    probs: np.ndarray,
    k_pct: float,
) -> np.ndarray:
    """Select top k% of selectable candidate tests per commit by probability."""
    cand = _candidate_mask(df)
    n = len(df)
    mask = np.zeros(n, dtype=bool)
    if n == 0:
        return mask

    probs_arr = np.where(cand, np.asarray(probs, dtype=float), -np.inf)
    cids = df["commit_idx"].to_numpy()
    order = np.argsort(cids, kind="mergesort")
    cids_s = cids[order]
    is_new = np.empty(n, dtype=bool)
    is_new[0] = True
    if n > 1:
        is_new[1:] = cids_s[1:] != cids_s[:-1]
    starts = np.flatnonzero(is_new)
    ends = np.empty(len(starts), dtype=np.int64)
    ends[:-1] = starts[1:]
    ends[-1] = n

    for g_i in range(len(starts)):
        s_i, e_i = int(starts[g_i]), int(ends[g_i])
        grp_pos = order[s_i:e_i]
        cand_pos = grp_pos[cand[grp_pos]]
        if len(cand_pos) == 0:
            continue
        n_sel = max(1, int(np.ceil(len(cand_pos) * k_pct)))
        n_sel = min(n_sel, len(cand_pos))
        top_local = np.argsort(-probs_arr[cand_pos], kind="mergesort")[:n_sel]
        mask[cand_pos[top_local]] = True
    return mask


def baseline_random_matched_budget(
    df: pd.DataFrame,
    reference_mask: np.ndarray,
    rng: Optional[np.random.Generator] = None,
) -> np.ndarray:
    """Random selection within candidate inventory matching per-commit budget of reference."""
    if rng is None:
        rng = np.random.default_rng(42)

    cand = _candidate_mask(df)
    n = len(df)
    mask = np.zeros(n, dtype=bool)
    if n == 0:
        return mask

    ref_arr = np.asarray(reference_mask, dtype=bool) & cand
    cids = df["commit_idx"].to_numpy()
    order = np.argsort(cids, kind="mergesort")
    cids_s = cids[order]
    is_new = np.empty(n, dtype=bool)
    is_new[0] = True
    if n > 1:
        is_new[1:] = cids_s[1:] != cids_s[:-1]
    starts = np.flatnonzero(is_new)
    ends = np.empty(len(starts), dtype=np.int64)
    ends[:-1] = starts[1:]
    ends[-1] = n

    for g_i in range(len(starts)):
        s_i, e_i = int(starts[g_i]), int(ends[g_i])
        grp_pos = order[s_i:e_i]
        k = int(np.sum(ref_arr[grp_pos]))
        if k <= 0:
            continue
        idx_pool = grp_pos[cand[grp_pos]]
        if len(idx_pool) == 0:
            continue
        k = min(k, len(idx_pool))
        chosen = rng.choice(idx_pool, size=k, replace=False)
        mask[chosen] = True
    return mask


def baseline_random(
    df: pd.DataFrame,
    pct: float = 0.5,
    rng: Optional[np.random.Generator] = None,
) -> np.ndarray:
    """Randomly select pct fraction of candidate tests per commit."""
    if rng is None:
        rng = np.random.default_rng(42)
    cand = _candidate_mask(df)
    mask = np.zeros(len(df), dtype=bool)
    df_work = df.copy()
    df_work["_cand"] = cand
    df_work["_iloc"] = np.arange(len(df))
    for cid, grp in df_work.groupby("commit_idx"):
        idx = grp.loc[grp["_cand"], "_iloc"].values.astype(int)
        if len(idx) == 0:
            continue
        k = max(1, int(len(idx) * pct))
        k = min(k, len(idx))
        chosen = rng.choice(idx, size=k, replace=False)
        mask[chosen] = True
    return mask


def baseline_recently_failed(
    df: pd.DataFrame,
    n_recent: int = 20,
) -> np.ndarray:
    """Select candidate tests that failed recently in the historical window.

    Prefers fail_rate_20 > 0 (or fail_rate_50 > 0), falling back to
    last_fail_dist > 0 if fail-rate columns are absent.
    """
    cand = _candidate_mask(df)
    mask = np.zeros(len(df), dtype=bool)
    if "fail_rate_20" in df.columns:
        mask = (df["fail_rate_20"].fillna(0.0) > 0).values
        if not (mask & cand).any() and "fail_rate_50" in df.columns:
            mask = (df["fail_rate_50"].fillna(0.0) > 0).values
    elif "fail_rate_50" in df.columns:
        mask = (df["fail_rate_50"].fillna(0.0) > 0).values
    elif "last_fail_dist" in df.columns:
        mask = ((df["last_fail_dist"] <= n_recent) & (df["last_fail_dist"] > 0)).values
    return mask & cand


def baseline_naive_residual(
    df: pd.DataFrame,
    probs: np.ndarray,
    alpha: float,
) -> np.ndarray:
    """Naive residual risk: tau = alpha directly (no conformal calibration)."""
    from conformal import select_tests_residual_all_commits
    sel = select_tests_residual_all_commits(df, probs, tau=alpha)
    return df.index.isin(sel.index) & _candidate_mask(df)


def baseline_threshold_target_recall(
    df_val: pd.DataFrame,
    probs_val: np.ndarray,
    df_test: pd.DataFrame,
    probs_test: np.ndarray,
    target_recall: float = 0.90,
) -> np.ndarray:
    """Find threshold on validation candidates achieving target change-level recall,
    then apply to test candidates (never selects non-candidates).
    """
    cand_val = _candidate_mask(df_val)
    cand_test = _candidate_mask(df_test)
    eff_val = np.where(cand_val, np.asarray(probs_val, dtype=float), 0.0)
    eff_test = np.where(cand_test, np.asarray(probs_test, dtype=float), 0.0)

    cand_vals = np.unique(eff_val[cand_val]) if cand_val.any() else np.array([0.0])
    thresholds = np.sort(np.unique(np.concatenate(([0.0], cand_vals))))
    best_thr = 0.0
    for thr in thresholds:
        mask = (eff_val >= thr) & cand_val
        cmr = compute_cmr(df_val, mask)
        recall = 1.0 - cmr
        if recall >= target_recall:
            best_thr = float(thr)
        else:
            break
    return (eff_test >= best_thr) & cand_test


# ---------------------------------------------------------------------------
# Unified evaluator & miss-cause diagnostics
# ---------------------------------------------------------------------------

def _code_coupling_score(df: pd.DataFrame) -> pd.Series:
    """Compute heuristic code-coupling proximity score for LatestFail+CC ordering."""
    score = pd.Series(0.0, index=df.index, dtype=float)
    weights = (
        ("test_file_changed", 4.0),
        ("same_package_changed", 2.0),
        ("same_module_changed", 1.0),
        ("path_max_overlap", 2.0),
        ("co_fail_rate", 2.0),
    )
    for col, w in weights:
        if col in df.columns:
            score = score + w * df[col].fillna(0.0).astype(float)
    if "path_min_dist" in df.columns:
        score = score + (1.0 - df["path_min_dist"].fillna(1.0).astype(float).clip(0.0, 1.0))
    return score


def analyze_miss_causes(
    df: pd.DataFrame,
    selected_mask: np.ndarray,
    probs_test: Optional[np.ndarray] = None,
    app_map: Optional[Dict[Any, Dict[str, Any]]] = None,
) -> Tuple[Dict[str, int], List[Dict[str, Any]]]:
    """Break down every missed defective commit into mutually exclusive causes:
      - ``missing_from_inventory``: no failing test was in ``in_candidate_inventory``
      - ``empty_prefix``: candidate failure existed, but 0 tests were selected for the commit
      - ``no_prior_history_low_score``: candidate failure existed with no run history and scored below cutoff
      - ``score_below_cutoff``: candidate failure had prior run history yet scored below cutoff

    Returns ``(summary_counts, per_commit_records)``.
    """
    df_valid, mask_valid = _drop_missing_labels(df, selected_mask)
    if len(df_valid) == 0:
        return {
            "miss_missing_from_inventory": 0,
            "miss_missing_source_tree": 0,
            "miss_unresolved_inventory": 0,
            "miss_confirmed_config_or_deleted": 0,
            "miss_empty_prefix": 0,
            "miss_no_prior_history": 0,
            "miss_score_below_cutoff": 0,
            "miss_total": 0,
        }, []

    sel_arr = np.asarray(mask_valid, dtype=bool)
    cand = _candidate_mask(df_valid)
    if app_map is None:
        app_map = get_commit_applicability_map(df)
    if probs_test is not None and len(probs_test) == len(df):
        valid_pos = df["label"].notna().to_numpy() if "label" in df.columns else np.ones(len(df), dtype=bool)
        probs_arr = np.asarray(probs_test, dtype=float)[valid_pos]
        prob_eval = np.where(cand, probs_arr, 0.0)
    elif "_prob" in df_valid.columns:
        prob_eval = np.where(cand, df_valid["_prob"].fillna(0.0).to_numpy(dtype=float, copy=False), 0.0)
    else:
        prob_eval = np.zeros(len(df_valid), dtype=float)

    counts = {
        "miss_missing_from_inventory": 0,
        "miss_missing_source_tree": 0,
        "miss_unresolved_inventory": 0,
        "miss_confirmed_config_or_deleted": 0,
        "miss_empty_prefix": 0,
        "miss_no_prior_history": 0,
        "miss_score_below_cutoff": 0,
        "miss_total": 0,
    }
    records: list[Dict[str, Any]] = []

    labels = df_valid["label"].to_numpy()
    cids = df_valid["commit_idx"].to_numpy()
    fail_cids_raw = cids[labels == 1]
    if len(fail_cids_raw) == 0:
        return counts, records
    def_cids = np.unique(fail_cids_raw)

    # Filter only rows belonging to defective commits before sorting/grouping
    def_mask = np.isin(cids, def_cids)
    def_pos = np.flatnonzero(def_mask)
    def_cids_sub = cids[def_pos]
    order = np.argsort(def_cids_sub, kind="mergesort")
    pos_s = def_pos[order]
    cids_s = def_cids_sub[order]

    n_d = len(cids_s)
    is_new = np.empty(n_d, dtype=bool)
    is_new[0] = True
    if n_d > 1:
        is_new[1:] = cids_s[1:] != cids_s[:-1]
    starts = np.flatnonzero(is_new)
    ends = np.empty(len(starts), dtype=np.int64)
    ends[:-1] = starts[1:]
    ends[-1] = n_d

    has_c_inv = "candidate_inventory_status" in df_valid.columns
    c_inv_vals = df_valid["candidate_inventory_status"].to_numpy() if has_c_inv else None
    has_tn = "testName" in df_valid.columns
    tn_vals = df_valid["testName"].to_numpy().astype(str) if has_tn else None
    has_rct = "run_count_total" in df_valid.columns
    rct_vals = df_valid["run_count_total"].fillna(0.0).to_numpy(dtype=float, copy=False) if has_rct else None
    has_commit = "commit" in df_valid.columns
    commit_vals = df_valid["commit"].to_numpy() if has_commit else None

    for g_i in range(len(starts)):
        s_i, e_i = int(starts[g_i]), int(ends[g_i])
        grp_pos = pos_s[s_i:e_i]
        grp_lbl = labels[grp_pos]
        grp_sel = sel_arr[grp_pos]
        is_fail = (grp_lbl == 1)
        if np.any(grp_sel & is_fail):
            continue  # detected

        cid = cids_s[s_i]
        cid_key = int(cid) if isinstance(cid, (int, np.integer)) else cid
        c_app = app_map.get(cid_key)
        if c_app is None:
            c_app = inspect_commit_applicability(df_valid.iloc[grp_pos])
        counts["miss_total"] += 1

        grp_cand = cand[grp_pos]
        fail_pos_g = grp_pos[is_fail]
        fail_cand_g = grp_cand[is_fail]
        cand_fail_pos = fail_pos_g[fail_cand_g]
        noncand_fail_pos = fail_pos_g[~fail_cand_g]
        n_sel_commit = int(np.sum(grp_sel))
        n_total_cand = int(np.sum(grp_cand))
        miss_subcause = ""

        if len(cand_fail_pos) == 0:
            cause = "missing_from_inventory"
            counts["miss_missing_from_inventory"] += 1
            if c_app["guarantee_scope"] == SCOPE_INAPPLICABLE_MISSING_TREE:
                miss_subcause = "missing_source_tree"
                counts["miss_missing_source_tree"] += 1
            elif (
                c_app["guarantee_scope"] == SCOPE_INAPPLICABLE_UNRESOLVED
                or (
                    c_inv_vals is not None
                    and bool(np.all(c_inv_vals[noncand_fail_pos] == STATUS_UNRESOLVED_INVENTORY))
                )
            ):
                miss_subcause = "unresolved_inventory"
                counts["miss_unresolved_inventory"] += 1
            else:
                miss_subcause = "confirmed_config_or_deleted"
                counts["miss_confirmed_config_or_deleted"] += 1
            max_prob = 0.0
            best_rank = np.nan
            has_hist = False
        else:
            cand_pos_g = grp_pos[grp_cand]
            c_probs = prob_eval[cand_pos_g]
            c_names = tn_vals[cand_pos_g] if tn_vals is not None else np.array([""] * len(cand_pos_g))
            c_lbls = labels[cand_pos_g]
            sort_df = pd.DataFrame({"_p": c_probs, "_n": c_names, "_l": c_lbls}).sort_values(
                ["_p", "_n"], ascending=[False, True], kind="mergesort"
            )
            fail_ranks = np.flatnonzero(sort_df["_l"].to_numpy() == 1) + 1
            best_rank = int(fail_ranks[0]) if len(fail_ranks) > 0 else np.nan
            max_prob = float(np.max(prob_eval[cand_fail_pos]))
            has_hist = bool(rct_vals is not None and np.any(rct_vals[cand_fail_pos] > 0))

            if n_sel_commit == 0:
                cause = "empty_prefix"
                miss_subcause = "empty_prefix"
                counts["miss_empty_prefix"] += 1
            elif rct_vals is not None and not has_hist:
                cause = "no_prior_history_low_score"
                miss_subcause = "no_prior_history_low_score"
                counts["miss_no_prior_history"] += 1
            else:
                cause = "score_below_cutoff"
                miss_subcause = "score_below_cutoff"
                counts["miss_score_below_cutoff"] += 1

        commit_sha = str(c_app.get("commit", commit_vals[grp_pos[0]] if commit_vals is not None else cid))
        records.append({
            "commit": commit_sha,
            "commit_idx": int(cid),
            "miss_cause": cause,
            "miss_subcause": miss_subcause,
            "guarantee_scope": str(c_app["guarantee_scope"]),
            "commit_inventory_status": str(c_app["commit_inventory_status"]),
            "source_tree_available": c_app["source_tree_available"],
            "n_selected_commit": n_sel_commit,
            "n_total_cand_commit": n_total_cand,
            "n_cand_fail": int(len(cand_fail_pos)),
            "n_noncand_fail": int(len(noncand_fail_pos)),
            "max_cand_fail_prob": max_prob,
            "best_cand_fail_rank": best_rank,
            "has_history_on_cand_fail": has_hist,
        })

    return counts, records


_INDET_FAIL_STATUSES = {
    "unknown_parent",
    "parent_skipped",
    "parent_mixed",
    "ambiguous_current",
    "ambiguous_current_unknown_env",
    "ambiguous_current_diff_env",
    "ambiguous_cross_job_matrix",
}


def _count_indeterminate_commits(df: pd.DataFrame) -> int:
    if len(df) == 0 or "label" not in df.columns or "commit_idx" not in df.columns:
        return 0
    cids = df["commit_idx"].to_numpy()
    labels = df["label"].to_numpy()
    has_ls = "label_status" in df.columns
    has_cs = "current_status" in df.columns
    is_pos = (labels == 1)
    is_na = pd.isna(labels)

    if has_ls:
        ls_vals = df["label_status"].to_numpy()
        indet_row = is_na & np.isin(ls_vals, list(_INDET_FAIL_STATUSES))
    elif has_cs:
        cs_vals = df["current_status"].to_numpy()
        indet_row = is_na & np.isin(cs_vals, ["fail", "mixed"])
    else:
        indet_row = is_na

    pos_cids = np.unique(cids[is_pos]) if np.any(is_pos) else np.array([], dtype=cids.dtype)
    indet_cids = np.unique(cids[indet_row]) if np.any(indet_row) else np.array([], dtype=cids.dtype)
    if len(indet_cids) == 0:
        return 0
    if len(pos_cids) == 0:
        return int(len(indet_cids))
    return int(np.sum(~np.isin(indet_cids, pos_cids)))


def evaluate_selection(
    df: pd.DataFrame,
    selected_mask: np.ndarray,
    method_name: str,
    alpha: float,
    duration_col: Optional[str] = None,
    prob_col: str = "_prob",
    order_by: str = "prob",
    est_duration_col: str = "duration_median_20",
    rng: Optional[np.random.Generator] = None,
    threshold_unavailable: bool = False,
    abstain_all: bool = False,
    abstained_commit_ids: Optional[set] = None,
    app_map: Optional[Dict[Any, Dict[str, Any]]] = None,
    precomputed_n_indet: Optional[int] = None,
    probs_arr: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    """Compute all metrics for one method and one selection mask."""
    eff_dur_col = duration_col if duration_col is not None else (
        "actual_duration_total" if "actual_duration_total" in df.columns else "actual_duration"
    )
    is_retest_all = method_name in {"retest_all", "qtf", "latest_fail_cc"}
    mask_arr = np.asarray(selected_mask, dtype=bool)
    if app_map is None:
        app_map = get_commit_applicability_map(df)

    n_df = len(df)
    has_cidx = n_df > 0 and "commit_idx" in df.columns
    if has_cidx:
        row_cids = df["commit_idx"].to_numpy()
        app_lookup = {k: bool(v.get("is_applicable", True)) for k, v in app_map.items()}
        row_app = np.array(
            [app_lookup.get(int(c) if isinstance(c, (int, np.integer)) else c, True) for c in row_cids],
            dtype=bool,
        )
    else:
        row_app = np.ones(n_df, dtype=bool)

    if not is_retest_all:
        mask_eff = np.zeros(n_df, dtype=bool) if (abstain_all or threshold_unavailable) else (mask_arr & row_app)
    else:
        mask_eff = mask_arr

    if probs_arr is not None:
        probs_vec = np.asarray(probs_arr, dtype=float)
    elif prob_col in df.columns:
        probs_vec = df[prob_col].to_numpy(dtype=float, copy=False)
    else:
        probs_vec = np.zeros(n_df, dtype=float)

    n_sel_eff = int(np.sum(mask_eff))
    if n_sel_eff > 0:
        sel_pos = np.flatnonzero(mask_eff)
        sel_dict: Dict[str, Any] = {
            "commit_idx": df["commit_idx"].to_numpy()[sel_pos] if "commit_idx" in df.columns else np.zeros(n_sel_eff, dtype=np.int64),
            "label": df["label"].to_numpy()[sel_pos] if "label" in df.columns else np.zeros(n_sel_eff, dtype=np.float64),
            "_prob": probs_vec[sel_pos],
            "_sort_name": df["testName"].to_numpy()[sel_pos].astype(str) if "testName" in df.columns else "",
        }
        if eff_dur_col in df.columns:
            sel_dict[eff_dur_col] = df[eff_dur_col].to_numpy()[sel_pos]
        df_selected = pd.DataFrame(sel_dict)

        if order_by == "cost_aware":
            col = est_duration_col if est_duration_col in df.columns else "duration_mean"
            if col in df.columns:
                dur_raw = df[col].to_numpy(dtype=np.float64, copy=False)[sel_pos]
                dur_est = np.clip(np.where(np.isnan(dur_raw), 1.0, dur_raw), 1e-3, None)
            else:
                dur_est = np.ones(n_sel_eff, dtype=np.float64)
            df_selected["_ordering_key"] = df_selected["_prob"].to_numpy() / dur_est
            df_selected = df_selected.sort_values(
                ["commit_idx", "_ordering_key", "_sort_name"],
                ascending=[True, False, True],
            )
        elif order_by == "qtf":
            col = est_duration_col if est_duration_col in df.columns else "duration_mean"
            if col in df.columns:
                dur_qtf = df[col].to_numpy(dtype=np.float64, copy=False)[sel_pos]
                df_selected["_qtf_key"] = np.where(np.isnan(dur_qtf), np.inf, dur_qtf)
            else:
                df_selected["_qtf_key"] = np.inf
            df_selected = df_selected.sort_values(
                ["commit_idx", "_qtf_key", "_sort_name"],
                ascending=[True, True, True],
            )
        elif order_by == "latest_fail_cc":
            if "last_fail_dist" in df.columns:
                lfd = pd.to_numeric(df["last_fail_dist"].iloc[sel_pos], errors="coerce").to_numpy(dtype=np.float64, copy=False)
                df_selected["_dist_key"] = np.where(np.isnan(lfd) | (lfd <= 0.0), 1e9, lfd)
            else:
                df_selected["_dist_key"] = 1e9
            df_selected["_fr_key"] = (
                df["fail_rate_20"].iloc[sel_pos].fillna(0.0).to_numpy(dtype=np.float64, copy=False)
                if "fail_rate_20" in df.columns
                else 0.0
            )
            df_selected["_cc_key"] = _code_coupling_score(df.iloc[sel_pos]).to_numpy()
            df_selected = df_selected.sort_values(
                ["commit_idx", "_dist_key", "_cc_key", "_fr_key", "_sort_name"],
                ascending=[True, True, False, False, True],
            )
        elif order_by == "default":
            df_selected = df_selected.sort_values(
                ["commit_idx", "_sort_name"],
                ascending=[True, True],
            )
        elif order_by == "random":
            gen = rng if rng is not None else np.random.default_rng(42)
            df_selected["_rand_key"] = gen.random(n_sel_eff)
            df_selected = df_selected.sort_values(
                ["commit_idx", "_rand_key"],
                ascending=[True, True],
            )
        elif order_by == "recently_failed":
            if "last_fail_dist" in df.columns:
                lfd = pd.to_numeric(df["last_fail_dist"].iloc[sel_pos], errors="coerce").to_numpy(dtype=np.float64, copy=False)
                df_selected["_dist_key"] = np.where(np.isnan(lfd) | (lfd <= 0.0), 1e9, lfd)
                if "fail_rate_20" in df.columns:
                    df_selected["_fr_key"] = df["fail_rate_20"].iloc[sel_pos].fillna(0.0).to_numpy(dtype=np.float64, copy=False)
                    df_selected = df_selected.sort_values(
                        ["commit_idx", "_dist_key", "_fr_key", "_sort_name"],
                        ascending=[True, True, False, True],
                    )
                else:
                    df_selected = df_selected.sort_values(
                        ["commit_idx", "_dist_key", "_sort_name"],
                        ascending=[True, True, True],
                    )
            elif "fail_rate_20" in df.columns:
                df_selected["_fr_key"] = df["fail_rate_20"].iloc[sel_pos].fillna(0.0).to_numpy(dtype=np.float64, copy=False)
                df_selected = df_selected.sort_values(
                    ["commit_idx", "_fr_key", "_sort_name"],
                    ascending=[True, False, True],
                )
            else:
                df_selected = df_selected.sort_values(
                    ["commit_idx", "_sort_name"],
                    ascending=[True, True],
                )
        else:
            df_selected["_ordering_key"] = df_selected["_prob"]
            df_selected = df_selected.sort_values(
                ["commit_idx", "_ordering_key", "_sort_name"],
                ascending=[True, False, True],
            )

        # Compute 1-based per-commit rank cleanly on contiguous commit_idx blocks
        sel_cids = df_selected["commit_idx"].to_numpy()
        ranks = np.ones(n_sel_eff, dtype=np.int64)
        if n_sel_eff > 1:
            is_new_s = np.empty(n_sel_eff, dtype=bool)
            is_new_s[0] = True
            is_new_s[1:] = sel_cids[1:] != sel_cids[:-1]
            grp_starts = np.flatnonzero(is_new_s)
            # Works for non-contiguous only if sorted by commit_idx (all branches above sort commit_idx first)
            if len(grp_starts) == 1:
                ranks = np.arange(1, n_sel_eff + 1, dtype=np.int64)
            else:
                idx_arr = np.arange(n_sel_eff, dtype=np.int64)
                grp_ids = np.cumsum(is_new_s) - 1
                ranks = idx_arr - grp_starts[grp_ids] + 1
        df_selected["_rank"] = ranks
    else:
        df_selected = df.iloc[:0].copy()
        df_selected["_rank"] = 1

    # Commit-level CMR strata & denominators
    n_full_ci_commits = sum(1 for v in app_map.values() if v["guarantee_scope"] == SCOPE_FULL_CI)
    n_cond_commits = sum(1 for v in app_map.values() if v["guarantee_scope"] == SCOPE_CONDITIONAL_STATIC)
    n_inapp_missing_tree_commits = sum(1 for v in app_map.values() if v["guarantee_scope"] == SCOPE_INAPPLICABLE_MISSING_TREE)
    n_inapp_unresolved_commits = sum(1 for v in app_map.values() if v["guarantee_scope"] == SCOPE_INAPPLICABLE_UNRESOLVED)

    n_def_full_universe = 0
    n_missed_all_ci = 0
    n_def_app = 0
    n_missed_app = 0
    n_def_full_ci_app = 0
    n_missed_full_ci_app = 0
    n_def_cond_static = 0
    n_missed_cond_static = 0
    n_inapp_def_commits = 0
    n_sole_unres_partial_def = 0
    boot_ind_all: list[int] = []
    boot_ind_app: list[int] = []

    if n_df > 0 and "commit_idx" in df.columns:
        labels_all = df["label"].to_numpy() if "label" in df.columns else np.ones(n_df, dtype=np.float64)
        fail_pos = np.flatnonzero(labels_all == 1)
        if len(fail_pos) > 0:
            fail_cids = row_cids[fail_pos]
            cand_all = _candidate_mask(df)
            fail_sel = mask_eff[fail_pos]
            fail_cand = cand_all[fail_pos]
            has_c_inv = "candidate_inventory_status" in df.columns
            fail_c_inv = df["candidate_inventory_status"].to_numpy()[fail_pos] if has_c_inv else None

            order_f = np.argsort(fail_cids, kind="mergesort")
            cids_f = fail_cids[order_f]
            sel_f = fail_sel[order_f]
            cand_f = fail_cand[order_f]
            c_inv_f = fail_c_inv[order_f] if fail_c_inv is not None else None

            n_f = len(cids_f)
            is_new_f = np.empty(n_f, dtype=bool)
            is_new_f[0] = True
            if n_f > 1:
                is_new_f[1:] = cids_f[1:] != cids_f[:-1]
            starts_f = np.flatnonzero(is_new_f)
            ends_f = np.empty(len(starts_f), dtype=np.int64)
            ends_f[:-1] = starts_f[1:]
            ends_f[-1] = n_f

            for g_i in range(len(starts_f)):
                s_i, e_i = int(starts_f[g_i]), int(ends_f[g_i])
                cid = cids_f[s_i]
                cid_key = int(cid) if isinstance(cid, (int, np.integer)) else cid
                c_info = app_map.get(cid_key)
                if c_info is None:
                    c_info = inspect_commit_applicability(df.loc[row_cids == cid])
                missed_c = not bool(np.any(sel_f[s_i:e_i]))
                n_def_full_universe += 1
                if missed_c:
                    n_missed_all_ci += 1
                boot_ind_all.append(1 if missed_c else 0)

                has_cand_fail = bool(np.any(cand_f[s_i:e_i]))
                if c_info["is_applicable"]:
                    n_def_app += 1
                    boot_ind_app.append(1 if missed_c else 0)
                    if missed_c:
                        n_missed_app += 1
                    if c_info["guarantee_scope"] == SCOPE_FULL_CI and not c_info.get("legacy_untagged", False):
                        n_def_full_ci_app += 1
                        if missed_c:
                            n_missed_full_ci_app += 1
                    elif c_info["guarantee_scope"] == SCOPE_FULL_CI and c_info.get("legacy_untagged", False) and has_cand_fail:
                        n_def_full_ci_app += 1
                        if missed_c:
                            n_missed_full_ci_app += 1
                    if has_cand_fail:
                        n_def_cond_static += 1
                        if missed_c:
                            n_missed_cond_static += 1
                    elif (
                        c_info["commit_inventory_status"] == COMMIT_STATUS_PARTIAL
                        and c_inv_f is not None
                        and bool(np.all(c_inv_f[s_i:e_i] == STATUS_UNRESOLVED_INVENTORY))
                    ):
                        n_sole_unres_partial_def += 1
                else:
                    n_inapp_def_commits += 1

    budget = compute_budget_saved(
        df,
        mask_eff,
        eff_dur_col,
        is_retest_all=is_retest_all,
        threshold_unavailable=(threshold_unavailable or abstain_all) and (not is_retest_all),
        abstained_commit_ids=abstained_commit_ids,
        app_map=app_map,
    )
    total_dur_obs = budget["total_known_duration"]
    sel_dur_obs = budget["selected_known_duration"]

    if is_retest_all:
        n_def_commits = n_def_full_universe
        n_missed_commits = n_missed_all_ci
        cmr = n_missed_commits / n_def_commits if n_def_commits > 0 else 0.0
        _, cmr_ci_low, cmr_ci_high = compute_wilson_ci_counts(n_missed_commits, n_def_commits)
        _, cmr_exact_low, cmr_exact_high, cmr_upper_95 = compute_exact_binomial_ci_counts(
            n_missed_commits, n_def_commits
        )
        _, cmr_boot_low, cmr_boot_high = _block_bootstrap_from_indicators(
            np.asarray(boot_ind_all, dtype=int), block_size=5, n_bootstrap=500, rng=np.random.default_rng(42)
        )
    elif threshold_unavailable or abstain_all or budget["valid_selection_commits"] == 0:
        n_def_commits = n_def_app
        n_missed_commits = 0
        cmr = float("nan")
        cmr_ci_low = cmr_ci_high = float("nan")
        cmr_exact_low = cmr_exact_high = cmr_upper_95 = float("nan")
        cmr_boot_low = cmr_boot_high = float("nan")
    else:
        n_def_commits = n_def_app
        n_missed_commits = n_missed_app
        cmr = n_missed_commits / n_def_commits if n_def_commits > 0 else 0.0
        _, cmr_ci_low, cmr_ci_high = compute_wilson_ci_counts(n_missed_commits, n_def_commits)
        _, cmr_exact_low, cmr_exact_high, cmr_upper_95 = compute_exact_binomial_ci_counts(
            n_missed_commits, n_def_commits
        )
        _, cmr_boot_low, cmr_boot_high = _block_bootstrap_from_indicators(
            np.asarray(boot_ind_app, dtype=int), block_size=5, n_bootstrap=500, rng=np.random.default_rng(42)
        )

    cmr_applicable = (
        float("nan")
        if (threshold_unavailable or abstain_all or (not is_retest_all and budget["valid_selection_commits"] == 0))
        else (n_missed_app / n_def_app if n_def_app > 0 else 0.0)
    )
    if n_full_ci_commits == 0 or n_def_full_ci_app == 0 or ((threshold_unavailable or abstain_all) and not is_retest_all):
        cmr_full_ci_applicable = float("nan")
    else:
        cmr_full_ci_applicable = n_missed_full_ci_app / n_def_full_ci_app

    if n_def_cond_static == 0 or ((threshold_unavailable or abstain_all) and not is_retest_all):
        cmr_conditional_static = float("nan")
    else:
        cmr_conditional_static = n_missed_cond_static / n_def_cond_static

    if is_retest_all:
        n_missed_wc = n_missed_all_ci
    elif threshold_unavailable:
        n_missed_wc = n_def_full_universe
    elif abstain_all:
        n_missed_wc = n_def_full_universe
    else:
        n_missed_wc = n_missed_app + n_inapp_def_commits
    cmr_worst_case_full_ci = (
        float("nan")
        if (threshold_unavailable and not is_retest_all)
        else (float(n_missed_wc / n_def_full_universe) if n_def_full_universe > 0 else float("nan"))
    )
    n_sole_unres_total_def = n_inapp_def_commits + n_sole_unres_partial_def
    unresolved_sole_defect_lower_bound = (
        float(n_sole_unres_total_def / n_def_full_universe) if n_def_full_universe > 0 else 0.0
    )

    if len(app_map) == 0:
        split_guarantee_scope = SCOPE_INAPPLICABLE_UNRESOLVED
    elif budget["valid_selection_commits"] == 0 and not is_retest_all:
        split_guarantee_scope = (
            SCOPE_INAPPLICABLE_MISSING_TREE if n_inapp_missing_tree_commits > 0 else SCOPE_INAPPLICABLE_UNRESOLVED
        )
    elif (
        n_inapp_missing_tree_commits == 0
        and n_inapp_unresolved_commits == 0
        and n_cond_commits == 0
        and n_sole_unres_total_def == 0
    ):
        split_guarantee_scope = SCOPE_FULL_CI
    else:
        split_guarantee_scope = SCOPE_CONDITIONAL_STATIC

    full_ci_guarantee_eligible = bool(
        split_guarantee_scope == SCOPE_FULL_CI
        and n_sole_unres_total_def == 0
        and budget["inapplicable_commits"] == 0
    )

    # Indeterminate failing commits: NO confirmed label==1, but at least one actual
    # fail/mixed outcome with label=None (excludes clean unobserved_candidate / current_skipped)
    n_indet_commits = (
        precomputed_n_indet
        if precomputed_n_indet is not None
        else _count_indeterminate_commits(df)
    )

    ttff_stats = (
        compute_ttff_stats(df_selected, eff_dur_col)
        if len(df_selected) > 0
        else {"mean": float("nan"), "median": float("nan"), "p90": float("nan")}
    )
    cond_apfdc = compute_conditional_apfdc(df_selected, eff_dur_col) if len(df_selected) > 0 else float("nan")

    miss_summary, _ = analyze_miss_causes(df, mask_eff, probs_test=probs_vec, app_map=app_map)

    if is_retest_all:
        sel_status_val = "full_ci_reference"
        thr_avail_val = True
    elif threshold_unavailable:
        sel_status_val = "unavailable_threshold"
        thr_avail_val = False
    elif threshold_unavailable or abstain_all or budget["valid_selection_commits"] == 0:
        sel_status_val = SELECTION_ABSTAINED
        thr_avail_val = True
    elif method_name in {"naive_residual", "fixed_0.5", "recently_failed", "threshold_target_recall"} or method_name.startswith("top_"):
        sel_status_val = "independent_baseline"
        thr_avail_val = True
    else:
        sel_status_val = "selected"
        thr_avail_val = True

    return {
        "method": method_name,
        "alpha": alpha,
        "selection_status": sel_status_val,
        "threshold_available": thr_avail_val,
        "fallback_executed": False,
        "cmr": cmr,
        "cmr_applicable": cmr_applicable,
        "cmr_full_ci_applicable": cmr_full_ci_applicable,
        "cmr_conditional_static_subset": cmr_conditional_static,
        "cmr_worst_case_full_ci": cmr_worst_case_full_ci,
        "unresolved_sole_defect_lower_bound": unresolved_sole_defect_lower_bound,
        "guarantee_scope": split_guarantee_scope,
        "full_ci_guarantee_eligible": full_ci_guarantee_eligible,
        "cmr_clopper_pearson_one_sided_upper_95": cmr_upper_95,
        "cmr_clopper_pearson_two_sided_low": cmr_exact_low,
        "cmr_clopper_pearson_two_sided_high": cmr_exact_high,
        "cmr_wilson_two_sided_low": cmr_ci_low,
        "cmr_wilson_two_sided_high": cmr_ci_high,
        "cmr_ci_low": cmr_ci_low,
        "cmr_ci_high": cmr_ci_high,
        "cmr_exact_ci_low": cmr_exact_low,
        "cmr_exact_ci_high": cmr_exact_high,
        "cmr_upper_95": cmr_upper_95,
        "cmr_boot_ci_low": cmr_boot_low,
        "cmr_boot_ci_high": cmr_boot_high,
        "pct_tests_selected": budget["pct_tests_selected"],
        "pct_duration_selected": budget["pct_duration_selected"],
        "pct_duration_saved": budget["pct_duration_saved"],
        "exact_budget_saving": budget["exact_budget_saving"],
        "partial_observed_budget_saving": budget["partial_observed_budget_saving"],
        "duration_coverage": budget["duration_coverage"],
        "budget_saving_on_applicable": budget["budget_saving_on_applicable"],
        "valid_selection_commits": budget["valid_selection_commits"],
        "inapplicable_commits": budget["inapplicable_commits"],
        "abstained_commits": budget["abstained_commits"],
        "confirmed_empty_commits": budget["confirmed_empty_commits"],
        "inapplicable_commit_rate": budget["inapplicable_commit_rate"],
        "unknown_full_ci_runtime_count": budget["unknown_full_ci_runtime_count"],
        "applicable_unknown_runtime_count": budget["applicable_unknown_runtime_count"],
        "n_full_ci_applicable_commits": int(n_full_ci_commits),
        "n_conditional_static_commits": int(n_cond_commits),
        "n_inapplicable_missing_source_tree_commits": int(n_inapp_missing_tree_commits),
        "n_inapplicable_unresolved_inventory_commits": int(n_inapp_unresolved_commits),
        "n_selected_unknown_duration": budget["n_selected_unknown_duration"],
        "pct_selected_unknown_duration": budget["pct_selected_unknown_duration"],
        "n_selected_partial_unknown_duration": budget["n_selected_partial_unknown_duration"],
        "n_total_partial_unknown_duration": budget["n_total_partial_unknown_duration"],
        "total_attempts": budget["total_attempts"],
        "selected_attempts": budget["selected_attempts"],
        "extra_retry_attempts_selected": budget["extra_retry_attempts_selected"],
        "pct_attempts_selected": budget["pct_attempts_selected"],
        "total_test_duration": total_dur_obs,
        "selected_test_duration": sel_dur_obs,
        "n_obs_pairs": int(budget["n_applicable_obs_pairs"]),
        "n_selected_obs_pairs": int(budget["n_selected_applicable_obs_pairs"]),
        "ttff": ttff_stats["mean"],
        "ttff_median": ttff_stats["median"],
        "ttff_p90": ttff_stats["p90"],
        "apfdc": cond_apfdc,
        "conditional_apfdc": cond_apfdc,
        "n_defective_commits": n_def_commits,
        "n_missed_defective_commits": n_missed_commits,
        "n_defective_full_ci_universe": int(n_def_full_universe),
        "n_defective_applicable": int(n_def_app),
        "n_missed_applicable": int(n_missed_app),
        "n_defective_full_ci_applicable": int(n_def_full_ci_app),
        "n_missed_full_ci_applicable": int(n_missed_full_ci_app),
        "n_defective_conditional_static": int(n_def_cond_static),
        "n_missed_conditional_static": int(n_missed_cond_static),
        "n_inapplicable_defective_commits": int(n_inapp_def_commits),
        "n_sole_unresolved_partial_defective_commits": int(n_sole_unres_partial_def),
        "n_missed_worst_case_full_ci": int(n_missed_wc),
        "n_indeterminate_commits": n_indet_commits,
        "miss_missing_from_inventory": miss_summary["miss_missing_from_inventory"],
        "miss_missing_source_tree": miss_summary["miss_missing_source_tree"],
        "miss_unresolved_inventory": miss_summary["miss_unresolved_inventory"],
        "miss_confirmed_config_or_deleted": miss_summary["miss_confirmed_config_or_deleted"],
        "miss_empty_prefix": miss_summary["miss_empty_prefix"],
        "miss_no_prior_history": miss_summary["miss_no_prior_history"],
        "miss_score_below_cutoff": miss_summary["miss_score_below_cutoff"],
        "n_total_pairs": len(df),
        "n_selected": int(mask_eff.sum()),
    }


def compare_all_methods(
    df_test: pd.DataFrame,
    probs_test: np.ndarray,
    threshold_global: float,
    tau_residual: float,
    alpha: float,
    rng: Optional[np.random.Generator] = None,
    duration_col: Optional[str] = None,
    df_val: Optional[pd.DataFrame] = None,
    probs_val: Optional[np.ndarray] = None,
    top_k_budgets: Optional[List[float]] = None,
    threshold_fallback_when_insufficient: Optional[float] = None,
    baseline_cache: Optional[Dict[str, Dict[str, Any]]] = None,
    out_masks: Optional[Dict[str, np.ndarray]] = None,
) -> List[Dict[str, Any]]:
    """Evaluate all methods on the test set for a given alpha."""
    try:
        from .conformal import (
            select_tests_global,
            select_tests_residual_all_commits,
        )
    except ImportError:
        from conformal import (
            select_tests_global,
            select_tests_residual_all_commits,
        )

    eff_dur_col = duration_col if duration_col is not None else (
        "actual_duration_total" if "actual_duration_total" in df_test.columns else "actual_duration"
    )
    duration_col = eff_dur_col

    results: list[Dict[str, Any]] = []
    cand_mask = _candidate_mask(df_test)
    app_map = get_commit_applicability_map(df_test)
    n_indet = _count_indeterminate_commits(df_test)
    if len(df_test) > 0 and "commit_idx" in df_test.columns:
        app_lookup = {k: bool(v.get("is_applicable", True)) for k, v in app_map.items()}
        row_app = np.array(
            [app_lookup.get(int(c) if isinstance(c, (int, np.integer)) else c, True) for c in df_test["commit_idx"].to_numpy()],
            dtype=bool,
        )
    else:
        row_app = np.ones(len(df_test), dtype=bool)
    selectable_app_cand = cand_mask & row_app

    probs_eval = np.where(selectable_app_cand, np.asarray(probs_test, dtype=float), 0.0)

    def _eval_or_cached_baseline(name: str, mask_fn, order_by: str) -> Dict[str, Any]:
        if baseline_cache is not None and name in baseline_cache:
            row = dict(baseline_cache[name])
            row["alpha"] = alpha
            return row
        res = evaluate_selection(
            df_test, mask_fn(), name, alpha, duration_col, order_by=order_by,
            app_map=app_map, precomputed_n_indet=n_indet, probs_arr=probs_eval,
        )
        if baseline_cache is not None:
            baseline_cache[name] = dict(res)
        return res

    # 1. Retest-all (full CI suite references without test selection)
    mask_all = baseline_retest_all(df_test)
    results.append(_eval_or_cached_baseline("retest_all", lambda: mask_all, "default"))
    results.append(_eval_or_cached_baseline("qtf", lambda: mask_all, "qtf"))
    results.append(_eval_or_cached_baseline("latest_fail_cc", lambda: mask_all, "latest_fail_cc"))

    # 2. Global conformal (probability ordering; primary marginal conformal method)
    global_unavail = not np.isfinite(threshold_global)
    if global_unavail:
        # Strict Stage 3.6 abstention: unavailable conformal threshold NEVER triggers 0.0 / all-candidate fallback
        mask_global = np.zeros(len(df_test), dtype=bool)
        g_abstain_all = True
    else:
        sel_global = select_tests_global(df_test, probs_eval, threshold_global, app_map=app_map)
        mask_global = df_test.index.isin(sel_global.index) & selectable_app_cand
        g_abstain_all = False

    if out_masks is not None:
        out_masks["global_conformal"] = mask_global

    results.append(evaluate_selection(
        df_test, mask_global, "global_conformal", alpha, duration_col, order_by="prob",
        threshold_unavailable=global_unavail, abstain_all=g_abstain_all,
        app_map=app_map, precomputed_n_indet=n_indet, probs_arr=probs_eval,
    ))

    # 3. Global conformal (cost-aware p/duration & QTF orderings)
    results.append(evaluate_selection(
        df_test, mask_global, "global_conformal_cost_aware", alpha, duration_col, order_by="cost_aware",
        threshold_unavailable=global_unavail, abstain_all=g_abstain_all,
        app_map=app_map, precomputed_n_indet=n_indet, probs_arr=probs_eval,
    ))
    results.append(evaluate_selection(
        df_test, mask_global, "global_conformal_qtf", alpha, duration_col, order_by="qtf",
        threshold_unavailable=global_unavail, abstain_all=g_abstain_all,
        app_map=app_map, precomputed_n_indet=n_indet, probs_arr=probs_eval,
    ))

    # 4. Residual risk conformal (probability ordering; strictly within applicable candidate inventory)
    tau_unavail = not np.isfinite(tau_residual)
    if tau_unavail:
        # Strict Stage 3.6 abstention: unavailable conformal tau NEVER triggers 0.0 / all-candidate fallback
        mask_residual = np.zeros(len(df_test), dtype=bool)
        r_abstain_all = True
    else:
        sel_res = select_tests_residual_all_commits(df_test, probs_eval, tau_residual, app_map=app_map)
        mask_residual = df_test.index.isin(sel_res.index) & selectable_app_cand
        r_abstain_all = False

    if out_masks is not None:
        out_masks["residual_risk"] = mask_residual

    results.append(evaluate_selection(
        df_test, mask_residual, "residual_risk", alpha, duration_col, order_by="prob",
        threshold_unavailable=tau_unavail, abstain_all=r_abstain_all,
        app_map=app_map, precomputed_n_indet=n_indet, probs_arr=probs_eval,
    ))

    # 5. Residual risk conformal (cost-aware ordering)
    results.append(evaluate_selection(
        df_test, mask_residual, "residual_risk_cost_aware", alpha, duration_col, order_by="cost_aware",
        threshold_unavailable=tau_unavail, abstain_all=r_abstain_all,
        app_map=app_map, precomputed_n_indet=n_indet, probs_arr=probs_eval,
    ))

    # 6. Naive residual risk (tau = alpha)
    sel_naive = select_tests_residual_all_commits(df_test, probs_eval, alpha, app_map=app_map)
    mask_naive = df_test.index.isin(sel_naive.index) & selectable_app_cand
    results.append(evaluate_selection(
        df_test, mask_naive, "naive_residual", alpha, duration_col, order_by="prob",
        app_map=app_map, precomputed_n_indet=n_indet, probs_arr=probs_eval,
    ))

    # 7. Fixed threshold 0.5
    results.append(_eval_or_cached_baseline(
        "fixed_0.5",
        lambda: baseline_fixed_threshold(df_test, probs_eval, threshold=0.5) & selectable_app_cand,
        "prob",
    ))

    # 8. Top-k%
    if top_k_budgets is None:
        top_k_budgets = [0.10, 0.30, 0.50]
    for k_pct in top_k_budgets:
        label = f"top_{int(k_pct*100)}pct"
        results.append(_eval_or_cached_baseline(
            label,
            lambda kp=k_pct: baseline_top_k_pct(df_test, probs_eval, kp) & selectable_app_cand,
            "prob",
        ))

    # 9. Random matched budget (matches global conformal, random execution order)
    mask_rand = baseline_random_matched_budget(df_test, mask_global, rng=rng) & selectable_app_cand
    results.append(evaluate_selection(
        df_test, mask_rand, "random_matched", alpha, duration_col, order_by="random", rng=rng,
        threshold_unavailable=global_unavail, abstain_all=g_abstain_all,
        app_map=app_map, precomputed_n_indet=n_indet, probs_arr=probs_eval,
    ))

    # 10. Recently failed (ordered by recency of failure)
    results.append(_eval_or_cached_baseline(
        "recently_failed",
        lambda: baseline_recently_failed(df_test) & selectable_app_cand,
        "recently_failed",
    ))

    # 11. Threshold by target recall (if validation set provided)
    if df_val is not None and probs_val is not None:
        mask_tgt = baseline_threshold_target_recall(
            df_val, probs_val, df_test, probs_eval, target_recall=1.0 - alpha
        ) & selectable_app_cand
        results.append(evaluate_selection(
            df_test, mask_tgt, "threshold_target_recall", alpha, duration_col, order_by="prob",
            app_map=app_map, precomputed_n_indet=n_indet, probs_arr=probs_eval,
        ))

    return results

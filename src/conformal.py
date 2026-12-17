"""
conformal.py — Change-Level Conformal Prediction (v2)
=====================================================
Implements:
  1. Global conformal threshold (λ) with CMR guarantee ≤ α
  2. Residual-risk adaptive rule with proper conformal τ calibration
  3. Deterministic tie-breaking for reproducibility
  4. Cost-aware ordering (p̂ / duration)
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from typing import Any, Dict, List, Optional, Tuple

try:
    from .static_inventory import (
        COMMIT_STATUS_COMPLETE,
        COMMIT_STATUS_PARTIAL,
        COMMIT_STATUS_UNRESOLVED,
        COMPLETENESS_COMPLETE,
        COMPLETENESS_EXPLICIT_MANIFEST,
        INAPPLICABLE_SCOPES,
        SCOPE_CONDITIONAL_STATIC,
        SCOPE_FULL_CI,
        SCOPE_INAPPLICABLE_MISSING_TREE,
        SCOPE_INAPPLICABLE_UNRESOLVED,
        SELECTION_ABSTAINED,
        SELECTION_CONDITIONAL,
        SELECTION_CONFIRMED_EMPTY,
        SELECTION_SELECTED,
        SELECTION_UNAVAILABLE_THRESHOLD,
        STATUS_UNRESOLVED_INVENTORY,
        classify_commit_inventory_applicability,
    )
except ImportError:
    from static_inventory import (
        COMMIT_STATUS_COMPLETE,
        COMMIT_STATUS_PARTIAL,
        COMMIT_STATUS_UNRESOLVED,
        COMPLETENESS_COMPLETE,
        COMPLETENESS_EXPLICIT_MANIFEST,
        INAPPLICABLE_SCOPES,
        SCOPE_CONDITIONAL_STATIC,
        SCOPE_FULL_CI,
        SCOPE_INAPPLICABLE_MISSING_TREE,
        SCOPE_INAPPLICABLE_UNRESOLVED,
        SELECTION_ABSTAINED,
        SELECTION_CONDITIONAL,
        SELECTION_CONFIRMED_EMPTY,
        SELECTION_SELECTED,
        SELECTION_UNAVAILABLE_THRESHOLD,
        STATUS_UNRESOLVED_INVENTORY,
        classify_commit_inventory_applicability,
    )


# ---------------------------------------------------------------------------
# Deterministic tie-breaking
# ---------------------------------------------------------------------------

def inspect_commit_applicability(
    df_commit: pd.DataFrame,
    commit_meta: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Classify commit-level inventory completeness, applicability, and guarantee scope.

    Legacy synthetic DataFrames without commit-inventory metadata columns or
    ``commit_inventory_metadata`` remain applicable by default so pre-Stage-3.4
    synthetic unit tests keep exact behavior.
    """
    if commit_meta is None:
        meta_attr = df_commit.attrs.get("commit_inventory_metadata")
        if isinstance(meta_attr, dict) and len(meta_attr) > 0:
            if len(df_commit) > 0 and "commit" in df_commit.columns and df_commit["commit"].notna().any():
                c_sha = str(df_commit["commit"].dropna().iloc[0])
                if c_sha in meta_attr and isinstance(meta_attr[c_sha], dict):
                    commit_meta = meta_attr[c_sha]
            if commit_meta is None and len(df_commit) > 0 and "commit_idx" in df_commit.columns and df_commit["commit_idx"].notna().any():
                cid_val = int(df_commit["commit_idx"].dropna().iloc[0])
                for m_info in meta_attr.values():
                    if isinstance(m_info, dict) and m_info.get("commit_idx") == cid_val:
                        commit_meta = m_info
                        break
            if commit_meta is None:
                if len(meta_attr) == 1:
                    first_val = next(iter(meta_attr.values()))
                    if isinstance(first_val, dict):
                        commit_meta = first_val
                elif len(df_commit) == 0:
                    # Multiple commits carried in attrs on a 0-row slice: block false applicability
                    # if any commit in metadata is unresolved, partial, or missing source tree.
                    for m_info in meta_attr.values():
                        if not isinstance(m_info, dict):
                            continue
                        if (
                            (m_info.get("source_tree_available") is False)
                            or (str(m_info.get("commit_inventory_status", "")) in {COMMIT_STATUS_UNRESOLVED, COMMIT_STATUS_PARTIAL})
                        ):
                            commit_meta = m_info
                            break
                    if commit_meta is None:
                        first_val = next(iter(meta_attr.values()))
                        if isinstance(first_val, dict):
                            commit_meta = first_val

    has_src_col = "source_tree_available" in df_commit.columns
    has_status_col = "commit_inventory_status" in df_commit.columns
    has_comp_col = "inventory_completeness" in df_commit.columns
    has_reason_col = "inventory_unresolved_reason" in df_commit.columns

    src_avail: Optional[bool] = None
    inv_stat: Optional[str] = None
    comp: Optional[str] = None
    reason_str = ""

    if has_src_col and len(df_commit) > 0 and df_commit["source_tree_available"].notna().any():
        src_avail = bool(df_commit["source_tree_available"].dropna().iloc[0])
    elif commit_meta is not None and "source_tree_available" in commit_meta:
        src_avail = bool(commit_meta["source_tree_available"])

    if has_status_col and len(df_commit) > 0 and df_commit["commit_inventory_status"].notna().any():
        inv_stat = str(df_commit["commit_inventory_status"].dropna().iloc[0])
    elif commit_meta is not None and "commit_inventory_status" in commit_meta:
        inv_stat = str(commit_meta["commit_inventory_status"])

    if has_comp_col and len(df_commit) > 0 and df_commit["inventory_completeness"].notna().any():
        comp = str(df_commit["inventory_completeness"].dropna().iloc[0])
    elif commit_meta is not None and "inventory_completeness" in commit_meta:
        comp = str(commit_meta["inventory_completeness"])

    if has_reason_col and len(df_commit) > 0 and df_commit["inventory_unresolved_reason"].notna().any():
        reason_str = str(df_commit["inventory_unresolved_reason"].dropna().iloc[0])
    elif commit_meta is not None:
        reason_str = str(commit_meta.get("inventory_unresolved_reason", ""))

    if src_avail is None and inv_stat is None and comp is None:
        if len(df_commit) == 0:
            return {
                "source_tree_available": None,
                "commit_inventory_status": COMMIT_STATUS_UNRESOLVED,
                "inventory_completeness": "unresolved",
                "inventory_unresolved_reason": "empty_dataframe_without_inventory_metadata",
                "guarantee_scope": SCOPE_INAPPLICABLE_UNRESOLVED,
                "is_applicable": False,
                "is_confirmed_empty": False,
                "default_selection_status": SELECTION_ABSTAINED,
                "legacy_untagged": True,
                "n_cand_rows": 0,
            }
        cand_mask = _effective_candidate_mask(df_commit)
        n_cand = int(cand_mask.sum())
        has_noncand = bool((~cand_mask).any())
        return {
            "source_tree_available": None,
            "commit_inventory_status": COMMIT_STATUS_COMPLETE,
            "inventory_completeness": COMPLETENESS_COMPLETE,
            "inventory_unresolved_reason": "",
            "guarantee_scope": SCOPE_CONDITIONAL_STATIC if has_noncand else SCOPE_FULL_CI,
            "is_applicable": True,
            "is_confirmed_empty": False,
            "default_selection_status": SELECTION_CONDITIONAL if has_noncand else SELECTION_SELECTED,
            "legacy_untagged": True,
            "n_cand_rows": n_cand,
        }

    # On a 0-row commit slice, an empty candidate set under partial_static_inventory cannot
    # be evaluated as confirmed_empty and must abstain cleanly.
    n_cand_rows = (
        int(_effective_candidate_mask(df_commit).sum())
        if len(df_commit) > 0
        else (
            0
            if str(inv_stat or "").strip() == COMMIT_STATUS_PARTIAL
            else int(commit_meta.get("n_static_included", 0) if commit_meta else 0)
        )
    )
    reasons = [r for r in reason_str.split(";") if r] if reason_str else []
    n_unres_diag = int(commit_meta.get("n_unresolved_candidates", 0)) if commit_meta else 0
    if "candidate_inventory_status" in df_commit.columns and len(df_commit) > 0:
        n_unres_diag = max(
            n_unres_diag,
            int((df_commit["candidate_inventory_status"] == STATUS_UNRESOLVED_INVENTORY).sum()),
        )
    cls = classify_commit_inventory_applicability(
        source_tree_available=src_avail,
        commit_inventory_status=inv_stat,
        n_included_candidates=n_cand_rows,
        uncertainty_reasons=reasons,
        n_unresolved_records=n_unres_diag,
        is_explicit_manifest=(comp == COMPLETENESS_EXPLICIT_MANIFEST),
    )
    cls["legacy_untagged"] = False
    cls["n_cand_rows"] = n_cand_rows
    return cls


def get_commit_applicability_map(df: pd.DataFrame) -> Dict[Any, Dict[str, Any]]:
    """Return commit-level applicability classification per ``commit_idx`` (including 0-row commits)."""
    meta_attr = dict(df.attrs.get("commit_inventory_metadata", {}))
    meta_by_cid: Dict[int, Dict[str, Any]] = {}
    for _, minfo in meta_attr.items():
        if "commit_idx" in minfo:
            meta_by_cid[int(minfo["commit_idx"])] = dict(minfo)

    by_cid: Dict[Any, Dict[str, Any]] = {}
    if len(df) > 0 and "commit_idx" in df.columns:
        has_src_col = "source_tree_available" in df.columns
        has_stat_col = "commit_inventory_status" in df.columns
        has_comp_col = "inventory_completeness" in df.columns
        has_reas_col = "inventory_unresolved_reason" in df.columns
        has_cand_col = "in_candidate_inventory" in df.columns
        has_c_inv_col = "candidate_inventory_status" in df.columns
        has_commit_col = "commit" in df.columns

        cid_raw = df["commit_idx"].to_numpy()
        n_rows = len(cid_raw)
        cand_arr = (
            df["in_candidate_inventory"].fillna(False).to_numpy(dtype=np.int64, copy=False)
            if has_cand_col
            else np.ones(n_rows, dtype=np.int64)
        )
        noncand_arr = 1 - cand_arr
        unres_arr = (
            (df["candidate_inventory_status"].to_numpy() == STATUS_UNRESOLVED_INVENTORY).astype(np.int64)
            if has_c_inv_col
            else np.zeros(n_rows, dtype=np.int64)
        )
        src_arr = df["source_tree_available"].to_numpy() if has_src_col else None
        stat_arr = df["commit_inventory_status"].to_numpy() if has_stat_col else None
        comp_arr = df["inventory_completeness"].to_numpy() if has_comp_col else None
        reas_arr = df["inventory_unresolved_reason"].to_numpy() if has_reas_col else None
        commit_arr = df["commit"].to_numpy() if has_commit_col else None

        order = np.argsort(cid_raw, kind="mergesort")
        cid_sorted = cid_raw[order]
        is_new = np.empty(n_rows, dtype=bool)
        is_new[0] = True
        if n_rows > 1:
            is_new[1:] = cid_sorted[1:] != cid_sorted[:-1]
        starts = np.flatnonzero(is_new)
        ends = np.empty(len(starts), dtype=np.int64)
        ends[:-1] = starts[1:]
        ends[-1] = n_rows

        cand_sums = np.add.reduceat(cand_arr[order], starts)
        noncand_sums = np.add.reduceat(noncand_arr[order], starts)
        unres_sums = np.add.reduceat(unres_arr[order], starts)

        for g_idx, st in enumerate(starts):
            pos0 = int(order[st])
            cid = cid_sorted[st]
            cid_key = int(cid) if isinstance(cid, (int, np.integer)) else cid
            cmeta = meta_by_cid.get(int(cid)) if isinstance(cid, (int, np.integer)) else None

            raw_src = src_arr[pos0] if src_arr is not None else None
            src_avail = raw_src if (has_src_col and pd.notna(raw_src)) else (cmeta.get("source_tree_available") if cmeta else None)

            raw_stat = stat_arr[pos0] if stat_arr is not None else None
            inv_stat = str(raw_stat) if (has_stat_col and pd.notna(raw_stat)) else (str(cmeta["commit_inventory_status"]) if cmeta and "commit_inventory_status" in cmeta else None)

            raw_comp = comp_arr[pos0] if comp_arr is not None else None
            comp = str(raw_comp) if (has_comp_col and pd.notna(raw_comp)) else (str(cmeta["inventory_completeness"]) if cmeta and "inventory_completeness" in cmeta else None)

            raw_reas = reas_arr[pos0] if reas_arr is not None else None
            reas = str(raw_reas) if (has_reas_col and pd.notna(raw_reas)) else (str(cmeta.get("inventory_unresolved_reason", "")) if cmeta else "")

            n_cand = int(cand_sums[g_idx])
            if src_avail is None and inv_stat is None and comp is None:
                has_noncand = bool(int(noncand_sums[g_idx]) > 0)
                info = {
                    "source_tree_available": None,
                    "commit_inventory_status": COMMIT_STATUS_COMPLETE,
                    "inventory_completeness": COMPLETENESS_COMPLETE,
                    "inventory_unresolved_reason": "",
                    "guarantee_scope": SCOPE_CONDITIONAL_STATIC if has_noncand else SCOPE_FULL_CI,
                    "is_applicable": True,
                    "is_confirmed_empty": False,
                    "default_selection_status": SELECTION_CONDITIONAL if has_noncand else SELECTION_SELECTED,
                    "legacy_untagged": True,
                    "n_cand_rows": n_cand,
                }
            else:
                reasons = [r for r in reas.split(";") if r] if reas else []
                n_unres_diag = max(
                    int(cmeta.get("n_unresolved_candidates", 0)) if cmeta else 0,
                    int(unres_sums[g_idx]),
                )
                info = classify_commit_inventory_applicability(
                    source_tree_available=bool(src_avail) if src_avail is not None else None,
                    commit_inventory_status=inv_stat,
                    n_included_candidates=n_cand,
                    uncertainty_reasons=reasons,
                    n_unresolved_records=n_unres_diag,
                    is_explicit_manifest=(comp == COMPLETENESS_EXPLICIT_MANIFEST),
                )
                info["legacy_untagged"] = False
                info["n_cand_rows"] = n_cand

            info["commit_idx"] = cid_key
            raw_commit = commit_arr[pos0] if commit_arr is not None else None
            if has_commit_col and pd.notna(raw_commit):
                info["commit"] = str(raw_commit)
            elif cmeta and "commit" in cmeta:
                info["commit"] = str(cmeta["commit"])
            by_cid[cid_key] = info

    # Ensure 0-row commits carried via commit_inventory_metadata remain represented!
    for cid_key, cmeta in sorted(meta_by_cid.items()):
        if cid_key not in by_cid:
            src_avail = bool(cmeta["source_tree_available"]) if "source_tree_available" in cmeta else None
            inv_stat = str(cmeta["commit_inventory_status"]) if "commit_inventory_status" in cmeta else None
            comp = str(cmeta["inventory_completeness"]) if "inventory_completeness" in cmeta else None
            reason_str = str(cmeta.get("inventory_unresolved_reason", ""))
            n_cand_rows = 0 if str(inv_stat or "").strip() == COMMIT_STATUS_PARTIAL else int(cmeta.get("n_static_included", 0))
            reasons = [r for r in reason_str.split(";") if r] if reason_str else []
            n_unres_diag = int(cmeta.get("n_unresolved_candidates", 0))
            info = classify_commit_inventory_applicability(
                source_tree_available=src_avail,
                commit_inventory_status=inv_stat,
                n_included_candidates=n_cand_rows,
                uncertainty_reasons=reasons,
                n_unresolved_records=n_unres_diag,
                is_explicit_manifest=(comp == COMPLETENESS_EXPLICIT_MANIFEST),
            )
            info["legacy_untagged"] = False
            info["n_cand_rows"] = n_cand_rows
            info["commit_idx"] = cid_key
            info["commit"] = str(cmeta.get("commit", cid_key))
            by_cid[cid_key] = info

    return by_cid


def _effective_candidate_mask(df: pd.DataFrame) -> np.ndarray:
    """Boolean mask of tests present in the pre-execution candidate inventory.

    If ``in_candidate_inventory`` is absent (legacy callers / unit tests),
    all rows are treated as selectable candidates.
    """
    if "in_candidate_inventory" in df.columns:
        return df["in_candidate_inventory"].fillna(False).astype(bool).values
    return np.ones(len(df), dtype=bool)


def _deterministic_sort(
    df: pd.DataFrame,
    probs: np.ndarray,
) -> pd.DataFrame:
    """Sort by ``(-prob, test_name)`` for deterministic ordering, placing any
    non-candidate rows (``in_candidate_inventory == False``) strictly after
    selectable candidates.

    Used in **both** calibration and test-time selection so that
    ties (common after isotonic regression) are always broken
    identically.
    """
    df = df.copy()
    cand_mask = _effective_candidate_mask(df)
    df["_prob"] = np.where(cand_mask, np.asarray(probs, dtype=float), 0.0)
    df["_cand_sort"] = cand_mask.astype(int)
    df["_sort_key"] = df["testName"].astype(str) if "testName" in df.columns else ""
    df = df.sort_values(
        ["_cand_sort", "_prob", "_sort_key"],
        ascending=[False, False, True],
    )
    return df


# ---------------------------------------------------------------------------
# 1.  Global Conformal Threshold
# ---------------------------------------------------------------------------

def compute_conformal_scores(
    df: pd.DataFrame,
    probs: np.ndarray,
    return_metadata: bool = False,
    app_map: Optional[Dict[Any, Dict[str, Any]]] = None,
) -> Any:
    """Non-conformity scores for applicable defective commits in calibration set.

    For each applicable defective commit *c*:
        ``S_c = max_{i ∈ Failed(c)} p̂_{c,i}``

    Stage 3.4 fix:
    - Commits whose inventory itself is unresolved (``commit_inventory_unresolved``
      or ``source_tree_available == False``, e.g. missing Git trees) are NEVER
      assigned an artificial ``S_c = 0.0`` and are EXCLUDED from the ordinary
      calibration sample, with explicit counts recorded in metadata.
    - Legacy synthetic DataFrames without commit-level inventory metadata retain
      their previous behavior.
    """
    cand_mask = _effective_candidate_mask(df)
    probs_eff = np.where(cand_mask, np.asarray(probs, dtype=float), 0.0)
    if app_map is None:
        app_map = get_commit_applicability_map(df)

    scores: List[float] = []
    n_def_total = 0
    n_def_valid = 0
    n_def_excluded_unresolved = 0
    n_def_excluded_missing_tree = 0
    n_def_partial = 0
    n_def_sole_unresolved_partial = 0
    excluded_commit_shas: List[str] = []
    excluded_commit_indices: List[Any] = []

    if len(df) > 0 and "commit_idx" in df.columns:
        labels = df["label"].to_numpy()
        fail_pos = np.flatnonzero(labels == 1)
        if len(fail_pos) > 0:
            fail_cids = df["commit_idx"].to_numpy()[fail_pos]
            order = np.argsort(fail_cids, kind="mergesort")
            fail_pos_s = fail_pos[order]
            fail_cids_s = fail_cids[order]
            is_new = np.empty(len(fail_cids_s), dtype=bool)
            is_new[0] = True
            if len(fail_cids_s) > 1:
                is_new[1:] = fail_cids_s[1:] != fail_cids_s[:-1]
            starts = np.flatnonzero(is_new)
            ends = np.empty(len(starts), dtype=np.int64)
            ends[:-1] = starts[1:]
            ends[-1] = len(fail_cids_s)

            has_commit_col = "commit" in df.columns
            commit_vals = df["commit"].to_numpy() if has_commit_col else None
            has_c_inv_col = "candidate_inventory_status" in df.columns
            c_inv_vals = df["candidate_inventory_status"].to_numpy() if has_c_inv_col else None

            for g_i in range(len(starts)):
                s_i, e_i = int(starts[g_i]), int(ends[g_i])
                grp_pos = fail_pos_s[s_i:e_i]
                commit_idx = fail_cids_s[s_i]
                n_def_total += 1
                cid_key = int(commit_idx) if isinstance(commit_idx, (int, np.integer)) else commit_idx
                c_app = app_map.get(cid_key)
                if c_app is None:
                    c_app = inspect_commit_applicability(df.loc[df["commit_idx"] == commit_idx])
                c_sha = str(c_app.get("commit", commit_vals[grp_pos[0]] if has_commit_col else cid_key))

                if not c_app["is_applicable"]:
                    n_def_excluded_unresolved += 1
                    if c_app["guarantee_scope"] == SCOPE_INAPPLICABLE_MISSING_TREE:
                        n_def_excluded_missing_tree += 1
                    excluded_commit_indices.append(cid_key)
                    excluded_commit_shas.append(c_sha)
                    continue

                if c_app["commit_inventory_status"] == COMMIT_STATUS_PARTIAL:
                    n_def_partial += 1
                    cand_failed = cand_mask[grp_pos]
                    if (
                        not np.any(cand_failed)
                        and c_inv_vals is not None
                        and bool(np.all(c_inv_vals[grp_pos] == STATUS_UNRESOLVED_INVENTORY))
                    ):
                        n_def_sole_unresolved_partial += 1

                n_def_valid += 1
                scores.append(float(np.max(probs_eff[grp_pos])))

    arr = np.array(scores, dtype=float)
    if not return_metadata:
        return arr

    if n_def_valid == 0 and n_def_excluded_unresolved > 0:
        cal_scope = (
            SCOPE_INAPPLICABLE_MISSING_TREE
            if n_def_excluded_missing_tree == n_def_excluded_unresolved
            else SCOPE_INAPPLICABLE_UNRESOLVED
        )
    elif n_def_partial > 0:
        cal_scope = SCOPE_CONDITIONAL_STATIC
    elif n_def_excluded_unresolved > 0:
        cal_scope = SCOPE_CONDITIONAL_STATIC
    else:
        has_partial_any = any(
            v["commit_inventory_status"] == COMMIT_STATUS_PARTIAL
            for v in app_map.values()
        )
        cal_scope = SCOPE_CONDITIONAL_STATIC if has_partial_any else SCOPE_FULL_CI

    meta = {
        "n_def_conf_calib_total": int(n_def_total),
        "n_def_conf_calib_valid": int(n_def_valid),
        "n_def_conf_calib_excluded_unresolved": int(n_def_excluded_unresolved),
        "n_def_conf_calib_excluded_missing_tree": int(n_def_excluded_missing_tree),
        "n_def_conf_calib_partial": int(n_def_partial),
        "n_def_conf_sole_unresolved": int(n_def_excluded_unresolved + n_def_sole_unresolved_partial),
        "excluded_unresolved_commit_indices": excluded_commit_indices,
        "excluded_unresolved_commit_shas": excluded_commit_shas,
        "calibration_scope": cal_scope,
    }
    return arr, meta


def compute_global_threshold(scores: np.ndarray, alpha: float) -> float:
    """Conformal threshold λ with ⌊α(n+1)⌋ correction.

    Parameters
    ----------
    scores : conformal scores from defective calibration commits
    alpha  : allowed miss rate (must satisfy 0 < alpha < 1)

    Returns
    -------
    lambda_ : float threshold

    Raises
    ------
    ValueError
        If alpha is not in (0, 1), scores is empty, or scores contain
        non-finite values.
    """
    if not (0 < alpha < 1):
        raise ValueError(f"alpha must be in (0, 1), got {alpha!r}")
    scores = np.asarray(scores, dtype=float)
    if scores.size == 0:
        raise ValueError("scores is empty; cannot compute conformal threshold")
    if not np.all(np.isfinite(scores)):
        raise ValueError("scores contains NaN or Inf values")

    scores_sorted = np.sort(scores)
    n = len(scores_sorted)
    k = int(np.floor(alpha * (n + 1)))

    if k < 1:
        return 0.0
    if k > n:
        return float(scores_sorted[-1])

    return float(scores_sorted[k - 1])


def calibrate_global_conformal(
    df: pd.DataFrame,
    probs: np.ndarray,
    alpha: float,
    app_map: Optional[Dict[Any, Dict[str, Any]]] = None,
    precomputed_scores: Optional[Tuple[np.ndarray, Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    """Applicability-aware global conformal calibration.

    Never fabricates ``S_c = 0.0`` for ``commit_inventory_unresolved`` commits and
    never hides insufficient calibration sample size behind an artificial numeric
    threshold: when ``n_valid == 0`` or ``floor(alpha * (n_valid + 1)) < 1``,
    ``threshold`` is ``NaN`` and ``threshold_available`` is ``False``.
    """
    if not (0 < alpha < 1):
        raise ValueError(f"alpha must be in (0, 1), got {alpha!r}")
    probs_arr = np.asarray(probs, dtype=float)
    if probs_arr.size == 0:
        raise ValueError("probs is empty; cannot calibrate global threshold")
    if not np.all(np.isfinite(probs_arr)):
        raise ValueError("probs contains NaN or Inf values")

    if precomputed_scores is not None:
        scores, meta = precomputed_scores
    else:
        scores, meta = compute_conformal_scores(df, probs_arr, return_metadata=True, app_map=app_map)
    n_valid = int(scores.size)
    min_n = int(np.ceil(1.0 / alpha) - 1)
    k = int(np.floor(alpha * (n_valid + 1))) if n_valid > 0 else 0

    if n_valid == 0:
        threshold = float("nan")
        threshold_available = False
        cal_status = (
            "unavailable_all_unresolved"
            if meta["n_def_conf_calib_excluded_unresolved"] > 0
            else "unavailable_no_valid_calibration_samples"
        )
    elif k < 1:
        threshold = float("nan")
        threshold_available = False
        cal_status = (
            "unavailable_insufficient_after_unresolved_exclusion"
            if meta["n_def_conf_calib_excluded_unresolved"] > 0
            else "unavailable_insufficient_calibration_samples"
        )
    else:
        scores_sorted = np.sort(scores)
        idx = min(k, n_valid) - 1
        threshold = float(scores_sorted[idx])
        threshold_available = True
        cal_status = (
            "ok_with_unresolved_exclusions"
            if meta["n_def_conf_calib_excluded_unresolved"] > 0
            else "ok"
        )

    out = dict(meta)
    out.update({
        "alpha": float(alpha),
        "scores": scores,
        "min_def_conf_nonzero": min_n,
        "quantile_index_k": k,
        "threshold": threshold,
        "threshold_available": threshold_available,
        "sufficient_for_nonzero_threshold": bool(n_valid >= min_n and n_valid > 0),
        "calibration_status": cal_status,
        "conf_score_min": float(np.min(scores)) if n_valid > 0 else float("nan"),
        "conf_score_median": float(np.median(scores)) if n_valid > 0 else float("nan"),
    })
    return out


def select_tests_global(
    df: pd.DataFrame,
    probs: np.ndarray,
    threshold: float,
    app_map: Optional[Dict[Any, Dict[str, Any]]] = None,
) -> pd.DataFrame:
    """Select candidate tests with p̂ >= threshold on applicable commits only."""
    cand_mask = _effective_candidate_mask(df)
    probs_eff = np.where(cand_mask, np.asarray(probs, dtype=float), 0.0)
    if app_map is None:
        app_map = get_commit_applicability_map(df)
    decisions: Dict[Any, Dict[str, Any]] = {}

    if not np.isfinite(threshold):
        for cid, info in app_map.items():
            decisions[cid] = {
                **info,
                "selection_status": SELECTION_UNAVAILABLE_THRESHOLD if info["is_applicable"] else SELECTION_ABSTAINED,
                "residual_risk": float("nan"),
            }
        empty_out = df.iloc[:0].copy()
        empty_out["_prob"] = np.array([], dtype=float)
        empty_out.attrs["commit_decisions"] = decisions
        empty_out.attrs["threshold_available"] = False
        empty_out.attrs["selection_status"] = SELECTION_UNAVAILABLE_THRESHOLD
        return empty_out

    row_app = np.ones(len(df), dtype=bool)
    if len(df) > 0 and "commit_idx" in df.columns:
        row_cids = df["commit_idx"].to_numpy()
        app_lookup = {k: bool(v.get("is_applicable", True)) for k, v in app_map.items()}
        row_app = np.array(
            [app_lookup.get(int(c) if isinstance(c, (int, np.integer)) else c, True) for c in row_cids],
            dtype=bool,
        )

    for cid, info in app_map.items():
        if not info["is_applicable"]:
            sel_stat = SELECTION_ABSTAINED
        elif info["is_confirmed_empty"]:
            sel_stat = SELECTION_CONFIRMED_EMPTY
        else:
            sel_stat = info["default_selection_status"]
        decisions[cid] = {**info, "selection_status": sel_stat}

    sel_mask = (probs_eff >= threshold) & cand_mask & row_app
    selected = df.loc[sel_mask].copy()
    selected["_prob"] = probs_eff[sel_mask]
    selected.attrs["commit_decisions"] = decisions
    selected.attrs["threshold_available"] = True
    if not app_map:
        sel_stat_top = SELECTION_ABSTAINED if len(df) == 0 else SELECTION_SELECTED
    elif all(not info["is_applicable"] for info in app_map.values()):
        sel_stat_top = SELECTION_ABSTAINED
    elif all(info.get("is_confirmed_empty", False) for info in app_map.values()):
        sel_stat_top = SELECTION_CONFIRMED_EMPTY
    elif any(info["default_selection_status"] == SELECTION_CONDITIONAL for info in app_map.values()):
        sel_stat_top = SELECTION_CONDITIONAL
    else:
        sel_stat_top = SELECTION_SELECTED
    selected.attrs["selection_status"] = sel_stat_top
    return selected


# ---------------------------------------------------------------------------
# 2.  Residual-Risk Adaptive Rule
# ---------------------------------------------------------------------------

def _residual_risk(probs_sorted_desc: np.ndarray, j: int) -> float:
    """R(j) = 1 − ∏_{i>j} (1 − p̂_{(i)})

    Probability that at least one of the remaining (not-yet-selected)
    tests would fail.  *j* is the number of tests already selected
    (0-based prefix length).
    """
    remaining = probs_sorted_desc[j:]
    if len(remaining) == 0:
        return 0.0
    remaining_clipped = np.clip(remaining, 0.0, 1.0 - 1e-12)
    log_prod = np.sum(np.log1p(-remaining_clipped))
    return float(1.0 - np.exp(log_prod))


def _find_residual_cutoff_exact(ps: np.ndarray, tau: float) -> Tuple[int, float]:
    """Find smallest j in [1..len(ps)] with _residual_risk(ps, j) < tau in O(K).

    Uses reverse cumulative sum of log(1 - p) to locate the boundary, then verifies
    exact forward ``np.sum(log_1mp[j:])`` around the boundary so floating-point
    decisions and returned residual risk match the O(K^2) loop bit-for-bit.
    """
    n = len(ps)
    if n == 0:
        return 0, 0.0
    clipped = np.clip(ps, 0.0, 1.0 - 1e-12)
    log_1mp = np.log1p(-clipped)

    # Suffix sum rev_log[j] = sum_{i=j}^{n-1} log_1mp[i] for j in [0..n-1]
    rev_log = np.cumsum(log_1mp[::-1])[::-1]
    # Note: r_approx[j-1] corresponds to j in [1..n-1]
    if n > 1:
        r_approx = 1.0 - np.exp(rev_log[1:])
        hits = np.flatnonzero(r_approx < (tau + 1e-10))
        j_start = max(1, int(hits[0]) + 1 - 2) if len(hits) > 0 else max(1, n - 2)
    else:
        j_start = 1

    # Walk backward if needed (in case rev_log slightly overestimated near boundary)
    while j_start > 1:
        r_prev = float(1.0 - np.exp(np.sum(log_1mp[j_start - 1 :]))) if (j_start - 1) < n else 0.0
        if r_prev < tau:
            j_start -= 1
        else:
            break

    cutoff = n
    res_risk = 0.0
    for j in range(j_start, n + 1):
        r = 0.0 if j >= n else float(1.0 - np.exp(np.sum(log_1mp[j:])))
        if r < tau:
            cutoff = j
            res_risk = r
            break
    return cutoff, res_risk


def compute_residual_risk_samples(
    df: pd.DataFrame,
    probs: np.ndarray,
    app_map: Optional[Dict[Any, Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    """Compute per-commit residual-risk calibration samples once (alpha-independent)."""
    cand_mask = _effective_candidate_mask(df)
    probs_eff = np.where(cand_mask, np.asarray(probs, dtype=float), 0.0)
    if app_map is None:
        app_map = get_commit_applicability_map(df)

    n_def_total = 0
    n_def_excluded_unresolved = 0
    residual_risks: list[float] = []

    if len(df) > 0 and "commit_idx" in df.columns:
        labels = df["label"].to_numpy()
        fail_cids = np.unique(df["commit_idx"].to_numpy()[labels == 1])
        n_def_total = int(len(fail_cids))
        if n_def_total > 0:
            cid_arr = df["commit_idx"].to_numpy()
            def_mask = np.isin(cid_arr, fail_cids)
            def_pos = np.flatnonzero(def_mask)
            def_df = pd.DataFrame({
                "_cid": cid_arr[def_pos],
                "_cand": cand_mask[def_pos].astype(np.int8),
                "_prob": probs_eff[def_pos],
                "_name": df["testName"].to_numpy()[def_pos].astype(str) if "testName" in df.columns else "",
                "_label": labels[def_pos],
            }).sort_values(["_cid", "_cand", "_prob", "_name"], ascending=[True, False, False, True], kind="mergesort")

            cids_s = def_df["_cid"].to_numpy()
            ps_s = def_df["_prob"].to_numpy()
            lbl_s = def_df["_label"].to_numpy()
            n_d = len(cids_s)
            is_new = np.empty(n_d, dtype=bool)
            is_new[0] = True
            if n_d > 1:
                is_new[1:] = cids_s[1:] != cids_s[:-1]
            starts = np.flatnonzero(is_new)
            ends = np.empty(len(starts), dtype=np.int64)
            ends[:-1] = starts[1:]
            ends[-1] = n_d

            for g_i in range(len(starts)):
                s_i, e_i = int(starts[g_i]), int(ends[g_i])
                cid = cids_s[s_i]
                cid_key = int(cid) if isinstance(cid, (int, np.integer)) else cid
                c_app = app_map.get(cid_key)
                if c_app is None:
                    c_app = inspect_commit_applicability(df.loc[cid_arr == cid])
                if not c_app["is_applicable"]:
                    n_def_excluded_unresolved += 1
                    continue

                ps = ps_s[s_i:e_i]
                lbls = lbl_s[s_i:e_i]
                fail_idxs = np.flatnonzero(lbls == 1)
                if len(fail_idxs) == 0:
                    continue
                j_star = int(fail_idxs[0]) + 1
                residual_risks.append(_residual_risk(ps, j_star - 1))

    return {
        "n_def_total": int(n_def_total),
        "n_def_excluded_unresolved": int(n_def_excluded_unresolved),
        "residual_risks": np.array(residual_risks, dtype=float),
    }


def compute_tau_residual(
    df: pd.DataFrame,
    probs: np.ndarray,
    alpha: float,
    return_metadata: bool = False,
    app_map: Optional[Dict[Any, Dict[str, Any]]] = None,
    precomputed_risks: Optional[Dict[str, Any]] = None,
) -> Any:
    """Calibrate τ via proper conformal quantile with (n+1) correction.

    Excludes ``commit_inventory_unresolved`` / missing-source-tree defective
    commits rather than substituting artificial ``R_before = 0.0`` values.
    When ``return_metadata=True``, returns ``(tau, meta)`` where ``tau`` is
    ``NaN`` if ``n_valid == 0`` or ``k < 1``.
    """
    if not (0 < alpha < 1):
        raise ValueError(f"alpha must be in (0, 1), got {alpha!r}")
    probs = np.asarray(probs, dtype=float)
    if probs.size == 0:
        raise ValueError("probs is empty; cannot calibrate tau")
    if not np.all(np.isfinite(probs)):
        raise ValueError("probs contains NaN or Inf values")

    if precomputed_risks is not None:
        r_info = precomputed_risks
    else:
        r_info = compute_residual_risk_samples(df, probs, app_map=app_map)

    n_def_total = int(r_info["n_def_total"])
    n_def_excluded_unresolved = int(r_info["n_def_excluded_unresolved"])
    residual_risks = np.asarray(r_info["residual_risks"], dtype=float)

    n = len(residual_risks)
    min_n = int(np.ceil(1.0 / alpha) - 1)
    k = int(np.floor(alpha * (n + 1))) if n > 0 else 0

    if n == 0:
        tau_val = float("nan") if n_def_excluded_unresolved > 0 else 0.0
        tau_strict = float("nan")
        cal_status = (
            "unavailable_all_unresolved"
            if n_def_excluded_unresolved > 0
            else "unavailable_no_valid_calibration_samples"
        )
        thresh_avail = False
    elif k < 1:
        tau_val = 0.0
        tau_strict = float("nan")
        cal_status = (
            "unavailable_insufficient_after_unresolved_exclusion"
            if n_def_excluded_unresolved > 0
            else "unavailable_insufficient_calibration_samples"
        )
        thresh_avail = False
    else:
        residual_risks_sorted = np.sort(residual_risks)
        idx = min(k, n) - 1
        tau_val = float(residual_risks_sorted[idx])
        tau_strict = tau_val
        cal_status = "ok_with_unresolved_exclusions" if n_def_excluded_unresolved > 0 else "ok"
        thresh_avail = True

    if not return_metadata:
        return tau_val

    return tau_strict, {
        "alpha": float(alpha),
        "n_def_conf_calib_total": int(n_def_total),
        "n_def_conf_calib_valid": int(n),
        "n_def_conf_calib_excluded_unresolved": int(n_def_excluded_unresolved),
        "min_def_conf_nonzero": min_n,
        "quantile_index_k": k,
        "threshold_available": thresh_avail,
        "sufficient_for_nonzero_threshold": bool(n >= min_n and n > 0),
        "calibration_status": cal_status,
        "residual_risks": np.array(residual_risks, dtype=float),
    }


def calibrate_residual_conformal(
    df: pd.DataFrame,
    probs: np.ndarray,
    alpha: float,
    app_map: Optional[Dict[Any, Dict[str, Any]]] = None,
    precomputed_scores: Optional[Tuple[np.ndarray, Dict[str, Any]]] = None,
    precomputed_risks: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Applicability-aware residual-risk τ calibration returning threshold & applicability metadata."""
    tau_strict, meta = compute_tau_residual(
        df, probs, alpha, return_metadata=True, app_map=app_map, precomputed_risks=precomputed_risks
    )
    if precomputed_scores is not None:
        _, score_meta = precomputed_scores
    else:
        _, score_meta = compute_conformal_scores(df, probs, return_metadata=True, app_map=app_map)
    out = dict(score_meta)
    out.update(meta)
    out["threshold"] = tau_strict
    return out


def select_tests_residual(
    df: pd.DataFrame,
    probs: np.ndarray,
    tau: float,
) -> pd.DataFrame:
    """Greedy residual-risk selection for a *single* commit with applicability check.

    If commit inventory is unresolved / missing source tree, or ``tau`` is NaN,
    abstains cleanly and records ``residual_risk = NaN`` instead of ``0.0``.
    """
    c_app = inspect_commit_applicability(df)
    if not c_app["is_applicable"]:
        empty = df.iloc[:0].copy()
        empty["_rank"] = []
        empty.attrs["selection_status"] = SELECTION_ABSTAINED
        empty.attrs["residual_risk"] = float("nan")
        empty.attrs["guarantee_scope"] = c_app["guarantee_scope"]
        empty.attrs["is_applicable"] = False
        return empty

    if not np.isfinite(tau):
        empty = df.iloc[:0].copy()
        empty["_rank"] = []
        empty.attrs["selection_status"] = SELECTION_UNAVAILABLE_THRESHOLD
        empty.attrs["residual_risk"] = float("nan")
        empty.attrs["guarantee_scope"] = c_app["guarantee_scope"]
        empty.attrs["is_applicable"] = True
        return empty

    df = _deterministic_sort(df, probs)
    ps = df["_prob"].values
    cand_ps = ps[df["_cand_sort"].values.astype(bool)] if "_cand_sort" in df.columns else ps

    if len(df) == 0 and not c_app["is_confirmed_empty"]:
        empty = df.iloc[:0].copy()
        empty["_rank"] = []
        empty.attrs["selection_status"] = SELECTION_ABSTAINED
        empty.attrs["residual_risk"] = float("nan")
        empty.attrs["guarantee_scope"] = SCOPE_INAPPLICABLE_UNRESOLVED
        empty.attrs["is_applicable"] = False
        return empty

    if c_app["is_confirmed_empty"] or len(cand_ps) == 0:
        selected = df.iloc[:0].copy()
        selected["_rank"] = []
        selected.attrs["selection_status"] = SELECTION_CONFIRMED_EMPTY if c_app["is_confirmed_empty"] else c_app["default_selection_status"]
        selected.attrs["residual_risk"] = 0.0
        selected.attrs["guarantee_scope"] = c_app["guarantee_scope"]
        selected.attrs["is_applicable"] = True
        return selected

    r0 = _residual_risk(ps, 0)
    if r0 < tau:
        selected = df.iloc[:0].copy()
        selected["_rank"] = []
        selected.attrs["selection_status"] = c_app["default_selection_status"]
        selected.attrs["residual_risk"] = float(r0)
        selected.attrs["guarantee_scope"] = c_app["guarantee_scope"]
        selected.attrs["is_applicable"] = True
        return selected

    cutoff, res_risk = _find_residual_cutoff_exact(ps, tau)

    selected = df.iloc[:cutoff].copy()
    selected["_rank"] = np.arange(1, cutoff + 1)
    if "in_candidate_inventory" in selected.columns:
        cand_sel = selected["in_candidate_inventory"].fillna(False).astype(bool)
        selected = selected.loc[cand_sel].copy()
        selected["_rank"] = np.arange(1, len(selected) + 1)
    selected.attrs["selection_status"] = c_app["default_selection_status"]
    selected.attrs["residual_risk"] = float(res_risk)
    selected.attrs["guarantee_scope"] = c_app["guarantee_scope"]
    selected.attrs["is_applicable"] = True
    return selected


def select_tests_residual_all_commits(
    df: pd.DataFrame,
    probs: np.ndarray,
    tau: float,
    app_map: Optional[Dict[Any, Dict[str, Any]]] = None,
) -> pd.DataFrame:
    """Apply residual-risk selection per commit, tracking abstained & inapplicable commits."""
    cand_mask = _effective_candidate_mask(df)
    probs_eff = np.where(cand_mask, np.asarray(probs, dtype=float), 0.0)
    if app_map is None:
        app_map = get_commit_applicability_map(df)

    commit_decisions: Dict[Any, Dict[str, Any]] = {}
    tau_finite = bool(np.isfinite(tau))
    sel_positions: List[np.ndarray] = []
    sel_probs: List[np.ndarray] = []
    sel_ranks: List[np.ndarray] = []

    if len(df) > 0 and "commit_idx" in df.columns:
        has_cand_col = "in_candidate_inventory" in df.columns
        sort_df = pd.DataFrame({
            "_cid": df["commit_idx"].to_numpy(),
            "_cand": cand_mask.astype(np.int8),
            "_prob": probs_eff,
            "_name": df["testName"].to_numpy().astype(str) if "testName" in df.columns else "",
            "_pos": np.arange(len(df), dtype=np.int64),
        }).sort_values(["_cid", "_cand", "_prob", "_name"], ascending=[True, False, False, True], kind="mergesort")

        cids_s = sort_df["_cid"].to_numpy()
        cands_s = sort_df["_cand"].to_numpy().astype(bool)
        ps_s = sort_df["_prob"].to_numpy()
        pos_s = sort_df["_pos"].to_numpy()

        n_rows = len(cids_s)
        is_new = np.empty(n_rows, dtype=bool)
        is_new[0] = True
        if n_rows > 1:
            is_new[1:] = cids_s[1:] != cids_s[:-1]
        starts = np.flatnonzero(is_new)
        ends = np.empty(len(starts), dtype=np.int64)
        ends[:-1] = starts[1:]
        ends[-1] = n_rows

        for g_i in range(len(starts)):
            s_i, e_i = int(starts[g_i]), int(ends[g_i])
            cid = cids_s[s_i]
            cid_key = int(cid) if isinstance(cid, (int, np.integer)) else cid
            info = app_map.get(cid_key)
            if info is None:
                info = inspect_commit_applicability(df.iloc[pos_s[s_i:e_i]])

            if not info["is_applicable"]:
                commit_decisions[cid_key] = {
                    **info,
                    "selection_status": SELECTION_ABSTAINED,
                    "residual_risk": float("nan"),
                    "n_selected_commit": 0,
                }
                continue

            if not tau_finite:
                commit_decisions[cid_key] = {
                    **info,
                    "selection_status": SELECTION_UNAVAILABLE_THRESHOLD,
                    "residual_risk": float("nan"),
                    "n_selected_commit": 0,
                }
                continue

            ps = ps_s[s_i:e_i]
            cands = cands_s[s_i:e_i]
            if info.get("is_confirmed_empty", False) or (not np.any(cands)):
                commit_decisions[cid_key] = {
                    **info,
                    "selection_status": SELECTION_CONFIRMED_EMPTY if info.get("is_confirmed_empty", False) else info["default_selection_status"],
                    "residual_risk": 0.0,
                    "n_selected_commit": 0,
                }
                continue

            r0 = _residual_risk(ps, 0)
            if r0 < tau:
                commit_decisions[cid_key] = {
                    **info,
                    "selection_status": info["default_selection_status"],
                    "residual_risk": float(r0),
                    "n_selected_commit": 0,
                }
                continue

            cutoff, res_risk = _find_residual_cutoff_exact(ps, tau)
            grp_sel_pos = pos_s[s_i : s_i + cutoff]
            grp_sel_ps = ps[:cutoff]
            if has_cand_col:
                cand_sub = cands[:cutoff]
                grp_sel_pos = grp_sel_pos[cand_sub]
                grp_sel_ps = grp_sel_ps[cand_sub]
            n_sel_c = len(grp_sel_pos)
            commit_decisions[cid_key] = {
                **info,
                "selection_status": info["default_selection_status"],
                "residual_risk": float(res_risk),
                "n_selected_commit": int(n_sel_c),
            }
            if n_sel_c > 0:
                sel_positions.append(grp_sel_pos)
                sel_probs.append(grp_sel_ps)
                sel_ranks.append(np.arange(1, n_sel_c + 1, dtype=np.int64))

    # Also track any 0-row commits carried via commit_inventory_metadata
    for cid_key, info in app_map.items():
        if cid_key not in commit_decisions:
            if not info["is_applicable"]:
                z_stat = SELECTION_ABSTAINED
                z_risk = float("nan")
            elif not tau_finite:
                z_stat = SELECTION_UNAVAILABLE_THRESHOLD
                z_risk = float("nan")
            elif info.get("is_confirmed_empty", False):
                z_stat = SELECTION_CONFIRMED_EMPTY
                z_risk = 0.0
            else:
                z_stat = info["default_selection_status"]
                z_risk = 0.0
            commit_decisions[cid_key] = {
                **info,
                "selection_status": z_stat,
                "residual_risk": z_risk,
                "n_selected_commit": 0,
            }

    if sel_positions:
        all_pos = np.concatenate(sel_positions)
        out = df.iloc[all_pos].copy()
        out["_prob"] = np.concatenate(sel_probs)
        out["_rank"] = np.concatenate(sel_ranks)
    else:
        out = df.iloc[:0].copy()
        out["_prob"] = np.array([], dtype=float)
        out["_rank"] = np.array([], dtype=np.int64)
    out.attrs["commit_decisions"] = commit_decisions
    out.attrs["abstained_commits"] = sum(
        1 for d in commit_decisions.values()
        if d["selection_status"] in {SELECTION_ABSTAINED, SELECTION_UNAVAILABLE_THRESHOLD}
    )
    out.attrs["threshold_available"] = tau_finite
    if not tau_finite:
        out.attrs["selection_status"] = SELECTION_UNAVAILABLE_THRESHOLD
    elif commit_decisions and all(d["selection_status"] == SELECTION_ABSTAINED for d in commit_decisions.values()):
        out.attrs["selection_status"] = SELECTION_ABSTAINED
    elif commit_decisions and all(d["selection_status"] == SELECTION_CONFIRMED_EMPTY for d in commit_decisions.values()):
        out.attrs["selection_status"] = SELECTION_CONFIRMED_EMPTY
    else:
        out.attrs["selection_status"] = SELECTION_SELECTED
    return out


# ---------------------------------------------------------------------------
# 3.  Cost-Aware Ordering
# ---------------------------------------------------------------------------

def prioritize_cost_aware(
    selected_df: pd.DataFrame,
    duration_col: str = "duration_median_20",
    min_duration: float = 1e-3,
) -> pd.DataFrame:
    """Sort by p̂ / max(duration, ε) descending (APFDc-optimal order)."""
    df = selected_df.copy()
    # Support duration_median_20 or duration_mean
    col = duration_col if duration_col in df.columns else ("duration_mean" if "duration_mean" in df.columns else None)
    if col is not None:
        dur = df[col].fillna(1.0).clip(lower=min_duration)
    else:
        dur = pd.Series(1.0, index=df.index)

    df["_priority"] = df["_prob"] / dur
    df["_sort_key"] = df["testName"].astype(str) if "testName" in df.columns else ""
    return df.sort_values(["_priority", "_sort_key"], ascending=[False, True]).reset_index(drop=True)

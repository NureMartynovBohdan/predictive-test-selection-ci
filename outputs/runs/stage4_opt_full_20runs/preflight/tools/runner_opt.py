from __future__ import annotations

import argparse
from datetime import datetime, timezone
import gc
import hashlib
import json
import os
from pathlib import Path
import pickle
import sys
import time
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

ROOT = Path(r"C:\Users\Bogdan\Desktop\ВУЗ\data maga\Code_opt")
RTP_ROOT = ROOT / "rtp-torrent"
OUT_DIR = ROOT / "outputs" / "runs" / "stage4_opt_full_20runs"
CKPT_DIR = OUT_DIR / "checkpoints"
PRE_DIR = OUT_DIR / "preflight"
RUN_ID = "stage4_opt_full_20runs"
CODE_ROOT = Path(r"C:\Users\Bogdan\Desktop\ВУЗ\data maga\Code")
# READ-ONLY input caches (df_clean.pkl built by unchanged data-layer code). Never written to.
CACHE_DIRS = {
    "deeplearning4j@deeplearning4j": CODE_ROOT / "outputs/runs/stage4_full_experiment/checkpoints/deeplearning4j__deeplearning4j",
    "l0rdn1kk0n@wicket-bootstrap": CODE_ROOT / "outputs/runs/stage4_full_experiment/checkpoints/l0rdn1kk0n__wicket-bootstrap",
    "SonarSource@sonarqube": CODE_ROOT / "outputs/runs/stage4_full_experiment/checkpoints/SonarSource__sonarqube",
    "apache@sling": ROOT / "outputs/runs/cross_project_equivalence_audit/shared_cache/apache__sling",
}

sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))

from conformal import get_commit_applicability_map
from models import chrono_split_4, rolling_time_splits
import run_experiment
from run_experiment import (
    ALPHAS,
    BEST_PROJECTS,
    CONF_CALIB_FRAC,
    PROB_CALIB_FRAC,
    TRAIN_FRAC,
    _apply_phase_label_cutoffs,
    build_project_data,
    filter_valid_pairs,
    run_one,
    run_rolling,
)
from simulator import CIHistorySimulator

# Fast-feedback-first execution order; aggregation later sorts by BEST_PROJECTS
DEFAULT_EXEC_ORDER = [
    "deeplearning4j@deeplearning4j",
    "l0rdn1kk0n@wicket-bootstrap",
    "SonarSource@sonarqube",
    "apache@sling",
]
SEEDS = [0, 1, 2, 3, 4]
POLICY = "confirmed_new_fail"
INCLUDE_FALLBACK_PARENTS = False
CALIBRATION_METHOD = "auto"
ROLLING_SPLITS = 3
STRICT_MIN_DEFECTIVE = 0


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_preflight_hashes() -> None:
    hash_file = PRE_DIR / "sha256_manifest.txt"
    if not hash_file.exists():
        raise FileNotFoundError(f"Missing preflight hash file: {hash_file}")
    for line in hash_file.read_text(encoding="utf-8").splitlines():
        if "=" not in line:
            continue
        key, val = line.split("=", 1)
        if key.startswith(("src/", "tests/", "outputs/runs/stage4_opt_full_20runs/preflight/tools/")):
            p = ROOT / key
            if not p.exists():
                raise FileNotFoundError(f"Missing verified source file: {p}")
            actual = sha256_file(p)
            if actual != val:
                raise RuntimeError(
                    f"Source integrity mismatch for {key}: expected {val}, got {actual}. "
                    "Aborting Stage 4 because src/ or tests/ was modified!"
                )
    print(f"[{utc_now_iso()}] [PREFLIGHT_HASH_OK] All src/ and tests/ files match Stage 3.7 snapshot.", flush=True)


def atomic_write_bytes(target: Path, data: bytes) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_name(f".{target.name}.tmp.{os.getpid()}")
    with tmp.open("wb") as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, target)


def atomic_write_text(target: Path, text: str) -> None:
    atomic_write_bytes(target, text.encode("utf-8"))


def atomic_pickle_dump(target: Path, obj: Any) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_name(f".{target.name}.tmp.{os.getpid()}")
    with tmp.open("wb") as f:
        pickle.dump(obj, f, protocol=pickle.HIGHEST_PROTOCOL)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, target)


def atomic_save_df_csv(target: Path, df: pd.DataFrame) -> None:
    atomic_write_text(target, df.to_csv(index=False))


def project_slug(project: str) -> str:
    return project.replace("@", "__").replace("/", "_")


def summarize_phase_commits(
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
        is_app = bool(info.get("applicable", False))
        is_def = sha in pos_shas
        if is_app:
            n_app += 1
        if scope == "full_ci":
            n_full += 1
            if is_def:
                n_def_full += 1
        elif scope == "conditional_static":
            n_partial += 1
            if is_def:
                n_def_partial += 1
        elif scope == "inapplicable_unresolved_inventory":
            n_unres += 1
            if is_def:
                n_def_unres += 1
        elif scope == "inapplicable_missing_source_tree":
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


def compute_and_save_phase_counts(
    sim: CIHistorySimulator,
    df_clean: pd.DataFrame,
    project: str,
    proj_ckpt: Path,
) -> pd.DataFrame:
    rows: List[Dict[str, Any]] = []
    # Holdout 4-way split
    tr, pr, co, te = chrono_split_4(
        df_clean,
        TRAIN_FRAC,
        PROB_CALIB_FRAC,
        CONF_CALIB_FRAC,
        timeline_indices=df_clean.attrs.get("timeline_indices"),
    )
    tr, pr, co, te = _apply_phase_label_cutoffs(sim, POLICY, tr, pr, co, te)
    for pname, pdf in [("Train", tr), ("ProbCalib", pr), ("ConfCalib", co), ("Test", te)]:
        rows.append(summarize_phase_commits(project, "holdout_50_15_15_20", -1, pname, pdf))

    # Rolling windows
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
            rows.append(summarize_phase_commits(project, "rolling_expanding", w_idx, pname, pdf))

    out_df = pd.DataFrame(rows)
    atomic_save_df_csv(proj_ckpt / "phase_commit_counts.csv", out_df)
    return out_df


def prepare_or_load_project(project: str) -> tuple[CIHistorySimulator, pd.DataFrame]:
    proj_ckpt = CACHE_DIRS[project]  # READ-ONLY input cache
    df_pkl = proj_ckpt / "df_clean.pkl"
    attrs_pkl = proj_ckpt / "df_attrs.pkl"
    audit_json = proj_ckpt / "dataset_audit.json"
    phase_csv = proj_ckpt / "phase_commit_counts.csv"

    print(f"[{utc_now_iso()}] [PROJECT] Initializing simulator for {project}...", flush=True)
    t0 = time.time()
    sim = CIHistorySimulator(RTP_ROOT, project, label_policy=POLICY)

    if df_pkl.exists() and attrs_pkl.exists() and audit_json.exists():
        print(f"[{utc_now_iso()}] [CACHE_HIT] Loading cached clean dataset for {project} from {proj_ckpt}", flush=True)
        with df_pkl.open("rb") as f:
            df_clean = pickle.load(f)
        with attrs_pkl.open("rb") as f:
            attrs = pickle.load(f)
        df_clean.attrs = dict(attrs)
        assert "commit_inventory_metadata" in df_clean.attrs and len(df_clean.attrs["commit_inventory_metadata"]) > 0
        assert "timeline_indices" in df_clean.attrs
        print(f"[{utc_now_iso()}] [CACHE_READY] {project}: rows={len(df_clean)} in {time.time() - t0:.1f}s", flush=True)
        return sim, df_clean

    raise RuntimeError(f"Input cache missing for {project}: {proj_ckpt}. Opt runner never rebuilds/writes caches.")
    print("unreachable")
    df_raw = build_project_data(sim, policy=POLICY)
    df_clean, filter_stats = filter_valid_pairs(
        df_raw,
        include_fallback_parents=INCLUDE_FALLBACK_PARENTS,
        policy=POLICY,
        verbose=True,
    )

    cmeta = df_clean.attrs.get("commit_inventory_metadata", {})
    status_counts: Dict[str, int] = {}
    scope_counts: Dict[str, int] = {}
    src_tree_false = 0
    for _, info in cmeta.items():
        st = str(info.get("commit_inventory_status", "unknown"))
        sc = str(info.get("guarantee_scope", "unknown"))
        status_counts[st] = status_counts.get(st, 0) + 1
        scope_counts[sc] = scope_counts.get(sc, 0) + 1
        if info.get("source_tree_available") is False:
            src_tree_false += 1

    audit = {
        "project": project,
        "built_utc": utc_now_iso(),
        "build_seconds": round(time.time() - t0, 2),
        "raw_pairs": int(len(df_raw)),
        "raw_commits": int(df_raw["commit"].nunique()) if len(df_raw) > 0 else 0,
        "clean_pairs": int(len(df_clean)),
        "clean_commits": int(df_clean["commit"].nunique()) if len(df_clean) > 0 else 0,
        "clean_defective_commits": int(df_clean.loc[df_clean["label"] == 1, "commit_idx"].nunique()) if len(df_clean) > 0 else 0,
        "clean_pos_pairs": int((df_clean["label"] == 1).sum()) if len(df_clean) > 0 else 0,
        "clean_neg_pairs": int((df_clean["label"] == 0).sum()) if len(df_clean) > 0 else 0,
        "clean_unlabeled_pairs": int(df_clean["label"].isna().sum()) if len(df_clean) > 0 else 0,
        "timeline_indices_count": len(df_clean.attrs.get("timeline_indices", [])),
        "cmeta_commits": len(cmeta),
        "cmeta_status_counts": status_counts,
        "cmeta_scope_counts": scope_counts,
        "cmeta_source_tree_false": src_tree_false,
        "filter_stats": filter_stats,
    }

    # Persist atomically
    attrs_copy = dict(df_clean.attrs)
    atomic_pickle_dump(df_pkl, df_clean)
    atomic_pickle_dump(attrs_pkl, attrs_copy)
    atomic_write_text(audit_json, json.dumps(audit, indent=2))
    compute_and_save_phase_counts(sim, df_clean, project, proj_ckpt)
    del df_raw
    gc.collect()
    print(
        f"[{utc_now_iso()}] [BUILD_DONE] {project}: clean_pairs={audit['clean_pairs']}, "
        f"clean_commits={audit['clean_commits']}, timeline={audit['timeline_indices_count']}, "
        f"elapsed={audit['build_seconds']}s",
        flush=True,
    )
    return sim, df_clean


def run_seed_checkpointed(sim: CIHistorySimulator, df_clean: pd.DataFrame, project: str, seed: int) -> None:
    slug = project_slug(project)
    proj_ckpt = CKPT_DIR / slug
    done_flag = proj_ckpt / f"seed_{seed}_done.flag"
    holdout_pkl = proj_ckpt / f"seed_{seed}_holdout.pkl"
    rolling_pkl = proj_ckpt / f"seed_{seed}_rolling.pkl"
    miss_pkl = proj_ckpt / f"seed_{seed}_miss.pkl"
    diag_npz = proj_ckpt / f"seed_{seed}_diag.npz"
    meta_json = proj_ckpt / f"seed_{seed}_meta.json"

    if (
        done_flag.exists()
        and holdout_pkl.exists()
        and rolling_pkl.exists()
        and miss_pkl.exists()
        and diag_npz.exists()
        and meta_json.exists()
    ):
        print(f"[{utc_now_iso()}] [SKIP] Already completed {project} seed={seed}", flush=True)
        return

    print(f"[{utc_now_iso()}] [SEED_START] project={project} seed={seed}", flush=True)
    t0 = time.time()
    diag: Dict[str, Any] = {}
    seed_misses: List[Dict[str, Any]] = []

    holdout_rows = run_one(
        sim,
        df_clean,
        seed=seed,
        diag_out=diag,
        strict_min_defective=STRICT_MIN_DEFECTIVE,
        calibration_method=CALIBRATION_METHOD,
        miss_records_out=seed_misses,
    )
    for r in holdout_rows:
        r["run_id"] = RUN_ID

    t_holdout = time.time() - t0
    t_roll_start = time.time()
    rolling_rows = run_rolling(
        sim,
        df_clean,
        seed=seed,
        n_splits=ROLLING_SPLITS,
        out_dir=OUT_DIR,
        calibration_method=CALIBRATION_METHOD,
    )
    for r in rolling_rows:
        r["run_id"] = RUN_ID
    t_rolling = time.time() - t_roll_start

    # Save checkpoints atomically
    atomic_pickle_dump(holdout_pkl, holdout_rows)
    atomic_pickle_dump(rolling_pkl, rolling_rows)
    atomic_pickle_dump(miss_pkl, seed_misses)
    atomic_save_df_csv(proj_ckpt / f"seed_{seed}_holdout.csv", pd.DataFrame(holdout_rows))
    atomic_save_df_csv(proj_ckpt / f"seed_{seed}_rolling.csv", pd.DataFrame(rolling_rows))
    atomic_save_df_csv(proj_ckpt / f"seed_{seed}_miss.csv", pd.DataFrame(seed_misses))

    tmp_npz = proj_ckpt / f".seed_{seed}_diag.tmp.{os.getpid()}.npz"
    np.savez_compressed(
        tmp_npz,
        y_true=np.asarray(diag.get("y_true", []), dtype=np.float64),
        probs=np.asarray(diag.get("probs", []), dtype=np.float64),
        probs_iso=np.asarray(diag.get("probs_iso", []), dtype=np.float64),
        probs_sigmoid=np.asarray(diag.get("probs_sigmoid", []), dtype=np.float64),
        bss_iso=np.asarray([float(diag.get("bss_iso", np.nan))], dtype=np.float64),
        bss_sigmoid=np.asarray([float(diag.get("bss_sigmoid", np.nan))], dtype=np.float64),
        selected_calibrator=np.asarray([str(diag.get("selected_calibrator", ""))]),
    )
    os.replace(tmp_npz, diag_npz)

    meta = {
        "project": project,
        "seed": seed,
        "completed_utc": utc_now_iso(),
        "holdout_seconds": round(t_holdout, 2),
        "rolling_seconds": round(t_rolling, 2),
        "total_seconds": round(time.time() - t0, 2),
        "n_holdout_rows": len(holdout_rows),
        "n_rolling_rows": len(rolling_rows),
        "n_miss_rows": len(seed_misses),
        "selected_calibrator": str(diag.get("selected_calibrator", "")),
        "bss_iso": float(diag.get("bss_iso", np.nan)),
        "bss_sigmoid": float(diag.get("bss_sigmoid", np.nan)),
    }
    atomic_write_text(meta_json, json.dumps(meta, indent=2))
    atomic_write_text(done_flag, f"ok {meta['completed_utc']}\n")

    print(
        f"[{utc_now_iso()}] [SEED_DONE] project={project} seed={seed} "
        f"holdout_rows={len(holdout_rows)} rolling_rows={len(rolling_rows)} "
        f"elapsed={meta['total_seconds']}s",
        flush=True,
    )
    gc.collect()


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 4 checkpointed runner")
    parser.add_argument("--projects", nargs="*", default=None, help="Subset of projects to run")
    parser.add_argument("--seeds", nargs="*", type=int, default=None, help="Subset of seeds to run")
    parser.add_argument("--verify-only", action="store_true", help="Only verify preflight hashes and exit")
    args = parser.parse_args()

    verify_preflight_hashes()
    if args.verify_only:
        print("[VERIFY_ONLY] Preflight hashes passed.", flush=True)
        return

    projects = args.projects if args.projects else DEFAULT_EXEC_ORDER
    seeds = args.seeds if args.seeds is not None else SEEDS

    for p in projects:
        if p not in BEST_PROJECTS:
            raise ValueError(f"Unknown project {p}; expected in {BEST_PROJECTS}")

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    CKPT_DIR.mkdir(parents=True, exist_ok=True)

    run_start = time.time()
    print(
        f"[{utc_now_iso()}] [STAGE4_START] projects={projects} seeds={seeds} "
        f"policy={POLICY} alphas={ALPHAS} rolling_splits={ROLLING_SPLITS}",
        flush=True,
    )

    for project in projects:
        sim, df_clean = prepare_or_load_project(project)
        for seed in seeds:
            run_seed_checkpointed(sim, df_clean, project, seed)
        del df_clean
        del sim
        gc.collect()

    print(
        f"[{utc_now_iso()}] [ALL_PROJECTS_SEEDS_DONE] total_elapsed={time.time() - run_start:.1f}s",
        flush=True,
    )


if __name__ == "__main__":
    main()

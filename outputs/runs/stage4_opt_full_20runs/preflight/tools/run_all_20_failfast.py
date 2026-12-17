"""Sequential fail-fast executor for the clean 20/20 Stage 4 run on Code_opt.
NOT launched during preflight. Usage:
    python run_all_20_failfast.py --dry-run            # checks only, runs nothing
    python run_all_20_failfast.py --confirm-launch     # real run (needs explicit user approval)
Order: deeplearning4j -> wicket-bootstrap -> SonarSource@sonarqube -> apache@sling, seeds 0..4.
Stops immediately on the first failed check/exception (exit code 1)."""
import argparse, hashlib, json, os, sys, time, traceback
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).parent))
import runner_opt as R

RUN = R.OUT_DIR; CK = R.CKPT_DIR; PRE = R.PRE_DIR
ORDER = ["deeplearning4j@deeplearning4j", "l0rdn1kk0n@wicket-bootstrap", "SonarSource@sonarqube", "apache@sling"]
SEEDS = [0, 1, 2, 3, 4]
HOLD_ROWS, ROLL_ROWS = 64, 24
CODE_SNAP = PRE / "code_original_sha256_snapshot.json"


def fail(msg):
    print(f"[FAIL_FAST] {msg}", flush=True); sys.exit(1)


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""): h.update(c)
    return h.hexdigest()


def verify_code_original_unchanged():
    snap = json.loads(CODE_SNAP.read_text(encoding="utf-8"))
    bad = [k for k, v in snap["py_sha256"].items() if sha(R.CODE_ROOT / k) != v]
    if bad: fail(f"original Code/ changed: {bad}")
    for rel, size in snap["checkpoint_done_flags"].items():
        p = R.CODE_ROOT / rel
        if not p.exists() or p.stat().st_size != size: fail(f"original Code checkpoint changed/missing: {rel}")


def validate_checkpoint(project, seed):
    d = CK / R.project_slug(project)
    need = [f"seed_{seed}_{x}" for x in ("holdout.csv", "holdout.pkl", "rolling.csv", "rolling.pkl", "miss.csv", "miss.pkl", "diag.npz", "meta.json", "done.flag")]
    for n in need:
        if not (d / n).exists(): fail(f"{project} seed={seed}: missing {n}")
    if list(d.glob(".*tmp*")): fail(f"{project} seed={seed}: leftover tmp files")
    h = pd.read_csv(d / f"seed_{seed}_holdout.csv"); r = pd.read_csv(d / f"seed_{seed}_rolling.csv"); m = pd.read_csv(d / f"seed_{seed}_miss.csv") if (d / f"seed_{seed}_miss.csv").stat().st_size > 2 else pd.DataFrame()
    if len(h) != HOLD_ROWS: fail(f"{project} seed={seed}: holdout rows {len(h)} != {HOLD_ROWS}")
    if len(r) != ROLL_ROWS: fail(f"{project} seed={seed}: rolling rows {len(r)} != {ROLL_ROWS}")
    if h.duplicated(["project", "seed", "alpha", "method"]).any(): fail("duplicate holdout rows")
    if r.duplicated(["project", "seed", "window", "alpha", "method"]).any(): fail("duplicate rolling rows")
    if set(h["project"]) != {project} or set(h["seed"]) != {seed} or set(r["project"]) != {project} or set(r["seed"]) != {seed}: fail("project/seed identity mismatch")
    if sorted(h["alpha"].unique().tolist()) != sorted(R.ALPHAS): fail("alphas mismatch")
    for name, df in (("holdout", h), ("rolling", r)):
        if "fallback_executed" not in df.columns or df["fallback_executed"].fillna(False).astype(bool).any(): fail(f"{name}: fallback_executed is not all False")
    for col in ("miss_cause", "guarantee_scope"):
        if len(m) and col not in m.columns: fail(f"miss.csv lacks {col}")
    z = np.load(d / f"seed_{seed}_diag.npz", allow_pickle=False)
    for k in ("y_true", "probs", "probs_iso", "probs_sigmoid", "bss_iso", "bss_sigmoid", "selected_calibrator"):
        if k not in z.files: fail(f"diag.npz lacks {k}")
    if len(z["y_true"]) == 0 or len(z["y_true"]) != len(z["probs"]): fail("diag.npz empty/misaligned")
    meta = json.loads((d / f"seed_{seed}_meta.json").read_text(encoding="utf-8"))
    if (meta["project"], meta["seed"], meta["n_holdout_rows"], meta["n_rolling_rows"], meta["n_miss_rows"]) != (project, seed, len(h), len(r), len(m)): fail("meta.json inconsistent with csv")
    if not (d / f"seed_{seed}_done.flag").read_text().startswith("ok"): fail("done.flag not ok")
    if "code_root" not in meta:
        meta["code_root"] = str(R.ROOT); meta["sha256_manifest_verified"] = True
        R.atomic_write_text(d / f"seed_{seed}_meta.json", json.dumps(meta, indent=2))
    print(f"[CHECKPOINT_OK] {project} seed={seed} holdout={len(h)} rolling={len(r)} miss={len(m)} diag_n={len(z['y_true'])}", flush=True)


def preconditions():
    R.verify_preflight_hashes(); verify_code_original_unchanged()
    for p in ORDER:
        if not (R.CACHE_DIRS[p] / "df_clean.pkl").exists(): fail(f"input cache missing for {p}")
    if R.ALPHAS != [0.05, 0.1, 0.15, 0.2] or (R.TRAIN_FRAC, R.PROB_CALIB_FRAC, R.CONF_CALIB_FRAC) != (0.5, 0.15, 0.15): fail("config drift (alphas/split)")
    if (R.POLICY, R.INCLUDE_FALLBACK_PARENTS, R.ROLLING_SPLITS, R.SEEDS) != ("confirmed_new_fail", False, 3, SEEDS): fail("config drift (policy/parents/rolling/seeds)")
    if R.DEFAULT_EXEC_ORDER != ORDER: fail("exec order drift")


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--dry-run", action="store_true"); ap.add_argument("--confirm-launch", action="store_true")
    a = ap.parse_args()
    if not (a.dry_run or a.confirm_launch): fail("pass --dry-run or --confirm-launch")
    preconditions()
    if a.dry_run:
        print("[DRY_RUN_OK] preconditions pass; 20 runs planned:", [(p, s) for p in ORDER for s in SEEDS][:3], "...", flush=True); return
    if any(CK.rglob("*")) and not any(CK.rglob("*done.flag")):
        fail("checkpoints/ is non-empty without done flags (dirty state)")
    t0 = time.time()
    for p in ORDER:
        try:
            sim, df = R.prepare_or_load_project(p)
            for s in SEEDS:
                preconditions()                     # SHA256 manifest + original Code untouched, before EVERY run
                R.run_seed_checkpointed(sim, df, p, s)
                validate_checkpoint(p, s)           # shape/fallback/identity checks, stop on first error
        except SystemExit: raise
        except Exception:
            traceback.print_exc(); fail(f"exception in {p}")
        del sim, df
    print(f"[ALL_20_DONE] elapsed={time.time()-t0:.0f}s; next: postprocess_opt.py then verify_opt.py", flush=True)

if __name__ == "__main__": main()

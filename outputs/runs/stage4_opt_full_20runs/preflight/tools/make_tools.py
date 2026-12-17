"""Generates opt copies of runner/postprocess/verify from the original scratch scripts (originals untouched)."""
from pathlib import Path
S = Path(r"C:\Users\Bogdan\.gemini\antigravity\brain\3e1cb677-2ae9-45ee-ad1a-9d694c002e2b\scratch")
T = Path(__file__).parent
OLD_ROOT = 'Path(r"c:\\Users\\Bogdan\\Desktop\\ВУЗ\\data maga\\Code")'
NEW_ROOT = 'Path(r"C:\\Users\\Bogdan\\Desktop\\ВУЗ\\data maga\\Code_opt")'
OUTD = '"outputs" / "runs" / "stage4_opt_full_20runs"'
def must(s, a, b, n=1):
    assert s.count(a) == n, (a, s.count(a)); return s.replace(a, b)

# ---- runner
s = (S / "stage4_runner.py").read_text(encoding="utf-8")
s = must(s, OLD_ROOT, NEW_ROOT)
s = must(s, 'OUT_DIR = ROOT / "outputs" / "runs" / "stage4_full_experiment"', f'OUT_DIR = ROOT / {OUTD}')
s = must(s, 'RUN_ID = "stage4_full_experiment"', 'RUN_ID = "stage4_opt_full_20runs"\n'
  'CODE_ROOT = Path(r"C:\\Users\\Bogdan\\Desktop\\ВУЗ\\data maga\\Code")\n'
  '# READ-ONLY input caches (df_clean.pkl built by unchanged data-layer code). Never written to.\n'
  'CACHE_DIRS = {\n'
  '    "deeplearning4j@deeplearning4j": CODE_ROOT / "outputs/runs/stage4_full_experiment/checkpoints/deeplearning4j__deeplearning4j",\n'
  '    "l0rdn1kk0n@wicket-bootstrap": CODE_ROOT / "outputs/runs/stage4_full_experiment/checkpoints/l0rdn1kk0n__wicket-bootstrap",\n'
  '    "SonarSource@sonarqube": CODE_ROOT / "outputs/runs/stage4_full_experiment/checkpoints/SonarSource__sonarqube",\n'
  '    "apache@sling": ROOT / "outputs/runs/cross_project_equivalence_audit/shared_cache/apache__sling",\n'
  '}')
s = must(s, 'stage3_6_files_sha256.txt', 'sha256_manifest.txt')
s = must(s, 'DEFAULT_EXEC_ORDER = [\n    "l0rdn1kk0n@wicket-bootstrap",\n    "deeplearning4j@deeplearning4j",\n    "SonarSource@sonarqube",\n    "apache@sling",\n]',
 'DEFAULT_EXEC_ORDER = [\n    "deeplearning4j@deeplearning4j",\n    "l0rdn1kk0n@wicket-bootstrap",\n    "SonarSource@sonarqube",\n    "apache@sling",\n]')
s = must(s, 'if key.startswith("src/") or key.startswith("tests/"):', 'if key.startswith(("src/", "tests/", "outputs/runs/stage4_opt_full_20runs/preflight/tools/")):')
s = must(s, '    slug = project_slug(project)\n    proj_ckpt = CKPT_DIR / slug\n    proj_ckpt.mkdir(parents=True, exist_ok=True)\n    df_pkl = proj_ckpt / "df_clean.pkl"',
 '    proj_ckpt = CACHE_DIRS[project]  # READ-ONLY input cache\n    df_pkl = proj_ckpt / "df_clean.pkl"')
s = must(s, '        if not phase_csv.exists():\n            compute_and_save_phase_counts(sim, df_clean, project, proj_ckpt)\n', '')
s = must(s, '    print(f"[{utc_now_iso()}] [BUILD] Running build_project_data({project})...", flush=True)',
 '    raise RuntimeError(f"Input cache missing for {project}: {proj_ckpt}. Opt runner never rebuilds/writes caches.")\n    print("unreachable")')
(T / "runner_opt.py").write_text(s, encoding="utf-8")

# ---- verify
v = (S / "stage4_verify.py").read_text(encoding="utf-8")
v = must(v, OLD_ROOT, NEW_ROOT)
v = must(v, 'OUT_DIR = ROOT / "outputs" / "runs" / "stage4_full_experiment"', f'import os\nRUN_DIR = Path(os.environ.get("STAGE4_RUN_DIR", str(ROOT / {OUTD})))\nOUT_DIR = RUN_DIR / "final"')
v = must(v, 'PRE_DIR = OUT_DIR / "preflight"', 'PRE_DIR = RUN_DIR / "preflight"')
v = must(v, 'CKPT_DIR = OUT_DIR / "checkpoints"', 'CKPT_DIR = RUN_DIR / "checkpoints"')
v = must(v, 'if actual_files != expected_files:', 'if not _size_only_eq(actual_files, expected_files):')
v = must(v, '    checks: List[Dict[str, Any]] = []\n\n    raw_df = pd.read_csv(OUT_DIR / "results_raw.csv")',
'''    checks: List[Dict[str, Any]] = []
    n_done = {p: sorted(int(f.name.split("_")[1]) for f in (CKPT_DIR / p.replace("@", "__")).glob("seed_*_done.flag")) for p in BEST_PROJECTS}
    total_done = sum(len(v_) for v_ in n_done.values())
    check(checks, "V0_all_20_checkpoints_present", total_done == 20, f"completed={total_done}/20 missing={20 - total_done}; per_project={n_done}")
    if total_done != 20 or not (OUT_DIR / "results_raw.csv").exists():
        report = {"all_passed": False, "n_checks": len(checks), "n_passed": 0, "checks": checks, "note": "incomplete run: aggregate checks not executed"}
        OUT_DIR.mkdir(parents=True, exist_ok=True)
        (OUT_DIR / "post_execution_audit.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(json.dumps(report, indent=2)); raise SystemExit(1)

    raw_df = pd.read_csv(OUT_DIR / "results_raw.csv")''')
v = must(v, 'def check(checks', 'def _size_only_eq(actual, expected):\n    if set(actual) != set(expected): return False\n    for k, e in expected.items():\n        a = actual[k]\n        if e["sha256"] == "SIZE_ONLY":\n            if a["size"] != e["size"]: return False\n        elif a != e: return False\n    return True\n\n\ndef check(checks')
# size-only for files >500MB in actual computation: avoid hashing huge pkl
v = must(v, '"sha256": sha256_file(f)}', '"sha256": (sha256_file(f) if f.stat().st_size < 500_000_000 else "SIZE_ONLY")}')
# add guarantee-claim pairing check before 'all_passed ='
v = must(v, '    all_passed = all(c["passed"] for c in checks)',
'''    # 10. full_ci_guarantee_claimed must only be True for guarantee_type == conformal_marginal_guarantee
    cl = raw_df[raw_df["full_ci_guarantee_claimed"].fillna(False).astype(bool)]
    bad_claims = cl[cl["guarantee_type"] != "conformal_marginal_guarantee"]
    check(checks, "V10_claim_paired_with_conformal_guarantee_type", len(bad_claims) == 0,
          f"claimed_rows={len(cl)}, claimed_but_not_conformal_marginal={len(bad_claims)} methods={sorted(bad_claims['method'].unique().tolist())}")
    # 11. no Code/ contamination: all checkpoint metas must point to Code_opt
    import glob
    contam = []
    for mp in glob.glob(str(CKPT_DIR / "*" / "seed_*_meta.json")):
        m = json.loads(Path(mp).read_text(encoding="utf-8"))
        if "Code_opt" not in str(m.get("code_root", "Code_opt")) or str(m.get("code_root", "")).rstrip("\\\\").endswith("\\\\Code"):
            contam.append(mp)
    check(checks, "V11_no_original_Code_mixing", not contam, f"contaminated={contam}")

    all_passed = all(c["passed"] for c in checks)''')
(T / "verify_opt.py").write_text(v, encoding="utf-8")

# ---- postprocess
p = (S / "stage4_postprocess.py").read_text(encoding="utf-8")
p = must(p, OLD_ROOT, NEW_ROOT)
p = must(p, 'OUT_DIR = ROOT / "outputs" / "runs" / "stage4_full_experiment"\nCKPT_DIR = OUT_DIR / "checkpoints"\nFIG_DIR = OUT_DIR / "figures"',
         f'import os\nRUN_DIR = Path(os.environ.get("STAGE4_RUN_DIR", str(ROOT / {OUTD})))\nOUT_DIR = RUN_DIR / "final"\nCKPT_DIR = RUN_DIR / "checkpoints"\nFIG_DIR = OUT_DIR / "figures"')
p = must(p, 'BASE_RUN_DIR = ROOT / "outputs" / "runs" / "2026-12-04_17-59_all4_seeds5"', 'BASE_RUN_DIR = ROOT / "outputs" / "runs" / "2026-12-04_17-59_all4_seeds5"  # absent in Code_opt working tree; comparison skipped if missing')
(T / "postprocess_opt.py.tmp").write_text(p, encoding="utf-8")
print("ok")

# ---- finalize postprocess
p = (T / "postprocess_opt.py.tmp").read_text(encoding="utf-8")
a = p.index("    # Comparison vs 2026-12-04_17-59_all4_seeds5 (Holdout)")
b = p.index("    # Figures (standard + Stage 4 custom)")
p = p[:a] + "    # (comparison with old 2026-12-04 run removed: different code/labels; never mix runs)\n\n" + p[b:]
p = must(p, "    raw_df = pd.DataFrame(all_results)\n    raw_df.to_csv(OUT_DIR / \"results_raw.csv\", index=False)",
"""    # full_ci_guarantee_claimed is computed by run_experiment for EVERY method; a guarantee may only be
    # claimed for methods whose guarantee_type == 'conformal_marginal_guarantee'. Keep the unfiltered value separately.
    for _r in all_results:
        _raw = bool(_r.get("full_ci_guarantee_claimed", False))
        _r["full_ci_guarantee_claimed_unfiltered"] = _raw
        _r["full_ci_guarantee_claimed"] = bool(_raw and _r.get("guarantee_type") == "conformal_marginal_guarantee")
    raw_df = pd.DataFrame(all_results)
    raw_df.to_csv(OUT_DIR / "results_raw.csv", index=False)""")
p = must(p, 'with (proj_ckpt / "df_clean.pkl").open("rb") as f:', 'with (CACHE_DIRS[project] / "df_clean.pkl").open("rb") as f:')
p = must(p, 'with (proj_ckpt / "df_attrs.pkl").open("rb") as f:', 'with (CACHE_DIRS[project] / "df_attrs.pkl").open("rb") as f:')
p = must(p, 'out_df.to_csv(proj_ckpt / "phase_commit_counts_exact.csv", index=False)', 'proj_ckpt.mkdir(parents=True, exist_ok=True)\n    out_df.to_csv(proj_ckpt / "phase_commit_counts_exact.csv", index=False)')
p = must(p, 'CKPT_DIR = RUN_DIR / "checkpoints"', 'CKPT_DIR = RUN_DIR / "checkpoints"\nsys.path.insert(0, str(Path(__file__).parent))\nfrom runner_opt import CACHE_DIRS  # read-only input caches')
(T / "postprocess_opt.py").write_text(p, encoding="utf-8")
(T / "postprocess_opt.py.tmp").unlink()
print("final ok")

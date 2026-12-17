import hashlib, json, subprocess, sys
from pathlib import Path
OPT = Path(r"C:\Users\Bogdan\Desktop\ВУЗ\data maga\Code_opt"); CODE = OPT.parent / "Code"
RUN = OPT / "outputs/runs/stage4_opt_full_20runs"; PRE = RUN / "preflight"
def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""): h.update(c)
    return h.hexdigest()
py = {}
for d in ("src", "tests"):
    for p in sorted((OPT / d).glob("*.py")): py[f"{d}/{p.name}"] = sha(p)
for p in sorted((PRE / "tools").glob("*.py")): py[f"outputs/runs/stage4_opt_full_20runs/preflight/tools/{p.name}"] = sha(p)
(PRE / "sha256_manifest.txt").write_text("\n".join(f"{k}={v}" for k, v in py.items()) + "\n", encoding="utf-8")
g = lambda *a: subprocess.run(["git", *a], cwd=OPT, capture_output=True)
(PRE / "git_status_short.txt").write_bytes(g("status", "--short").stdout)
chk = g("diff", "--check"); (PRE / "git_diff_check.txt").write_text(f"returncode={chk.returncode}\n{chk.stdout.decode(errors='replace')}", encoding="utf-8")
diff = g("diff", "HEAD").stdout
(PRE / "stage_diff_head.patch").write_bytes(diff)
import hashlib as H
src_only = {k: v for k, v in py.items() if k.startswith(("src/", "tests/"))}
man = {"git_head": g("rev-parse", "HEAD").stdout.decode().strip(), "diff_head_sha256": H.sha256(diff).hexdigest(), "diff_check_returncode": chk.returncode,
       "source_file_sha256": src_only, "tools_sha256": {k: v for k, v in py.items() if k not in src_only}}
(PRE / "preflight_manifest.json").write_text(json.dumps(man, indent=2), encoding="utf-8")
hist = {}
for d in sorted((OPT / "outputs/runs").iterdir()):
    if d.name == "stage4_opt_full_20runs" or not d.is_dir(): continue
    hist[d.name] = {f.relative_to(d).as_posix(): {"size": f.stat().st_size, "sha256": (sha(f) if f.stat().st_size < 500_000_000 else "SIZE_ONLY")} for f in sorted(p for p in d.rglob("*") if p.is_file())}
(PRE / "historical_outputs_snapshot.json").write_text(json.dumps(hist), encoding="utf-8")
# original Code snapshot
cpy = {f"{d}/{p.name}": sha(p) for d in ("src", "tests") for p in sorted((CODE / d).glob("*.py"))}
flags = {p.relative_to(CODE).as_posix(): p.stat().st_size for p in (CODE / "outputs/runs/stage4_full_experiment/checkpoints").rglob("seed_*_done.flag")}
(PRE / "code_original_sha256_snapshot.json").write_text(json.dumps({"py_sha256": cpy, "checkpoint_done_flags": flags}, indent=2), encoding="utf-8")
old = json.loads((CODE / "outputs/runs/stage4_full_experiment/preflight/preflight_manifest.json").read_text(encoding="utf-8"))["source_file_sha256"]
mism = [k for k, v in old.items() if cpy.get(k) != v]
print("Code_opt py files hashed:", len(py), "| Code py files:", len(cpy), "| Code done flags:", len(flags), "| Code vs Stage3.7 snapshot mismatches:", len(mism), mism)
print("git diff --check rc:", chk.returncode, "| HEAD:", man["git_head"][:8], "| diff sha:", man["diff_head_sha256"][:12])

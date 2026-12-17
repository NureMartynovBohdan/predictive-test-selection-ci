"""READ-ONLY phase/defect/ambiguous counter. Usage: count_phases.py <project>
Reads df_clean cache (read-only), uses Code_opt/src. Writes JSON into preflight/phase_counts/."""
import sys, json, pickle, time
from pathlib import Path
OPT = Path(r"C:\Users\Bogdan\Desktop\ВУЗ\data maga\Code_opt")
CODE = Path(r"C:\Users\Bogdan\Desktop\ВУЗ\data maga\Code")
sys.path.insert(0, str(OPT / "src"))
import pandas as pd
from models import chrono_split_4
import run_experiment as R
from conformal import get_commit_applicability_map
from evaluate import _count_indeterminate_commits
from simulator import CIHistorySimulator
project = sys.argv[1]
slug = project.replace("@", "__")
if project == "apache@sling":
    ck = OPT / "outputs/runs/cross_project_equivalence_audit/shared_cache" / slug
else:
    ck = CODE / "outputs/runs/stage4_full_experiment/checkpoints" / slug
t0 = time.time()
sim = CIHistorySimulator(OPT / "rtp-torrent", project, label_policy="confirmed_new_fail")
with open(ck / "df_clean.pkl", "rb") as f: df = pickle.load(f)
with open(ck / "df_attrs.pkl", "rb") as f: df.attrs = dict(pickle.load(f))
tr, pr, co, te = chrono_split_4(df, R.TRAIN_FRAC, R.PROB_CALIB_FRAC, R.CONF_CALIB_FRAC, timeline_indices=df.attrs.get("timeline_indices"))
tr, pr, co, te = R._apply_phase_label_cutoffs(sim, "confirmed_new_fail", tr, pr, co, te)
out = {"project": project, "load_seconds": round(time.time() - t0, 1), "whole_df_label_status_pairs": df["label_status"].value_counts(dropna=False).to_dict() if "label_status" in df else {}, "phases": {}}
for name, ph in [("ConfCalib", co), ("Test", te)]:
    ph.attrs = dict(df.attrs)
    amap = get_commit_applicability_map(ph)
    pos = set(ph.loc[ph["label"] == 1, "commit"].astype(str).unique())
    app = inapp = d_app = d_inapp = d_unres = d_tree = 0
    for k, info in amap.items():
        sha = str(info.get("commit", k)); isapp = bool(info.get("applicable", False)); isdef = sha in pos
        sc = str(info.get("guarantee_scope", ""))
        if isapp: app += 1; d_app += isdef
        else:
            inapp += 1; d_inapp += isdef
            if sc == "inapplicable_unresolved_inventory": d_unres += isdef
            if sc == "inapplicable_missing_source_tree": d_tree += isdef
    ls = ph["label_status"].value_counts(dropna=False).to_dict() if "label_status" in ph else {}
    out["phases"][name] = {
        "n_commits": int(ph["commit"].nunique()), "n_pairs": int(len(ph)),
        "defective_commits_total": len(pos), "defective_applicable": int(d_app), "defective_inapplicable": int(d_inapp),
        "defective_inapp_unresolved_inventory": int(d_unres), "defective_inapp_missing_tree": int(d_tree),
        "commits_applicable": int(app), "commits_inapplicable": int(inapp),
        "n_indeterminate_commits": int(_count_indeterminate_commits(ph)),
        "label_status_pairs": {str(k): int(v) for k, v in ls.items()},
        "n_pairs_ambiguous_all": int(sum(v for k, v in ls.items() if str(k).startswith("ambiguous"))),
        "n_pairs_confirmed_flaky": int(ls.get("confirmed_flaky", 0)),
    }
(OPT / "outputs/runs/stage4_opt_full_20runs/preflight/phase_counts").mkdir(exist_ok=True)
(OPT / "outputs/runs/stage4_opt_full_20runs/preflight/phase_counts" / f"{slug}.json").write_text(json.dumps(out, indent=2, default=str), encoding="utf-8")
print(project, "done", round(time.time() - t0, 1))

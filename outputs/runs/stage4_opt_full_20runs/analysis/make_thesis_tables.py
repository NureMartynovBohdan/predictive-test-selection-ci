"""Read-only: builds thesis tables from final/*.csv into analysis/. Does not touch checkpoints or src."""
import pandas as pd, numpy as np, json, glob
from pathlib import Path
RUN = Path(__file__).resolve().parent.parent; F = RUN / "final"; O = Path(__file__).parent
SHORT = {"apache@sling": "sling", "l0rdn1kk0n@wicket-bootstrap": "wicket", "SonarSource@sonarqube": "sonar", "deeplearning4j@deeplearning4j": "dl4j"}
ORDER = ["wicket", "sonar", "dl4j", "sling"]
r = pd.read_csv(F / "results_raw.csv"); r["p"] = r.project.map(SHORT)
CON = ["global_conformal", "residual_risk"]
# T1 holdout, conformal methods
g = r[r.method.isin(CON)].groupby(["p", "method", "alpha"])
t1 = g.agg(seeds_threshold_available=("threshold_available", "sum"), N_test=("n_defective_commits", "mean"), M_missed_mean=("n_missed_defective_commits", "mean"),
           cmr_mean=("cmr", "mean"), U95_worst_seed=("cmr_clopper_pearson_one_sided_upper_95", "max"), pct_tests_selected=("pct_tests_selected", "mean"),
           pct_duration_saved=("pct_duration_saved", "mean"), meets_test_criteria=("meets_test_criteria", "sum"),
           n_def_conf_calib_valid=("n_def_conf_calib_valid", "mean")).reset_index()
t1["alpha_target_met_U95_lt_alpha"] = (t1.U95_worst_seed < t1.alpha)
t1["p"] = pd.Categorical(t1.p, ORDER); t1 = t1.sort_values(["p", "method", "alpha"]).round(4)
t1.to_csv(O / "T1_holdout_conformal.csv", index=False)
# T2 same-budget baselines vs conformal, alpha 0.10 and 0.20
t2 = r[r.alpha.isin([0.1, 0.2])].groupby(["p", "alpha", "method"]).agg(cmr_mean=("cmr", "mean"), pct_tests_selected=("pct_tests_selected", "mean"), pct_duration_saved=("pct_duration_saved", "mean")).reset_index()
keep = ["global_conformal", "residual_risk", "random_matched", "top_10pct", "top_30pct", "top_50pct", "recently_failed", "retest_all"]
t2 = t2[t2.method.isin(keep)]; t2["p"] = pd.Categorical(t2.p, ORDER); t2 = t2.sort_values(["p", "alpha", "method"]).round(4)
t2.to_csv(O / "T2_vs_baselines_holdout.csv", index=False)
# T3 rolling pooled
q = pd.read_csv(F / "results_rolling_pooled.csv"); q["p"] = q.project.map(SHORT)
t3 = q[["p", "method", "alpha", "n_windows_ok", "n_windows_insufficient_threshold", "pooled_n_def_test", "worst_seed_M", "worst_seed_N", "worst_seed_clopper_pearson_one_sided_upper_95",
        "meets_conf_criteria", "meets_test_criteria", "meets_min_test_defects_for_zero_miss", "pct_duration_saved_mean", "pct_tests_selected_mean"]].copy()
t3["p"] = pd.Categorical(t3.p, ORDER); t3 = t3.sort_values(["p", "method", "alpha"]).round(4)
t3.to_csv(O / "T3_rolling_pooled.csv", index=False)
# T4 counts (checkpoint-derived applicability + indeterminate)
rows = []
for f in sorted(glob.glob(str(RUN / "preflight/phase_counts/*.json"))):
    d = json.load(open(f)); pj = SHORT[d["project"]]
    s = r[(r.p == pj) & (r.method == "global_conformal") & (r.alpha == 0.1)].iloc[0]
    for ph, v in d["phases"].items():
        rows.append({"project": pj, "phase": ph, "commits": v["n_commits"], "defective_total": v["defective_commits_total"],
                     "defective_applicable": int(s.n_def_conf_calib_valid) if ph == "ConfCalib" else int(s.n_defective_applicable),
                     "n_indeterminate": v["n_indeterminate_commits"], "pairs_ambiguous": v["n_pairs_ambiguous_all"], "pairs_confirmed_flaky": v["n_pairs_confirmed_flaky"]})
t4 = pd.DataFrame(rows); t4["project"] = pd.Categorical(t4.project, ORDER); t4 = t4.sort_values(["project", "phase"]); t4.to_csv(O / "T4_defect_counts.csv", index=False)
# T5: minimal-N table (95% one-sided, 0..3 misses)
from scipy.stats import beta
rows = []
for tgt in (0.05, 0.10, 0.20):
    for m in range(4):
        n = m + 1
        while beta.ppf(0.95, m + 1, n - m) >= tgt: n += 1
        rows.append({"target_cmr": tgt, "allowed_misses": m, "min_N_defective_in_test": n})
pd.DataFrame(rows).to_csv(O / "T5_min_N.csv", index=False)
# markdown digest
with open(O / "thesis_tables.md", "w", encoding="utf-8") as f:
    for name, d in (("T4 Кількість дефектних комітів", t4), ("T5 Мінімальне N (95% одностороння межа Клоппера–Пірсона)", pd.read_csv(O / "T5_min_N.csv")),
                    ("T1 Holdout: conformal-методи (середнє по 5 seed, U95 — найгірший seed)", t1), ("T2 Порівняння з базовими політиками (α=0,10 і 0,20)", t2), ("T3 Rolling pooled (дедубльовані N)", t3)):
        f.write(f"## {name}\n\n{d.to_markdown(index=False)}\n\n")
print("ok", [p.name for p in O.iterdir()])

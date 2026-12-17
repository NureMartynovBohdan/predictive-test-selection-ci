"""Агрегує block_b_raw.csv -> block_b_summary.csv, block_b_feasibility.csv (read-only відносно решти артефактів)."""
import sys
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).parent))
from block_b_sim import feasibility_rows, OUT  # noqa

raw = pd.read_csv(OUT / "block_b_raw.csv")
chk = pd.read_csv(OUT / "block_b_baseline_check.csv")
keys = ["project", "D", "r", "alpha"]
agg = raw.groupby(keys).agg(
    n_seeds=("seed", "nunique"),
    n_cal_valid=("n_cal_valid", "first"), n_cal_after_D=("n_cal_after_D", "mean"),
    n_eff_mean=("n_eff_mean", "mean"), n_eff_min=("n_eff_min", "min"), n_eff_max=("n_eff_max", "max"),
    min_n_for_nonzero=("min_n_for_nonzero", "first"),
    p_threshold_available=("p_threshold_available", "mean"),
    lambda_mean=("lambda_mean", "mean"),
    n_test_defective=("n_test_defective", "first"),
    missed_mean=("missed_mean", "mean"), cmr_mean=("cmr_mean", "mean"),
    cmr_p95_worst_seed=("cmr_p95", "max"),
    frac_cmr_gt_alpha=("frac_cmr_gt_alpha", "mean"),
    pct_pairs_selected_mean=("pct_pairs_selected_mean", "mean"),
).reset_index()
order = ["deeplearning4j@deeplearning4j", "l0rdn1kk0n@wicket-bootstrap", "SonarSource@sonarqube", "apache@sling"]
agg["project"] = pd.Categorical(agg["project"], order, ordered=True)
agg = agg.sort_values(["project", "alpha", "D", "r"], ascending=[True, True, True, False])
agg.to_csv(OUT / "block_b_summary.csv", index=False, float_format="%.4f")

ncal = raw.groupby("project")["n_cal_valid"].first().to_dict()
pd.DataFrame(feasibility_rows(ncal)).to_csv(OUT / "block_b_feasibility.csv", index=False, float_format="%.4f")

print("baseline_check: %d/%d rows match; projects=%s" % (chk.match_lambda_missed.sum(), len(chk), sorted(chk.project.unique())))
print(agg[(agg.alpha == 0.10) | (agg.alpha == 0.20)].to_string(index=False, float_format=lambda x: f"{x:.3f}"))

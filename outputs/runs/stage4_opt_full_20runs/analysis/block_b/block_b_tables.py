"""Таблиці для block_b_report.md / docx / README з block_b_summary.csv та block_b_feasibility.csv."""
import sys
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).parent))
from block_b_sim import OUT  # noqa

s = pd.read_csv(OUT / "block_b_summary.csv")
f = pd.read_csv(OUT / "block_b_feasibility.csv")
short = {"deeplearning4j@deeplearning4j": "dl4j", "l0rdn1kk0n@wicket-bootstrap": "wicket",
         "SonarSource@sonarqube": "sonar", "apache@sling": "sling"}
s["proj"] = s.project.map(short); f["proj"] = f.project.map(short)
out = []

# B1: P(поріг доступний), D=0
t = s[s.D == 0].pivot_table(index=["proj", "alpha"], columns="r", values="p_threshold_available")
t = t[[1.0, 0.5, 0.2]]; t.columns = ["r=100%", "r=50%", "r=20%"]
out += ["### B1. Імовірність, що conformal-поріг доступний (D=0; Bernoulli-повтори, середнє по seed)\n", t.round(3).to_markdown(), ""]

# B2: вплив D при r=100%
t = s[s.r == 1.0].pivot_table(index=["proj", "alpha"], columns="D", values=["n_eff_mean", "lambda_mean"])
t.columns = [f"{a}(D={b})" for a, b in t.columns]
out += ["### B2. Вплив затримки D при r=100% (n_eff — кількість дефектних комітів у калібруванні; λ — середній поріг)\n", t.round(4).to_markdown(), ""]

# B3: мінімальна r для 95% доступності (точно, біном)
m = f[f.r == "r_min_for_95pct_availability"].copy()
m["r_min"] = m.p_threshold_available_exact.astype(float)
t = m.pivot_table(index="proj", columns="alpha", values="r_min")
out += ["### B3. Мінімальна частка повних прогонів r для доступності порога ≥ 95% (точний біноміальний розрахунок; NaN — навіть r=100% не вистачає)\n", t.round(3).to_markdown(), ""]

# B4: CMR у динаміці для D=0, 20 × r
t = s[s.alpha.isin([0.10, 0.20]) & s.D.isin([0, 20])].copy()
t = t[["proj", "alpha", "D", "r", "n_test_defective", "p_threshold_available", "cmr_mean", "cmr_p95_worst_seed", "frac_cmr_gt_alpha", "pct_pairs_selected_mean"]]
out += ["### B4. CMR на Test (лише повтори з доступним порогом) і частка відібраних пар\n", t.round(3).to_markdown(index=False), ""]
(OUT / "block_b_tables.md").write_text("\n".join(out), encoding="utf-8")
print("\n".join(out[:9]))

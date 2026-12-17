"""Графіки Блока Б: доступність порога та CMR залежно від r (D=0 і D=20)."""
import sys
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
sys.path.insert(0, str(Path(__file__).parent))
from block_b_sim import OUT  # noqa

s = pd.read_csv(OUT / "block_b_summary.csv")
short = {"deeplearning4j@deeplearning4j": "dl4j", "l0rdn1kk0n@wicket-bootstrap": "wicket",
         "SonarSource@sonarqube": "sonar", "apache@sling": "sling"}
col = {"dl4j": "#7f7f7f", "wicket": "#1f77b4", "sonar": "#d62728", "sling": "#2ca02c"}
s["proj"] = s.project.map(short)
fig, ax = plt.subplots(2, 2, figsize=(10, 7), sharex=True)
for j, a in enumerate([0.10, 0.20]):
    for p, g in s[(s.alpha == a) & (s.D == 0)].groupby("proj"):
        g = g.sort_values("r")
        ax[0, j].plot(g.r * 100, g.p_threshold_available * 100, "o-", color=col[p], label=p)
        gg = g[g.p_threshold_available >= 0.05].dropna(subset=["cmr_mean"])  # без точок, де поріг майже не існує
        if len(gg):
            ax[1, j].plot(gg.r * 100, gg.cmr_mean * 100, "o-", color=col[p], label=p)
            ax[1, j].plot(gg.r * 100, gg.cmr_p95_worst_seed * 100, "--", color=col[p], alpha=0.6)
    for p, g in s[(s.alpha == a) & (s.D == 20) & (s.r == 1.0)].groupby("proj"):
        pass
    ax[0, j].set_title(f"α = {a:.2f}: P(поріг доступний), D = 0", fontsize=10)
    ax[0, j].set_ylim(-3, 103)
    ax[1, j].axhline(a * 100, color="k", ls=":", lw=1)
    ax[1, j].set_title(f"α = {a:.2f}: CMR на Test (лінія — середнє, пунктир — p95)", fontsize=10)
    ax[1, j].set_xlabel("частка повних прогонів r, %")
    ax[0, j].set_ylabel("%"); ax[1, j].set_ylabel("CMR, %")
    ax[1, j].set_xticks([20, 50, 100])
for a_ in ax.ravel():
    a_.grid(alpha=0.3)
ax[0, 0].legend(title="проєкт")
fig.suptitle("Блок Б (спрощений): вплив частки повних прогонів r. N у Test: dl4j 4, sonar 8, wicket 10, sling 211.\nCMR показано лише там, де поріг доступний у ≥5% повторів; пунктир — p95 найгіршого seed", fontsize=9)
fig.tight_layout()
fig.savefig(OUT / "block_b_fig.png", dpi=130)
print("fig ok")

# Cross-Project Equivalence Audit (`Code` Stage 3.7 vs `Code_opt`)

## 1. Executive Summary
**Verdict: EQUIVALENT_ACROSS_ALL_4_PROJECTS**

Cross-project paired validation between unmodified Stage 3.7 `Code` (sibling repository) and optimized `Code_opt` passed across all four RTPTorrent projects (`l0rdn1kk0n@wicket-bootstrap`, `deeplearning4j@deeplearning4j`, `SonarSource@sonarqube`, and `apache@sling`), alongside `146/146` regression tests and an adversarial edge-case differential suite.

- Original `Code` repository, Stage 3.7 SHA256 snapshot (`orig_sha256_mismatches=[]`), and all `13/20` Stage 4 checkpoints remain untouched.
- Full Stage 4 was **not** resumed and results from `Code` and `Code_opt` were **not** merged.

## 2. Speedup Summary by Project (Compute Time: Holdout + Rolling)

| Project | Seed | Original `Code` (s) | Optimized `Code_opt` (s) | Holdout (s) | Rolling (s) | Speedup |
|---|---:|---:|---:|---:|---:|---:|
| `l0rdn1kk0n@wicket-bootstrap` | 0 | `15,099.32` *(incl. sleep)* | `39.83` | `8,653.66` -> `29.31` | `6,445.55` -> `10.52` | **379.09x** *(40.9x vs fast seed 4)* |
| `deeplearning4j@deeplearning4j` | 0 | `2,244.02` | `22.35` | `1,669.51` -> `12.10` | `574.41` -> `10.26` | **100.40x** |
| `SonarSource@sonarqube` | 1 | `14,261.75` | `410.96` | `11,120.70` -> `238.45` | `3,140.58` -> `172.51` | **34.70x** |
| `apache@sling` | 0 | `88,647.50` | `971.89` | `66,924.25` -> `470.32` | `21,723.26` -> `501.57` | **91.21x** |

## 3. Output & Diagnostic Equivalence by Project

| Project (Seed) | `holdout.csv` `(64, 138)` | `rolling.csv` `(24, 77)` | `miss.csv` | `diag.npz` (`y_true`, `probs*`, `bss*`, `calibrator`) |
|---|---|---|---|---|
| `l0rdn1kk0n@wicket-bootstrap` (0) | `max_diff = 2.22e-16` *(1 ULP on `apfdc`/`conditional_apfdc` at `alpha=0.15, residual_risk_cost_aware`: `0.6860195942872023` vs `...25`)* | `0.000e+00` (`diffs=[]`) | `(2, 19)`, `0.000e+00` | Bit-exact (`5,578` rows) |
| `deeplearning4j@deeplearning4j` (0) | `0.000e+00` (`diffs=[]`) | `0.000e+00` (`diffs=[]`) | `(8, 19)`, `0.000e+00` | Bit-exact (`1,103` rows) |
| `SonarSource@sonarqube` (1) | `0.000e+00` (`diffs=[]`) | `0.000e+00` (`diffs=[]`) | `(6, 19)`, `0.000e+00` | Bit-exact (`642,636` rows) |
| `apache@sling` (0) | `0.000e+00` (`diffs=[]`) | `0.000e+00` (`diffs=[]`) | `(448, 19)`, `0.000e+00` | Bit-exact (`189,324` rows) |

## 4. Direct Selected-Tests & Commit-Decisions Verification
Verified exact row-index equality (`list(orig.index) == list(opt.index)`), exact threshold equality (`lambda`, `tau`), and exact per-commit `selection_status` / `n_selected_commit` for `select_tests_global()` and `select_tests_residual_all_commits()` between `Code` and `Code_opt`:
- `l0rdn1kk0n@wicket-bootstrap` (`seed=0`, `121` test commits):
  - `alpha=0.10`: `global_n=2,178`, `residual_n=1,964` — exact match
  - `alpha=0.15`: `global_n=1,788`, `residual_n=1,806` — exact match
  - `alpha=0.20`: `global_n=1,738`, `residual_n=1,791` — exact match
- `deeplearning4j@deeplearning4j` (`seed=0`, `186` test commits, `alpha=0.20`): `global_n=17,352`, `residual_n=11,252` — exact match (`alpha=0.05/0.10/0.15` abstained identically with `UNAVAILABLE`)
- `apache@sling` (`seed=0`, `987` test commits, `alpha=0.20`): `global_n=629,109`, `residual_n=282,672` — exact match

## 5. Edge-Case Differential Audit (`stage4_edge_and_selection_diff_audit.py`)
`ALL_ADVERSARIAL_EDGE_CASES_PASSED_BIT_EXACT=True` comparing `Code/src` vs `Code_opt/src` directly on:
1. **`NaN` handling**: `NaN` durations, `NaN` / negative `last_fail_dist`, `label=NaN` (`unobserved` / `unknown_parent`), `NaN` thresholds (`threshold_available=False` -> abstention), `NaN` in `exact_budget_saving` vs `partial_observed_budget_saving`.
2. **Empty groups & 0-row commits**: `df.iloc[:0]` and 0-row commits carried in `df.attrs["commit_inventory_metadata"]` across `confirmed_empty`, `partial_static_inventory`, `commit_inventory_unresolved`, and missing `source_tree_available=False`.
3. **Equal thresholds & probability ties**: exact `probs == threshold` (`>= threshold` boundary), ties in `_deterministic_sort`, `_find_residual_cutoff_exact()` boundary verification, ties in `cost_aware`, `qtf`, `latest_fail_cc`, `recently_failed`, and `baseline_top_k_pct`.
4. **Unknown durations**: `duration_total_known=False`, `duration_total_status="partial_unknown"`, all-`NaN` commit durations across `compute_budget_saved()`, `compute_ttff_stats()`, and `compute_apfdc()`.
5. **Unresolved inventory**: `commit_inventory_unresolved`, `source_tree_available=False`, `partial_static_inventory` with sole-unresolved failing tests across `compute_conformal_scores()`, `compute_tau_residual()`, `select_tests_global()`, `select_tests_residual_all_commits()`, `evaluate_selection()`, and `analyze_miss_causes()`.

## 6. Artifacts Produced (Isolated Inside `Code_opt`)
- Comparison JSON: [cross_project_comparison_summary.json](cross_project_comparison_summary.json)
- Wicket 0 & DL4J 0 (`Code_opt`): [opt/checkpoints](opt/checkpoints)
- Apache Sling 0 (`Code` orig vs `Code_opt` opt): [orig/checkpoints/apache__sling](orig/checkpoints/apache__sling) vs [opt/checkpoints/apache__sling](opt/checkpoints/apache__sling)

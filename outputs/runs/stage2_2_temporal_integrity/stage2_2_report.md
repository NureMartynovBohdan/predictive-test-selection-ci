# Stage 2.2 Report: Temporal Integrity, Fixed Phase Boundaries & Evaluability Coverage

Generated without running ML/conformal calibration and without modifying model, features, or prior experiment runs (`2026-12-04_17-59_all4_seeds5/`).

## 1. Full Chronological Registry & Fixed Phase Sizes (`git_parent`-filtered protocol)

| Project | Total Timeline Commits | Evaluable CI Commits | Unresolved Mapping | Unresolved Parent (Evaluated w/ Unknown Parent) | Partially Observed | Fully Observed | Confirmed Evaluability (%) | Strict Parent-Known Coverage (%) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| apache@sling | 4933 | 4933 | 0 | 791 | 3980 | 162 | 100.00% | 83.97% |
| l0rdn1kk0n@wicket-bootstrap | 795 | 655 | 140 | 53 | 599 | 3 | 82.39% | 75.72% |
| SonarSource@sonarqube | 2973 | 2181 | 792 | 60 | 1716 | 405 | 73.36% | 71.34% |
| deeplearning4j@deeplearning4j | 927 | 927 | 0 | 166 | 653 | 108 | 100.00% | 82.09% |

## 2. CMR Denominator vs Unresolved / Potentially Defective Commits (`Test` Phase & `ALL_PHASES`)

> **Statistical Caveat:** Restricted `CMR` evaluated solely over `confirmed_defective_commits` (`label == 1`) is **NOT** a full population guarantee across all CI commits whenever `evaluability_coverage < 100%`. Potentially defective commits in `unresolved_mapping` and `unresolved_parent` are excluded from binary labels rather than coerced to `label = 0`, and reported alongside restricted `CMR`.

| Project | Scope | Total Commits | Confirmed Defective (`label=1`) | Confirmed Missed (`retest_all` / ML status) | Unavailable for Full Eval (`unres_map` + `unres_par` + `no_ci`) | Potentially Defective Unresolved (`raw_fail` or S0 `label=1`) | Confirmed CI Coverage | Strict Parent-Known Coverage | Best $U_{95}$ (0 miss) |
| --- | --- | ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: |
| apache@sling | Test | 987 | 211 | 0 (pending_stage3_full_experiment) | 106 (0 map + 106 par) | 106 (S0 def: 1) | 100.00% | 89.26% | 0.0141 |
| apache@sling | ALL_PHASES | 4933 | 758 | 0 (pending_stage3_full_experiment) | 791 (0 map + 791 par) | 791 (S0 def: 1) | 100.00% | 83.97% | 0.0039 |
| l0rdn1kk0n@wicket-bootstrap | Test | 159 | 10 | 0 (pending_stage3_full_experiment) | 52 (38 map + 14 par) | 39 (S0 def: 1) | 76.10% | 67.30% | 0.2589 |
| l0rdn1kk0n@wicket-bootstrap | ALL_PHASES | 795 | 67 | 0 (pending_stage3_full_experiment) | 193 (140 map + 53 par) | 127 (S0 def: 18) | 82.39% | 75.72% | 0.0437 |
| SonarSource@sonarqube | Test | 595 | 8 | 0 (pending_stage3_full_experiment) | 182 (179 map + 3 par) | 7 (S0 def: 1) | 69.92% | 69.41% | 0.3123 |
| SonarSource@sonarqube | ALL_PHASES | 2973 | 62 | 0 (pending_stage3_full_experiment) | 852 (792 map + 60 par) | 137 (S0 def: 19) | 73.36% | 71.34% | 0.0472 |
| deeplearning4j@deeplearning4j | Test | 186 | 7 | 0 (pending_stage3_full_experiment) | 19 (0 map + 19 par) | 19 (S0 def: 0) | 100.00% | 89.78% | 0.3482 |
| deeplearning4j@deeplearning4j | ALL_PHASES | 927 | 43 | 0 (pending_stage3_full_experiment) | 166 (0 map + 166 par) | 166 (S0 def: 3) | 100.00% | 82.09% | 0.0673 |

## 3. Stage 0 → Stage 2.2 Phase Transition Matrix (`git_parent`)

| Project | Category | Commits | S0 Defective | Stage 2.2 Defective | Concrete SHAs (preview if >8; full list in CSV) |
| --- | --- | ---: | ---: | ---: | --- |
| apache@sling | Train -> Train | 0 | 0 | 0 | (count=0) |
| apache@sling | ProbCalib -> ProbCalib | 0 | 0 | 0 | (count=0) |
| apache@sling | ConfCalib -> ConfCalib | 0 | 0 | 0 | (count=0) |
| apache@sling | Test -> Test | 241 | 53 | 53 | (count=241) |
| apache@sling | Phase changed | 963 | 207 | 207 | e45f8ce89c; a47f916a0f; 1fbcc6de24; ca2689565d; b64ed49aff; 260eb58a64; c6fb2ac3b7; 46d567cb2a ... (+955 more in phase_transition_matrix.csv) |
| apache@sling | Removed from evaluable set | 0 | 0 | 0 |  |
| apache@sling | Newly added | 3729 | 0 | 498 | ca1a02c950; 89fd4b513f; cca5cd0d2f; 4fc66a5e38; 205553c1b1; ec797d4d09; ac8b5a26be; c341e41fae ... (+3721 more in phase_transition_matrix.csv) |
| l0rdn1kk0n@wicket-bootstrap | Train -> Train | 341 | 21 | 20 | (count=341) |
| l0rdn1kk0n@wicket-bootstrap | ProbCalib -> ProbCalib | 98 | 19 | 20 | (count=98) |
| l0rdn1kk0n@wicket-bootstrap | ConfCalib -> ConfCalib | 94 | 22 | 17 | (count=94) |
| l0rdn1kk0n@wicket-bootstrap | Test -> Test | 121 | 11 | 10 | (count=121) |
| l0rdn1kk0n@wicket-bootstrap | Phase changed | 0 | 0 | 0 |  |
| l0rdn1kk0n@wicket-bootstrap | Removed from evaluable set | 141 | 9 | 0 | 298f6902e3; 7bb26265ba; da73b3f351; efe39c2c23; 23d11946b8; 64952bd0e9; 6e19dd925c; bcea015b01 ... (+133 more in phase_transition_matrix.csv) |
| l0rdn1kk0n@wicket-bootstrap | Newly added | 1 | 0 | 0 | cf517e1c67 |
| SonarSource@sonarqube | Train -> Train | 1125 | 46 | 36 | (count=1125) |
| SonarSource@sonarqube | ProbCalib -> ProbCalib | 324 | 11 | 6 | (count=324) |
| SonarSource@sonarqube | ConfCalib -> ConfCalib | 316 | 14 | 12 | (count=316) |
| SonarSource@sonarqube | Test -> Test | 416 | 9 | 8 | (count=416) |
| SonarSource@sonarqube | Phase changed | 0 | 0 | 0 |  |
| SonarSource@sonarqube | Removed from evaluable set | 792 | 0 | 0 | a056b278e3; 32c9f180f0; 9b9a2ae771; 81a4f4ad2c; 12ccd9132e; 5b16186c84; 122ab825a9; d1f5fafa49 ... (+784 more in phase_transition_matrix.csv) |
| SonarSource@sonarqube | Newly added | 0 | 0 | 0 |  |
| deeplearning4j@deeplearning4j | Train -> Train | 409 | 20 | 20 | (count=409) |
| deeplearning4j@deeplearning4j | ProbCalib -> ProbCalib | 74 | 4 | 4 | (count=74) |
| deeplearning4j@deeplearning4j | ConfCalib -> ConfCalib | 58 | 4 | 4 | (count=58) |
| deeplearning4j@deeplearning4j | Test -> Test | 122 | 4 | 4 | (count=122) |
| deeplearning4j@deeplearning4j | Phase changed | 142 | 6 | 5 | 5650d6e99d; c0385e4ff7; 36660f4157; 2d2daeb6f2; 67ffee2c43; 9a5584fd76; 741df627aa; def18dde70 ... (+134 more in phase_transition_matrix.csv) |
| deeplearning4j@deeplearning4j | Removed from evaluable set | 28 | 2 | 0 | 895317a357; 122e912b3d; 116e3a1d61; b5b3e82a35; 7f38253b5f; 2e43fabb20; caae2bb578; 43ddb3116a ... (+20 more in phase_transition_matrix.csv) |
| deeplearning4j@deeplearning4j | Newly added | 122 | 0 | 6 | 98d7c9646b; d7ff938869; 09066f0b55; 8e03a291ec; 8f0ff63b57; 69af46f4c2; fb89ca931d; 4e36c66da0 ... (+114 more in phase_transition_matrix.csv) |

## 4. Per-Project Verification (Wicket, SonarQube, Sling, Deeplearning4j)

### 4.1 `l0rdn1kk0n@wicket-bootstrap` (Fixed Boundaries vs Boundary Drift)
- Full chronological `git_parent` timeline preserved at **795** commits (`655` evaluable + `140` `unresolved_mapping`; `397 Train / 119 ProbCalib / 120 ConfCalib / 159 Test`), eliminating ALL `38` boundary shifts that occurred when slicing over `655` commits in naive Stage 2.
- **`4eef44a313`** (`29` positive pairs): `stage0_phase=ConfCalib`, `stage2_shifted_phase=Test` (artificial drift in naive Stage 2), `stage2_2_fixed_phase=ConfCalib` (`boundary_shift_fixed_by_stage2_2=True`). **Stays cleanly in `ConfCalib`.**
- **`b68b751419`** (`Test` commit): `stage0_n_label_1=29` → `stage2_2_n_label_1=0`, `commit_evaluation_status=unresolved_parent`, `parent_mapping_status=unresolved_mapping`, `unresolved_due_to_parent_mapping=True` (Git parent `72183f394c` has 2-SHA ambiguous job `77857725`).
- **Honest `Test` defective count comparison:** Stage 0 had **`11`** positive `Test` commits; under fixed Stage 2.2 phase boundaries, `Test` has **`10`** confirmed positive commits (`290` `label=1` pairs, exact subset of Stage 0 minus `b68b751419` which became `unresolved_parent`), **NOT `11`** — proving Stage 2's apparent `11` had relied on `4eef44a313` shifting across the `ConfCalib -> Test` boundary!
- Overall Wicket defective cascade: `9` direct excluded + `7` `unresolved_due_to_parent_mapping` + `1` cleaned parent gain (`0ec66dbf5a`, `stage2_2_n_label_1=29`) -> confirmed defective commits by fixed phase: Train=20, ProbCalib=20, ConfCalib=17, Test=10.

### 4.2 `SonarSource@sonarqube` (792 Unresolved + 18 Parent Cascades)
- Full chronological `git_parent` timeline preserved at **2,973** commits (`2,181` evaluable + `792` `unresolved_mapping`; `1,486 Train / 446 ProbCalib / 446 ConfCalib / 595 Test`, `0` boundary shift).
- Direct positive losses among `792` excluded: **`0`**; cascading positive losses due to excluded `^1` parent (`unresolved_due_to_parent_mapping=True`): **`18`** (`80 -> 62`), including `Test` commit **`c844886cf4`** (`stage0_phase=Test`, `stage2_2_fixed_phase=Test`, `stage0_n_label_1=1` -> `stage2_2_n_label_1=0`, `commit_evaluation_status=unresolved_parent`, parent `26c2600790`).

### 4.3 `apache@sling` (4,933 Chronological Commits & Matrix Safety)
- Preserved **4,933** `git_parent` chronological commits cleanly partitioned into fixed phases (`Train=2466, ProbCalib=740, ConfCalib=740, Test=987`, `0` overlap): confirmed defective commits by phase = Train=269, ProbCalib=171, ConfCalib=107, Test=211.
- All `1,642` cross-job sibling mixed pairs under same `build_id` remain `ambiguous_cross_job_matrix` (`label=None`, `confirmed_flaky=0`, `extra_retry_attempts=0` on matrix builds).

### 4.4 `deeplearning4j@deeplearning4j` (122 Verified PRs, 7 Test Defective, Unresolved Untouched)
- Full chronological `git_parent` timeline = **927** commits (`463 Train / 139 ProbCalib / 139 ConfCalib / 186 Test`); job mapping status breakdown = `{'unique_mapping': 808, 'resolved_from_travistorrent_pr_and_git_fetch': 122, 'missing_mapping': 56, 'resolved_from_travistorrent_non_pr': 51, 'ambiguous_mapping': 1}` (`122` `resolved_from_travistorrent_pr_and_git_fetch`, `56` `missing_mapping`, `1` `ambiguous_mapping` `102323770`).
- Confirmed defective commits by fixed phase: Train=22, ProbCalib=7, ConfCalib=7, Test=7 (`Test` retains all **7** confirmed defective commits).
- Zero synthetic `commit-test` pairs created for `56` missing jobs or ambiguous job `102323770`.

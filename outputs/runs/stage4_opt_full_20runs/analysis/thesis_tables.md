## T4 Кількість дефектних комітів

| project   | phase     |   commits |   defective_total |   defective_applicable |   n_indeterminate |   pairs_ambiguous |   pairs_confirmed_flaky |
|:----------|:----------|----------:|------------------:|-----------------------:|------------------:|------------------:|------------------------:|
| wicket    | ConfCalib |        95 |                17 |                     17 |                17 |                29 |                       0 |
| wicket    | Test      |       121 |                10 |                     10 |                17 |                87 |                       0 |
| sonar     | ConfCalib |       316 |                12 |                     12 |                18 |                 8 |                       0 |
| sonar     | Test      |       416 |                 8 |                      8 |                 6 |                 3 |                       0 |
| dl4j      | ConfCalib |       139 |                 7 |                      5 |                19 |                 0 |                       0 |
| dl4j      | Test      |       186 |                 7 |                      4 |                19 |                 0 |                       0 |
| sling     | ConfCalib |       740 |               107 |                    107 |               121 |                 0 |                       0 |
| sling     | Test      |       987 |               211 |                    211 |               105 |                 0 |                       0 |

## T5 Мінімальне N (95% одностороння межа Клоппера–Пірсона)

|   target_cmr |   allowed_misses |   min_N_defective_in_test |
|-------------:|-----------------:|--------------------------:|
|         0.05 |                0 |                        59 |
|         0.05 |                1 |                        93 |
|         0.05 |                2 |                       124 |
|         0.05 |                3 |                       153 |
|         0.1  |                0 |                        29 |
|         0.1  |                1 |                        46 |
|         0.1  |                2 |                        61 |
|         0.1  |                3 |                        76 |
|         0.2  |                0 |                        14 |
|         0.2  |                1 |                        22 |
|         0.2  |                2 |                        30 |
|         0.2  |                3 |                        37 |

## T1 Holdout: conformal-методи (середнє по 5 seed, U95 — найгірший seed)

| p      | method           |   alpha |   seeds_threshold_available |   N_test |   M_missed_mean |   cmr_mean |   U95_worst_seed |   pct_tests_selected |   pct_duration_saved |   meets_test_criteria |   n_def_conf_calib_valid | alpha_target_met_U95_lt_alpha   |
|:-------|:-----------------|--------:|----------------------------:|---------:|----------------:|-----------:|-----------------:|---------------------:|---------------------:|----------------------:|-------------------------:|:--------------------------------|
| wicket | global_conformal |    0.05 |                           0 |       10 |             0   |   nan      |         nan      |             nan      |             nan      |                     0 |                       17 | False                           |
| wicket | global_conformal |    0.1  |                           5 |       10 |             0   |     0      |           0.2589 |               0.3078 |               0.6892 |                     0 |                       17 | False                           |
| wicket | global_conformal |    0.15 |                           5 |       10 |             0   |     0      |           0.2589 |               0.2527 |               0.7476 |                     0 |                       17 | False                           |
| wicket | global_conformal |    0.2  |                           5 |       10 |             0   |     0      |           0.2589 |               0.2456 |               0.7538 |                     0 |                       17 | False                           |
| wicket | residual_risk    |    0.05 |                           0 |       10 |             0   |   nan      |         nan      |             nan      |             nan      |                     0 |                       17 | False                           |
| wicket | residual_risk    |    0.1  |                           5 |       10 |             0   |     0      |           0.2589 |               0.2776 |               0.7317 |                     0 |                       17 | False                           |
| wicket | residual_risk    |    0.15 |                           5 |       10 |             1   |     0.1    |           0.3942 |               0.2552 |               0.7528 |                     0 |                       17 | False                           |
| wicket | residual_risk    |    0.2  |                           5 |       10 |             1   |     0.1    |           0.3942 |               0.2531 |               0.7542 |                     0 |                       17 | False                           |
| sonar  | global_conformal |    0.05 |                           0 |        8 |             0   |   nan      |         nan      |             nan      |             nan      |                     0 |                       12 | False                           |
| sonar  | global_conformal |    0.1  |                           5 |        8 |             0.2 |     0.025  |           0.4707 |               0.9198 |               0.0099 |                     0 |                       12 | False                           |
| sonar  | global_conformal |    0.15 |                           5 |        8 |             0.2 |     0.025  |           0.4707 |               0.9198 |               0.0099 |                     0 |                       12 | False                           |
| sonar  | global_conformal |    0.2  |                           5 |        8 |             0.2 |     0.025  |           0.4707 |               0.9198 |               0.0099 |                     0 |                       12 | False                           |
| sonar  | residual_risk    |    0.05 |                           0 |        8 |             0   |   nan      |         nan      |             nan      |             nan      |                     0 |                       12 | False                           |
| sonar  | residual_risk    |    0.1  |                           5 |        8 |             1.8 |     0.225  |           0.7108 |               0.628  |               0.1404 |                     0 |                       12 | False                           |
| sonar  | residual_risk    |    0.15 |                           5 |        8 |             1.8 |     0.225  |           0.7108 |               0.628  |               0.1404 |                     0 |                       12 | False                           |
| sonar  | residual_risk    |    0.2  |                           5 |        8 |             2.4 |     0.3    |           0.8071 |               0.5733 |               0.1588 |                     0 |                       12 | False                           |
| dl4j   | global_conformal |    0.05 |                           0 |        4 |             0   |   nan      |         nan      |             nan      |             nan      |                     0 |                        5 | False                           |
| dl4j   | global_conformal |    0.1  |                           0 |        4 |             0   |   nan      |         nan      |             nan      |             nan      |                     0 |                        5 | False                           |
| dl4j   | global_conformal |    0.15 |                           0 |        4 |             0   |   nan      |         nan      |             nan      |             nan      |                     0 |                        5 | False                           |
| dl4j   | global_conformal |    0.2  |                           5 |        4 |             1   |     0.25   |           0.7514 |               0.9579 |               0.151  |                     0 |                        5 | False                           |
| dl4j   | residual_risk    |    0.05 |                           0 |        4 |             0   |   nan      |         nan      |             nan      |             nan      |                     0 |                        5 | False                           |
| dl4j   | residual_risk    |    0.1  |                           0 |        4 |             0   |   nan      |         nan      |             nan      |             nan      |                     0 |                        5 | False                           |
| dl4j   | residual_risk    |    0.15 |                           0 |        4 |             0   |   nan      |         nan      |             nan      |             nan      |                     0 |                        5 | False                           |
| dl4j   | residual_risk    |    0.2  |                           5 |        4 |             1   |     0.25   |           0.7514 |               0.6211 |               0.2288 |                     0 |                        5 | False                           |
| sling  | global_conformal |    0.05 |                           5 |      211 |            42   |     0.1991 |           0.2497 |               0.9983 |               0.003  |                     0 |                      107 | False                           |
| sling  | global_conformal |    0.1  |                           5 |      211 |            42   |     0.1991 |           0.2497 |               0.9983 |               0.003  |                     0 |                      107 | False                           |
| sling  | global_conformal |    0.15 |                           5 |      211 |            42   |     0.1991 |           0.2497 |               0.9983 |               0.003  |                     0 |                      107 | False                           |
| sling  | global_conformal |    0.2  |                           5 |      211 |            45.4 |     0.2152 |           0.3349 |               0.8579 |               0.0376 |                     0 |                      107 | False                           |
| sling  | residual_risk    |    0.05 |                           5 |      211 |            53   |     0.2512 |           0.389  |               0.5973 |               0.1538 |                     0 |                      107 | False                           |
| sling  | residual_risk    |    0.1  |                           5 |      211 |            54   |     0.2559 |           0.389  |               0.5704 |               0.1772 |                     0 |                      107 | False                           |
| sling  | residual_risk    |    0.15 |                           5 |      211 |            54.2 |     0.2569 |           0.389  |               0.5391 |               0.1851 |                     0 |                      107 | False                           |
| sling  | residual_risk    |    0.2  |                           5 |      211 |            58   |     0.2749 |           0.389  |               0.3758 |               0.2594 |                     0 |                      107 | False                           |

## T2 Порівняння з базовими політиками (α=0,10 і 0,20)

| p      |   alpha | method           |   cmr_mean |   pct_tests_selected |   pct_duration_saved |
|:-------|--------:|:-----------------|-----------:|---------------------:|---------------------:|
| wicket |     0.1 | global_conformal |     0      |               0.3078 |               0.6892 |
| wicket |     0.1 | random_matched   |     0      |               0.3078 |               0.6821 |
| wicket |     0.1 | recently_failed  |     0      |               0.3936 |               0.6292 |
| wicket |     0.1 | residual_risk    |     0      |               0.2776 |               0.7317 |
| wicket |     0.1 | retest_all       |     0      |               1      |               0      |
| wicket |     0.1 | top_10pct        |     0      |               0.1044 |               0.9305 |
| wicket |     0.1 | top_30pct        |     0      |               0.3096 |               0.7317 |
| wicket |     0.1 | top_50pct        |     0      |               0.5001 |               0.5299 |
| wicket |     0.2 | global_conformal |     0      |               0.2456 |               0.7538 |
| wicket |     0.2 | random_matched   |     0.04   |               0.2456 |               0.7435 |
| wicket |     0.2 | recently_failed  |     0      |               0.3936 |               0.6292 |
| wicket |     0.2 | residual_risk    |     0.1    |               0.2531 |               0.7542 |
| wicket |     0.2 | retest_all       |     0      |               1      |               0      |
| wicket |     0.2 | top_10pct        |     0      |               0.1044 |               0.9305 |
| wicket |     0.2 | top_30pct        |     0      |               0.3096 |               0.7317 |
| wicket |     0.2 | top_50pct        |     0      |               0.5001 |               0.5299 |
| sonar  |     0.1 | global_conformal |     0.025  |               0.9198 |               0.0099 |
| sonar  |     0.1 | random_matched   |     0.075  |               0.9198 |               0.08   |
| sonar  |     0.1 | recently_failed  |     1      |               0.002  |               0.993  |
| sonar  |     0.1 | residual_risk    |     0.225  |               0.628  |               0.1404 |
| sonar  |     0.1 | retest_all       |     0      |               1      |               0      |
| sonar  |     0.1 | top_10pct        |     0.775  |               0.1002 |               0.4671 |
| sonar  |     0.1 | top_30pct        |     0.45   |               0.3001 |               0.2307 |
| sonar  |     0.1 | top_50pct        |     0.2    |               0.4999 |               0.1689 |
| sonar  |     0.2 | global_conformal |     0.025  |               0.9198 |               0.0099 |
| sonar  |     0.2 | random_matched   |     0.05   |               0.9198 |               0.0808 |
| sonar  |     0.2 | recently_failed  |     1      |               0.002  |               0.993  |
| sonar  |     0.2 | residual_risk    |     0.3    |               0.5733 |               0.1588 |
| sonar  |     0.2 | retest_all       |     0      |               1      |               0      |
| sonar  |     0.2 | top_10pct        |     0.775  |               0.1002 |               0.4671 |
| sonar  |     0.2 | top_30pct        |     0.45   |               0.3001 |               0.2307 |
| sonar  |     0.2 | top_50pct        |     0.2    |               0.4999 |               0.1689 |
| dl4j   |     0.1 | global_conformal |   nan      |             nan      |             nan      |
| dl4j   |     0.1 | random_matched   |   nan      |             nan      |             nan      |
| dl4j   |     0.1 | recently_failed  |     0.25   |               0.0834 |               0.8338 |
| dl4j   |     0.1 | residual_risk    |   nan      |             nan      |             nan      |
| dl4j   |     0.1 | retest_all       |     0      |               1      |               0      |
| dl4j   |     0.1 | top_10pct        |     1      |               0.1039 |               0.9825 |
| dl4j   |     0.1 | top_30pct        |     0.5    |               0.3036 |               0.8986 |
| dl4j   |     0.1 | top_50pct        |     0.5    |               0.5007 |               0.7704 |
| dl4j   |     0.2 | global_conformal |     0.25   |               0.9579 |               0.151  |
| dl4j   |     0.2 | random_matched   |     0      |               0.9579 |               0.0411 |
| dl4j   |     0.2 | recently_failed  |     0.25   |               0.0834 |               0.8338 |
| dl4j   |     0.2 | residual_risk    |     0.25   |               0.6211 |               0.2288 |
| dl4j   |     0.2 | retest_all       |     0      |               1      |               0      |
| dl4j   |     0.2 | top_10pct        |     1      |               0.1039 |               0.9825 |
| dl4j   |     0.2 | top_30pct        |     0.5    |               0.3036 |               0.8986 |
| dl4j   |     0.2 | top_50pct        |     0.5    |               0.5007 |               0.7704 |
| sling  |     0.1 | global_conformal |     0.1991 |               0.9983 |               0.003  |
| sling  |     0.1 | random_matched   |     0.1991 |               0.9983 |               0.003  |
| sling  |     0.1 | recently_failed  |     0.4076 |               0.0379 |               0.8314 |
| sling  |     0.1 | residual_risk    |     0.2559 |               0.5704 |               0.1772 |
| sling  |     0.1 | retest_all       |     0      |               1      |               0      |
| sling  |     0.1 | top_10pct        |     0.5668 |               0.1005 |               0.6529 |
| sling  |     0.1 | top_30pct        |     0.2957 |               0.3001 |               0.3698 |
| sling  |     0.1 | top_50pct        |     0.255  |               0.4995 |               0.1554 |
| sling  |     0.2 | global_conformal |     0.2152 |               0.8579 |               0.0376 |
| sling  |     0.2 | random_matched   |     0.3213 |               0.8579 |               0.1413 |
| sling  |     0.2 | recently_failed  |     0.4076 |               0.0379 |               0.8314 |
| sling  |     0.2 | residual_risk    |     0.2749 |               0.3758 |               0.2594 |
| sling  |     0.2 | retest_all       |     0      |               1      |               0      |
| sling  |     0.2 | top_10pct        |     0.5668 |               0.1005 |               0.6529 |
| sling  |     0.2 | top_30pct        |     0.2957 |               0.3001 |               0.3698 |
| sling  |     0.2 | top_50pct        |     0.255  |               0.4995 |               0.1554 |

## T3 Rolling pooled (дедубльовані N)

| p      | method           |   alpha |   n_windows_ok |   n_windows_insufficient_threshold |   pooled_n_def_test |   worst_seed_M |   worst_seed_N |   worst_seed_clopper_pearson_one_sided_upper_95 | meets_conf_criteria   | meets_test_criteria   | meets_min_test_defects_for_zero_miss   |   pct_duration_saved_mean |   pct_tests_selected_mean |
|:-------|:-----------------|--------:|---------------:|-----------------------------------:|--------------------:|---------------:|---------------:|------------------------------------------------:|:----------------------|:----------------------|:---------------------------------------|--------------------------:|--------------------------:|
| wicket | global_conformal |    0.05 |              3 |                                  2 |                  17 |              0 |             17 |                                          0.1616 | True                  | False                 | False                                  |                    0.3982 |                    0.3814 |
| wicket | global_conformal |    0.1  |              3 |                                  0 |                  39 |              1 |             39 |                                          0.116  | True                  | False                 | True                                   |                    0.4742 |                    0.4321 |
| wicket | global_conformal |    0.15 |              3 |                                  0 |                  39 |              2 |             39 |                                          0.1528 | True                  | False                 | True                                   |                    0.6586 |                    0.2722 |
| wicket | global_conformal |    0.2  |              3 |                                  0 |                  39 |              2 |             39 |                                          0.1528 | True                  | True                  | True                                   |                    0.6616 |                    0.269  |
| wicket | residual_risk    |    0.05 |              3 |                                  2 |                  17 |              0 |             17 |                                          0.1616 | True                  | False                 | False                                  |                    0.3498 |                    0.4871 |
| wicket | residual_risk    |    0.1  |              3 |                                  0 |                  39 |              1 |             39 |                                          0.116  | True                  | False                 | True                                   |                    0.7115 |                    0.3102 |
| wicket | residual_risk    |    0.15 |              3 |                                  0 |                  39 |              2 |             39 |                                          0.1528 | True                  | False                 | True                                   |                    0.8691 |                    0.1546 |
| wicket | residual_risk    |    0.2  |              3 |                                  0 |                  39 |              2 |             39 |                                          0.1528 | True                  | True                  | True                                   |                    0.8807 |                    0.1396 |
| sonar  | global_conformal |    0.05 |              3 |                                  3 |                   0 |              0 |              0 |                                        nan      | False                 | False                 | False                                  |                  nan      |                  nan      |
| sonar  | global_conformal |    0.1  |              3 |                                  2 |                   7 |              0 |              7 |                                          0.3482 | True                  | False                 | False                                  |                    0.0761 |                    0.9129 |
| sonar  | global_conformal |    0.15 |              3 |                                  0 |                  25 |              2 |             25 |                                          0.231  | True                  | False                 | True                                   |                    0.0419 |                    0.8833 |
| sonar  | global_conformal |    0.2  |              3 |                                  0 |                  25 |              2 |             25 |                                          0.231  | True                  | False                 | True                                   |                    0.0419 |                    0.8833 |
| sonar  | residual_risk    |    0.05 |              3 |                                  3 |                   0 |              0 |              0 |                                        nan      | False                 | False                 | False                                  |                  nan      |                  nan      |
| sonar  | residual_risk    |    0.1  |              3 |                                  2 |                   7 |              1 |              7 |                                          0.5207 | True                  | False                 | False                                  |                    0.1852 |                    0.6443 |
| sonar  | residual_risk    |    0.15 |              3 |                                  0 |                  25 |              6 |             25 |                                          0.4195 | True                  | False                 | True                                   |                    0.1229 |                    0.6409 |
| sonar  | residual_risk    |    0.2  |              3 |                                  0 |                  25 |              6 |             25 |                                          0.4195 | True                  | False                 | True                                   |                    0.1229 |                    0.6409 |
| dl4j   | global_conformal |    0.05 |              3 |                                  3 |                   0 |              0 |              0 |                                        nan      | False                 | False                 | False                                  |                  nan      |                  nan      |
| dl4j   | global_conformal |    0.1  |              3 |                                  2 |                   3 |              0 |              3 |                                          0.6316 | True                  | False                 | False                                  |                    0      |                    1      |
| dl4j   | global_conformal |    0.15 |              3 |                                  2 |                   3 |              0 |              3 |                                          0.6316 | True                  | False                 | False                                  |                    0      |                    1      |
| dl4j   | global_conformal |    0.2  |              3 |                                  1 |                   7 |              0 |              7 |                                          0.3482 | True                  | False                 | False                                  |                    0      |                    1      |
| dl4j   | residual_risk    |    0.05 |              3 |                                  3 |                   0 |              0 |              0 |                                        nan      | False                 | False                 | False                                  |                  nan      |                  nan      |
| dl4j   | residual_risk    |    0.1  |              3 |                                  2 |                   3 |              0 |              3 |                                          0.6316 | True                  | False                 | False                                  |                    0      |                    1      |
| dl4j   | residual_risk    |    0.15 |              3 |                                  2 |                   3 |              0 |              3 |                                          0.6316 | True                  | False                 | False                                  |                    0      |                    1      |
| dl4j   | residual_risk    |    0.2  |              3 |                                  1 |                   7 |              0 |              7 |                                          0.3482 | True                  | False                 | False                                  |                    0.0472 |                    0.8242 |
| sling  | global_conformal |    0.05 |              3 |                                  0 |                 462 |             43 |            462 |                                          0.1184 | True                  | False                 | True                                   |                    0.0106 |                    0.9482 |
| sling  | global_conformal |    0.1  |              3 |                                  0 |                 462 |             56 |            462 |                                          0.1491 | True                  | False                 | True                                   |                    0.0239 |                    0.899  |
| sling  | global_conformal |    0.15 |              3 |                                  0 |                 462 |             77 |            462 |                                          0.1978 | True                  | False                 | True                                   |                    0.1207 |                    0.7722 |
| sling  | global_conformal |    0.2  |              3 |                                  0 |                 462 |             85 |            462 |                                          0.2162 | True                  | False                 | True                                   |                    0.1466 |                    0.7155 |
| sling  | residual_risk    |    0.05 |              3 |                                  0 |                 462 |             73 |            462 |                                          0.1886 | True                  | False                 | True                                   |                    0.1704 |                    0.4762 |
| sling  | residual_risk    |    0.1  |              3 |                                  0 |                 462 |             86 |            462 |                                          0.2185 | True                  | False                 | True                                   |                    0.3039 |                    0.353  |
| sling  | residual_risk    |    0.15 |              3 |                                  0 |                 462 |            129 |            462 |                                          0.3156 | True                  | False                 | True                                   |                    0.3823 |                    0.2686 |
| sling  | residual_risk    |    0.2  |              3 |                                  0 |                 462 |            159 |            462 |                                          0.3823 | True                  | False                 | True                                   |                    0.449  |                    0.2282 |


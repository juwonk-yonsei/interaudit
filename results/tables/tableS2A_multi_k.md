### Table S2A. Multi-Interaction Recovery (K = 1, 2, 3; p = 30, N = 50, y-free Z-Neighbor + HC4; Separating All-K Detection [TP == K] from Strict Exact Recovery [TP == K & FP == 0])

| K   | Method                    | N   | Mean Recall (TP/K)   | All-K Detection (TP == K)   | Exact Recovery (TP == K & FP == 0)   | Mean FP Pairs   | Realized FDR   |
|:----|:--------------------------|:----|:---------------------|:----------------------------|:-------------------------------------|:----------------|:---------------|
| 1   | naive_ols_BH10            | 50  | 1.0                  | 1.0                         | 0.0                                  | 110.48          | 0.987          |
| 1   | ols_hc3_BH10              | 50  | 0.98                 | 0.98                        | 0.02                                 | 57.7            | 0.954          |
| 1   | interaudit_znbr_HC4_BH10  | 50  | 0.98                 | 0.98                        | 0.22                                 | 8.4             | 0.682          |
| 1   | interaudit_cond_heuristic | 50  | 0.84                 | 0.84                        | 0.74                                 | 0.3             | 0.21           |
| 2   | naive_ols_BH10            | 50  | 1.0                  | 1.0                         | 0.0                                  | 128.14          | 0.978          |
| 2   | ols_hc3_BH10              | 50  | 0.95                 | 0.9                         | 0.02                                 | 65.22           | 0.915          |
| 2   | interaudit_znbr_HC4_BH10  | 50  | 0.92                 | 0.84                        | 0.14                                 | 15.64           | 0.659          |
| 2   | interaudit_cond_heuristic | 50  | 0.79                 | 0.64                        | 0.52                                 | 0.44            | 0.197          |
| 3   | naive_ols_BH10            | 50  | 0.987                | 0.96                        | 0.0                                  | 154.42          | 0.977          |
| 3   | ols_hc3_BH10              | 50  | 0.907                | 0.76                        | 0.0                                  | 84.0            | 0.927          |
| 3   | interaudit_znbr_HC4_BH10  | 50  | 0.787                | 0.48                        | 0.0                                  | 21.8            | 0.807          |
| 3   | interaudit_cond_heuristic | 50  | 0.633                | 0.28                        | 0.2                                  | 0.78            | 0.258          |

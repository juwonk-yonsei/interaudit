### Table 2C. Pairwise Scan Comparison Against Named CRAN Packages (glinternet, hierNet; Fair Package Defaults, p = 30, N = 50, with Wilson 95% CIs)

| Scenario      | Method                    | N   | Mean FP Pairs   | FWER [95% Wilson CI]   | True-Pair Power [95% CI]   | Realized FDR   |
|:--------------|:--------------------------|:----|:----------------|:-----------------------|:---------------------------|:---------------|
| C_null_clean  | naive_ols_BH10            | 50  | 5.54            | 0.36 [0.24,0.50]       | —                          | 0.360          |
| C_null_clean  | ols_hc3_BH10              | 50  | 2.20            | 0.34 [0.22,0.48]       | —                          | 0.340          |
| C_null_clean  | glinternet_min            | 50  | 6.24            | 0.90 [0.79,0.96]       | —                          | 0.900          |
| C_null_clean  | glinternet_1se            | 50  | 0.00            | 0.00 [0.00,0.07]       | —                          | 0.000          |
| C_null_clean  | hierNet_min               | 50  | 18.06           | 0.98 [0.90,1.00]       | —                          | 0.980          |
| C_null_clean  | hierNet_1se               | 50  | 3.78            | 0.66 [0.52,0.78]       | —                          | 0.660          |
| C_null_clean  | interaudit_rcs_HC4_BH10   | 50  | 0.18            | 0.16 [0.08,0.29]       | —                          | 0.160          |
| C_null_clean  | interaudit_znbr_HC4_BH10  | 50  | 0.04            | 0.04 [0.01,0.13]       | —                          | 0.040          |
| C_null_clean  | interaudit_cond_heuristic | 50  | 0.04            | 0.04 [0.01,0.13]       | —                          | 0.040          |
| C_null_thresh | naive_ols_BH10            | 50  | 147.52          | 1.00 [0.93,1.00]       | —                          | 1.000          |
| C_null_thresh | ols_hc3_BH10              | 50  | 73.20           | 1.00 [0.93,1.00]       | —                          | 1.000          |
| C_null_thresh | glinternet_min            | 50  | 19.28           | 1.00 [0.93,1.00]       | —                          | 1.000          |
| C_null_thresh | glinternet_1se            | 50  | 1.76            | 0.50 [0.37,0.63]       | —                          | 0.500          |
| C_null_thresh | hierNet_min               | 50  | 24.14           | 1.00 [0.93,1.00]       | —                          | 1.000          |
| C_null_thresh | hierNet_1se               | 50  | 4.32            | 0.70 [0.56,0.81]       | —                          | 0.700          |
| C_null_thresh | interaudit_rcs_HC4_BH10   | 50  | 0.24            | 0.04 [0.01,0.13]       | —                          | 0.040          |
| C_null_thresh | interaudit_znbr_HC4_BH10  | 50  | 0.14            | 0.06 [0.02,0.16]       | —                          | 0.060          |
| C_null_thresh | interaudit_cond_heuristic | 50  | 0.06            | 0.06 [0.02,0.16]       | —                          | 0.060          |
| C_null_hetero | naive_ols_BH10            | 50  | 7.00            | 0.30 [0.19,0.44]       | —                          | 0.300          |
| C_null_hetero | ols_hc3_BH10              | 50  | 2.64            | 0.04 [0.01,0.13]       | —                          | 0.040          |
| C_null_hetero | glinternet_min            | 50  | 3.54            | 0.64 [0.50,0.76]       | —                          | 0.640          |
| C_null_hetero | glinternet_1se            | 50  | 0.00            | 0.00 [0.00,0.07]       | —                          | 0.000          |
| C_null_hetero | hierNet_min               | 50  | 11.70           | 0.94 [0.84,0.98]       | —                          | 0.940          |
| C_null_hetero | hierNet_1se               | 50  | 0.46            | 0.18 [0.10,0.31]       | —                          | 0.180          |
| C_null_hetero | interaudit_rcs_HC4_BH10   | 50  | 0.06            | 0.04 [0.01,0.13]       | —                          | 0.040          |
| C_null_hetero | interaudit_znbr_HC4_BH10  | 50  | 0.06            | 0.04 [0.01,0.13]       | —                          | 0.040          |
| C_null_hetero | interaudit_cond_heuristic | 50  | 0.06            | 0.04 [0.01,0.13]       | —                          | 0.040          |
| C_power_inter | naive_ols_BH10            | 50  | 97.60           | 1.00 [0.93,1.00]       | 1.00 [0.93,1.00]           | 0.985          |
| C_power_inter | ols_hc3_BH10              | 50  | 43.32           | 0.94 [0.84,0.98]       | 0.92 [0.81,0.97]           | 0.887          |
| C_power_inter | glinternet_min            | 50  | 11.38           | 1.00 [0.93,1.00]       | 1.00 [0.93,1.00]           | 0.871          |
| C_power_inter | glinternet_1se            | 50  | 0.50            | 0.34 [0.22,0.48]       | 0.68 [0.54,0.79]           | 0.193          |
| C_power_inter | hierNet_min               | 50  | 17.70           | 1.00 [0.93,1.00]       | 1.00 [0.93,1.00]           | 0.937          |
| C_power_inter | hierNet_1se               | 50  | 4.96            | 0.92 [0.81,0.97]       | 0.98 [0.90,1.00]           | 0.720          |
| C_power_inter | interaudit_rcs_HC4_BH10   | 50  | 11.16           | 0.90 [0.79,0.96]       | 0.90 [0.79,0.96]           | 0.778          |
| C_power_inter | interaudit_znbr_HC4_BH10  | 50  | 8.28            | 0.92 [0.81,0.97]       | 0.92 [0.81,0.97]           | 0.775          |
| C_power_inter | interaudit_cond_heuristic | 50  | 0.24            | 0.24 [0.14,0.37]       | 0.78 [0.65,0.87]           | 0.210          |

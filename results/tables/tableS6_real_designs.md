### Table S6. Fixed-X Empirical Null Calibration Stress-Test on Six Real Audit Design Matrices (Same Covariate-Adjusted L3 Model Across Estimators; N = 5,000 Analytic; N = 1,000 Webb-6 Wild Bootstrap on 18/24 Cells [het_v4 Analytic-Only]; Two-Group Stratified Empirical Screen Residual Bootstrap)

| Real Design Matrix   | Type                | n (n11/nA)   | max h_i / nu_BM   | Error Regime    | OLS    | HC3    | HC2-BM   | HC4 [95% Wilson CI]    | WB-Webb6 (N=1000, 18/24)   |
|:---------------------|:--------------------|:-------------|:------------------|:----------------|:-------|:-------|:---------|:-----------------------|:---------------------------|
| C17_PRISM_pan        | mut_x_lineage       | 471 (5)      | 0.252 / 9.0       | gauss_homo      | 0.0460 | 0.0542 | 0.0422   | 0.0346 [0.0299,0.0400] | 0.058                      |
| C17_PRISM_pan        | mut_x_lineage       | 471 (5)      | 0.252 / 9.0       | het_v4          | 0.2528 | 0.0774 | 0.0672   | 0.0460 [0.0405,0.0522] | —                          |
| C17_PRISM_pan        | mut_x_lineage       | 471 (5)      | 0.252 / 9.0       | het_v16         | 0.5202 | 0.0840 | 0.0810   | 0.0544 [0.0484,0.0610] | 0.073                      |
| C17_PRISM_pan        | mut_x_lineage       | 471 (5)      | 0.252 / 9.0       | real_resid_boot | 0.0142 | 0.0512 | 0.0406   | 0.0404 [0.0353,0.0462] | 0.050                      |
| C18_GDSC1_pan        | mut_x_lineage       | 941 (7)      | 0.240 / 12.4      | gauss_homo      | 0.0506 | 0.0536 | 0.0480   | 0.0368 [0.0319,0.0424] | 0.052                      |
| C18_GDSC1_pan        | mut_x_lineage       | 941 (7)      | 0.240 / 12.4      | het_v4          | 0.2566 | 0.0668 | 0.0626   | 0.0380 [0.0330,0.0437] | —                          |
| C18_GDSC1_pan        | mut_x_lineage       | 941 (7)      | 0.240 / 12.4      | het_v16         | 0.5360 | 0.0764 | 0.0730   | 0.0446 [0.0392,0.0507] | 0.060                      |
| C18_GDSC1_pan        | mut_x_lineage       | 941 (7)      | 0.240 / 12.4      | real_resid_boot | 0.3920 | 0.0802 | 0.0760   | 0.0502 [0.0445,0.0566] | 0.049                      |
| C10_GDSC1_pan        | binary_x_binary     | 858 (31)     | 0.230 / 68.2      | gauss_homo      | 0.0532 | 0.0488 | 0.0514   | 0.0470 [0.0415,0.0532] | 0.050                      |
| C10_GDSC1_pan        | binary_x_binary     | 858 (31)     | 0.230 / 68.2      | het_v4          | 0.1878 | 0.0524 | 0.0574   | 0.0510 [0.0452,0.0575] | —                          |
| C10_GDSC1_pan        | binary_x_binary     | 858 (31)     | 0.230 / 68.2      | het_v16         | 0.3824 | 0.0524 | 0.0566   | 0.0506 [0.0449,0.0570] | 0.052                      |
| C10_GDSC1_pan        | binary_x_binary     | 858 (31)     | 0.230 / 68.2      | real_resid_boot | 0.2674 | 0.0552 | 0.0600   | 0.0538 [0.0479,0.0604] | 0.063                      |
| C37_Lung_GDSC2       | binary_x_binary     | 166 (14)     | 0.339 / 44.0      | gauss_homo      | 0.0502 | 0.0444 | 0.0496   | 0.0448 [0.0394,0.0509] | 0.048                      |
| C37_Lung_GDSC2       | binary_x_binary     | 166 (14)     | 0.339 / 44.0      | het_v4          | 0.1280 | 0.0490 | 0.0542   | 0.0490 [0.0434,0.0553] | —                          |
| C37_Lung_GDSC2       | binary_x_binary     | 166 (14)     | 0.339 / 44.0      | het_v16         | 0.2502 | 0.0572 | 0.0624   | 0.0570 [0.0509,0.0638] | 0.054                      |
| C37_Lung_GDSC2       | binary_x_binary     | 166 (14)     | 0.339 / 44.0      | real_resid_boot | 0.0542 | 0.0460 | 0.0516   | 0.0468 [0.0413,0.0530] | 0.052                      |
| C44_SkinBowel_GDSC1  | binary_x_continuous | 79 (37)      | 0.403 / 21.3      | gauss_homo      | 0.0508 | 0.0342 | 0.0504   | 0.0412 [0.0360,0.0471] | 0.055                      |
| C44_SkinBowel_GDSC1  | binary_x_continuous | 79 (37)      | 0.403 / 21.3      | het_v4          | 0.0594 | 0.0392 | 0.0570   | 0.0482 [0.0426,0.0545] | —                          |
| C44_SkinBowel_GDSC1  | binary_x_continuous | 79 (37)      | 0.403 / 21.3      | het_v16         | 0.0618 | 0.0376 | 0.0560   | 0.0466 [0.0411,0.0528] | 0.069                      |
| C44_SkinBowel_GDSC1  | binary_x_continuous | 79 (37)      | 0.403 / 21.3      | real_resid_boot | 0.0590 | 0.0360 | 0.0510   | 0.0410 [0.0358,0.0469] | 0.054                      |
| C44_SkinBowel_CTRP   | binary_x_continuous | 85 (43)      | 0.434 / 23.3      | gauss_homo      | 0.0464 | 0.0326 | 0.0476   | 0.0402 [0.0351,0.0460] | 0.042                      |
| C44_SkinBowel_CTRP   | binary_x_continuous | 85 (43)      | 0.434 / 23.3      | het_v4          | 0.0472 | 0.0330 | 0.0494   | 0.0416 [0.0364,0.0475] | —                          |
| C44_SkinBowel_CTRP   | binary_x_continuous | 85 (43)      | 0.434 / 23.3      | het_v16         | 0.0510 | 0.0408 | 0.0570   | 0.0508 [0.0451,0.0572] | 0.064                      |
| C44_SkinBowel_CTRP   | binary_x_continuous | 85 (43)      | 0.434 / 23.3      | real_resid_boot | 0.0540 | 0.0300 | 0.0468   | 0.0374 [0.0325,0.0430] | 0.051                      |

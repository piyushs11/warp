# Phase 12 evaluation: hist256, val split

Backends: hnsw_post, acorn, irange. Features: results/processed/features_hist256.

## Regime A (trained on A, evaluated on A, val)

```
          policy  mean_regret  mean_regret_ci_lo  mean_regret_ci_hi  median_regret  p95_regret  plan_accuracy  violation_rate  mean_e2e_ms       qps
always_hnsw_post      29.6725            29.4294            29.9129         1.4449    182.9360         0.1023          0.0518       2.8781  347.4545
    always_acorn       5.7348             5.6786             5.7923         2.9011     14.6091         0.0064          0.1974       1.5307  653.3100
   always_irange       0.0309             0.0286             0.0334         0.0000      0.1246         0.9139          0.0347       0.4226 2366.3523
       planner_A       0.0326             0.0303             0.0351         0.0016      0.1258         0.9139          0.0347       0.4229 2364.5445
       planner_B       1.1628             1.1530             1.1732         0.7849      3.7059         0.9137          0.0347       0.6365 1571.0763
   planner_Bstar       1.1628             1.1530             1.1732         0.7849      3.7059         0.9139          0.0347       0.6365 1571.0574
          oracle       0.0000             0.0000             0.0000         0.0000      0.0000         1.0000          0.0000       0.4000 2500.0343
```

- UNSAFE pairs per bucket (excluded): {'0.1%': 90, '1%': 1, '5%': 19, '10%': 3, '25%': 19, '50%': 21}
- best fixed backend (chosen on val): always_irange
- **H2**: mean regret(A) - mean regret(B) = -1.1302, 95% CI [-1.1405, -1.1206] -> does not hold; Wilcoxon p = 0; McNemar: A-only correct 9, B-only 2, p = 0.0654
- B without probe cost: A - B = 0.0000, CI [-0.0001, 0.0002]
- B* (perfect probe): A - B* = -1.1302, CI [-1.1405, -1.1206]
- **H3**: probe = 39.9% of Planner B's median end-to-end latency (fails the 10% limit); by bucket {'0.1%': 0.7131, '1%': 0.5296, '5%': 0.4972, '10%': 0.327, '25%': 0.3211, '50%': 0.3288}
- stability (5 bootstrap planners, mean regret): A 0.0326-0.0329, B 1.1628-1.1632
- outcome: H1 fails on A and B -> negative result: the local signal is not needed on this workload; No planner gain over Planner A, even with a free or a perfect probe; Both planners are worse than the best fixed backend (always_irange)

## Regime B (trained on B, evaluated on B, val)

```
          policy  mean_regret  mean_regret_ci_lo  mean_regret_ci_hi  median_regret  p95_regret  plan_accuracy  violation_rate  mean_e2e_ms      qps
always_hnsw_post      34.3204            34.0797            34.5550        13.0408    120.4924         0.0001          0.4707      13.2211  75.6368
    always_acorn      19.4065            19.2103            19.6100         6.8202     99.1530         0.0488          0.0777       7.7525 128.9908
   always_irange       0.0035             0.0033             0.0037         0.0000      0.0000         0.9511          0.0489       1.1472 871.6834
       planner_A       0.0044             0.0041             0.0046         0.0004      0.0049         0.9511          0.0489       1.1475 871.4400
       planner_B       0.6193             0.6134             0.6254         0.3124      2.5274         0.9511          0.0489       1.3689 730.5077
   planner_Bstar       0.6193             0.6134             0.6254         0.3124      2.5274         0.9511          0.0489       1.3689 730.5077
          oracle       0.0000             0.0000             0.0000         0.0000      0.0000         1.0000          0.0000       1.1189 893.7426
```

- UNSAFE pairs per bucket (excluded): {'0.1%': 113, '1%': 112, '5%': 73, '10%': 114, '25%': 160, '50%': 169}
- best fixed backend (chosen on val): always_irange
- **H2**: mean regret(A) - mean regret(B) = -0.6150, 95% CI [-0.6211, -0.6090] -> does not hold; Wilcoxon p = 0; McNemar: A-only correct 0, B-only 0, p = 1
- B without probe cost: A - B = 0.0000, CI [0.0000, 0.0000]
- B* (perfect probe): A - B* = -0.6150, CI [-0.6211, -0.6090]
- **H3**: probe = 19.9% of Planner B's median end-to-end latency (fails the 10% limit); by bucket {'0.1%': 0.6157, '1%': 0.3256, '5%': 0.1506, '10%': 0.156, '25%': 0.1492, '50%': 0.3891}
- stability (5 bootstrap planners, mean regret): A 0.0044-0.0044, B 0.6193-0.6193
- outcome: H1 fails on A and B -> negative result: the local signal is not needed on this workload; No planner gain over Planner A, even with a free or a perfect probe; Both planners are worse than the best fixed backend (always_irange)

## Regime A2B (trained on A, evaluated on B, val)

```
          policy  mean_regret  mean_regret_ci_lo  mean_regret_ci_hi  median_regret  p95_regret  plan_accuracy  violation_rate  mean_e2e_ms      qps
always_hnsw_post      34.3204            34.0797            34.5550        13.0408    120.4924         0.0001          0.4707      13.2211  75.6368
    always_acorn      19.4065            19.2103            19.6100         6.8202     99.1530         0.0488          0.0777       7.7525 128.9908
   always_irange       0.0035             0.0033             0.0037         0.0000      0.0000         0.9511          0.0489       1.1472 871.6834
       planner_A       0.0044             0.0041             0.0046         0.0004      0.0049         0.9511          0.0489       1.1475 871.4400
       planner_B       0.6193             0.6134             0.6254         0.3124      2.5274         0.9511          0.0489       1.3689 730.5077
   planner_Bstar       0.6193             0.6134             0.6254         0.3124      2.5274         0.9511          0.0489       1.3689 730.5077
          oracle       0.0000             0.0000             0.0000         0.0000      0.0000         1.0000          0.0000       1.1189 893.7426
```

- UNSAFE pairs per bucket (excluded): {'0.1%': 113, '1%': 112, '5%': 73, '10%': 114, '25%': 160, '50%': 169}
- best fixed backend (chosen on val): always_irange
- **H2**: mean regret(A) - mean regret(B) = -0.6150, 95% CI [-0.6211, -0.6090] -> does not hold; Wilcoxon p = 0; McNemar: A-only correct 0, B-only 0, p = 1
- B without probe cost: A - B = 0.0000, CI [0.0000, 0.0000]
- B* (perfect probe): A - B* = -0.6150, CI [-0.6211, -0.6090]
- **H3**: probe = 19.9% of Planner B's median end-to-end latency (fails the 10% limit); by bucket {'0.1%': 0.6157, '1%': 0.3256, '5%': 0.1506, '10%': 0.156, '25%': 0.1492, '50%': 0.3891}
- stability (5 bootstrap planners, mean regret): A 0.0044-0.0044, B 0.6193-0.6325
- outcome: H1 fails on A and B -> negative result: the local signal is not needed on this workload; No planner gain over Planner A, even with a free or a perfect probe; Both planners are worse than the best fixed backend (always_irange)

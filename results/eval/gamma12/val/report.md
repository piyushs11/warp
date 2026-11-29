# Phase 12 evaluation: gamma12, val split

Backends: hnsw_post, acorn, irange. Features: results/processed/features_gamma12.

## Regime A (trained on A, evaluated on A, val)

```
          policy  mean_regret  mean_regret_ci_lo  mean_regret_ci_hi  median_regret  p95_regret  plan_accuracy  violation_rate  mean_e2e_ms       qps
always_hnsw_post      29.6675            29.4236            29.9101         1.4449    182.9344         0.1023          0.0519       2.8774  347.5317
    always_acorn       4.9692             4.9261             5.0128         2.7675     13.0706         0.0066          0.1995       1.4632  683.4152
   always_irange       0.0303             0.0281             0.0327         0.0000      0.1250         0.9138          0.0348       0.4220 2369.8684
       planner_A       0.0321             0.0298             0.0345         0.0016      0.1261         0.9138          0.0348       0.4223 2368.0554
       planner_B       1.1622             1.1524             1.1726         0.7840      3.6999         0.9138          0.0348       0.6359 1572.5539
   planner_Bstar       1.1622             1.1524             1.1726         0.7840      3.6999         0.9138          0.0348       0.6359 1572.5539
          oracle       0.0000             0.0000             0.0000         0.0000      0.0000         1.0000          0.0000       0.3999 2500.4253
```

- UNSAFE pairs per bucket (excluded): {'0.1%': 90, '1%': 2, '5%': 18, '10%': 6, '25%': 12, '50%': 21}
- best fixed backend (chosen on val): always_irange
- **H2**: mean regret(A) - mean regret(B) = -1.1302, 95% CI [-1.1404, -1.1205] -> does not hold; Wilcoxon p = 0; McNemar: A-only correct 0, B-only 0, p = 1
- B without probe cost: A - B = 0.0000, CI [0.0000, 0.0000]
- B* (perfect probe): A - B* = -1.1301, CI [-1.1404, -1.1205]
- **H3**: probe = 39.9% of Planner B's median end-to-end latency (fails the 10% limit); by bucket {'0.1%': 0.7131, '1%': 0.5296, '5%': 0.4972, '10%': 0.327, '25%': 0.3211, '50%': 0.3288}
- stability (5 bootstrap planners, mean regret): A 0.0321-0.0321, B 1.1622-1.1622
- outcome: H1 fails on A and B -> negative result: the local signal is not needed on this workload; No planner gain over Planner A, even with a free or a perfect probe; Both planners are worse than the best fixed backend (always_irange)

## Regime B (trained on B, evaluated on B, val)

```
          policy  mean_regret  mean_regret_ci_lo  mean_regret_ci_hi  median_regret  p95_regret  plan_accuracy  violation_rate  mean_e2e_ms      qps
always_hnsw_post      35.8389            35.6077            36.0683        26.6439    120.5394         0.0003          0.4698      16.1265  62.0096
    always_acorn      17.7099            17.4962            17.9241         9.9338     90.7467         0.0472          0.1158      10.2833  97.2449
   always_irange       0.0032             0.0030             0.0034         0.0000      0.0000         0.9526          0.0474       1.3240 755.2867
       planner_A       0.0040             0.0038             0.0042         0.0004      0.0045         0.9526          0.0474       1.3243 755.1036
       planner_B       0.6198             0.6140             0.6259         0.3129      2.5287         0.9526          0.0474       1.5459 646.8562
   planner_Bstar       0.6198             0.6140             0.6259         0.3129      2.5287         0.9526          0.0474       1.5459 646.8562
          oracle       0.0000             0.0000             0.0000         0.0000      0.0000         1.0000          0.0000       1.2913 774.4340
```

- UNSAFE pairs per bucket (excluded): {'0.1%': 266, '1%': 115, '5%': 78, '10%': 46, '25%': 86, '50%': 205}
- best fixed backend (chosen on val): always_irange
- **H2**: mean regret(A) - mean regret(B) = -0.6158, 95% CI [-0.6218, -0.6100] -> does not hold; Wilcoxon p = 0; McNemar: A-only correct 0, B-only 0, p = 1
- B without probe cost: A - B = 0.0000, CI [0.0000, 0.0000]
- B* (perfect probe): A - B* = -0.6158, CI [-0.6218, -0.6100]
- **H3**: probe = 19.9% of Planner B's median end-to-end latency (fails the 10% limit); by bucket {'0.1%': 0.6157, '1%': 0.3256, '5%': 0.1506, '10%': 0.156, '25%': 0.1492, '50%': 0.3891}
- stability (5 bootstrap planners, mean regret): A 0.0040-0.0040, B 0.6198-0.6198
- outcome: H1 fails on A and B -> negative result: the local signal is not needed on this workload; No planner gain over Planner A, even with a free or a perfect probe; Both planners are worse than the best fixed backend (always_irange)

## Regime A2B (trained on A, evaluated on B, val)

```
          policy  mean_regret  mean_regret_ci_lo  mean_regret_ci_hi  median_regret  p95_regret  plan_accuracy  violation_rate  mean_e2e_ms      qps
always_hnsw_post      35.8389            35.6077            36.0683        26.6439    120.5394         0.0003          0.4698      16.1265  62.0096
    always_acorn      17.7099            17.4962            17.9241         9.9338     90.7467         0.0472          0.1158      10.2833  97.2449
   always_irange       0.0032             0.0030             0.0034         0.0000      0.0000         0.9526          0.0474       1.3240 755.2867
       planner_A       0.0040             0.0038             0.0042         0.0004      0.0045         0.9526          0.0474       1.3243 755.1036
       planner_B       0.6198             0.6140             0.6259         0.3129      2.5287         0.9526          0.0474       1.5459 646.8562
   planner_Bstar       0.6198             0.6140             0.6259         0.3129      2.5287         0.9526          0.0474       1.5459 646.8562
          oracle       0.0000             0.0000             0.0000         0.0000      0.0000         1.0000          0.0000       1.2913 774.4340
```

- UNSAFE pairs per bucket (excluded): {'0.1%': 266, '1%': 115, '5%': 78, '10%': 46, '25%': 86, '50%': 205}
- best fixed backend (chosen on val): always_irange
- **H2**: mean regret(A) - mean regret(B) = -0.6158, 95% CI [-0.6218, -0.6100] -> does not hold; Wilcoxon p = 0; McNemar: A-only correct 0, B-only 0, p = 1
- B without probe cost: A - B = 0.0000, CI [0.0000, 0.0000]
- B* (perfect probe): A - B* = -0.6158, CI [-0.6218, -0.6100]
- **H3**: probe = 19.9% of Planner B's median end-to-end latency (fails the 10% limit); by bucket {'0.1%': 0.6157, '1%': 0.3256, '5%': 0.1506, '10%': 0.156, '25%': 0.1492, '50%': 0.3891}
- stability (5 bootstrap planners, mean regret): A 0.0040-0.0040, B 0.6198-0.6198
- outcome: H1 fails on A and B -> negative result: the local signal is not needed on this workload; No planner gain over Planner A, even with a free or a perfect probe; Both planners are worse than the best fixed backend (always_irange)

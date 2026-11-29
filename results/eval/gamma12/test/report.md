# Phase 12 evaluation: gamma12, test split

Backends: hnsw_post, acorn, irange. Features: results/processed/features_gamma12.

## Regime A (trained on A, evaluated on A, test)

```
          policy  mean_regret  mean_regret_ci_lo  mean_regret_ci_hi  median_regret  p95_regret  plan_accuracy  violation_rate  mean_e2e_ms       qps
always_hnsw_post      30.0764            29.8308            30.3140         1.5718    183.0841         0.1062          0.0471       2.4566  407.0674
    always_acorn       4.6255             4.5865             4.6650         2.4611     12.9842         0.0067          0.1965       1.1454  873.0625
   always_irange       0.0309             0.0286             0.0334         0.0000      0.1106         0.9147          0.0331       0.3463 2887.9675
       planner_A       0.0330             0.0307             0.0355         0.0020      0.1121         0.9147          0.0331       0.3466 2885.2858
       planner_B       1.3553             1.3449             1.3658         0.9336      4.1437         0.9147          0.0331       0.5587 1789.9136
   planner_Bstar       1.3553             1.3449             1.3658         0.9336      4.1437         0.9147          0.0331       0.5587 1789.9136
          oracle       0.0000             0.0000             0.0000         0.0000      0.0000         1.0000          0.0000       0.3274 3054.4521
```

- UNSAFE pairs per bucket (excluded): {'0.1%': 77, '1%': 1, '5%': 16, '10%': 1, '25%': 16, '50%': 18}
- best fixed backend (chosen on val): always_irange
- **H2**: mean regret(A) - mean regret(B) = -1.3223, 95% CI [-1.3325, -1.3121] -> does not hold; Wilcoxon p = 0; McNemar: A-only correct 0, B-only 0, p = 1
- B without probe cost: A - B = 0.0000, CI [0.0000, 0.0000]
- B* (perfect probe): A - B* = -1.3222, CI [-1.3325, -1.3121]
- **H3**: probe = 43.8% of Planner B's median end-to-end latency (fails the 10% limit); by bucket {'0.1%': 0.7228, '1%': 0.5755, '5%': 0.5314, '10%': 0.3705, '25%': 0.3564, '50%': 0.3741}
- stability (5 bootstrap planners, mean regret): A 0.0330-0.0330, B 1.3553-1.3553
- outcome: H1 fails on A and B -> negative result: the local signal is not needed on this workload; No planner gain over Planner A, even with a free or a perfect probe; Both planners are worse than the best fixed backend (always_irange)

## Regime B (trained on B, evaluated on B, test)

```
          policy  mean_regret  mean_regret_ci_lo  mean_regret_ci_hi  median_regret  p95_regret  plan_accuracy  violation_rate  mean_e2e_ms      qps
always_hnsw_post      36.7519            36.5194            36.9805        27.2537    121.6716         0.0006          0.4703      13.8370  72.2702
    always_acorn      17.7328            17.5158            17.9429         9.8114     88.7860         0.0463          0.1166       8.7196 114.6841
   always_irange       0.0032             0.0030             0.0034         0.0000      0.0000         0.9531          0.0469       1.1191 893.6097
       planner_A       0.0042             0.0040             0.0044         0.0005      0.0054         0.9531          0.0469       1.1194 893.3546
       planner_B       0.7054             0.6987             0.7122         0.3408      3.0409         0.9531          0.0469       1.3216 756.6649
   planner_Bstar       0.7054             0.6987             0.7122         0.3408      3.0409         0.9531          0.0469       1.3216 756.6649
          oracle       0.0000             0.0000             0.0000         0.0000      0.0000         1.0000          0.0000       1.0916 916.0872
```

- UNSAFE pairs per bucket (excluded): {'0.1%': 298, '1%': 120, '5%': 68, '10%': 36, '25%': 76, '50%': 200}
- best fixed backend (chosen on val): always_irange
- **H2**: mean regret(A) - mean regret(B) = -0.7012, 95% CI [-0.7080, -0.6945] -> does not hold; Wilcoxon p = 0; McNemar: A-only correct 0, B-only 0, p = 1
- B without probe cost: A - B = 0.0000, CI [0.0000, 0.0000]
- B* (perfect probe): A - B* = -0.7011, CI [-0.7080, -0.6945]
- **H3**: probe = 21.0% of Planner B's median end-to-end latency (fails the 10% limit); by bucket {'0.1%': 0.6479, '1%': 0.321, '5%': 0.1688, '10%': 0.1732, '25%': 0.1444, '50%': 0.3996}
- stability (5 bootstrap planners, mean regret): A 0.0042-0.0042, B 0.7054-0.7054
- outcome: H1 fails on A and B -> negative result: the local signal is not needed on this workload; No planner gain over Planner A, even with a free or a perfect probe; Both planners are worse than the best fixed backend (always_irange)

## Regime A2B (trained on A, evaluated on B, test)

```
          policy  mean_regret  mean_regret_ci_lo  mean_regret_ci_hi  median_regret  p95_regret  plan_accuracy  violation_rate  mean_e2e_ms      qps
always_hnsw_post      36.7519            36.5194            36.9805        27.2537    121.6716         0.0006          0.4703      13.8370  72.2702
    always_acorn      17.7328            17.5158            17.9429         9.8114     88.7860         0.0463          0.1166       8.7196 114.6841
   always_irange       0.0032             0.0030             0.0034         0.0000      0.0000         0.9531          0.0469       1.1191 893.6097
       planner_A       0.0042             0.0040             0.0044         0.0005      0.0054         0.9531          0.0469       1.1194 893.3546
       planner_B       0.7054             0.6987             0.7122         0.3408      3.0409         0.9531          0.0469       1.3216 756.6649
   planner_Bstar       0.7054             0.6987             0.7122         0.3408      3.0409         0.9531          0.0469       1.3216 756.6649
          oracle       0.0000             0.0000             0.0000         0.0000      0.0000         1.0000          0.0000       1.0916 916.0872
```

- UNSAFE pairs per bucket (excluded): {'0.1%': 298, '1%': 120, '5%': 68, '10%': 36, '25%': 76, '50%': 200}
- best fixed backend (chosen on val): always_irange
- **H2**: mean regret(A) - mean regret(B) = -0.7012, 95% CI [-0.7080, -0.6945] -> does not hold; Wilcoxon p = 0; McNemar: A-only correct 0, B-only 0, p = 1
- B without probe cost: A - B = 0.0000, CI [0.0000, 0.0000]
- B* (perfect probe): A - B* = -0.7011, CI [-0.7080, -0.6945]
- **H3**: probe = 21.0% of Planner B's median end-to-end latency (fails the 10% limit); by bucket {'0.1%': 0.6479, '1%': 0.321, '5%': 0.1688, '10%': 0.1732, '25%': 0.1444, '50%': 0.3996}
- stability (5 bootstrap planners, mean regret): A 0.0042-0.0042, B 0.7054-0.7054
- outcome: H1 fails on A and B -> negative result: the local signal is not needed on this workload; No planner gain over Planner A, even with a free or a perfect probe; Both planners are worse than the best fixed backend (always_irange)

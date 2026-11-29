# Phase 12 evaluation: no_irange, test split

Backends: hnsw_post, acorn. Features: results/processed/features.

## Regime A (trained on A, evaluated on A, test)

```
          policy  mean_regret  mean_regret_ci_lo  mean_regret_ci_hi  median_regret  p95_regret  plan_accuracy  violation_rate  mean_e2e_ms      qps
always_hnsw_post       0.0715             0.0689             0.0741         0.0000      0.5459         0.8432          0.0212       2.3097 432.9568
    always_acorn       0.7920             0.7843             0.8001         0.5429      2.2344         0.1629          0.1734       2.6163 382.2238
       planner_A       0.0227             0.0209             0.0246         0.0005      0.0111         0.9518          0.0244       2.2196 450.5358
       planner_B       0.3268             0.3246             0.3292         0.3024      0.7043         0.9518          0.0244       2.4328 411.0523
   planner_Bstar       0.3268             0.3246             0.3292         0.3024      0.7043         0.9518          0.0244       2.4328 411.0523
          oracle       0.0000             0.0000             0.0000         0.0000      0.0000         1.0000          0.0000       2.1889 456.8593
```

- UNSAFE pairs per bucket (excluded): {'0.1%': 918, '1%': 7, '5%': 35, '10%': 10, '25%': 56, '50%': 49}
- best fixed backend (chosen on val): always_hnsw_post
- **H2**: mean regret(A) - mean regret(B) = -0.3041, 95% CI [-0.3056, -0.3027] -> does not hold; Wilcoxon p = 0; McNemar: A-only correct 0, B-only 0, p = 1
- B without probe cost: A - B = 0.0000, CI [0.0000, 0.0000]
- B* (perfect probe): A - B* = -0.3041, CI [-0.3056, -0.3027]
- **H3**: probe = 20.7% of Planner B's median end-to-end latency (fails the 10% limit); by bucket {'0.1%': 0.0174, '1%': 0.0984, '5%': 0.2289, '10%': 0.2181, '25%': 0.3143, '50%': 0.3345}
- stability (5 bootstrap planners, mean regret): A 0.0227-0.0227, B 0.3268-0.3268
- outcome: H1 fails on A and B -> negative result: the local signal is not needed on this workload; No planner gain over Planner A, even with a free or a perfect probe

## Regime B (trained on B, evaluated on B, test)

```
          policy  mean_regret  mean_regret_ci_lo  mean_regret_ci_hi  median_regret  p95_regret  plan_accuracy  violation_rate  mean_e2e_ms      qps
always_hnsw_post       1.5123             1.5056             1.5190         1.2226      4.2367         0.0589          0.4346      13.4906  74.1258
    always_acorn       0.0064             0.0059             0.0069         0.0000      0.0000         0.9571          0.0157       6.5649 152.3248
       planner_A       0.0064             0.0059             0.0070         0.0001      0.0007         0.9571          0.0157       6.5652 152.3174
       planner_B       0.0481             0.0476             0.0487         0.0323      0.1354         0.9590          0.0157       6.7644 147.8318
   planner_Bstar       0.0482             0.0476             0.0487         0.0323      0.1356         0.9588          0.0157       6.7647 147.8265
          oracle       0.0000             0.0000             0.0000         0.0000      0.0000         1.0000          0.0000       6.5058 153.7093
```

- UNSAFE pairs per bucket (excluded): {'0.1%': 1033, '1%': 310, '5%': 286, '10%': 413, '25%': 521, '50%': 459}
- best fixed backend (chosen on val): always_acorn
- **H2**: mean regret(A) - mean regret(B) = -0.0417, 95% CI [-0.0421, -0.0413] -> does not hold; Wilcoxon p = 0; McNemar: A-only correct 307, B-only 372, p = 0.014
- B without probe cost: A - B = 0.0003, CI [-0.0000, 0.0005]
- B* (perfect probe): A - B* = -0.0417, CI [-0.0422, -0.0413]
- **H3**: probe = 2.8% of Planner B's median end-to-end latency (passes the 10% limit); by bucket {'0.1%': 0.0222, '1%': 0.0667, '5%': 0.0294, '10%': 0.0297, '25%': 0.0138, '50%': 0.0319}
- stability (5 bootstrap planners, mean regret): A 0.0064-0.0064, B 0.0481-0.0483
- outcome: H1 fails on A and B -> negative result: the local signal is not needed on this workload; No planner gain over Planner A, even with a free or a perfect probe; Both planners are worse than the best fixed backend (always_acorn)

## Regime A2B (trained on A, evaluated on B, test)

```
          policy  mean_regret  mean_regret_ci_lo  mean_regret_ci_hi  median_regret  p95_regret  plan_accuracy  violation_rate  mean_e2e_ms      qps
always_hnsw_post       1.5123             1.5056             1.5190         1.2226      4.2367         0.0589          0.4346      13.4906  74.1258
    always_acorn       0.0064             0.0059             0.0069         0.0000      0.0000         0.9571          0.0157       6.5649 152.3248
       planner_A       0.8463             0.8420             0.8506         0.9203      1.8537         0.2311          0.3476      11.9091  83.9695
       planner_B       0.8883             0.8839             0.8926         0.9535      1.8969         0.2311          0.3476      12.1131  82.5556
   planner_Bstar       0.8883             0.8839             0.8926         0.9535      1.8969         0.2311          0.3476      12.1131  82.5556
          oracle       0.0000             0.0000             0.0000         0.0000      0.0000         1.0000          0.0000       6.5058 153.7093
```

- UNSAFE pairs per bucket (excluded): {'0.1%': 1033, '1%': 310, '5%': 286, '10%': 413, '25%': 521, '50%': 459}
- best fixed backend (chosen on val): always_acorn
- **H2**: mean regret(A) - mean regret(B) = -0.0420, 95% CI [-0.0423, -0.0417] -> does not hold; Wilcoxon p = 0; McNemar: A-only correct 0, B-only 0, p = 1
- B without probe cost: A - B = 0.0000, CI [0.0000, 0.0000]
- B* (perfect probe): A - B* = -0.0420, CI [-0.0423, -0.0417]
- **H3**: probe = 1.6% of Planner B's median end-to-end latency (passes the 10% limit); by bucket {'0.1%': 0.0157, '1%': 0.0667, '5%': 0.0136, '10%': 0.0151, '25%': 0.0132, '50%': 0.0154}
- stability (5 bootstrap planners, mean regret): A 0.8463-0.8463, B 0.8883-0.8883
- outcome: H1 fails on A and B -> negative result: the local signal is not needed on this workload; No planner gain over Planner A, even with a free or a perfect probe; Both planners are worse than the best fixed backend (always_acorn)

# Phase 12 evaluation: gamma50, test split

Backends: hnsw_post, acorn, irange. Features: results/processed/features_gamma50.

## Regime A (trained on A, evaluated on A, test)

```
          policy  mean_regret  mean_regret_ci_lo  mean_regret_ci_hi  median_regret  p95_regret  plan_accuracy  violation_rate  mean_e2e_ms       qps
always_hnsw_post      30.0929            29.8480            30.3309         1.5714    183.0824         0.1064          0.0473       2.4598  406.5377
    always_acorn       5.2627             5.2122             5.3142         2.5462     14.0326         0.0069          0.1936       1.1890  841.0578
   always_irange       0.0251             0.0234             0.0267         0.0000      0.1111         0.9145          0.0334       0.3443 2904.4908
       planner_A       0.0271             0.0255             0.0288         0.0020      0.1124         0.9145          0.0334       0.3446 2901.7783
       planner_B       1.3492             1.3390             1.3594         0.9340      4.1281         0.9145          0.0334       0.5567 1796.2103
   planner_Bstar       1.3492             1.3390             1.3594         0.9340      4.1281         0.9145          0.0334       0.5567 1796.2103
          oracle       0.0000             0.0000             0.0000         0.0000      0.0000         1.0000          0.0000       0.3277 3051.4655
```

- UNSAFE pairs per bucket (excluded): {'0.1%': 77, '1%': 1, '5%': 13, '10%': 1, '25%': 15, '50%': 14}
- best fixed backend (chosen on val): always_irange
- **H2**: mean regret(A) - mean regret(B) = -1.3221, 95% CI [-1.3323, -1.3118] -> does not hold; Wilcoxon p = 0; McNemar: A-only correct 0, B-only 0, p = 1
- B without probe cost: A - B = 0.0000, CI [0.0000, 0.0000]
- B* (perfect probe): A - B* = -1.3220, CI [-1.3323, -1.3118]
- **H3**: probe = 43.8% of Planner B's median end-to-end latency (fails the 10% limit); by bucket {'0.1%': 0.7228, '1%': 0.5755, '5%': 0.5314, '10%': 0.3705, '25%': 0.3564, '50%': 0.3741}
- stability (5 bootstrap planners, mean regret): A 0.0271-0.0271, B 1.3492-1.3492
- outcome: H1 fails on A and B -> negative result: the local signal is not needed on this workload; No planner gain over Planner A, even with a free or a perfect probe; Both planners are worse than the best fixed backend (always_irange)

## Regime B (trained on B, evaluated on B, test)

```
          policy  mean_regret  mean_regret_ci_lo  mean_regret_ci_hi  median_regret  p95_regret  plan_accuracy  violation_rate  mean_e2e_ms       qps
always_hnsw_post      35.4787            35.2353            35.7185        18.1618    121.5703         0.0004          0.4729      11.7712   84.9532
    always_acorn      20.5283            20.3401            20.7159         6.9927    100.5048         0.0512          0.0576       6.5558  152.5375
   always_irange       0.0037             0.0035             0.0040         0.0000      0.0082         0.9485          0.0515       0.9839 1016.3892
       planner_A       0.0047             0.0045             0.0049         0.0005      0.0083         0.9485          0.0515       0.9842 1016.0596
       planner_B       0.7028             0.6961             0.7096         0.3395      3.0333         0.9485          0.0515       1.1861  843.0730
   planner_Bstar       0.7028             0.6961             0.7096         0.3395      3.0333         0.9485          0.0515       1.1861  843.0730
          oracle       0.0000             0.0000             0.0000         0.0000      0.0000         1.0000          0.0000       0.9585 1043.2550
```

- UNSAFE pairs per bucket (excluded): {'0.1%': 102, '1%': 104, '5%': 46, '10%': 83, '25%': 131, '50%': 162}
- best fixed backend (chosen on val): always_irange
- **H2**: mean regret(A) - mean regret(B) = -0.6980, 95% CI [-0.7049, -0.6913] -> does not hold; Wilcoxon p = 0; McNemar: A-only correct 0, B-only 0, p = 1
- B without probe cost: A - B = 0.0000, CI [0.0000, 0.0000]
- B* (perfect probe): A - B* = -0.6979, CI [-0.7049, -0.6913]
- **H3**: probe = 21.0% of Planner B's median end-to-end latency (fails the 10% limit); by bucket {'0.1%': 0.6479, '1%': 0.321, '5%': 0.1688, '10%': 0.1732, '25%': 0.1444, '50%': 0.3996}
- stability (5 bootstrap planners, mean regret): A 0.0047-0.0047, B 0.7028-0.7028
- outcome: H1 fails on A and B -> negative result: the local signal is not needed on this workload; No planner gain over Planner A, even with a free or a perfect probe; Both planners are worse than the best fixed backend (always_irange)

## Regime A2B (trained on A, evaluated on B, test)

```
          policy  mean_regret  mean_regret_ci_lo  mean_regret_ci_hi  median_regret  p95_regret  plan_accuracy  violation_rate  mean_e2e_ms       qps
always_hnsw_post      35.4787            35.2353            35.7185        18.1618    121.5703         0.0004          0.4729      11.7712   84.9532
    always_acorn      20.5283            20.3401            20.7159         6.9927    100.5048         0.0512          0.0576       6.5558  152.5375
   always_irange       0.0037             0.0035             0.0040         0.0000      0.0082         0.9485          0.0515       0.9839 1016.3892
       planner_A       0.0047             0.0045             0.0049         0.0005      0.0083         0.9485          0.0515       0.9842 1016.0596
       planner_B       0.7028             0.6961             0.7096         0.3395      3.0333         0.9485          0.0515       1.1861  843.0730
   planner_Bstar       0.7028             0.6961             0.7096         0.3395      3.0333         0.9485          0.0515       1.1861  843.0730
          oracle       0.0000             0.0000             0.0000         0.0000      0.0000         1.0000          0.0000       0.9585 1043.2550
```

- UNSAFE pairs per bucket (excluded): {'0.1%': 102, '1%': 104, '5%': 46, '10%': 83, '25%': 131, '50%': 162}
- best fixed backend (chosen on val): always_irange
- **H2**: mean regret(A) - mean regret(B) = -0.6980, 95% CI [-0.7049, -0.6913] -> does not hold; Wilcoxon p = 0; McNemar: A-only correct 0, B-only 0, p = 1
- B without probe cost: A - B = 0.0000, CI [0.0000, 0.0000]
- B* (perfect probe): A - B* = -0.6979, CI [-0.7049, -0.6913]
- **H3**: probe = 21.0% of Planner B's median end-to-end latency (fails the 10% limit); by bucket {'0.1%': 0.6479, '1%': 0.321, '5%': 0.1688, '10%': 0.1732, '25%': 0.1444, '50%': 0.3996}
- stability (5 bootstrap planners, mean regret): A 0.0047-0.0047, B 0.7028-0.7028
- outcome: H1 fails on A and B -> negative result: the local signal is not needed on this workload; No planner gain over Planner A, even with a free or a perfect probe; Both planners are worse than the best fixed backend (always_irange)

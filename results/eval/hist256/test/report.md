# Phase 12 evaluation: hist256, test split

Backends: hnsw_post, acorn, irange. Features: results/processed/features_hist256.

## Regime A (trained on A, evaluated on A, test)

```
          policy  mean_regret  mean_regret_ci_lo  mean_regret_ci_hi  median_regret  p95_regret  plan_accuracy  violation_rate  mean_e2e_ms       qps
always_hnsw_post      30.0718            29.8264            30.3101         1.5714    183.0826         0.1062          0.0472       2.4568  407.0401
    always_acorn       5.2829             5.2326             5.3365         2.5459     14.0103         0.0069          0.1954       1.1884  841.4394
   always_irange       0.0315             0.0291             0.0341         0.0000      0.1112         0.9145          0.0333       0.3469 2882.9362
       planner_A       0.0336             0.0312             0.0361         0.0020      0.1126         0.9145          0.0333       0.3472 2880.2638
       planner_B       1.3557             1.3452             1.3662         0.9341      4.1465         0.9144          0.0333       0.5593 1787.9812
   planner_Bstar       1.3557             1.3452             1.3661         0.9340      4.1465         0.9145          0.0333       0.5593 1787.9765
          oracle       0.0000             0.0000             0.0000         0.0000      0.0000         1.0000          0.0000       0.3273 3054.8442
```

- UNSAFE pairs per bucket (excluded): {'0.1%': 77, '1%': 1, '5%': 14, '10%': 0, '25%': 13, '50%': 17}
- best fixed backend (chosen on val): always_irange
- **H2**: mean regret(A) - mean regret(B) = -1.3221, 95% CI [-1.3323, -1.3119] -> does not hold; Wilcoxon p = 0; McNemar: A-only correct 9, B-only 5, p = 0.424
- B without probe cost: A - B = -0.0000, CI [-0.0002, 0.0001]
- B* (perfect probe): A - B* = -1.3220, CI [-1.3322, -1.3119]
- **H3**: probe = 43.8% of Planner B's median end-to-end latency (fails the 10% limit); by bucket {'0.1%': 0.7228, '1%': 0.5755, '5%': 0.5314, '10%': 0.3705, '25%': 0.3564, '50%': 0.3741}
- stability (5 bootstrap planners, mean regret): A 0.0335-0.0336, B 1.3556-1.3559
- outcome: H1 fails on A and B -> negative result: the local signal is not needed on this workload; No planner gain over Planner A, even with a free or a perfect probe; Both planners are worse than the best fixed backend (always_irange)

## Regime B (trained on B, evaluated on B, test)

```
          policy  mean_regret  mean_regret_ci_lo  mean_regret_ci_hi  median_regret  p95_regret  plan_accuracy  violation_rate  mean_e2e_ms       qps
always_hnsw_post      35.0333            34.7881            35.2722        13.5531    121.6295         0.0004          0.4717      11.3080   88.4329
    always_acorn      19.0564            18.8488            19.2582         6.8299     97.8044         0.0491          0.0803       6.3972  156.3194
   always_irange       0.0037             0.0034             0.0039         0.0000      0.0000         0.9506          0.0494       0.9593 1042.4152
       planner_A       0.0047             0.0044             0.0049         0.0005      0.0067         0.9506          0.0494       0.9596 1042.0685
       planner_B       0.7042             0.6975             0.7112         0.3401      3.0371         0.9506          0.0494       1.1618  860.7635
   planner_Bstar       0.7042             0.6975             0.7112         0.3401      3.0371         0.9506          0.0494       1.1618  860.7635
          oracle       0.0000             0.0000             0.0000         0.0000      0.0000         1.0000          0.0000       0.9350 1069.4789
```

- UNSAFE pairs per bucket (excluded): {'0.1%': 141, '1%': 91, '5%': 55, '10%': 90, '25%': 154, '50%': 175}
- best fixed backend (chosen on val): always_irange
- **H2**: mean regret(A) - mean regret(B) = -0.6996, 95% CI [-0.7065, -0.6928] -> does not hold; Wilcoxon p = 0; McNemar: A-only correct 0, B-only 0, p = 1
- B without probe cost: A - B = 0.0000, CI [0.0000, 0.0000]
- B* (perfect probe): A - B* = -0.6995, CI [-0.7065, -0.6928]
- **H3**: probe = 21.0% of Planner B's median end-to-end latency (fails the 10% limit); by bucket {'0.1%': 0.6479, '1%': 0.321, '5%': 0.1688, '10%': 0.1732, '25%': 0.1444, '50%': 0.3996}
- stability (5 bootstrap planners, mean regret): A 0.0047-0.0047, B 0.7042-0.7042
- outcome: H1 fails on A and B -> negative result: the local signal is not needed on this workload; No planner gain over Planner A, even with a free or a perfect probe; Both planners are worse than the best fixed backend (always_irange)

## Regime A2B (trained on A, evaluated on B, test)

```
          policy  mean_regret  mean_regret_ci_lo  mean_regret_ci_hi  median_regret  p95_regret  plan_accuracy  violation_rate  mean_e2e_ms       qps
always_hnsw_post      35.0333            34.7881            35.2722        13.5531    121.6295         0.0004          0.4717      11.3080   88.4329
    always_acorn      19.0564            18.8488            19.2582         6.8299     97.8044         0.0491          0.0803       6.3972  156.3194
   always_irange       0.0037             0.0034             0.0039         0.0000      0.0000         0.9506          0.0494       0.9593 1042.4152
       planner_A       0.0047             0.0044             0.0049         0.0005      0.0067         0.9506          0.0494       0.9596 1042.0685
       planner_B       0.7042             0.6975             0.7112         0.3401      3.0371         0.9506          0.0494       1.1618  860.7635
   planner_Bstar       0.7042             0.6975             0.7112         0.3401      3.0371         0.9506          0.0494       1.1618  860.7635
          oracle       0.0000             0.0000             0.0000         0.0000      0.0000         1.0000          0.0000       0.9350 1069.4789
```

- UNSAFE pairs per bucket (excluded): {'0.1%': 141, '1%': 91, '5%': 55, '10%': 90, '25%': 154, '50%': 175}
- best fixed backend (chosen on val): always_irange
- **H2**: mean regret(A) - mean regret(B) = -0.6996, 95% CI [-0.7065, -0.6928] -> does not hold; Wilcoxon p = 0; McNemar: A-only correct 0, B-only 0, p = 1
- B without probe cost: A - B = 0.0000, CI [0.0000, 0.0000]
- B* (perfect probe): A - B* = -0.6995, CI [-0.7065, -0.6928]
- **H3**: probe = 21.0% of Planner B's median end-to-end latency (fails the 10% limit); by bucket {'0.1%': 0.6479, '1%': 0.321, '5%': 0.1688, '10%': 0.1732, '25%': 0.1444, '50%': 0.3996}
- stability (5 bootstrap planners, mean regret): A 0.0047-0.0047, B 0.7042-0.7275
- outcome: H1 fails on A and B -> negative result: the local signal is not needed on this workload; No planner gain over Planner A, even with a free or a perfect probe; Both planners are worse than the best fixed backend (always_irange)

# Phase 12 evaluation: L8, test split

Backends: hnsw_post, acorn, irange. Features: results/processed/features_probe_L8.

## Regime A (trained on A, evaluated on A, test)

```
          policy  mean_regret  mean_regret_ci_lo  mean_regret_ci_hi  median_regret  p95_regret  plan_accuracy  violation_rate  mean_e2e_ms       qps
always_hnsw_post      30.0718            29.8264            30.3101         1.5714    183.0826         0.1062          0.0472       2.4568  407.0401
    always_acorn       5.2829             5.2326             5.3365         2.5459     14.0103         0.0069          0.1954       1.1884  841.4394
   always_irange       0.0315             0.0291             0.0341         0.0000      0.1112         0.9145          0.0333       0.3469 2882.9362
       planner_A       0.0336             0.0312             0.0361         0.0020      0.1126         0.9145          0.0333       0.3472 2880.2638
       planner_B       0.5965             0.5919             0.6012         0.4029      1.9377         0.9145          0.0333       0.4353 2297.3583
   planner_Bstar       0.5965             0.5919             0.6012         0.4029      1.9377         0.9145          0.0333       0.4353 2297.3583
          oracle       0.0000             0.0000             0.0000         0.0000      0.0000         1.0000          0.0000       0.3273 3054.8442
```

- UNSAFE pairs per bucket (excluded): {'0.1%': 77, '1%': 1, '5%': 14, '10%': 0, '25%': 13, '50%': 17}
- best fixed backend (chosen on val): always_irange
- **H2**: mean regret(A) - mean regret(B) = -0.5630, 95% CI [-0.5669, -0.5589] -> does not hold; Wilcoxon p = 0; McNemar: A-only correct 0, B-only 0, p = 1
- B without probe cost: A - B = 0.0000, CI [0.0000, 0.0000]
- B* (perfect probe): A - B* = -0.5630, CI [-0.5669, -0.5589]
- **H3**: probe = 21.7% of Planner B's median end-to-end latency (fails the 10% limit); by bucket {'0.1%': 0.5264, '1%': 0.3274, '5%': 0.2846, '10%': 0.1759, '25%': 0.1657, '50%': 0.1717}
- stability (5 bootstrap planners, mean regret): A 0.0336-0.0336, B 0.5965-0.5965
- outcome: H1 fails on A and B -> negative result: the local signal is not needed on this workload; No planner gain over Planner A, even with a free or a perfect probe; Both planners are worse than the best fixed backend (always_irange)

## Regime B (trained on B, evaluated on B, test)

```
          policy  mean_regret  mean_regret_ci_lo  mean_regret_ci_hi  median_regret  p95_regret  plan_accuracy  violation_rate  mean_e2e_ms       qps
always_hnsw_post      35.0333            34.7881            35.2722        13.5531    121.6295         0.0004          0.4717      11.3080   88.4329
    always_acorn      19.0564            18.8488            19.2582         6.8299     97.8044         0.0491          0.0803       6.3972  156.3194
   always_irange       0.0037             0.0034             0.0039         0.0000      0.0000         0.9506          0.0494       0.9593 1042.4152
       planner_A       0.0047             0.0044             0.0049         0.0005      0.0067         0.9506          0.0494       0.9596 1042.0685
       planner_B       0.2887             0.2865             0.2909         0.1525      1.1580         0.9506          0.0494       1.0449  957.0053
   planner_Bstar       0.2887             0.2865             0.2909         0.1525      1.1580         0.9506          0.0494       1.0449  957.0053
          oracle       0.0000             0.0000             0.0000         0.0000      0.0000         1.0000          0.0000       0.9350 1069.4789
```

- UNSAFE pairs per bucket (excluded): {'0.1%': 141, '1%': 91, '5%': 55, '10%': 90, '25%': 154, '50%': 175}
- best fixed backend (chosen on val): always_irange
- **H2**: mean regret(A) - mean regret(B) = -0.2840, 95% CI [-0.2862, -0.2818] -> does not hold; Wilcoxon p = 0; McNemar: A-only correct 0, B-only 0, p = 1
- B without probe cost: A - B = 0.0000, CI [0.0000, 0.0000]
- B* (perfect probe): A - B* = -0.2840, CI [-0.2862, -0.2818]
- **H3**: probe = 8.7% of Planner B's median end-to-end latency (passes the 10% limit); by bucket {'0.1%': 0.4029, '1%': 0.1551, '5%': 0.0723, '10%': 0.068, '25%': 0.0662, '50%': 0.1933}
- stability (5 bootstrap planners, mean regret): A 0.0047-0.0047, B 0.2887-0.2887
- outcome: H1 fails on A and B -> negative result: the local signal is not needed on this workload; No planner gain over Planner A, even with a free or a perfect probe; Both planners are worse than the best fixed backend (always_irange)

## Regime A2B (trained on A, evaluated on B, test)

```
          policy  mean_regret  mean_regret_ci_lo  mean_regret_ci_hi  median_regret  p95_regret  plan_accuracy  violation_rate  mean_e2e_ms       qps
always_hnsw_post      35.0333            34.7881            35.2722        13.5531    121.6295         0.0004          0.4717      11.3080   88.4329
    always_acorn      19.0564            18.8488            19.2582         6.8299     97.8044         0.0491          0.0803       6.3972  156.3194
   always_irange       0.0037             0.0034             0.0039         0.0000      0.0000         0.9506          0.0494       0.9593 1042.4152
       planner_A       0.0047             0.0044             0.0049         0.0005      0.0067         0.9506          0.0494       0.9596 1042.0685
       planner_B       0.2887             0.2865             0.2909         0.1525      1.1580         0.9506          0.0494       1.0449  957.0053
   planner_Bstar       0.2887             0.2865             0.2909         0.1525      1.1580         0.9506          0.0494       1.0449  957.0053
          oracle       0.0000             0.0000             0.0000         0.0000      0.0000         1.0000          0.0000       0.9350 1069.4789
```

- UNSAFE pairs per bucket (excluded): {'0.1%': 141, '1%': 91, '5%': 55, '10%': 90, '25%': 154, '50%': 175}
- best fixed backend (chosen on val): always_irange
- **H2**: mean regret(A) - mean regret(B) = -0.2840, 95% CI [-0.2862, -0.2818] -> does not hold; Wilcoxon p = 0; McNemar: A-only correct 0, B-only 0, p = 1
- B without probe cost: A - B = 0.0000, CI [0.0000, 0.0000]
- B* (perfect probe): A - B* = -0.2840, CI [-0.2862, -0.2818]
- **H3**: probe = 8.7% of Planner B's median end-to-end latency (passes the 10% limit); by bucket {'0.1%': 0.4029, '1%': 0.1551, '5%': 0.0723, '10%': 0.068, '25%': 0.0662, '50%': 0.1933}
- stability (5 bootstrap planners, mean regret): A 0.0047-0.0047, B 0.2887-0.2887
- outcome: H1 fails on A and B -> negative result: the local signal is not needed on this workload; No planner gain over Planner A, even with a free or a perfect probe; Both planners are worse than the best fixed backend (always_irange)

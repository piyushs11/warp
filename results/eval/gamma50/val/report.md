# Phase 12 evaluation: gamma50, val split

Backends: hnsw_post, acorn, irange. Features: results/processed/features_gamma50.

## Regime A (trained on A, evaluated on A, val)

```
          policy  mean_regret  mean_regret_ci_lo  mean_regret_ci_hi  median_regret  p95_regret  plan_accuracy  violation_rate  mean_e2e_ms       qps
always_hnsw_post      29.6878            29.4451            29.9285         1.4437    182.9303         0.1021          0.0523       2.8835  346.8015
    always_acorn       5.6690             5.6160             5.7224         2.9008     14.2877         0.0072          0.1953       1.5267  655.0186
   always_irange       0.0253             0.0237             0.0269         0.0000      0.1277         0.9134          0.0352       0.4208 2376.6305
       planner_A       0.0270             0.0254             0.0286         0.0016      0.1287         0.9134          0.0352       0.4211 2374.8071
       planner_B       1.1567             1.1471             1.1668         0.7850      3.6712         0.9134          0.0352       0.6347 1575.5263
   planner_Bstar       1.1567             1.1471             1.1668         0.7850      3.6712         0.9134          0.0352       0.6347 1575.5263
          oracle       0.0000             0.0000             0.0000         0.0000      0.0000         1.0000          0.0000       0.4003 2498.1358
```

- UNSAFE pairs per bucket (excluded): {'0.1%': 89, '1%': 1, '5%': 10, '10%': 4, '25%': 11, '50%': 19}
- best fixed backend (chosen on val): always_irange
- **H2**: mean regret(A) - mean regret(B) = -1.1297, 95% CI [-1.1400, -1.1200] -> does not hold; Wilcoxon p = 0; McNemar: A-only correct 0, B-only 0, p = 1
- B without probe cost: A - B = 0.0000, CI [0.0000, 0.0000]
- B* (perfect probe): A - B* = -1.1297, CI [-1.1400, -1.1200]
- **H3**: probe = 39.9% of Planner B's median end-to-end latency (fails the 10% limit); by bucket {'0.1%': 0.7131, '1%': 0.5296, '5%': 0.4972, '10%': 0.327, '25%': 0.3211, '50%': 0.3288}
- stability (5 bootstrap planners, mean regret): A 0.0270-0.0270, B 1.1567-1.1567
- outcome: H1 fails on A and B -> negative result: the local signal is not needed on this workload; No planner gain over Planner A, even with a free or a perfect probe; Both planners are worse than the best fixed backend (always_irange)

## Regime B (trained on B, evaluated on B, val)

```
          policy  mean_regret  mean_regret_ci_lo  mean_regret_ci_hi  median_regret  p95_regret  plan_accuracy  violation_rate  mean_e2e_ms      qps
always_hnsw_post      34.6842            34.4445            34.9225        17.6878    120.3960         0.0001          0.4731      13.7979  72.4748
    always_acorn      20.6226            20.4485            20.8052         6.9376    100.2453         0.0532          0.0572       7.9109 126.4084
   always_irange       0.0038             0.0036             0.0040         0.0000      0.0087         0.9467          0.0533       1.1956 836.3683
       planner_A       0.0046             0.0044             0.0048         0.0004      0.0088         0.9467          0.0533       1.1960 836.1442
       planner_B       0.6168             0.6109             0.6229         0.3113      2.5247         0.9467          0.0533       1.4173 705.5884
   planner_Bstar       0.6168             0.6109             0.6229         0.3113      2.5247         0.9467          0.0533       1.4173 705.5884
          oracle       0.0000             0.0000             0.0000         0.0000      0.0000         1.0000          0.0000       1.1646 858.6800
```

- UNSAFE pairs per bucket (excluded): {'0.1%': 58, '1%': 100, '5%': 51, '10%': 97, '25%': 119, '50%': 152}
- best fixed backend (chosen on val): always_irange
- **H2**: mean regret(A) - mean regret(B) = -0.6122, 95% CI [-0.6183, -0.6063] -> does not hold; Wilcoxon p = 0; McNemar: A-only correct 0, B-only 0, p = 1
- B without probe cost: A - B = 0.0000, CI [0.0000, 0.0000]
- B* (perfect probe): A - B* = -0.6122, CI [-0.6183, -0.6063]
- **H3**: probe = 19.9% of Planner B's median end-to-end latency (fails the 10% limit); by bucket {'0.1%': 0.6157, '1%': 0.3256, '5%': 0.1506, '10%': 0.156, '25%': 0.1492, '50%': 0.3891}
- stability (5 bootstrap planners, mean regret): A 0.0046-0.0046, B 0.6168-0.6168
- outcome: H1 fails on A and B -> negative result: the local signal is not needed on this workload; No planner gain over Planner A, even with a free or a perfect probe; Both planners are worse than the best fixed backend (always_irange)

## Regime A2B (trained on A, evaluated on B, val)

```
          policy  mean_regret  mean_regret_ci_lo  mean_regret_ci_hi  median_regret  p95_regret  plan_accuracy  violation_rate  mean_e2e_ms      qps
always_hnsw_post      34.6842            34.4445            34.9225        17.6878    120.3960         0.0001          0.4731      13.7979  72.4748
    always_acorn      20.6226            20.4485            20.8052         6.9376    100.2453         0.0532          0.0572       7.9109 126.4084
   always_irange       0.0038             0.0036             0.0040         0.0000      0.0087         0.9467          0.0533       1.1956 836.3683
       planner_A       0.0046             0.0044             0.0048         0.0004      0.0088         0.9467          0.0533       1.1960 836.1442
       planner_B       0.6168             0.6109             0.6229         0.3113      2.5247         0.9467          0.0533       1.4173 705.5884
   planner_Bstar       0.6168             0.6109             0.6229         0.3113      2.5247         0.9467          0.0533       1.4173 705.5884
          oracle       0.0000             0.0000             0.0000         0.0000      0.0000         1.0000          0.0000       1.1646 858.6800
```

- UNSAFE pairs per bucket (excluded): {'0.1%': 58, '1%': 100, '5%': 51, '10%': 97, '25%': 119, '50%': 152}
- best fixed backend (chosen on val): always_irange
- **H2**: mean regret(A) - mean regret(B) = -0.6122, 95% CI [-0.6183, -0.6063] -> does not hold; Wilcoxon p = 0; McNemar: A-only correct 0, B-only 0, p = 1
- B without probe cost: A - B = 0.0000, CI [0.0000, 0.0000]
- B* (perfect probe): A - B* = -0.6122, CI [-0.6183, -0.6063]
- **H3**: probe = 19.9% of Planner B's median end-to-end latency (fails the 10% limit); by bucket {'0.1%': 0.6157, '1%': 0.3256, '5%': 0.1506, '10%': 0.156, '25%': 0.1492, '50%': 0.3891}
- stability (5 bootstrap planners, mean regret): A 0.0046-0.0046, B 0.6168-0.6168
- outcome: H1 fails on A and B -> negative result: the local signal is not needed on this workload; No planner gain over Planner A, even with a free or a perfect probe; Both planners are worse than the best fixed backend (always_irange)

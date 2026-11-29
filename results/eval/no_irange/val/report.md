# Phase 12 evaluation: no_irange, val split

Backends: hnsw_post, acorn. Features: results/processed/features.

## Regime A (trained on A, evaluated on A, val)

```
          policy  mean_regret  mean_regret_ci_lo  mean_regret_ci_hi  median_regret  p95_regret  plan_accuracy  violation_rate  mean_e2e_ms      qps
always_hnsw_post       0.0606             0.0582             0.0631         0.0000      0.4454         0.8477          0.0244       2.7019 370.1150
    always_acorn       0.9319             0.9226             0.9413         0.6502      2.5935         0.1588          0.1742       3.1753 314.9287
       planner_A       0.0266             0.0247             0.0286         0.0004      0.0918         0.9420          0.0273       2.6202 381.6456
       planner_B       0.2810             0.2787             0.2834         0.2643      0.6002         0.9420          0.0273       2.8348 352.7556
   planner_Bstar       0.2810             0.2787             0.2834         0.2643      0.6002         0.9420          0.0273       2.8348 352.7556
          oracle       0.0000             0.0000             0.0000         0.0000      0.0000         1.0000          0.0000       2.5762 388.1704
```

- UNSAFE pairs per bucket (excluded): {'0.1%': 975, '1%': 8, '5%': 40, '10%': 12, '25%': 62, '50%': 64}
- best fixed backend (chosen on val): always_hnsw_post
- **H2**: mean regret(A) - mean regret(B) = -0.2544, 95% CI [-0.2557, -0.2532] -> does not hold; Wilcoxon p = 0; McNemar: A-only correct 0, B-only 0, p = 1
- B without probe cost: A - B = 0.0000, CI [0.0000, 0.0000]
- B* (perfect probe): A - B* = -0.2544, CI [-0.2557, -0.2532]
- **H3**: probe = 18.2% of Planner B's median end-to-end latency (fails the 10% limit); by bucket {'0.1%': 0.0159, '1%': 0.0811, '5%': 0.1951, '10%': 0.1914, '25%': 0.2771, '50%': 0.2861}
- stability (5 bootstrap planners, mean regret): A 0.0266-0.0267, B 0.2810-0.2810
- outcome: H1 fails on A and B -> negative result: the local signal is not needed on this workload; No planner gain over Planner A, even with a free or a perfect probe

## Regime B (trained on B, evaluated on B, val)

```
          policy  mean_regret  mean_regret_ci_lo  mean_regret_ci_hi  median_regret  p95_regret  plan_accuracy  violation_rate  mean_e2e_ms      qps
always_hnsw_post       1.4248             1.4187             1.4309         1.1481      4.0242         0.0724          0.4356      15.8579  63.0600
    always_acorn       0.0084             0.0079             0.0089         0.0000      0.0110         0.9448          0.0166       7.9508 125.7739
       planner_A       0.0085             0.0079             0.0090         0.0000      0.0110         0.9448          0.0166       7.9511 125.7688
       planner_B       0.0452             0.0446             0.0457         0.0298      0.1289         0.9535          0.0166       8.1553 122.6197
   planner_Bstar       0.0451             0.0446             0.0457         0.0298      0.1288         0.9535          0.0166       8.1550 122.6248
          oracle       0.0000             0.0000             0.0000         0.0000      0.0000         1.0000          0.0000       7.8579 127.2612
```

- UNSAFE pairs per bucket (excluded): {'0.1%': 908, '1%': 326, '5%': 279, '10%': 463, '25%': 517, '50%': 439}
- best fixed backend (chosen on val): always_acorn
- **H2**: mean regret(A) - mean regret(B) = -0.0367, 95% CI [-0.0371, -0.0363] -> does not hold; Wilcoxon p = 0; McNemar: A-only correct 205, B-only 491, p = 5.79e-28
- B without probe cost: A - B = 0.0014, CI [0.0011, 0.0017]
- B* (perfect probe): A - B* = -0.0367, CI [-0.0371, -0.0363]
- **H3**: probe = 2.5% of Planner B's median end-to-end latency (passes the 10% limit); by bucket {'0.1%': 0.0185, '1%': 0.0653, '5%': 0.0259, '10%': 0.0264, '25%': 0.0146, '50%': 0.0288}
- stability (5 bootstrap planners, mean regret): A 0.0085-0.0085, B 0.0452-0.0453
- outcome: H1 fails on A and B -> negative result: the local signal is not needed on this workload; B beats A only before probe cost -> gain is real but too expensive; Both planners are worse than the best fixed backend (always_acorn)

## Regime A2B (trained on A, evaluated on B, val)

```
          policy  mean_regret  mean_regret_ci_lo  mean_regret_ci_hi  median_regret  p95_regret  plan_accuracy  violation_rate  mean_e2e_ms      qps
always_hnsw_post       1.4248             1.4187             1.4309         1.1481      4.0242         0.0724          0.4356      15.8579  63.0600
    always_acorn       0.0084             0.0079             0.0089         0.0000      0.0110         0.9448          0.0166       7.9508 125.7739
       planner_A       0.7950             0.7911             0.7991         0.8457      1.7757         0.2439          0.3496      14.0328  71.2614
       planner_B       0.8331             0.8292             0.8373         0.8738      1.8143         0.2439          0.3496      14.2562  70.1447
   planner_Bstar       0.8331             0.8292             0.8373         0.8738      1.8143         0.2439          0.3496      14.2562  70.1447
          oracle       0.0000             0.0000             0.0000         0.0000      0.0000         1.0000          0.0000       7.8579 127.2612
```

- UNSAFE pairs per bucket (excluded): {'0.1%': 908, '1%': 326, '5%': 279, '10%': 463, '25%': 517, '50%': 439}
- best fixed backend (chosen on val): always_acorn
- **H2**: mean regret(A) - mean regret(B) = -0.0381, 95% CI [-0.0384, -0.0379] -> does not hold; Wilcoxon p = 0; McNemar: A-only correct 0, B-only 0, p = 1
- B without probe cost: A - B = 0.0000, CI [0.0000, 0.0000]
- B* (perfect probe): A - B* = -0.0381, CI [-0.0384, -0.0379]
- **H3**: probe = 1.5% of Planner B's median end-to-end latency (passes the 10% limit); by bucket {'0.1%': 0.0134, '1%': 0.0653, '5%': 0.0123, '10%': 0.0139, '25%': 0.0144, '50%': 0.0148}
- stability (5 bootstrap planners, mean regret): A 0.7950-0.7950, B 0.8331-0.8331
- outcome: H1 fails on A and B -> negative result: the local signal is not needed on this workload; No planner gain over Planner A, even with a free or a perfect probe; Both planners are worse than the best fixed backend (always_acorn)

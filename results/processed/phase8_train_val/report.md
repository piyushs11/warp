## Phase 8: H1 on train + val

Pairs: 288000. Rule: fastest backend with Recall@10 >= 0.9; safe backends within 3% form the oracle set; none safe = UNSAFE.

### Attribute A

- winner share per bucket (safe pairs):

```
 s_target  hnsw_post  acorn  irange  max_share  mixed  unsafe_pairs
    0.001      0.051  0.000   0.949      0.949  False           328
    0.010      0.003  0.023   0.974      0.974  False             6
    0.050      0.056  0.011   0.934      0.934  False            77
    0.100      0.012  0.001   0.987      0.987  False            12
    0.250      0.259  0.003   0.739      0.739  False            71
    0.500      0.199  0.002   0.799      0.799  False            79
```

- buckets with no backend above 70%: 0 (none)
- H(W | s) = 0.4294 bits; IG = 0.001 bits (permutation mean 0.0001); p = 0.001
- H1 supported: **False**

### Attribute B

- winner share per bucket (safe pairs):

```
 s_target  hnsw_post  acorn  irange  max_share  mixed  unsafe_pairs
    0.001      0.001  0.078   0.922      0.922  False           513
    0.010      0.000  0.058   0.942      0.942  False           417
    0.050      0.000  0.027   0.973      0.973  False           253
    0.100      0.000  0.028   0.972      0.972  False           368
    0.250      0.000  0.036   0.964      0.964  False           599
    0.500      0.001  0.064   0.935      0.935  False           691
```

- buckets with no backend above 70%: 0 (none)
- H(W | s) = 0.2784 bits; IG = 0.0256 bits (permutation mean 0.0001); p = 0.001
- H1 supported: **False**

## Gate

H1 NOT supported on attribute B: report the negative result, still run the planners for completeness, and spend the remaining time on ablations.

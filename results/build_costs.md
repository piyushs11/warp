# Build costs, SIFT1M, 12 threads, Chameleon compute_skylake (Xeon Gold 6126)
| Backend | Build time (s) | Index size (MB) | Peak RAM (KiB) |
|---|---|---|---|
| Faiss-HNSW M=40 efC=1000 | 414.6 | 808.8 | 1362076 |
| iRangeGraph M=40 efC=1000 | 3530.4 | 1492.1 | 5994732 |
| ACORN g=25 M=40 Mb=64 | 1453.9 | 1070.4 | 2032536 |

Note: ACORN row is the original-pruning build (FANNBench commit 0621b860). The HEAD build
(RNG pruning) took 1372.9 s, 1070.4 MB, 2032148 KiB peak but fails filtered search at <=10%
selectivity, so it is not used. ACORN query peak RSS with the old per-query pass map: 11478064 KiB (10.95 GiB).

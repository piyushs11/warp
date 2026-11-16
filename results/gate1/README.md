# Gate 1 (Phase 1) results, SIFT1M, K=10, 1 core

- hnsw_irange_exp_results.csv: HNSW and iRangeGraph sweeps. Also contains early ACORN rows
  from the HEAD (RNG-pruned) index with recall ~0; ignore those.
- acorn_origprune_exp_results.csv: ACORN sweep from FANNBench commit 0621b860 (original pruning).
  Use the ACORN rows from this file only.
- summary_*.txt: output of scripts/summarize_phase1.py (best QPS at recall >= 0.9 per selectivity).
Each CSV also holds the upstream authors' historical rows; filter on the 2026 date in the File column.

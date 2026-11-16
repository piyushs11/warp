#!/bin/bash
# usage: sweep_phase1.sh <hnsw|irange|acorn> <core>
cd ${FB_DIR:-$HOME/warp/external/FANNBench/FANNBench}
for c in 20 19 10 6; do
  for ef in 16 32 64 128 256 512 1024 2048; do
    taskset -c $2 bash ./run_$1.sh query multi_hnsw $ef $c
  done
done

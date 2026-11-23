#!/usr/bin/env bash
# Phase 5, Step 4: build the backend indexes.
#
#   HNSW (faiss)   1 index  - hnsw_build never reads attributes, so A and B share it
#   ACORN-gamma    1 index  - acorn_build never reads attributes either
#   iRangeGraph    2 indexes - it sorts vectors by the attribute, so one per variant
#
# Usage:
#   bash scripts/phase5/build_indexes.sh all
# or:
#   bash scripts/phase5/build_indexes.sh hnsw
#   bash scripts/phase5/build_indexes.sh acorn
#   bash scripts/phase5/build_indexes.sh irange_A
#   bash scripts/phase5/build_indexes.sh irange_B

set -euo pipefail

FB=${FB:-$HOME/FANNBench}
THREADS=${THREADS:-$(nproc)}
M=${M:-40}
EFC=${EFC:-1000}
GAMMA=${GAMMA:-25}
MBETA=${MBETA:-64}
K=10

BASE=${BASE:-data/raw/sift/sift_base.fvecs}
IN=data/backends/inputs
IDX=data/backends/index
LOG=results/phase5/build_logs

mkdir -p "$IDX" "$LOG"

[ -f "$IN/inputs.json" ] || {
    echo "run prepare_backend_inputs.py first (Step 3)"
    exit 1
}

N=$(python -c "import json; print(json.load(open('$IN/inputs.json'))['N'])")
DIM=$(python -c "import json; print(json.load(open('$IN/inputs.json'))['dim'])")

TIMER="/usr/bin/time -v"
[ -x /usr/bin/time ] || TIMER=""

HNSW_BIN=$FB/faiss/build/demos/hnsw_build
ACORN_BIN=$FB/ACORN/build/demos/acorn_build
IRG_BIN=$FB/iRangeGraph/build/tests/buildindex

HNSW_IDX=$IDX/hnsw_M${M}_efc${EFC}.index
ACORN_IDX=$IDX/acorn_M${M}_g${GAMMA}_Mb${MBETA}.index


record () {
    local rss
    rss=$(grep -m1 "Maximum resident set size" "$3" 2>/dev/null | awk '{print $NF}' || true)

    [ -f results/phase5/build_times.csv ] || \
        echo "index,seconds,peak_rss_kb,threads,params,finished" \
        > results/phase5/build_times.csv

    echo "$1,$2,${rss:-NA},$THREADS,\"M=$M efc=$EFC gamma=$GAMMA Mb=$MBETA\",$(date '+%F %T')" \
        >> results/phase5/build_times.csv
}


build_hnsw () {
    if [ -f "$HNSW_IDX" ]; then
        echo "exists: $HNSW_IDX"
        return
    fi

    echo "building HNSW -> $HNSW_IDX  (log $LOG/hnsw.log)"

    local t0=$SECONDS

    $TIMER "$HNSW_BIN" \
        sift1M "$N" "$K" "$THREADS" "$BASE" \
        "$IN/attr_A.json" \
        "$HNSW_IDX.partial" \
        "$DIM" "$M" "$EFC" \
        > "$LOG/hnsw.log" 2>&1

    mv "$HNSW_IDX.partial" "$HNSW_IDX"

    record hnsw $((SECONDS - t0)) "$LOG/hnsw.log"

    echo "HNSW done in $((SECONDS - t0)) s"
}


build_acorn () {
    if [ -f "$ACORN_IDX" ]; then
        echo "exists: $ACORN_IDX"
        return
    fi

    echo "building ACORN -> $ACORN_IDX  (log $LOG/acorn.log)"

    local t0=$SECONDS

    $TIMER "$ACORN_BIN" \
        sift1M "$N" "$GAMMA" "$M" "$MBETA" "$K" "$THREADS" \
        "$BASE" "$IN/attr_A.json" \
        "$ACORN_IDX.partial" \
        "$DIM" \
        > "$LOG/acorn.log" 2>&1

    mv "$ACORN_IDX.partial" "$ACORN_IDX"

    record acorn $((SECONDS - t0)) "$LOG/acorn.log"

    echo "ACORN done in $((SECONDS - t0)) s"
}


build_irange () {
    local v=$1

    local out=$IDX/irange_${v}_M${M}_efc${EFC}

    if [ -f "$out.index" ]; then
        echo "exists: $out.index"
        return
    fi

    echo "building iRangeGraph ($v) -> $out.index  (log $LOG/irange_$v.log)"

    local t0=$SECONDS

    $TIMER "$IRG_BIN" \
        --data_path "$IN/base.bin" \
        --index_file "$out.index.partial" \
        --attr_file "$IN/attr_$v.bin" \
        --id2od_file "$out.id2od" \
        --M "$M" \
        --N "$N" \
        --ef_construction "$EFC" \
        --threads "$THREADS" \
        > "$LOG/irange_$v.log" 2>&1

    mv "$out.index.partial" "$out.index"

    record "irange_$v" $((SECONDS - t0)) "$LOG/irange_$v.log"

    echo "iRangeGraph ($v) done in $((SECONDS - t0)) s"
}


case "${1:-all}" in
    hnsw)
        build_hnsw
        ;;
    acorn)
        build_acorn
        ;;
    irange_A)
        build_irange A
        ;;
    irange_B)
        build_irange B
        ;;
    all)
        build_hnsw
        build_acorn
        build_irange A
        build_irange B
        ;;
    *)
        echo "usage: $0 [all|hnsw|acorn|irange_A|irange_B]"
        exit 1
        ;;
esac

ls -lh "$IDX"

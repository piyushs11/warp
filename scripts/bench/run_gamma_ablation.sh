#!/usr/bin/env bash
# Phase 13.4 ACORN gamma ablation, same recipe as gamma=12. Usage: bash scripts/bench/run_gamma_ablation.sh <gamma>
# Each stage is skipped if already done (resume after an interruption).
cd ~/warp
source ~/piyush_git.sh
set -euo pipefail
G=${1:?usage: $0 <gamma>}
STOP_AFTER=${2:-}
FBP=$HOME/warp/external/FANNBench
OP=$HOME/acorn_origprune
TAG=gamma$G
IDX=data/backends/index
LOG=results/phase5/build_logs
YAML=configs/frozen_params_${TAG}.yaml
OUTDIR=results/bench/phase6_${TAG}
ST=results/bench/stages_${TAG}
mkdir -p $ST $LOG $OUTDIR

stage () { local n=$1; shift; if [ -f $ST/$n.done ]; then echo "[skip] $n"; else echo "[run ] $n  $(date '+%F %T')"; "$@"; touch $ST/$n.done; fi; if [ "$n" = "$STOP_AFTER" ]; then echo "stopped after stage $n"; exit 0; fi; }

build () {
  local OUT=$IDX/acorn_M40_g${G}_Mb64.index
  if [ -f $OUT ]; then echo "index exists, skipping build"; return 0; fi
  local N DIM t0 rss
  N=$(python -c "import json; print(json.load(open('data/backends/inputs/inputs.json'))['N'])")
  DIM=$(python -c "import json; print(json.load(open('data/backends/inputs/inputs.json'))['dim'])")
  t0=$SECONDS
  /usr/bin/time -v $OP/build/demos/acorn_build sift1M $N $G 40 64 10 48 \
    data/raw/sift/sift_base.fvecs data/backends/inputs/attr_A.json $OUT.partial $DIM > $LOG/acorn_g$G.log 2>&1
  mv $OUT.partial $OUT
  rss=$(grep -m1 "Maximum resident set size" $LOG/acorn_g$G.log | awk '{print $NF}')
  echo "acorn_g$G,$((SECONDS-t0)),${rss:-NA},48,\"M=40 efc=1000 gamma=$G Mb=64 (original-prune binary)\",$(date '+%F %T')" >> results/phase5/build_times.csv
  echo "built in $((SECONDS-t0)) s, peak RSS kB: ${rss:-NA}"; ls -l $OUT
}
sweep () { python scripts/bench/run_jobs.py --set val --sweep --tag ${TAG}_sweep_val --methods acorn --gamma $G --cores 13-23 --fb $FBP; }
tune () { python scripts/bench/tune.py --set val --tag ${TAG}_sweep_val --out-yaml $YAML --out-dir $OUTDIR; }
freeze () {
  git add $YAML $OUTDIR/tuning_table.csv $OUTDIR/sweep_summary.csv scripts/bench/run_gamma_ablation.sh
  pcommit -m "Phase 13.4: freeze ACORN gamma=$G settings (tuned on val, original-prune index)"
  git tag -a phase13-${TAG}-frozen -m "ACORN gamma=$G frozen settings"
  git --no-pager log -1 --format='%h %an <%ae> %s'
}
frozen () { python scripts/bench/run_jobs.py --set $1 --frozen $YAML --repeats 3 --methods acorn --gamma $G --tag frozen_$1_${TAG} --cores $2 --fb $FBP; }
check () {
  SPLITS="$*" G=$G OUTDIR=$OUTDIR python - <<'PYEOF'
import os, sys
sys.path.insert(0, "scripts/bench")
import pandas as pd
from bench_common import score_tag, read_vecs
G = os.environ["G"]; out = os.environ["OUTDIR"]
base = read_vecs("data/raw/sift/sift_base.fvecs"); qs = read_vecs("data/raw/sift/sift_query.fvecs")
tt = pd.read_csv(out + "/tuning_table.csv")
tt = tt[tt.method == "acorn"][["variant", "s_target", "share_ok"]]
for split in os.environ["SPLITS"].split():
    pp = score_tag(f"frozen_{split}_gamma{G}", split, base, qs)
    ident = pp.groupby("gid").recall_tie.nunique().max() == 1
    s = (pp[pp.rep == 1].assign(ok=lambda d: d.recall_tie >= 0.9)
           .groupby(["variant", "s_target"]).ok.mean().reset_index())
    m = s.merge(tt, on=["variant", "s_target"])
    print(split, "rows", len(pp), "reps", sorted(pp.rep.unique()), "recall identical across repeats:", ident,
          "| max |share - tuning| =", round(float((m.ok - m.share_ok).abs().max()), 5))
    assert ident and len(pp) > 0
PYEOF
}
test_run () {
  if pgrep -f "acorn_query|hnsw_query|train_planners|evaluate.py|run_jobs" > /dev/null; then echo "STOP: other jobs running"; return 1; fi
  frozen test 13
}
planners () {
  python scripts/bench/ablation_table.py --gamma-tag $TAG 2>&1 | tee results/processed/ablation_table_${TAG}.log
  python scripts/bench/train_planners.py --features-dir results/processed/features_${TAG} --tag $TAG 2>&1 | tee results/planners/train_${TAG}.log
}
evalsplit () { python scripts/bench/evaluate.py --tag $TAG --split $1 2>&1 | tee results/eval/${TAG}_$1.log; }
labels () {
  G=$G python - <<'PYEOF'
import os, numpy as np, pandas as pd
G = os.environ["G"]
M = ["hnsw_post", "acorn", "irange"]
def counts(path):
    t = pd.read_parquet(path)
    lat = t[[f"lat_{m}" for m in M]].to_numpy()
    safe = t[[f"rec_{m}" for m in M]].to_numpy() >= 0.9
    best = np.where(safe, lat, np.inf).argmin(1)
    lab = np.where(safe.any(1), np.array(M)[best], "UNSAFE")
    return pd.Series(lab).value_counts().to_dict()
for s in ["train", "val", "test"]:
    print(s, "main :", counts(f"results/processed/features/planner_table_{s}.parquet"))
    print(s, "g=" + G + ":", counts(f"results/processed/features_gamma{G}/planner_table_{s}.parquet"))
PYEOF
}
finish () {
  git add results/planners/$TAG results/planners/train_${TAG}.log results/eval/$TAG results/eval/${TAG}_val.log \
          results/eval/${TAG}_test.log results/bench/test_started_frozen_params_${TAG}.json \
          results/processed/ablation_table_${TAG}.log
  pcommit -m "Phase 13.4: ACORN gamma=$G planners and evaluation (val, test)"
  git tag -a phase13-${TAG}-done -m "ACORN gamma=$G ablation complete"
  git --no-pager log -1 --format='%h %an <%ae> %s'
}

stage build build
stage sweep sweep
stage tune tune
stage freeze freeze
stage frozen_val frozen val 13-23
stage frozen_train frozen train 13-23
stage check_vt check val train
stage test_run test_run
stage check_test check test
stage planners planners
stage eval_val evalsplit val
stage eval_test evalsplit test
stage labels labels
stage finish finish
echo "ALL DONE $(date '+%F %T')"

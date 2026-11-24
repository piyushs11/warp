"""Phase 7: consolidate frozen runs into results/raw/benchmark_{split}.parquet (one row per pair x backend).
Latency and recall are the median of 3 repeats; a bucket is scored per repeat only if its returned ids differ."""
import glob, hashlib, os, subprocess, sys
sys.path.insert(0, "scripts/bench")
import numpy as np
import pandas as pd
import bench_common as bc

METHODS = ("hnsw_post", "acorn", "irange")
COLS = ["pair_id", "base_qid", "split", "attr_variant", "s_target", "level", "method", "params", "latency_ms",
        "filter_setup_ms", "recall_at_10", "recall_min", "recall_max", "recall_raw", "dist_comps", "n_returned",
        "n_fail_filter", "n_pass_exact", "local_rate_oracle", "ids_stable", "recall_rule", "machine", "commit",
        "frozen_sha256"]


def main():
    tt = pd.read_csv("results/bench/phase6/tuning_table.csv")
    tt["s6"] = tt.s_target.round(6)
    base = bc.read_vecs("data/raw/sift/sift_base.fvecs")
    queries = bc.read_vecs("data/raw/sift/sift_query.fvecs")
    attrs = {v: np.fromfile(f"{bc.IN}/attr_{v}.bin", dtype=np.int32) for v in "AB"}
    sha = hashlib.sha256(open("configs/frozen_params.yaml", "rb").read()).hexdigest()
    commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip()
    os.makedirs("results/raw", exist_ok=True)
    for split in ("val", "test", "train"):
        frames = []
        for D in sorted(glob.glob(f"{bc.SETS}/{split}/*/")):
            g = os.path.basename(D.rstrip("/"))
            v, s = g[0], round(float(g.split("_")[1][1:]) / 100, 6)
            pairs = pd.read_csv(f"{D}/pairs.csv")
            q = queries[pairs.base_qid.values]
            for m in METHODS:
                ef = int(tt[(tt.variant == v) & (tt.s6 == s) & (tt.method == m)].ef.iloc[0])
                fs = [f"{bc.RUNS}/frozen_{split}/{g}/{m}.ef{ef}.r{k}.csv" for k in (1, 2, 3)]
                raw = [pd.read_csv(f) for f in fs]
                idc = [c for c in raw[0].columns if c.startswith("id")]
                stable = all(raw[0][idc].equals(x[idc]) for x in raw[1:])
                es = [bc.evaluate_recall(f, pairs, attrs[v], base, q, bc.K) for f in (fs[:1] if stable else fs)]
                rec = np.vstack([e.recall_tie.values for e in es])
                e = es[0]
                lat = np.median([x.latency_us.values for x in raw], axis=0)
                assert len(e) == len(lat) == len(pairs)
                frames.append(e.assign(
                    method=m, params=f"ef={ef}", split=split, attr_variant=v,
                    latency_ms=lat / 1000,
                    filter_setup_ms=np.median([x.filter_setup_us.values for x in raw], axis=0) / 1000,
                    recall_at_10=np.median(rec, axis=0), recall_min=rec.min(axis=0), recall_max=rec.max(axis=0),
                    recall_raw=np.median(np.vstack([x.recall.values for x in es]), axis=0),
                    dist_comps=np.median([x.ndis.values for x in raw], axis=0),
                    n_fail_filter=np.vstack([x.n_fail_filter.values for x in es]).max(axis=0),
                    local_rate_oracle=pairs.local_rate_oracle.values, ids_stable=stable,
                    recall_rule="median_of_3", machine="warp-2", commit=commit, frozen_sha256=sha)[COLS])
            print(split, g, "done", flush=True)
        out = pd.concat(frames, ignore_index=True)
        out.to_parquet(f"results/raw/benchmark_{split}.parquet", index=False)
        print(f"== {split}: rows {len(out)}, returned ids failing filter: {int(out.n_fail_filter.sum())}", flush=True)
        print("   ids_stable share:", out.groupby("method").ids_stable.mean().round(3).to_dict(),
              " irange rows with recall varying across repeats:",
              round(float((out[out.method == "irange"].recall_min != out[out.method == "irange"].recall_max).mean()), 4))
        if split == "val":
            out["s6"] = out.s_target.round(6)
            sh = out.assign(ok=out.recall_at_10 >= 0.9).groupby(["attr_variant", "s6", "method"]).ok.mean().reset_index()
            mm = tt.merge(sh, left_on=["variant", "s6", "method"], right_on=["attr_variant", "s6", "method"])
            print("   val share vs tuning table, max |diff| by method:",
                  (mm.ok - mm.share_ok).abs().groupby(mm.method).max().round(4).to_dict(), flush=True)


if __name__ == "__main__":
    main()

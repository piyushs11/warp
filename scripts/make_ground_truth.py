import argparse
import hashlib
import json
import multiprocessing as mp
import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np
import pandas as pd


SELS = [0.001, 0.01, 0.05, 0.10, 0.25, 0.50]
LEVELS = ["easy", "neutral", "hard"]
PER_Q = 18
TOPK = 10


# Shared read-only objects inherited by forked workers.
X = None
XN = None
Q = None

A = None
B = None

ORDER_A = None
SORT_A = None
ORDER_B = None
SORT_B = None

LA = None
UA = None
LB = None
UB = None


def read_fvecs(path):
    raw = np.fromfile(path, dtype=np.int32)
    d = int(raw[0])

    x = raw.reshape(-1, d + 1)[:, 1:].view(np.float32)

    # Important: contiguous matrix for fast BLAS matrix-vector multiply.
    return np.ascontiguousarray(x)


def md5_file(path):
    h = hashlib.md5()

    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)

    return h.hexdigest()


def top10_for_range(dist, order, sorted_attr, l, u):
    # Find all base-vector IDs whose attribute is inside [l, u].
    left = np.searchsorted(sorted_attr, l, side="left")
    right = np.searchsorted(sorted_attr, u, side="right")

    ids = order[left:right]

    if len(ids) < TOPK:
        raise RuntimeError(
            f"filter [{l}, {u}] contains only {len(ids)} vectors"
        )

    d = dist[ids]

    # We only need the 10 smallest, not a full sort.
    p = np.argpartition(d, TOPK - 1)[:TOPK]

    best_ids = ids[p]
    best_d = d[p]

    # Deterministic order: distance first, ID as tie breaker.
    z = np.lexsort((best_ids, best_d))

    return best_ids[z].astype(np.int32), best_d[z].astype(np.float32)


def solve_query(qid):
    q = Q[qid]

    # Squared L2:
    # ||x-q||^2 = ||x||^2 - 2*x.q + ||q||^2
    dist = XN - 2.0 * (X @ q) + np.dot(q, q)
    dist = np.maximum(dist, 0).astype(np.float32, copy=False)

    ids_a = np.empty((PER_Q, TOPK), dtype=np.int32)
    dst_a = np.empty((PER_Q, TOPK), dtype=np.float32)

    ids_b = np.empty((PER_Q, TOPK), dtype=np.int32)
    dst_b = np.empty((PER_Q, TOPK), dtype=np.float32)

    for j in range(PER_Q):
        ids_a[j], dst_a[j] = top10_for_range(
            dist,
            ORDER_A,
            SORT_A,
            int(LA[qid, j]),
            int(UA[qid, j]),
        )

        ids_b[j], dst_b[j] = top10_for_range(
            dist,
            ORDER_B,
            SORT_B,
            int(LB[qid, j]),
            int(UB[qid, j]),
        )

    return qid, ids_a, dst_a, ids_b, dst_b


def pct(s):
    return f"{100 * s:g}"


def write_fannbench_json(path, ids):
    # FANNBench ground-truth JSON is a flat list of IDs.
    with open(path, "w") as f:
        json.dump(ids.reshape(-1).astype(int).tolist(), f, indent=4)


def main():
    global X, XN, Q
    global A, B, ORDER_A, SORT_A, ORDER_B, SORT_B
    global LA, UA, LB, UB

    p = argparse.ArgumentParser()

    p.add_argument(
        "--base",
        default="data/raw/sift/sift_base.fvecs"
    )

    p.add_argument(
        "--query",
        default="data/raw/sift/sift_query.fvecs"
    )

    p.add_argument(
        "--attr-dir",
        default="data/attributes"
    )

    p.add_argument(
        "--workload-dir",
        default="data/workload"
    )

    p.add_argument(
        "--b-name",
        default="km10000"
    )

    p.add_argument(
        "--out-root",
        default="data/ground_truth"
    )

    p.add_argument(
        "--tag",
        default="full"
    )

    p.add_argument(
        "--n-base",
        type=int,
        default=0,
        help="0 means all 10,000 queries"
    )

    p.add_argument(
        "--workers",
        type=int,
        default=8
    )

    p.add_argument(
        "--seed",
        type=int,
        default=2026
    )

    args = p.parse_args()

    t0 = time.time()

    out = os.path.join(args.out_root, args.tag)
    os.makedirs(out, exist_ok=True)

    print("Reading SIFT base vectors...")
    X = read_fvecs(args.base)

    print("Reading SIFT queries...")
    Q = read_fvecs(args.query)

    print("base:", X.shape)
    print("queries:", Q.shape)

    # Precompute ||x||^2 once.
    print("Computing base-vector norms...")
    XN = np.einsum("ij,ij->i", X, X).astype(np.float32)

    print("Loading attributes...")
    A = np.load(
        os.path.join(args.attr_dir, "attr_A.npy")
    ).astype(np.int32)

    B = np.load(
        os.path.join(
            args.attr_dir,
            f"attr_B_{args.b_name}.npy"
        )
    ).astype(np.int32)

    assert len(A) == len(B) == len(X)

    print("Preparing sorted attribute indexes...")

    ORDER_A = np.argsort(A, kind="stable")
    SORT_A = A[ORDER_A]

    ORDER_B = np.argsort(B, kind="stable")
    SORT_B = B[ORDER_B]

    print("Loading Phase 3 workloads...")

    wa = pd.read_parquet(
        os.path.join(args.workload_dir, "workload_A.parquet")
    ).sort_values("pair_id")

    wb = pd.read_parquet(
        os.path.join(args.workload_dir, "workload_B.parquet")
    ).sort_values("pair_id")

    nq = len(Q)

    assert len(wa) == nq * PER_Q
    assert len(wb) == nq * PER_Q

    assert np.array_equal(
        wa["pair_id"].to_numpy(),
        np.arange(len(wa))
    )

    assert np.array_equal(
        wb["pair_id"].to_numpy(),
        np.arange(len(wb))
    )

    # Each query has 18 rows, in exactly the order generated in Phase 3.
    LA = wa["l"].to_numpy(np.int32).reshape(nq, PER_Q)
    UA = wa["u"].to_numpy(np.int32).reshape(nq, PER_Q)

    LB = wb["l"].to_numpy(np.int32).reshape(nq, PER_Q)
    UB = wb["u"].to_numpy(np.int32).reshape(nq, PER_Q)

    # Choose queries deterministically for a dev run.
    if args.n_base > 0:
        rng = np.random.default_rng(args.seed)

        qids = np.sort(
            rng.choice(
                nq,
                min(args.n_base, nq),
                replace=False
            )
        )
    else:
        qids = np.arange(nq, dtype=np.int64)

    nsel = len(qids)

    print("Queries to process:", nsel)
    print("Workers:", args.workers)

    ids_a = np.empty(
        (nsel, PER_Q, TOPK),
        dtype=np.int32
    )

    dst_a = np.empty(
        (nsel, PER_Q, TOPK),
        dtype=np.float32
    )

    ids_b = np.empty(
        (nsel, PER_Q, TOPK),
        dtype=np.int32
    )

    dst_b = np.empty(
        (nsel, PER_Q, TOPK),
        dtype=np.float32
    )

    qpos = {
        int(qid): i
        for i, qid in enumerate(qids)
    }

    ctx = mp.get_context("fork")

    done = 0

    with ProcessPoolExecutor(
        max_workers=args.workers,
        mp_context=ctx
    ) as ex:

        futures = {
            ex.submit(solve_query, int(qid)): int(qid)
            for qid in qids
        }

        for fut in as_completed(futures):
            qid, ia, da, ib, db = fut.result()

            p0 = qpos[qid]

            ids_a[p0] = ia
            dst_a[p0] = da
            ids_b[p0] = ib
            dst_b[p0] = db

            done += 1

            if done % 25 == 0 or done == nsel:
                print(
                    f"{done:,}/{nsel:,} queries complete"
                )

    pair_ids = (
        qids[:, None] * PER_Q
        + np.arange(PER_Q)[None, :]
    ).reshape(-1).astype(np.int64)

    # Flatten query x 18 into pair rows.
    ids_a_flat = ids_a.reshape(-1, TOPK)
    dst_a_flat = dst_a.reshape(-1, TOPK)

    ids_b_flat = ids_b.reshape(-1, TOPK)
    dst_b_flat = dst_b.reshape(-1, TOPK)

    np.save(
        f"{out}/pair_ids.npy",
        pair_ids
    )

    np.save(
        f"{out}/gt_A_ids.npy",
        ids_a_flat
    )

    np.save(
        f"{out}/gt_A_dists.npy",
        dst_a_flat
    )

    np.save(
        f"{out}/gt_B_ids.npy",
        ids_b_flat
    )

    np.save(
        f"{out}/gt_B_dists.npy",
        dst_b_flat
    )

    # Save d10 separately because tie-aware recall uses this threshold.
    np.save(
        f"{out}/gt_A_d10.npy",
        dst_a_flat[:, 9]
    )

    np.save(
        f"{out}/gt_B_d10.npy",
        dst_b_flat[:, 9]
    )

    # Export FANNBench-style ID files.
    #
    # Within each selectivity:
    # q0 easy, q0 neutral, q0 hard,
    # q1 easy, q1 neutral, q1 hard, ...
    for si, s in enumerate(SELS):
        j0 = si * 3
        j1 = j0 + 3

        ga = ids_a[:, j0:j1, :].reshape(-1, TOPK)
        gb = ids_b[:, j0:j1, :].reshape(-1, TOPK)

        write_fannbench_json(
            f"{out}/fannbench_gt_A_s{pct(s)}.json",
            ga
        )

        write_fannbench_json(
            f"{out}/fannbench_gt_B_s{pct(s)}.json",
            gb
        )

    manifest = {
        "tag": args.tag,
        "seed": args.seed,
        "b_name": args.b_name,
        "n_base_queries": int(nsel),
        "pairs_per_query_per_variant": PER_Q,
        "topk": TOPK,
        "distance": "squared_l2",
        "query_ids_md5": hashlib.md5(
            qids.tobytes()
        ).hexdigest(),
        "workload_A_md5": md5_file(
            os.path.join(
                args.workload_dir,
                "workload_A.parquet"
            )
        ),
        "workload_B_md5": md5_file(
            os.path.join(
                args.workload_dir,
                "workload_B.parquet"
            )
        ),
        "seconds": round(
            time.time() - t0,
            1
        ),
    }

    with open(
        f"{out}/manifest.json",
        "w"
    ) as f:
        json.dump(
            manifest,
            f,
            indent=2
        )

    print()
    print("Done.")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()

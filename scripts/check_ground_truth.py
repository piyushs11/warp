import argparse
import json
import os

import numpy as np
import pandas as pd


TOPK = 10
PER_Q = 18
SELS = [0.001, 0.01, 0.05, 0.10, 0.25, 0.50]


def read_fvecs(path):
    raw = np.fromfile(path, dtype=np.int32)
    d = int(raw[0])
    x = raw.reshape(-1, d + 1)[:, 1:].view(np.float32)
    return np.ascontiguousarray(x)


def pct(s):
    return f"{100 * s:g}"


def main():
    p = argparse.ArgumentParser()

    p.add_argument(
        "--tag",
        default="dev50"
    )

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
        "--gt-root",
        default="data/ground_truth"
    )

    p.add_argument(
        "--out",
        default="results/phase4"
    )

    p.add_argument(
        "--sample",
        type=int,
        default=200
    )

    p.add_argument(
        "--seed",
        type=int,
        default=2026
    )

    args = p.parse_args()

    os.makedirs(args.out, exist_ok=True)

    D = os.path.join(args.gt_root, args.tag)

    print("Loading Phase 4 manifest...")

    with open(f"{D}/manifest.json") as f:
        man = json.load(f)

    b_name = man["b_name"]

    print("B variant:", b_name)

    print("Loading ground truth...")

    pair_ids = np.load(f"{D}/pair_ids.npy")

    gt = {
        "A": {
            "ids": np.load(f"{D}/gt_A_ids.npy"),
            "dists": np.load(f"{D}/gt_A_dists.npy"),
            "d10": np.load(f"{D}/gt_A_d10.npy"),
        },
        "B": {
            "ids": np.load(f"{D}/gt_B_ids.npy"),
            "dists": np.load(f"{D}/gt_B_dists.npy"),
            "d10": np.load(f"{D}/gt_B_d10.npy"),
        },
    }

    print("Loading workloads...")

    work = {
        "A": pd.read_parquet(
            f"{args.workload_dir}/workload_A.parquet"
        ).sort_values("pair_id").reset_index(drop=True),

        "B": pd.read_parquet(
            f"{args.workload_dir}/workload_B.parquet"
        ).sort_values("pair_id").reset_index(drop=True),
    }

    attrs = {
        "A": np.load(
            f"{args.attr_dir}/attr_A.npy"
        ),

        "B": np.load(
            f"{args.attr_dir}/attr_B_{b_name}.npy"
        ),
    }

    ok = {}
    values = {}

    # --------------------------------------------------
    # 1. Basic shapes
    # --------------------------------------------------

    expected_rows = len(pair_ids)

    shape_ok = True

    for v in ["A", "B"]:
        shape_ok &= (
            gt[v]["ids"].shape == (expected_rows, TOPK)
        )

        shape_ok &= (
            gt[v]["dists"].shape == (expected_rows, TOPK)
        )

        shape_ok &= (
            gt[v]["d10"].shape == (expected_rows,)
        )

    ok["correct_shapes"] = bool(shape_ok)

    values["n_pairs_per_variant"] = int(expected_rows)

    # --------------------------------------------------
    # 2. pair_ids are unique and valid
    # --------------------------------------------------

    ok["pair_ids_unique"] = bool(
        len(np.unique(pair_ids)) == len(pair_ids)
    )

    ok["pair_ids_exist_in_workload"] = bool(
        all(
            np.isin(
                pair_ids,
                work[v]["pair_id"].values
            ).all()
            for v in ["A", "B"]
        )
    )

    # --------------------------------------------------
    # 3. Distances sorted
    # --------------------------------------------------

    sorted_ok = True

    for v in ["A", "B"]:
        sorted_ok &= bool(
            (
                np.diff(
                    gt[v]["dists"],
                    axis=1
                ) >= -1e-5
            ).all()
        )

    ok["distances_sorted"] = sorted_ok

    # --------------------------------------------------
    # 4. d10 matches 10th stored distance
    # --------------------------------------------------

    d10_ok = True

    for v in ["A", "B"]:
        d10_ok &= bool(
            np.allclose(
                gt[v]["d10"],
                gt[v]["dists"][:, 9],
                rtol=1e-6,
                atol=1e-4
            )
        )

    ok["d10_matches_tenth_distance"] = d10_ok

    # --------------------------------------------------
    # 5. No workload filter has fewer than 10 vectors
    # --------------------------------------------------

    min_pass = {
        v: int(work[v]["n_pass"].min())
        for v in ["A", "B"]
    }

    values["min_n_pass"] = min_pass

    ok["at_least_10_passing_vectors"] = bool(
        min(min_pass.values()) >= TOPK
    )

    # --------------------------------------------------
    # 6. n_pass is within 0.5% of target
    # --------------------------------------------------

    size_ok = True
    max_err = {}

    for v in ["A", "B"]:
        w = work[v]

        target = (
            w["s_target"].values * len(attrs[v])
        )

        rel = (
            np.abs(
                w["n_pass"].values - target
            )
            / target
        )

        max_err[v] = float(rel.max())

        size_ok &= bool(
            (rel <= 0.005 + 1e-12).all()
        )

    values["max_relative_size_error"] = max_err

    ok["sizes_within_0.5_percent"] = size_ok

    # --------------------------------------------------
    # 7. Every stored GT ID satisfies its filter
    # --------------------------------------------------

    filter_ok = True

    for v in ["A", "B"]:
        rows = work[v].iloc[pair_ids]

        ids = gt[v]["ids"]

        av = attrs[v][ids]

        l = rows["l"].to_numpy()[:, None]
        u = rows["u"].to_numpy()[:, None]

        filter_ok &= bool(
            ((av >= l) & (av <= u)).all()
        )

    ok["all_gt_ids_pass_filter"] = filter_ok

    # --------------------------------------------------
    # Load vectors for independent distance checks
    # --------------------------------------------------

    print("Loading base/query vectors for sampled exact checks...")

    X = read_fvecs(args.base)
    Q = read_fvecs(args.query)

    XN = np.einsum(
        "ij,ij->i",
        X,
        X
    ).astype(np.float32)

    rng = np.random.default_rng(args.seed)

    sample_n = min(
        args.sample,
        expected_rows
    )

    sample_pos = rng.choice(
        expected_rows,
        sample_n,
        replace=False
    )

    # --------------------------------------------------
    # 8. Stored distances equal recomputed L2
    # --------------------------------------------------

    dist_ok = True

    # --------------------------------------------------
    # 9. Independent brute-force d10 agrees
    # --------------------------------------------------

    exact_ok = True
    max_d10_diff = 0.0

    for v in ["A", "B"]:

        rows = work[v].iloc[
            pair_ids[sample_pos]
        ]

        ids_saved = gt[v]["ids"][sample_pos]
        d_saved = gt[v]["dists"][sample_pos]

        # Group sampled filters by query so 1M distances
        # are computed once and reused for its filters.
        groups = {}

        for j, (_, r) in enumerate(rows.iterrows()):
            qid = int(r.base_qid)

            groups.setdefault(
                qid,
                []
            ).append((j, r))

        for qid, items in groups.items():

            q = Q[qid]

            dist = (
                XN
                - 2.0 * (X @ q)
                + np.dot(q, q)
            )

            dist = np.maximum(
                dist,
                0
            )

            for j, r in items:

                # Recompute distances of the stored IDs.
                ids = ids_saved[j]

                recomputed = dist[ids]

                if not np.allclose(
                    recomputed,
                    d_saved[j],
                    rtol=1e-5,
                    atol=1e-2
                ):
                    dist_ok = False

                # Independent filtered brute force.
                valid = np.flatnonzero(
                    (attrs[v] >= int(r.l))
                    &
                    (attrs[v] <= int(r.u))
                )

                dv = dist[valid]

                if len(valid) < TOPK:
                    exact_ok = False
                    continue

                p10 = np.argpartition(
                    dv,
                    TOPK - 1
                )[:TOPK]

                independent_d10 = float(
                    np.max(dv[p10])
                )

                stored_d10 = float(
                    gt[v]["d10"][sample_pos[j]]
                )

                diff = abs(
                    independent_d10
                    - stored_d10
                )

                max_d10_diff = max(
                    max_d10_diff,
                    diff
                )

                # Compare d10 rather than IDs because ties
                # may have different but equally correct IDs.
                if not np.isclose(
                    independent_d10,
                    stored_d10,
                    rtol=1e-5,
                    atol=1e-2
                ):
                    exact_ok = False

    ok["stored_distances_recompute_correctly"] = dist_ok
    ok["sampled_bruteforce_d10_matches"] = exact_ok

    values["sampled_pairs_per_variant"] = int(sample_n)
    values["max_sampled_d10_difference"] = float(
        max_d10_diff
    )

    # --------------------------------------------------
    # 10. FANNBench JSON exports match our arrays
    # --------------------------------------------------

    fb_ok = True

    nq_selected = expected_rows // PER_Q

    for v in ["A", "B"]:

        ids3 = gt[v]["ids"].reshape(
            nq_selected,
            PER_Q,
            TOPK
        )

        for si, s in enumerate(SELS):

            expected = ids3[
                :,
                si * 3:(si + 1) * 3,
                :
            ].reshape(-1)

            path = (
                f"{D}/"
                f"fannbench_gt_{v}_s{pct(s)}.json"
            )

            with open(path) as f:
                saved = np.asarray(
                    json.load(f),
                    dtype=np.int32
                )

            if not np.array_equal(
                expected,
                saved
            ):
                fb_ok = False

    ok["fannbench_json_matches_gt"] = fb_ok

    # --------------------------------------------------
    # Save report
    # --------------------------------------------------

    report = {
        "tag": args.tag,
        "b_name": b_name,
        "checks": ok,
        "all_passed": bool(
            all(ok.values())
        ),
        "values": values,
    }

    out_path = (
        f"{args.out}/"
        f"checks_{args.tag}.json"
    )

    with open(out_path, "w") as f:
        json.dump(
            report,
            f,
            indent=2
        )

    print()
    print("=" * 70)
    print("PHASE 4 GROUND-TRUTH CHECKS")
    print("=" * 70)

    for name, passed in ok.items():
        print(
            f"{'PASS' if passed else 'FAIL'}  {name}"
        )

    print()
    print(json.dumps(values, indent=2))

    print()
    print(
        "all checks passed:",
        report["all_passed"]
    )

    print(
        "report:",
        out_path
    )


if __name__ == "__main__":
    main()

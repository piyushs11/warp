import argparse
import hashlib
import json
import os
import time

import numpy as np


def read_vecs(path, dtype):
    a = np.fromfile(path, dtype=np.int32)
    d = int(a[0])
    return a.reshape(-1, d + 1)[:, 1:].view(dtype)


def md5(path):
    h = hashlib.md5()

    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)

    return h.hexdigest()


def write_json(path, arr):
    os.makedirs(os.path.dirname(path), exist_ok=True)

    with open(path, "w") as f:
        json.dump(arr.astype(int).tolist(), f, indent=4)


def pc1_scores(x, chunk=100_000):
    n, d = x.shape

    print("Computing mean...")
    mu = x.mean(axis=0, dtype=np.float64)

    print("Computing covariance matrix...")
    cov = np.zeros((d, d), dtype=np.float64)

    for s in range(0, n, chunk):
        end = min(s + chunk, n)

        c = x[s:end].astype(np.float64) - mu
        cov += c.T @ c

        print(f"  {end:,}/{n:,}")

    cov /= n

    print("Computing first principal component...")
    w, v = np.linalg.eigh(cov)

    v1 = v[:, -1]

    # Eigenvector direction can flip between equivalent solutions.
    # Fix the sign so repeated runs use the same ordering.
    if v1[np.argmax(np.abs(v1))] < 0:
        v1 = -v1

    score = np.empty(n, dtype=np.float64)

    print("Computing PC1 scores...")
    for s in range(0, n, chunk):
        end = min(s + chunk, n)

        score[s:end] = (
            x[s:end].astype(np.float64) - mu
        ) @ v1

    explained = float(w[-1] / w.sum())

    return score, explained


def kmeans_order(x, score, k, seed):
    from sklearn.cluster import MiniBatchKMeans

    rng = np.random.default_rng(seed)

    sample_n = min(len(x), 200_000)
    sample_idx = rng.choice(
        len(x),
        sample_n,
        replace=False
    )

    print(
        f"Fitting MiniBatchKMeans with "
        f"{k} clusters on {sample_n:,} vectors..."
    )

    km = MiniBatchKMeans(
        n_clusters=k,
        random_state=seed,
        batch_size=8192,
        n_init=3
    ).fit(x[sample_idx])

    labels = np.empty(len(x), dtype=np.int64)

    print("Assigning all vectors to clusters...")

    for s in range(0, len(x), 100_000):
        end = min(s + 100_000, len(x))

        labels[s:end] = km.predict(x[s:end])

        print(f"  {end:,}/{len(x):,}")

    # Order clusters by their average PC1 score.
    cluster_pc1 = np.array([
        score[labels == c].mean()
        if np.any(labels == c)
        else 0.0
        for c in range(k)
    ])

    cluster_rank = np.empty(k, dtype=np.int64)

    cluster_rank[
        np.argsort(cluster_pc1, kind="stable")
    ] = np.arange(k)

    # Cluster first, then PC1 inside each cluster.
    return np.lexsort(
        (score, cluster_rank[labels])
    )


def main():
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
        "--gt",
        default="data/raw/sift/sift_groundtruth.ivecs"
    )

    p.add_argument(
        "--attr-a-json",
        default=(
            "data/raw/sift/label/"
            "sel_1_100000_random/"
            "attr_sel_1_100000_random.json"
        )
    )

    p.add_argument(
        "--out",
        default="data/attributes"
    )

    p.add_argument(
        "--fannbench-label-root",
        default="data/raw/sift/label"
    )

    p.add_argument(
        "--range",
        type=int,
        default=100_000
    )

    p.add_argument(
        "--method",
        choices=["pca", "kmeans"],
        default="pca"
    )

    p.add_argument(
        "--clusters",
        type=int,
        default=1000
    )

    p.add_argument(
        "--noise",
        type=int,
        default=500
    )

    p.add_argument(
        "--seed",
        type=int,
        default=2026
    )

    p.add_argument(
        "--verify-nn",
        type=int,
        default=200,
        help="number of queries whose 1-NN is checked exactly"
    )

    args = p.parse_args()

    t0 = time.time()

    R = args.range
    rng = np.random.default_rng(args.seed)

    print("Reading SIFT base vectors...")
    x = read_vecs(args.base, np.float32)

    print("Reading SIFT ground truth...")
    gt = read_vecs(args.gt, np.int32)

    n = len(x)

    print(f"base {x.shape}")
    print(f"ground truth {gt.shape}")

    # The first column in the SIFT ground-truth file
    # is the exact nearest database vector for each query.
    nn1 = gt[:, 0].astype(np.int64)

    if args.verify_nn > 0:
        print(
            f"Checking exact 1-NN for "
            f"{args.verify_nn} sample queries..."
        )

        q = read_vecs(args.query, np.float32)

        idx = rng.choice(
            len(q),
            min(args.verify_nn, len(q)),
            replace=False
        )

        x64 = x.astype(np.float64)
        xn = (x64 ** 2).sum(axis=1)

        bad = 0

        for i in idx:
            qi = q[i].astype(np.float64)

            # ||x-q||^2 = ||x||^2 - 2x.q + ||q||^2
            # q norm is constant for argmin, so it can be omitted.
            d = xn - 2.0 * (x64 @ qi)

            best = d.min()
            gt_distance = d[nn1[i]]

            tolerance = 1e-6 * max(
                1.0,
                abs(best)
            )

            if gt_distance > best + tolerance:
                bad += 1

        print(
            f"1-NN check: "
            f"{len(idx) - bad}/{len(idx)} "
            f"queries match ground truth"
        )

        del x64

        if bad:
            raise SystemExit(
                "Ground-truth 1-NN disagrees "
                "with brute force. Check --gt."
            )

    print("Loading Attribute A...")

    with open(args.attr_a_json) as f:
        a = np.asarray(
            json.load(f),
            dtype=np.int32
        )

    assert len(a) == n, (
        f"Attribute A has {len(a)} values, "
        f"but base has {n}"
    )

    assert a.min() >= 0 and a.max() < R, (
        "Attribute A is outside the expected range"
    )

    print(
        "Attribute A:",
        "length =", len(a),
        "min =", a.min(),
        "max =", a.max()
    )

    print("Computing PC1...")

    score, ev1 = pc1_scores(x)

    print(
        f"PC1 explained variance: {ev1:.4f}"
    )

    if args.method == "pca":
        print("Ordering vectors directly by PC1...")

        order = np.argsort(
            score,
            kind="stable"
        )

    else:
        print(
            "Ordering vectors by cluster "
            "and then PC1..."
        )

        order = kmeans_order(
            x,
            score,
            args.clusters,
            args.seed
        )

    # rank[i] = position of vector i in the ordering
    rank = np.empty(
        n,
        dtype=np.int64
    )

    rank[order] = np.arange(n)

    # Map rank into the same [0, 100000) range as A.
    b = rank * R // n

    if args.noise > 0:
        print(
            f"Adding uniform noise "
            f"±{args.noise}..."
        )

        b = np.clip(
            b + rng.integers(
                -args.noise,
                args.noise + 1,
                n
            ),
            0,
            R - 1
        )

    b = b.astype(np.int32)

    if args.method == "pca":
        name = f"pca{args.noise}"
    else:
        name = (
            f"km{args.clusters}"
            f"{args.noise}"
        )

    print(
        "Attribute B:",
        "length =", len(b),
        "min =", b.min(),
        "max =", b.max()
    )

    os.makedirs(
        args.out,
        exist_ok=True
    )

    outputs = {
        "attr_A.npy":
            a,

        f"attr_B_{name}.npy":
            b,

        "query_attr_A.npy":
            a[nn1],

        f"query_attr_B_{name}.npy":
            b[nn1],

        "pc1_score.npy":
            score.astype(np.float32),

        "query_nn1.npy":
            nn1.astype(np.int32)
    }

    for filename, arr in outputs.items():
        np.save(
            os.path.join(
                args.out,
                filename
            ),
            arr
        )

    write_json(
        os.path.join(
            args.out,
            "attr_A.json"
        ),
        a
    )

    write_json(
        os.path.join(
            args.out,
            f"attr_B_{name}.json"
        ),
        b
    )

    # Also place B where the FANNBench runners
    # can find it later.
    fb_dir = os.path.join(
        args.fannbench_label_root,
        f"sel_1_{R}_{name}"
    )

    fb_file = os.path.join(
        fb_dir,
        f"attr_sel_1_{R}_{name}.json"
    )

    write_json(
        fb_file,
        b
    )

    manifest = {
        "created":
            time.strftime(
                "%Y-%m-%d %H:%M:%S"
            ),

        "variant_B_name":
            name,

        "params": {
            "range":
                args.range,

            "method":
                args.method,

            "clusters":
                args.clusters,

            "noise":
                args.noise,

            "seed":
                args.seed
        },

        "n_base":
            int(n),

        "n_query":
            int(len(gt)),

        "pc1_explained_variance":
            round(ev1, 4),

        "inputs_md5": {
            "base":
                md5(args.base),

            "gt":
                md5(args.gt),

            "attr_A_json":
                md5(args.attr_a_json)
        },

        "fannbench_B_file":
            fb_file,

        "seconds":
            round(
                time.time() - t0,
                1
            )
    }

    manifest_path = os.path.join(
        args.out,
        f"manifest_{name}.json"
    )

    with open(
        manifest_path,
        "w"
    ) as f:
        json.dump(
            manifest,
            f,
            indent=2
        )

    print()
    print("Done.")
    print(
        json.dumps(
            {
                "variant_B_name":
                    name,

                "pc1_explained_variance":
                    round(ev1, 4),

                "fannbench_B_file":
                    fb_file,

                "seconds":
                    round(
                        time.time() - t0,
                        1
                    )
            },
            indent=2
        )
    )


if __name__ == "__main__":
    main()

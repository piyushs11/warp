"""Phase 3: build the query-filter workload.

Every base query gets 18 range filters per attribute variant:
6 selectivities x 3 difficulty levels (easy, neutral, hard). At a given
selectivity all filters admit (almost exactly) the same number of vectors;
only the window's position relative to the query's own value changes.

Outputs, in data/queries/<tag>/:
  pairs.parquet
  pairs_query.fvecs
  qrange_<A|B>_s<pct>.json
  splits.csv
  manifest.json

Run from the project root:
  python scripts/generate_queries.py --n-base 500 --tag dev
  python scripts/generate_queries.py --tag full
"""

import argparse
import hashlib
import json
import os
import time

import numpy as np
import pandas as pd


SELS = [0.001, 0.01, 0.05, 0.10, 0.25, 0.50]

FB_CODE = {
    0.001: 20,
    0.01: 19,
    0.05: 15,
    0.10: 10,
    0.25: 25,
    0.50: 6,
}

LEVELS = ["easy", "neutral", "hard"]
SPLITS = ["train", "val", "test"]


def read_vecs(path, dtype):
    a = np.fromfile(path, dtype=np.int32)
    d = int(a[0])
    return a.reshape(-1, d + 1)[:, 1:].view(dtype)


def write_fvecs(path, x):
    x = np.ascontiguousarray(x, dtype=np.float32)

    out = np.empty(
        (len(x), x.shape[1] + 1),
        dtype=np.int32
    )

    out[:, 0] = x.shape[1]
    out[:, 1:] = x.view(np.int32)

    out.tofile(path)


def md5(path):
    h = hashlib.md5()

    with open(path, "rb") as f:
        for chunk in iter(
            lambda: f.read(1 << 20),
            b""
        ):
            h.update(chunk)

    return h.hexdigest()


def pct(s):
    return f"{100 * s:g}"


def windows(a, qa, level, n, gap, rng, R):
    """
    Return inclusive ranges [l, u] containing
    as close to n database vectors as possible.
    """

    N = len(a)

    # Number of vectors having each attribute value.
    cnt = np.bincount(
        a,
        minlength=R
    )

    # C[v] = number of vectors whose attribute is < v.
    C = np.concatenate(
        [[0], np.cumsum(cnt)]
    )

    srt = np.sort(a)

    m = len(qa)

    # Largest possible starting rank.
    hi = N - n

    # --------------------------------------------------
    # Easy
    # --------------------------------------------------
    # Put the filter around the query's own attribute.
    if level == "easy":

        i = np.clip(
            C[qa]
            + cnt[qa] // 2
            - n // 2,
            0,
            hi
        )

    # --------------------------------------------------
    # Neutral
    # --------------------------------------------------
    # Pick a random range independent of query value.
    elif level == "neutral":

        i = rng.integers(
            0,
            hi + 1,
            m
        )

    # --------------------------------------------------
    # Hard
    # --------------------------------------------------
    # Put range far from query attribute when possible.
    else:

        i = np.empty(
            m,
            dtype=np.int64
        )

        low_side = qa < R // 2

        # Query in lower half:
        # range should begin >= query + gap.
        lo_start = C[
            np.minimum(
                qa + gap,
                R
            )
        ]

        # Query in upper half:
        # range should finish <= query - gap.
        hi_end = C[
            np.clip(
                qa - gap + 1,
                0,
                R
            )
        ]

        for j in range(m):

            if low_side[j]:

                if lo_start[j] <= hi:
                    i[j] = rng.integers(
                        lo_start[j],
                        hi + 1
                    )
                else:
                    i[j] = hi

            else:

                last = hi_end[j] - n

                if last >= 0:
                    i[j] = rng.integers(
                        0,
                        last + 1
                    )
                else:
                    i[j] = 0

    # Lower bound of each range.
    l = srt[i]

    # Desired cumulative count.
    target = C[l] + n

    # Find candidate upper bound.
    k = np.clip(
        np.searchsorted(
            C,
            target
        ),
        l + 1,
        R
    )

    k_lo = np.clip(
        k - 1,
        l + 1,
        R
    )

    # Pick whichever boundary gets closer
    # to the requested number of vectors.
    take_lo = (
        np.abs(C[k_lo] - target)
        <
        np.abs(C[k] - target)
    )

    u = np.where(
        take_lo,
        k_lo,
        k
    ) - 1

    # Actual number of passing vectors.
    n_pass = (
        C[u + 1]
        - C[l]
    )

    # Distance between query attribute and range.
    # 0 means query attribute lies inside the range.
    gap_q = np.where(
        qa < l,
        l - qa,
        np.where(
            qa > u,
            qa - u,
            0
        )
    )

    return (
        l.astype(np.int32),
        u.astype(np.int32),
        n_pass.astype(np.int64),
        gap_q.astype(np.int32),
    )


def main():

    p = argparse.ArgumentParser()

    p.add_argument(
        "--query",
        default="data/raw/sift/sift_query.fvecs"
    )

    p.add_argument(
        "--gt",
        default="data/raw/sift/sift_groundtruth.ivecs"
    )

    p.add_argument(
        "--attr-dir",
        default="data/attributes"
    )

    p.add_argument(
        "--main-b",
        default="results/phase2/MAIN_B.txt"
    )

    p.add_argument(
        "--out-root",
        default="data/queries"
    )

    p.add_argument(
        "--tag",
        default="full"
    )

    p.add_argument(
        "--n-base",
        type=int,
        default=0,
        help="0 = all queries"
    )

    p.add_argument(
        "--range",
        type=int,
        default=100_000
    )

    p.add_argument(
        "--hard-gap",
        type=int,
        default=25_000
    )

    p.add_argument(
        "--k",
        type=int,
        default=32
    )

    p.add_argument(
        "--seed",
        type=int,
        default=2026
    )

    args = p.parse_args()

    t0 = time.time()
    R = args.range

    # Read final B chosen in Phase 2.
    with open(args.main_b) as f:
        b_name = f.read().strip()

    print(
        "Using Phase 2 Attribute B:",
        b_name
    )

    out = os.path.join(
        args.out_root,
        args.tag
    )

    os.makedirs(
        out,
        exist_ok=True
    )

    # --------------------------------------------------
    # Load queries and ground truth
    # --------------------------------------------------

    q = read_vecs(
        args.query,
        np.float32
    )

    # Neighbors 2-33.
    # Neighbor #1 is skipped because its attribute
    # was used to define the query attribute.
    nn = read_vecs(
        args.gt,
        np.int32
    )[:, 1:args.k + 1]

    # --------------------------------------------------
    # Load Attribute A and final Attribute B
    # --------------------------------------------------

    variants = {
        "A": (
            np.load(
                f"{args.attr_dir}/attr_A.npy"
            ),
            np.load(
                f"{args.attr_dir}/query_attr_A.npy"
            ),
        ),

        "B": (
            np.load(
                f"{args.attr_dir}/attr_B_{b_name}.npy"
            ),
            np.load(
                f"{args.attr_dir}/query_attr_B_{b_name}.npy"
            ),
        ),
    }

    N = len(
        variants["A"][0]
    )

    print(
        "Database vectors:",
        N
    )

    print(
        "Available queries:",
        len(q)
    )

    # --------------------------------------------------
    # Select base queries
    # --------------------------------------------------

    rng = np.random.default_rng(
        args.seed
    )

    n_base = (
        args.n_base
        or len(q)
    )

    base = np.sort(
        rng.permutation(
            len(q)
        )[:n_base]
    )

    # --------------------------------------------------
    # Train / val / test split
    # 60 / 20 / 20
    # --------------------------------------------------

    shuffled = rng.permutation(
        base
    )

    n_tr = round(
        0.6 * n_base
    )

    n_va = round(
        0.2 * n_base
    )

    parts = np.split(
        shuffled,
        [
            n_tr,
            n_tr + n_va
        ]
    )

    split_of = {}

    for split_name, part in zip(
        SPLITS,
        parts
    ):
        for b in part:
            split_of[int(b)] = split_name

    pd.DataFrame({
        "base_qid": base,
        "split": [
            split_of[int(b)]
            for b in base
        ],
    }).to_csv(
        f"{out}/splits.csv",
        index=False
    )

    # --------------------------------------------------
    # Shared row ordering
    # --------------------------------------------------

    row_data = []

    for split_name in SPLITS:

        ids = sorted(
            k
            for k, v
            in split_of.items()
            if v == split_name
        )

        for b in ids:

            for level in LEVELS:

                row_data.append(
                    (
                        b,
                        split_name,
                        level
                    )
                )

    rows = pd.DataFrame(
        row_data,
        columns=[
            "base_qid",
            "split",
            "level"
        ]
    )

    rows["row"] = np.arange(
        len(rows)
    )

    # Save query vectors in the exact same row order
    # used by every range file.
    write_fvecs(
        f"{out}/pairs_query.fvecs",
        q[
            rows.base_qid.values
        ]
    )

    frames = []

    # --------------------------------------------------
    # Generate filters for A and B
    # --------------------------------------------------

    for v_idx, (
        variant_name,
        (
            a,
            qa_all
        )
    ) in enumerate(
        variants.items()
    ):

        print(
            "Generating variant:",
            variant_name
        )

        for s_idx, s in enumerate(
            SELS
        ):

            n = int(
                round(
                    s * N
                )
            )

            print(
                f"  selectivity {100*s:g}% "
                f"target={n}"
            )

            g = rows.copy()

            g["l"] = 0
            g["u"] = 0
            g["n_pass"] = 0
            g["gap_to_query"] = 0

            for lv_idx, level in enumerate(
                LEVELS
            ):

                sel = (
                    g.level == level
                ).values

                qa = qa_all[
                    g.base_qid.values[
                        sel
                    ]
                ]

                # Separate deterministic RNG stream
                # for every variant/selectivity/level.
                lrng = np.random.default_rng(
                    [
                        args.seed,
                        v_idx,
                        s_idx,
                        lv_idx
                    ]
                )

                (
                    l,
                    u,
                    n_pass,
                    gap
                ) = windows(
                    a,
                    qa,
                    level,
                    n,
                    args.hard_gap,
                    lrng,
                    R
                )

                g.loc[
                    sel,
                    "l"
                ] = l

                g.loc[
                    sel,
                    "u"
                ] = u

                g.loc[
                    sel,
                    "n_pass"
                ] = n_pass

                g.loc[
                    sel,
                    "gap_to_query"
                ] = gap

            # --------------------------------------------------
            # Oracle local rate
            # --------------------------------------------------
            # Only for later analysis.
            # Planner does not get this feature.

            av = a[
                nn[
                    g.base_qid.values
                ]
            ]

            g[
                "local_rate_oracle"
            ] = (
                (
                    av
                    >=
                    g.l.values[:, None]
                )
                &
                (
                    av
                    <=
                    g.u.values[:, None]
                )
            ).mean(
                axis=1
            )

            g[
                "attr_variant"
            ] = variant_name

            g[
                "b_name"
            ] = (
                b_name
                if variant_name == "B"
                else "random"
            )

            g[
                "s_target"
            ] = s

            g[
                "fb_code"
            ] = FB_CODE[s]

            g[
                "n_target"
            ] = n

            g[
                "sigma_g_exact"
            ] = (
                g.n_pass
                / N
            )

            g[
                "query_attr"
            ] = qa_all[
                g.base_qid.values
            ]

            g[
                "group"
            ] = (
                f"{variant_name}_s{pct(s)}"
            )

            g[
                "pair_id"
            ] = (
                (
                    v_idx
                    * len(SELS)
                    + s_idx
                )
                * len(rows)
                + g.row
            )

            frames.append(
                g
            )

            # FANNBench range format:
            # [l0, u0, l1, u1, ...]
            with open(
                f"{out}/qrange_{variant_name}_s{pct(s)}.json",
                "w"
            ) as f:

                json.dump(
                    np.column_stack(
                        [
                            g.l,
                            g.u
                        ]
                    )
                    .reshape(-1)
                    .astype(int)
                    .tolist(),
                    f,
                    indent=4
                )

    # --------------------------------------------------
    # Combine everything
    # --------------------------------------------------

    pairs = pd.concat(
        frames,
        ignore_index=True
    )

    cols = [
        "pair_id",
        "group",
        "row",
        "base_qid",
        "split",
        "attr_variant",
        "b_name",
        "s_target",
        "fb_code",
        "level",
        "l",
        "u",
        "n_target",
        "n_pass",
        "sigma_g_exact",
        "query_attr",
        "gap_to_query",
        "local_rate_oracle",
    ]

    pairs = (
        pairs[cols]
        .sort_values(
            "pair_id"
        )
        .reset_index(
            drop=True
        )
    )

    pairs.to_parquet(
        f"{out}/pairs.parquet",
        index=False
    )

    # --------------------------------------------------
    # Manifest
    # --------------------------------------------------

    manifest = {
        "created":
            time.strftime(
                "%Y-%m-%d %H:%M:%S"
            ),

        "tag":
            args.tag,

        "b_name":
            b_name,

        "params": {
            k: getattr(
                args,
                k
            )
            for k in (
                "n_base",
                "range",
                "hard_gap",
                "k",
                "seed",
            )
        },

        "n_base_queries":
            int(n_base),

        "rows_per_group":
            int(len(rows)),

        "n_pairs":
            int(len(pairs)),

        "split_sizes": {
            s: int(
                sum(
                    1
                    for v
                    in split_of.values()
                    if v == s
                )
            )
            for s in SPLITS
        },

        "selectivities":
            SELS,

        "fb_codes": {
            pct(s): c
            for s, c
            in FB_CODE.items()
        },

        "outputs_md5": {
            fn: md5(
                f"{out}/{fn}"
            )
            for fn
            in sorted(
                os.listdir(out)
            )
            if fn != "manifest.json"
        },

        "seconds":
            round(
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

    print(
        json.dumps(
            {
                k: manifest[k]
                for k in (
                    "tag",
                    "b_name",
                    "n_base_queries",
                    "rows_per_group",
                    "n_pairs",
                    "split_sizes",
                    "seconds",
                )
            },
            indent=2
        )
    )


if __name__ == "__main__":
    main()

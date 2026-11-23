import argparse
import json
import os
import sys
import time

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from p5common import (
    b_name_default,
    load_attr,
    load_workload,
    pct,
    read_vecs,
    write_bin,
    write_fvecs,
)

LEVELS = ["easy", "neutral", "hard"]


def exact_topk(base, a, q, l, u, k):
    idx = np.flatnonzero((a >= l) & (a <= u))

    diff = base[idx].astype(np.float64) - q.astype(np.float64)
    dist = np.einsum("ij,ij->i", diff, diff)

    m = min(k, len(idx))

    part = (
        np.argpartition(dist, m - 1)[:m]
        if len(idx) > m
        else np.arange(len(idx))
    )

    order = part[np.lexsort((idx[part], dist[part]))]

    ids = np.full(k, -1, dtype=np.int64)
    dd = np.full(k, np.inf)

    ids[:m], dd[:m] = idx[order], dist[order]

    return ids, dd, len(idx)


def pick_rows(sub, n, rng):
    if n <= 0 or n >= len(sub):
        return sub

    per = [
        n // 3 + (1 if i < n % 3 else 0)
        for i in range(3)
    ]

    parts = []

    for lv, m in zip(LEVELS, per):
        s = sub[sub.level == lv]

        parts.append(
            s.iloc[
                rng.choice(
                    len(s),
                    min(m, len(s)),
                    replace=False,
                )
            ]
        )

    return pd.concat(parts)


def main():
    p = argparse.ArgumentParser()

    p.add_argument("--proj", default=".")
    p.add_argument("--name", default="val50")
    p.add_argument("--split", default="val")
    p.add_argument("--variants", default="A,B")
    p.add_argument("--sels", default="0.01,0.10")
    p.add_argument("--n-per-group", type=int, default=50)
    p.add_argument("--k", type=int, default=10)
    p.add_argument("--seed", type=int, default=5)

    p.add_argument(
        "--base",
        default="data/raw/sift/sift_base.fvecs",
    )

    p.add_argument(
        "--query",
        default="data/raw/sift/sift_query.fvecs",
    )

    p.add_argument(
        "--attr-dir",
        default="data/attributes",
    )

    p.add_argument("--b-name", default=None)

    p.add_argument(
        "--out-root",
        default="data/backends/sets",
    )

    p.add_argument("--l-col", default=None)
    p.add_argument("--u-col", default=None)

    args = p.parse_args()

    t0 = time.time()

    b_name = args.b_name or b_name_default(args.proj)

    wl, src, _ = load_workload(
        args.proj,
        args.l_col,
        args.u_col,
    )

    base = read_vecs(args.base)
    qv = read_vecs(args.query)

    rng = np.random.default_rng(args.seed)

    out_root = os.path.join(
        args.out_root,
        args.name,
    )

    summary = {}

    for v in args.variants.split(","):
        a = load_attr(
            args.attr_dir,
            v,
            b_name,
        )

        for s in [
            round(float(x), 6)
            for x in args.sels.split(",")
        ]:
            sub = wl[
                (wl.variant == v)
                & (wl.split == args.split)
                & (np.isclose(wl.s_target, s))
            ]

            if len(sub) == 0:
                sys.exit(
                    f"ERROR: no pairs for variant {v}, "
                    f"selectivity {s}, split {args.split}"
                )

            sel = (
                pick_rows(
                    sub,
                    args.n_per_group,
                    rng,
                )
                .sort_values(["base_qid", "level"])
                .reset_index(drop=True)
            )

            grp = f"{v}_s{pct(s)}"

            D = os.path.join(
                out_root,
                grp,
            )

            os.makedirs(
                D,
                exist_ok=True,
            )

            ids = np.empty(
                (len(sel), args.k),
                dtype=np.int64,
            )

            kth = np.empty(len(sel))

            npass = np.empty(
                len(sel),
                dtype=np.int64,
            )

            for r, row in enumerate(sel.itertuples()):
                ids[r], dd, npass[r] = exact_topk(
                    base,
                    a,
                    qv[row.base_qid],
                    row.l,
                    row.u,
                    args.k,
                )

                kth[r] = dd[args.k - 1]

            if (ids < 0).any():
                print(
                    f"warning: {grp} has filters "
                    f"with fewer than {args.k} passing vectors"
                )

            q = qv[sel.base_qid.values]

            write_fvecs(
                f"{D}/queries.fvecs",
                q,
            )

            write_bin(
                f"{D}/queries.bin",
                q,
            )

            rg = np.column_stack(
                [
                    sel.l.values,
                    sel.u.values,
                ]
            ).astype(np.int32)

            with open(
                f"{D}/qrange.json",
                "w",
            ) as f:
                json.dump(
                    rg.reshape(-1).tolist(),
                    f,
                )

            rg.tofile(
                f"{D}/qrange.bin"
            )

            with open(
                f"{D}/gt.json",
                "w",
            ) as f:
                json.dump(
                    ids.reshape(-1).tolist(),
                    f,
                )

            with open(
                f"{D}/gt.bin",
                "wb",
            ) as f:
                np.array(
                    [len(sel), args.k],
                    dtype=np.int32,
                ).tofile(f)

                ids.astype(
                    np.int32
                ).tofile(f)

            tab = sel[
                [
                    "variant",
                    "pair_id",
                    "gid",
                    "base_qid",
                    "split",
                    "level",
                    "s_target",
                    "l",
                    "u",
                ]
            ].copy()

            tab.insert(
                0,
                "row",
                np.arange(len(sel)),
            )

            tab["group"] = grp
            tab["n_pass_exact"] = npass
            tab["gt_kth_dist"] = kth

            for j in range(args.k):
                tab[f"gt{j + 1}"] = ids[:, j]

            tab.to_csv(
                f"{D}/pairs.csv",
                index=False,
            )

            summary[grp] = {
                "pairs": int(len(sel)),
                "levels": sel.level.value_counts().to_dict(),
                "n_pass_min": int(npass.min()),
                "n_pass_max": int(npass.max()),
            }

            print(
                f"{grp}: {len(sel)} pairs, "
                f"levels {summary[grp]['levels']}, "
                f"n_pass {npass.min()}..{npass.max()}"
            )

    meta = {
        "name": args.name,
        "created": time.strftime("%Y-%m-%d %H:%M:%S"),
        "workload_source": src,
        "b_name": b_name,
        "split": args.split,
        "k": args.k,
        "seed": args.seed,
        "groups": summary,
        "seconds": round(
            time.time() - t0,
            1,
        ),
    }

    with open(
        os.path.join(
            out_root,
            "set.json",
        ),
        "w",
    ) as f:
        json.dump(
            meta,
            f,
            indent=2,
        )

    print(
        f"done in {meta['seconds']} s -> "
        f"{out_root}/"
    )


if __name__ == "__main__":
    main()

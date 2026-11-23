"""Phase 5, Step 3: write the input files the three backends read.

Writes, in data/backends/inputs/:
  base.bin           base vectors in .bin format (int32 n, int32 d, float32 data), for iRangeGraph
  attr_A.json        attribute A, flat JSON list [v0, v1, ...], for HNSW and ACORN
  attr_B.json        attribute B (the main variant), same format
  attr_A.bin         attribute A as N raw int32, for iRangeGraph
  attr_B.bin         attribute B, same format
  inputs.json        what was written, with sizes and MD5 sums

It also checks that the Phase 3 workload and these attributes agree: for
random pairs it recounts how many vectors fall in [l, u] and compares with the
workload's stored n_pass (or with s_target x N when n_pass is not stored).

Run from the project root:
  python scripts/phase5/prepare_backend_inputs.py
"""
import argparse
import hashlib
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from p5common import (
    VARIANTS,
    b_name_default,
    load_attr,
    load_workload,
    read_vecs,
    write_bin,
)


def md5(path):
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    p = argparse.ArgumentParser()

    p.add_argument("--proj", default=".")
    p.add_argument("--base", default="data/raw/sift/sift_base.fvecs")
    p.add_argument("--attr-dir", default="data/attributes")
    p.add_argument(
        "--b-name",
        default=None,
        help="default: results/phase2/MAIN_B.txt",
    )
    p.add_argument("--out", default="data/backends/inputs")
    p.add_argument(
        "--check-pairs",
        type=int,
        default=300,
        help="pairs per variant recounted",
    )
    p.add_argument("--l-col", default=None)
    p.add_argument("--u-col", default=None)

    args = p.parse_args()

    t0 = time.time()
    os.makedirs(args.out, exist_ok=True)

    b_name = args.b_name or b_name_default(args.proj)
    print(f"main B variant: {b_name}")

    x = read_vecs(args.base)
    N, d = x.shape

    print(f"base vectors: {N} x {d}")

    write_bin(f"{args.out}/base.bin", x)
    del x

    attrs = {}

    for v in VARIANTS:
        a = load_attr(args.attr_dir, v, b_name)

        if len(a) != N:
            sys.exit(
                f"ERROR: attribute {v} has {len(a)} values, base has {N}"
            )

        if a.min() < 0 or a.max() >= 100_000:
            sys.exit(
                f"ERROR: attribute {v} outside [0, 100000): "
                f"min {a.min()}, max {a.max()}"
            )

        attrs[v] = a

        with open(f"{args.out}/attr_{v}.json", "w") as f:
            json.dump(a.tolist(), f)

        a.astype(np.int32).tofile(
            f"{args.out}/attr_{v}.bin"
        )

        print(
            f"attribute {v}: {len(np.unique(a))} distinct values, "
            "written as JSON and bin"
        )

    # Workload and attributes must agree, or every later number is wrong.
    wl, src, cols = load_workload(
        args.proj,
        args.l_col,
        args.u_col,
    )

    print(
        f"workload: {src}, {len(wl)} pairs, "
        f"range columns {cols}"
    )

    rng = np.random.default_rng(0)
    report = {}

    for v in VARIANTS:
        sub = wl[wl.variant == v]

        take = sub.iloc[
            rng.choice(
                len(sub),
                min(args.check_pairs, len(sub)),
                replace=False,
            )
        ]

        cnt = np.array([
            np.count_nonzero(
                (attrs[v] >= l) & (attrs[v] <= u)
            )
            for l, u in zip(take.l, take.u)
        ])

        if (take.n_pass >= 0).all():
            bad = int(
                (cnt != take.n_pass.values).sum()
            )

            report[v] = {
                "checked": len(take),
                "n_pass_mismatches": bad,
            }

            ok = bad == 0

        else:
            err = (
                np.abs(
                    cnt / N - take.s_target.values
                )
                / take.s_target.values
            )

            report[v] = {
                "checked": len(take),
                "max_rel_size_error":
                    round(float(err.max()), 4),
            }

            ok = err.max() < 0.02

        print(
            f"workload vs attribute {v}: "
            f"{report[v]}  -> "
            f"{'OK' if ok else 'MISMATCH'}"
        )

        if not ok:
            sys.exit(
                f"ERROR: workload ranges do not match "
                f"attribute {v} "
                f"({b_name if v == 'B' else 'A'}). "
                "The workload was built from different "
                "attribute values: fix --b-name / --attr-dir."
            )

    files = sorted(os.listdir(args.out))

    info = {
        "created": time.strftime("%Y-%m-%d %H:%M:%S"),
        "N": int(N),
        "dim": int(d),
        "b_name": b_name,
        "workload_source": src,
        "workload_check": report,
        "files": {
            fn: {
                "bytes": os.path.getsize(
                    f"{args.out}/{fn}"
                ),
                "md5": md5(
                    f"{args.out}/{fn}"
                ),
            }
            for fn in files
            if fn != "inputs.json"
        },
        "seconds": round(time.time() - t0, 1),
    }

    with open(
        f"{args.out}/inputs.json",
        "w",
    ) as f:
        json.dump(info, f, indent=2)

    print(
        f"done in {info['seconds']} s -> "
        f"{args.out}/"
    )


if __name__ == "__main__":
    main()

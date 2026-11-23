import argparse
import glob
import json
import os
import re
import sys

import numpy as np
import pandas as pd

sys.path.insert(
    0,
    os.path.dirname(
        os.path.abspath(__file__)
    )
)

from p5common import read_vecs


def evaluate_recall(
    pq_file,
    pairs,
    attr,
    base,
    queries,
    k=10,
):
    r = pd.read_csv(pq_file)

    if (
        len(r) != len(pairs)
        or not np.array_equal(
            r.query_index.values,
            np.arange(len(pairs)),
        )
    ):
        raise ValueError(
            f"{pq_file}: "
            f"{len(r)} lines for "
            f"{len(pairs)} queries"
        )

    ids = r[
        [
            f"id{j + 1}"
            for j in range(k)
        ]
    ].values.astype(np.int64)

    gt = pairs[
        [
            f"gt{j + 1}"
            for j in range(k)
        ]
    ].values.astype(np.int64)

    found = ids >= 0

    a = attr[
        np.where(
            found,
            ids,
            0,
        )
    ]

    passes = (
        found
        & (
            a
            >= pairs.l.values[:, None]
        )
        & (
            a
            <= pairs.u.values[:, None]
        )
    )

    hits = np.array([
        len(
            np.intersect1d(
                ids[i][found[i]],
                gt[i][gt[i] >= 0],
            )
        )
        for i in range(len(ids))
    ])

    tie_hits = np.zeros(
        len(ids),
        dtype=int,
    )

    for i in range(len(ids)):
        good = ids[i][passes[i]]

        if len(good):
            diff = (
                base[good].astype(np.float64)
                - queries[i].astype(np.float64)
            )

            d = np.einsum(
                "ij,ij->i",
                diff,
                diff,
            )

            tie_hits[i] = int(
                (
                    d
                    <= pairs.gt_kth_dist.values[i]
                    * (1 + 1e-9)
                ).sum()
            )

    out = pairs[
        [
            "row",
            "group",
            "variant",
            "pair_id",
            "gid",
            "base_qid",
            "level",
            "s_target",
            "l",
            "u",
            "n_pass_exact",
        ]
    ].copy()

    out["latency_us"] = (
        r.latency_us.values
    )

    out["filter_setup_us"] = (
        r.filter_setup_us.values
    )

    out["ndis"] = (
        r.ndis.values
    )

    out["n_returned"] = (
        found.sum(axis=1)
    )

    out["n_fail_filter"] = (
        found & ~passes
    ).sum(axis=1)

    out["recall"] = (
        hits / k
    )

    out["recall_tie"] = (
        np.minimum(
            tie_hits,
            k,
        )
        / k
    )

    return out


def main():
    p = argparse.ArgumentParser()

    p.add_argument(
        "--set",
        default="val50",
    )

    p.add_argument(
        "--k",
        type=int,
        default=10,
    )

    p.add_argument(
        "--base",
        default="data/raw/sift/sift_base.fvecs",
    )

    p.add_argument(
        "--query",
        default="data/raw/sift/sift_query.fvecs",
    )

    p.add_argument(
        "--tol",
        type=float,
        default=0.002,
    )

    args = p.parse_args()

    set_dir = (
        f"data/backends/sets/{args.set}"
    )

    run_dir = (
        f"results/phase5/runs/{args.set}"
    )

    out_dir = (
        f"results/phase5/eval/{args.set}"
    )

    os.makedirs(
        out_dir,
        exist_ok=True,
    )

    base = read_vecs(
        args.base
    )

    qv = read_vecs(
        args.query
    )

    attrs = {
        v: np.fromfile(
            f"data/backends/inputs/attr_{v}.bin",
            dtype=np.int32,
        )
        for v in "AB"
    }

    prog = pd.read_csv(
        f"{run_dir}/program_recall.csv"
    )

    frames = []
    problems = []

    for D in sorted(
        glob.glob(
            f"{set_dir}/*_s*/"
        )
    ):
        grp = os.path.basename(
            D.rstrip("/")
        )

        pairs = pd.read_csv(
            f"{D}/pairs.csv"
        )

        for f in sorted(
            glob.glob(
                f"{run_dir}/{grp}/*.efs*.csv"
            )
        ):
            backend, ef = re.match(
                r"(\w+)\.efs(\d+)\.csv",
                os.path.basename(f),
            ).groups()

            try:
                e = evaluate_recall(
                    f,
                    pairs,
                    attrs[
                        pairs.variant.iloc[0]
                    ],
                    base,
                    qv[
                        pairs.base_qid.values
                    ],
                    args.k,
                )

            except ValueError as err:
                problems.append(
                    str(err)
                )

                continue

            e["backend"] = backend
            e["ef"] = int(ef)

            frames.append(e)

    if not frames:
        sys.exit(
            "ERROR: no per-query files found; "
            "run run_backends.py first"
        )

    pq = pd.concat(
        frames,
        ignore_index=True,
    )

    pq.to_csv(
        f"{out_dir}/per_query.csv",
        index=False,
    )

    s = (
        pq.groupby(
            [
                "group",
                "backend",
                "ef",
            ]
        )
        .agg(
            queries=(
                "row",
                "size",
            ),
            recall=(
                "recall",
                "mean",
            ),
            recall_tie=(
                "recall_tie",
                "mean",
            ),
            lat_p50_us=(
                "latency_us",
                "median",
            ),
            lat_p95_us=(
                "latency_us",
                lambda x:
                    np.percentile(
                        x,
                        95,
                    ),
            ),
            setup_mean_us=(
                "filter_setup_us",
                "mean",
            ),
            ndis_mean=(
                "ndis",
                "mean",
            ),
            ids_failing_filter=(
                "n_fail_filter",
                "sum",
            ),
            short_results=(
                "n_returned",
                lambda x:
                    int(
                        (
                            x < args.k
                        ).sum()
                    ),
            ),
        )
        .reset_index()
    )

    s = s.merge(
        prog[
            [
                "group",
                "backend",
                "ef",
                "program_recall",
            ]
        ],
        on=[
            "group",
            "backend",
            "ef",
        ],
        how="left",
    )

    s["recall_matches_program"] = (
        (
            s.recall
            - s.program_recall
        ).abs()
        <= args.tol
    )

    s.round(4).to_csv(
        f"{out_dir}/summary.csv",
        index=False,
    )

    expected = {
        (g, b, e)
        for g, b, e
        in prog[
            [
                "group",
                "backend",
                "ef",
            ]
        ].itertuples(
            index=False
        )
    }

    got = {
        (g, b, e)
        for g, b, e
        in s[
            [
                "group",
                "backend",
                "ef",
            ]
        ].itertuples(
            index=False
        )
    }

    ran = (
        s.groupby("group")
        .backend
        .apply(set)
    )

    checks = {
        "all_three_backends_ran":
            bool(
                ran.apply(
                    lambda x:
                        x
                        == {
                            "hnsw",
                            "acorn",
                            "irange",
                        }
                ).all()
            ),

        "every_run_has_one_line_per_query":
            (
                not problems
                and expected == got
            ),

        "all_returned_ids_pass_filter":
            int(
                s.ids_failing_filter.sum()
            )
            == 0,

        "recall_matches_program_output":
            bool(
                s.recall_matches_program.all()
            ),
    }

    by_level = pq.pivot_table(
        index=[
            "group",
            "backend",
            "ef",
        ],
        columns="level",
        values="recall",
        aggfunc="mean",
    )

    by_level.round(3).to_csv(
        f"{out_dir}/recall_by_level.csv"
    )

    report = {
        "set": args.set,
        "checks": checks,
        "all_passed":
            all(checks.values()),
        "problems": problems,
        "runs":
            len(s),
        "queries_evaluated":
            int(len(pq)),
    }

    with open(
        f"{out_dir}/exit_criterion.json",
        "w",
    ) as f:
        json.dump(
            report,
            f,
            indent=2,
        )

    pd.set_option(
        "display.width",
        160,
    )

    print(
        s[
            [
                "group",
                "backend",
                "ef",
                "queries",
                "recall",
                "recall_tie",
                "program_recall",
                "lat_p50_us",
                "setup_mean_us",
                "ids_failing_filter",
            ]
        ]
        .round(3)
        .to_string(
            index=False
        )
    )

    print()

    for k_, v_ in checks.items():
        print(
            f"{'PASS' if v_ else 'FAIL'}  "
            f"{k_}"
        )

    for msg in problems:
        print(
            "  problem:",
            msg,
        )

    print(
        f"\nexit criterion met: "
        f"{report['all_passed']}"
    )


if __name__ == "__main__":
    main()

"""Phase 3 checks for the query-filter workload.

Checks:
- 18 filters per base query per variant
- disjoint train/val/test splits
- unique pair IDs
- exact filter sizes
- exported query/range files
- easy / neutral / hard behavior

Outputs:
  results/phase3/checks_<tag>.json
  results/phase3/local_rate_by_level_<tag>.csv
  results/phase3/local_rate_by_level_<tag>.png

Run:
  python scripts/check_workload.py --tag dev
"""

import argparse
import json
import os

import numpy as np
import pandas as pd


def read_vecs(path, dtype):
    a = np.fromfile(
        path,
        dtype=np.int32
    )

    d = int(
        a[0]
    )

    return (
        a.reshape(
            -1,
            d + 1
        )[:, 1:]
        .view(dtype)
    )


def main():

    p = argparse.ArgumentParser()

    p.add_argument(
        "--tag",
        default="full"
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
        "--q-root",
        default="data/queries"
    )

    p.add_argument(
        "--out",
        default="results/phase3"
    )

    p.add_argument(
        "--hard-gap",
        type=int,
        default=25_000
    )

    p.add_argument(
        "--recount",
        type=int,
        default=500,
        help="pairs per variant recounted by brute force"
    )

    args = p.parse_args()

    D = os.path.join(
        args.q_root,
        args.tag
    )

    os.makedirs(
        args.out,
        exist_ok=True
    )

    # --------------------------------------------------
    # Load generated workload
    # --------------------------------------------------

    pairs = pd.read_parquet(
        f"{D}/pairs.parquet"
    )

    with open(
        f"{D}/manifest.json"
    ) as f:
        man = json.load(f)

    b_name = man[
        "b_name"
    ]

    print(
        "Checking workload:",
        args.tag
    )

    print(
        "Attribute B:",
        b_name
    )

    attrs = {
        "A":
            np.load(
                f"{args.attr_dir}/attr_A.npy"
            ),

        "B":
            np.load(
                f"{args.attr_dir}/attr_B_{b_name}.npy"
            ),
    }

    N = len(
        attrs["A"]
    )

    ok = {}
    res = {}

    # ==================================================
    # 1. STRUCTURE
    # ==================================================

    per_q = pairs.groupby(
        [
            "base_qid",
            "attr_variant"
        ]
    ).size()

    ok[
        "18_filters_per_query_and_variant"
    ] = bool(
        (
            per_q == 18
        ).all()
    )

    ok[
        "splits_disjoint"
    ] = bool(
        (
            pairs.groupby(
                "base_qid"
            ).split.nunique()
            == 1
        ).all()
    )

    ok[
        "pair_ids_unique"
    ] = bool(
        pairs.pair_id.is_unique
    )

    res[
        "n_pairs"
    ] = int(
        len(pairs)
    )

    res[
        "base_queries_per_split"
    ] = (
        pairs
        .drop_duplicates(
            "base_qid"
        )
        .split
        .value_counts()
        .to_dict()
    )

    # ==================================================
    # 2. EXACT FILTER SIZES
    # ==================================================

    rng = np.random.default_rng(
        0
    )

    bad = 0

    for variant, a in attrs.items():

        sub = pairs[
            pairs.attr_variant
            == variant
        ]

        sample_ids = rng.choice(
            len(sub),
            min(
                args.recount,
                len(sub)
            ),
            replace=False
        )

        sample = sub.iloc[
            sample_ids
        ]

        for _, r in sample.iterrows():

            actual = np.count_nonzero(
                (a >= r.l)
                &
                (a <= r.u)
            )

            if actual != r.n_pass:
                bad += 1

    ok[
        "n_pass_matches_recount"
    ] = (
        bad == 0
    )

    # Allow 0.5% count error or at least 10 vectors.
    tol = np.maximum(
        0.005
        * pairs.n_target,
        10
    )

    err = (
        pairs.n_pass
        - pairs.n_target
    ).abs()

    ok[
        "sizes_within_tolerance"
    ] = bool(
        (
            err <= tol
        ).all()
    )

    res[
        "max_size_error_pct_by_selectivity"
    ] = (
        (
            err
            / pairs.n_target
            * 100
        )
        .groupby(
            pairs.s_target
        )
        .max()
        .round(3)
        .rename(
            lambda s:
                f"{100 * s:g}%"
        )
        .to_dict()
    )

    # ==================================================
    # 3. EXPORTED FILES MATCH TABLE
    # ==================================================

    q = read_vecs(
        args.query,
        np.float32
    )

    pq = read_vecs(
        f"{D}/pairs_query.fvecs",
        np.float32
    )

    first_group = (
        pairs.group.iloc[0]
    )

    rows = (
        pairs[
            pairs.group
            == first_group
        ]
        .sort_values(
            "row"
        )
    )

    ok[
        "pairs_query_rows_match"
    ] = (
        len(pq)
        == len(rows)
        and bool(
            np.array_equal(
                pq,
                q[
                    rows.base_qid.values
                ]
            )
        )
    )

    files_ok = True

    for group, g in pairs.groupby(
        "group"
    ):

        g = g.sort_values(
            "row"
        )

        with open(
            f"{D}/qrange_{group}.json"
        ) as f:
            flat = np.asarray(
                json.load(f)
            )

        correct_length = (
            len(flat)
            == 2 * len(g)
        )

        correct_values = (
            np.array_equal(
                flat.reshape(
                    -1,
                    2
                ),
                g[
                    [
                        "l",
                        "u"
                    ]
                ].values
            )
        )

        files_ok &= (
            correct_length
            and correct_values
        )

    ok[
        "qrange_files_match"
    ] = bool(
        files_ok
    )

    # ==================================================
    # 4. DIFFICULTY BEHAVES AS DESIGNED
    # ==================================================

    t = pairs.pivot_table(
        index=[
            "attr_variant",
            "s_target"
        ],
        columns="level",
        values="local_rate_oracle",
        aggfunc="mean"
    )[
        [
            "easy",
            "neutral",
            "hard"
        ]
    ]

    t.to_csv(
        f"{args.out}/local_rate_by_level_{args.tag}.csv"
    )

    res[
        "mean_local_rate"
    ] = {
        f"{variant} {100 * s:g}%":
            [
                round(
                    float(x),
                    4
                )
                for x in row
            ]

        for (
            variant,
            s
        ), row
        in zip(
            t.index,
            t.values
        )
    }

    b = t.loc[
        "B"
    ]

    # For low selectivities B should clearly show:
    #
    # easy > neutral > hard
    #
    ok[
        "B_easy_gt_neutral_gt_hard_up_to_10pct"
    ] = bool(
        (
            (
                b.easy
                >
                b.neutral
            )
            &
            (
                b.neutral
                >
                b.hard
            )
        )[
            b.index <= 0.10
        ].all()
    )

    # Hard ranges should be at least 25,000
    # attribute units away for almost all low-selectivity pairs.
    hard = pairs[
        (
            pairs.level
            == "hard"
        )
        &
        (
            pairs.s_target
            <= 0.10
        )
    ]

    ok[
        "hard_gap_reached_up_to_10pct"
    ] = bool(
        (
            hard.gap_to_query
            >= args.hard_gap
        ).mean()
        >= 0.99
    )

    # Easy ranges should contain query attribute.
    easy = pairs[
        pairs.level
        == "easy"
    ]

    ok[
        "easy_window_contains_query_value"
    ] = bool(
        (
            easy.gap_to_query
            == 0
        ).mean()
        >= 0.99
    )

    res[
        "hard_gap_share_ge_25000_by_selectivity"
    ] = (
        pairs[
            pairs.level
            == "hard"
        ]
        .assign(
            far=lambda d:
                d.gap_to_query
                >= args.hard_gap
        )
        .groupby(
            "s_target"
        )
        .far
        .mean()
        .round(3)
        .rename(
            lambda s:
                f"{100 * s:g}%"
        )
        .to_dict()
    )

    # ==================================================
    # SAVE REPORT
    # ==================================================

    report = {
        "tag":
            args.tag,

        "b_name":
            b_name,

        "checks":
            ok,

        "all_passed":
            all(
                ok.values()
            ),

        "values":
            res,
    }

    with open(
        f"{args.out}/checks_{args.tag}.json",
        "w"
    ) as f:

        json.dump(
            report,
            f,
            indent=2
        )

    print()

    for k, v in ok.items():

        print(
            f"{'PASS' if v else 'FAIL'}  {k}"
        )

    print()

    print(
        json.dumps(
            res,
            indent=2
        )
    )

    # ==================================================
    # PLOT
    # ==================================================

    import matplotlib

    matplotlib.use(
        "Agg"
    )

    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(
        1,
        2,
        figsize=(12, 4.3),
        sharey=True
    )

    for ax, variant in zip(
        axes,
        [
            "A",
            "B"
        ]
    ):

        tv = t.loc[
            variant
        ]

        x = tv.index.values

        for level, marker in zip(
            [
                "easy",
                "neutral",
                "hard"
            ],
            [
                "o",
                "s",
                "v"
            ]
        ):

            ax.plot(
                x,
                tv[level].values,
                marker=marker,
                label=level
            )

        ax.plot(
            x,
            x,
            "k--",
            lw=1,
            label="global selectivity"
        )

        title = (
            f"Attribute {variant}"
        )

        if variant == "B":
            title += (
                f" ({b_name})"
            )
        else:
            title += (
                " (independent)"
            )

        ax.set(
            xscale="log",
            yscale="symlog",
            xlabel="global selectivity",
            title=title
        )

        ax.set_yscale(
            "symlog",
            linthresh=1e-3
        )

        ax.grid(
            alpha=0.3
        )

    axes[0].set_ylabel(
        "mean local match rate (neighbours 2-33)"
    )

    axes[1].legend()

    fig.tight_layout()

    fig.savefig(
        f"{args.out}/local_rate_by_level_{args.tag}.png",
        dpi=130
    )

    print()

    print(
        "all checks passed:",
        report["all_passed"]
    )


if __name__ == "__main__":
    main()

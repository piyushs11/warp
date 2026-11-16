import argparse
import json
import os

import numpy as np
from scipy.stats import spearmanr


def read_ivecs(path):
    a = np.fromfile(path, dtype=np.int32)
    d = int(a[0])
    return a.reshape(-1, d + 1)[:, 1:]


def main():
    p = argparse.ArgumentParser()

    p.add_argument(
        "--attr-dir",
        default="data/attributes"
    )

    p.add_argument(
        "--b-name",
        default="pca500"
    )

    p.add_argument(
        "--gt",
        default="data/raw/sift/sift_groundtruth.ivecs"
    )

    p.add_argument(
        "--fannbench-label-root",
        default="data/raw/sift/label"
    )

    p.add_argument(
        "--out",
        default="results/phase2"
    )

    p.add_argument(
        "--range",
        type=int,
        default=100_000
    )

    p.add_argument(
        "--window",
        type=int,
        default=2_500
    )

    p.add_argument(
        "--k",
        type=int,
        default=32
    )

    args = p.parse_args()

    R = args.range
    W = args.window
    D = args.attr_dir

    os.makedirs(
        args.out,
        exist_ok=True
    )

    a = np.load(
        f"{D}/attr_A.npy"
    )

    b = np.load(
        f"{D}/attr_B_{args.b_name}.npy"
    )

    qa = np.load(
        f"{D}/query_attr_A.npy"
    )

    qb = np.load(
        f"{D}/query_attr_B_{args.b_name}.npy"
    )

    pc1 = np.load(
        f"{D}/pc1_score.npy"
    )

    # Skip nearest neighbour #1 because the query
    # attribute was copied from that vector.
    nn = read_ivecs(
        args.gt
    )[:, 1:args.k + 1]

    n = len(pc1)

    res = {}
    ok = {}

    # --------------------------------------------------
    # 1. Length, dtype and range
    # --------------------------------------------------

    ok["length_and_range"] = all(
        len(v) == n
        and v.dtype == np.int32
        and v.min() >= 0
        and v.max() < R
        for v in (a, b)
    ) and len(qa) == len(qb) == len(nn)

    res["n_base"] = n
    res["n_query"] = int(len(nn))

    # --------------------------------------------------
    # 2. JSON must exactly match .npy
    # --------------------------------------------------

    def same(path, arr):
        with open(path) as f:
            x = np.asarray(
                json.load(f),
                dtype=np.int32
            )

        return np.array_equal(
            x,
            arr
        )

    fb = (
        f"{args.fannbench_label_root}/"
        f"sel_1_{R}_{args.b_name}/"
        f"attr_sel_1_{R}_{args.b_name}.json"
    )

    ok["json_matches_npy"] = (
        same(
            f"{D}/attr_A.json",
            a
        )
        and same(
            f"{D}/attr_B_{args.b_name}.json",
            b
        )
        and same(
            fb,
            b
        )
    )

    # --------------------------------------------------
    # 3. Histograms should be approximately flat
    # --------------------------------------------------

    for name, v in (
        ("A", a),
        ("B", b)
    ):
        h = np.bincount(
            v // (R // 100),
            minlength=100
        )

        res[f"hist_{name}_min_max"] = [
            int(h.min()),
            int(h.max())
        ]

    ok["histograms_flat"] = all(
        res[f"hist_{x}_min_max"][1]
        / max(
            1,
            res[f"hist_{x}_min_max"][0]
        )
        < 1.2
        for x in "AB"
    )

    # --------------------------------------------------
    # 4. Correlation with PC1
    # --------------------------------------------------

    res["spearman_A_pc1"] = round(
        float(
            spearmanr(
                a,
                pc1
            )[0]
        ),
        4
    )

    res["spearman_B_pc1"] = round(
        float(
            spearmanr(
                b,
                pc1
            )[0]
        ),
        4
    )

    ok["A_uncorrelated"] = (
        abs(
            res["spearman_A_pc1"]
        )
        < 0.01
    )

    ok["B_follows_pc1"] = (
        res["spearman_B_pc1"]
        > 0.5
    )

    # --------------------------------------------------
    # 5. Local-neighbour similarity
    # --------------------------------------------------

    share = {}

    for name, v, q in (
        ("A", a, qa),
        ("B", b, qb)
    ):
        s = (
            np.abs(
                v[nn]
                - q[:, None]
            )
            <= W
        ).mean(axis=1)

        share[name] = s

        res[f"local_share_{name}"] = {
            "mean":
                round(
                    float(s.mean()),
                    4
                ),

            "p10_p50_p90":
                [
                    round(
                        float(x),
                        3
                    )
                    for x in np.percentile(
                        s,
                        [10, 50, 90]
                    )
                ],

            "queries_with_share_over_50pct":
                round(
                    float(
                        (s > 0.5).mean()
                    ),
                    4
                )
        }

    res["window_fraction_of_domain"] = round(
        (2 * W + 1) / R,
        4
    )

    ok["A_local_share_near_window"] = (
        0.04
        <= res["local_share_A"]["mean"]
        <= 0.06
    )

    ok["B_local_share_well_above_A"] = (
        res["local_share_B"]["mean"]
        >= 3
        * res["local_share_A"]["mean"]
    )

    # --------------------------------------------------
    # Same local check at Phase-3 selectivities
    # --------------------------------------------------

    res["local_share_by_selectivity"] = {
        f"{100 * sel:g}%": {
            name:
                round(
                    float(
                        (
                            np.abs(
                                v[nn]
                                - q[:, None]
                            )
                            <= sel * R / 2
                        ).mean()
                    ),
                    4
                )

            for name, v, q in (
                ("A", a, qa),
                ("B", b, qb)
            )
        }

        for sel in (
            0.001,
            0.01,
            0.05,
            0.10,
            0.25,
            0.50
        )
    }

    # --------------------------------------------------
    # 6. Check whether query B values pile at edges
    # --------------------------------------------------

    res["query_B_within_window_of_edges"] = round(
        float(
            (
                (qb < W)
                | (qb >= R - W)
            ).mean()
        ),
        4
    )

    report = {
        "variant_B":
            args.b_name,

        "checks":
            ok,

        "all_passed":
            all(
                ok.values()
            ),

        "values":
            res
    }

    with open(
        f"{args.out}/checks_{args.b_name}.json",
        "w"
    ) as f:
        json.dump(
            report,
            f,
            indent=2
        )

    for k, v in ok.items():
        print(
            f"{'PASS' if v else 'FAIL'}  {k}"
        )

    print(
        json.dumps(
            res,
            indent=2
        )
    )

    # --------------------------------------------------
    # Diagnostic figure
    # --------------------------------------------------

    import matplotlib

    matplotlib.use("Agg")

    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(
        1,
        3,
        figsize=(15, 4.2)
    )

    ax[0].hist(
        a,
        bins=100,
        histtype="step",
        label="A (independent)"
    )

    ax[0].hist(
        b,
        bins=100,
        histtype="step",
        label=f"B ({args.b_name})"
    )

    ax[0].set(
        title="Attribute histograms",
        xlabel="attribute value",
        ylabel="vectors"
    )

    ax[0].legend(
        loc="lower center"
    )

    i = (
        np.random.default_rng(0)
        .choice(
            n,
            min(
                n,
                20_000
            ),
            replace=False
        )
    )

    ax[1].scatter(
        pc1[i],
        b[i],
        s=1,
        alpha=0.3
    )

    ax[1].set(
        title=(
            f"B vs PC1 score "
            f"(Spearman "
            f"{res['spearman_B_pc1']})"
        ),
        xlabel="PC1 score",
        ylabel="B"
    )

    bins = np.linspace(
        0,
        1,
        34
    )

    ax[2].hist(
        share["A"],
        bins=bins,
        histtype="step",
        label=(
            f"A, mean "
            f"{res['local_share_A']['mean']:.3f}"
        )
    )

    ax[2].hist(
        share["B"],
        bins=bins,
        histtype="step",
        label=(
            f"B, mean "
            f"{res['local_share_B']['mean']:.3f}"
        )
    )

    ax[2].set(
        title=(
            f"Share of true neighbours "
            f"2-{args.k + 1} within +/-{W}"
        ),
        xlabel="share per query",
        ylabel="queries"
    )

    ax[2].legend()

    fig.tight_layout()

    fig.savefig(
        f"{args.out}/"
        f"attributes_check_{args.b_name}.png",
        dpi=130
    )

    print()
    print(
        "all checks passed:",
        report["all_passed"]
    )


if __name__ == "__main__":
    main()

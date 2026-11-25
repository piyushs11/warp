import argparse
import glob
import json
import os
import subprocess
import sys

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from bench_common import IN, METHODS, RUNS, SELS, SETS, parse_cores, pct, strip_warm

OUT = "results/processed/features"
FEATURES_A = ["log10_sigma_g"]
FEATURES_B = [
    "log10_sigma_g",
    "sigma_l",
    "rho"
]


def rho_of(sigma_l, sigma_g):
    r = sigma_l / sigma_g
    return (r - 1) / (r + 1)


def run_sigma_g(
    D,
    out_dir,
    core,
    binary
):
    meta = json.load(
        open(f"{D}/set.json")
    )

    os.makedirs(
        out_dir,
        exist_ok=True
    )

    f = f"{out_dir}/sigma_g.csv"

    if not os.path.exists(f):
        tmp = (
            f"{out_dir}/sigma_g.tmp.csv"
        )

        subprocess.run(
            [
                "taskset",
                "-c",
                str(core),
                binary,
                f"{IN}/attr_{meta['variant']}.bin",
                f"{D}/qrange.bin",
                tmp
            ],
            check=True,
            stdout=subprocess.DEVNULL
        )

        if (
            strip_warm(
                tmp,
                meta["n_warm"]
            )
            != meta["n_pairs"]
        ):
            sys.exit(
                f"ERROR: sigma_g rows for {D}"
            )

        os.replace(tmp, f)

    return pd.read_csv(f)


def main():
    p = argparse.ArgumentParser()

    p.add_argument(
        "--splits",
        default="train,val,test"
    )

    p.add_argument(
        "--probe-dir",
        default=f"{RUNS}/probe"
    )

    p.add_argument(
        "--cores",
        default="2",
        help=(
            "core for the sigma_g timing "
            "(first one is used)"
        )
    )

    p.add_argument(
        "--sigma-g-bin",
        default="scripts/bench/sigma_g"
    )

    p.add_argument(
        "--labels",
        default="results/processed/labels"
    )

    args = p.parse_args()

    core = parse_cores(
        args.cores
    )[0]

    tag = os.path.basename(
        args.probe_dir.rstrip("/")
    )

    global OUT

    if tag != "probe":
        OUT = f"{OUT}_{tag}"

    os.makedirs(
        OUT,
        exist_ok=True
    )

    N = json.load(
        open(f"{IN}/inputs.json")
    )["N"]

    tables = {}

    for split in args.splits.split(","):
        parts = []

        for D in sorted(
            glob.glob(
                f"{SETS}/{split}/*/"
            )
        ):
            D = D.rstrip("/")
            g = os.path.basename(D)

            pairs = pd.read_csv(
                f"{D}/pairs.csv"
            )

            sg = run_sigma_g(
                D,
                f"{RUNS}/sigma_g/{g}",
                core,
                args.sigma_g_bin
            )

            pf = (
                f"{args.probe_dir}/"
                f"{g}/probe.csv"
            )

            if not os.path.exists(pf):
                sys.exit(
                    f"ERROR: no probe results "
                    f"{pf} (Phase 7.4)"
                )

            pr = pd.read_csv(pf)

            if (
                len(pr) != len(pairs)
                or len(sg) != len(pairs)
            ):
                sys.exit(
                    f"ERROR: row counts differ in {g}"
                )

            if not np.array_equal(
                sg["count"].values,
                pairs.n_pass_exact.values
            ):
                sys.exit(
                    "ERROR: binary-search count "
                    f"!= exact n_pass in {g}"
                )

            d = pairs[
                [
                    "gid",
                    "variant",
                    "pair_id",
                    "base_qid",
                    "split",
                    "level",
                    "s_target",
                    "n_pass_exact",
                    "local_rate_oracle"
                ]
            ].copy()

            d["sigma_g"] = (
                sg["count"].values / N
            )

            d["sigma_g_ms"] = (
                sg.sigma_g_us.values
                / 1000
            )

            d["probe_pass"] = (
                pr.probe_pass.values
            )

            d["probe_L"] = (
                pr.probe_L.values
            )

            d["probe_ms"] = (
                pr.probe_us.values
                / 1000
            )

            parts.append(d)

        f = pd.concat(
            parts,
            ignore_index=True
        ).rename(
            columns={
                "variant":
                    "attr_variant",
                "local_rate_oracle":
                    "diag_local_rate_oracle"
            }
        )

        f["log10_sigma_g"] = (
            np.log10(f.sigma_g)
        )

        f["sigma_l"] = (
            f.probe_pass
            / f.probe_L
        )

        f["rho"] = rho_of(
            f.sigma_l,
            f.sigma_g
        )

        f["diag_rho_oracle"] = (
            rho_of(
                f.diag_local_rate_oracle,
                f.sigma_g
            )
        )

        f["plan_cost_A_ms"] = (
            f.sigma_g_ms
        )

        f["plan_cost_B_ms"] = (
            f.sigma_g_ms
            + f.probe_ms
        )

        f["probe_tag"] = tag

        lab = pd.read_parquet(
            f"{args.labels}/"
            f"labels_{split}.parquet"
        )

        drop = [
            "pair_id",
            "base_qid",
            "split",
            "attr_variant",
            "s_target",
            "level",
            "n_pass_exact"
        ]

        t = f.merge(
            lab.drop(columns=drop),
            on="gid",
            how="left",
            validate="one_to_one"
        )

        if t.oracle_label.isna().any():
            sys.exit(
                f"ERROR: {split}: "
                "pairs without labels; "
                "run make_labels.py (Phase 9)"
            )

        assert not any(
            c.startswith("diag_")
            for c in FEATURES_B
        )

        t.to_parquet(
            f"{OUT}/"
            f"planner_table_{split}.parquet",
            index=False
        )

        tables[split] = t

        print(
            f"{split}: {len(t)} pairs -> "
            f"{OUT}/"
            f"planner_table_{split}.parquet"
        )

    val = tables.get("val")

    report = {
        "probe": tag,
        "L": (
            int(val.probe_L.iloc[0])
            if val is not None
            else None
        ),
        "variants": {}
    }

    if val is not None:
        import matplotlib

        matplotlib.use("Agg")

        import matplotlib.pyplot as plt

        for v, d in val.groupby(
            "attr_variant"
        ):
            rho_all = spearmanr(
                d.sigma_l,
                d.diag_local_rate_oracle
            )[0]

            per_s = {
                pct(s) + "%": (
                    round(
                        float(
                            spearmanr(
                                g.sigma_l,
                                g.diag_local_rate_oracle
                            )[0]
                        ),
                        3
                    )
                    if (
                        g.sigma_l.nunique() > 1
                        and
                        g.diag_local_rate_oracle.nunique() > 1
                    )
                    else None
                )
                for s, g in d.groupby(
                    "s_target"
                )
            }

            within = float(
                np.nanmedian(
                    [
                        x
                        for x in per_s.values()
                        if x is not None
                    ]
                )
            )

            verdict = (
                "high"
                if within >= 0.7
                else
                "moderate"
                if within >= 0.5
                else
                "weak: raise L"
            )

            by_level = (
                d.groupby("level")[
                    [
                        "sigma_l",
                        "diag_local_rate_oracle",
                        "rho"
                    ]
                ]
                .mean()
                .round(4)
            )

            report["variants"][v] = {
                "spearman_pooled":
                    round(
                        float(rho_all),
                        4
                    ),
                "spearman_within_selectivity_median":
                    round(
                        within,
                        4
                    ),
                "verdict":
                    verdict,
                "spearman_by_selectivity":
                    per_s,
                "mean_by_level":
                    by_level.to_dict()
            }

            fig, axes = plt.subplots(
                1,
                2,
                figsize=(12, 4.5)
            )

            jit = (
                np.random.default_rng(0)
                .uniform(
                    -0.01,
                    0.01,
                    len(d)
                )
            )

            for s, c in zip(
                SELS,
                plt.cm.viridis(
                    np.linspace(
                        0,
                        1,
                        len(SELS)
                    )
                )
            ):
                m = np.isclose(
                    d.s_target,
                    s
                )

                axes[0].scatter(
                    d.diag_local_rate_oracle[m],
                    d.sigma_l[m] + jit[m],
                    s=4,
                    alpha=0.4,
                    color=c,
                    label=pct(s) + "%"
                )

            axes[0].plot(
                [0, 1],
                [0, 1],
                "k--",
                lw=0.8
            )

            axes[0].set(
                xlabel=(
                    "oracle-local rate "
                    "(exact 32 NN, Phase 3)"
                ),
                ylabel="sigma_l (probe)",
                title=(
                    f"Attribute {v}: "
                    "Spearman within s "
                    f"(median) = {within:.3f} "
                    f"({verdict})"
                )
            )

            axes[0].legend(
                markerscale=3,
                fontsize=8,
                title="selectivity"
            )

            data = [
                d[d.level == lv].rho.values
                for lv in [
                    "easy",
                    "neutral",
                    "hard"
                ]
            ]

            axes[1].boxplot(
                data,
                labels=[
                    "easy",
                    "neutral",
                    "hard"
                ]
            )

            axes[1].set(
                ylabel="rho",
                title=(
                    f"Attribute {v}: "
                    "rho by difficulty level"
                ),
                ylim=(-1.05, 1.05)
            )

            fig.tight_layout()

            fig.savefig(
                f"{OUT}/validity_{v}.png",
                dpi=120
            )

            plt.close(fig)

            print(
                f"validity {v}: "
                "Spearman(sigma_l, "
                "oracle-local rate) "
                "within selectivity: "
                f"median {within:.3f} "
                f"-> {verdict}; "
                f"per selectivity {per_s}; "
                f"pooled {rho_all:.3f}"
            )

    allt = pd.concat(
        tables.values(),
        ignore_index=True
    )

    cost = (
        allt.groupby(
            [
                "attr_variant",
                "s_target"
            ]
        )
        .agg(
            sigma_g_us_p50=(
                "sigma_g_ms",
                lambda x:
                    1000
                    * float(
                        np.median(x)
                    )
            ),
            probe_ms_p50=(
                "probe_ms",
                "median"
            ),
            T_oracle_ms_p50=(
                "T_oracle_ms",
                "median"
            ),
            **{
                f"{m}_ms_p50": (
                    f"lat_{m}",
                    "median"
                )
                for m in METHODS
            }
        )
        .reset_index()
    )

    cost["probe_share_of_oracle"] = (
        cost.probe_ms_p50
        / cost.T_oracle_ms_p50
    )

    cost.round(4).to_csv(
        f"{OUT}/cost_summary.csv",
        index=False
    )

    report["median_probe_ms"] = (
        round(
            float(
                allt.probe_ms.median()
            ),
            4
        )
    )

    report["median_sigma_g_us"] = (
        round(
            float(
                1000
                * allt.sigma_g_ms.median()
            ),
            3
        )
    )

    report["median_T_oracle_ms"] = (
        round(
            float(
                allt.T_oracle_ms.median()
            ),
            4
        )
    )

    report["features_A"] = FEATURES_A
    report["features_B"] = FEATURES_B

    with open(
        f"{OUT}/validity.json",
        "w"
    ) as fh:
        json.dump(
            report,
            fh,
            indent=2
        )

    print(
        "\nplanning cost: "
        f"sigma_g median "
        f"{report['median_sigma_g_us']} us, "
        f"probe median "
        f"{report['median_probe_ms']} ms, "
        f"oracle execution median "
        f"{report['median_T_oracle_ms']} ms"
    )

    print(
        f"outputs in {OUT}/"
    )


if __name__ == "__main__":
    main()

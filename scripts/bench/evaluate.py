import argparse
import hashlib
import json
import os
import sys
import time

import joblib
import numpy as np
import pandas as pd
from scipy.stats import binomtest, wilcoxon

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from policy_eval import (
    cluster_bootstrap,
    fallback_map,
    relabel,
    score,
    summary
)

SELS = [0.001, 0.01, 0.05, 0.10, 0.25, 0.50]

COLORS = {
    "always_hnsw_post": "#1f77b4",
    "always_acorn": "#d62728",
    "always_irange": "#2ca02c",
    "planner_A": "#9467bd",
    "planner_B": "#ff7f0e",
    "planner_Bstar": "#8c564b",
    "oracle": "#7f7f7f"
}


def sha256(path):
    return hashlib.sha256(
        open(path, "rb").read()
    ).hexdigest()


def pct(s):
    return f"{100 * s:g}%"


def main():
    p = argparse.ArgumentParser()

    p.add_argument(
        "--tag",
        default="main"
    )

    p.add_argument(
        "--split",
        default="val",
        choices=["val", "test"]
    )

    p.add_argument(
        "--features-dir",
        default=None,
        help="default: the one the planners were trained on"
    )

    p.add_argument(
        "--n-boot",
        type=int,
        default=10_000
    )

    p.add_argument(
        "--h3-limit",
        type=float,
        default=0.10
    )

    args = p.parse_args()

    root = f"results/planners/{args.tag}"

    info = json.load(
        open(f"{root}/planners.json")
    )

    methods = info["methods"]

    fdir = (
        args.features_dir
        or info["features_dir"]
    )

    hashes = {
        f"{r}/{n}": pl["sha256"]
        for r, ri in info["regimes"].items()
        for n, pl in ri["planners"].items()
    }

    for r, ri in info["regimes"].items():
        for n, pl in ri["planners"].items():
            if sha256(pl["file"]) != pl["sha256"]:
                sys.exit(
                    f"ERROR: {pl['file']} changed since Phase 11 froze it"
                )

    if args.split == "test":
        mk = f"{root}/test_evaluated.json"

        if os.path.exists(mk):
            if json.load(open(mk))["planners"] != hashes:
                sys.exit(
                    f"ERROR: planners changed after the first test evaluation ({mk})"
                )
        else:
            json.dump(
                {
                    "first_test_evaluation": time.strftime(
                        "%Y-%m-%d %H:%M:%S"
                    ),
                    "planners": hashes
                },
                open(mk, "w"),
                indent=2
            )

            print(
                f"first test evaluation: planners locked ({mk})"
            )

    out = (
        f"results/eval/"
        f"{args.tag}/"
        f"{args.split}"
    )

    os.makedirs(
        out,
        exist_ok=True
    )

    data = pd.read_parquet(
        f"{fdir}/planner_table_{args.split}.parquet"
    )

    valall = pd.read_parquet(
        f"{fdir}/planner_table_val.parquet"
    )

    h1 = {}

    if os.path.exists(
        "results/processed/phase8_train_val/h1_report.json"
    ):
        h1 = json.load(
            open(
                "results/processed/phase8_train_val/h1_report.json"
            )
        )["variants"]

    import matplotlib

    matplotlib.use("Agg")

    import matplotlib.pyplot as plt

    regimes = [
        (r, r, r)
        for r in info["regimes"]
    ]

    if (
        "A" in info["regimes"]
        and "B" in info["regimes"]
    ):
        regimes.append(
            ("A2B", "A", "B")
        )

    report = {
        "tag": args.tag,
        "split": args.split,
        "methods": methods,
        "features_dir": fdir,
        "regimes": {}
    }

    lines = [
        f"# Phase 12 evaluation: {args.tag}, {args.split} split",
        "",
        f"Backends: {', '.join(methods)}. Features: {fdir}.",
        ""
    ]

    for name, trained, ev in regimes:
        t = (
            data[
                data.attr_variant == ev
            ]
            .reset_index(drop=True)
        )

        va = (
            valall[
                valall.attr_variant == ev
            ]
            .reset_index(drop=True)
        )

        fb, rates = fallback_map(
            va,
            methods
        )

        lab = relabel(
            t,
            methods
        )

        zero = np.zeros(
            len(t)
        )

        pols = {}
        choice = {}

        for m in methods:
            choice[
                f"always_{m}"
            ] = np.full(
                len(t),
                m
            )

            pols[
                f"always_{m}"
            ] = score(
                t,
                lab,
                choice[
                    f"always_{m}"
                ],
                zero,
                fb
            )

        ri = (
            info["regimes"]
            [trained]["planners"]
        )

        for pn in [
            "A",
            "B",
            "Bstar"
        ]:
            clf = joblib.load(
                ri[pn]["file"]
            )

            choice[
                f"planner_{pn}"
            ] = clf.predict(
                t[
                    ri[pn]["features"]
                ].to_numpy(float)
            )

            pols[
                f"planner_{pn}"
            ] = score(
                t,
                lab,
                choice[
                    f"planner_{pn}"
                ],
                t[
                    ri[pn]["plan_cost"]
                ].to_numpy(),
                fb
            )

        oc = np.where(
            lab.o_label == "UNSAFE",
            [
                fb[(v, s)][0]
                for v, s in zip(
                    t.attr_variant,
                    t.s_target
                )
            ],
            lab.o_label
        )

        choice["oracle"] = oc

        pols["oracle"] = score(
            t,
            lab,
            oc,
            zero,
            fb
        )

        b_free = score(
            t,
            lab,
            choice["planner_B"],
            t.plan_cost_A_ms.to_numpy(),
            fb
        )

        lva = relabel(
            va,
            methods
        )

        val_fixed = {
            m: summary(
                score(
                    va,
                    lva,
                    np.full(
                        len(va),
                        m
                    ),
                    np.zeros(
                        len(va)
                    ),
                    fb
                )
            )["mean_regret"]
            for m in methods
        }

        best_fixed = (
            f"always_{min(val_fixed, key=val_fixed.get)}"
        )

        qid = (
            t.base_qid
            .to_numpy()
        )

        bootstrap_values = {
            k: v.regret.to_numpy()
            for k, v in pols.items()
        }

        bootstrap_values[
            "B_noprobe"
        ] = b_free.regret.to_numpy()

        boots = cluster_bootstrap(
            bootstrap_values,
            qid,
            args.n_boot,
            seed=1
        )

        rows = []

        for k, sc in pols.items():
            s = summary(sc)

            lo, hi = np.percentile(
                boots[k],
                [2.5, 97.5]
            )

            rows.append({
                "policy": k,
                **s,
                "mean_regret_ci_lo": lo,
                "mean_regret_ci_hi": hi
            })

        tab = pd.DataFrame(
            rows
        )

        tab.round(5).to_csv(
            f"{out}/results_{name}.csv",
            index=False
        )

        diff = (
            boots["planner_A"]
            - boots["planner_B"]
        )

        d_lo, d_hi = np.percentile(
            diff,
            [2.5, 97.5]
        )

        d_obs = (
            summary(
                pols["planner_A"]
            )["mean_regret"]
            -
            summary(
                pols["planner_B"]
            )["mean_regret"]
        )

        diff_free = (
            boots["planner_A"]
            - boots["B_noprobe"]
        )

        f_lo, f_hi = np.percentile(
            diff_free,
            [2.5, 97.5]
        )

        dstar = (
            boots["planner_A"]
            - boots["planner_Bstar"]
        )

        s_lo, s_hi = np.percentile(
            dstar,
            [2.5, 97.5]
        )

        safe = (
            pols["planner_A"]
            .safe_pair
            .to_numpy()
        )

        pq = pd.DataFrame({
            "q": qid[safe],
            "A": (
                pols["planner_A"]
                .regret[safe]
            ),
            "B": (
                pols["planner_B"]
                .regret[safe]
            )
        }).groupby("q").mean()

        wil = (
            wilcoxon(
                pq.A,
                pq.B
            )
            if (
                pq.A != pq.B
            ).any()
            else None
        )

        ca = (
            pols["planner_A"]
            .correct[safe]
        )

        cb = (
            pols["planner_B"]
            .correct[safe]
        )

        b01 = int(
            (
                ca
                & ~cb
            ).sum()
        )

        b10 = int(
            (
                ~ca
                & cb
            ).sum()
        )

        mcn = (
            binomtest(
                min(
                    b01,
                    b10
                ),
                b01 + b10,
                0.5
            ).pvalue
            if b01 + b10
            else 1.0
        )

        e2e_B = (
            pols["planner_B"]
            .e2e_ms
            .to_numpy()
        )

        h3_all = float(
            np.median(
                t.probe_ms
            )
            /
            np.median(
                e2e_B
            )
        )

        h3_b = {
            pct(s): round(
                float(
                    np.median(
                        t.probe_ms[
                            np.isclose(
                                t.s_target,
                                s
                            )
                        ]
                    )
                    /
                    np.median(
                        e2e_B[
                            np.isclose(
                                t.s_target,
                                s
                            )
                        ]
                    )
                ),
                4
            )
            for s in SELS
        }

        where = []

        for key in [
            "s_target",
            "level"
        ]:
            for val, idx in (
                t.groupby(key)
                .groups.items()
            ):
                idx = np.asarray(idx)

                ra = (
                    pols["planner_A"]
                    .regret
                    .to_numpy()[idx]
                )

                rb = (
                    pols["planner_B"]
                    .regret
                    .to_numpy()[idx]
                )

                bb = cluster_bootstrap(
                    {
                        "A": ra,
                        "B": rb
                    },
                    qid[idx],
                    2000,
                    seed=2
                )

                lo, hi = np.percentile(
                    bb["A"]
                    - bb["B"],
                    [2.5, 97.5]
                )

                where.append({
                    "by": key,
                    "value": val,
                    "mean_regret_A":
                        np.nanmean(ra),
                    "mean_regret_B":
                        np.nanmean(rb),
                    "diff_A_minus_B":
                        np.nanmean(ra)
                        - np.nanmean(rb),
                    "ci_lo": lo,
                    "ci_hi": hi,
                    "unsafe_pairs":
                        int(
                            (
                                lab.o_label
                                .to_numpy()[idx]
                                == "UNSAFE"
                            ).sum()
                        )
                })

        wh = pd.DataFrame(
            where
        )

        wh.round(5).to_csv(
            f"{out}/where_it_helps_{name}.csv",
            index=False
        )

        lv = pd.DataFrame([
            {
                "s_target": s,
                "level": l,
                "diff_A_minus_B":
                    np.nanmean(
                        pols["planner_A"]
                        .regret
                        .to_numpy()[
                            np.asarray(i)
                        ]
                    )
                    -
                    np.nanmean(
                        pols["planner_B"]
                        .regret
                        .to_numpy()[
                            np.asarray(i)
                        ]
                    )
            }
            for (s, l), i
            in t.groupby(
                [
                    "s_target",
                    "level"
                ]
            ).groups.items()
        ])

        (
            lv.pivot(
                index="s_target",
                columns="level",
                values="diff_A_minus_B"
            )
            .round(4)
            .to_csv(
                f"{out}/diff_by_bucket_level_{name}.csv"
            )
        )

        stab = {}

        for pn in [
            "A",
            "B"
        ]:
            vals = []

            for b in (
                ri[pn]["bootstraps"]
            ):
                bc = joblib.load(
                    b["file"]
                )

                ch = bc.predict(
                    t[
                        ri[pn]["features"]
                    ].to_numpy(float)
                )

                vals.append(
                    summary(
                        score(
                            t,
                            lab,
                            ch,
                            t[
                                ri[pn]["plan_cost"]
                            ].to_numpy(),
                            fb
                        )
                    )["mean_regret"]
                )

            stab[pn] = {
                "mean":
                    float(
                        np.mean(vals)
                    ),
                "min":
                    float(
                        np.min(vals)
                    ),
                "max":
                    float(
                        np.max(vals)
                    ),
                "sd":
                    float(
                        np.std(vals)
                    )
            }

        unsafe = (
            t.assign(
                u=(
                    lab.o_label
                    == "UNSAFE"
                ).to_numpy()
            )
            .groupby(
                "s_target"
            )
            .u.sum()
            .astype(int)
        )

        h1B = (
            h1.get(
                "B",
                {}
            )
            .get(
                "H1_supported"
            )
        )

        h1A = (
            h1.get(
                "A",
                {}
            )
            .get(
                "H1_supported"
            )
        )

        b_beats = (
            d_lo > 0
        )

        outcome = []

        if (
            h1A is False
            and h1B is False
        ):
            outcome.append(
                "H1 fails on A and B -> negative result: the local signal is not needed on this workload"
            )

        elif (
            h1B
            and not h1A
        ):
            outcome.append(
                "H1 holds on B only -> local density matters when metadata follows geometry"
            )

        if (
            b_beats
            and
            h3_all
            <= args.h3_limit
        ):
            outcome.append(
                "B beats A, CI excludes 0, H3 passes -> main positive result"
            )

        elif (
            f_lo > 0
            and not b_beats
        ):
            outcome.append(
                "B beats A only before probe cost -> gain is real but too expensive"
            )

        if (
            s_lo > 0
            and not b_beats
        ):
            outcome.append(
                "B* beats A but B does not -> idea right, probe too weak (L ablation central)"
            )

        if (
            not b_beats
            and not (
                f_lo > 0
            )
            and not (
                s_lo > 0
            )
        ):
            outcome.append(
                "No planner gain over Planner A, even with a free or a perfect probe"
            )

        bf = summary(
            pols[best_fixed]
        )["mean_regret"]

        if (
            summary(
                pols["planner_A"]
            )["mean_regret"]
            > bf
            and
            summary(
                pols["planner_B"]
            )["mean_regret"]
            > bf
        ):
            outcome.append(
                f"Both planners are worse than the best fixed backend ({best_fixed})"
            )

        report[
            "regimes"
        ][name] = {
            "trained_on":
                trained,
            "evaluated_on":
                ev,
            "pairs":
                int(len(t)),
            "best_fixed_on_val":
                best_fixed,
            "fallback_ranking": {
                f"{v} {pct(s)}": m
                for (v, s), m
                in fb.items()
            },
            "negative_regret_pairs": {
                k: int(
                    (
                        v.regret
                        < -1e-9
                    ).sum()
                )
                for k, v
                in pols.items()
            },
            "H2": {
                "mean_regret_A_minus_B":
                    d_obs,
                "ci95":
                    [d_lo, d_hi],
                "holds":
                    bool(b_beats),
                "wilcoxon_p":
                    (
                        None
                        if wil is None
                        else
                        float(
                            wil.pvalue
                        )
                    ),
                "mcnemar": {
                    "A_only_correct":
                        b01,
                    "B_only_correct":
                        b10,
                    "p":
                        float(mcn)
                }
            },
            "B_without_probe_cost_minus": {
                "diff_A_minus_Bfree":
                    float(
                        np.mean(
                            diff_free
                        )
                    ),
                "ci95":
                    [f_lo, f_hi]
            },
            "Bstar": {
                "diff_A_minus_Bstar":
                    float(
                        np.mean(
                            dstar
                        )
                    ),
                "ci95":
                    [s_lo, s_hi]
            },
            "H3": {
                "probe_share_of_B_e2e":
                    h3_all,
                "by_selectivity":
                    h3_b,
                "passes":
                    h3_all
                    <= args.h3_limit
            },
            "stability":
                stab,
            "unsafe_by_bucket": {
                pct(k): int(v)
                for k, v
                in unsafe.items()
            },
            "outcome":
                outcome
        }

        show = tab[
            [
                "policy",
                "mean_regret",
                "mean_regret_ci_lo",
                "mean_regret_ci_hi",
                "median_regret",
                "p95_regret",
                "plan_accuracy",
                "violation_rate",
                "mean_e2e_ms",
                "qps"
            ]
        ].round(4)

        lines += [
            f"## Regime {name} (trained on {trained}, evaluated on {ev}, {args.split})",
            "",
            "```",
            show.to_string(
                index=False
            ),
            "```",
            "",
            f"- UNSAFE pairs per bucket (excluded): {report['regimes'][name]['unsafe_by_bucket']}",
            f"- best fixed backend (chosen on val): {best_fixed}",
            f"- **H2**: mean regret(A) - mean regret(B) = {d_obs:.4f}, 95% CI [{d_lo:.4f}, {d_hi:.4f}] -> "
            f"{'HOLDS' if b_beats else 'does not hold'}; Wilcoxon p = "
            f"{'n/a' if wil is None else f'{wil.pvalue:.3g}'}; McNemar: A-only correct {b01}, B-only {b10}, "
            f"p = {mcn:.3g}",
            f"- B without probe cost: A - B = {np.mean(diff_free):.4f}, CI [{f_lo:.4f}, {f_hi:.4f}]",
            f"- B* (perfect probe): A - B* = {np.mean(dstar):.4f}, CI [{s_lo:.4f}, {s_hi:.4f}]",
            f"- **H3**: probe = {100 * h3_all:.1f}% of Planner B's median end-to-end latency "
            f"({'passes' if h3_all <= args.h3_limit else 'fails'} the 10% limit); by bucket {h3_b}",
            f"- stability (5 bootstrap planners, mean regret): A {stab['A']['min']:.4f}-{stab['A']['max']:.4f}, "
            f"B {stab['B']['min']:.4f}-{stab['B']['max']:.4f}",
            "- outcome: "
            + "; ".join(outcome),
            ""
        ]

        per_pair = {
            k: v.regret
            for k, v
            in pols.items()
        }

        per_pair.update({
            "gid": t.gid,
            "base_qid": t.base_qid,
            "s_target": t.s_target,
            "level": t.level
        })

        per_pair.update({
            f"choice_{k}": v
            for k, v in choice.items()
        })

        pd.DataFrame(
            per_pair
        ).to_parquet(
            f"{out}/per_pair_{name}.parquet",
            index=False
        )

        fig, ax = plt.subplots(
            figsize=(10, 4)
        )

        x = np.arange(
            len(tab)
        )

        ax.bar(
            x - 0.2,
            tab.mean_regret,
            0.4,
            yerr=[
                tab.mean_regret
                - tab.mean_regret_ci_lo,
                tab.mean_regret_ci_hi
                - tab.mean_regret
            ],
            color=[
                COLORS.get(
                    k,
                    "#999"
                )
                for k in tab.policy
            ],
            capsize=3,
            label="mean"
        )

        ax.bar(
            x + 0.2,
            tab.p95_regret,
            0.4,
            color=[
                COLORS.get(
                    k,
                    "#999"
                )
                for k in tab.policy
            ],
            alpha=0.4,
            label="p95"
        )

        ax.set(
            xticks=x,
            xticklabels=
                tab.policy,
            yscale="symlog",
            ylabel="regret",
            title=(
                f"{name}: mean (solid, 95% CI) and p95 (light) regret, {args.split}"
            )
        )

        ax.tick_params(
            axis="x",
            rotation=20
        )

        ax.legend()

        fig.tight_layout()

        fig.savefig(
            f"{out}/fig2_regret_{name}.png",
            dpi=120
        )

        plt.close(fig)

        bs = wh[
            wh.by == "s_target"
        ]

        fig, ax = plt.subplots(
            figsize=(8, 4)
        )

        xs = np.arange(
            len(bs)
        )

        ax.bar(
            xs - 0.2,
            bs.mean_regret_A,
            0.4,
            color=
                COLORS["planner_A"],
            label="Planner A"
        )

        ax.bar(
            xs + 0.2,
            bs.mean_regret_B,
            0.4,
            color=
                COLORS["planner_B"],
            label="Planner B"
        )

        ax.set(
            xticks=xs,
            xticklabels=[
                pct(s)
                for s in bs.value
            ],
            xlabel="selectivity",
            ylabel="mean regret",
            yscale="symlog",
            title=(
                f"{name}: Planner A vs B per bucket ({args.split})"
            )
        )

        ax.legend()

        fig.tight_layout()

        fig.savefig(
            f"{out}/fig3_buckets_{name}.png",
            dpi=120
        )

        plt.close(fig)

        fig, ax = plt.subplots(
            figsize=(7, 4.5)
        )

        for k in [
            "planner_A",
            "planner_B",
            best_fixed
        ]:
            r = np.sort(
                pols[k]
                .regret
                .dropna()
                .to_numpy()
            )

            ax.plot(
                r + 1e-4,
                np.arange(
                    1,
                    len(r) + 1
                )
                / len(r),
                color=COLORS[k],
                label=k
            )

        ax.set(
            xscale="log",
            xlabel="per-pair regret (+1e-4)",
            ylabel="share of pairs",
            title=(
                f"{name}: CDF of per-pair regret ({args.split})"
            )
        )

        ax.legend()

        ax.grid(
            alpha=0.3
        )

        fig.tight_layout()

        fig.savefig(
            f"{out}/fig4_cdf_{name}.png",
            dpi=120
        )

        plt.close(fig)

        print(
            f"{name}: "
            + " | ".join(
                f"{r.policy} {r.mean_regret:.4f}"
                for r
                in tab.itertuples()
            )
        )

    with open(
        f"{out}/report.json",
        "w"
    ) as f:
        json.dump(
            report,
            f,
            indent=2,
            default=float
        )

    with open(
        f"{out}/report.md",
        "w"
    ) as f:
        f.write(
            "\n".join(lines)
        )

    print(
        "\n".join(lines)
    )

    print(
        f"outputs in {out}/"
    )


if __name__ == "__main__":
    main()

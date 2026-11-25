import argparse
import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from bench_common import METHODS, SELS, pct

BINS = ["low", "medium", "high"]
COLORS = {
    "hnsw_post": "#1f77b4",
    "acorn": "#d62728",
    "irange": "#2ca02c",
    "UNSAFE": "#7f7f7f",
}


def oracle_labels(raw, recall=0.90, tie=0.03):
    lat = raw.pivot_table(index="gid", columns="method", values="latency_ms")
    rec = raw.pivot_table(index="gid", columns="method", values="recall_at_10")

    info = raw.drop_duplicates("gid").set_index("gid")[
        [
            "pair_id",
            "base_qid",
            "split",
            "attr_variant",
            "s_target",
            "level",
            "local_rate_oracle",
            "probe_pass",
            "probe_ms",
        ]
    ]

    safe = rec >= recall
    lat_safe = lat.where(safe)
    best = lat_safe.min(axis=1)

    label = (
        lat_safe.fillna(np.inf)
        .idxmin(axis=1)
        .where(best.notna(), "UNSAFE")
    )

    in_set = lat_safe.le(best * (1 + tie), axis=0)

    out = info.copy()
    out["oracle_label"] = label
    out["oracle_set"] = [
        ",".join(m for m in METHODS if m in in_set.columns and in_set.loc[g, m])
        or "UNSAFE"
        for g in out.index
    ]
    out["T_oracle_ms"] = best

    out["safe_methods"] = [
        ",".join(m for m in METHODS if m in safe.columns and safe.loc[g, m])
        for g in out.index
    ]

    for m in lat.columns:
        out[f"lat_{m}"] = lat[m]
        out[f"rec_{m}"] = rec[m]

    return out.reset_index()


def rate_bin(lr, s):
    return np.where(
        lr < s,
        "low",
        np.where(lr <= 5 * s, "medium", "high"),
    )


def cond_entropy(w, *keys):
    df = pd.DataFrame(
        {"w": w, **{f"k{i}": k for i, k in enumerate(keys)}}
    )
    kc = [c for c in df.columns if c != "w"]

    n = len(df)
    h = 0.0

    for _, g in df.groupby(kc):
        p = g.w.value_counts(normalize=True).values
        h += len(g) / n * float(-(p * np.log2(p)).sum())

    return h


def info_gain(w, s, b, n_perm, rng):
    ig = cond_entropy(w, s) - cond_entropy(w, s, b)

    s_arr = np.asarray(s)
    b_arr = np.asarray(b).copy()

    idx_by_s = [
        np.flatnonzero(s_arr == u)
        for u in np.unique(s_arr)
    ]

    perm = np.empty(n_perm)

    for i in range(n_perm):
        bp = b_arr.copy()

        for idx in idx_by_s:
            bp[idx] = b_arr[rng.permutation(idx)]

        perm[i] = cond_entropy(w, s) - cond_entropy(w, s, bp)

    p = (1 + int((perm >= ig - 1e-12).sum())) / (1 + n_perm)

    return ig, p, perm


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--splits", default="train,val")
    p.add_argument("--raw", default="results/raw")
    p.add_argument("--recall", type=float, default=0.90)
    p.add_argument("--n-perm", type=int, default=1000)
    p.add_argument("--max-share", type=float, default=0.70)
    p.add_argument("--seed", type=int, default=8)
    args = p.parse_args()

    splits = args.splits.split(",")
    tag = "_".join(splits)

    out = f"results/processed/phase8_{tag}"
    os.makedirs(out, exist_ok=True)
    os.makedirs("results/processed", exist_ok=True)

    raw = pd.concat(
        [
            pd.read_parquet(f"{args.raw}/{v}_{s}.parquet")
            for v in "AB"
            for s in splits
            if os.path.exists(f"{args.raw}/{v}_{s}.parquet")
        ],
        ignore_index=True,
    )

    if raw.local_rate_oracle.isna().any():
        sys.exit(
            "ERROR: local_rate_oracle missing in results/raw "
            "(it comes from the Phase 3 workload)"
        )

    lab = oracle_labels(raw, args.recall)

    lab["bin"] = rate_bin(
        lab.local_rate_oracle.values,
        lab.s_target.values,
    )

    lab.to_parquet(
        f"results/processed/oracle_labels_{tag}.parquet",
        index=False,
    )

    rng = np.random.default_rng(args.seed)

    report = {
        "splits": splits,
        "pairs": int(len(lab)),
        "rule": (
            f"fastest backend with Recall@10 >= {args.recall}; "
            "safe backends within 3% form the oracle set; none safe = UNSAFE"
        ),
        "variants": {},
    }

    share_rows = []
    bin_rows = []
    level_rows = []

    for v, d in lab.groupby("attr_variant"):
        unsafe = d.groupby("s_target").apply(
            lambda g: int((g.oracle_label == "UNSAFE").sum())
        )

        ds = d[d.oracle_label != "UNSAFE"]

        sh = (
            ds.groupby("s_target")
            .oracle_label.value_counts(normalize=True)
            .unstack(fill_value=0)
        )

        sh = sh.reindex(
            columns=[m for m in METHODS],
            fill_value=0,
        )

        sh["max_share"] = sh.max(axis=1)
        sh["mixed"] = sh.max_share <= args.max_share
        sh["unsafe_pairs"] = unsafe.reindex(sh.index).values
        sh["pairs"] = (
            ds.groupby("s_target")
            .size()
            .reindex(sh.index)
            .values
        )

        for s, r in sh.iterrows():
            share_rows.append(
                {
                    "variant": v,
                    "s_target": s,
                    **r.to_dict(),
                }
            )

        for (s, b), g in ds.groupby(["s_target", "bin"]):
            vc = g.oracle_label.value_counts(normalize=True)

            bin_rows.append(
                {
                    "variant": v,
                    "s_target": s,
                    "bin": b,
                    "pairs": len(g),
                    "majority": vc.index[0],
                    "majority_share": round(float(vc.iloc[0]), 3),
                    **{
                        f"share_{m}": round(float(vc.get(m, 0)), 3)
                        for m in METHODS
                    },
                }
            )

        for (s, lv), g in ds.groupby(["s_target", "level"]):
            vc = g.oracle_label.value_counts(normalize=True)

            level_rows.append(
                {
                    "variant": v,
                    "s_target": s,
                    "level": lv,
                    "pairs": len(g),
                    **{
                        f"share_{m}": round(float(vc.get(m, 0)), 3)
                        for m in METHODS
                    },
                }
            )

        ig, pval, perm = info_gain(
            ds.oracle_label.values,
            ds.s_target.values,
            ds.bin.values,
            args.n_perm,
            rng,
        )

        n_mixed = int(sh.mixed.sum())

        report["variants"][v] = {
            "safe_pairs": int(len(ds)),
            "unsafe_pairs": int(len(d) - len(ds)),
            "buckets_with_no_backend_above_70pct": n_mixed,
            "mixed_buckets": [
                pct(s) + "%"
                for s in sh.index[sh.mixed]
            ],
            "H_W_given_s_bits": round(
                cond_entropy(
                    ds.oracle_label.values,
                    ds.s_target.values,
                ),
                4,
            ),
            "H_W_given_s_bin_bits": round(
                cond_entropy(
                    ds.oracle_label.values,
                    ds.s_target.values,
                    ds.bin.values,
                ),
                4,
            ),
            "IG_bits": round(ig, 4),
            "IG_perm_mean_bits": round(float(perm.mean()), 4),
            "p_value": round(pval, 4),
            "H1_supported": bool(
                n_mixed >= 2 and ig > 0 and pval < 0.05
            ),
        }

    pd.DataFrame(share_rows).round(3).to_csv(
        f"{out}/winner_share.csv",
        index=False,
    )

    pd.DataFrame(bin_rows).to_csv(
        f"{out}/winner_by_bin.csv",
        index=False,
    )

    pd.DataFrame(level_rows).to_csv(
        f"{out}/winner_by_level.csv",
        index=False,
    )

    lat_curves = lab.melt(
        id_vars=["attr_variant", "s_target", "bin"],
        value_vars=[f"lat_{m}" for m in METHODS],
        var_name="method",
        value_name="latency_ms",
    )

    lat_curves["method"] = lat_curves.method.str[4:]

    lc = (
        lat_curves.groupby(
            ["attr_variant", "s_target", "bin", "method"]
        )
        .latency_ms.median()
        .reset_index()
    )

    lc.to_csv(
        f"{out}/latency_by_bin.csv",
        index=False,
    )

    B = report["variants"].get("B", {})
    A = report["variants"].get("A", {})

    report["gate"] = (
        "H1 SUPPORTED on attribute B: train the planners (Phase 9 onward)."
        if B.get("H1_supported")
        else
        "H1 NOT supported on attribute B: report the negative result, "
        "still run the planners for completeness, and spend the remaining "
        "time on ablations."
    )

    report["control_A_IG_near_0"] = A.get("IG_bits")

    with open(f"{out}/h1_report.json", "w") as f:
        json.dump(report, f, indent=2)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch

    br = pd.DataFrame(bin_rows)

    for v in sorted(lab.attr_variant.unique()):
        fig, ax = plt.subplots(figsize=(10, 3.8))

        for xi, s_ in enumerate(SELS):
            for yi, b in enumerate(BINS):
                c = br[
                    (br.variant == v)
                    & np.isclose(br.s_target, s_)
                    & (br.bin == b)
                ]

                if not len(c):
                    ax.add_patch(
                        plt.Rectangle(
                            (xi, yi),
                            1,
                            1,
                            color="white",
                            ec="#ddd",
                        )
                    )
                    continue

                c = c.iloc[0]

                ax.add_patch(
                    plt.Rectangle(
                        (xi, yi),
                        1,
                        1,
                        color=COLORS[c.majority],
                        alpha=0.25 + 0.6 * c.majority_share,
                        ec="white",
                    )
                )

                ax.text(
                    xi + 0.5,
                    yi + 0.5,
                    f"{c.majority}\n{c.majority_share:.0%} (n={c.pairs})",
                    ha="center",
                    va="center",
                    fontsize=8,
                )

        ax.set(
            xlim=(0, len(SELS)),
            ylim=(0, 3),
            xticks=np.arange(len(SELS)) + 0.5,
            xticklabels=[pct(s_) + "%" for s_ in SELS],
            yticks=[0.5, 1.5, 2.5],
            yticklabels=[
                "low (< s)",
                "medium (s..5s)",
                "high (> 5s)",
            ],
            xlabel="selectivity",
            ylabel="oracle-local rate",
            title=(
                f"Attribute {v}: majority winner per cell "
                f"(IG = {report['variants'][v]['IG_bits']} bits, "
                f"p = {report['variants'][v]['p_value']})"
            ),
        )

        ax.legend(
            handles=[
                Patch(color=COLORS[m], label=m)
                for m in METHODS
            ],
            loc="upper left",
            bbox_to_anchor=(1.01, 1),
        )

        fig.tight_layout()
        fig.savefig(f"{out}/heatmap_{v}.png", dpi=130)
        plt.close(fig)

        fig, axes = plt.subplots(2, 3, figsize=(13, 7))

        for ax, s_ in zip(axes.flat, SELS):
            for m in METHODS:
                g = lc[
                    (lc.attr_variant == v)
                    & np.isclose(lc.s_target, s_)
                    & (lc.method == m)
                ]

                g = g.set_index("bin").reindex(BINS)

                ax.plot(
                    BINS,
                    g.latency_ms.values,
                    marker="o",
                    color=COLORS[m],
                    label=m,
                )

            ax.set(
                title=f"{v}, s = {pct(s_)}%",
                yscale="log",
                ylabel="median latency (ms)",
            )
            ax.grid(alpha=0.3)

        axes[0, 0].legend()

        fig.suptitle(
            f"Attribute {v}: latency against oracle-local-rate bin\n"
            "(crossings = where routing matters)"
        )

        fig.tight_layout()
        fig.savefig(
            f"{out}/latency_curves_{v}.png",
            dpi=120,
        )
        plt.close(fig)

    lines = [
        f"## Phase 8: H1 on {' + '.join(splits)}",
        "",
        f"Pairs: {len(lab)}. Rule: {report['rule']}.",
        "",
    ]

    sh_all = pd.DataFrame(share_rows)

    for v, r in report["variants"].items():
        lines += [
            f"### Attribute {v}",
            "",
            "- winner share per bucket (safe pairs):",
            "",
            "```",
            sh_all[sh_all.variant == v][
                ["s_target"]
                + METHODS
                + ["max_share", "mixed", "unsafe_pairs"]
            ]
            .round(3)
            .to_string(index=False),
            "```",
            "",
            (
                f"- buckets with no backend above 70%: "
                f"{r['buckets_with_no_backend_above_70pct']} "
                f"({', '.join(r['mixed_buckets']) or 'none'})"
            ),
            (
                f"- H(W | s) = {r['H_W_given_s_bits']} bits; "
                f"IG = {r['IG_bits']} bits "
                f"(permutation mean {r['IG_perm_mean_bits']}); "
                f"p = {r['p_value']}"
            ),
            f"- H1 supported: **{r['H1_supported']}**",
            "",
        ]

    lines += [
        "## Gate",
        "",
        report["gate"],
        "",
    ]

    with open(f"{out}/report.md", "w") as f:
        f.write("\n".join(lines))

    print("\n".join(lines))
    print(f"outputs in {out}/")


if __name__ == "__main__":
    main()

import argparse
import os
import sys
import time

import numpy as np
import pandas as pd
import yaml

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from bench_common import METHODS, SELS, git_commit, machine_info, pct, read_vecs, score_tag

MAIN_YAML = "configs/frozen_params.yaml"
MARKER = "results/bench/test_started.json"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--set", default="val")
    p.add_argument("--tag", default="sweep_val")
    p.add_argument("--recall", type=float, default=0.90, help="per-pair Recall@10 target")
    p.add_argument("--share", type=float, default=0.90, help="share of pairs that must reach it")
    p.add_argument("--out-yaml", default=MAIN_YAML)
    p.add_argument("--out-dir", default="results/bench/phase6")
    p.add_argument("--force", action="store_true", help="overwrite even after the first test-set run (don't)")
    args = p.parse_args()

    OUT = args.out_dir

    marker = (
        MARKER
        if os.path.normpath(args.out_yaml) == MAIN_YAML
        else f"results/bench/test_started_{os.path.splitext(os.path.basename(args.out_yaml))[0]}.json"
    )

    if os.path.exists(marker) and not args.force:
        sys.exit(
            f"ERROR: the test split has already been run with these frozen settings ({marker}); "
            "the plan allows no parameter changes after that."
        )

    os.makedirs(OUT, exist_ok=True)

    base = read_vecs("data/raw/sift/sift_base.fvecs")
    queries = read_vecs("data/raw/sift/sift_query.fvecs")

    pp = score_tag(
        args.tag,
        args.set,
        base,
        queries
    )

    pp.to_parquet(
        f"{OUT}/sweep_per_pair.parquet",
        index=False
    )

    pp["ok"] = pp.recall_tie >= args.recall

    s = (
        pp.groupby(
            ["variant", "s_target", "method", "ef"]
        )
        .agg(
            pairs=("ok", "size"),
            share_ok=("ok", "mean"),
            recall_mean=("recall_tie", "mean"),
            lat_p50_ms=(
                "latency_us",
                lambda x: np.median(x) / 1000
            ),
            lat_mean_ms=(
                "latency_us",
                lambda x: x.mean() / 1000
            ),
            setup_mean_ms=(
                "filter_setup_us",
                lambda x: x.mean() / 1000
            ),
            ndis_mean=("ndis", "mean")
        )
        .reset_index()
    )

    s.round(5).to_csv(
        f"{OUT}/sweep_summary.csv",
        index=False
    )

    rows = []

    for (v, sel, m), g in s.groupby(
        ["variant", "s_target", "method"]
    ):
        q = g[g.share_ok >= args.share]

        if len(q):
            best = q.sort_values(
                ["lat_p50_ms", "ef"]
            ).iloc[0]
            unreliable = False
        else:
            best = g.sort_values(
                "ef"
            ).iloc[-1]
            unreliable = True

        rows.append(
            {
                "variant": v,
                "s_target": sel,
                "method": m,
                "ef": int(best.ef),
                "unreliable": unreliable,
                "share_ok": round(
                    float(best.share_ok),
                    4
                ),
                "recall_mean": round(
                    float(best.recall_mean),
                    4
                ),
                "lat_p50_ms": round(
                    float(best.lat_p50_ms),
                    4
                ),
                "pairs": int(best.pairs)
            }
        )

    t = pd.DataFrame(rows)

    t.to_csv(
        f"{OUT}/tuning_table.csv",
        index=False
    )

    frozen = {
        "created": time.strftime(
            "%Y-%m-%d %H:%M:%S"
        ),
        "commit": git_commit("."),
        "machine": machine_info(),
        "rule": (
            f"cheapest ef (lowest median latency) with >= "
            f"{args.share:.0%} of validation pairs at "
            f"Recall@10 >= {args.recall}; else largest ef, unreliable"
        ),
        "ladder": sorted(
            int(e)
            for e in s.ef.unique()
        ),
        "tuned_on": f"{args.set} ({args.tag})",
        "params": {}
    }

    for r in rows:
        frozen["params"].setdefault(
            r["variant"],
            {}
        ).setdefault(
            pct(r["s_target"]),
            {}
        )[r["method"]] = {
            "ef": r["ef"],
            "unreliable": r["unreliable"],
            "share_ok": r["share_ok"],
            "lat_p50_ms": r["lat_p50_ms"]
        }

    os.makedirs(
        os.path.dirname(args.out_yaml),
        exist_ok=True
    )

    with open(args.out_yaml, "w") as f:
        yaml.safe_dump(
            frozen,
            f,
            sort_keys=False
        )

    pd.set_option(
        "display.width",
        160
    )

    wide = (
        t.assign(
            cell=lambda d:
            d.ef.astype(str)
            + np.where(
                d.unreliable,
                " (unrel.)",
                ""
            )
        )
        .pivot_table(
            index=[
                "variant",
                "s_target"
            ],
            columns="method",
            values="cell",
            aggfunc="first"
        )
    )

    print(
        wide[
            [
                m
                for m in METHODS
                if m in wide.columns
            ]
        ].to_string()
    )

    print(
        f"\nunreliable (backend, bucket) cells: "
        f"{int(t.unreliable.sum())} of {len(t)}"
    )

    print(
        f"wrote {args.out_yaml} (commit it), "
        f"{OUT}/tuning_table.csv, "
        f"{OUT}/sweep_summary.csv"
    )

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    colors = {
        "hnsw_post": "#1f77b4",
        "acorn": "#d62728",
        "irange": "#2ca02c"
    }

    for v in sorted(
        s.variant.unique()
    ):
        fig, axes = plt.subplots(
            2,
            3,
            figsize=(14, 8),
            sharey=True
        )

        for ax, sel in zip(
            axes.flat,
            SELS
        ):
            for m in METHODS:
                g = s[
                    (s.variant == v)
                    & np.isclose(
                        s.s_target,
                        sel
                    )
                    & (s.method == m)
                ].sort_values("ef")

                if not len(g):
                    continue

                ax.plot(
                    g.lat_p50_ms,
                    g.share_ok,
                    marker="o",
                    ms=3,
                    color=colors[m],
                    label=m
                )

                c = t[
                    (t.variant == v)
                    & np.isclose(
                        t.s_target,
                        sel
                    )
                    & (t.method == m)
                ].iloc[0]

                cg = g[
                    g.ef == c.ef
                ].iloc[0]

                ax.scatter(
                    [cg.lat_p50_ms],
                    [cg.share_ok],
                    s=120,
                    facecolors="none",
                    edgecolors=colors[m],
                    linewidths=2
                )

            ax.axhline(
                args.share,
                color="k",
                ls="--",
                lw=0.8
            )

            ax.set(
                xscale="log",
                title=f"{v}, s = {pct(sel)}%",
                xlabel="median latency (ms)"
            )

            ax.grid(alpha=0.3)

        for ax in axes[:, 0]:
            ax.set_ylabel(
                f"share of pairs with Recall@10 >= {args.recall}"
            )

        axes[0, 0].legend()

        fig.suptitle(
            f"Phase 6 sweep, attribute {v} "
            "(circles = frozen setting)"
        )

        fig.tight_layout()

        fig.savefig(
            f"{OUT}/sweep_curves_{v}.png",
            dpi=120
        )

        plt.close(fig)


if __name__ == "__main__":
    main()

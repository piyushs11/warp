import argparse
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from bench_common import METHODS

OUT = "results/processed/labels"


def label_pairs(raw, recall=0.90, tie=0.03):
    lat = raw.pivot_table(
        index="gid",
        columns="method",
        values="latency_ms"
    ).reindex(columns=METHODS)

    rec = raw.pivot_table(
        index="gid",
        columns="method",
        values="recall_at_10"
    ).reindex(columns=METHODS)

    keep = [
        "pair_id",
        "base_qid",
        "split",
        "attr_variant",
        "s_target",
        "level",
        "n_pass_exact"
    ]

    out = (
        raw.drop_duplicates("gid")
        .set_index("gid")[keep]
        .copy()
    )

    safe = rec >= recall
    lat_safe = lat.where(safe)
    best = lat_safe.min(axis=1)
    srt = np.sort(lat_safe.values, axis=1)

    out["oracle_label"] = (
        lat_safe.fillna(np.inf)
        .idxmin(axis=1)
        .where(best.notna(), "UNSAFE")
    )

    in_set = lat_safe.le(best * (1 + tie), axis=0)
    names = np.array(METHODS)

    out["oracle_set"] = [
        ",".join(names[r]) if r.any() else "UNSAFE"
        for r in in_set.values
    ]

    out["safe_methods"] = [
        ",".join(names[r])
        for r in safe.values
    ]

    out["n_safe"] = safe.sum(axis=1)
    out["T_oracle_ms"] = best

    out["gap_ms"] = np.where(
        out.n_safe >= 2,
        srt[:, 1] - srt[:, 0],
        np.nan
    )

    out["fastest_any"] = lat.idxmin(axis=1)

    for m in METHODS:
        out[f"lat_{m}"] = lat[m]
        out[f"rec_{m}"] = rec[m]

    return out.reset_index()


def self_test():
    rows = []

    for gid, vals in [
        (1, [(2, 0.7), (5, 0.9), (4, 1.0)]),
        (2, [(9, 1.0), (4.0, 1.0), (4.1, 0.9)]),
        (3, [(1, 0.5), (2, 0.8), (3, 0.6)])
    ]:
        for m, (l, r) in zip(METHODS, vals):
            rows.append({
                "gid": gid,
                "method": m,
                "latency_ms": l,
                "recall_at_10": r,
                "pair_id": gid,
                "base_qid": 0,
                "split": "x",
                "attr_variant": "B",
                "s_target": 0.01,
                "level": "easy",
                "n_pass_exact": 1
            })

    t = label_pairs(pd.DataFrame(rows)).set_index("gid")

    assert (
        t.loc[1, "oracle_label"] == "irange"
        and t.loc[1, "oracle_set"] == "irange"
    )

    assert (
        t.loc[1, "safe_methods"] == "acorn,irange"
        and t.loc[1, "T_oracle_ms"] == 4
    )

    assert (
        t.loc[2, "oracle_label"] == "acorn"
        and t.loc[2, "oracle_set"] == "acorn,irange"
    )

    assert abs(t.loc[2, "gap_ms"] - 0.1) < 1e-9

    assert (
        t.loc[3, "oracle_label"] == "UNSAFE"
        and t.loc[3, "oracle_set"] == "UNSAFE"
        and t.loc[3, "n_safe"] == 0
    )

    print(
        "self-test passed: worked example -> irange; "
        "3% tie -> acorn,irange; no safe backend -> UNSAFE"
    )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--splits", default="train,val,test")
    p.add_argument("--raw", default="results/raw")
    p.add_argument("--recall", type=float, default=0.90)
    p.add_argument("--tie", type=float, default=0.03)
    args = p.parse_args()

    self_test()
    os.makedirs(OUT, exist_ok=True)

    summ = []

    for split in args.splits.split(","):
        raw = pd.concat(
            [
                pd.read_parquet(
                    f"{args.raw}/{v}_{split}.parquet"
                )
                for v in "AB"
            ],
            ignore_index=True
        )

        n_m = raw.groupby("gid").method.nunique()

        if (n_m != len(METHODS)).any():
            sys.exit(
                f"ERROR: {split}: "
                f"{int((n_m != len(METHODS)).sum())} "
                "pairs lack a backend; rerun Phase 7"
            )

        lab = label_pairs(
            raw,
            args.recall,
            args.tie
        )

        lab.to_parquet(
            f"{OUT}/labels_{split}.parquet",
            index=False
        )

        for (v, s), g in lab.groupby(
            ["attr_variant", "s_target"]
        ):
            vc = g.oracle_label.value_counts()

            summ.append({
                "split": split,
                "variant": v,
                "s_target": s,
                "pairs": len(g),
                **{
                    m: int(vc.get(m, 0))
                    for m in METHODS
                },
                "UNSAFE": int(vc.get("UNSAFE", 0)),
                "tie_share": round(
                    float(
                        (
                            g.oracle_set.str.count(",") > 0
                        ).mean()
                    ),
                    3
                ),
                "median_T_oracle_ms": round(
                    float(g.T_oracle_ms.median()),
                    4
                )
            })

        print(
            f"{split}: {len(lab)} pairs, "
            f"UNSAFE "
            f"{int((lab.oracle_label == 'UNSAFE').sum())}, "
            f"labels "
            f"{lab.oracle_label.value_counts().to_dict()}"
        )

    s = pd.DataFrame(summ)

    s.to_csv(
        f"{OUT}/label_summary.csv",
        index=False
    )

    if "val" in args.splits.split(","):
        val = pd.read_parquet(
            f"{OUT}/labels_val.parquet"
        )

        rates = (
            val.groupby(
                ["attr_variant", "s_target"]
            )[
                [f"rec_{m}" for m in METHODS]
            ]
            .agg(
                lambda x: float(
                    (x >= args.recall).mean()
                )
            )
            .rename(
                columns=lambda c: c[4:]
            )
            .reset_index()
        )

        rates.round(4).to_csv(
            f"{OUT}/safety_rates_val.csv",
            index=False
        )

        fb = rates.assign(
            fallback=rates[METHODS].idxmax(axis=1),
            fallback_rate=rates[METHODS].max(axis=1)
        )

        fb[
            [
                "attr_variant",
                "s_target",
                "fallback",
                "fallback_rate"
            ]
        ].to_csv(
            f"{OUT}/fallback_backend.csv",
            index=False
        )

        print(
            "\nfallback backend per bucket "
            "(highest validation safety rate):"
        )

        print(
            fb[
                [
                    "attr_variant",
                    "s_target",
                    "fallback",
                    "fallback_rate"
                ]
            ]
            .round(3)
            .to_string(index=False)
        )

    pd.set_option("display.width", 160)

    print("\nlabel counts per bucket:")
    print(s.to_string(index=False))
    print(f"\noutputs in {OUT}/")


if __name__ == "__main__":
    main()

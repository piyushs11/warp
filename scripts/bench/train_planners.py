import argparse
import hashlib
import itertools
import json
import os
import sys
import time

import joblib
import numpy as np
import pandas as pd

from sklearn.tree import (
    DecisionTreeClassifier,
    export_text,
    plot_tree
)

sys.path.insert(
    0,
    os.path.dirname(
        os.path.abspath(__file__)
    )
)

import make_features

from policy_eval import (
    ALL_METHODS,
    FEATURES_A,
    FEATURES_B,
    FEATURES_BSTAR,
    fallback_map,
    mean_regret,
    penalized_latency,
    relabel
)

assert (
    FEATURES_A
    == make_features.FEATURES_A
    and FEATURES_B
    == make_features.FEATURES_B
)

PLANNERS = {
    "A": (
        FEATURES_A,
        "plan_cost_A_ms"
    ),
    "B": (
        FEATURES_B,
        "plan_cost_B_ms"
    ),
    "Bstar": (
        FEATURES_BSTAR,
        "plan_cost_B_ms"
    )
}

DEPTHS = [2, 3, 4, 5]
LEAVES = [20, 50, 100]


def sha256(path):
    return hashlib.sha256(
        open(path, "rb").read()
    ).hexdigest()


def weights(
    t,
    lab,
    methods,
    fb
):
    w = (
        lab.o_gap
        .to_numpy(float)
        .copy()
    )

    single = (
        lab.o_nsafe.to_numpy()
        == 1
    )

    if single.any():
        alt = np.full(
            len(t),
            np.inf
        )

        for m in methods:
            e2e, _ = (
                penalized_latency(
                    t,
                    np.full(
                        len(t),
                        m
                    ),
                    np.zeros(
                        len(t)
                    ),
                    fb
                )
            )

            alt = np.where(
                lab.o_label.to_numpy()
                == m,
                alt,
                np.minimum(
                    alt,
                    e2e
                )
            )

        w[single] = (
            alt
            - lab.o_T.to_numpy()
        )[single]

    w = np.nan_to_num(
        w,
        nan=0.0,
        posinf=0.0
    )

    return np.maximum(
        w,
        1e-6
    )


def fit(
    X,
    y,
    w,
    depth,
    leaf
):
    return DecisionTreeClassifier(
        max_depth=depth,
        min_samples_leaf=leaf,
        random_state=0
    ).fit(
        X,
        y,
        sample_weight=w
    )


def main():
    p = argparse.ArgumentParser()

    p.add_argument(
        "--features-dir",
        default=(
            "results/processed/"
            "features"
        )
    )

    p.add_argument(
        "--methods",
        default=",".join(
            ALL_METHODS
        )
    )

    p.add_argument(
        "--tag",
        default="main"
    )

    p.add_argument(
        "--regimes",
        default="A,B"
    )

    p.add_argument(
        "--n-boot",
        type=int,
        default=5
    )

    p.add_argument(
        "--force",
        action="store_true",
        help=(
            "retrain even after "
            "the test split was "
            "evaluated (don't)"
        )
    )

    args = p.parse_args()

    methods = (
        args.methods.split(",")
    )

    out_root = (
        f"results/planners/"
        f"{args.tag}"
    )

    if (
        os.path.exists(
            f"{out_root}/"
            "test_evaluated.json"
        )
        and not args.force
    ):
        sys.exit(
            f"ERROR: {out_root} "
            "was already evaluated "
            "on test; planners are "
            "frozen."
        )

    os.makedirs(
        out_root,
        exist_ok=True
    )

    tr_all = pd.read_parquet(
        f"{args.features_dir}/"
        "planner_table_train.parquet"
    )

    va_all = pd.read_parquet(
        f"{args.features_dir}/"
        "planner_table_val.parquet"
    )

    info = {
        "tag": args.tag,
        "created": time.strftime(
            "%Y-%m-%d %H:%M:%S"
        ),
        "features_dir":
            args.features_dir,
        "methods": methods,
        "grid": {
            "max_depth": DEPTHS,
            "min_samples_leaf":
                LEAVES
        },
        "regimes": {}
    }

    grid_rows = []

    import matplotlib

    matplotlib.use("Agg")

    import matplotlib.pyplot as plt

    for reg in (
        args.regimes.split(",")
    ):
        tr = tr_all[
            tr_all.attr_variant
            == reg
        ].reset_index(
            drop=True
        )

        va = va_all[
            va_all.attr_variant
            == reg
        ].reset_index(
            drop=True
        )

        fb, _ = fallback_map(
            va,
            methods
        )

        ltr = relabel(
            tr,
            methods
        )

        lva = relabel(
            va,
            methods
        )

        keep = (
            ltr.o_label
            != "UNSAFE"
        ).to_numpy()

        w = weights(
            tr,
            ltr,
            methods,
            fb
        )

        y = (
            ltr.o_label
            .to_numpy()
        )

        D = (
            f"{out_root}/"
            f"{reg}"
        )

        os.makedirs(
            D,
            exist_ok=True
        )

        reg_info = {
            "train_pairs":
                int(
                    keep.sum()
                ),
            "train_unsafe_dropped":
                int(
                    (~keep).sum()
                ),
            "train_label_counts":
                pd.Series(
                    y[keep]
                )
                .value_counts()
                .to_dict(),
            "fallback_ranking": {
                f"{v} {s}": m
                for (v, s), m
                in fb.items()
            },
            "planners": {}
        }

        reg_info["val_fixed"] = {
            m: round(
                mean_regret(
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
                ),
                4
            )
            for m in methods
        }

        for name, (
            feats,
            cost_col
        ) in PLANNERS.items():

            Xtr = (
                tr[feats]
                .to_numpy(float)
            )

            Xva = (
                va[feats]
                .to_numpy(float)
            )

            best = None

            for depth, leaf in (
                itertools.product(
                    DEPTHS,
                    LEAVES
                )
            ):
                clf = fit(
                    Xtr[keep],
                    y[keep],
                    w[keep],
                    depth,
                    leaf
                )

                r = mean_regret(
                    va,
                    lva,
                    clf.predict(Xva),
                    va[
                        cost_col
                    ].to_numpy(),
                    fb
                )

                grid_rows.append({
                    "regime": reg,
                    "planner": name,
                    "max_depth":
                        depth,
                    "min_samples_leaf":
                        leaf,
                    "val_mean_regret":
                        r,
                    "n_leaves":
                        clf.get_n_leaves()
                })

                key = (
                    round(r, 6),
                    depth,
                    -leaf
                )

                if (
                    best is None
                    or key < best[0]
                ):
                    best = (
                        key,
                        depth,
                        leaf,
                        clf,
                        r
                    )

            (
                _,
                depth,
                leaf,
                clf,
                r
            ) = best

            path = (
                f"{D}/"
                f"{name}.joblib"
            )

            joblib.dump(
                clf,
                path
            )

            used = sorted({
                feats[i]
                for i
                in clf.tree_.feature
                if i >= 0
            })

            is_leaf = (
                clf.tree_.feature
                < 0
            )

            picks = sorted({
                str(c)
                for c in (
                    clf.classes_[
                        clf.tree_
                        .value[
                            is_leaf,
                            0
                        ]
                        .argmax(
                            axis=1
                        )
                    ]
                )
            })

            with open(
                f"{D}/"
                f"{name}_tree.txt",
                "w"
            ) as f:
                f.write(
                    export_text(
                        clf,
                        feature_names=
                            feats
                    )
                )

            fig, ax = (
                plt.subplots(
                    figsize=(
                        min(
                            4
                            + 2.2
                            * clf
                            .get_n_leaves(),
                            40
                        ),
                        2.5
                        + 1.6
                        * clf
                        .get_depth()
                    )
                )
            )

            plot_tree(
                clf,
                feature_names=feats,
                class_names=list(
                    clf.classes_
                ),
                filled=True,
                impurity=False,
                proportion=True,
                fontsize=8,
                ax=ax
            )

            ax.set_title(
                f"Planner {name}, "
                f"trained on {reg} "
                f"(depth {depth}, "
                f"min leaf {leaf}); "
                "validation mean "
                f"regret {r:.4f}"
            )

            fig.savefig(
                f"{D}/"
                f"{name}_tree.png",
                dpi=110,
                bbox_inches="tight"
            )

            plt.close(fig)

            boots = []

            qids = (
                tr.base_qid
                .unique()
            )

            for i in range(
                args.n_boot
            ):
                rng = (
                    np.random
                    .default_rng(
                        100 + i
                    )
                )

                pick = rng.choice(
                    qids,
                    len(qids),
                    replace=True
                )

                cnt = (
                    pd.Series(pick)
                    .value_counts()
                )

                mult = (
                    tr.base_qid
                    .map(cnt)
                    .fillna(0)
                    .to_numpy()
                )

                bclf = fit(
                    Xtr[keep],
                    y[keep],
                    (
                        w * mult
                    )[keep],
                    depth,
                    leaf
                )

                bp = (
                    f"{D}/"
                    f"{name}_boot"
                    f"{i}.joblib"
                )

                joblib.dump(
                    bclf,
                    bp
                )

                boots.append({
                    "file": bp,
                    "sha256":
                        sha256(bp)
                })

            reg_info[
                "planners"
            ][name] = {
                "features": feats,
                "plan_cost":
                    cost_col,
                "max_depth":
                    depth,
                "min_samples_leaf":
                    leaf,
                "val_mean_regret":
                    round(r, 4),
                "n_leaves":
                    int(
                        clf.get_n_leaves()
                    ),
                "features_used":
                    used,
                "uses_local_signal":
                    any(
                        f
                        != "log10_sigma_g"
                        for f in used
                    ),
                "leaf_choices":
                    picks,
                "classes":
                    list(
                        clf.classes_
                    ),
                "file": path,
                "sha256":
                    sha256(path),
                "bootstraps":
                    boots
            }

            print(
                f"[{reg}] "
                f"Planner {name:5s}: "
                f"depth {depth}, "
                f"min leaf {leaf}, "
                f"{clf.get_n_leaves()} "
                "leaves, "
                "val mean regret "
                f"{r:.4f}, "
                f"splits on {used}, "
                "leaves choose "
                f"{picks}"
            )

        print(
            f"[{reg}] "
            "fixed backends, "
            "val mean regret: "
            f"{reg_info['val_fixed']}"
        )

        info["regimes"][
            reg
        ] = reg_info

    (
        pd.DataFrame(
            grid_rows
        )
        .round(5)
        .to_csv(
            f"{out_root}/"
            "grid.csv",
            index=False
        )
    )

    with open(
        f"{out_root}/"
        "planners.json",
        "w"
    ) as f:
        json.dump(
            info,
            f,
            indent=2,
            default=str
        )

    for reg, ri in (
        info["regimes"]
        .items()
    ):
        b = (
            ri["planners"]["B"]
        )

        if (
            len(
                b["leaf_choices"]
            )
            == 1
        ):
            msg = (
                "always picks "
                f"{b['leaf_choices'][0]}"
                ": its splits change "
                "no choice, so it is "
                "A plus a probe"
            )
        else:
            msg = (
                "splits on "
                "sigma_l / rho"
                if b[
                    "uses_local_signal"
                ]
                else
                "NEVER splits on "
                "sigma_l / rho"
            )

        print(
            f"H2 shortcut ({reg}): "
            f"Planner B {msg}"
        )

    print(
        "frozen planners in "
        f"{out_root}/ "
        "(commit planners.json, "
        "grid.csv, *_tree.*; "
        "keep the .joblib files)"
    )


if __name__ == "__main__":
    main()

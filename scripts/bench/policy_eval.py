import numpy as np
import pandas as pd

RECALL, TIE = 0.90, 0.03
ALL_METHODS = ["hnsw_post", "acorn", "irange"]
FEATURES_A = ["log10_sigma_g"]
FEATURES_B = ["log10_sigma_g", "sigma_l", "rho"]
FEATURES_BSTAR = ["log10_sigma_g", "diag_local_rate_oracle", "diag_rho_oracle"]


def relabel(t, methods=ALL_METHODS, recall=RECALL, tie=TIE):
    lat = t[[f"lat_{m}" for m in methods]].to_numpy(float)
    rec = t[[f"rec_{m}" for m in methods]].to_numpy(float)

    safe = rec >= recall
    ls = np.where(safe, lat, np.inf)

    best = ls.min(axis=1)
    has = np.isfinite(best)

    names = np.array(methods)

    out = pd.DataFrame(index=t.index)

    out["o_label"] = np.where(
        has,
        names[ls.argmin(axis=1)],
        "UNSAFE"
    )

    in_set = safe & (
        ls <= best[:, None] * (1 + tie)
    )

    out["o_set"] = [
        ",".join(names[r])
        if r.any()
        else "UNSAFE"
        for r in in_set
    ]

    out["o_T"] = np.where(
        has,
        best,
        np.nan
    )

    out["o_nsafe"] = safe.sum(axis=1)

    srt = np.sort(ls, axis=1)

    second = (
        srt[:, 1]
        if len(methods) > 1
        else np.full(len(t), np.inf)
    )

    with np.errstate(invalid="ignore"):
        out["o_gap"] = np.where(
            has & np.isfinite(second),
            second - best,
            np.nan
        )

    return out


def fallback_map(
    val,
    methods=ALL_METHODS,
    recall=RECALL
):
    rates = (
        val.groupby(
            ["attr_variant", "s_target"]
        )[
            [f"rec_{m}" for m in methods]
        ]
        .agg(
            lambda x:
                float((x >= recall).mean())
        )
    )

    rates.columns = methods

    return {
        k: list(
            rates.loc[k]
            .sort_values(
                ascending=False,
                kind="stable"
            )
            .index
        )
        for k in rates.index
    }, rates


def penalized_latency(
    t,
    choice,
    plan_cost,
    fb,
    recall=RECALL
):
    choice = np.asarray(choice)

    lat = np.empty(len(t))
    rec = np.empty(len(t))

    for m in np.unique(choice):
        r = choice == m

        lat[r] = (
            t[f"lat_{m}"]
            .to_numpy(float)[r]
        )

        rec[r] = (
            t[f"rec_{m}"]
            .to_numpy(float)[r]
        )

    viol = rec < recall

    ranks = np.array([
        fb[(v, s)]
        for v, s in zip(
            t.attr_variant,
            t.s_target
        )
    ])

    ranks = np.array([
        r[r != c]
        for r, c in zip(
            ranks,
            choice
        )
    ])

    extra = np.zeros(len(t))
    pending = viol.copy()

    for k in range(
        ranks.shape[1]
    ):
        mk = ranks[:, k]

        for m in np.unique(mk):
            r = (
                pending
                & (mk == m)
            )

            extra[r] += (
                t[f"lat_{m}"]
                .to_numpy(float)[r]
            )

            pending[r] = (
                t[f"rec_{m}"]
                .to_numpy(float)[r]
                < recall
            )

    e2e = (
        np.asarray(
            plan_cost,
            float
        )
        + lat
        + extra
    )

    return e2e, viol


def score(
    t,
    lab,
    choice,
    plan_cost,
    fb
):
    e2e, viol = penalized_latency(
        t,
        choice,
        plan_cost,
        fb
    )

    ok = (
        lab.o_label.to_numpy()
        != "UNSAFE"
    )

    regret = np.where(
        ok,
        (
            e2e
            - lab.o_T.to_numpy()
        )
        / lab.o_T.to_numpy(),
        np.nan
    )

    correct = (
        np.array([
            c in s.split(",")
            for c, s in zip(
                choice,
                lab.o_set
            )
        ])
        & ok
    )

    return pd.DataFrame(
        {
            "e2e_ms": e2e,
            "violated": viol,
            "regret": regret,
            "correct": correct,
            "safe_pair": ok
        },
        index=t.index
    )


def summary(sc):
    s = sc[
        sc.safe_pair
    ]

    return {
        "pairs": int(len(s)),
        "mean_regret":
            float(
                s.regret.mean()
            ),
        "median_regret":
            float(
                s.regret.median()
            ),
        "p95_regret":
            float(
                np.percentile(
                    s.regret,
                    95
                )
            ),
        "plan_accuracy":
            float(
                s.correct.mean()
            ),
        "violation_rate":
            float(
                s.violated.mean()
            ),
        "mean_e2e_ms":
            float(
                s.e2e_ms.mean()
            ),
        "qps":
            float(
                1000
                / s.e2e_ms.mean()
            )
    }


def mean_regret(
    t,
    lab,
    choice,
    plan_cost,
    fb
):
    return summary(
        score(
            t,
            lab,
            choice,
            plan_cost,
            fb
        )
    )["mean_regret"]


def cluster_bootstrap(
    values_by_policy,
    qid,
    n=10_000,
    seed=0
):
    qid = np.asarray(qid)

    uq, inv = np.unique(
        qid,
        return_inverse=True
    )

    rng = np.random.default_rng(
        seed
    )

    counts = rng.multinomial(
        len(uq),
        np.full(
            len(uq),
            1 / len(uq)
        ),
        size=n
    ).astype(np.float64)

    out = {}

    for name, v in (
        values_by_policy.items()
    ):
        v = np.asarray(
            v,
            float
        )

        m = ~np.isnan(v)

        s = np.bincount(
            inv[m],
            weights=v[m],
            minlength=len(uq)
        )

        c = np.bincount(
            inv[m],
            minlength=len(uq)
        ).astype(float)

        out[name] = (
            counts @ s
        ) / np.maximum(
            counts @ c,
            1
        )

    return out

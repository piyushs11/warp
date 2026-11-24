import argparse
import glob
import json
import os
import shutil
import sys

import numpy as np
import pandas as pd
import yaml

sys.path.insert(
    0,
    os.path.dirname(
        os.path.abspath(__file__)
    )
)

from bench_common import (
    METHODS,
    RUNS,
    SETS,
    parse_cores,
    parse_group,
    pct,
    run_job,
    run_pool,
)


def main():
    p = argparse.ArgumentParser()

    p.add_argument(
        "--set",
        default="par500",
    )

    p.add_argument(
        "--frozen",
        default="configs/frozen_params.yaml",
    )

    p.add_argument(
        "--cores",
        default="2-3",
    )

    p.add_argument(
        "--fb",
        default=os.path.expanduser(
            os.environ.get(
                "FB",
                "~/FANNBench",
            )
        ),
    )

    p.add_argument(
        "--limit",
        type=float,
        default=0.05,
    )

    args = p.parse_args()

    info = json.load(
        open(
            "data/backends/inputs/inputs.json"
        )
    )

    cfg = {
        "M": 40,
        "efc": 1000,
        "gamma": 25,
        "mbeta": 64,
        "N": info["N"],
        "dim": info["dim"],
    }

    frozen = yaml.safe_load(
        open(args.frozen)
    )

    D = sorted(
        glob.glob(
            f"{SETS}/{args.set}/*/"
        )
    )[0].rstrip("/")

    g = os.path.basename(D)

    v, s, _ = parse_group(g)

    cores = parse_cores(
        args.cores
    )

    root = (
        f"{RUNS}/parallel_check"
    )

    shutil.rmtree(
        root,
        ignore_errors=True,
    )

    def job(m, out):
        return {
            "D": D,
            "v": v,
            "out": out,
            "method": m,
            "efs": [
                int(
                    frozen["params"][v][pct(s)][m]["ef"]
                )
            ],
            "rep": 1,
        }

    def serial(name):
        print(
            f"{name}: {g}, "
            f"one backend at a time "
            f"on core {cores[0]}"
        )

        for m in METHODS:
            st = run_job(
                job(
                    m,
                    f"{root}/{name}",
                ),
                cores[0],
                args.fb,
                cfg,
            )

            if st["rc"]:
                sys.exit(
                    f"serial run failed: {st}"
                )

    serial(
        "serial_1"
    )

    for m in METHODS:
        print(
            f"parallel: {m} plus "
            f"{len(cores) - 1} "
            f"background processes, "
            f"cores {cores}"
        )

        par_jobs = [
            job(
                m,
                f"{root}/parallel_{m}/main",
            )
        ] + [
            job(
                METHODS[k % 3],
                f"{root}/parallel_{m}/bg{k}",
            )
            for k in range(
                1,
                len(cores),
            )
        ]

        res = run_pool(
            par_jobs,
            cores,
            args.fb,
            cfg,
            f"{root}/jobs.log",
        )

        if any(
            r["rc"]
            for r in res
        ):
            sys.exit(
                "parallel run failed"
            )

    serial(
        "serial_2"
    )

    report = {
        "group": g,
        "cores": cores,
        "limit": args.limit,
        "methods": {},
    }

    for m in METHODS:
        ef = job(
            m,
            "",
        )["efs"][0]

        s1, s2 = (
            np.median(
                pd.read_csv(
                    f"{root}/serial_{i}/"
                    f"{m}.ef{ef}.r1.csv"
                ).latency_us
            )
            for i in (
                1,
                2,
            )
        )

        par = np.median(
            pd.read_csv(
                f"{root}/parallel_{m}/main/"
                f"{m}.ef{ef}.r1.csv"
            ).latency_us
        )

        ser = (
            s1 + s2
        ) / 2

        diff = float(
            par / ser - 1
        )

        noise = float(
            s2 / s1 - 1
        )

        report["methods"][m] = {
            "ef": ef,
            "serial_p50_us": [
                float(s1),
                float(s2),
            ],
            "parallel_p50_us":
                float(par),
            "relative_diff":
                round(
                    diff,
                    4,
                ),
            "serial_vs_serial":
                round(
                    noise,
                    4,
                ),
            "ok":
                abs(diff)
                < args.limit,
        }

        print(
            f"{m:10s} "
            f"ef={ef:<5d} "
            f"serial p50 "
            f"{s1:9.1f} / "
            f"{s2:9.1f} us  "
            f"parallel p50 "
            f"{par:9.1f} us  "
            f"diff {diff:+.1%} "
            f"(serial-vs-serial "
            f"{noise:+.1%})  "
            f"{'OK' if abs(diff) < args.limit else 'TOO BIG'}"
        )

    report["parallel_ok"] = all(
        x["ok"]
        for x in report[
            "methods"
        ].values()
    )

    os.makedirs(
        "results/bench/phase7",
        exist_ok=True,
    )

    with open(
        "results/bench/phase7/"
        "parallel_check.json",
        "w",
    ) as f:
        json.dump(
            report,
            f,
            indent=2,
        )

    print(
        "\nparallel runs OK for all splits"
        if report["parallel_ok"]
        else
        "\nparallel differs by >= 5%: "
        "run the TEST split with "
        "--cores <one core> "
        "(one process at a time)"
    )


if __name__ == "__main__":
    main()

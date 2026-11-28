import argparse
import glob
import hashlib
import json
import os
import sys
import time

import yaml

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from bench_common import (
    LADDER,
    METHODS,
    RUNS,
    SETS,
    git_commit,
    machine_info,
    parse_cores,
    parse_group,
    pct,
    run_pool,
)

MARKER = "results/bench/test_started.json"


def sha256(path):
    return hashlib.sha256(open(path, "rb").read()).hexdigest()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--set", required=True)
    p.add_argument("--sweep", action="store_true")
    p.add_argument("--efs", default=",".join(map(str, LADDER)))
    p.add_argument("--frozen", default=None)
    p.add_argument("--repeats", type=int, default=1)
    p.add_argument("--methods", default=",".join(METHODS))
    p.add_argument("--groups", default=None)
    p.add_argument("--cores", default="2-3")
    p.add_argument("--tag", default=None)
    p.add_argument("--fb", default=os.path.expanduser(os.environ.get("FB", "~/FANNBench")))
    p.add_argument("--M", type=int, default=40)
    p.add_argument("--efc", type=int, default=1000)
    p.add_argument("--gamma", type=int, default=25)
    p.add_argument("--mbeta", type=int, default=64)
    args = p.parse_args()

    if args.sweep == bool(args.frozen):
        sys.exit("choose exactly one of --sweep or --frozen")

    tag = args.tag or (f"sweep_{args.set}" if args.sweep else f"frozen_{args.set}")

    info = json.load(open("data/backends/inputs/inputs.json"))

    cfg = {
        "M": args.M,
        "efc": args.efc,
        "gamma": args.gamma,
        "mbeta": args.mbeta,
        "N": info["N"],
        "dim": info["dim"],
    }

    groups = sorted(
        os.path.basename(d.rstrip("/"))
        for d in glob.glob(f"{SETS}/{args.set}/*/")
    )

    if args.groups:
        groups = [g for g in groups if g in args.groups.split(",")]

    if not groups:
        sys.exit(f"no groups in {SETS}/{args.set}/ (run make_sets.py)")

    frozen = None

    if args.frozen:
        frozen = yaml.safe_load(open(args.frozen))

        if any(parse_group(g)[2] == "test" for g in groups):
            h = sha256(args.frozen)
            marker = (
                MARKER
                if os.path.normpath(args.frozen) == "configs/frozen_params.yaml"
                else "results/bench/test_started_"
                + os.path.splitext(os.path.basename(args.frozen))[0]
                + ".json"
            )

            if os.path.exists(marker):
                m = json.load(open(marker))

                if m["frozen_sha256"] != h:
                    sys.exit(
                        f"ERROR: {args.frozen} changed after the first test-set run ({marker}). "
                        "The plan forbids that."
                    )
            else:
                os.makedirs(os.path.dirname(marker), exist_ok=True)

                json.dump(
                    {
                        "started": time.strftime("%Y-%m-%d %H:%M:%S"),
                        "frozen_sha256": h,
                        "frozen_commit": frozen.get("commit"),
                    },
                    open(marker, "w"),
                    indent=2,
                )

                print(f"first test-set run: frozen settings locked ({marker})")

    jobs = []

    for rep in range(1, args.repeats + 1):
        for g in groups:
            v, s, split = parse_group(g)

            D = f"{SETS}/{args.set}/{g}"
            out = f"{RUNS}/{tag}/{g}"

            for m in args.methods.split(","):
                if args.sweep:
                    efs = [int(e) for e in args.efs.split(",")]
                else:
                    efs = [int(frozen["params"][v][pct(s)][m]["ef"])]

                batches = [[e] for e in efs] if m == "hnsw_post" else [efs]

                for b in batches:
                    if all(
                        os.path.exists(f"{out}/{m}.ef{e}.r{rep}.csv")
                        for e in b
                    ):
                        continue

                    jobs.append(
                        {
                            "D": D,
                            "v": v,
                            "out": out,
                            "method": m,
                            "efs": b,
                            "rep": rep,
                            "size": json.load(open(f"{D}/set.json"))["n_pairs"]
                            * max(b),
                        }
                    )

        jobs.sort(key=lambda j: (j["rep"], -j["size"]))

    cores = parse_cores(args.cores)

    os.makedirs(f"{RUNS}/{tag}", exist_ok=True)

    run_info = {
        "tag": tag,
        "set": args.set,
        "started": time.strftime("%Y-%m-%d %H:%M:%S"),
        "machine": machine_info(),
        "commit": git_commit("."),
        "fannbench_commit": git_commit(args.fb),
        "cores": cores,
        "repeats": args.repeats,
        "sweep": args.sweep,
        "frozen_file": args.frozen,
        "frozen_sha256": sha256(args.frozen) if args.frozen else None,
        "build_params": cfg,
        "jobs": len(jobs),
    }

    with open(f"{RUNS}/{tag}/run_info.json", "w") as f:
        json.dump(run_info, f, indent=2)

    print(f"{tag}: {len(groups)} groups, {len(jobs)} jobs to run on cores {cores}")

    if not jobs:
        print("nothing to do (all results exist)")
        return

    t0 = time.time()

    res = run_pool(
        jobs,
        cores,
        args.fb,
        {k: cfg[k] for k in ("M", "efc", "gamma", "mbeta", "N", "dim")},
        f"{RUNS}/{tag}/jobs.log",
    )

    bad = [r for r in res if r["rc"] != 0]

    print(
        f"\n{len(res) - len(bad)} jobs ok, "
        f"{len(bad)} failed, "
        f"{time.time() - t0:.0f} s"
    )

    if bad:
        print("failed jobs (see the .log next to each result; rerun the same command to retry):")

        for r in bad:
            print(" ", r)

        sys.exit(1)


if __name__ == "__main__":
    main()

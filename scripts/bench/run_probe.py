import argparse
import glob
import json
import os
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from bench_common import IDX, IN, RUNS, SETS, parse_cores, strip_warm


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--sets", default="train,val,test")
    p.add_argument("--L", type=int, default=32)
    p.add_argument("--ef", type=int, default=32)
    p.add_argument("--cores", default="2-3")
    p.add_argument("--probe-bin", default="scripts/bench/probe")
    p.add_argument(
        "--index",
        default=f"{IDX}/hnsw_M40_efc1000.index"
    )
    p.add_argument(
        "--out-root",
        default=f"{RUNS}/probe"
    )
    args = p.parse_args()

    jobs = []

    for name in args.sets.split(","):
        for D in sorted(
            glob.glob(f"{SETS}/{name}/*/")
        ):
            D = D.rstrip("/")
            out = (
                f"{args.out_root}/"
                f"{os.path.basename(D)}"
            )

            if not os.path.exists(
                f"{out}/probe.csv"
            ):
                jobs.append((D, out))

    cores = parse_cores(args.cores)
    free = list(cores)
    lock = threading.Lock()

    print(
        f"probe: {len(jobs)} groups on cores "
        f"{cores} "
        f"(L={args.L}, efSearch={args.ef})"
    )

    def work(job):
        D, out = job

        meta = json.load(
            open(f"{D}/set.json")
        )

        v = meta["variant"]

        with lock:
            core = free.pop(0)

        try:
            os.makedirs(
                out,
                exist_ok=True
            )

            cmd = [
                "taskset",
                "-c",
                str(core),
                args.probe_bin,
                args.index,
                f"{D}/queries.fvecs",
                f"{D}/qrange.bin",
                f"{IN}/attr_{v}.bin",
                str(args.L),
                str(args.ef),
                f"{out}/probe.tmp.csv"
            ]

            t0 = time.time()

            with open(
                f"{out}/probe.log",
                "w"
            ) as f:
                rc = subprocess.run(
                    cmd,
                    stdout=f,
                    stderr=subprocess.STDOUT,
                    env=dict(
                        os.environ,
                        OMP_NUM_THREADS="1"
                    )
                ).returncode

            if (
                rc == 0
                and strip_warm(
                    f"{out}/probe.tmp.csv",
                    meta["n_warm"]
                )
                == meta["n_pairs"]
            ):
                os.replace(
                    f"{out}/probe.tmp.csv",
                    f"{out}/probe.csv"
                )
            else:
                rc = rc or -1

        finally:
            with lock:
                free.append(core)

        print(
            f"  "
            f"{'ok ' if rc == 0 else 'ERR'} "
            f"{os.path.basename(D)} "
            f"core={core} "
            f"{time.time() - t0:.1f}s",
            flush=True
        )

        return rc

    with ThreadPoolExecutor(
        max_workers=len(cores)
    ) as ex:
        rcs = list(
            ex.map(work, jobs)
        )

    bad = sum(
        1 for r in rcs if r
    )

    print(
        f"done: {len(jobs) - bad} ok, "
        f"{bad} failed"
        + (
            " (see probe.log; rerun to retry)"
            if bad
            else ""
        )
    )

    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()

import argparse
import glob
import json
import os
import re
import subprocess
import sys
import time

import pandas as pd


def run(cmd, env_out, log, timeout):
    env = dict(
        os.environ,
        PERQUERY_OUT=env_out,
        OMP_NUM_THREADS="1",
    )

    t0 = time.time()

    with open(log, "w") as f:
        f.write("$ " + " ".join(cmd) + "\n\n")
        f.flush()

        try:
            rc = subprocess.run(
                cmd,
                stdout=f,
                stderr=subprocess.STDOUT,
                env=env,
                timeout=timeout,
            ).returncode

        except subprocess.TimeoutExpired:
            f.write(
                f"\nTIMEOUT after {timeout} s\n"
            )
            rc = -9

    return rc, time.time() - t0


def program_recall(backend, log):
    txt = open(log).read()

    if backend == "hnsw":
        m = re.findall(
            r"recall@\d+:([0-9.]+)",
            txt,
        )

        e = re.findall(
            r"ef_search: (\d+)",
            txt,
        )

        return {
            int(e[0]): float(m[0])
        } if m and e else {}

    if backend == "acorn":
        return {
            int(e): float(r)
            for e, r in re.findall(
                r"efs:(\d+)\s*\n.*?recall@\d+:([0-9.]+)",
                txt,
            )
        }

    return {
        int(e): float(r)
        for e, r in re.findall(
            r"ef:(\d+), recall:([0-9.]+)",
            txt,
        )
    }


def main():
    p = argparse.ArgumentParser()

    p.add_argument(
        "--set",
        default="val50",
    )

    p.add_argument(
        "--efs",
        default="64,128,256",
        help="ef_search values, comma separated",
    )

    p.add_argument(
        "--backends",
        default="hnsw,acorn,irange",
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
        "--M",
        type=int,
        default=40,
    )

    p.add_argument(
        "--efc",
        type=int,
        default=1000,
    )

    p.add_argument(
        "--gamma",
        type=int,
        default=25,
    )

    p.add_argument(
        "--mbeta",
        type=int,
        default=64,
    )

    p.add_argument(
        "--k",
        type=int,
        default=10,
    )

    p.add_argument(
        "--core",
        type=int,
        default=None,
        help="pin each run to this CPU core (taskset)",
    )

    p.add_argument(
        "--base",
        default="data/raw/sift/sift_base.fvecs",
    )

    p.add_argument(
        "--timeout",
        type=int,
        default=7200,
    )

    args = p.parse_args()

    IN = "data/backends/inputs"
    IDX = "data/backends/index"

    info = json.load(
        open(f"{IN}/inputs.json")
    )

    N = info["N"]
    dim = info["dim"]

    set_dir = (
        f"data/backends/sets/{args.set}"
    )

    out_root = (
        f"results/phase5/runs/{args.set}"
    )

    efs = [
        int(e)
        for e in args.efs.split(",")
    ]

    exe = {
        "hnsw":
            f"{args.fb}/faiss/build/demos/hnsw_query",

        "acorn":
            f"{args.fb}/ACORN/build/demos/acorn_query",

        "irange":
            f"{args.fb}/iRangeGraph/build/tests/search",
    }

    idx = {
        "hnsw":
            f"{IDX}/hnsw_M{args.M}_efc{args.efc}.index",

        "acorn":
            f"{IDX}/acorn_M{args.M}_g{args.gamma}_Mb{args.mbeta}.index",

        "irange":
            f"{IDX}/irange_{{v}}_M{args.M}_efc{args.efc}",
    }

    for b in args.backends.split(","):
        if not os.path.exists(exe[b]):
            sys.exit(
                f"ERROR: {exe[b]} not found (Step 2)"
            )

        if b == "irange":
            need = [
                idx[b].format(v=v) + ".index"
                for v in "AB"
            ]
        else:
            need = [idx[b]]

        for f in need:
            if not os.path.exists(f):
                sys.exit(
                    f"ERROR: index {f} not found "
                    "(Step 4, or wrong "
                    "--M/--efc/--gamma/--mbeta)"
                )

    pin = (
        [
            "taskset",
            "-c",
            str(args.core),
        ]
        if args.core is not None
        else []
    )

    rows = []

    for D in sorted(
        glob.glob(
            f"{set_dir}/*_s*/"
        )
    ):
        grp = os.path.basename(
            D.rstrip("/")
        )

        v = grp.split("_")[0]

        nq = len(
            pd.read_csv(
                f"{D}/pairs.csv"
            )
        )

        out = (
            f"{out_root}/{grp}"
        )

        os.makedirs(
            out,
            exist_ok=True,
        )

        for b in args.backends.split(","):
            log = (
                f"{out}/{b}.log"
            )

            pq = (
                f"{out}/{b}"
            )

            for old in glob.glob(
                f"{pq}.efs*"
            ):
                os.remove(old)

            if b == "hnsw":
                for ef in efs:
                    cmd = pin + [
                        exe[b],
                        "sift1M",
                        str(N),
                        str(args.k),
                        "1",
                        args.base,
                        f"{D}/queries.fvecs",
                        f"{IN}/attr_{v}.json",
                        f"{D}/qrange.json",
                        f"{D}/gt.json",
                        idx[b],
                        str(ef),
                        str(dim),
                    ]

                    rc, sec = run(
                        cmd,
                        pq,
                        f"{out}/{b}.efs{ef}.log",
                        args.timeout,
                    )

                    rec = program_recall(
                        b,
                        f"{out}/{b}.efs{ef}.log",
                    )

                    rows.append({
                        "group": grp,
                        "backend": b,
                        "ef": ef,
                        "exit_code": rc,
                        "seconds": round(sec, 1),
                        "program_recall":
                            rec.get(ef),
                    })

                continue

            if b == "acorn":
                cmd = pin + [
                    exe[b],
                    "sift1M",
                    str(N),
                    str(args.gamma),
                    str(args.M),
                    str(args.mbeta),
                    str(args.k),
                    "1",
                    args.base,
                    f"{D}/queries.fvecs",
                    f"{IN}/attr_{v}.json",
                    f"{D}/qrange.json",
                    f"{D}/gt.json",
                    idx[b],
                    args.efs,
                    str(dim),
                ]

            else:
                base_idx = idx[b].format(
                    v=v
                )

                cmd = pin + [
                    exe[b],

                    "--data_path",
                    f"{IN}/base.bin",

                    "--query_path",
                    f"{D}/queries.bin",

                    "--attr_file",
                    f"{IN}/attr_{v}.bin",

                    "--range_saveprefix",
                    f"{D}/qrange.bin",

                    "--groundtruth_saveprefix",
                    f"{D}/gt.bin",

                    "--index_file",
                    f"{base_idx}.index",

                    "--result_saveprefix",
                    f"{out}/irange_summary_",

                    "--M",
                    str(args.M),

                    "--id2od_file",
                    f"{base_idx}.id2od",

                    "--N",
                    str(N),

                    "--Nq",
                    str(nq),

                    "--K",
                    str(args.k),

                    "--ef_search",
                    args.efs,
                ]

            rc, sec = run(
                cmd,
                pq,
                log,
                args.timeout,
            )

            rec = program_recall(
                b,
                log,
            )

            for ef in efs:
                rows.append({
                    "group": grp,
                    "backend": b,
                    "ef": ef,
                    "exit_code": rc,
                    "seconds": round(sec, 1),
                    "program_recall":
                        rec.get(ef),
                })

        done = [
            r
            for r in rows
            if r["group"] == grp
        ]

        print(
            f"{grp}: "
            + ", ".join(
                f"{r['backend']} "
                f"ef{r['ef']} "
                f"rc={r['exit_code']} "
                f"recall={r['program_recall']}"
                for r in done
            )
        )

    t = pd.DataFrame(rows)

    old_file = (
        f"{out_root}/program_recall.csv"
    )

    if os.path.exists(old_file):
        old = pd.read_csv(
            old_file
        )

        keep = ~old.set_index(
            ["group", "backend"]
        ).index.isin(
            t.set_index(
                ["group", "backend"]
            ).index
        )

        t = pd.concat(
            [
                old[keep],
                t,
            ],
            ignore_index=True,
        )

    t = (
        t.sort_values(
            [
                "group",
                "backend",
                "ef",
            ]
        )
        .reset_index(drop=True)
    )

    t.to_csv(
        old_file,
        index=False,
    )

    bad = t[
        t.exit_code != 0
    ]

    if len(bad):
        print(
            "\nFAILED runs "
            "(see the .log files):"
        )

        print(
            bad.to_string(
                index=False
            )
        )

        sys.exit(1)

    print(
        f"\nall runs finished "
        f"-> {out_root}/"
    )


if __name__ == "__main__":
    main()

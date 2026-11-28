import glob
import json
import os
import platform
import re
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', 'phase5'))

from p5common import load_workload, pct, read_vecs, write_bin, write_fvecs
from evaluate_recall import evaluate_recall

SELS = [0.001, 0.01, 0.05, 0.1, 0.25, 0.5]
LADDER = [16, 32, 64, 128, 256, 512, 1024, 2048]
METHODS = ['hnsw_post', 'acorn', 'irange']
K = 10
IN = 'data/backends/inputs'
IDX = os.environ.get('BENCH_IDX_DIR', 'data/backends/index')
SETS = 'data/bench/sets'
RUNS = 'results/bench/runs'


def load_workload_full(proj='.'):
    wl, src, _ = load_workload(proj)
    lr = np.full(len(wl), np.nan)
    w1 = [os.path.join(proj, f'data/workload/workload_{v}.parquet') for v in 'AB']

    if all(os.path.exists(p) for p in w1):
        parts = [pd.read_parquet(p) for p in w1]
        col = [
            d['local_rate_oracle'].values
            if 'local_rate_oracle' in d.columns
            else np.full(len(d), np.nan)
            for d in parts
        ]
        lr = np.concatenate(col)
    else:
        d = pd.read_parquet(
            os.path.join(proj, 'data/queries/full/pairs.parquet')
        )
        if 'local_rate_oracle' in d.columns:
            lr = d['local_rate_oracle'].values

    wl['local_rate_oracle'] = lr
    return wl, src


def group_name(v, s, split):
    return f'{v}_s{pct(s)}_{split}'


def parse_group(g):
    m = re.match(r'([AB])_s([0-9.]+)_(\w+)$', g)
    return m.group(1), round(float(m.group(2)) / 100, 6), m.group(3)


def machine_info():
    cpu = ''

    try:
        cpu = [
            l.split(':', 1)[1].strip()
            for l in open('/proc/cpuinfo')
            if l.startswith('model name')
        ][0]
    except Exception:
        pass

    return f'{platform.node()} | {cpu}'


def git_commit(path='.'):
    try:
        h = subprocess.run(
            ['git', '-C', path, 'rev-parse', '--short', 'HEAD'],
            capture_output=True,
            text=True,
        )

        d = subprocess.run(
            ['git', '-C', path, 'status', '--porcelain'],
            capture_output=True,
            text=True,
        )

        if h.returncode != 0 or not h.stdout.strip():
            return 'unknown'

        return h.stdout.strip() + (
            '+dirty' if d.stdout.strip() else ''
        )

    except Exception:
        return 'unknown'


def parse_cores(spec):
    out = []

    for part in str(spec).split(','):
        if '-' in part:
            a, b = part.split('-')
            out += list(range(int(a), int(b) + 1))
        elif part:
            out.append(int(part))

    return out


def backend_cmd(
    method,
    D,
    v,
    nq_total,
    efs,
    fb,
    M=40,
    efc=1000,
    gamma=25,
    mbeta=64,
    N=None,
    dim=None,
    out_prefix=None,
):
    base = 'data/raw/sift/sift_base.fvecs'
    efs_s = ','.join(str(e) for e in efs)

    if method == 'hnsw_post':
        assert len(efs) == 1, 'hnsw_query takes one ef per call'

        return [
            f'{fb}/faiss/build/demos/hnsw_query',
            'sift1M',
            str(N),
            str(K),
            '1',
            base,
            f'{D}/queries.fvecs',
            f'{IN}/attr_{v}.json',
            f'{D}/qrange.json',
            f'{D}/gt.json',
            f'{IDX}/hnsw_M{M}_efc{efc}.index',
            efs_s,
            str(dim),
        ]

    if method == 'acorn':
        return [
            f'{fb}/ACORN/build/demos/acorn_query',
            'sift1M',
            str(N),
            str(gamma),
            str(M),
            str(mbeta),
            str(K),
            '1',
            base,
            f'{D}/queries.fvecs',
            f'{IN}/attr_{v}.json',
            f'{D}/qrange.json',
            f'{D}/gt.json',
            f'{IDX}/acorn_M{M}_g{gamma}_Mb{mbeta}.index',
            efs_s,
            str(dim),
        ]

    if method == 'irange':
        bi = f'{IDX}/irange_{v}_M{M}_efc{efc}'

        return [
            f'{fb}/iRangeGraph/build/tests/search',
            '--data_path',
            f'{IN}/base.bin',
            '--query_path',
            f'{D}/queries.bin',
            '--attr_file',
            f'{IN}/attr_{v}.bin',
            '--range_saveprefix',
            f'{D}/qrange.bin',
            '--groundtruth_saveprefix',
            f'{D}/gt.bin',
            '--index_file',
            f'{bi}.index',
            '--result_saveprefix',
            f'{out_prefix}_summary_',
            '--M',
            str(M),
            '--id2od_file',
            f'{bi}.id2od',
            '--N',
            str(N),
            '--Nq',
            str(nq_total),
            '--K',
            str(K),
            '--ef_search',
            efs_s,
        ]

    raise ValueError(method)


def strip_warm(path, n_warm):
    r = pd.read_csv(path)
    r = r.iloc[n_warm:].copy()
    r['query_index'] = np.arange(len(r))
    r.to_csv(path, index=False)
    return len(r)


def run_job(job, core, fb, cfg, timeout=6 * 3600):
    D = job['D']
    v = job['v']
    out_dir = job['out']
    method = job['method']
    efs = job['efs']
    rep = job['rep']

    meta = json.load(open(f'{D}/set.json'))

    os.makedirs(out_dir, exist_ok=True)

    prefix = f'{out_dir}/{method}.r{rep}'

    cmd = [
        'taskset',
        '-c',
        str(core),
    ] + backend_cmd(
        method,
        D,
        v,
        meta['n_rows_with_warmup'],
        efs,
        fb,
        out_prefix=prefix,
        **cfg,
    )

    env = dict(
        os.environ,
        PERQUERY_OUT=prefix,
        OMP_NUM_THREADS='1',
    )

    t0 = time.time()

    with open(
        f"{prefix}.efs{'-'.join(map(str, efs))}.log",
        'w',
    ) as f:
        f.write('$ ' + ' '.join(cmd) + '\n\n')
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
            rc = -9

    status = {
        'group': os.path.basename(D),
        'method': method,
        'efs': efs,
        'rep': rep,
        'core': core,
        'rc': rc,
        'seconds': round(time.time() - t0, 1),
    }

    if rc == 0:
        for ef in efs:
            path = f'{prefix}.efs{ef}.csv'

            n = (
                strip_warm(path, meta['n_warm'])
                if os.path.exists(path)
                else -1
            )

            if n != meta['n_pairs']:
                status['rc'] = -1
                status['error'] = (
                    f"{path}: {n} rows after warm-up, "
                    f"expected {meta['n_pairs']}"
                )
            else:
                os.replace(
                    path,
                    f'{out_dir}/{method}.ef{ef}.r{rep}.csv',
                )

    return status


def run_pool(jobs, cores, fb, cfg, log_path):
    free = list(cores)
    lock = threading.Lock()
    done = []

    def worker(job):
        with lock:
            core = free.pop(0)

        try:
            st = run_job(job, core, fb, cfg)

        finally:
            with lock:
                free.append(core)

        with lock:
            done.append(st)

            with open(log_path, 'a') as f:
                f.write(json.dumps(st) + '\n')

            flag = 'ok ' if st['rc'] == 0 else 'ERR'

            print(
                f"[{len(done)}/{len(jobs)}] "
                f"{flag} "
                f"{st['group']} "
                f"{st['method']} "
                f"ef={st['efs']} "
                f"rep={st['rep']} "
                f"core={st['core']} "
                f"{st['seconds']}s"
                + (
                    f"  {st.get('error', '')}"
                    if st['rc']
                    else ''
                ),
                flush=True,
            )

        return st

    with ThreadPoolExecutor(
        max_workers=len(cores)
    ) as ex:
        results = list(
            ex.map(worker, jobs)
        )

    return results


def score_tag(tag, set_name, base, queries):
    attrs = {
        v: np.fromfile(
            f'{IN}/attr_{v}.bin',
            dtype=np.int32,
        )
        for v in 'AB'
    }

    frames = []

    for D in sorted(
        glob.glob(
            f'{SETS}/{set_name}/*/'
        )
    ):
        pairs = pd.read_csv(
            f'{D}/pairs.csv'
        )

        for f in sorted(
            glob.glob(
                f'{RUNS}/{tag}/'
                f'{os.path.basename(D.rstrip("/"))}/'
                '*.ef*.r*.csv'
            )
        ):
            m = re.match(
                r'(\w+)\.ef(\d+)\.r(\d+)\.csv$',
                os.path.basename(f),
            )

            e = evaluate_recall(
                f,
                pairs,
                attrs[pairs.variant.iloc[0]],
                base,
                queries[pairs.base_qid.values],
                K,
            )

            e['method'] = m.group(1)
            e['ef'] = int(m.group(2))
            e['rep'] = int(m.group(3))
            e['split'] = pairs.split.values
            e['local_rate_oracle'] = (
                pairs.local_rate_oracle.values
            )

            frames.append(e)

    if not frames:
        sys.exit(
            f'no results under {RUNS}/{tag}/'
        )

    return pd.concat(
        frames,
        ignore_index=True,
    )

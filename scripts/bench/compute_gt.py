import argparse
import os
import sys
import time

os.environ.setdefault('OMP_NUM_THREADS', '1')
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
os.environ.setdefault('MKL_NUM_THREADS', '1')

import numpy as np
import pandas as pd
from multiprocessing import get_context

sys.path.insert(
    0,
    os.path.dirname(
        os.path.abspath(__file__)
    ),
)

from bench_common import K, load_workload_full, read_vecs

G = {}


def solve(qids):
    X = G['X']
    xn = G['xn']
    Q = G['Q']
    order = G['order']
    a_sorted = G['a_sorted']
    pairs_by_q = G['pairs_by_q']

    out = []

    for start in range(
        0,
        len(qids),
        16,
    ):
        chunk = qids[
            start:start + 16
        ]

        q = Q[chunk].astype(
            np.float64
        )

        d2 = (
            xn[None, :]
            - 2.0 * (q @ X.T)
            + (q * q).sum(1)[:, None]
        )

        for ci, qid in enumerate(chunk):
            row = d2[ci]

            for v, sub in pairs_by_q[qid].items():
                ds = row[
                    order[v]
                ]

                lo = np.searchsorted(
                    a_sorted[v],
                    sub[:, 1],
                    'left',
                )

                hi = np.searchsorted(
                    a_sorted[v],
                    sub[:, 2],
                    'right',
                )

                for gid, l0, h0 in zip(
                    sub[:, 0],
                    lo,
                    hi,
                ):
                    n = h0 - l0
                    m = min(K + 8, n)

                    if m == 0:
                        out.append(
                            (
                                gid,
                                0,
                                np.inf,
                                [-1] * K,
                            )
                        )
                        continue

                    seg = ds[
                        l0:h0
                    ]

                    part = (
                        np.argpartition(
                            seg,
                            m - 1,
                        )[:m]
                        if n > m
                        else np.arange(n)
                    )

                    ids = order[v][
                        l0 + part
                    ]

                    diff = (
                        X[ids]
                        - Q[qid].astype(
                            np.float64
                        )
                    )

                    dist = np.einsum(
                        'ij,ij->i',
                        diff,
                        diff,
                    )

                    o = np.lexsort(
                        (
                            ids,
                            dist,
                        )
                    )[:K]

                    top = (
                        list(ids[o])
                        + [-1] * (
                            K - len(o)
                        )
                    )

                    out.append(
                        (
                            gid,
                            n,
                            dist[o][-1]
                            if len(o) == K
                            else np.inf,
                            top,
                        )
                    )

    return out


def main():
    p = argparse.ArgumentParser()

    p.add_argument(
        '--base',
        default='data/raw/sift/sift_base.fvecs',
    )

    p.add_argument(
        '--query',
        default='data/raw/sift/sift_query.fvecs',
    )

    p.add_argument(
        '--out',
        default='data/ground_truth/gt_all.parquet',
    )

    p.add_argument(
        '--workers',
        type=int,
        default=max(
            1,
            (os.cpu_count() or 2) // 2,
        ),
    )

    args = p.parse_args()

    t0 = time.time()

    wl, src = load_workload_full(
        '.'
    )

    print(
        f'workload: {src}, '
        f'{len(wl)} pairs, '
        f'{wl.base_qid.nunique()} base queries'
    )

    X = read_vecs(
        args.base
    ).astype(
        np.float64
    )

    G['X'] = X
    G['xn'] = (
        X * X
    ).sum(1)

    G['Q'] = read_vecs(
        args.query
    )

    attrs = {
        v: np.fromfile(
            f'data/backends/inputs/attr_{v}.bin',
            dtype=np.int32,
        )
        for v in 'AB'
    }

    G['order'] = {
        v: np.argsort(
            a,
            kind='stable',
        )
        for v, a in attrs.items()
    }

    G['a_sorted'] = {
        v: attrs[v][
            G['order'][v]
        ]
        for v in attrs
    }

    pairs_by_q = {}

    for (qid, v), sub in wl.groupby(
        [
            'base_qid',
            'variant',
        ]
    ):
        pairs_by_q.setdefault(
            qid,
            {},
        )[v] = sub[
            [
                'gid',
                'l',
                'u',
            ]
        ].values.astype(
            np.int64
        )

    G['pairs_by_q'] = pairs_by_q

    qids = np.array(
        sorted(
            pairs_by_q
        )
    )

    chunks = [
        c
        for c in np.array_split(
            qids,
            args.workers * 8,
        )
        if len(c)
    ]

    rows = []
    done = 0

    with get_context(
        'fork'
    ).Pool(
        args.workers
    ) as pool:

        for res in pool.imap_unordered(
            solve,
            chunks,
        ):
            rows += res
            done += 1

            if (
                done
                % max(
                    1,
                    len(chunks) // 20,
                )
                == 0
            ):
                print(
                    f'  {done}/{len(chunks)} chunks, '
                    f'{time.time() - t0:.0f} s',
                    flush=True,
                )

    gt = pd.DataFrame(
        {
            'gid': [
                r[0]
                for r in rows
            ],
            'n_pass_exact': [
                r[1]
                for r in rows
            ],
            'gt_kth_dist': [
                r[2]
                for r in rows
            ],
        }
    )

    ids = np.array(
        [
            r[3]
            for r in rows
        ],
        dtype=np.int64,
    )

    for j in range(K):
        gt[
            f'gt{j + 1}'
        ] = ids[:, j]

    gt = wl[
        [
            'gid',
            'variant',
            'pair_id',
            'base_qid',
            'n_pass',
        ]
    ].merge(
        gt,
        on='gid',
        how='left',
    )

    if gt.n_pass_exact.isna().any():
        sys.exit(
            'ERROR: some pairs got no ground truth'
        )

    known = (
        gt.n_pass >= 0
    )

    bad = int(
        (
            gt.n_pass[known]
            != gt.n_pass_exact[known]
        ).sum()
    )

    print(
        'n_pass check against the workload: '
        f'{bad} mismatches in '
        f'{int(known.sum())} pairs'
    )

    if bad:
        sys.exit(
            'ERROR: ranges and attribute files disagree '
            '(see Phase 5 Step 3)'
        )

    os.makedirs(
        os.path.dirname(
            args.out
        ),
        exist_ok=True,
    )

    gt.drop(
        columns=['n_pass']
    ).to_parquet(
        args.out,
        index=False,
    )

    short = int(
        (
            gt.gt10 < 0
        ).sum()
    )

    print(
        f'done: {len(gt)} pairs in '
        f'{time.time() - t0:.0f} s '
        f'-> {args.out}'
        + (
            f'  (warning: {short} pairs have fewer '
            f'than {K} passing vectors)'
            if short
            else ''
        )
    )


if __name__ == '__main__':
    main()

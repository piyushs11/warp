import argparse
import json
import os
import sys
import numpy as np
import pandas as pd

sys.path.insert(
    0,
    os.path.dirname(
        os.path.abspath(__file__)
    ),
)

from bench_common import (
    K,
    SELS,
    SETS,
    group_name,
    load_workload_full,
    read_vecs,
    write_bin,
    write_fvecs,
)


def main():
    p = argparse.ArgumentParser()

    p.add_argument(
        '--split',
        default='val',
        help='comma separated: train,val,test',
    )

    p.add_argument(
        '--name',
        default=None,
        help='set name (default: the split name)',
    )

    p.add_argument(
        '--variants',
        default='A,B',
    )

    p.add_argument(
        '--sels',
        default=','.join(
            str(s)
            for s in SELS
        ),
    )

    p.add_argument(
        '--max-per-group',
        type=int,
        default=0,
        help='0 = all pairs; else a random subset',
    )

    p.add_argument(
        '--n-warm',
        type=int,
        default=100,
    )

    p.add_argument(
        '--seed',
        type=int,
        default=7,
    )

    p.add_argument(
        '--gt',
        default='data/ground_truth/gt_all.parquet',
    )

    p.add_argument(
        '--query',
        default='data/raw/sift/sift_query.fvecs',
    )

    args = p.parse_args()

    wl, src = load_workload_full(
        '.'
    )

    gt = pd.read_parquet(
        args.gt
    ).drop(
        columns=[
            'variant',
            'pair_id',
            'base_qid',
        ]
    )

    wl = wl.merge(
        gt,
        on='gid',
        how='left',
    )

    if wl.gt1.isna().any():
        sys.exit(
            'ERROR: gt_all.parquet does not cover '
            'the workload; rerun compute_gt.py'
        )

    qv = read_vecs(
        args.query
    )

    rng = np.random.default_rng(
        args.seed
    )

    for split in args.split.split(','):
        name = (
            args.name
            or split
        )

        for v in args.variants.split(','):

            for s in [
                round(
                    float(x),
                    6,
                )
                for x in args.sels.split(',')
            ]:

                sub = wl[
                    (
                        wl.variant == v
                    )
                    & (
                        wl.split == split
                    )
                    & np.isclose(
                        wl.s_target,
                        s,
                    )
                ]

                if len(sub) == 0:
                    sys.exit(
                        f'ERROR: no pairs for '
                        f'{v} {s} {split}'
                    )

                if (
                    0
                    < args.max_per_group
                    < len(sub)
                ):
                    sub = sub.iloc[
                        np.sort(
                            rng.choice(
                                len(sub),
                                args.max_per_group,
                                replace=False,
                            )
                        )
                    ]

                sub = sub.sort_values(
                    [
                        'base_qid',
                        'level',
                    ]
                ).reset_index(
                    drop=True
                )

                grp = group_name(
                    v,
                    s,
                    split,
                )

                D = os.path.join(
                    SETS,
                    name,
                    grp,
                )

                os.makedirs(
                    D,
                    exist_ok=True,
                )

                nw = min(
                    args.n_warm,
                    len(sub),
                )

                full = pd.concat(
                    [
                        sub.iloc[:nw],
                        sub,
                    ],
                    ignore_index=True,
                )

                q = qv[
                    full.base_qid.values
                ]

                write_fvecs(
                    f'{D}/queries.fvecs',
                    q,
                )

                write_bin(
                    f'{D}/queries.bin',
                    q,
                )

                rg = full[
                    [
                        'l',
                        'u',
                    ]
                ].values.astype(
                    np.int32
                )

                with open(
                    f'{D}/qrange.json',
                    'w',
                ) as f:
                    json.dump(
                        rg.reshape(-1).tolist(),
                        f,
                    )

                rg.tofile(
                    f'{D}/qrange.bin'
                )

                ids = full[
                    [
                        f'gt{j + 1}'
                        for j in range(K)
                    ]
                ].values.astype(
                    np.int64
                )

                with open(
                    f'{D}/gt.json',
                    'w',
                ) as f:
                    json.dump(
                        ids.reshape(-1).tolist(),
                        f,
                    )

                with open(
                    f'{D}/gt.bin',
                    'wb',
                ) as f:
                    np.array(
                        [
                            len(full),
                            K,
                        ],
                        dtype=np.int32,
                    ).tofile(f)

                    ids.astype(
                        np.int32
                    ).tofile(f)

                tab = sub[
                    [
                        'variant',
                        'pair_id',
                        'gid',
                        'base_qid',
                        'split',
                        'level',
                        's_target',
                        'l',
                        'u',
                        'n_pass_exact',
                        'local_rate_oracle',
                        'gt_kth_dist',
                    ]
                    + [
                        f'gt{j + 1}'
                        for j in range(K)
                    ]
                ].copy()

                tab.insert(
                    0,
                    'row',
                    np.arange(
                        len(sub)
                    ),
                )

                tab.insert(
                    2,
                    'group',
                    grp,
                )

                tab.to_csv(
                    f'{D}/pairs.csv',
                    index=False,
                )

                meta = {
                    'group': grp,
                    'variant': v,
                    's_target': s,
                    'split': split,
                    'n_pairs': int(
                        len(sub)
                    ),
                    'n_warm': int(nw),
                    'n_rows_with_warmup': int(
                        len(full)
                    ),
                    'workload_source': src,
                    'levels': (
                        sub.level
                        .value_counts()
                        .to_dict()
                    ),
                }

                with open(
                    f'{D}/set.json',
                    'w',
                ) as f:
                    json.dump(
                        meta,
                        f,
                        indent=2,
                    )

                print(
                    f'{name}/{grp}: '
                    f'{len(sub)} pairs '
                    f'(+{nw} warm-up rows)'
                )


if __name__ == '__main__':
    main()

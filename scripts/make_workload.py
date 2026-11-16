import argparse
import hashlib
import json
import os
import sys

import numpy as np
import pandas as pd

DOMAIN = 100000                           # attribute values are in [0, DOMAIN)
SELS = [0.001, 0.01, 0.05, 0.10, 0.25, 0.50]
LEVELS = ["easy", "neutral", "hard"]
NNEIGH = 32                               # neighbors ranked 2..33 (rank 1 is the query attribute's source)
HARD_GAP = 25000                          # hard windows are >= this far from the query attribute when possible
TOL = 0.005                               # |n_pass - s*N| <= TOL * s*N
MAX_NUDGE = 400
PER_Q = len(SELS) * len(LEVELS)           # 18 pairs per base query


def read_ivecs(path):
    raw = np.fromfile(path, dtype=np.int32)
    k = int(raw[0])
    return raw.reshape(-1, k + 1)[:, 1:]


def md5_of(arr):
    return hashlib.md5(np.ascontiguousarray(arr).tobytes()).hexdigest()


class Variant(object):
    """Attribute array plus prefix counts so windows can be sized exactly despite ties."""

    def __init__(self, attr):
        self.attr = attr
        self.n = len(attr)
        self.sorted = np.sort(attr)
        counts = np.bincount(attr, minlength=DOMAIN)
        # P[v] = number of base vectors with attribute < v;  count(l..u) = P[u+1] - P[l]
        self.P = np.concatenate([[0], np.cumsum(counts)]).astype(np.int64)

    def solve(self, l, n_s):
        """Best end value u for start value l. Returns (u, err) or None if the window cannot reach n_s."""
        P = self.P
        if l < 0 or l >= DOMAIN:
            return None
        target = int(P[l]) + n_s
        if target > int(P[DOMAIN]):
            return None
        j = int(np.searchsorted(P, target, side="left"))   # smallest j with P[j] >= target
        best = None
        for u in (j - 1, j - 2):
            if u < l:
                continue
            err = abs(int(P[u + 1] - P[l]) - n_s)
            if best is None or err < best[1]:
                best = (u, err)
        return best

    def place(self, l0, n_s, must_contain=None):
        """Window near start value l0 whose size is within tolerance of n_s.
        Returns (l, u, ok). If no nudge meets the tolerance, returns the best attempt with ok=False."""
        tol = TOL * n_s
        best = None
        for d in range(MAX_NUDGE + 1):
            for l in ((l0,) if d == 0 else (l0 + d, l0 - d)):
                sol = self.solve(l, n_s)
                if sol is None:
                    continue
                u, err = sol
                if must_contain is not None and not (l <= must_contain <= u):
                    continue
                if err <= tol:
                    return l, u, True
                if best is None or err < best[2]:
                    best = (l, u, err)
        if best is None:
            return None
        return best[0], best[1], False


def build_variant(var, q_attr, qids, nq_total, seed, vcode):
    """q_attr / qids describe the base queries to build; random draws are made for ALL nq_total
    queries and then indexed by qid, so a dev-only run gives the same windows as the full run."""
    nq = len(q_attr)
    N = var.n
    rng = np.random.default_rng([seed, vcode])
    r_neutral = rng.random((nq_total, len(SELS)))[qids]
    r_hard = rng.random((nq_total, len(SELS)))[qids]
    L = np.zeros((nq, len(SELS), 3), dtype=np.int64)
    U = np.zeros_like(L)
    bad = []
    srt = var.sorted
    for si, s in enumerate(SELS):
        n_s = int(round(s * N))
        width = int(round(s * DOMAIN))
        max_i = N - n_s
        for q in range(nq):
            v = int(q_attr[q])
            # easy: centered on the query attribute
            lo = int(np.searchsorted(srt, v, "left"))
            hi = int(np.searchsorted(srt, v, "right"))
            pos = (lo + hi) // 2
            i = min(max(pos - n_s // 2, 0), max_i)
            res = var.place(int(srt[i]), n_s, must_contain=v)
            # neutral: uniform random start
            i2 = int(r_neutral[q, si] * (max_i + 1))
            res2 = var.place(int(srt[i2]), n_s)
            # hard: far half of the domain, >= HARD_GAP away when possible
            if v < DOMAIN // 2:
                lmax = DOMAIN - width
                lmin = max(DOMAIN // 2, v + HARD_GAP)
                if lmin > lmax:
                    lmin = lmax
                l0 = lmin + int(r_hard[q, si] * (lmax - lmin + 1))
            else:
                umin = width - 1
                umax = max(min(DOMAIN // 2 - 1, v - HARD_GAP), umin)
                u0 = umin + int(r_hard[q, si] * (umax - umin + 1))
                l0 = u0 - width + 1
            res3 = var.place(max(l0, 0), n_s)
            for li, rr in enumerate((res, res2, res3)):
                if rr is None:
                    bad.append((q, si, li))
                    L[q, si, li], U[q, si, li] = 0, 0
                    continue
                L[q, si, li], U[q, si, li] = rr[0], rr[1]
                if not rr[2]:
                    bad.append((q, si, li))
    return L, U, bad


def make_table(var, name, L, U, q_attr, nn_ids, queries):
    nq = len(q_attr)
    N = var.n
    lf = L.reshape(-1)
    uf = U.reshape(-1)
    qidx = np.repeat(np.arange(nq), PER_Q)
    sel_idx = np.tile(np.repeat(np.arange(len(SELS)), 3), nq)
    lev_idx = np.tile(np.arange(3), nq * len(SELS))
    n_pass = var.P[uf + 1] - var.P[lf]
    nn_attr = var.attr[nn_ids]                                  # [nq, 32]
    na = nn_attr[qidx]
    local = ((na >= lf[:, None]) & (na <= uf[:, None])).sum(axis=1) / float(NNEIGH)
    df = pd.DataFrame({
        "pair_id": (qidx * PER_Q + sel_idx * 3 + lev_idx).astype(np.int64),
        "base_qid": qidx.astype(np.int32),
        "split": queries["split"].values[qidx],
        "dev": queries["dev"].values[qidx],
        "attr_variant": name,
        "s_target": np.array(SELS)[sel_idx],
        "level": np.array(LEVELS)[lev_idx],
        "l": lf.astype(np.int32),
        "u": uf.astype(np.int32),
        "n_pass": n_pass.astype(np.int64),
        "sigma_g_exact": n_pass / float(N),
        "local_rate_oracle": local,
    })
    # pair_id must equal the row number (deterministic layout)
    assert (df["pair_id"].values == np.arange(len(df))).all()
    return df


def report(df, name, q_attr, N):
    print("\n=== attribute %s ===" % name)
    exp = np.round(df["s_target"].values * N)
    rel = np.abs(df["n_pass"].values - exp) / exp
    print("max |n_pass - s*N| / (s*N): %.5f (limit %.3f)" % (rel.max(), TOL))
    print("min n_pass: %d" % df["n_pass"].min())
    piv = df.pivot_table(index="s_target", columns="level", values="local_rate_oracle", aggfunc="mean")
    piv = piv[LEVELS]
    print("mean local_rate_oracle by selectivity (rows) and level (cols):")
    print(piv.round(4).to_string())
    hard = df[df["level"] == "hard"]
    v = q_attr[hard["base_qid"].values]
    dist = np.where(hard["u"].values < v, v - hard["u"].values,
                    np.where(hard["l"].values > v, hard["l"].values - v, 0))
    g = pd.Series(dist >= HARD_GAP).groupby(hard["s_target"].values).mean()
    print("share of hard windows >= %d attribute units from the query value:" % HARD_GAP)
    print(g.round(3).to_string())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=os.path.expanduser("~/warp"))
    ap.add_argument("--attr-dir", default=None, help="default: <root>/data/attributes")
    ap.add_argument("--b-name", default="km10000")
    ap.add_argument("--gt", default=None, help="default: <root>/data/raw/sift/sift_groundtruth.ivecs")
    ap.add_argument("--out", default=None, help="default: <root>/data/workload")
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--dev-only", action="store_true", help="write only the 500 dev base queries")
    args = ap.parse_args()

    attr_dir = args.attr_dir or os.path.join(args.root, "data", "attributes")
    gt_path = args.gt or os.path.join(args.root, "data", "raw", "sift", "sift_groundtruth.ivecs")
    out = args.out or os.path.join(args.root, "data", "workload")
    os.makedirs(out, exist_ok=True)

    A = np.load(os.path.join(attr_dir, "attr_A.npy")).astype(np.int64)
    B = np.load(os.path.join(attr_dir, "attr_B_%s.npy" % args.b_name)).astype(np.int64)
    qA = np.load(os.path.join(attr_dir, "query_attr_A.npy")).astype(np.int64)
    qB = np.load(os.path.join(attr_dir, "query_attr_B_%s.npy" % args.b_name)).astype(np.int64)
    gt = read_ivecs(gt_path)
    N, NQ = len(A), len(qA)
    assert len(B) == N and len(qB) == NQ and gt.shape[0] == NQ, "shape mismatch"
    assert A.min() >= 0 and A.max() < DOMAIN and B.min() >= 0 and B.max() < DOMAIN
    nn1 = gt[:, 0].astype(np.int64)
    assert (A[nn1] == qA).all() and (B[nn1] == qB).all(), "query attributes != attribute of exact 1-NN"
    nn_ids = gt[:, 1:1 + NNEIGH].astype(np.int32)               # neighbors ranked 2..33

    # split by base query (seeded), dev subset nested inside it
    rng = np.random.default_rng([args.seed, 0])
    perm = rng.permutation(NQ)
    n_tr, n_va = int(round(0.6 * NQ)), int(round(0.2 * NQ))
    split = np.empty(NQ, dtype=object)
    split[perm[:n_tr]] = "train"
    split[perm[n_tr:n_tr + n_va]] = "val"
    split[perm[n_tr + n_va:]] = "test"
    dev = np.zeros(NQ, dtype=bool)
    for name, k in (("train", 300), ("val", 100), ("test", 100)):
        ids = [q for q in perm if split[q] == name][:k]
        dev[ids] = True
    queries = pd.DataFrame({"base_qid": np.arange(NQ, dtype=np.int32), "split": split, "dev": dev,
                            "nn1_id": nn1.astype(np.int32), "q_attr_A": qA.astype(np.int32),
                            "q_attr_B": qB.astype(np.int32)})

    keep = np.where(dev)[0] if args.dev_only else np.arange(NQ)
    print("N=%d  base queries=%d (of %d)  seed=%d" % (N, len(keep), NQ, args.seed))
    meta = {"seed": args.seed, "N": N, "nq_total": NQ, "nq_written": int(len(keep)),
            "dev_only": bool(args.dev_only), "b_name": args.b_name, "tol": TOL, "hard_gap": HARD_GAP,
            "neighbors": "ranks 2..33 of sift_groundtruth.ivecs",
            "md5": {"A": md5_of(A.astype(np.int32)), "B": md5_of(B.astype(np.int32))}}

    failures = 0
    tables = {}
    for vcode, (name, arr, qa) in enumerate((("A", A, qA), ("B", B, qB))):
        var = Variant(arr)
        L, U, bad = build_variant(var, qa[keep], keep, NQ, args.seed, vcode + 1)
        failures += len(bad)
        sub = queries.iloc[keep].reset_index(drop=True)
        df = make_table(var, name, L, U, qa[keep], nn_ids[keep], sub)
        df["base_qid"] = keep[df["base_qid"].values].astype(np.int32)     # back to real query ids
        df["pair_id"] = (df["base_qid"].values.astype(np.int64) * PER_Q + df["pair_id"].values % PER_Q)
        tables[name] = df
        report(df, name, qa, N)
        print("windows outside tolerance: %d" % len(bad))

    if failures:
        print("\nERROR: %d windows outside the 0.5%% tolerance; nothing written." % failures)
        sys.exit(1)

    suffix = ""
    queries.to_parquet(os.path.join(out, "queries.parquet"), index=False)
    np.save(os.path.join(out, "nn_ids_2_33.npy"), nn_ids)
    for name, df in tables.items():
        df.to_parquet(os.path.join(out, "workload_%s%s.parquet" % (name, suffix)), index=False)
    with open(os.path.join(out, "workload_meta.json"), "w") as f:
        json.dump(meta, f, indent=2)
    print("\nwrote %s" % out)


if __name__ == "__main__":
    main()

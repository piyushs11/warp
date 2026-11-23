"""Shared helpers for the Phase 5 scripts (file formats and workload loading)."""
import json
import os
import sys

import numpy as np
import pandas as pd

VARIANTS = ["A", "B"]
L_NAMES = ["l", "lo", "low", "lower", "l_val", "range_l", "lb", "left"]
U_NAMES = ["u", "hi", "high", "upper", "u_val", "range_u", "ub", "right"]


def read_vecs(path, dtype=np.float32):
    """Read .fvecs / .ivecs (each row: int32 dim, then dim values)."""
    a = np.fromfile(path, dtype=np.int32)
    d = int(a[0])
    return a.reshape(-1, d + 1)[:, 1:].view(dtype)


def write_fvecs(path, x):
    x = np.ascontiguousarray(x, dtype=np.float32)
    out = np.empty((len(x), x.shape[1] + 1), dtype=np.int32)
    out[:, 0] = x.shape[1]
    out[:, 1:] = x.view(np.int32)
    out.tofile(path)


def write_bin(path, x):
    """DiskANN / iRangeGraph .bin: int32 n, int32 d, then n*d float32."""
    x = np.ascontiguousarray(x, dtype=np.float32)
    with open(path, "wb") as f:
        np.array(x.shape, dtype=np.int32).tofile(f)
        x.tofile(f)


def b_name_default(proj):
    path = os.path.join(proj, "results/phase2/MAIN_B.txt")
    if os.path.exists(path):
        return open(path).read().strip()
    meta = os.path.join(proj, "data/workload/workload_meta.json")
    if os.path.exists(meta):
        m = json.load(open(meta))
        for k in ("b_name", "B", "main_b", "b_variant"):
            if k in m:
                return str(m[k])
    sys.exit("ERROR: cannot tell which B variant is used: pass --b-name")


def load_attr(attr_dir, variant, b_name):
    name = "attr_A.npy" if variant == "A" else f"attr_B_{b_name}.npy"
    path = os.path.join(attr_dir, name)
    if not os.path.exists(path):
        sys.exit(f"ERROR: {path} not found (check --attr-dir and --b-name)")
    return np.load(path).astype(np.int32)


def _pick(cols, names, what):
    for n in names:
        if n in cols:
            return n
    sys.exit(f"ERROR: no {what} column found. Columns are: {list(cols)}. "
             f"Rename it or pass --{what}-col.")


def load_workload(proj, l_col=None, u_col=None):
    """Return one table for both variants, whichever Phase 3 layout exists.

    Layout 1 (teammate's script): data/workload/workload_A.parquet, workload_B.parquet
    Layout 2 (Phase 3 runbook):    data/queries/full/pairs.parquet
    Output columns: variant, pair_id (as stored), gid (unique across A and B), base_qid,
    split, s_target (fraction), level, l, u, n_pass (if stored, else -1).
    """
    w1 = [os.path.join(proj, f"data/workload/workload_{v}.parquet") for v in VARIANTS]
    w2 = os.path.join(proj, "data/queries/full/pairs.parquet")

    if all(os.path.exists(p) for p in w1):
        parts = []
        for v, p in zip(VARIANTS, w1):
            d = pd.read_parquet(p)
            d["variant"] = v
            parts.append(d)
        df = pd.concat(parts, ignore_index=True)
        src = "data/workload/workload_{A,B}.parquet"

    elif os.path.exists(w2):
        df = pd.read_parquet(w2)
        df["variant"] = df["attr_variant"]
        src = "data/queries/full/pairs.parquet"

    else:
        sys.exit("ERROR: no Phase 3 workload found (data/workload/ or data/queries/full/)")

    lc = l_col or _pick(df.columns, L_NAMES, "l")
    uc = u_col or _pick(df.columns, U_NAMES, "u")

    for c in ("base_qid", "split", "s_target", "level"):
        if c not in df.columns:
            sys.exit(f"ERROR: workload has no '{c}' column. Columns are: {list(df.columns)}")

    out = pd.DataFrame({
        "variant": df["variant"].values,
        "pair_id": df["pair_id"].values if "pair_id" in df.columns else np.arange(len(df)),
        "base_qid": df["base_qid"].astype(np.int64).values,
        "split": df["split"].astype(str).values,
        "s_target": df["s_target"].astype(float).values,
        "level": df["level"].astype(str).values,
        "l": df[lc].astype(np.int64).values,
        "u": df[uc].astype(np.int64).values,
        "n_pass": df["n_pass"].astype(np.int64).values if "n_pass" in df.columns else -1,
    })

    if out.s_target.max() > 1:
        out["s_target"] = out.s_target / 100

    out["s_target"] = out.s_target.round(6)

    # A and B number their pairs separately; gid is unique across both.
    out["gid"] = (
        np.where(out.variant == "A", 0, 10_000_000)
        + out.pair_id.astype(np.int64)
    )

    return out, src, (lc, uc)


def pct(s):
    return f"{100 * s:g}"

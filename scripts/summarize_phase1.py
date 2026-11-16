import csv, sys

path, year = sys.argv[1], sys.argv[2]
sel = {"20": "0.1%", "19": "1%", "10": "10%", "6": "50%"}
latest = {}
for r in csv.DictReader(open(path)):
    if r["Dataset"] != "sift1M" or year not in r["File"] or r["Recall"] in ("", "-1"):
        continue
    if not r["ef_search"] or r["Paper"] not in ("HNSW", "ACORN", "iRangeGraph"):
        continue
    latest[(r["Paper"], r["query_label_cnt"], r["ef_search"])] = r

print(f"{'sel':>5} {'method':<12} {'best QPS @ recall>=0.9':>24} {'at ef':>6} {'max recall':>11}")
for code, name in sel.items():
    for algo in ("HNSW", "ACORN", "iRangeGraph"):
        rows = [r for (a, c, _), r in latest.items() if a == algo and c == code]
        if not rows:
            print(f"{name:>5} {algo:<12} {'(no rows)':>24}")
            continue
        ok = [r for r in rows if float(r["Recall"]) >= 0.9]
        best = max(ok, key=lambda r: float(r["QPS"])) if ok else None
        mx = max(float(r["Recall"]) for r in rows)
        q = f"{float(best['QPS']):.1f}" if best else "never reaches 0.9"
        print(f"{name:>5} {algo:<12} {q:>24} {(best['ef_search'] if best else '-'):>6} {mx:>11.3f}")

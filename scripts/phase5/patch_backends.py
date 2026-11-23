"""Phase 5, Step 1: add per-query output to the three FANNBench query programs,
and fix how FANNBench's ACORN fork starts its search.

FANNBench's query programs print only totals (average recall, overall QPS).
This script edits three sources so that, when the environment variable
PERQUERY_OUT is set, each program also writes one CSV line per query:

    query_index,latency_us,filter_setup_us,n_pass,ndis,id1,...,idK

  latency_us       time of the search call only (what the planner predicts)
  filter_setup_us  time to build the pass map for that query (0 for iRangeGraph,
                   which takes [l, u] directly); reported, never added to latency
  n_pass           vectors that pass the filter (-1 for iRangeGraph: not computed)
  ndis             distance computations made by this query
  id1..idK         result ids in the ORIGINAL base-vector numbering, nearest first,
                   -1 where the backend returned fewer than K results

The file is written to  $PERQUERY_OUT.efs<ef>.csv  (one file per ef value).
Without PERQUERY_OUT the programs print what they printed before.

Edited files (a .orig copy of each is kept next to it):
  faiss/demos/hnsw_query.cpp         per-query output
  ACORN/demos/acorn_query.cpp        per-query output
  ACORN/faiss/impl/ACORN.cpp         search fix (see ACORN_LIB below)
  iRangeGraph/include/iRG_search.h   per-query output
  iRangeGraph/tests/search.cpp       per-query output (original ids)

Run:  python scripts/phase5/patch_backends.py --fb $FB
Safe to run twice: already-patched files are left alone.
"""
import argparse
import os
import shutil
import sys

MARK = "PERQUERY_OUT"

# ---------------------------------------------------------------- HNSW (faiss)
HNSW = [
    (None, "    sel_ids.resize(N);\n",
     "    sel_ids.resize(N);\n"
     "    // PERQUERY_OUT patch (Phase 5): one CSV line per query\n"
     "    std::ofstream pq_out;\n"
     "    if (const char* pq_env = std::getenv(\"PERQUERY_OUT\")) {\n"
     "        std::string pq_path = std::string(pq_env) + \".efs\" + std::to_string(ef_search) + \".csv\";\n"
     "        pq_out.open(pq_path);\n"
     "        pq_out << \"query_index,latency_us,filter_setup_us,n_pass,ndis\";\n"
     "        for (int j = 0; j < k; j++) pq_out << \",id\" << j + 1;\n"
     "        pq_out << \"\\n\";\n"
     "        std::cout << \"per-query output: \" << pq_path << std::endl;\n"
     "    }\n"),
    (None, "    for (int i = 0; i < nq; i++) {\n        for (int xb = 0; xb < N; xb++) {\n",
     "    for (int i = 0; i < nq; i++) {\n"
     "        double pq_s0 = elapsed();\n"
     "        uint64_t pq_npass = 0;\n"
     "        size_t pq_ndis0 = faiss::hnsw_stats.ndis;\n"
     "        for (int xb = 0; xb < N; xb++) {\n"),
    (None, "            if(in_range) sel++;\n            sel_ids[xb] = in_range;\n",
     "            if(in_range) sel++;\n            if(in_range) pq_npass++;\n            sel_ids[xb] = in_range;\n"),
    (None, "        q_time += t2_x - t1_x;\n",
     "        q_time += t2_x - t1_x;\n"
     "        if (pq_out.is_open()) {\n"
     "            pq_out << i << \",\" << (long long)((t2_x - t1_x) * 1e6) << \",\" << (long long)((t1_x - pq_s0) * 1e6)\n"
     "                   << \",\" << pq_npass << \",\" << (faiss::hnsw_stats.ndis - pq_ndis0);\n"
     "            for (int j = 0; j < k; j++) pq_out << \",\" << nns2[i][j];\n"
     "            pq_out << \"\\n\";\n"
     "        }\n"),
]

# ---------------------------------------------------------------- ACORN
ACORN = [
    (None, "        uint64_t sel = 0;\n        double t1_x, t2_x;\n        double total_t = 0;\n",
     "        uint64_t sel = 0;\n        double t1_x, t2_x;\n        double total_t = 0;\n"
     "        // PERQUERY_OUT patch (Phase 5): one CSV line per query\n"
     "        std::ofstream pq_out;\n"
     "        if (const char* pq_env = std::getenv(\"PERQUERY_OUT\")) {\n"
     "            std::string pq_path = std::string(pq_env) + \".efs\" + std::to_string(_efs) + \".csv\";\n"
     "            pq_out.open(pq_path);\n"
     "            pq_out << \"query_index,latency_us,filter_setup_us,n_pass,ndis\";\n"
     "            for (int j = 0; j < k; j++) pq_out << \",id\" << j + 1;\n"
     "            pq_out << \"\\n\";\n"
     "            std::cout << \"per-query output: \" << pq_path << std::endl;\n"
     "        }\n"),
    (None, "        for (int query_i = 0; query_i < nq; query_i++) {\n            for (int xb = 0; xb < N; xb++) {\n",
     "        for (int query_i = 0; query_i < nq; query_i++) {\n"
     "            double pq_s0 = elapsed();\n"
     "            uint64_t pq_npass = 0;\n"
     "            size_t pq_ndis0 = faiss::acorn_stats.n3;   // ACORN counts its distance computations in n3\n"
     "            for (int xb = 0; xb < N; xb++) {\n"),
    (None, "                filter_ids_map[xb] = in_range;\n                if(in_range) sel++;\n",
     "                filter_ids_map[xb] = in_range;\n                if(in_range) sel++;\n"
     "                if(in_range) pq_npass++;\n"),
    (None, "            total_t += t2_x - t1_x;\n",
     "            total_t += t2_x - t1_x;\n"
     "            if (pq_out.is_open()) {\n"
     "                pq_out << query_i << \",\" << (long long)((t2_x - t1_x) * 1e6) << \",\" << (long long)((t1_x - pq_s0) * 1e6)\n"
     "                       << \",\" << pq_npass << \",\" << (faiss::acorn_stats.n3 - pq_ndis0);\n"
     "                for (int j = 0; j < k; j++) pq_out << \",\" << nns2[query_i * k + j];\n"
     "                pq_out << \"\\n\";\n"
     "            }\n"),
]

# ---------------------------------------------------------------- ACORN search fix
# At ebfbbd2a, FANNBench's ACORN fork starts the bottom-layer search from vectors
# 0, 1 and 2 instead of the node the upper-layer search found, and puts those
# start nodes into the results without checking the filter. Upstream ACORN
# (stanford-futuredata/ACORN) starts from the found node. We restore that, and
# let a start node into the results only if it passes the filter.
ACORN_LIB = [
    (None,
     "            // candidates.push(nearest, d_nearest);\n"
     "            for (int i = 0; i < 3; i++) {\n"
     "                storage_idx_t nearest_i = i;\n"
     "                float d_nearest_i = qdis(nearest_i);\n"
     "                candidates.push(nearest_i, d_nearest_i);\n"
     "            }\n",
     "            // PERQUERY_OUT patch (Phase 5): start from the upper-layer result, as upstream ACORN does\n"
     "            candidates.push(nearest, d_nearest);\n"),
    ("int hybrid_search_from_candidates(",
     "        FAISS_ASSERT(v1 >= 0);\n        if (!sel || sel->is_member(v1)) {\n",
     "        FAISS_ASSERT(v1 >= 0);\n"
     "        if ((!sel || sel->is_member(v1)) && filter_map[v1]) {   // Phase 5 patch: start node must pass the filter\n"),
]

# ---------------------------------------------------------------- iRangeGraph
IRG_H = [
    (None, "        int prefetch_lines{0};\n",
     "        int prefetch_lines{0};\n"
     "        std::vector<int> pq_od2id;   // PERQUERY_OUT patch: sorted position -> original id\n"),
    (None, "                    metric_hops = 0;\n                    metric_distance_computations = 0;\n",
     "                    metric_hops = 0;\n                    metric_distance_computations = 0;\n"
     "                    // PERQUERY_OUT patch (Phase 5): one CSV line per query\n"
     "                    std::ofstream pq_out;\n"
     "                    if (const char* pq_env = std::getenv(\"PERQUERY_OUT\")) {\n"
     "                        std::string pq_path = std::string(pq_env) + \".efs\" + std::to_string(ef) + \".csv\";\n"
     "                        pq_out.open(pq_path);\n"
     "                        pq_out << \"query_index,latency_us,filter_setup_us,n_pass,ndis\";\n"
     "                        for (int j = 0; j < storage->query_K; j++) pq_out << \",id\" << j + 1;\n"
     "                        pq_out << \"\\n\";\n"
     "                        std::cout << \"per-query output: \" << pq_path << std::endl;\n"
     "                    }\n"),
    (None, "                        timeval t1, t2;\n",
     "                        int pq_c0 = cmp;\n"
     "                        timeval t1, t2;\n"),
    (None, "                        std::map<int, int> record;\n",
     "                        if (pq_out.is_open()) {\n"
     "                            std::vector<int> pq_ids;\n"
     "                            auto pq_copy = res;\n"
     "                            while (pq_copy.size()) { pq_ids.push_back(pq_copy.top().second); pq_copy.pop(); }\n"
     "                            std::reverse(pq_ids.begin(), pq_ids.end());   // nearest first\n"
     "                            pq_out << i << \",\" << (long long)(duration * 1e6) << \",0,-1,\" << (cmp - pq_c0);\n"
     "                            for (int j = 0; j < storage->query_K; j++) {\n"
     "                                int x = j < (int)pq_ids.size() ? pq_ids[j] : -1;\n"
     "                                if (x >= 0 && !pq_od2id.empty()) x = pq_od2id[x];\n"
     "                                pq_out << \",\" << x;\n"
     "                            }\n"
     "                            pq_out << \"\\n\";\n"
     "                        }\n"
     "                        std::map<int, int> record;\n"),
]

IRG_C = [
    (None, "    index.search(SearchEF, paths[\"result_saveprefix\"], M);\n",
     "    index.pq_od2id = od2id;   // PERQUERY_OUT patch: report original ids\n"
     "    index.search(SearchEF, paths[\"result_saveprefix\"], M);\n"),
]

TARGETS = [
    ("faiss/demos/hnsw_query.cpp", HNSW, ["#include <fstream>", "#include <cstdlib>"]),
    ("ACORN/demos/acorn_query.cpp", ACORN, ["#include <fstream>", "#include <cstdlib>"]),
    ("ACORN/faiss/impl/ACORN.cpp", ACORN_LIB, []),
    ("iRangeGraph/include/iRG_search.h", IRG_H, ["#include <fstream>", "#include <cstdlib>", "#include <algorithm>"]),
    ("iRangeGraph/tests/search.cpp", IRG_C, []),
]


def patch(path, edits, includes):
    src = open(path).read()
    if MARK in src:
        print(f"already patched: {path}")
        return
    for scope, old, new in edits:
        # scope: replace only inside the function that starts with this text (None = whole file)
        start = src.index(scope) if scope else 0
        end = src.index("\n}\n", start) if scope else len(src)
        part = src[start:end]
        n = part.count(old)
        if n != 1:
            sys.exit(f"ERROR: expected exactly one match in {path} for:\n{old}\nfound {n}. "
                     "Is the repository at commit ebfbbd2a? Nothing was written for this file.")
        src = src[:start] + part.replace(old, new) + src[end:]
    if includes:
        inc = "\n".join(includes) + "  // added by Phase 5 patch\n"
        if src.startswith("#pragma once\n"):
            src = "#pragma once\n" + inc + src[len("#pragma once\n"):]
        else:
            src = inc + src
    shutil.copy2(path, path + ".orig")
    with open(path, "w") as f:
        f.write(src)
    print(f"patched: {path}  (original kept as {os.path.basename(path)}.orig)")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--fb", required=True, help="FANNBench root, the folder holding faiss/, ACORN/, iRangeGraph/")
    args = p.parse_args()
    for rel, edits, inc in TARGETS:
        path = os.path.join(os.path.expanduser(args.fb), rel)
        if not os.path.exists(path):
            sys.exit(f"ERROR: {path} not found")
        patch(path, edits, inc)
    print("done. Now rebuild (Step 2): ACORN's library, acorn_query, hnsw_query, iRangeGraph search.")


if __name__ == "__main__":
    main()

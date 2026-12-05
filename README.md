# WARP: Workload-Aware Retrieval Planning for Range-Filtered ANN Search

Code for our CS 594 (Vector Databases) course project at the University of Illinois Chicago, Fall 2026:
**"When Does Local Density Matter? A Controlled Study of Workload-Aware Backend Selection for Range-Filtered ANN Search"**

Team: Piyush Sonawane and Jaaswand Kutre

## Overview

Range-filtered ANN search returns the nearest vectors to a query, but only among items whose attribute lies in a given range. Different indexes can be faster for different filters, so it is tempting to pick a backend per query.

Most of the time that choice is guided by **global selectivity**, the fraction of the whole dataset that passes the filter. We asked whether it helps to also look at **local density**, the fraction of the query's neighborhood that passes the filter.

We tested three hypotheses:

- **H1:** local density tells us something about the best backend beyond global selectivity.
- **H2:** a planner that uses local density has lower regret than one that uses selectivity only.
- **H3:** the probe that estimates local density costs at most 10% of the planner's end-to-end latency.

In our main setup, none of the three held. The probe estimates local density well, but one backend (iRangeGraph) wins most queries, so there is little for a planner to decide.

## What we compared

**Backends** (all run through [FANNBench](https://github.com/lmccccc/FANNBench)):

| Backend | Build parameters |
|---|---|
| Faiss HNSW with post-filtering | M=40, efConstruction=1000 |
| ACORN-gamma | gamma=25, M=40, M_beta=64 |
| iRangeGraph | M=40, efConstruction=1000 |

**Dataset:** SIFT1M (1M base vectors, 10,000 queries, 128 dimensions, L2 distance).

**Attributes** (integers in [0, 100000)):

- **A:** random, independent of the vectors (control).
- **B:** correlated with the vectors. We run k-means with 1,000 clusters and order the clusters by their mean first principal component (called `km10000` in the code).

**Workload:** every query gets 18 range filters (selectivity 0.1, 1, 5, 10, 25 and 50%, each with an easy, neutral and hard placement). That gives 180,000 query-filter pairs per attribute, split by query into 60% train, 20% validation and 20% test.

**Planners** (small decision trees):

| Planner | Inputs |
|---|---|
| A | global selectivity |
| B | global selectivity, probed local density, and their normalized difference (rho) |
| B* | global selectivity and exact local density (diagnostic only) |

**Metrics:** the oracle picks the fastest backend that reaches Recall@10 >= 0.9. Regret is `(T - T*) / T*`, where `T` includes planning time, the chosen search and any fallback searches, and `T*` is the oracle's time.

## Implementation details

- **Per-query timing.** FANNBench's query programs only print totals. `scripts/phase5/patch_backends.py` changes them to also write one line per query (latency, filter setup time, distance computations, result IDs) when `PERQUERY_OUT` is set.
- **ACORN filter map fix.** The query program wrote true/false into a filter map that expects 1 = false and 2 = true, which gave zero recall. The fix is in `patches/`.
- **ACORN search start.** The same patch script also fixes how the search picks its starting node.
- **ACORN pruning.** The newer ACORN code in FANNBench uses HNSW-style (RNG) pruning, which broke low-selectivity search for us (recall about 0.02 instead of 0.94 at 1% selectivity on A, ef=64). We build the ACORN index with the original pruning rule from commit `0621b860`.
- **Tuning.** For each backend, attribute and selectivity we sweep efSearch from 16 to 2048 on validation and keep the smallest value where 90% of pairs reach Recall@10 >= 0.9. Settings are frozen in `configs/` before the test split is run.
- **Measurements.** Each frozen setting is run three times and we take the median. Test queries run serially on one core. Train and validation jobs ran 11 at a time, which made them about 15 to 35% slower.
- **Oracle labels.** Backends within 3% of the fastest safe one count as ties. A pair where no backend reaches the recall target is marked UNSAFE and left out of regret.
- **Probe.** `scripts/bench/probe.cpp` runs an unfiltered HNSW search for 32 candidates (efSearch=32) and counts how many pass the filter.
- **Global selectivity.** `scripts/bench/sigma_g.cpp` counts passing items with two binary searches over the sorted attribute values.

## Repository layout

```
configs/          frozen search settings (main run and ACORN gamma = 12, 50)
data/attributes/  manifests for the generated attributes
docs/             Python requirements and notes from our server
external/         FANNBench fork (git submodule)
patches/          ACORN fix and our FANNBench vars.sh changes
results/          benchmark tables, labels, features, planners, evaluation logs
scripts/          attributes, workload, ground truth
scripts/phase5/   backend inputs, patching and index builds
scripts/bench/    tuning, benchmarking, probe, analysis, planners, evaluation
```

## Setup

We ran everything on a Chameleon Cloud bare-metal node (compute_skylake): 2 x Intel Xeon Gold 6126 (48 threads), 187 GB RAM, Ubuntu 24.04, GCC 13.3, CMake 3.28, Python 3.8. Some scripts and the `vars.sh` patch assume the repo is at `~/warp` (`/home/cc/warp` on our node), so adjust the paths if yours differs.

### 1. System packages and Python

```bash
sudo apt update
sudo apt install -y git tmux build-essential cmake libopenblas-dev

git clone https://github.com/piyushs11/warp.git ~/warp
cd ~/warp

conda create -y -n venv -c conda-forge --override-channels python=3.8
conda activate venv
pip install -r docs/requirements_py38.txt pyyaml
```

### 2. FANNBench

```bash
cd ~/warp
git submodule update --init external/FANNBench
cd external/FANNBench
git checkout -b acorn-range-fix
git am ~/warp/patches/0001-*.patch
git apply ~/warp/patches/vars_sh_node.diff

export FB=$HOME/warp/external/FANNBench
cd ~/warp
python scripts/phase5/patch_backends.py --fb $FB
```

### 3. Build the backends

```bash
FLAGS="-DFAISS_ENABLE_GPU=OFF -DFAISS_ENABLE_PYTHON=OFF -DBUILD_TESTING=OFF \
-DBUILD_SHARED_LIBS=ON -DFAISS_ENABLE_C_API=ON -DCMAKE_BUILD_TYPE=Release \
-DFAISS_OPT_LEVEL=avx2"

# Faiss (HNSW)
cd $FB/faiss
cmake -B build $FLAGS
make -C build -j16 faiss
make -C build generate_groundtruth hnsw_build hnsw_query

# ACORN (-fpermissive is needed with GCC 13)
cd $FB/ACORN
rm -rf build
cmake -B build $FLAGS -DCMAKE_CXX_FLAGS=-fpermissive
make -C build -j16 faiss
make -C build acorn_build acorn_query

# iRangeGraph
cd $FB/iRangeGraph
mkdir -p build && cd build
cmake .. && make -j16
```

If a build cannot find `nlohmann/json.hpp`:

```bash
export CPLUS_INCLUDE_PATH=$FB/ACORN/build/_deps/nlohmann_json-src/single_include
```

**ACORN builder with the original pruning.** Copy `$FB/ACORN` to `~/acorn_origprune`, restore the pruning block in `faiss/impl/ACORN.cpp` (function `shrink_neighbor_list`) to the version in commit `0621b860`, delete the copied `build/` folder, and build `acorn_build` with the same flags as above. We use this binary only to build the index.

### 4. Data

```bash
mkdir -p ~/warp/data/raw
cd ~/warp/data/raw
wget ftp://ftp.irisa.fr/local/texmex/corpus/sift.tar.gz
tar -xzf sift.tar.gz
```

Attribute A is FANNBench's random range attribute. Generate it with `run_attr_generator.sh` (in `$FB/FANNBench`, with `dataset=sift1M`):

```bash
cd $FB/FANNBench
bash run_attr_generator.sh
```

It should appear at `data/raw/sift/label/sel_1_100000_random/attr_sel_1_100000_random.json`. It is random, so a fresh copy may not match ours exactly.

### 5. Compile the probe and the selectivity timer

```bash
cd ~/warp
g++ -O3 -std=c++17 -mavx2 -fopenmp scripts/bench/probe.cpp \
    -I$FB/faiss -L$FB/faiss/build/faiss -lfaiss -o scripts/bench/probe
g++ -O3 -std=c++17 scripts/bench/sigma_g.cpp -o scripts/bench/sigma_g
export LD_LIBRARY_PATH=$FB/faiss/build/faiss:$LD_LIBRARY_PATH
```

## Running the experiments

All commands are run from `~/warp` with `FB` set as above.

### Attributes, workload and ground truth

```bash
python scripts/make_attributes.py --method kmeans --clusters 1000 --noise 0 --seed 2026
python scripts/make_workload.py
python scripts/phase5/prepare_backend_inputs.py
python scripts/bench/compute_gt.py
```

### Indexes

HNSW is shared by both attributes. iRangeGraph needs one index per attribute. ACORN uses one graph and is built with the original-pruning binary.

```bash
bash scripts/phase5/build_indexes.sh hnsw
bash scripts/phase5/build_indexes.sh irange_A
bash scripts/phase5/build_indexes.sh irange_B

~/acorn_origprune/build/demos/acorn_build sift1M 1000000 25 40 64 10 48 \
    data/raw/sift/sift_base.fvecs data/backends/inputs/attr_A.json \
    data/backends/index/acorn_M40_g25_Mb64.index 128
```

### Tuning and benchmarking

```bash
python scripts/bench/make_sets.py --split train,val,test

# sweep efSearch on validation and freeze the settings
python scripts/bench/run_jobs.py --set val --sweep --tag sweep_val --cores 13-23 --fb $FB
python scripts/bench/tune.py --set val --tag sweep_val

# frozen runs, three repeats each (test runs on a single core)
python scripts/bench/run_jobs.py --set train --frozen configs/frozen_params.yaml --repeats 3 --cores 13-23 --fb $FB
python scripts/bench/run_jobs.py --set val   --frozen configs/frozen_params.yaml --repeats 3 --cores 13-23 --fb $FB
python scripts/bench/run_jobs.py --set test  --frozen configs/frozen_params.yaml --repeats 3 --cores 13    --fb $FB

python scripts/bench/build_raw.py
```

Pick `--cores` to match your machine. The scripts refuse to change frozen settings or retrain planners after the test split has been used. The marker files from our runs are in `results/`, so to start from scratch, move them aside first.

### Probe, analysis and planners

The analysis scripts read one table per attribute and split, `results/raw/{A,B}_{train,val,test}.parquet`. The tables behind our report are included in the repo.

```bash
python scripts/bench/run_probe.py --sets train,val,test --L 32 --ef 32 --cores 2-3
python scripts/bench/h1_analysis.py --splits train,val
python scripts/bench/make_labels.py
python scripts/bench/make_features.py --splits train,val,test
python scripts/bench/train_planners.py
python scripts/bench/evaluate.py --split val
python scripts/bench/evaluate.py --split test
```

### Without a benchmark server

The raw tables and feature tables are committed, so the analysis and planners can be rerun without building any index. These commands overwrite some files under `results/processed/`.

```bash
python scripts/bench/h1_analysis.py --splits train,val
python scripts/bench/make_labels.py
python scripts/bench/train_planners.py --tag rerun
python scripts/bench/evaluate.py --tag rerun --split val
```

## Results

Test split, attribute B (correlated), mean regret against the oracle (lower is better):

| Policy | Mean regret |
|---|---|
| Always post-filter HNSW | 35.03 |
| Always ACORN | 19.06 |
| Always iRangeGraph | 0.0037 |
| Planner A (selectivity only) | 0.0046 |
| Planner B (with probe) | 0.7042 |
| Planner B* (exact local density) | 0.7042 |

| Hypothesis | Outcome | Why |
|---|---|---|
| H1 | not supported | information gain is small (0.0256 of 0.278 bits, p = 0.001) and no selectivity bucket has a mixed winner |
| H2 | not supported | A - B = -0.6996, 95% CI [-0.7065, -0.6928] |
| H3 | not supported | the probe takes 21.0% of Planner B's median latency (limit 10%) |

Other things we checked:

- The probe itself is accurate. Its median within-selectivity Spearman correlation with the exact local density (validation) is 0.993 on B and 0.865 on A.
- Without the probe cost, Planner B performs the same as Planner A. The learned tree uses the local features, but every leaf still picks iRangeGraph.
- With a smaller probe (L=8), H3 passes (8.7%) but H2 still fails.
- ACORN with gamma = 12 or 50, and a 256-bin histogram for global selectivity, do not change the verdict.
- Without iRangeGraph the backends are closer, but Planner B (0.0481) still does worse than Planner A (0.0064).

## Conclusion

Local density can be measured well, and it carries a small amount of real information, but in our workload it almost never changes which backend should run. iRangeGraph is the fastest safe choice for most queries at every selectivity level, so a planner that looks only at global selectivity reaches nearly the same decisions without paying for a probe.

The practical lesson for us: before building a more complex query planner, first check that the best backend actually changes with the new signal.

## Limitations and future work

- One dataset and scale (SIFT1M), one numeric attribute, one way of building the correlated attribute.
- One recall target (Recall@10 >= 0.9).
- Train and validation latencies were measured with jobs running in parallel.
- Each index setting in the main comparison was built once.
- Next we would try weaker and different kinds of correlation, stricter recall targets, other datasets and larger scales, and reusing the main search traversal instead of running a separate probe.

## Acknowledgments

This work was done for CS 594: Vector Databases, taught by Prof. A. Asudeh at UIC. Experiments ran on the [Chameleon Cloud](https://www.chameleoncloud.org/) testbed, supported by the National Science Foundation, under allocation CHI-261767. We build on FANNBench, Faiss, ACORN and iRangeGraph.

# Chess Puzzle Search

## 1. Environment & Requirements

### System Requirements

* Python 3.9+ (Python 3.10+ recommended)
* C++ compilation tools (required by `rocksdict` and `faiss-cpu` on certain platforms)

### Dependency Installation

Install the required Python packages using `requirements.txt`:

```bash
pip install -r requirements.txt
```

## 2. Data Preparation & Position Encoding

The preparation script downloads the raw Lichess puzzle database (`lichess_db_puzzle.csv.zst`), extracts subset CSVs, and encodes board states into 768-bit binary vectors.

### Run Verification Check

Verify the FEN position encoder logic against known board states:

```bash
python prepare_puzzles.py --check
```

### Process Datasets

Generate dataset subsets (100,000, 500,000, and 1,000,000 puzzles) and produce corresponding vector `.npy` files:

```bash
python prepare_puzzles.py
```

#### Output Artifacts in `data/`

* `puzzles_100000.csv`, `puzzles_500000.csv`, `puzzles_1000000.csv`: Raw record subsets.
* `vectors_100000.npy`, `vectors_500000.npy`, `vectors_1000000.npy`: 768-bit vector matrices.
* `ids_100000.npy`, `ids_500000.npy`, `ids_1000000.npy`: Row-aligned Puzzle IDs.

---

## 3. Building the RocksDB Store

The RocksDB store manages full puzzle metadata (moves, rating, themes, FEN) and builds inverted indexes for rating buckets and themes.

Build the database for a specific dataset size (e.g., 100,000 records):

```bash
python puzzle_store.py build --size 100000
```

To force a rebuild of an existing store, include `--rebuild`:

```bash
python puzzle_store.py build --size 100000 --rebuild
```

---

## 4. Building FAISS Binary Indexes

Construct the FAISS binary vector indexes (Flat, IVF, and HNSW) and save the mapping arrays to disk.

```bash
python faiss_indexes.py --size 100000
```

### Generated Index Files in `data/`

* `flat_100000.index`: Exact Hamming distance binary search index.
* `ivf_100000.index`: Inverted file binary index for fast approximate lookup.
* `hnsw_100000.index`: Graph-based HNSW binary index.
* `idmap_100000.npy`: Array mapping FAISS internal row indices to puzzle IDs.

*Note: If index files are missing when running search workflows, `puzzle_search.py` will build them automatically.*

---

## 5. Running Puzzle Searches

Query the database using single position searches across three modes:

1. **Plain Search**: Unconstrained binary vector nearest-neighbor lookup.
2. **Search-First (Post-Filtering)**: Overfetches vector candidates iteratively until rating and theme criteria are satisfied.
3. **Filter-First (Pre-Filtering)**: Queries RocksDB inverted indexes first and restricts FAISS binary search via `faiss.IDSelectorBatch`.

### Example CLI Queries

#### Run All Search Modes (Default Parameters)

```bash
python puzzle_search.py --size 100000
```

#### Filtered Search by Rating and Theme

```bash
python puzzle_search.py --size 100000 --min-rating 1400 --max-rating 1700 --theme mateIn2 --mode all
```

#### Specific Search Mode & Index Architecture

```bash
python puzzle_search.py --size 100000 --mode filter-first --index-type hnsw --min-rating 1500 --max-rating 1900 --theme fork --theme advantage --match all
```

#### Custom FEN Position Query

```bash
python puzzle_search.py --fen "rnbqkbnr/pp1ppppp/8/2p5/4P3/8/PPPP1PPP/RNBQKBNR w KQkq c6 0 2" --k 10 --mode plain
```

---

## 6. Running the Benchmark Suite & Exporting Data

The benchmark script runs a systematic experiment grid across 4 board positions, 3 index structures, 4 retrieval depths ($k \in \{5, 10, 20, 50\}$), 4 rating ranges, and 5 theme sets.

### Execute the Full Benchmark

Run the experiment grid across the dataset and record performance telemetry:

```bash
python benchmark.py --size 100000 --repetitions 3
```

### Custom Output Paths

Specify custom CSV and JSON report destinations:

```bash
python benchmark.py --size 100000 --repetitions 3 --output-csv data/experiment_runs.csv --output-json data/experiment_summary.json
```

### Benchmark Deliverables

* **CSV Telemetry File** (`data/benchmark_results.csv`): Detailed trial logs containing execution latency, candidate overfetch counts, result counts, and min/mean/max Hamming distance statistics.
* **JSON Aggregation Report** (`data/benchmark_summary.json`): Dataset-level summary stats featuring Mean, P50 (median), and P95 latency metrics grouped by search mode and FAISS index type.

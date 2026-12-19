# GLUE Benchmarks

Reproducible performance and storage benchmarks for `glue-container` (`glue-python`, version `1.0.2`).

## At a Glance

- **Purpose:** Transparent, repeatable measurements of ingestion, updates, deletes, random/top-k reads, fragmentation, and `optimize()` compaction across lifecycle and RAG-style workloads.
- **When GLUE fits RAG:** Storing structured chunks + `float32` embeddings + metadata in a single portable file with checksums, fast key-based reads, and bulk mutations inside `with c.batch():`.
- **When GLUE does not fit:** High-frequency single-item writes outside `batch()` (each standalone mutation flushes and calls `os.fsync()` for immediate durability), semantic/ANN vector similarity search, or heavy multi-writer concurrency.
- **Reference hardware profile:** ARM64 (`aarch64`), Linux kernel `6.8.0` (`glibc 2.35`), Python `3.10.12`, `ext4` filesystem.

## Reference Results (ARM64 `aarch64`, Python `3.10.12`, `ext4`)

> These two tables were measured with `glue-python` 1.0.x (format 1.0, native FNV-1a library). They are kept as the original reference; re-run them with 1.1.0 (format 2.0 by default) and replace them with your own numbers. Format 2.0 changes the checksum cost, not the structural behaviour described below.

### 1. Lifecycle Benchmark (`N = 100,000` objects, `512 B` initial -> `512 B` / `768 B` updates, `12,500` deletes)

| Phase | Time (`O(log M)` `bisect` `undo_chunks`) | Notes |
| :--- | :---: | :--- |
| Batch `add` (100,000) | `1.925 s` | Sequential + free-block allocation in `batch()` |
| Batch `update` same size (25,000) | `1.198 s` | Linear scaling after `bisect` fix on `undo_chunks` |
| Batch `update` grow size (25,000) | `1.521 s` | Linear scaling with reallocation |
| Batch `delete` (12,500) | `0.880 s` | Free-block coalescing with `bisect` |
| `optimize()` compaction | `1.470 s` | Fragmentation `0.417` -> `0.000`, `68.43 MB` -> `61.00 MB` |
| 10,000 sampled reads (before / after `optimize()`) | `0.126 s` / `0.120 s` | `8,728` hits in both passes |

### 2. RAG Batch Workload (`800` chars + `384`-dim `float32` vectors, `25` queries x `top_k=8` = `200` reads)

| Metric | `25,000` chunks (~`56.2 MiB` raw) | `50,000` chunks (~`112.4 MiB` raw) |
| :--- | :---: | :---: |
| `batch` ingest (`add`) | `0.8471 s` | `1.6648 s` |
| `batch` re-index (`10%` `update`) + drop (`5%` `delete`) | `0.4274 s` | `1.0097 s` |
| `optimize()` | `0.7419 s` | `1.4752 s` |
| `25` `top_k=8` query rounds (`200` reads) | `0.0747 s` | `0.1553 s` |
| Container size (initial -> after `optimize()`) | `61.92 MiB` -> `54.28 MiB` | `123.85 MiB` -> `108.54 MiB` |

*(Note: standalone `add`/`update`/`delete` calls outside `batch()` issue `os.fsync()` per operation for immediate durability, taking `764.42 s` on `25,000` RAG chunks without `batch()`.)*

## Native FNV library: no longer needed (format 2.0)

Since `glue-python` 1.1.0 new files use **format 2.0** with CRC32 checksums from the standard library, so the benchmarks below no longer depend on a compiled `_fnv1a64.so`. Legacy **format 1.0** files (FNV-1a 64-bit, byte-serial, about 0.7 GB/s even in C) are still supported; to benchmark them, build the optional library (`*.so` is git-ignored and not shipped):

```bash
cd ../glue-python
gcc -O2 -shared -fPIC -o src/glue_container/_fnv1a64.so src/glue_container/_fnv1a64.c
```

`bench_vs_sqlite.py` takes `--format 1|2` and `--no-native`, and prints `glue_format` and `glue_fnv_backend`, so every result states what it measured.

## GLUE vs SQLite vs loose files (`bench_vs_sqlite.py`)

Same payloads (~2.3 KiB: 800 chars JSON + 384 float32), 50,000 chunks, 10,000 random reads. SQLite: WAL, `synchronous=FULL`, 16 KiB pages (4 KiB pages shown for reference). Measured in an x86_64 Linux sandbox (2 vCPU, Python 3.13, SQLite 3.53.1) where `fsync` is almost free - single-write times therefore reflect CPU/IO volume, not disk latency. One run per column (not a median), so differences of ~10-20% are noise. Re-run on your own hardware and report your own numbers.

| | GLUE 2.0 (default, no native lib) | GLUE 1.x (native FNV) | GLUE 1.x (pure Python) | SQLite 16 KiB | SQLite 4 KiB | Loose files |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Bulk ingest (one commit) | 0.71 s | 0.68 s | 8.95 s | 0.42 s | 0.67 s | 1.06 s |
| 10,000 random reads | 0.085 s | 0.125 s | 2.11 s | 0.077 s | 0.066 s | 0.133 s |
| Open | 110 ms | 117 ms | 314 ms | 2 ms | 2 ms | - |
| Size (raw payload 118 MB) | 124 MB | 124 MB | 124 MB | 138 MB | 207 MB | - |
| One durable insert, 1,000 objects present | 1.8 ms | 2.1 ms | 6.4 ms | 0.20 ms | - | - |
| One durable insert, 10,000 objects present | 5.6 ms | 8.2 ms | 61 ms | 0.08 ms | - | - |

Reading the table honestly: for bulk ingest, random reads and size GLUE is in the same range as SQLite; it is **not** faster. Standalone durable writes are far slower because every commit rewrites the whole Key Store/Index/Free-Space Map (O(number of objects)), and opening loads the whole index into RAM. Use `batch()`. The format 2.0 change removed the checksum bottleneck (pure Python ingest 8.95 s -> 0.71 s) but not these structural limits.

## Many small samples: loading throughput (`bench_dataload.py`)

Compares loose files, GLUE 1.x/2.0, SQLite (16 KiB pages), a tar file with an offset index (WebDataset-style random access) and LMDB. The page cache was dropped before every timed run (as root, in a VM whose host may still cache). 2 vCPU, no GPU, so this measures **software overhead, not GPU utilisation**. Median of 3. Payload bytes are verified for every 7th sample on every backend. GLUE reads verify the per-record checksum by default; the "verify off" column of the JSON shows the cost.

**A: 100,000 samples x 4 KiB (token sequences), 410 MB**

| | Loose files | GLUE 1.x | GLUE 2.0 | SQLite | tar + index | LMDB |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Files/inodes | 100,258 | 2 | 2 | 2 | 3 | 4 |
| Space overhead | 0% | +2.7% | **+2.7%** | +33% | +13% | +101% |
| Random reads/s (1 process) | 16k | 16k | 20k | 25k | 25k | 50k |
| Sequential epoch, samples/s | 13k | 53k | 83k | 125k | 328k | 217k |
| Open | 0.01 ms | 204 ms | 193 ms | 0.1 ms | 20 ms | 0.06 ms |

**B: 20,000 samples of 16-160 KB (image-like, mean ~75 KB), 1.5 GB**

| | Loose files | GLUE 1.x | GLUE 2.0 | SQLite | tar + index | LMDB |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Random reads/s (1 process) | 9.9k | 4.5k | 8.1k | 6.4k | 12.8k | 10.7k |
| Sequential epoch, samples/s | 10k | 7.5k | 25k | 21k | 21k | 27k |

What this shows, and does not show: GLUE removes the per-file inode cost (100k files -> 1) and has the lowest space overhead for small records, but it is **not** a faster loader than tar+index or LMDB, and opening a very large container is slow because the whole index is loaded. GLUE verifies a checksum on every record read by default (it catches accidental corruption, not tampering); tar and LMDB do not. Nothing here says anything about training throughput on a GPU.

## Does the storage keep the accelerator busy? (`bench_gpu_loader.py`)

Trains a small stand-in model (an MLP on raw bytes, `--compute light|medium|heavy`) for one shuffled epoch through a PyTorch `DataLoader` that reads from each backend, and reports samples/s, `data_wait_pct` (share of wall time the loop waited for data, i.e. the accelerator was idle) and the time to the first batch. `compute_only_samples_s` is the same model fed from memory: a backend that reaches it is not the bottleneck for that model on that machine.

```bash
pip install torch lmdb numpy          # Colab already has torch
python3 bench_gpu_loader.py --scenario A --n 100000 --root /content/glue-gpu --compute light  --workers 2 --out gpuA_light.json
python3 bench_gpu_loader.py --scenario B --n 20000  --root /content/glue-gpu --compute medium --workers 2 --out gpuB_medium.json
```

Status: **no reference numbers are published yet.** The script was functionally tested on a CPU-only machine (data integrity checks, all backends, `--workers 0` and `>0`); it has not been run on a GPU by its author. Shared GPUs (Colab/Kaggle) differ between sessions: run it several times, report min/median/max and the `env` block (GPU model, CPU count, torch version). A light model on a fast loader will show ~0% waiting for *every* backend; the interesting regime is a light model with many small samples.

## How to Reproduce on Any Machine

```bash
python3 env_info.py
python3 bench_100k_lifecycle.py --count 100000 --seed 42
python3 bench_rag_batch.py --chunks 50000 --chunk-chars 800 --emb-dim 384 --top-k 8 --queries 25 --seed 42
python3 bench_vs_sqlite.py --format 2          # add --format 1 [--no-native] for the legacy format
pip install lmdb && python3 bench_dataload.py --scenario A --n 100000 --root /tmp/glue-dl --out A.json
```

For quick smoke tests on constrained machines, pass `--count 5000` or `--chunks 2000`.

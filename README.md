# GLUE Benchmarks

Reproducible performance and storage benchmarks for `glue-container` (`glue-python`, version `1.0.2`).

## At a Glance

- **Purpose:** Transparent, repeatable measurements of ingestion, updates, deletes, random/top-k reads, fragmentation, and `optimize()` compaction across lifecycle and RAG-style workloads.
- **When GLUE fits RAG:** Storing structured chunks + `float32` embeddings + metadata in a single portable file with checksums, fast key-based reads, and bulk mutations inside `with c.batch():`.
- **When GLUE does not fit:** High-frequency single-item writes outside `batch()` (each standalone mutation flushes and calls `os.fsync()` for immediate durability), semantic/ANN vector similarity search, or heavy multi-writer concurrency.
- **Reference hardware profile:** ARM64 (`aarch64`), Linux kernel `6.8.0` (`glibc 2.35`), Python `3.10.12`, `ext4` filesystem.

## Reference Results (ARM64 `aarch64`, Python `3.10.12`, `ext4`)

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

## Prerequisite: native FNV-1a library

The timings above were produced with the optional native checksum library. It is **not** shipped prebuilt (`*.so` is git-ignored), so build it first or the benchmarks fall back to pure Python and run roughly 5-12x slower on ingest/read:

```bash
cd ../glue-python
gcc -O2 -shared -fPIC -o src/glue_container/_fnv1a64.so src/glue_container/_fnv1a64.c
```

Each benchmark/report should state which backend was used (`bench_vs_sqlite.py` prints `glue_fnv_backend`).

## GLUE vs SQLite vs loose files (`bench_vs_sqlite.py`)

Same payloads (~2.3 KiB: 800 chars JSON + 384 float32), 50,000 chunks, 10,000 random reads. SQLite: WAL, `synchronous=FULL`, 16 KiB pages (4 KiB pages shown for reference). Measured by a third party in an x86_64 Linux sandbox (Python 3.13, SQLite 3.53.1) where `fsync` is almost free - single-write times therefore reflect CPU/IO volume, not disk latency. Re-run on your own hardware.

| | GLUE (native FNV) | GLUE (pure Python) | SQLite 16 KiB | SQLite 4 KiB | Loose files |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Bulk ingest (one commit) | 0.73 s | 9.0 s | 0.45 s | 0.65 s | 0.91 s |
| 10,000 random reads | 0.096 s | 1.65 s | 0.077 s | 0.060 s | 0.106 s |
| Open | 77 ms | 305 ms | 0.8 ms | 1.1 ms | - |
| Size (raw payload 118 MB) | 124 MB | 124 MB | 138 MB | 207 MB | - |
| One durable insert, 1,000 objects present | 1.6 ms | - | 0.18 ms | - | - |
| One durable insert, 10,000 objects present | 7.1 ms | - | 0.07 ms | - | - |

Reading the table honestly: for bulk ingest, random reads and size GLUE is in the same range as SQLite; it is **not** faster. Standalone durable writes are far slower because every commit rewrites the whole Key Store/Index/Free-Space Map (O(number of objects)), and opening loads the whole index into RAM. Use `batch()`.

## How to Reproduce on Any Machine

```bash
python3 env_info.py
python3 bench_100k_lifecycle.py --count 100000 --seed 42
python3 bench_rag_batch.py --chunks 50000 --chunk-chars 800 --emb-dim 384 --top-k 8 --queries 25 --seed 42
```

For quick smoke tests on constrained machines, pass `--count 5000` or `--chunks 2000`.

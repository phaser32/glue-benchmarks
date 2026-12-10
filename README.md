# GLUE Benchmarks

Reproducible performance and storage benchmarks for `glue-container` (`glue-python`, version `1.0.1`).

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

## How to Reproduce on Any Machine

```bash
python3 env_info.py
python3 bench_100k_lifecycle.py --count 100000 --seed 42
python3 bench_rag_batch.py --chunks 50000 --chunk-chars 800 --emb-dim 384 --top-k 8 --queries 25 --seed 42
```

For quick smoke tests on constrained machines, pass `--count 5000` or `--chunks 2000`.

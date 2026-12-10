from __future__ import annotations

import argparse
import json
import random
import struct
import sys
import tempfile
import time
from pathlib import Path

DEFAULT_SRC = Path(__file__).resolve().parent.parent / "glue-python" / "src"


def run_rag_batch(
    chunks: int,
    chunk_chars: int,
    emb_dim: int,
    top_k: int,
    queries: int,
    seed: int,
    src_dir: Path,
) -> dict[str, object]:
    if str(src_dir) not in sys.path:
        sys.path.insert(0, str(src_dir))
    from glue_container import GlueContainer

    rng = random.Random(seed + 1000)
    vocab = [
        "fatturazione", "elettronica", "sdi", "peppol", "xml", "ubl", "xrechnung",
        "zugferd", "indice", "checksum", "footer", "compattazione", "retrieval",
        "chunk", "embedding", "vettore", "query", "latenza", "container", "offset",
    ]

    records: list[tuple[str, bytes]] = []
    raw_bytes = 0
    for i in range(chunks):
        cid = f"chunk_{i:06d}"
        words = [rng.choice(vocab) for _ in range(max(20, chunk_chars // 9))]
        text = " ".join(words)[:chunk_chars]
        vec = [round(rng.uniform(-1.0, 1.0), 6) for _ in range(emb_dim)]
        vec_bytes = struct.pack(f"<{emb_dim}f", *vec)
        meta = json.dumps(
            {
                "chunk_id": cid,
                "doc_id": f"doc_{i // 10:05d}",
                "text": text,
                "embedding_bytes_len": len(vec_bytes),
            },
            ensure_ascii=False,
        ).encode("utf-8")
        payload = meta + b"\n__VEC__\n" + vec_bytes
        raw_bytes += len(payload)
        records.append((cid, payload))

    with tempfile.TemporaryDirectory() as tmp:
        gp = Path(tmp) / f"rag_{chunks}_{emb_dim}d.glue"
        t0 = time.perf_counter()
        with GlueContainer.create(gp, overwrite=True) as c:
            with c.batch():
                for cid, payload in records:
                    c.add(cid, payload)
        dt_ingest = time.perf_counter() - t0
        size_initial = gp.stat().st_size

        chunk_ids = [cid for cid, _ in records]
        t0 = time.perf_counter()
        with GlueContainer.open(gp, read_only=True) as c:
            for _ in range(queries):
                picked = rng.sample(chunk_ids, min(top_k, len(chunk_ids)))
                for cid in picked:
                    assert c.read(cid, verify_checksum=True) is not None
        dt_queries = time.perf_counter() - t0

        n_reidx = max(1, chunks // 10)
        n_drop = max(1, chunks // 20)
        reidx_ids = chunk_ids[:n_reidx]
        drop_ids = chunk_ids[n_reidx : n_reidx + n_drop]

        updated: list[tuple[str, bytes]] = []
        for cid in reidx_ids:
            new_vec = struct.pack(f"<{emb_dim}f", *[rng.uniform(-1.0, 1.0) for _ in range(emb_dim)])
            meta = json.dumps({"chunk_id": cid, "reindexed": True}, ensure_ascii=False).encode("utf-8")
            updated.append((cid, meta + b"\n__VEC__\n" + new_vec))

        t0 = time.perf_counter()
        with GlueContainer.open(gp) as c:
            with c.batch():
                for cid, payload in updated:
                    c.update(cid, payload)
                for cid in drop_ids:
                    c.delete(cid)
        dt_mutate = time.perf_counter() - t0
        size_before_opt = gp.stat().st_size

        t0 = time.perf_counter()
        with GlueContainer.open(gp) as c:
            c.optimize()
        dt_optimize = time.perf_counter() - t0
        size_after_opt = gp.stat().st_size

    return {
        "chunks": chunks,
        "chunk_chars": chunk_chars,
        "emb_dim": emb_dim,
        "top_k": top_k,
        "queries": queries,
        "seed": seed,
        "raw_payload_bytes": raw_bytes,
        "batch_ingest_s": round(dt_ingest, 4),
        "container_initial_bytes": size_initial,
        "topk_queries_s": round(dt_queries, 4),
        "batch_reidx_drop_s": round(dt_mutate, 4),
        "container_before_opt_bytes": size_before_opt,
        "optimize_s": round(dt_optimize, 4),
        "container_after_opt_bytes": size_after_opt,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Reproducible GLUE RAG batch benchmark")
    parser.add_argument("--chunks", type=int, default=50000)
    parser.add_argument("--chunk-chars", type=int, default=800)
    parser.add_argument("--emb-dim", type=int, default=384)
    parser.add_argument("--top-k", type=int, default=8)
    parser.add_argument("--queries", type=int, default=25)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--src-dir", type=Path, default=DEFAULT_SRC)
    args = parser.parse_args()
    print(
        json.dumps(
            run_rag_batch(
                args.chunks, args.chunk_chars, args.emb_dim, args.top_k, args.queries, args.seed, args.src_dir
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()

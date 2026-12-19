"""GLUE vs SQLite vs loose files on the same RAG-like payloads.

SQLite is configured fairly: WAL, synchronous=FULL (a durable commit like GLUE's), 16 KiB pages
(the default 4 KiB pages waste ~2x space on ~2.3 KB values). Single-write numbers include fsync, so they
depend heavily on the disk; run on the hardware you care about.

    python3 bench_vs_sqlite.py --chunks 50000 --src-dir ../glue-python/src
"""
from __future__ import annotations

import argparse
import json
import os
import random
import shutil
import sqlite3
import sys
import tempfile
import time
from pathlib import Path

DEFAULT_SRC = Path(__file__).resolve().parent.parent / "glue-python" / "src"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--chunks", type=int, default=50000)
    ap.add_argument("--reads", type=int, default=10000)
    ap.add_argument("--single-ops", type=int, default=100)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--format", type=int, choices=(1, 2), default=2,
                    help="GLUE on-disk format: 2 = CRC32 (default, glue-python >= 1.1.0), 1 = legacy FNV-1a")
    ap.add_argument("--no-native", action="store_true", help="ignore the optional native FNV library")
    ap.add_argument("--src-dir", type=Path, default=DEFAULT_SRC)
    ap.add_argument("--tmp-dir", type=Path, default=None)
    a = ap.parse_args()
    sys.path.insert(0, str(a.src_dir))
    from glue_container import GlueContainer
    from glue_container import container as gc
    if a.no_native:
        gc._FNV1A64_C = None

    rng = random.Random(a.seed)
    data = [(f"chunk_{i:06d}", json.dumps({"id": i, "text": "x" * 800}).encode() + b"\n" + rng.randbytes(384 * 4))
            for i in range(a.chunks)]
    raw_mb = sum(len(p) for _, p in data) / 1e6
    sample = [f"chunk_{rng.randrange(a.chunks):06d}" for _ in range(a.reads)]
    T = time.perf_counter
    out: dict[str, object] = {
        "chunks": a.chunks, "raw_payload_mb": round(raw_mb, 1), "sqlite_version": sqlite3.sqlite_version,
        "glue_format": a.format,
        "glue_fnv_backend": "native (.so)" if getattr(gc, "_FNV1A64_C", None) else "pure-python",
    }
    d = Path(tempfile.mkdtemp(dir=a.tmp_dir))
    size = lambda p: round(sum(f.stat().st_size for f in Path(p).rglob("*") if f.is_file()) / 1e6, 1) if Path(p).is_dir() else round(Path(p).stat().st_size / 1e6, 1)

    gp = d / "a.glue"
    t = T()
    with GlueContainer.create(gp, format_version=a.format) as c, c.batch():
        for k, p in data:
            c.add(k, p)
    out["glue_ingest_s"] = round(T() - t, 3)
    t = T(); c = GlueContainer.open(gp, read_only=True); out["glue_open_s"] = round(T() - t, 4)
    t = T()
    for k in sample:
        c.read(k)
    out["glue_read_s"] = round(T() - t, 3); c.close(); out["glue_size_mb"] = size(gp)

    for page in (4096, 16384):
        sp = d / f"s{page}.db"
        db = sqlite3.connect(sp)
        db.execute(f"PRAGMA page_size={page}"); db.execute("PRAGMA journal_mode=WAL"); db.execute("PRAGMA synchronous=FULL")
        db.execute("CREATE TABLE kv(k TEXT PRIMARY KEY, v BLOB)")
        t = T()
        with db:
            db.executemany("INSERT INTO kv VALUES(?,?)", data)
        out[f"sqlite_{page}_ingest_s"] = round(T() - t, 3); db.close()
        t = T(); db = sqlite3.connect(sp); db.execute("SELECT count(*) FROM kv").fetchone(); out[f"sqlite_{page}_open_s"] = round(T() - t, 4)
        t = T()
        for k in sample:
            db.execute("SELECT v FROM kv WHERE k=?", (k,)).fetchone()
        out[f"sqlite_{page}_read_s"] = round(T() - t, 3); db.close(); out[f"sqlite_{page}_size_mb"] = size(sp)

    fd = d / "files"; fd.mkdir()
    t = T()
    for k, p in data:
        (fd / k).write_bytes(p)
    out["files_ingest_s"] = round(T() - t, 3)
    t = T()
    for k in sample:
        (fd / k).read_bytes()
    out["files_read_s"] = round(T() - t, 3)

    single = {}
    for n in (1000, min(10000, a.chunks)):
        gp = d / f"g{n}.glue"
        with GlueContainer.create(gp, format_version=a.format) as c:
            with c.batch():
                for k, p in data[:n]:
                    c.add(k, p)
            t = T()
            for i in range(a.single_ops):
                c.add(f"new_{i}", data[i][1])
            g = (T() - t) / a.single_ops * 1000
        db = sqlite3.connect(d / f"q{n}.db", isolation_level=None)
        db.execute("PRAGMA page_size=16384"); db.execute("PRAGMA journal_mode=WAL"); db.execute("PRAGMA synchronous=FULL")
        db.execute("CREATE TABLE kv(k TEXT PRIMARY KEY, v BLOB)")
        db.execute("BEGIN"); db.executemany("INSERT INTO kv VALUES(?,?)", data[:n]); db.execute("COMMIT")
        t = T()
        for i in range(a.single_ops):
            db.execute("INSERT INTO kv VALUES(?,?)", (f"new_{i}", data[i][1]))
        s = (T() - t) / a.single_ops * 1000
        db.close()
        single[str(n)] = {"glue_ms_per_op": round(g, 2), "sqlite_ms_per_op": round(s, 3)}
    out["single_durable_insert_with_existing_objects"] = single
    shutil.rmtree(d, ignore_errors=True)
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()

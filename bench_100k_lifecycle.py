from __future__ import annotations

import argparse
import json
import os
import random
import sys
import tempfile
import time
from pathlib import Path

DEFAULT_SRC = Path(__file__).resolve().parent.parent / "glue-python" / "src"


def run_lifecycle(count: int, seed: int, sample_reads: int, src_dir: Path) -> dict[str, object]:
    if str(src_dir) not in sys.path:
        sys.path.insert(0, str(src_dir))
    from glue_container import GlueContainer

    p_init = os.urandom(512)
    p_upd_same = os.urandom(512)
    p_upd_grow = os.urandom(768)

    from glue_container.exceptions import GlueException

    def read_sample(gc: GlueContainer, keys: list[str]) -> int:
        hits = 0
        for k in keys:
            try:
                if gc.read(k) is not None:
                    hits += 1
            except GlueException:
                pass
        return hits

    with tempfile.TemporaryDirectory() as tmp:
        gp = Path(tmp) / f"lifecycle_{count}.glue"
        gc = GlueContainer.create(gp, overwrite=True)

        t0 = time.perf_counter()
        with gc.batch():
            for i in range(count):
                gc.add(f"k_{i:06d}", p_init)
        dt_add = time.perf_counter() - t0

        t0 = time.perf_counter()
        with gc.batch():
            for i in range(0, count // 4):
                gc.update(f"k_{i:06d}", p_upd_same)
        dt_upd_same = time.perf_counter() - t0

        t0 = time.perf_counter()
        with gc.batch():
            for i in range(count // 4, count // 2):
                gc.update(f"k_{i:06d}", p_upd_grow)
        dt_upd_grow = time.perf_counter() - t0

        t0 = time.perf_counter()
        with gc.batch():
            for i in range(count // 2, (3 * count) // 4, 2):
                gc.delete(f"k_{i:06d}")
        dt_del = time.perf_counter() - t0

        st_before = gc.stats()
        rng = random.Random(seed)
        sample_keys = [f"k_{rng.randrange(count):06d}" for _ in range(sample_reads)]

        t0 = time.perf_counter()
        hits_before = read_sample(gc, sample_keys)
        dt_read_before = time.perf_counter() - t0

        t0 = time.perf_counter()
        gc.optimize()
        dt_opt = time.perf_counter() - t0
        st_after = gc.stats()

        t0 = time.perf_counter()
        hits_after = read_sample(gc, sample_keys)
        dt_read_after = time.perf_counter() - t0

        gc.close()

    return {
        "count": count,
        "seed": seed,
        "batch_add_s": round(dt_add, 4),
        "batch_update_same_s": round(dt_upd_same, 4),
        "batch_update_grow_s": round(dt_upd_grow, 4),
        "batch_delete_s": round(dt_del, 4),
        "read_before_opt_s": round(dt_read_before, 4),
        "read_hits_before_opt": hits_before,
        "optimize_s": round(dt_opt, 4),
        "read_after_opt_s": round(dt_read_after, 4),
        "read_hits_after_opt": hits_after,
        "before_optimize": {
            "free_blocks": st_before["free_blocks"],
            "free_bytes": st_before["free_bytes"],
            "fragmentation_ratio": round(st_before["fragmentation_ratio"], 4),
            "file_size": st_before["file_size"],
        },
        "after_optimize": {
            "object_count": st_after["object_count"],
            "fragmentation_ratio": round(st_after["fragmentation_ratio"], 4),
            "file_size": st_after["file_size"],
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Reproducible GLUE lifecycle benchmark")
    parser.add_argument("--count", type=int, default=100000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--sample-reads", type=int, default=10000)
    parser.add_argument("--src-dir", type=Path, default=DEFAULT_SRC)
    args = parser.parse_args()
    print(json.dumps(run_lifecycle(args.count, args.seed, args.sample_reads, args.src_dir), indent=2))


if __name__ == "__main__":
    main()

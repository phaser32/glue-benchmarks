#!/usr/bin/env python3
"""Small-sample data loading benchmark: loose files vs GLUE 1.x/2.0 vs SQLite vs tar+index vs LMDB.

Measures SOFTWARE overhead of reading many small samples (token sequences, thumbnails, chunks).
It does NOT measure GPU utilisation or real network/disk-array latency. Report the machine
(the JSON output includes an "env" block) next to every number, and repeat on your own hardware.

    pip install lmdb
    python3 bench_dataload.py --scenario A --n 100000 --root /tmp/glue-dl --out A.json   # 100k x 4 KB
    python3 bench_dataload.py --scenario B --n 20000  --root /tmp/glue-dl --out B.json   # 20k x ~75 KB

Run as root on Linux (or `sudo` on macOS, which uses `purge`) to drop the OS page cache before each
timed run; otherwise reads are served from RAM and the result says drop_caches_available=false.
"""
import argparse, json, multiprocessing as mp, os, platform, random, shutil, sqlite3, struct, subprocess, sys, tarfile, time, zlib
from pathlib import Path

_HERE = Path(__file__).resolve().parent
_ap0 = argparse.ArgumentParser(add_help=False)
_ap0.add_argument("--src-dir", type=Path, default=_HERE.parent / "glue-python" / "src")
_known, _ = _ap0.parse_known_args()
sys.path.insert(0, str(_known.src_dir))
from glue_container import GlueContainer  # noqa: E402
try:
    import lmdb  # noqa: E402
except ImportError:
    lmdb = None


def sizes_for(scn, n):
    r = random.Random(1234)
    if scn == "A":   # token sequences: 1024 x int32 = 4 KB, fixed
        return [4096] * n
    # B: image-like samples, 16..160 KB (mean ~64 KB)
    return [int(r.triangular(16_000, 160_000, 48_000)) for _ in range(n)]


def payload(i, size):
    return random.Random(i).randbytes(size)


def drop_caches():
    try:
        os.sync()
        if sys.platform == "darwin":
            return subprocess.run(["purge"], capture_output=True).returncode == 0
        with open("/proc/sys/vm/drop_caches", "w") as f:
            f.write("3")
        return True
    except (OSError, FileNotFoundError):
        return False


def tree_stats(root):
    files = dirs = size = 0
    for dp, dn, fn in os.walk(root):
        dirs += len(dn)
        for f in fn:
            files += 1
            size += os.path.getsize(os.path.join(dp, f))
    return files + dirs + 1, size   # inodes (approx: files+dirs+root), bytes


# ---------------------------------------------------------------- backends
class Loose:
    name = "loose files"
    def build(self, root, sizes):
        base = Path(root) / "loose"
        for d in range(256):
            (base / f"{d:02x}").mkdir(parents=True)
        for i, s in enumerate(sizes):
            with open(base / f"{i % 256:02x}" / f"{i}.bin", "wb") as f:
                f.write(payload(i, s))
        os.sync()
        return base
    def open(self, base): self.base = base; return self
    def get(self, i):
        with open(f"{self.base}/{i % 256:02x}/{i}.bin", "rb") as f:
            return f.read()
    def close(self): pass


class Glue:
    name = "GLUE 2.0 CRC32 (verify on)"
    verify = True
    fmt = 2
    def build(self, root, sizes):
        p = Path(root) / "d.glue"
        c = GlueContainer.create(p, format_version=self.fmt)
        with c.batch():
            for i, s in enumerate(sizes):
                c.add(f"s{i:07d}", payload(i, s))
        c.close() if hasattr(c, "close") else None
        os.sync()
        return p
    def open(self, p):
        self.c = GlueContainer.open(p, read_only=True); return self
    def get(self, i):
        return self.c.read(f"s{i:07d}", verify_checksum=self.verify)["data"]
    def close(self):
        if hasattr(self.c, "close"): self.c.close()


class GlueV1(Glue):
    name = "GLUE 1.x FNV-1a (verify on)"
    fmt = 1


class GlueNoVerify(Glue):
    name = "GLUE 2.0 (verify off)"
    verify = False
    def build(self, root, sizes):
        """Never builds: it reads the file written by Glue (same dataset), which lives in a sibling directory."""
        p = Path(root).parent / "Glue" / "d.glue"
        if not p.exists():
            raise RuntimeError("GlueNoVerify reuses the file built by Glue: build Glue first")
        return p


class Sqlite:
    name = "SQLite (16K pages)"
    def build(self, root, sizes):
        p = Path(root) / "d.sqlite"
        db = sqlite3.connect(p)
        db.execute("PRAGMA page_size=16384")
        db.execute("CREATE TABLE t(id INTEGER PRIMARY KEY, d BLOB)")
        with db:
            db.executemany("INSERT INTO t VALUES(?,?)", ((i, payload(i, s)) for i, s in enumerate(sizes)))
        db.close()
        os.sync()
        return p
    def open(self, p):
        self.db = sqlite3.connect(f"file:{p}?mode=ro", uri=True); return self
    def get(self, i):
        return self.db.execute("SELECT d FROM t WHERE id=?", (i,)).fetchone()[0]
    def close(self): self.db.close()


class TarIdx:
    name = "tar + offset index"
    def build(self, root, sizes):
        p = Path(root) / "d.tar"
        idx = []
        with tarfile.open(p, "w", format=tarfile.USTAR_FORMAT) as tf:
            import io
            for i, s in enumerate(sizes):
                ti = tarfile.TarInfo(f"{i}.bin"); ti.size = s
                tf.addfile(ti, io.BytesIO(payload(i, s)))
        # index built by one sequential scan (as WebDataset-style tooling does)
        with tarfile.open(p, "r") as tf:
            for m in tf:
                idx.append((m.offset_data, m.size))
        with open(str(p) + ".idx", "wb") as f:
            for off, sz in idx:
                f.write(struct.pack("<QQ", off, sz))
        os.sync()
        return p
    def open(self, p):
        self.fd = os.open(p, os.O_RDONLY)
        raw = Path(str(p) + ".idx").read_bytes()
        self.idx = list(struct.iter_unpack("<QQ", raw)); return self
    def get(self, i):
        off, sz = self.idx[i]
        return os.pread(self.fd, sz, off)
    def close(self): os.close(self.fd)


class Lmdb:
    name = "LMDB"
    def build(self, root, sizes):
        p = Path(root) / "d.lmdb"
        total = sum(sizes)
        env = lmdb.open(str(p), map_size=int(total * 1.5) + (1 << 28), subdir=True, sync=True)
        i = 0
        while i < len(sizes):
            with env.begin(write=True) as txn:
                for j in range(i, min(i + 5000, len(sizes))):
                    txn.put(struct.pack(">Q", j), payload(j, sizes[j]))
            i += 5000
        env.sync(); env.close(); os.sync()
        return p
    def open(self, p):
        self.env = lmdb.open(str(p), readonly=True, lock=False, subdir=True)
        self.txn = self.env.begin(); return self
    def get(self, i):
        return bytes(self.txn.get(struct.pack(">Q", i)))
    def close(self): self.env.close()


BACKENDS = [Loose, GlueV1, Glue, GlueNoVerify, Sqlite, TarIdx] + ([Lmdb] if lmdb else [])


# ---------------------------------------------------------------- measuring
def worker(args):
    cls, path, idxs = args
    b = cls().open(path)
    t = time.perf_counter()
    n = 0
    for i in idxs:
        n += len(b.get(i))
    dt = time.perf_counter() - t
    b.close()
    return dt, n


def median(x): x = sorted(x); return x[len(x) // 2]


def run(scn, n, root, reps, nreads, workers_list):
    sizes = sizes_for(scn, n)
    total = sum(sizes)
    crcs = {}
    import glue_container
    res = {"scenario": scn, "n": n, "payload_mb": round(total / 1e6, 1), "backends": {},
           "env": {"platform": platform.platform(), "machine": platform.machine(), "python": platform.python_version(),
                   "cpus": os.cpu_count(), "sqlite": sqlite3.sqlite_version,
                   "lmdb": ".".join(map(str, lmdb.version())) if lmdb else None,
                   "glue_container": getattr(glue_container, "__version__", "?")}}
    paths = {}
    cold = drop_caches()
    res["drop_caches_available"] = cold
    for cls in BACKENDS:
        b = cls()
        if cls is GlueNoVerify:
            paths[cls] = paths[Glue]
            r = {"build_s": None}
        else:
            d = Path(root) / cls.__name__
            d.mkdir(parents=True)
            t = time.perf_counter()
            paths[cls] = b.build(d, sizes)
            r = {"build_s": round(time.perf_counter() - t, 2)}
            inodes, bytes_ = tree_stats(d)
            r["inodes"] = inodes
            r["disk_mb"] = round(bytes_ / 1e6, 1)
            r["overhead_pct"] = round((bytes_ - total) / total * 100, 1)
        res["backends"][cls.name] = r

    rnd = random.Random(99)
    order = [rnd.randrange(n) for _ in range(nreads)]
    for cls in BACKENDS:
        r = res["backends"][cls.name]
        path = paths[cls]
        # correctness (untimed): every 7th sample, full CRC
        b = cls().open(path)
        for i in range(0, n, 7):
            data = b.get(i)
            if len(data) != sizes[i] or data != payload(i, sizes[i]):
                raise SystemExit(f"DATA MISMATCH backend={cls.name} i={i}")
        b.close()
        # open time
        ts = []
        for _ in range(reps):
            t = time.perf_counter(); b = cls().open(path); b.get(0); ts.append(time.perf_counter() - t); b.close()
        r["open_ms"] = round(median(ts) * 1000, 2)
        # random reads, 1 process
        for w in workers_list:
            ts = []
            for _ in range(reps):
                drop_caches()
                chunks = [order[k::w] for k in range(w)]
                t = time.perf_counter()
                if w == 1:
                    worker((cls, path, chunks[0]))
                else:
                    with mp.get_context("fork").Pool(w) as pool:
                        pool.map(worker, [(cls, path, c) for c in chunks])
                ts.append(time.perf_counter() - t)
            r[f"rand_{w}w_samples_s"] = int(nreads / median(ts))
        # sequential epoch
        ts = []
        for _ in range(reps):
            drop_caches()
            t = time.perf_counter()
            worker((cls, path, range(n)))
            ts.append(time.perf_counter() - t)
        r["seq_samples_s"] = int(n / median(ts))
        r["seq_mb_s"] = int(total / 1e6 / median(ts))
        print(json.dumps({cls.name: r}), flush=True)
    return res


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--scenario", choices=["A", "B"], required=True)
    ap.add_argument("--n", type=int, required=True)
    ap.add_argument("--root", required=True)
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--nreads", type=int, default=20000)
    ap.add_argument("--workers", default="1,2")
    ap.add_argument("--out")
    ap.add_argument("--src-dir", type=Path, default=_known.src_dir, help="path to glue-python/src")
    a = ap.parse_args()
    root = Path(a.root)
    if root.exists():
        shutil.rmtree(root)
    root.mkdir(parents=True)
    res = run(a.scenario, a.n, root, a.reps, min(a.nreads, a.n), [int(x) for x in a.workers.split(",")])
    if a.out:
        Path(a.out).write_text(json.dumps(res, indent=1))
    shutil.rmtree(root)

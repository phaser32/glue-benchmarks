#!/usr/bin/env python3
"""Does the storage format keep the accelerator busy? (PyTorch DataLoader over many small samples)

For every storage backend (loose files, GLUE 1.x, GLUE 2.0, SQLite, tar+index, LMDB) this script builds the
same synthetic dataset, then trains a small stand-in model for one epoch with a shuffled DataLoader and
reports, per backend:

  * samples/s end to end,
  * data_wait_pct: the share of wall time the training loop spent WAITING for the next batch
    (the accelerator is idle during that time),
  * first_batch_s: latency until the first batch arrives (includes opening the container).

It also reports compute_only_samples_s (the same model fed from memory): if a backend reaches that
number, the storage is not the bottleneck for this model on this machine; if it stays far below, it is.

The model is a stand-in (MLP on raw bytes), not a real network: its only job is to create a controllable
amount of GPU work (--compute light|medium|heavy). The interesting question is for which compute level
the data loading starts to limit throughput. Runs on CPU if no GPU is present (then the "accelerator"
is the CPU and the numbers only show relative loader cost).

    pip install torch lmdb numpy
    python3 bench_gpu_loader.py --scenario A --n 100000 --root /content/glue-gpu --out gpuA.json
    python3 bench_gpu_loader.py --scenario B --n 20000  --root /content/glue-gpu --out gpuB.json --workers 4

Report the JSON "env" block (GPU model, CPU count, torch version) next to every number. Free/shared GPUs
(e.g. Colab) vary from session to session: repeat several times and give min/median/max.
"""
import argparse
import json
import os
import platform
import shutil
import sys
import time
from pathlib import Path

_HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(_HERE))

import numpy as np  # noqa: E402
import torch  # noqa: E402
from torch import nn  # noqa: E402
from torch.utils.data import DataLoader, Dataset  # noqa: E402

import bench_dataload as bd  # noqa: E402  (backends, payload generator, cache dropping)

SAMPLE_LEN = {"A": 4096, "B": 16384}          # bytes fed to the model (B: first 16 KB of a ~75 KB sample)
PRESETS = {"light": (512, 1), "medium": (2048, 4), "heavy": (4096, 8)}   # (hidden, depth)
BACKENDS = {
    "loose": bd.Loose, "glue1": bd.GlueV1, "glue2": bd.Glue, "sqlite": bd.Sqlite, "tar": bd.TarIdx,
}
if bd.lmdb is not None:
    BACKENDS["lmdb"] = bd.Lmdb


class SampleDS(Dataset):
    """Map-style dataset; each DataLoader worker opens its own handle lazily (fork/spawn safe)."""

    def __init__(self, cls, path, n, length):
        self.cls, self.path, self.n, self.length, self.b = cls, path, n, length, None

    def __len__(self):
        return self.n

    def __getitem__(self, i):
        if self.b is None:
            self.b = self.cls().open(self.path)
        raw = self.b.get(i)
        a = np.frombuffer(raw, dtype=np.uint8)
        if len(a) >= self.length:
            a = a[: self.length]
        else:
            a = np.pad(a, (0, self.length - len(a)))
        return torch.from_numpy(a.copy())


def make_model(length, compute, dev):
    hidden, depth = PRESETS[compute]
    layers = [nn.Linear(length, hidden), nn.ReLU()]
    for _ in range(depth):
        layers += [nn.Linear(hidden, hidden), nn.ReLU()]
    layers += [nn.Linear(hidden, 10)]
    return nn.Sequential(*layers).to(dev)


def step(model, opt, x, dev):
    x = x.to(dev, non_blocking=True).float().div_(255.0)
    loss = model(x).float().pow(2).mean()
    opt.zero_grad(set_to_none=True)
    loss.backward()
    opt.step()
    if dev.type == "cuda":
        torch.cuda.synchronize()   # include the GPU work in the measured compute time


def compute_only(model, opt, batch, length, dev, steps=60):
    x = torch.randint(0, 255, (batch, length), dtype=torch.uint8)
    if dev.type == "cuda":
        x = x.pin_memory()
    for _ in range(5):
        step(model, opt, x, dev)
    t = time.perf_counter()
    for _ in range(steps):
        step(model, opt, x, dev)
    return batch * steps / (time.perf_counter() - t)


def run_backend(name, cls, a, sizes, dev, root):
    d = root / cls.__name__
    d.mkdir(parents=True)
    t = time.perf_counter()
    path = cls().build(d, sizes)
    build_s = time.perf_counter() - t

    length = SAMPLE_LEN[a.scenario]
    ds = SampleDS(cls, path, a.n, length)
    # integrity check of the pipeline itself (first bytes of a few samples must match the generator)
    for i in (0, a.n // 2, a.n - 1):
        want = np.frombuffer(bd.payload(i, sizes[i]), dtype=np.uint8)[:length]
        got = ds[i].numpy()[: len(want)]
        assert np.array_equal(got, want), f"DATA MISMATCH backend={name} sample={i}"
    ds.b = None

    torch.manual_seed(0)
    model = make_model(length, a.compute, dev)
    opt = torch.optim.SGD(model.parameters(), lr=1e-4)
    g = torch.Generator().manual_seed(1234)
    drop = bd.drop_caches()
    kw = dict(batch_size=a.batch, shuffle=True, generator=g, num_workers=a.workers,
              pin_memory=dev.type == "cuda", drop_last=True)
    if a.workers > 0:
        kw["prefetch_factor"] = 4
    loader = DataLoader(ds, **kw)

    wait = comp = 0.0
    samples = steps = 0
    t_epoch = time.perf_counter()
    it = iter(loader)
    first_batch_s = None
    while True:
        t0 = time.perf_counter()
        try:
            x = next(it)
        except StopIteration:
            break
        t1 = time.perf_counter()
        if first_batch_s is None:
            first_batch_s = t1 - t_epoch
        step(model, opt, x, dev)
        t2 = time.perf_counter()
        if steps >= 2:                      # skip warm-up batches in the steady-state numbers
            wait += t1 - t0
            comp += t2 - t1
            samples += x.shape[0]
        steps += 1
        if a.max_steps and steps >= a.max_steps:
            break
    total = wait + comp
    res = {
        "build_s": round(build_s, 2),
        "steps": steps,
        "samples_s": int(samples / total) if total else 0,
        "data_wait_pct": round(100 * wait / total, 1) if total else None,
        "first_batch_s": round(first_batch_s or 0, 3),
        "drop_caches": drop,
    }
    del it, loader
    shutil.rmtree(d, ignore_errors=True)       # keep peak disk usage to one backend
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scenario", choices=["A", "B"], required=True, help="A: 4 KB samples, B: ~75 KB samples")
    ap.add_argument("--n", type=int, required=True)
    ap.add_argument("--root", required=True)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--compute", choices=list(PRESETS), default="medium")
    ap.add_argument("--backends", default=",".join(BACKENDS), help="comma list from: " + ",".join(BACKENDS))
    ap.add_argument("--max-steps", type=int, default=0, help="limit steps per backend (0 = full epoch)")
    ap.add_argument("--src-dir", type=Path, default=bd._known.src_dir)
    ap.add_argument("--out")
    a = ap.parse_args()

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    root = Path(a.root)
    if root.exists():
        shutil.rmtree(root)
    root.mkdir(parents=True)
    sizes = bd.sizes_for(a.scenario, a.n)

    model = make_model(SAMPLE_LEN[a.scenario], a.compute, dev)
    opt = torch.optim.SGD(model.parameters(), lr=1e-4)
    base = compute_only(model, opt, a.batch, SAMPLE_LEN[a.scenario], dev)
    import glue_container
    out = {
        "scenario": a.scenario, "n": a.n, "batch": a.batch, "workers": a.workers, "compute": a.compute,
        "compute_only_samples_s": int(base),
        "env": {
            "platform": platform.platform(), "python": platform.python_version(), "cpus": os.cpu_count(),
            "torch": torch.__version__, "device": dev.type,
            "gpu": torch.cuda.get_device_name(0) if dev.type == "cuda" else None,
            "glue_container": getattr(glue_container, "__version__", "?"),
        },
        "backends": {},
    }
    print(json.dumps({k: v for k, v in out.items() if k != "backends"}), flush=True)
    for name in a.backends.split(","):
        r = run_backend(name, BACKENDS[name], a, sizes, dev, root)
        out["backends"][name] = r
        print(json.dumps({name: r}), flush=True)
    if a.out:
        Path(a.out).write_text(json.dumps(out, indent=1))
    shutil.rmtree(root, ignore_errors=True)


if __name__ == "__main__":
    main()

from __future__ import annotations

import os
import platform
import shutil
from pathlib import Path


def collect_environment(probe_path: str = ".") -> dict[str, object]:
    mem_total_gib: float | None = None
    mem_avail_gib: float | None = None
    meminfo = Path("/proc/meminfo")
    if meminfo.exists():
        info: dict[str, int] = {}
        for line in meminfo.read_text(encoding="utf-8").splitlines():
            parts = line.split(":")
            if len(parts) == 2:
                key = parts[0].strip()
                num_str = parts[1].strip().split()[0]
                if num_str.isdigit():
                    info[key] = int(num_str)
        if "MemTotal" in info:
            mem_total_gib = round(info["MemTotal"] / (1024 * 1024), 2)
        if "MemAvailable" in info:
            mem_avail_gib = round(info["MemAvailable"] / (1024 * 1024), 2)

    disk_usage = shutil.disk_usage(probe_path)
    return {
        "os": platform.system(),
        "release": platform.release(),
        "machine": platform.machine(),
        "python_version": platform.python_version(),
        "cpu_count": os.cpu_count(),
        "mem_total_gib": mem_total_gib,
        "mem_available_gib": mem_avail_gib,
        "disk_free_gib": round(disk_usage.free / (1024**3), 2),
    }


if __name__ == "__main__":
    import json
    print(json.dumps(collect_environment(), indent=2))

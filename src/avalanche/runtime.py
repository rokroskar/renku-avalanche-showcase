"""Match thread pools to the CPUs the container may actually use.

OpenMP (used by scikit-learn's HistGradientBoosting) and BLAS start one thread per core of the
*node*, not of the container. On a large node with a small CPU quota, e.g. a GPU node with 7
allowed CPUs, that oversubscribes the quota and training slows down by an order of magnitude.

Import and call `limit_threads()` before anything imports numpy or scikit-learn.
"""

from __future__ import annotations

import os
from pathlib import Path


def cpu_quota() -> int | None:
    """CPUs allowed by the container's cgroup (v2, then v1), or None if unlimited/unknown."""
    try:
        quota, period = Path("/sys/fs/cgroup/cpu.max").read_text().split()[:2]
        if quota != "max":
            return max(1, int(quota) // int(period))
    except (OSError, ValueError):
        pass
    try:
        quota = int(Path("/sys/fs/cgroup/cpu/cpu.cfs_quota_us").read_text())
        period = int(Path("/sys/fs/cgroup/cpu/cpu.cfs_period_us").read_text())
        if quota > 0:
            return max(1, quota // period)
    except (OSError, ValueError):
        pass
    return None


def available_cpus() -> int:
    try:
        affinity = len(os.sched_getaffinity(0))
    except AttributeError:
        affinity = os.cpu_count() or 1
    quota = cpu_quota()
    return min(affinity, quota) if quota else affinity


def limit_threads(log=print) -> int:
    """Set the thread-count variables (unless already set) to the usable CPUs; return that number."""
    n = int(os.environ.get("N_THREADS") or available_cpus())
    for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ.setdefault(var, str(n))
    log(f"CPUs: node has {os.cpu_count()}, container quota {cpu_quota() or 'unlimited'}, "
        f"affinity {len(os.sched_getaffinity(0)) if hasattr(os, 'sched_getaffinity') else '?'} "
        f"-> using {os.environ['OMP_NUM_THREADS']} threads")
    return n

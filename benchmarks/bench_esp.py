"""Rigorous benchmark comparing naive, vectorized, and chunked ESP kernels.

Reports Python/NumPy/SciPy environment details, warm-up + repeated timings
(median and standard deviation), peak memory via ``tracemalloc``, and max
absolute error for every tested configuration.
"""

from __future__ import annotations

import platform
import statistics
import time
import tracemalloc
from collections.abc import Callable
from functools import partial

import numpy as np
import scipy
from numpy.typing import NDArray

from molops.potential import (
    Grid3D,
    compute_esp_chunked,
    compute_esp_naive,
    compute_esp_vectorized,
)


def _measure_time(fn: Callable[[], NDArray[np.float64]], repeats: int) -> tuple[float, float]:
    """Run one warm-up call, then return ``(median_s, stdev_s)`` across ``repeats``."""
    _ = fn()
    samples: list[float] = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        _ = fn()
        samples.append(time.perf_counter() - t0)
    median = statistics.median(samples)
    stdev = statistics.stdev(samples) if len(samples) > 1 else 0.0
    return median, stdev


def _measure_peak_kb(fn: Callable[[], NDArray[np.float64]]) -> float:
    """Measure peak Python/NumPy allocation in KiB using ``tracemalloc``."""
    tracemalloc.start()
    try:
        _ = fn()
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    return peak / 1024.0


def main() -> None:
    print(
        f"Environment: Python {platform.python_version()} | "
        f"NumPy {np.__version__} | SciPy {scipy.__version__} | "
        f"{platform.system()} {platform.machine()}"
    )
    print()

    configs: list[tuple[tuple[int, int, int], int, int, bool]] = [
        # (grid_shape, num_atoms, repeats, include_naive)
        ((11, 11, 11), 10, 5, True),
        ((21, 21, 21), 25, 5, True),
        ((41, 41, 41), 60, 5, False),
    ]

    rng = np.random.default_rng(0)
    for shape, n_atoms, repeats, include_naive in configs:
        grid = Grid3D(origin=(-5.0, -5.0, -5.0), spacing=0.5, shape=shape)
        coords = rng.uniform(-4.0, 4.0, size=(n_atoms, 3))
        charges = rng.uniform(-0.8, 0.8, size=(n_atoms,))

        print(f"=== Grid {shape} ({grid.num_points} pts), {n_atoms} atoms, repeats={repeats} ===")
        ref_vec = compute_esp_vectorized(coords, charges, grid)
        ref_chk = compute_esp_chunked(coords, charges, grid, chunk_size=2048)
        chk_err = float(np.max(np.abs(ref_vec - ref_chk)))

        if include_naive:
            naive_fn = partial(compute_esp_naive, coords, charges, grid)
            med_n, std_n = _measure_time(naive_fn, repeats=3)
            ref_naive = naive_fn()
            naive_err = float(np.max(np.abs(ref_naive - ref_vec)))
            print(f"  naive      : {med_n:.4f} s (sd={std_n:.4f} s)")
        else:
            med_n = None
            naive_err = None

        vec_fn = partial(compute_esp_vectorized, coords, charges, grid)
        chk_fn = partial(compute_esp_chunked, coords, charges, grid, chunk_size=2048)

        med_v, std_v = _measure_time(vec_fn, repeats=repeats)
        med_c, std_c = _measure_time(chk_fn, repeats=repeats)
        mem_v = _measure_peak_kb(vec_fn)
        mem_c = _measure_peak_kb(chk_fn)

        speedup_str = f" | speedup vs naive={med_n / med_v:.1f}x" if med_n is not None else ""
        print(
            f"  vectorized : {med_v:.4f} s (sd={std_v:.4f} s) | peak={mem_v:8.1f} KiB{speedup_str}"
        )
        print(
            f"  chunked    : {med_c:.4f} s (sd={std_c:.4f} s) | peak={mem_c:8.1f} KiB "
            f"| max_err vs vec={chk_err:.2e}"
        )
        if naive_err is not None:
            print(f"  naive err  : max_err={naive_err:.2e}")
        print()


if __name__ == "__main__":
    main()

"""Benchmark comparing naive Python-loop vs vectorized SciPy/NumPy ESP."""

from __future__ import annotations

import cProfile
import platform
import pstats
import time

import numpy as np
import scipy

from molops.potential import Grid3D, compute_esp_naive, compute_esp_vectorized


def main() -> None:
    rng = np.random.default_rng(0)
    coords = rng.uniform(-4.0, 4.0, size=(25, 3))
    charges = rng.uniform(-0.8, 0.8, size=(25,))
    grid = Grid3D(origin=(-5.0, -5.0, -5.0), spacing=0.5, shape=(21, 21, 21))

    print(
        f"Environment: Python {platform.python_version()} | "
        f"NumPy {np.__version__} | SciPy {scipy.__version__} | "
        f"{platform.system()} {platform.machine()}"
    )

    t0 = time.perf_counter()
    esp_naive = compute_esp_naive(coords, charges, grid)
    t_naive = time.perf_counter() - t0

    t1 = time.perf_counter()
    esp_vec = compute_esp_vectorized(coords, charges, grid)
    t_vec = time.perf_counter() - t1

    max_err = float(np.max(np.abs(esp_naive - esp_vec)))
    speedup = t_naive / t_vec if t_vec > 0 else float("inf")

    print(f"Grid points: {grid.points().shape[0]}, Atoms: {coords.shape[0]}")
    print(f"Naive Python loop : {t_naive:.4f} s")
    print(f"Vectorized SciPy  : {t_vec:.4f} s")
    print(f"Speedup           : {speedup:.1f}x")
    print(f"Max abs error     : {max_err:.2e}")

    print("\n--- cProfile top 5 (vectorized) ---")
    profiler = cProfile.Profile()
    profiler.enable()
    compute_esp_vectorized(coords, charges, grid)
    profiler.disable()
    pstats.Stats(profiler).sort_stats("tottime").print_stats(5)


if __name__ == "__main__":
    main()

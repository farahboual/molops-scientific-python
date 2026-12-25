"""End-to-end interview & GitHub demo script for molops.

Runs the modular graph engine, extracts atomic descriptors, benchmarks the
naive vs. vectorized 3D ESP kernel, and exports publication-ready visuals to
``docs/assets/``.
"""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from molops import (
    AddAtomAction,
    DegreeDescriptor,
    DescriptorRegistry,
    Grid3D,
    MolecularGraph,
    SearchEnvironment,
    ValenceUsageDescriptor,
    compute_esp_naive,
    compute_esp_vectorized,
)
from molops.viz import save_esp_and_benchmark_figure, save_rotating_molecule_gif


def build_demo_molecule() -> tuple[MolecularGraph, NDArray[np.float64]]:
    """Build a small donor-acceptor inspired molecule (formamide) via actions."""
    seed = MolecularGraph()
    seed.add_atom("C")

    env = SearchEnvironment(seed, reward_fn=lambda g: float(g.num_atoms), max_steps=10)
    actions = [
        AddAtomAction("O", target_idx=0, bond_order=2),
        AddAtomAction("N", target_idx=0, bond_order=1),
        AddAtomAction("H", target_idx=0, bond_order=1),
        AddAtomAction("H", target_idx=2, bond_order=1),
        AddAtomAction("H", target_idx=2, bond_order=1),
    ]

    mol = seed
    for action in actions:
        mol, reward, _ = env.step(action)
        print(
            f"  step {env.steps}: {action.__class__.__name__}"
            f" -> atoms={mol.num_atoms}, reward={reward:.0f}"
        )

    mol.coords = np.array(
        [
            [0.00, 0.00, 0.00],  # C
            [1.22, 0.00, 0.00],  # O
            [-0.75, 1.13, 0.00],  # N
            [-0.55, -0.96, 0.00],  # H (on C)
            [-0.25, 2.01, 0.25],  # H (on N)
            [-1.75, 1.05, -0.22],  # H (on N)
        ],
        dtype=np.float64,
    )
    charges = np.array([0.45, -0.52, -0.48, 0.11, 0.22, 0.22], dtype=np.float64)
    return mol, charges


def main() -> None:
    assets_dir = Path("docs") / "assets"
    print("=== 1. Building molecule with SearchEnvironment ===")
    mol, charges = build_demo_molecule()

    print("\n=== 2. Computing Atomic Descriptors ===")
    registry = DescriptorRegistry()
    registry.register(DegreeDescriptor())
    registry.register(ValenceUsageDescriptor())
    features = registry.feature_matrix(mol)
    print(f"Descriptors: {registry.names}")
    for i, el in enumerate(mol.atoms):
        print(f"  atom {i} ({el}): degree={features[i, 0]:.0f}, valence_usage={features[i, 1]:.2f}")

    print("\n=== 3. Benchmarking 3D ESP Kernel ===")
    # Use a slightly larger synthetic system for the timing comparison
    rng = np.random.default_rng(0)
    bench_coords = rng.uniform(-4.0, 4.0, size=(25, 3))
    bench_charges = rng.uniform(-0.8, 0.8, size=(25,))
    bench_grid = Grid3D(origin=(-5.0, -5.0, -5.0), spacing=0.5, shape=(21, 21, 21))

    t0 = time.perf_counter()
    esp_naive = compute_esp_naive(bench_coords, bench_charges, bench_grid)
    t_naive = time.perf_counter() - t0

    t1 = time.perf_counter()
    esp_vec = compute_esp_vectorized(bench_coords, bench_charges, bench_grid)
    t_vec = time.perf_counter() - t1

    max_err = float(np.max(np.abs(esp_naive - esp_vec)))
    speedup = t_naive / t_vec if t_vec > 0 else float("inf")
    print(f"  Grid points     : {bench_grid.points().shape[0]} | Atoms: {bench_coords.shape[0]}")
    print(f"  Naive loop      : {t_naive:.4f} s")
    print(f"  Vectorized SciPy: {t_vec:.4f} s")
    print(f"  Speedup         : {speedup:.1f}x")
    print(f"  Max abs error   : {max_err:.2e}")

    print("\n=== 4. Exporting Visual Assets ===")
    demo_grid = Grid3D(origin=(-3.2, -2.5, -2.0), spacing=0.15, shape=(42, 42, 27))
    assert mol.coords is not None
    demo_esp = compute_esp_vectorized(mol.coords, charges, demo_grid)

    png_path = save_esp_and_benchmark_figure(
        mol,
        demo_grid,
        demo_esp,
        t_naive=t_naive,
        t_vec=t_vec,
        output_path=assets_dir / "esp_and_benchmark.png",
    )
    print(f"  Saved {png_path}")

    gif_path = save_rotating_molecule_gif(
        mol,
        charges,
        output_path=assets_dir / "demo_rotation.gif",
    )
    print(f"  Saved {gif_path}")


if __name__ == "__main__":
    main()

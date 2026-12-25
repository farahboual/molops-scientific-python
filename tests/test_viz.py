"""Smoke tests for visualization exporters."""

from pathlib import Path

import numpy as np
import pytest

from molops import Grid3D, MolecularGraph, compute_esp_vectorized


def test_viz_exports(tmp_path: Path) -> None:
    pytest.importorskip("matplotlib")
    pytest.importorskip("PIL")
    from molops.viz import save_esp_and_benchmark_figure, save_rotating_molecule_gif

    g = MolecularGraph()
    c = g.add_atom("C")
    g.add_atom("O", connect_to=c, bond_order=2)
    g.coords = np.array([[0.0, 0.0, 0.0], [1.2, 0.0, 0.0]], dtype=np.float64)
    charges = np.array([0.4, -0.4], dtype=np.float64)

    grid = Grid3D(origin=(-2.0, -2.0, -2.0), spacing=0.5, shape=(9, 9, 9))
    esp = compute_esp_vectorized(g.coords, charges, grid)

    png_path = save_esp_and_benchmark_figure(
        g, grid, esp, t_naive=0.8, t_vec=0.006, output_path=tmp_path / "esp.png"
    )
    gif_path = save_rotating_molecule_gif(
        g, charges, output_path=tmp_path / "mol.gif", frames=6, fps=6
    )

    assert png_path.exists() and png_path.stat().st_size > 1000
    assert gif_path.exists() and gif_path.stat().st_size > 1000

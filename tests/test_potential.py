"""Unit, edge-case, and numerical equivalence tests for 3D ESP kernels."""

import numpy as np
import pytest

from molops import Grid3D, compute_esp_naive, compute_esp_vectorized


@pytest.mark.parametrize("seed", [0, 42, 123])
def test_esp_vectorized_matches_naive(seed: int) -> None:
    rng = np.random.default_rng(seed)
    coords = rng.uniform(-2.0, 2.0, size=(8, 3))
    charges = rng.uniform(-1.0, 1.0, size=(8,))
    grid = Grid3D(origin=(-3.0, -3.0, -3.0), spacing=1.0, shape=(7, 7, 7))

    esp_naive = compute_esp_naive(coords, charges, grid)
    esp_vec = compute_esp_vectorized(coords, charges, grid)

    assert esp_vec.shape == (7, 7, 7)
    np.testing.assert_allclose(esp_vec, esp_naive, rtol=1e-12, atol=1e-12)


def test_esp_zero_charges_and_empty_atoms() -> None:
    grid = Grid3D(origin=(-1.0, -1.0, -1.0), spacing=1.0, shape=(3, 3, 3))
    coords = np.array([[0.0, 0.0, 0.0]], dtype=np.float64)
    charges = np.array([0.0], dtype=np.float64)

    esp_zero = compute_esp_vectorized(coords, charges, grid)
    np.testing.assert_array_equal(esp_zero, np.zeros((3, 3, 3), dtype=np.float64))

    empty_coords = np.zeros((0, 3), dtype=np.float64)
    empty_charges = np.zeros((0,), dtype=np.float64)
    esp_empty = compute_esp_vectorized(empty_coords, empty_charges, grid)
    np.testing.assert_array_equal(esp_empty, np.zeros((3, 3, 3), dtype=np.float64))


def test_esp_softening_prevents_singularity() -> None:
    # Atom sits directly on a grid point at (0, 0, 0)
    grid = Grid3D(origin=(0.0, 0.0, 0.0), spacing=1.0, shape=(2, 2, 2))
    coords = np.array([[0.0, 0.0, 0.0]], dtype=np.float64)
    charges = np.array([1.0], dtype=np.float64)
    eps = 1e-4

    esp = compute_esp_vectorized(coords, charges, grid, eps=eps)
    assert np.all(np.isfinite(esp))
    np.testing.assert_allclose(esp[0, 0, 0], 1.0 / eps, rtol=1e-12)

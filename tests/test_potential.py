"""Unit, validation, edge-case, and equivalence tests for 3D ESP kernels."""

import numpy as np
import pytest

from molops import Grid3D, compute_esp_chunked, compute_esp_naive, compute_esp_vectorized


def test_grid3d_validation() -> None:
    with pytest.raises(ValueError, match="origin must contain 3 finite"):
        Grid3D(origin=(0.0, np.nan, 0.0), spacing=0.5, shape=(3, 3, 3))
    with pytest.raises(ValueError, match="spacing must be a finite positive"):
        Grid3D(origin=(0.0, 0.0, 0.0), spacing=0.0, shape=(3, 3, 3))
    with pytest.raises(ValueError, match="spacing must be a finite positive"):
        Grid3D(origin=(0.0, 0.0, 0.0), spacing=-1.0, shape=(3, 3, 3))
    with pytest.raises(ValueError, match="shape must contain 3 integers >= 1"):
        Grid3D(origin=(0.0, 0.0, 0.0), spacing=0.5, shape=(3, 0, 3))


def test_esp_input_validation() -> None:
    grid = Grid3D(origin=(0.0, 0.0, 0.0), spacing=1.0, shape=(2, 2, 2))
    good_coords = np.zeros((2, 3), dtype=np.float64)
    good_charges = np.zeros((2,), dtype=np.float64)

    with pytest.raises(ValueError, match="coords must have shape"):
        compute_esp_vectorized(np.zeros((2, 2), dtype=np.float64), good_charges, grid)
    with pytest.raises(ValueError, match="charges must have shape"):
        compute_esp_vectorized(good_coords, np.zeros((3,), dtype=np.float64), grid)
    with pytest.raises(ValueError, match="coords must contain only finite"):
        compute_esp_vectorized(np.array([[np.inf, 0.0, 0.0], [0.0, 0.0, 0.0]]), good_charges, grid)
    with pytest.raises(ValueError, match="charges must contain only finite"):
        compute_esp_vectorized(good_coords, np.array([np.nan, 0.0]), grid)
    with pytest.raises(ValueError, match="eps must be a finite positive"):
        compute_esp_vectorized(good_coords, good_charges, grid, eps=0.0)
    with pytest.raises(ValueError, match="chunk_size must be >= 1"):
        compute_esp_chunked(good_coords, good_charges, grid, chunk_size=0)


@pytest.mark.parametrize("seed", [0, 42, 123])
def test_esp_kernels_match_naive(seed: int) -> None:
    rng = np.random.default_rng(seed)
    coords = rng.uniform(-2.0, 2.0, size=(8, 3))
    charges = rng.uniform(-1.0, 1.0, size=(8,))
    grid = Grid3D(origin=(-3.0, -3.0, -3.0), spacing=1.0, shape=(7, 7, 7))

    esp_naive = compute_esp_naive(coords, charges, grid)
    esp_vec = compute_esp_vectorized(coords, charges, grid)
    esp_chk = compute_esp_chunked(coords, charges, grid, chunk_size=64)

    assert esp_vec.shape == (7, 7, 7)
    np.testing.assert_allclose(esp_vec, esp_naive, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(esp_chk, esp_naive, rtol=1e-12, atol=1e-12)


def test_esp_zero_charges_and_empty_atoms() -> None:
    grid = Grid3D(origin=(-1.0, -1.0, -1.0), spacing=1.0, shape=(3, 3, 3))
    coords = np.array([[0.0, 0.0, 0.0]], dtype=np.float64)
    charges = np.array([0.0], dtype=np.float64)

    esp_zero = compute_esp_vectorized(coords, charges, grid)
    np.testing.assert_array_equal(esp_zero, np.zeros((3, 3, 3), dtype=np.float64))

    empty_coords = np.zeros((0, 3), dtype=np.float64)
    empty_charges = np.zeros((0,), dtype=np.float64)
    np.testing.assert_array_equal(
        compute_esp_vectorized(empty_coords, empty_charges, grid),
        np.zeros((3, 3, 3), dtype=np.float64),
    )
    np.testing.assert_array_equal(
        compute_esp_chunked(empty_coords, empty_charges, grid),
        np.zeros((3, 3, 3), dtype=np.float64),
    )


def test_esp_softening_prevents_singularity() -> None:
    grid = Grid3D(origin=(0.0, 0.0, 0.0), spacing=1.0, shape=(2, 2, 2))
    coords = np.array([[0.0, 0.0, 0.0]], dtype=np.float64)
    charges = np.array([1.0], dtype=np.float64)
    eps = 1e-4

    esp = compute_esp_vectorized(coords, charges, grid, eps=eps)
    assert np.all(np.isfinite(esp))
    np.testing.assert_allclose(esp[0, 0, 0], 1.0 / eps, rtol=1e-12)

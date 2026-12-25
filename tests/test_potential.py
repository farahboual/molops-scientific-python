"""Unit and numerical equivalence tests for 3D ESP kernels."""

import numpy as np

from molops import Grid3D, compute_esp_naive, compute_esp_vectorized


def test_esp_vectorized_matches_naive() -> None:
    rng = np.random.default_rng(42)
    coords = rng.uniform(-2.0, 2.0, size=(8, 3))
    charges = rng.uniform(-1.0, 1.0, size=(8,))
    grid = Grid3D(origin=(-3.0, -3.0, -3.0), spacing=1.0, shape=(7, 7, 7))

    esp_naive = compute_esp_naive(coords, charges, grid)
    esp_vec = compute_esp_vectorized(coords, charges, grid)

    assert esp_vec.shape == (7, 7, 7)
    np.testing.assert_allclose(esp_vec, esp_naive, rtol=1e-12, atol=1e-12)

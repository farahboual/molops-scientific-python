"""3D grid discretization and electrostatic potential (ESP) kernels."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray
from scipy.spatial.distance import cdist


@dataclass(frozen=True)
class Grid3D:
    """Uniform 3D Cartesian grid for scalar field discretization.

    Attributes:
        origin: ``(3,)`` minimum corner ``(x0, y0, z0)`` in Angstroms.
        spacing: Grid step size in Angstroms.
        shape: Number of points ``(nx, ny, nz)`` along each axis.
    """

    origin: tuple[float, float, float]
    spacing: float
    shape: tuple[int, int, int]

    def points(self) -> NDArray[np.float64]:
        """Return flattened ``(nx * ny * nz, 3)`` grid coordinates."""
        ox, oy, oz = self.origin
        nx, ny, nz = self.shape
        x = ox + np.arange(nx, dtype=np.float64) * self.spacing
        y = oy + np.arange(ny, dtype=np.float64) * self.spacing
        z = oz + np.arange(nz, dtype=np.float64) * self.spacing
        gx, gy, gz = np.meshgrid(x, y, z, indexing="ij")
        return np.column_stack([gx.ravel(), gy.ravel(), gz.ravel()])


def compute_esp_naive(
    coords: NDArray[np.float64],
    charges: NDArray[np.float64],
    grid: Grid3D,
    eps: float = 1e-6,
) -> NDArray[np.float64]:
    """Compute electrostatic potential on ``grid`` using pure-Python loops (baseline).

    Args:
        coords: Atomic coordinates of shape ``(N, 3)``.
        charges: Partial atomic charges of shape ``(N,)``.
        grid: Target ``Grid3D`` instance.
        eps: Softening parameter to avoid division by zero at nuclear positions.

    Returns:
        3D array of shape ``grid.shape``.
    """
    pts = grid.points()
    n_pts = pts.shape[0]
    n_atoms = coords.shape[0]
    esp = np.zeros(n_pts, dtype=np.float64)

    for p_idx in range(n_pts):
        px, py, pz = pts[p_idx]
        total = 0.0
        for a_idx in range(n_atoms):
            dx = px - coords[a_idx, 0]
            dy = py - coords[a_idx, 1]
            dz = pz - coords[a_idx, 2]
            dist = float(np.sqrt(dx * dx + dy * dy + dz * dz + eps * eps))
            total += float(charges[a_idx]) / dist
        esp[p_idx] = total

    return esp.reshape(grid.shape)


def compute_esp_vectorized(
    coords: NDArray[np.float64],
    charges: NDArray[np.float64],
    grid: Grid3D,
    eps: float = 1e-6,
) -> NDArray[np.float64]:
    """Compute electrostatic potential on ``grid`` using vectorized SciPy/NumPy.

    Args:
        coords: Atomic coordinates of shape ``(N, 3)``.
        charges: Partial atomic charges of shape ``(N,)``.
        grid: Target ``Grid3D`` instance.
        eps: Softening parameter to avoid division by zero at nuclear positions.

    Returns:
        3D array of shape ``grid.shape``.
    """
    pts = grid.points()
    dists = cdist(pts, coords, metric="euclidean")
    soft_dists = np.sqrt(dists * dists + eps * eps)
    esp = (1.0 / soft_dists) @ charges
    return np.asarray(esp.reshape(grid.shape), dtype=np.float64)

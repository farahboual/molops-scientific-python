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
        spacing: Strictly positive grid step size in Angstroms.
        shape: Number of points ``(nx, ny, nz)`` along each axis (all ``>= 1``).
    """

    origin: tuple[float, float, float]
    spacing: float
    shape: tuple[int, int, int]

    def __post_init__(self) -> None:
        if len(self.origin) != 3 or not all(np.isfinite(v) for v in self.origin):
            raise ValueError(f"origin must contain 3 finite floats; got {self.origin!r}.")
        if not np.isfinite(self.spacing) or self.spacing <= 0.0:
            raise ValueError(f"spacing must be a finite positive float; got {self.spacing!r}.")
        if len(self.shape) != 3 or any(n < 1 for n in self.shape):
            raise ValueError(f"shape must contain 3 integers >= 1; got {self.shape!r}.")

    @property
    def num_points(self) -> int:
        """Total number of grid points ``nx * ny * nz``."""
        return self.shape[0] * self.shape[1] * self.shape[2]

    def points(self) -> NDArray[np.float64]:
        """Return flattened ``(nx * ny * nz, 3)`` grid coordinates."""
        ox, oy, oz = self.origin
        nx, ny, nz = self.shape
        x = ox + np.arange(nx, dtype=np.float64) * self.spacing
        y = oy + np.arange(ny, dtype=np.float64) * self.spacing
        z = oz + np.arange(nz, dtype=np.float64) * self.spacing
        gx, gy, gz = np.meshgrid(x, y, z, indexing="ij")
        return np.column_stack([gx.ravel(), gy.ravel(), gz.ravel()])


def _validate_esp_inputs(
    coords: NDArray[np.float64],
    charges: NDArray[np.float64],
    eps: float,
) -> None:
    if coords.ndim != 2 or coords.shape[1] != 3:
        raise ValueError(f"coords must have shape (N, 3); got {coords.shape}.")
    if charges.ndim != 1 or charges.shape[0] != coords.shape[0]:
        raise ValueError(
            f"charges must have shape ({coords.shape[0]},); got {charges.shape}."
        )
    if not np.all(np.isfinite(coords)):
        raise ValueError("coords must contain only finite values.")
    if not np.all(np.isfinite(charges)):
        raise ValueError("charges must contain only finite values.")
    if not np.isfinite(eps) or eps <= 0.0:
        raise ValueError(f"eps must be a finite positive float; got {eps!r}.")


def compute_esp_naive(
    coords: NDArray[np.float64],
    charges: NDArray[np.float64],
    grid: Grid3D,
    eps: float = 1e-6,
) -> NDArray[np.float64]:
    """Compute electrostatic potential on ``grid`` using pure-Python loops (baseline).

    Implements the softened Coulomb potential:
    ``V(r) = sum_i q_i / sqrt(||r - r_i||^2 + eps^2)``.

    Args:
        coords: Atomic coordinates of shape ``(N, 3)``.
        charges: Partial atomic charges of shape ``(N,)``.
        grid: Target ``Grid3D`` instance.
        eps: Positive softening parameter in Angstroms to avoid singularities.

    Returns:
        3D array of shape ``grid.shape``.
    """
    _validate_esp_inputs(coords, charges, eps)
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
        eps: Positive softening parameter in Angstroms to avoid singularities.

    Returns:
        3D array of shape ``grid.shape``.
    """
    _validate_esp_inputs(coords, charges, eps)
    pts = grid.points()
    if coords.shape[0] == 0:
        return np.zeros(grid.shape, dtype=np.float64)
    dists = cdist(pts, coords, metric="euclidean")
    soft_dists = np.sqrt(dists * dists + eps * eps)
    esp = (1.0 / soft_dists) @ charges
    return np.asarray(esp.reshape(grid.shape), dtype=np.float64)


def compute_esp_chunked(
    coords: NDArray[np.float64],
    charges: NDArray[np.float64],
    grid: Grid3D,
    eps: float = 1e-6,
    chunk_size: int = 2048,
) -> NDArray[np.float64]:
    """Compute ESP in bounded-memory chunks over grid points.

    Avoids allocating the full ``(num_points, num_atoms)`` distance matrix at once,
    keeping peak memory proportional to ``chunk_size * num_atoms``.

    Args:
        coords: Atomic coordinates of shape ``(N, 3)``.
        charges: Partial atomic charges of shape ``(N,)``.
        grid: Target ``Grid3D`` instance.
        eps: Positive softening parameter in Angstroms to avoid singularities.
        chunk_size: Number of grid points processed per block (must be ``>= 1``).

    Returns:
        3D array of shape ``grid.shape``.
    """
    _validate_esp_inputs(coords, charges, eps)
    if chunk_size < 1:
        raise ValueError(f"chunk_size must be >= 1; got {chunk_size}.")

    pts = grid.points()
    n_pts = pts.shape[0]
    esp = np.zeros(n_pts, dtype=np.float64)
    if coords.shape[0] == 0:
        return esp.reshape(grid.shape)

    eps_sq = eps * eps
    for start in range(0, n_pts, chunk_size):
        stop = min(start + chunk_size, n_pts)
        dists = cdist(pts[start:stop], coords, metric="euclidean")
        soft_dists = np.sqrt(dists * dists + eps_sq)
        esp[start:stop] = (1.0 / soft_dists) @ charges

    return esp.reshape(grid.shape)

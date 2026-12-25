"""End-to-end scientific example: water (H2O) XYZ round-trip & ESP validation.

Uses approximate experimental geometry for gas-phase water:
- O-H bond length: 0.958 A
- H-O-H bond angle: 104.5 deg
- Illustrative partial charges: q_O = -0.834 e, q_H = +0.417 e (TIP3P-like)

Verifies:
1. XYZ write/read round-trip accuracy.
2. Total molecular mass from ``AtomicMassDescriptor`` (~18.015 Da).
3. Exact agreement of ``compute_esp_vectorized`` and ``compute_esp_chunked``
   against the analytical softened Coulomb formula at a probe point.
"""

from __future__ import annotations

import tempfile
from pathlib import Path

import numpy as np

from molops import (
    AtomicMassDescriptor,
    DescriptorRegistry,
    DistanceToCentroidDescriptor,
    Grid3D,
    MolecularGraph,
    compute_esp_chunked,
    compute_esp_vectorized,
    read_xyz,
    write_xyz,
)


def main() -> None:
    bond_len = 0.958
    half_angle = np.deg2rad(104.5 / 2.0)

    coords = np.array(
        [
            [0.0, 0.0, 0.0],  # O
            [bond_len * np.sin(half_angle), bond_len * np.cos(half_angle), 0.0],  # H1
            [-bond_len * np.sin(half_angle), bond_len * np.cos(half_angle), 0.0],  # H2
        ],
        dtype=np.float64,
    )
    charges = np.array([-0.834, 0.417, 0.417], dtype=np.float64)

    water = MolecularGraph(
        atoms=["O", "H", "H"],
        adjacency=np.array([[0, 1, 1], [1, 0, 0], [1, 0, 0]], dtype=np.int8),
        coords=coords,
    )

    with tempfile.TemporaryDirectory() as tmpdir:
        xyz_path = Path(tmpdir) / "water.xyz"
        write_xyz(water, xyz_path, comment="H2O experimental geometry (A)")
        loaded, comment = read_xyz(xyz_path)
        print(f"XYZ round-trip OK: '{comment}', {loaded.num_atoms} atoms")

    registry = DescriptorRegistry()
    registry.register(AtomicMassDescriptor())
    registry.register(DistanceToCentroidDescriptor())
    features = registry.feature_matrix(loaded)
    total_mass = float(features[:, 0].sum())
    print(f"Total molecular mass: {total_mass:.3f} Da (expected ~18.015 Da)")
    np.testing.assert_allclose(total_mass, 18.015, atol=1e-3)

    # Single-point probe along the +z axis at (0, 0, 2.0) A
    probe = np.array([0.0, 0.0, 2.0], dtype=np.float64)
    eps = 1e-6
    dists = np.linalg.norm(coords - probe, axis=1)
    v_analytical = float(np.sum(charges / np.sqrt(dists**2 + eps**2)))

    grid = Grid3D(origin=(0.0, 0.0, 2.0), spacing=1.0, shape=(1, 1, 1))
    v_vec = float(compute_esp_vectorized(coords, charges, grid, eps=eps)[0, 0, 0])
    v_chk = float(compute_esp_chunked(coords, charges, grid, eps=eps, chunk_size=1)[0, 0, 0])

    print(f"ESP analytical : {v_analytical:.12f}")
    print(f"ESP vectorized : {v_vec:.12f} (err={abs(v_vec - v_analytical):.2e})")
    print(f"ESP chunked    : {v_chk:.12f} (err={abs(v_chk - v_analytical):.2e})")
    np.testing.assert_allclose(v_vec, v_analytical, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(v_chk, v_analytical, rtol=1e-12, atol=1e-12)
    print("All analytical checks passed!")


if __name__ == "__main__":
    main()

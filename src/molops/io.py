"""Molecular file I/O helpers (XYZ format).

Note:
    The standard XYZ format stores element symbols and 3D Cartesian coordinates
    in Angstroms, but does **not** store bond connectivity. Loaded graphs
    therefore have an all-zero adjacency matrix.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from molops.graph import MAX_VALENCE, MolecularGraph


def write_xyz(graph: MolecularGraph, path: Path | str, comment: str = "") -> Path:
    """Write a ``MolecularGraph`` with 3D coordinates to an XYZ file.

    Args:
        graph: Molecular graph with ``coords`` populated.
        path: Destination file path.
        comment: Optional single-line comment (line 2 of the XYZ file).

    Returns:
        Resolved ``Path`` of the written file.
    """
    if graph.coords is None:
        raise ValueError("graph.coords must be set to write an XYZ file.")
    if "\n" in comment or "\r" in comment:
        raise ValueError("XYZ comment line must not contain newlines.")
    if not np.all(np.isfinite(graph.coords)):
        raise ValueError("graph.coords must contain only finite values.")

    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    lines = [str(graph.num_atoms), comment]
    for el, (x, y, z) in zip(graph.atoms, graph.coords, strict=True):
        lines.append(f"{el:<2s} {x: .8f} {y: .8f} {z: .8f}")

    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out_path


def read_xyz(path: Path | str, *, strict_elements: bool = True) -> tuple[MolecularGraph, str]:
    """Read a molecular structure from an XYZ file.

    Args:
        path: Path to the ``.xyz`` file.
        strict_elements: If ``True``, reject symbols not in ``MAX_VALENCE``.

    Returns:
        Tuple ``(graph, comment)`` where ``graph.coords`` has shape ``(N, 3)``.
    """
    in_path = Path(path)
    raw_lines = in_path.read_text(encoding="utf-8").splitlines()
    if len(raw_lines) < 2:
        raise ValueError(f"Malformed XYZ file {in_path}: expected at least 2 header lines.")

    try:
        num_atoms = int(raw_lines[0].strip())
    except ValueError as exc:
        raise ValueError(
            f"Malformed XYZ file {in_path}: atom count {raw_lines[0]!r} is not an integer."
        ) from exc

    if num_atoms < 0:
        raise ValueError(f"Malformed XYZ file {in_path}: negative atom count {num_atoms}.")

    comment = raw_lines[1]
    body = [ln.strip() for ln in raw_lines[2 : 2 + num_atoms]]
    if len(body) != num_atoms:
        raise ValueError(
            f"Malformed XYZ file {in_path}: declared {num_atoms} atoms, found {len(body)}."
        )

    atoms: list[str] = []
    coords = np.zeros((num_atoms, 3), dtype=np.float64)

    for idx, line in enumerate(body):
        parts = line.split()
        if len(parts) < 4:
            raise ValueError(
                f"Malformed XYZ line {idx + 3} in {in_path}: expected 'Symbol x y z', got {line!r}."
            )
        symbol = parts[0]
        if strict_elements and symbol not in MAX_VALENCE:
            raise ValueError(f"Unsupported element symbol {symbol!r} on line {idx + 3}.")
        try:
            xyz = [float(parts[1]), float(parts[2]), float(parts[3])]
        except ValueError as exc:
            raise ValueError(
                f"Invalid coordinates on line {idx + 3} in {in_path}: {parts[1:4]!r}."
            ) from exc
        if not all(np.isfinite(v) for v in xyz):
            raise ValueError(f"Non-finite coordinates on line {idx + 3} in {in_path}.")

        atoms.append(symbol)
        coords[idx] = xyz

    graph = MolecularGraph(
        atoms=atoms,
        adjacency=np.zeros((num_atoms, num_atoms), dtype=np.int8),
        coords=coords,
    )
    return graph, comment

"""Core molecular graph representation backed by NumPy adjacency matrices."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from numpy.typing import NDArray

MAX_VALENCE: dict[str, int] = {
    "H": 1,
    "C": 4,
    "N": 3,
    "O": 2,
    "F": 1,
    "S": 2,
    "Cl": 1,
}


@dataclass
class MolecularGraph:
    """Mutable molecular graph with valence-checked atom and bond operations.

    Attributes:
        atoms: Ordered list of element symbols (e.g. ``["C", "O", "H"]``).
        adjacency: Symmetric ``(N, N)`` integer bond-order matrix.
        coords: Optional ``(N, 3)`` float64 atomic coordinates in Angstroms.
    """

    atoms: list[str] = field(default_factory=list)
    adjacency: NDArray[np.int8] = field(
        default_factory=lambda: np.zeros((0, 0), dtype=np.int8)
    )
    coords: NDArray[np.float64] | None = None

    def __post_init__(self) -> None:
        n = len(self.atoms)
        if self.adjacency.shape != (n, n):
            raise ValueError(
                f"Adjacency shape {self.adjacency.shape} does not match {n} atoms."
            )
        if self.coords is not None and self.coords.shape != (n, 3):
            raise ValueError(
                f"Coordinates shape {self.coords.shape} does not match ({n}, 3)."
            )

    @property
    def num_atoms(self) -> int:
        """Return the number of atoms in the graph."""
        return len(self.atoms)

    def valence(self, idx: int) -> int:
        """Return the current total bond order (valence) of atom ``idx``."""
        return int(self.adjacency[idx].sum())

    def free_valence(self, idx: int) -> int:
        """Return remaining available valence for atom ``idx``."""
        element = self.atoms[idx]
        max_v = MAX_VALENCE.get(element, 4)
        return max_v - self.valence(idx)

    def copy(self) -> MolecularGraph:
        """Return a deep copy of the molecular graph."""
        return MolecularGraph(
            atoms=list(self.atoms),
            adjacency=self.adjacency.copy(),
            coords=None if self.coords is None else self.coords.copy(),
        )

    def add_atom(self, element: str, connect_to: int | None = None, bond_order: int = 1) -> int:
        """Append a new atom, optionally bonding it to an existing atom.

        Returns:
            Index of the newly added atom.
        """
        if element not in MAX_VALENCE:
            raise ValueError(f"Unsupported element: {element!r}")
        if bond_order < 1 or bond_order > 3:
            raise ValueError(f"Bond order must be 1, 2, or 3; got {bond_order}.")
        if connect_to is not None:
            if not (0 <= connect_to < self.num_atoms):
                raise IndexError(f"Atom index {connect_to} out of range.")
            if self.free_valence(connect_to) < bond_order:
                raise ValueError(
                    f"Atom {connect_to} ({self.atoms[connect_to]}) lacks free valence."
                )
            if MAX_VALENCE[element] < bond_order:
                raise ValueError(f"Element {element} cannot form bond order {bond_order}.")

        n = self.num_atoms
        new_adj = np.zeros((n + 1, n + 1), dtype=np.int8)
        if n > 0:
            new_adj[:n, :n] = self.adjacency
        if connect_to is not None:
            new_adj[connect_to, n] = bond_order
            new_adj[n, connect_to] = bond_order

        self.atoms.append(element)
        self.adjacency = new_adj
        if self.coords is not None:
            new_coords = np.zeros((n + 1, 3), dtype=np.float64)
            if n > 0:
                new_coords[:n] = self.coords
            self.coords = new_coords
        return n

    def set_bond(self, i: int, j: int, order: int) -> None:
        """Set the bond order between atoms ``i`` and ``j``."""
        if not (0 <= i < self.num_atoms) or not (0 <= j < self.num_atoms):
            raise IndexError(
                f"Atom indices ({i}, {j}) out of range for graph with {self.num_atoms} atoms."
            )
        if i == j:
            raise ValueError("Self-loops are not allowed.")
        if order < 0 or order > 3:
            raise ValueError(f"Bond order must be between 0 and 3; got {order}.")
        current = int(self.adjacency[i, j])
        delta = order - current
        if delta > 0 and (self.free_valence(i) < delta or self.free_valence(j) < delta):
            raise ValueError(f"Insufficient free valence to set bond ({i}, {j}) to {order}.")
        self.adjacency[i, j] = order
        self.adjacency[j, i] = order

    def remove_atom(self, idx: int) -> None:
        """Remove atom ``idx`` and its incident bonds."""
        if not (0 <= idx < self.num_atoms):
            raise IndexError(f"Atom index {idx} out of range.")
        self.atoms.pop(idx)
        self.adjacency = np.delete(np.delete(self.adjacency, idx, axis=0), idx, axis=1)
        if self.coords is not None:
            self.coords = np.delete(self.coords, idx, axis=0)

"""Pluggable atomic descriptor interface, registry, and built-in descriptors."""

from __future__ import annotations

from typing import Protocol

import numpy as np
from numpy.typing import NDArray

from molops.graph import MAX_VALENCE, MolecularGraph

# Standard atomic weights in unified atomic mass units (Da / g·mol^-1).
# Source: IUPAC approximate standard values for common organic elements.
ATOMIC_MASS: dict[str, float] = {
    "H": 1.008,
    "C": 12.011,
    "N": 14.007,
    "O": 15.999,
    "F": 18.998,
    "S": 32.06,
    "Cl": 35.45,
}


class AtomicDescriptor(Protocol):
    """Protocol for per-atom feature extractors."""

    @property
    def name(self) -> str:
        """Unique identifier for the descriptor."""
        ...

    def compute(self, graph: MolecularGraph) -> NDArray[np.float64]:
        """Return a 1D array of shape ``(num_atoms,)``."""
        ...


class DegreeDescriptor:
    """Number of bonded neighbors for each atom (dimensionless)."""

    @property
    def name(self) -> str:
        return "degree"

    def compute(self, graph: MolecularGraph) -> NDArray[np.float64]:
        if graph.num_atoms == 0:
            return np.zeros(0, dtype=np.float64)
        return np.asarray((graph.adjacency > 0).sum(axis=1), dtype=np.float64)


class ValenceUsageDescriptor:
    """Fraction of maximum simple valence currently used by each atom (0 to 1)."""

    @property
    def name(self) -> str:
        return "valence_usage"

    def compute(self, graph: MolecularGraph) -> NDArray[np.float64]:
        if graph.num_atoms == 0:
            return np.zeros(0, dtype=np.float64)
        used = graph.adjacency.sum(axis=1).astype(np.float64)
        max_v = np.array(
            [MAX_VALENCE.get(el, 4) for el in graph.atoms], dtype=np.float64
        )
        return np.asarray(used / max_v, dtype=np.float64)


class AtomicMassDescriptor:
    """Standard atomic mass (Da / g·mol^-1) for each atom.

    Uses simplified IUPAC standard atomic weights defined in ``ATOMIC_MASS``.
    """

    @property
    def name(self) -> str:
        return "atomic_mass"

    def compute(self, graph: MolecularGraph) -> NDArray[np.float64]:
        if graph.num_atoms == 0:
            return np.zeros(0, dtype=np.float64)
        missing = [el for el in graph.atoms if el not in ATOMIC_MASS]
        if missing:
            raise ValueError(f"Unknown atomic mass for element(s): {sorted(set(missing))}.")
        return np.array([ATOMIC_MASS[el] for el in graph.atoms], dtype=np.float64)


class DistanceToCentroidDescriptor:
    """Euclidean distance of each atom to the geometric centroid (Angstroms).

    Requires ``graph.coords`` to be set. Does not weight atoms by mass.
    """

    @property
    def name(self) -> str:
        return "dist_to_centroid"

    def compute(self, graph: MolecularGraph) -> NDArray[np.float64]:
        if graph.num_atoms == 0:
            return np.zeros(0, dtype=np.float64)
        if graph.coords is None:
            raise ValueError("graph.coords must be set to compute DistanceToCentroidDescriptor.")
        centroid = graph.coords.mean(axis=0)
        return np.asarray(np.linalg.norm(graph.coords - centroid, axis=1), dtype=np.float64)


class DescriptorRegistry:
    """Registry that validates and stacks atomic descriptors into a feature matrix."""

    def __init__(self) -> None:
        self._descriptors: list[AtomicDescriptor] = []
        self._names: set[str] = set()

    def register(self, descriptor: AtomicDescriptor) -> None:
        """Register a new atomic descriptor.

        Raises:
            ValueError: If a descriptor with the same ``name`` is already registered.
        """
        if descriptor.name in self._names:
            raise ValueError(f"Descriptor {descriptor.name!r} is already registered.")
        self._descriptors.append(descriptor)
        self._names.add(descriptor.name)

    @property
    def names(self) -> list[str]:
        """Return registered descriptor names in order."""
        return [d.name for d in self._descriptors]

    def feature_matrix(self, graph: MolecularGraph) -> NDArray[np.float64]:
        """Compute ``(num_atoms, num_descriptors)`` feature matrix.

        Raises:
            ValueError: If any descriptor returns a shape other than ``(num_atoms,)``.
        """
        if not self._descriptors:
            return np.zeros((graph.num_atoms, 0), dtype=np.float64)
        cols: list[NDArray[np.float64]] = []
        for desc in self._descriptors:
            values = np.asarray(desc.compute(graph), dtype=np.float64)
            if values.shape != (graph.num_atoms,):
                raise ValueError(
                    f"Descriptor {desc.name!r} returned shape {values.shape}; "
                    f"expected ({graph.num_atoms},)."
                )
            cols.append(values)
        return np.column_stack(cols)

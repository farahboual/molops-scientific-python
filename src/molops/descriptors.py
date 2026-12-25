"""Pluggable atomic descriptor interface and registry."""

from __future__ import annotations

from typing import Protocol

import numpy as np
from numpy.typing import NDArray

from molops.graph import MAX_VALENCE, MolecularGraph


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
    """Number of bonded neighbors for each atom."""

    @property
    def name(self) -> str:
        return "degree"

    def compute(self, graph: MolecularGraph) -> NDArray[np.float64]:
        if graph.num_atoms == 0:
            return np.zeros(0, dtype=np.float64)
        return np.asarray((graph.adjacency > 0).sum(axis=1), dtype=np.float64)


class ValenceUsageDescriptor:
    """Fraction of maximum valence currently used by each atom."""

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


class DescriptorRegistry:
    """Registry that stacks multiple atomic descriptors into a feature matrix."""

    def __init__(self) -> None:
        self._descriptors: list[AtomicDescriptor] = []

    def register(self, descriptor: AtomicDescriptor) -> None:
        """Register a new atomic descriptor."""
        self._descriptors.append(descriptor)

    @property
    def names(self) -> list[str]:
        """Return registered descriptor names in order."""
        return [d.name for d in self._descriptors]

    def feature_matrix(self, graph: MolecularGraph) -> NDArray[np.float64]:
        """Compute ``(num_atoms, num_descriptors)`` feature matrix."""
        if not self._descriptors:
            return np.zeros((graph.num_atoms, 0), dtype=np.float64)
        cols = [d.compute(graph) for d in self._descriptors]
        return np.column_stack(cols)

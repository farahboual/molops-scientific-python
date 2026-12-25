"""Modular action-space and RL-ready search environment for molecular graphs."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Callable
from dataclasses import dataclass

from molops.graph import MolecularGraph


class Action(ABC):
    """Abstract graph-modification action."""

    @abstractmethod
    def apply(self, graph: MolecularGraph) -> MolecularGraph:
        """Return a new ``MolecularGraph`` with the action applied."""


@dataclass(frozen=True)
class AddAtomAction(Action):
    """Append an atom of ``element`` bonded to ``target_idx``."""

    element: str
    target_idx: int | None = None
    bond_order: int = 1

    def apply(self, graph: MolecularGraph) -> MolecularGraph:
        next_graph = graph.copy()
        next_graph.add_atom(
            self.element, connect_to=self.target_idx, bond_order=self.bond_order
        )
        return next_graph


@dataclass(frozen=True)
class BondOrderAction(Action):
    """Update the bond order between atoms ``i`` and ``j``."""

    i: int
    j: int
    order: int

    def apply(self, graph: MolecularGraph) -> MolecularGraph:
        next_graph = graph.copy()
        next_graph.set_bond(self.i, self.j, self.order)
        return next_graph


@dataclass(frozen=True)
class RemoveAtomAction(Action):
    """Remove atom ``idx`` from the graph."""

    idx: int

    def apply(self, graph: MolecularGraph) -> MolecularGraph:
        next_graph = graph.copy()
        next_graph.remove_atom(self.idx)
        return next_graph


class SearchEnvironment:
    """Lightweight RL-compatible environment wrapping a ``MolecularGraph``."""

    def __init__(
        self,
        initial_graph: MolecularGraph,
        reward_fn: Callable[[MolecularGraph], float],
        max_steps: int = 20,
    ) -> None:
        self._initial = initial_graph.copy()
        self._reward_fn = reward_fn
        self._max_steps = max_steps
        self.state = initial_graph.copy()
        self.steps = 0

    def reset(self) -> MolecularGraph:
        """Reset the environment to the initial graph."""
        self.state = self._initial.copy()
        self.steps = 0
        return self.state

    def step(self, action: Action) -> tuple[MolecularGraph, float, bool]:
        """Apply ``action`` and return ``(next_state, reward, done)``."""
        self.state = action.apply(self.state)
        self.steps += 1
        reward = float(self._reward_fn(self.state))
        done = self.steps >= self._max_steps
        return self.state, reward, done

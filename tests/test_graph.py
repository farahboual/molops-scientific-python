"""Unit tests for molecular graph, descriptors, and action-space environment."""

import numpy as np
import pytest

from molops import (
    AddAtomAction,
    AtomicMassDescriptor,
    BondOrderAction,
    DegreeDescriptor,
    DescriptorRegistry,
    DistanceToCentroidDescriptor,
    MolecularGraph,
    RemoveAtomAction,
    SearchEnvironment,
    ValenceUsageDescriptor,
)


def test_empty_graph_and_descriptors() -> None:
    g = MolecularGraph()
    assert g.num_atoms == 0

    registry = DescriptorRegistry()
    assert registry.feature_matrix(g).shape == (0, 0)

    registry.register(DegreeDescriptor())
    registry.register(ValenceUsageDescriptor())
    registry.register(AtomicMassDescriptor())
    registry.register(DistanceToCentroidDescriptor())
    assert registry.feature_matrix(g).shape == (0, 4)


def test_graph_validation_errors() -> None:
    with pytest.raises(ValueError, match="Adjacency shape"):
        MolecularGraph(atoms=["C"], adjacency=np.zeros((2, 2), dtype=np.int8))

    with pytest.raises(ValueError, match="Coordinates shape"):
        MolecularGraph(
            atoms=["C"],
            adjacency=np.zeros((1, 1), dtype=np.int8),
            coords=np.zeros((2, 3), dtype=np.float64),
        )

    g = MolecularGraph()
    with pytest.raises(ValueError, match="Unsupported element"):
        g.add_atom("Unobtanium")

    c_idx = g.add_atom("C")
    with pytest.raises(ValueError, match="Bond order must be 1, 2, or 3"):
        g.add_atom("H", connect_to=c_idx, bond_order=4)

    with pytest.raises(IndexError, match="out of range"):
        g.add_atom("H", connect_to=99, bond_order=1)

    with pytest.raises(ValueError, match="cannot form bond order 2"):
        g.add_atom("H", connect_to=c_idx, bond_order=2)

    with pytest.raises(ValueError, match="Self-loops"):
        g.set_bond(0, 0, 1)

    with pytest.raises(IndexError, match="out of range"):
        g.set_bond(-1, 0, 1)

    with pytest.raises(IndexError, match="out of range"):
        g.set_bond(0, 5, 1)

    with pytest.raises(ValueError, match="between 0 and 3"):
        g.add_atom("N", connect_to=c_idx, bond_order=1)
        g.set_bond(0, 1, 4)

    with pytest.raises(IndexError, match="out of range"):
        g.remove_atom(42)


def test_graph_add_and_valence_checks() -> None:
    g = MolecularGraph()
    c_idx = g.add_atom("C")
    o_idx = g.add_atom("O", connect_to=c_idx, bond_order=2)

    assert g.num_atoms == 2
    assert g.valence(c_idx) == 2
    assert g.free_valence(c_idx) == 2
    assert g.free_valence(o_idx) == 0

    with pytest.raises(ValueError, match="lacks free valence"):
        g.add_atom("H", connect_to=o_idx, bond_order=1)

    with pytest.raises(ValueError, match="Insufficient free valence"):
        g.set_bond(c_idx, o_idx, 3)


def test_descriptor_registry_and_builtins() -> None:
    g = MolecularGraph(
        atoms=["C", "O", "H"],
        adjacency=np.array([[0, 2, 1], [2, 0, 0], [1, 0, 0]], dtype=np.int8),
        coords=np.array([[0.0, 0.0, 0.0], [2.0, 0.0, 0.0], [-2.0, 0.0, 0.0]], dtype=np.float64),
    )

    registry = DescriptorRegistry()
    registry.register(DegreeDescriptor())
    registry.register(ValenceUsageDescriptor())
    registry.register(AtomicMassDescriptor())
    registry.register(DistanceToCentroidDescriptor())

    mat = registry.feature_matrix(g)
    assert mat.shape == (3, 4)
    assert registry.names == ["degree", "valence_usage", "atomic_mass", "dist_to_centroid"]
    np.testing.assert_allclose(mat[0, :2], [2.0, 0.75])
    np.testing.assert_allclose(mat[1, :2], [1.0, 1.0])
    np.testing.assert_allclose(mat[:, 2], [12.011, 15.999, 1.008])
    np.testing.assert_allclose(mat[:, 3], [0.0, 2.0, 2.0])


def test_descriptor_registry_validation() -> None:
    registry = DescriptorRegistry()
    registry.register(DegreeDescriptor())
    with pytest.raises(ValueError, match="already registered"):
        registry.register(DegreeDescriptor())

    class BadShapeDescriptor:
        @property
        def name(self) -> str:
            return "bad_shape"

        def compute(self, graph: MolecularGraph) -> np.ndarray:
            return np.zeros((graph.num_atoms, 2), dtype=np.float64)

    registry.register(BadShapeDescriptor())
    g = MolecularGraph(atoms=["C"], adjacency=np.zeros((1, 1), dtype=np.int8))
    with pytest.raises(ValueError, match="returned shape"):
        registry.feature_matrix(g)


def test_descriptor_error_cases() -> None:
    g_no_coords = MolecularGraph(atoms=["C"], adjacency=np.zeros((1, 1), dtype=np.int8))
    with pytest.raises(ValueError, match="coords must be set"):
        DistanceToCentroidDescriptor().compute(g_no_coords)

    g_unknown = MolecularGraph(atoms=["He"], adjacency=np.zeros((1, 1), dtype=np.int8))
    with pytest.raises(ValueError, match="Unknown atomic mass"):
        AtomicMassDescriptor().compute(g_unknown)


def test_remove_atom_updates_coords() -> None:
    g = MolecularGraph(
        atoms=["C", "O"],
        adjacency=np.array([[0, 2], [2, 0]], dtype=np.int8),
        coords=np.array([[0.0, 0.0, 0.0], [1.2, 0.0, 0.0]], dtype=np.float64),
    )
    g.add_atom("H", connect_to=0, bond_order=1)
    assert g.coords is not None and g.coords.shape == (3, 3)

    g.remove_atom(1)
    assert g.num_atoms == 2
    assert g.coords is not None and g.coords.shape == (2, 3)


def test_actions_do_not_mutate_original_graph() -> None:
    original = MolecularGraph(
        atoms=["C", "N"],
        adjacency=np.array([[0, 1], [1, 0]], dtype=np.int8),
    )
    orig_adj = original.adjacency.copy()

    _ = AddAtomAction("H", target_idx=0, bond_order=1).apply(original)
    _ = BondOrderAction(0, 1, 2).apply(original)
    _ = RemoveAtomAction(1).apply(original)

    assert original.atoms == ["C", "N"]
    np.testing.assert_array_equal(original.adjacency, orig_adj)


def test_search_environment_actions_and_reset() -> None:
    g = MolecularGraph()
    g.add_atom("C")
    env = SearchEnvironment(g, reward_fn=lambda mol: float(mol.num_atoms), max_steps=3)

    s1, r1, d1 = env.step(AddAtomAction("N", target_idx=0, bond_order=1))
    assert s1.num_atoms == 2
    assert r1 == 2.0
    assert not d1

    s2, _, d2 = env.step(BondOrderAction(0, 1, 2))
    assert s2.adjacency[0, 1] == 2
    assert not d2

    s3, r3, d3 = env.step(RemoveAtomAction(1))
    assert s3.num_atoms == 1
    assert r3 == 1.0
    assert d3

    reset_state = env.reset()
    assert reset_state.num_atoms == 1
    assert env.steps == 0

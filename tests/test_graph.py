"""Unit tests for molecular graph, descriptors, and action-space environment."""

import numpy as np
import pytest

from molops import (
    AddAtomAction,
    BondOrderAction,
    DegreeDescriptor,
    DescriptorRegistry,
    MolecularGraph,
    RemoveAtomAction,
    SearchEnvironment,
    ValenceUsageDescriptor,
)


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


def test_descriptor_registry() -> None:
    g = MolecularGraph()
    c = g.add_atom("C")
    g.add_atom("O", connect_to=c, bond_order=2)
    g.add_atom("H", connect_to=c, bond_order=1)

    registry = DescriptorRegistry()
    registry.register(DegreeDescriptor())
    registry.register(ValenceUsageDescriptor())

    mat = registry.feature_matrix(g)
    assert mat.shape == (3, 2)
    assert registry.names == ["degree", "valence_usage"]
    np.testing.assert_allclose(mat[0], [2.0, 0.75])
    np.testing.assert_allclose(mat[1], [1.0, 1.0])


def test_search_environment_actions() -> None:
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

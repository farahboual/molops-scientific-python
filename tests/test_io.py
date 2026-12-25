"""Tests for XYZ molecular file import/export."""

from pathlib import Path

import numpy as np
import pytest

from molops import MolecularGraph, read_xyz, write_xyz


def test_xyz_round_trip(tmp_path: Path) -> None:
    coords = np.array([[0.0, 0.0, 0.0], [1.22, -0.05, 0.10]], dtype=np.float64)
    graph = MolecularGraph(
        atoms=["C", "O"],
        adjacency=np.array([[0, 2], [2, 0]], dtype=np.int8),
        coords=coords,
    )
    out = write_xyz(graph, tmp_path / "co.xyz", comment="CO test molecule")
    loaded, comment = read_xyz(out)

    assert comment == "CO test molecule"
    assert loaded.atoms == ["C", "O"]
    assert loaded.coords is not None
    np.testing.assert_allclose(loaded.coords, coords, atol=1e-8)
    # XYZ does not store bonds, so loaded adjacency is zeros.
    np.testing.assert_array_equal(loaded.adjacency, np.zeros((2, 2), dtype=np.int8))


def test_write_xyz_validation(tmp_path: Path) -> None:
    g = MolecularGraph(atoms=["C"], adjacency=np.zeros((1, 1), dtype=np.int8))
    with pytest.raises(ValueError, match="coords must be set"):
        write_xyz(g, tmp_path / "missing_coords.xyz")

    g.coords = np.array([[0.0, 0.0, 0.0]], dtype=np.float64)
    with pytest.raises(ValueError, match="newlines"):
        write_xyz(g, tmp_path / "bad_comment.xyz", comment="line1\nline2")

    g.coords = np.array([[np.nan, 0.0, 0.0]], dtype=np.float64)
    with pytest.raises(ValueError, match="finite"):
        write_xyz(g, tmp_path / "nan.xyz")


@pytest.mark.parametrize(
    ("content", "match"),
    [
        ("1\n", "at least 2 header lines"),
        ("abc\ncomment\n", "not an integer"),
        ("-1\ncomment\n", "negative atom count"),
        ("2\ncomment\nC 0 0 0\n", "declared 2 atoms, found 1"),
        ("1\ncomment\nC 0 0\n", "expected 'Symbol x y z'"),
        ("1\ncomment\nXx 0 0 0\n", "Unsupported element symbol"),
        ("1\ncomment\nC 0 foo 0\n", "Invalid coordinates"),
        ("1\ncomment\nC 0 inf 0\n", "Non-finite coordinates"),
    ],
)
def test_read_xyz_malformed_files(tmp_path: Path, content: str, match: str) -> None:
    bad_file = tmp_path / "bad.xyz"
    bad_file.write_text(content, encoding="utf-8")
    with pytest.raises(ValueError, match=match):
        read_xyz(bad_file)

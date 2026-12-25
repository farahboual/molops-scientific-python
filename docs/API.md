# `molops` API Reference

All public symbols are re-exported from the top-level `molops` package.

---

## Molecular Graph (`molops.graph`)

### `MAX_VALENCE: dict[str, int]`
Default maximum simple covalent valence per supported element (`H`, `C`, `N`, `O`, `F`, `S`, `Cl`).

### `MolecularGraph(atoms=..., adjacency=..., coords=None)`
Mutable molecular graph backed by a NumPy adjacency matrix.
- `atoms`: `list[str]` — ordered element symbols.
- `adjacency`: `NDArray[np.int8]` — symmetric `(N, N)` integer bond-order matrix.
- `coords`: `NDArray[np.float64] | None` — optional `(N, 3)` Cartesian coordinates in **Angstroms (Å)**.

**Methods & properties**
- `num_atoms -> int`: Number of atoms in the graph.
- `valence(idx: int) -> int`: Sum of bond orders incident to atom `idx`.
- `free_valence(idx: int) -> int`: Remaining available valence (`MAX_VALENCE[el] - valence(idx)`).
- `copy() -> MolecularGraph`: Deep copy of atoms, adjacency, and coordinates.
- `add_atom(element, connect_to=None, bond_order=1) -> int`: Append an atom with valence checks. Raises `ValueError` or `IndexError` on invalid input.
- `set_bond(i, j, order) -> None`: Set bond order (`0..3`) between `i` and `j`. Explicitly rejects negative indices, out-of-range indices, self-loops, and valence violations.
- `remove_atom(idx) -> None`: Delete atom `idx`, its incident bonds, and its coordinate row (if present).

---

## Actions & Search Environment (`molops.actions`)

All `Action.apply(graph)` implementations are **non-mutating** (they operate on a copy).

- `AddAtomAction(element, target_idx=None, bond_order=1)`
- `BondOrderAction(i, j, order)`
- `RemoveAtomAction(idx)`
- `SearchEnvironment(initial_graph, reward_fn, max_steps=20)`:
  - `reset() -> MolecularGraph`: Restore initial state and reset `steps = 0`.
  - `step(action) -> tuple[MolecularGraph, float, bool]`: Apply `action`, increment `steps`, return `(next_state, reward, done)`.

---

## Atomic Descriptors (`molops.descriptors`)

### `AtomicDescriptor` (`Protocol`)
Interface for per-atom feature extractors:
- `name -> str`: Unique identifier.
- `compute(graph: MolecularGraph) -> NDArray[np.float64]`: Must return shape `(graph.num_atoms,)`.

### Built-in Descriptors
| Class | `name` | Units / Range | Assumptions |
| :--- | :--- | :--- | :--- |
| `DegreeDescriptor` | `"degree"` | dimensionless (`0..N`) | Counts non-zero bond entries. |
| `ValenceUsageDescriptor` | `"valence_usage"` | fraction (`0.0..1.0`) | Uses simplified `MAX_VALENCE` limits. |
| `AtomicMassDescriptor` | `"atomic_mass"` | Da (`g·mol⁻¹`) | Uses IUPAC approximate weights in `ATOMIC_MASS`. |
| `DistanceToCentroidDescriptor` | `"dist_to_centroid"` | Angstroms (Å) | Unweighted geometric centroid; requires `graph.coords`. |

### `DescriptorRegistry`
- `register(descriptor) -> None`: Raises `ValueError` on duplicate `descriptor.name`.
- `names -> list[str]`: Registered descriptor names in order.
- `feature_matrix(graph) -> NDArray[np.float64]`: Computes `(num_atoms, num_descriptors)`. Validates that every descriptor returns shape `(num_atoms,)`.

---

## 3D Grid & Electrostatic Potential (`molops.potential`)

Computes the softened Coulomb potential:

$$V(\mathbf{r}) = \sum_{i=1}^{N} \frac{q_i}{\sqrt{\|\mathbf{r} - \mathbf{r}_i\|^2 + \varepsilon^2}}$$

### `Grid3D(origin, spacing, shape)`
Frozen dataclass representing a uniform 3D Cartesian grid in Angstroms.
- Validates: `origin` has 3 finite floats; `spacing` is finite and `> 0`; `shape` has 3 integers `>= 1`.
- `num_points -> int`: Total points `nx * ny * nz`.
- `points() -> NDArray[np.float64]`: Flattened `(num_points, 3)` coordinates.

### Kernels
All kernels validate `coords` shape `(N, 3)`, `charges` shape `(N,)`, finiteness, and `eps > 0`.
- `compute_esp_naive(coords, charges, grid, eps=1e-6)`: Pure-Python loop baseline.
- `compute_esp_vectorized(coords, charges, grid, eps=1e-6)`: Full `scipy.spatial.distance.cdist` matrix.
- `compute_esp_chunked(coords, charges, grid, eps=1e-6, chunk_size=2048)`: Bounded-memory block computation (ideal for large grids).

---

## Molecular File I/O (`molops.io`)

Note: Standard XYZ stores element symbols and 3D coordinates (Å), **not** bond connectivity. Loaded graphs have an all-zero adjacency matrix.

- `write_xyz(graph, path, comment="") -> Path`: Rejects missing/non-finite coords and multiline comments.
- `read_xyz(path, *, strict_elements=True) -> tuple[MolecularGraph, str]`: Strictly validates headers, atom counts, element symbols, and finite float coordinates.

---

## Visualization (`molops.viz`) *(optional: `pip install "molops[viz]"`)*

- `CameraConfig(elev=22.0, azim=35.0)`
- `save_esp_and_benchmark_figure(graph, grid, esp, t_naive, t_vec, output_path, ...)`
- `save_rotating_molecule_gif(graph, charges, output_path, camera=CameraConfig(), ...)`

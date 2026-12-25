# molops — Modular Scientific Python for Molecular Graphs & 3D Fields

[![CI](https://github.com/farahboual/molops-scientific-python/actions/workflows/ci.yml/badge.svg)](https://github.com/farahboual/molops-scientific-python/actions/workflows/ci.yml)
![Coverage](https://img.shields.io/badge/coverage-99%25-brightgreen)
![Python](https://img.shields.io/badge/python-3.10%20%7C%203.11%20%7C%203.12-blue)
![License](https://img.shields.io/badge/license-MIT-green)

A clean, modular, strictly typed, and benchmarked scientific Python toolkit demonstrating:

1. **Modular Molecular Graph & Action-Space Engine** (`molops.graph`, `molops.actions`, `molops.descriptors`)
   - NumPy-backed adjacency matrices with valence-checked atom and bond mutations.
   - Pluggable `AtomicDescriptor` protocol & `DescriptorRegistry` for stacking per-atom feature matrices.
   - RL-ready `SearchEnvironment` (`reset`, `step`) with composable `Action` objects.
2. **Vectorized 3D Grid & Electrostatic Potential (ESP) Kernel** (`molops.potential`)
   - Uniform `Grid3D` discretization.
   - Pure-Python baseline (`compute_esp_naive`) vs. vectorized SciPy/NumPy (`compute_esp_vectorized`) with `cProfile` profiling and **>100× speedup**.
3. **2D/3D Scientific Visualization** (`molops.viz`)
   - Publication-style 2D ESP contour slice overlaid on molecular bonds + runtime benchmark chart.
   - Animated 360° rotating 3D molecular graph colored by partial charge.

---

## Visual Demo

![ESP Slice and Benchmark](docs/assets/esp_and_benchmark.png)
*Left: 2D electrostatic potential (ESP) contour slice overlaid on formamide's molecular graph (`z = -0.05 Å`). Right: wall-clock runtime comparison between the pure-Python baseline and the vectorized SciPy/NumPy kernel.*

<p align="center">
  <img src="docs/assets/demo_rotation.gif" alt="3D Rotating Molecular Graph Demo" width="460" />
  <br />
  <em>360° rotating 3D molecular graph colored by partial atomic charge (RdBu_r scale).</em>
</p>

Regenerate all figures and run the full end-to-end walkthrough in one command:

```bash
python examples/demo.py
```

---

## Architecture

```mermaid
flowchart LR
    G["MolecularGraph\n(NumPy adjacency + coords)"]
    A["Action\n(AddAtom / BondOrder / RemoveAtom)"]
    E["SearchEnvironment\n(reset / step)"]
    D["DescriptorRegistry\n(AtomicDescriptor protocol)"]
    P["Grid3D & ESP Kernel\n(naive vs vectorized SciPy)"]
    V["molops.viz\n(2D slice PNG / 3D rotating GIF)"]

    A --> E
    G --> E
    G --> D
    G --> P
    P --> V
    G --> V
```

---

## Measured Performance Benchmark

Evaluated with `benchmarks/bench_esp.py` (**warm-up + 5 repetitions**, median ± std dev, peak memory via `tracemalloc`; Python 3.13.0, NumPy 2.5.5, SciPy 1.15.3, Windows AMD64):

| Grid / System | Kernel | Median Runtime | Peak Memory | Max Abs Error |
| :--- | :--- | ---: | ---: | ---: |
| `11³` (1,331 pts, 10 atoms) | Naive loop | `0.0534 s` (±`0.0197 s`) | — | baseline |
| `11³` (1,331 pts, 10 atoms) | Vectorized | `0.0004 s` (`123.4×`) | `354.7 KiB` | `1.11e-16` |
| `21³` (9,261 pts, 25 atoms) | Naive loop | `0.5514 s` (±`0.0540 s`) | — | baseline |
| `21³` (9,261 pts, 25 atoms) | Vectorized | `0.0048 s` (`114.9×`) | `5,716.9 KiB` | `8.88e-16` |
| `21³` (9,261 pts, 25 atoms) | Chunked (`2048`) | `0.0046 s` | `1,890.7 KiB` | `0.00e+00` vs vec |
| `41³` (68,921 pts, 60 atoms) | Vectorized | `0.1009 s` (±`0.0052 s`) | `99,075.1 KiB` | baseline |
| `41³` (68,921 pts, 60 atoms) | Chunked (`2048`) | **`0.0756 s`** (±`0.0058 s`) | **`5,995.0 KiB`** (**16.5× less RAM**) | `5.55e-17` |

*Timings depend on CPU, Python, NumPy, and SciPy versions. Run locally to print your exact environment details and numbers:*

```bash
python benchmarks/bench_esp.py
```

---

## Installation

```bash
python -m venv .venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate
pip install -e ".[viz,dev]"
```

*(Install without visualization dependencies using `pip install -e ".[dev]"`.)*

---

## How to Extend (Adding a Custom Descriptor)

Researchers can add a new per-atom descriptor without touching the core library:

```python
import numpy as np
from molops import DescriptorRegistry, MolecularGraph


class IsHeavyAtomDescriptor:
    @property
    def name(self) -> str:
        return "is_heavy"

    def compute(self, graph: MolecularGraph) -> np.ndarray:
        return np.array([0.0 if el == "H" else 1.0 for el in graph.atoms], dtype=np.float64)


registry = DescriptorRegistry()
registry.register(IsHeavyAtomDescriptor())
```

---

## Testing, Coverage & Quality Checks

Run the same checks configured in GitHub Actions:

```bash
ruff check src tests examples benchmarks
mypy src
pytest --cov=molops --cov-report=term-missing
```

Latest local test run (**27 passed**, `450` statements, `99%` total coverage):

| Module | Coverage |
| :--- | ---: |
| `src/molops/__init__.py` | `100%` |
| `src/molops/actions.py` | `100%` |
| `src/molops/descriptors.py` | `100%` |
| `src/molops/graph.py` | `100%` |
| `src/molops/io.py` | `100%` |
| `src/molops/potential.py` | `99%` |
| `src/molops/viz.py` | `99%` |

## Documentation & Examples

- **API Reference**: [docs/API.md](docs/API.md)
- **Contributing Guide**: [CONTRIBUTING.md](CONTRIBUTING.md)
- **Analytical Water (H₂O) XYZ & ESP Validation**: `python examples/xyz_workflow.py`
- **3D Visualization & Benchmark Demo**: `python examples/demo.py`

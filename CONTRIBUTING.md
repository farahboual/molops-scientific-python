# Contributing to `molops`

Thank you for contributing! This short guide explains how to set up a development environment, extend the library, and verify changes.

## Development Setup

```bash
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
pip install -e ".[viz,dev]"
```

## Quality Checks

Run all checks before committing:

```bash
ruff check src tests examples benchmarks
mypy src
pytest --cov=molops --cov-report=term-missing
```

## Adding a New Atomic Descriptor

Implement the `AtomicDescriptor` protocol in `src/molops/descriptors.py` (or in your own module) and register it with `DescriptorRegistry`:

1. Provide a unique `name` property (`str`).
2. Implement `compute(self, graph: MolecularGraph) -> NDArray[np.float64]` returning shape `(graph.num_atoms,)`.
3. Handle `graph.num_atoms == 0` gracefully by returning `np.zeros(0, dtype=np.float64)`.
4. Document units and chemical assumptions in the docstring.
5. Add unit tests covering normal inputs, empty graphs, and invalid states.

## Benchmarking

Always include warm-up runs, multiple repetitions, environment details, and numerical error checks when modifying numerical kernels. Run:

```bash
python benchmarks/bench_esp.py
```

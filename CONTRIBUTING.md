# Contributing to LMV-Fuse

Thanks for considering a contribution. This project is research-stage
code accompanying a paper submission, so the bar for changes is
maintainability and reproducibility rather than feature-completeness.

## Quick start for contributors

```bash
git clone https://github.com/<you>/lmv-fuse.git
cd lmv-fuse
pip install -e ".[dev]"

# Verify everything works
bash run_all_tests.sh
pytest tests/ -m "not gpu"
```

## Before opening a PR

1. **Run the full test suite**: `pytest tests/ -m "not gpu"` — all 27
   CPU tests must pass.
2. **Lint**: `ruff check lmv_fuse tests` — no warnings.
3. **Format**: `black lmv_fuse tests scripts` (optional but preferred).
4. **If you touched GPU code**, run `pytest tests/test_gpu.py` on a
   CUDA machine. CI's GPU workflow needs a self-hosted runner.
5. **Update tests**: any new module needs at least 2 unit tests (happy
   path + one edge case).
6. **Update docs**: if a script gains new CLI flags, update its
   module-level docstring.

## Code style

- Line length: 100 chars (configured in `pyproject.toml`)
- Python 3.9+ type hints welcomed but not required for internal funcs
- Dataclasses for config objects, not dicts
- Shape comments (e.g. `x: [B, K, n, d]`) at function boundaries

## What changes are welcome

- **Bug fixes**: especially in edge cases for non-standard K or n values
- **Performance**: GPU kernel improvements, better Flash-Attn integration
- **Real-data experiments**: integrations with other multi-view datasets
- **Documentation**: clarifications, examples, diagrams

## What changes are unlikely to be merged

- Breaking changes to module interfaces without a migration path
- New features unrelated to the paper's scope (multi-modal fusion,
  tracking, etc. — these are great as forks)
- Silent downgrades of approximation quality for speed without a flag

## Questions?

Open a discussion at
https://github.com/VadimBig/lmv-fuse/discussions
or email the corresponding author.

# Contributing to PhysResearch

Thank you for considering a contribution. This guide describes how to propose changes that are clear, reproducible, and straightforward to review.

## Before you start

- Search the issue tracker and existing pull requests to see whether the work is already being discussed.
- For a substantial change, open an issue first to agree on the intended behavior and scope.
- For a security vulnerability, follow [SECURITY.md](SECURITY.md) and report it privately instead of opening a public issue.
- Keep changes focused. Explain any numerical, API, or compatibility tradeoffs in the issue or pull request.

## Development setup

PhysResearch supports Python 3.9 and newer. From a local clone, install the package in editable mode and pytest:

```bash
python -m pip install -e .
python -m pip install pytest
```

To install every backend and feature extra together with `pytest` and `pytest-cov` (a large download), use `python -m pip install -e ".[dev]"`.

Optional framework backends and features are installed through extras. Install only the extra needed for the area you are working on; some backends and native solver integrations have substantial or platform-specific dependencies. See the installation section in [README.md](README.md) and the optional dependency groups in `pyproject.toml`.

## Tests and validation

Add or update tests for behavior changes, bug fixes, and new public APIs. Prefer focused tests that cover both expected behavior and relevant invalid inputs. For example:

```bash
python -m pytest tests/test_geometry.py
```

Tests live in `tests/`: one `test_*.py` suite per area (including `test_numerics.py`, `test_domains.py` and `test_verification.py` for `physresearch.numerics`, `physresearch.domains` and `physresearch.verification`), per-model suites in `tests/test-model/`, backend suites in `tests/test-backend/` and `tests/test-trainer-backend/`, and the registry-wide Tier A/B/C suite in `tests/test_pde_everything.py`, which is the slowest. `python -m pytest tests --ignore=tests/test_pde_everything.py` runs everything else.

Run the relevant focused test file while iterating, then run the full suite before submitting when the installed dependencies permit it:

```bash
python -m pytest
```

Pushes are also exercised by the project's GitHub workflows (a scheduled sharded test run, and manual benchmark and example runs; see the README's Testing section and `.github/workflows/`). They do not replace running the relevant tests yourself first.

If a test requires an optional backend or external solver that is unavailable in your environment, say so in the pull request and include the validation you were able to perform. Do not describe unrun tests as passing.

For changes to PDE residuals or numerical methods, include the equation, assumptions, coordinate and field conventions, boundary or initial conditions, and a reference where applicable. Check shapes, dtypes, device behavior, and finite outputs across the relevant backend(s). For user-facing examples, make sure the documented calls match the public API.

Documentation sources are `README.md`, `index.html` (the project landing page, which mirrors the README) and `docs/`. Edit these, not `site/`, which `mkdocs build` regenerates. When you change a count or a public name, update the README, `index.html` and `docs/` together.

## Pull requests

1. Create a branch for the change.
2. Make the smallest coherent change and update relevant documentation or examples.
3. Run the applicable checks and record the exact commands and results.
4. Open a pull request against the project’s default branch. Describe the problem, the chosen solution, compatibility implications, and any limitations. Link related issues and include screenshots or numerical comparisons when they clarify the change.
5. Keep the pull request focused and respond constructively to review feedback.

Maintainers may ask for revisions, tests, or a narrower scope before merging. Please do not add generated files, local environment data, credentials, or unrelated formatting changes.

## Style and compatibility

- Follow the existing Python style and naming conventions in the affected module.
- Preserve existing public behavior unless the change intentionally updates it; document intentional API changes.
- Validate inputs at public boundaries and use actionable error messages.
- Keep optional dependencies optional. Do not make importing the base package require an optional backend or external solver.
- Keep numerical changes reproducible and explain solver settings or tolerances that materially affect results.

## Licensing and conduct

PhysResearch is distributed under the GNU Affero General Public License, version 3 only (AGPL-3.0-only). By submitting a contribution, you agree that it may be distributed under that license. Do not submit code or other material unless you have the right to contribute it.

All contributors are expected to follow the project’s [Code of Conduct](CODE_OF_CONDUCT.md).
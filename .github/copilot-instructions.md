# Instructions for coding agents

`samplepaths` generates realizations of stochastic processes as NumPy arrays. It is pure Python on NumPy and SciPy, and it is meant to stay that way.

## Where knowledge lives

Everything a contributor needs to know is in this repository. Keep it there: do not store rules, plans or decisions in a memory or notes of your own.

| When you | Read | And update it when |
| --- | --- | --- |
| start any work | this file | you are given a rule which should hold from now on |
| look for what to do, or put something off | `docs/project/roadmap.rst` | work is finished, found or postponed |
| are about to choose between alternatives | `docs/project/decisions.rst` | a choice is made which someone could later question |
| optimize, compare with `stochastic-rs` or change a workflow | `docs/project/maintenance.rst` | you learn something the next person would have to learn again |

Do not reopen a decision recorded in `docs/project/decisions.rst` without a new reason; say what changed. Update these files in the same change as the work they describe.

## Commands

Everything runs through `uv` and the top-level `Makefile`. Do not add another task runner or per-folder make files. All dependencies, those of the docs included, are dependency groups in `pyproject.toml`; do not add requirements files.

```shell
make install   # create the environment from uv.lock
make check     # lint, type check, test and build the docs: run it before you finish
make format    # format and apply the safe lint fixes
make           # list all targets
```

The workflows in `.github/workflows` call make targets only. A step which needs more than one command is a Python script in `.github/scripts` with a make target of its own, not shell in the workflow.

## Rules for the code

- **American English** in code, comments, documentation and commit messages: color, behavior, modeling, analyze.
- **One class per file.** Every class, internal base classes included, has its own module named after it in snake case. Modules of helper functions without a class are fine and start with an underscore, such as `_recurrence.py`.
- **Files stay under 300 lines.** Split a file before it reaches that size. What a split produces goes into a place of its own, named after the file it came from: a private subpackage for code (`diffusion_process.py` with `_diffusion_process/`, `make_images.py` with `_images/`), and a subdirectory for documentation pages and tests (`comparison.rst` with `comparison/`, `tests/sample_paths/`). The original file stays where it was and keeps its name.
- **Standard tooling only.** `ruff` for lint and format, `mypy` in strict mode, `pytest`. No unusual configuration.
- Every public module, class, method and function has a docstring with Sphinx field lists (`:param name:`, `:returns:`, `:raises Error:`). Types are in the hints, not in the docstrings.
- Constructors take keyword-only parameters, and parameters are validated in property setters with the functions of `samplepaths.utils.validation`.
- Import `override` from `samplepaths._compat`, which supports Python 3.11.

## Seeded results must not change

`sample()` and `sample_at()` return the same values, bit for bit, for the same seed from one version to the next. This is a promise to users.

- An optimization must compute the same values in the same order of floating point operations. Run `make check-seeded`, which compares with the last release bit for bit.
- A better algorithm goes into a new method, not into `sample()`. This is why exact sampling is `sample_exact()` and `sample_paths_exact()`.
- A fix which has to change results is allowed. The changelog then says which process, what was wrong and how results change.
- `sample_paths()` may draw its random numbers in a different order than repeated calls to `sample()`. It must give the same distribution, and the same result for the same seed and number of workers.

## Adding a process

1. Add a module with the class to the subpackage of its family: `continuous`, `diffusion`, `discrete`, `timeseries`, `multivariate` or `noise`. Derive from `BaseTimeProcess` for a process on a time interval or `BaseSequenceProcess` for one which evolves in steps.
2. Export it from the subpackage and from `samplepaths/__init__.py`.
3. Add a test module in the same layout under `tests`, with invalid parameters, the string representations, shapes, seeded values and a check against a known moment or distribution.
4. Add the process to `CASES` in `tests/sample_paths/cases.py`; the tests of `sample_paths()` and the check of seeded results read it.
5. Add an example named `docs/examples/<family>/plot_<module>.py`; a test fails without it.
6. Override `_sample_paths` when all realizations can be generated together. A loop over steps in Python with all realizations in one array is the usual way. Check on a large batch whether threads help before setting `_parallel_paths`: many short NumPy calls on small arrays get slower with more threads.
7. If a realization stays the same when all its normal numbers change their sign, set `_even_in_normals`. If the process does not support antithetic sampling, add it to `UNSUPPORTED` in `tests/sample_paths/test_antithetic.py`.

A process with several components returns one array with a component axis: `(components, n + 1)` from `sample()` and `(paths, components, n + 1)` from `sample_paths()`.

## Documentation is part of the change

- Update every affected page in the same change: the guide page in `docs/guide`, the performance and comparison pages when a number moves, the README and an "Unreleased" section in `docs/project/changelog.rst`, above the list of versions.
- Rewrite and reorganize so that the docs read as one coherent guide. Do not append a section per change.
- Quote measured numbers only. Sampling times come from `docs/scripts/benchmark.py` and go into `docs/guide/performance/timings.rst`; the comparison with `stochastic-rs` comes from `docs/scripts/compare_rust.py` and `compare_rust_outputs.py` and goes into `docs/project/comparison/speed.rst` and `agreement.rst`.
- The docs build with warnings as errors and run every example of the gallery.

## Git and releases

- `master` is protected: changes go through a pull request, merged by squashing. The maintainer merges; do not merge yourself.
- Commit, push or open a pull request only when asked to.
- The version is not written in any file. It is read from the git tag: `v0.6.0` gives `0.6.0`.
- To release: in a pull request, move the "Unreleased" section of `docs/project/changelog.rst` to the page of its minor version in `docs/project/changelog/`, under a heading with the version and its date. After it is merged, create a GitHub release on `master` with the tag `vX.Y.Z`. Publishing the release uploads to PyPI.

## Comparing with stochastic-rs

`stochastic-rs` is a package with a Rust core which serves as the reference for speed and for checking results. It is not a dependency. `docs/project/maintenance.rst` has the details, and what was learned about performance and the workflows.

- Its `n` is the number of points of a realization; here `n` is the number of increments.
- The two use different random number generators, so only distributions can be compared. A single small p-value among many comparisons is expected by chance; repeat with more realizations before concluding that two results differ.
- Parameters are often defined differently. The comparison script documents the mapping for each process.

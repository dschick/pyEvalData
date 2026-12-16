# Changelog

All notable changes to this project are documented in this file. The format
is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and the
project adheres to [Semantic Versioning](https://semver.org/).

## [2.0.0] - 2026-12-16

Version 2.0.0 uses [xarray](https://docs.xarray.dev) as data model and adds an
object-based API for the evaluation. All methods of v1 are still available and
return the same results, except for the fixed bugs listed below. Please read
the [migration guide](https://pyevaldata.readthedocs.io/en/latest/migration.html).

### Added

- `Evaluation.scans()` and `Evaluation.sequence()` return `Scans` and
  `Sequence` objects with the chainable methods `fit()` and `plot()`.
- `Result` container of the evaluated data, similar to
  [udkm1Dsim](https://github.com/dschick/udkm1Dsim): entries are accessed by
  name as numpy arrays, with `coords`, `dims()`, `attrs`, and `to_xarray()`.
- `FitResult` with the best values and errors of all fit parameters, the fit
  statistics, and the `lmfit.model.ModelResult` objects.
- Text and HTML representations of `Evaluation`, the sources, `Scan`,
  `Result`, and `FitResult`, e.g. a table of all fit parameters with errors.
- `Source.get_scan_list_dataset()` returns the data of multiple scans as one
  `xarray.Dataset` with the dimension `scan`.
- The initial motor positions are available as counters, e.g. `fluence*signal`
  ([#39](https://github.com/dschick/pyEvalData/issues/39)).
- `xcol` and `clist` as arguments of `scans()` and `sequence()`.
- Models and parameters of fits per counter as `dict`, and per element of a
  sequence as `list`, e.g. for different start values.
- `last_res_as_par` keeps the bounds as well as the fixed and constrained
  parameters of the given parameters.
- `PalH5` can follow external links in the h5 files (`follow_links`).
- Migration guide and changelog in the documentation.

### Changed

- The scan data of all sources is an `xarray.Dataset` with the dimension
  `point` instead of a `numpy.recarray`
  ([#55](https://github.com/dschick/pyEvalData/issues/55)). Multidimensional
  data has the additional dimensions `<name>_dim_<i>`, and the initial motor
  positions are scalar coordinates. The NeXus files used for caching are
  unchanged.
- Binning onto a grid: all points of all scans are averaged in a single pass
  within bins whose edges are fixed by the grid. The x-values are the mean
  x-values in each bin, and the grid points of the non-empty bins are given as
  `<xcol>_grid`. Without a grid, the first scan of the list or sequence
  defines the grid, so all elements of a sequence share the same grid.
- `plot_separate=True` uses the name of the scans as figure title and the
  counters as subplot titles, which do not overlap anymore.
- `file_path` defaults to `'./'` for `Spec`, `SardanaNeXus`, and `PalH5`.
- Requires Python >= 3.10, matplotlib >= 3.6, and xarray >= 2023.1.

### Fixed

- v1 binned the data twice for a given grid, the second time onto the mean
  x-values of the first pass, so points could end up in neighboring bins,
  e.g. for irregular grids or filtered data.
- numpy functions, such as `sqrt` or `exp`, work in counter definitions with
  error propagation.
- `binning=False` works for more than one scan.
- Numbers in scientific notation, e.g. `1e-3`, work in counter definitions.
- The fit of data with `NaN` values selected wrong data points.
- `select` in fits works with multiple counters
  ([#8](https://github.com/dschick/pyEvalData/issues/8)).
- Large multidimensional data does not fail with a `dtype` size error
  ([#49](https://github.com/dschick/pyEvalData/issues/49)).
- `PalH5` with `follow_links`
  ([#61](https://github.com/dschick/pyEvalData/issues/61)), its initialization
  order, and the parsing of folders restricted to the top level.
- The date of `SardanaNeXus` scans.
- The encoding of the search string for counter names.
- Wrong defaults and descriptions in the docstrings.

### Removed

- `Evaluation.plot_mesh_scan()`, which relied on `matplotlib.mlab.griddata`,
  removed in matplotlib 3.1.

### Infrastructure

- Packaging with `pyproject.toml` and hatchling, uv with `uv.lock`, ruff
  instead of flake8, nox, pre-commit, and bump-my-version.
- CI with uv on Python 3.10 to 3.14 for Linux, macOS, and Windows, and
  coverage reports to Codecov.
- Documentation on Read the Docs with executed example notebooks, a PDF build
  with xelatex, and an updated concept figure.
- Regression tests against the results of v1.6.0 and tests of the binning
  against `xarray`.

## [1.6.0] - 2023-12-27

The changes of earlier versions are not documented in this file, please see the
[git history](https://github.com/dschick/pyEvalData/commits/v1.6.0).

[2.0.0]: https://github.com/dschick/pyEvalData/compare/v1.6.0...v2.0.0
[1.6.0]: https://github.com/dschick/pyEvalData/tree/v1.6.0

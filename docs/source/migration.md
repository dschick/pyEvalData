# Migration to v2.0

pyEvalData v2.0 uses [xarray](https://docs.xarray.dev) as internal data
structure of the raw data. All methods of v1 are still available and return
the same results, except for the fixed bugs listed below, but some return types
changed and a new, object-based API was added.

## Data of the sources

The scan data is an `xarray.Dataset` instead of a `numpy.recarray`:

| v1                                  | v2                                            |
|-------------------------------------|-----------------------------------------------|
| `scan.data.dtype.names`             | `list(scan.data.data_vars)`                   |
| `data['delay']` (ndarray)           | `data['delay']` (DataArray), `.values` for the ndarray |
| `Pt_No` column (added automatically)| `point` dimension coordinate                  |
| initial motor positions as data columns | scalar coordinates, e.g. `data['fluence']` |

The attribute access `scan.delay` or `source.scan1.delay` still returns a
`numpy.ndarray`.
Multidimensional data, such as detector images, has the dimension `point`
and additional dimensions `<name>_dim_<i>`.
The new method `Source.get_scan_list_dataset(scan_list)` returns the data of
several scans as one `xarray.Dataset` with the additional dimension `scan`.

The NeXus files used for caching are unchanged, so existing files can still
be used.

## Evaluation

| v1                                          | v2                                                   |
|---------------------------------------------|------------------------------------------------------|
| `ev.eval_scans(scans)` / `ev.plot_scans(scans)` | `ev.scans(scans)`, `scans['abs_mag']`, `.plot()` |
| `ev.fit_scans(scans, mod, pars)`            | `ev.scans(scans).fit(mod, pars).plot()`              |
| `ev.plot_scan_sequence(seq)`                | `ev.sequence(seq, label_format='{:.0f} K').plot()`   |
| `ev.fit_scan_sequence(seq, mod, pars)`      | `ev.sequence(seq).fit(mod, pars).plot()`             |
| `res['abs_mag']['AErr']`                    | `seq.fit_result['A_err']` with dimensions `sequence`, `counter` |
| `sequence_type='temperature'`               | `label_format='{:.2f}  K'`                           |
| `ev.export_scan_sequence(...)`              | `seq.to_xarray().to_netcdf(...)` or `seq.to_xarray().to_dataframe().to_csv(...)` |
| `ev.plot_mesh_scan(...)`                    | removed, it relied on `matplotlib.mlab.griddata` which was removed in matplotlib 3.1 |

### Results

`scans()`, `sequence()`, and the `fit_result` of both return `Result`
objects, similar to the results of
[udkm1Dsim](https://github.com/dschick/udkm1Dsim). The data are accessed by
their names as `numpy.ndarray`, e.g. `scans['abs_mag']`, `scans.abs_mag_err`,
or `scans['delay']`. `keys()` lists the data entries, `coords` the
coordinates, and `dims(name)` the dimensions of an entry. A `Result` cannot be
unpacked as a tuple, so new entries can be added without breaking existing
code. `to_xarray()` returns all data as `xarray.Dataset` for selections,
plotting, and export.

| entry               | meaning                                                   |
|---------------------|-----------------------------------------------------------|
| `<counter>`         | average (or sum for Poisson statistics) of the counter     |
| `<counter>_err`     | error of the counter, given by `yerr` (`std` or `err`)     |
| `<xcol>`            | mean x-value of the data in each bin                       |
| `<xcol>_err`        | error of the x-values, given by `xerr`                     |
| `<xcol>_grid`       | grid point of each non-empty bin, dimension of the data    |

A `Sequence` has the additional dimension `sequence` with the parameters as
coordinate as well as the coordinates `label` and `index`. Its elements are
given by `seq.scans_list`. All elements of a sequence share the grid
`<xcol>_grid`, while `<xcol>` is a 2D coordinate. Without binning, the data
of a sequence have the dimension `point` instead.

### Binning

The edges of the bins are fixed by the grid points: they are in the middle
between neighboring grid points. All data points of all scans within a bin are
averaged in a single step. The x-values are the mean x-values in each bin and
the grid points of the non-empty bins are given as `<xcol>_grid`. If no
`xgrid` is given, the x-values of the first scan define the grid, also for all
elements of a sequence.

### Arguments

The `xcol` and `clist` can be given as arguments of `scans()` and
`sequence()` and default to the attributes of the `Evaluation` object, which
are not altered anymore during the evaluation.

Models and parameters for fits can be given per counter as `dict` with the
counter names as keys. For sequences, a `list` provides one model or one set of
parameters (or a `dict` per counter) for each element of the sequence, e.g.
different start values. This also applies to `fit_scan_sequence()`: in v1, a
`list` was interpreted as one element per counter.
The given `lmfit.Parameters` are not altered, also not for
`last_res_as_par=True`.

## Fixed bugs of v1

- v1 binned the data twice: once onto the given grid and then onto the mean
  x-values of the first binning. As the bin edges of the second step are not
  the ones of the given grid, points could end up in the neighboring bin,
  which changed the averages and errors in some bins, e.g. for irregular
  grids or filtered data. v2 bins once onto the given grid.

- numpy functions, such as `sqrt` or `exp`, can be used in counter
  definitions also with error propagation (`propagate_errors=True`).
- `binning=False` works for more than one scan.
- numbers in scientific notation, e.g. `1e-3`, can be used in counter
  definitions.
- the fit of data with `NaN` values selected wrong data points.
- large multidimensional data does not fail with a `dtype` size error.

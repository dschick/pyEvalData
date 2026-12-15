# Migration to v2.0

pyEvalData v2.0 uses [xarray](https://docs.xarray.dev) as internal data
structure. All methods of v1 are still available and return the same results,
but some return types changed and a new, object-based API was added.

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
| `ev.eval_scans(scans)` / `ev.plot_scans(scans)` | `ev.scans(scans)`, `.data`, `.plot()`           |
| `ev.fit_scans(scans, mod, pars)`            | `ev.scans(scans).fit(mod, pars).plot()`              |
| `ev.plot_scan_sequence(seq)`                | `ev.sequence(seq, label_format='{:.0f} K').plot()`   |
| `ev.fit_scan_sequence(seq, mod, pars)`      | `ev.sequence(seq).fit(mod, pars).plot()`             |
| `res['abs_mag']['AErr']`                    | `seq.fit_result['A_err'].sel(counter='abs_mag')`     |
| `sequence_type='temperature'`               | `label_format='{:.2f}  K'`                           |
| `ev.export_scan_sequence(...)`              | `seq.data.to_netcdf(...)` or `seq.data.to_dataframe().to_csv(...)` |
| `ev.plot_mesh_scan(...)`                    | removed, it relied on `matplotlib.mlab.griddata` which was removed in matplotlib 3.1 |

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

- numpy functions, such as `sqrt` or `exp`, can be used in counter
  definitions also with error propagation (`propagate_errors=True`).
- `binning=False` works for more than one scan.
- numbers in scientific notation, e.g. `1e-3`, can be used in counter
  definitions.
- the fit of data with `NaN` values selected wrong data points.
- large multidimensional data does not fail with a `dtype` size error.

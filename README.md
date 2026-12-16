# Welcome to pyEvalData

[![Documentation Status](https://readthedocs.org/projects/pyevaldata/badge/?version=latest)](https://pyevaldata.readthedocs.io/en/latest/?badge=latest)
![CI](https://github.com/dschick/pyEvalData/actions/workflows/main.yml/badge.svg)
![pypi](https://github.com/dschick/pyEvalData/actions/workflows/upload-to-pypi.yml/badge.svg)
[![codecov](https://codecov.io/gh/dschick/pyEvalData/branch/develop/graph/badge.svg?token=B73OXF4YRI)](https://codecov.io/gh/dschick/pyEvalData)

This is a Python module to read and evaluate experimental data. It can handle
raw data from different sources such as
[spec](https://certif.com/content/spec/),
[hdf5](https://www.hdfgroup.org/solutions/hdf5/),
[NeXus](https://www.nexusformat.org/) files which are common data formats at
synchrotrons, FELs, as well as in a growing number of laboratories. The
evaluation provides common functionalities such as binning, error calculation,
and advanced data manipulation via algebraic expressions as well as data
filters. Furthermore, advanced wrapper functions allow for plotting and fitting
sequences of one or multiple scans in dependence of an external parameter.
The raw and evaluated data are available as [xarray](https://docs.xarray.dev)
`Dataset` for easy selection, plotting, and export.

A minimal code example would look like this:

```python
import numpy as np
import pyEvalData as ped
# define your data source
spec = ped.io.Spec(file_name='data.spec')
# initialize the evaluation
ev = ped.Evaluation(spec)
# define the x- and y-data
ev.xcol = 'motor1'
ev.clist = ['ct1', 'ct2', 'ct1/ct2']
# average, bin, and plot scans 1-3
scans = ev.scans([1, 2, 3], xgrid=np.r_[0:10:0.1]).plot()
# the evaluated data as numpy arrays and as xarray.Dataset
scans['ct1/ct2'], scans['ct1/ct2_err'], scans['motor1']
scans.to_xarray()
# evaluate and fit a temperature series of scans
seq = ev.sequence([([1, 2, 3], 10), ([4, 5], 20)], label_format='{:d} K')
seq.fit(model, parameters).plot()
seq.fit_result  # table of all fit parameters with errors
```

Users of version 1.x should read the
[migration guide](https://pyevaldata.readthedocs.io/en/latest/migration.html).

Please follow the [user guide](https://pyevaldata.readthedocs.io/en/latest/user_guide.html)
and [examples](https://pyevaldata.readthedocs.io/en/latest/examples.html) for
your first steps with `pyEvalData`.

## Features

- reading of several pre-defined raw data formats
  * [spec](https://certif.com/content/spec/)
  * [Sardana](https://sardana-controls.org/) [NeXus](https://www.nexusformat.org/)
  * [hdf5](https://www.hdfgroup.org/solutions/hdf5/) files of the PAL-XFEL
- optional caching of the raw data in a compressed NeXus file
- easy implementation of new raw-data formats using an `interface class`
- raw data as [xarray](https://docs.xarray.dev) `Dataset` for easy selection,
  plotting, and export
- evaluation of single scans, lists of scans, and scan sequences, including:
  * data manipulation via algebraic expressions
  * data filters
  * averaging and binning onto a grid
  * error calculation and propagation, Poisson statistics
  * plotting and fitting via [lmfit](https://lmfit.github.io/lmfit-py/)
- results as `Result` containers with conversion to xarray `Dataset`

## Installation

You can either install directly from
[pypi.org](https://www.pypi.org/project/pyEvalData) using the command

    $ pip install pyEvalData

or if you want to work on the latest develop release you can clone 
`pyEvalData` from the main git repository:

    $ git clone https://github.com/dschick/pyEvalData.git pyEvalData

To work in editable mode (source is only linked 
but not copied to the python site-packages), just do:

    $ pip install -e ./pyEvalData

Or to do a normal install with

    $ pip install ./pyEvalData

Optionally, you can also let pip install directly from the repository: 

    $ pip install git+https://github.com/dschick/pyEvalData.git

To build the documentation, install the optional dependencies:

    $ pip install pyEvalData[docs]

For development, we use [uv](https://docs.astral.sh/uv/). The test and lint
dependencies are installed and the tests are run by

    $ uv sync --group test --group lint
    $ uv run pytest

## Contribute & Support

If you are having issues please let us know via the
[issue tracker](https://github.com/dschick/pyEvalData/issues).

You can contribute to the project via pull-requests following the
[GitHub flow concept](https://docs.github.com/en/get-started/quickstart/github-flow).

## License

The project is licensed under the MIT license.

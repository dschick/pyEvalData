#!/usr/bin/env python
# -*- coding: utf-8 -*-

# The MIT License (MIT)
# Copyright (c) 2015-2026 Daniel Schick
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND,
# EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF
# MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT.
# IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM,
# DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR
# OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE
# OR OTHER DEALINGS IN THE SOFTWARE.


"""Results of the evaluation with their coordinates and metadata."""

__all__ = ['Result', 'FitResult']

__docformat__ = 'restructuredtext'

import numpy as np
import xarray as xr
from tabulate import tabulate

from .helpers import format_value_error, repr_html, repr_text, short_repr


class Result:
    """Result

    Dict-like container of the results of an evaluation, which are accessed
    by their name, either as item ``result['abs_mag']`` or, for names which
    are identifiers, as attribute ``result.abs_mag``. The data are plain
    numpy arrays.

    The coordinates of the data, e.g. the ``delay``, are accessed in the
    same way, while :attr:`data` and :attr:`coords` hold the data entries and
    the coordinates separately and :meth:`keys`, :meth:`values`, and
    :meth:`items` only refer to the data. The names of the dimensions of
    each entry are given by :meth:`dims`.

    A result cannot be unpacked as a tuple, since the order of its entries
    is not part of its meaning. The metadata are stored in :attr:`attrs`.
    Internally, the result is stored as ``xarray.Dataset``, which is
    returned by :meth:`to_xarray` for further processing, plotting, and
    export.

    Args:
        title (str, optional): title of the result.
        attrs (dict, optional): metadata of the result.
        dataset (xarray.Dataset, optional): initial data and coordinates.

    Attributes:
        attrs (dict): metadata of the result.

    """

    def __init__(self, title='', attrs=None, dataset=None):
        self._ds = xr.Dataset() if dataset is None else dataset.copy(deep=True)
        self._ds.attrs = {'title': title}
        if dataset is not None:
            self._ds.attrs.update(dataset.attrs)
            if title:
                self._ds.attrs['title'] = title
        if attrs is not None:
            self._ds.attrs.update(attrs)

    @classmethod
    def from_xarray(cls, dataset, **kwargs):
        """from_xarray

        Create a result from a ``xarray.Dataset``, whose data variables become
        the data entries and whose coordinates the coordinates of the result.

        Args:
            dataset (xarray.Dataset): data and coordinates.
            **kwargs: further arguments of the class.

        Returns:
            result (Result): result of the dataset.

        """
        result = cls.__new__(cls)
        Result.__init__(result, dataset=dataset)
        result._init_from_xarray(**kwargs)
        return result

    def _init_from_xarray(self, **kwargs):
        """hook for subclasses to initialize further attributes"""

    def add(self, name, value, dims=()):
        """add

        Add a data entry to the result.

        Args:
            name (str): name of the entry.
            value (ndarray): data.
            dims (tuple[str], optional): names of the dimensions of the data,
                which refer to coordinates of the same name, if present.

        """
        if name in self._ds.coords:
            raise KeyError('{:s} is already a coordinate!'.format(name))
        self._ds[name] = (tuple(dims), np.asarray(value))

    def add_coord(self, name, value, dims=None):
        """add_coord

        Add a coordinate to the result.

        Args:
            name (str): name of the coordinate.
            value (ndarray): coordinate.
            dims (tuple[str], optional): names of the dimensions of the
                coordinate. Defaults to ``(name,)`` for a 1D coordinate.

        """
        if name in self._ds.data_vars:
            raise KeyError('{:s} is already a data entry!'.format(name))
        value = np.asarray(value)
        if dims is None:
            dims = (name,) if value.ndim == 1 else ()
        self._ds = self._ds.assign_coords({name: (tuple(dims), value)})

    def select(self, *names):
        """select

        New result with the given data entries, all coordinates, and a copy
        of the metadata.

        Args:
            *names (str): names of the data entries.

        Returns:
            result (Result): result with the selected entries.

        """
        return Result(dataset=self._ds[list(names)])

    @property
    def attrs(self):
        """dict: metadata of the result."""
        return self._ds.attrs

    @property
    def title(self):
        """str: title of the result."""
        return self._ds.attrs.get('title', '')

    @property
    def data(self):
        """dict[str, ndarray]: data entries of the result."""
        return {name: var.values for name, var in self._ds.data_vars.items()}

    @property
    def coords(self):
        """dict[str, ndarray]: coordinates of the result."""
        return {name: var.values for name, var in self._ds.coords.items()}

    def keys(self):
        """keys

        Names of the data entries without the coordinates.

        Returns:
            names (list[str]): names of the data entries.

        """
        return list(self._ds.data_vars)

    def values(self):
        """values

        Arrays of the data entries.

        Returns:
            values (list[ndarray]): data entries.

        """
        return [var.values for var in self._ds.data_vars.values()]

    def items(self):
        """items

        Names and arrays of the data entries.

        Returns:
            items (list[tuple[str, ndarray]]): names and data entries.

        """
        return [(name, var.values) for name, var in self._ds.data_vars.items()]

    def get(self, name, default=None):
        """get

        Data entry or coordinate of the given name, or the default, as for a
        dict.

        Args:
            name (str): name of the entry or coordinate.
            default (optional): returned if the name is not in the result.
                Defaults to None.

        Returns:
            value (ndarray): entry or coordinate, or the default.

        """
        return self[name] if name in self else default

    def dims(self, name):
        """dims

        Names of the dimensions of an entry or coordinate.

        Args:
            name (str): name of the entry or coordinate.

        Returns:
            dims (tuple[str]): names of the dimensions.

        """
        return self._variable(name).dims

    def to_xarray(self):
        """to_xarray

        Return the result as ``xarray.Dataset``, e.g. for plotting, selection,
        or export via ``to_netcdf()`` or ``to_dataframe()``.

        Returns:
            dataset (xarray.Dataset): deep copy of the result.

        """
        return self._ds.copy(deep=True)

    def _variable(self, name):
        try:
            return self._ds.variables[name]
        except KeyError:
            raise KeyError('{:s} is not part of the result, which holds {:s}'.format(
                str(name), str(self._names()))) from None

    def _names(self):
        return list(self._ds.data_vars) + list(self._ds.coords)

    def __getitem__(self, name):
        return self._variable(name).values

    def __getattr__(self, name):
        # only called if the attribute is not found the usual way
        if name.startswith('_'):
            raise AttributeError(name)
        try:
            return self[name]
        except KeyError as error:
            raise AttributeError(error.args[0]) from None

    def __contains__(self, name):
        return name in self._ds.variables

    def __len__(self):
        return len(self._ds.data_vars)

    def __iter__(self):
        raise TypeError('a Result cannot be iterated or unpacked, access its entries by '
                        'name, e.g. result[\'{:s}\'], of {:s}'.format(
                            next(iter(self._ds.data_vars), 'name'), str(self._names())))

    def __dir__(self):
        names = [name for name in self._names() if str(name).isidentifier()]
        return list(super().__dir__()) + names

    def _info(self):
        """rows of the metadata shown in the representation"""
        return [[key, short_repr(value)] for key, value in self.attrs.items() if key != 'title']

    def _entry_rows(self):
        rows = []
        for kind, variables in [('coord', self._ds.coords), ('data', self._ds.data_vars)]:
            for name, var in variables.items():
                rows.append([name, kind, ', '.join(var.dims), str(var.shape), str(var.dtype)])
        return rows

    def _repr_parts(self):
        """tables of the representation as (caption, rows, headers)"""
        return [(None, self._info(), None),
                (None, self._entry_rows(), ['name', 'type', 'dims', 'shape', 'dtype'])]

    def _repr_header(self):
        return '{:s}: {:s}'.format(type(self).__name__, self.title)

    def __repr__(self):
        return repr_text(self._repr_header(), self._repr_parts())

    def _repr_html_(self):
        return repr_html(self._repr_header(), self._repr_parts())


class FitResult(Result):
    """FitResult

    :class:`Result` of fits along the dimension ``counter`` and possibly
    further dimensions, such as ``sequence``. It holds the best values
    ``<parameter>`` and errors ``<parameter>_err`` of all fit parameters, the
    statistics ``chisqr`` and ``redchi``, the center of mass ``com``, ``sum``,
    and ``integral`` of the fitted data, as well as the
    ``lmfit.model.ModelResult`` objects as ``fit``.

    Its representation is a table of all fit parameters with errors.

    Args:
        title (str, optional): title of the result.
        attrs (dict, optional): metadata of the result.
        dataset (xarray.Dataset, optional): initial data and coordinates.

    """

    @property
    def param_names(self):
        """list[str]: names of the fit parameters of all fits."""
        names = []
        if 'fit' not in self._ds:
            return names
        for fit in np.ravel(self._ds['fit'].values):
            if fit is not None:
                names.extend(name for name in fit.params if name not in names)
        return names

    @property
    def model_names(self):
        """list[str]: names of all fit models."""
        names = []
        if 'fit' not in self._ds:
            return names
        for fit in np.ravel(self._ds['fit'].values):
            if fit is not None and fit.model.name not in names:
                names.append(fit.model.name)
        return names

    def _index(self):
        """names and labels of the rows of the parameter table"""
        dims = self._ds['fit'].dims
        names, labels = [], []
        for dim in dims:
            if dim == 'sequence' and 'label' in self._ds.coords:
                names.append('label')
                labels.append(self._ds['label'].values)
            elif dim in self._ds.coords:
                names.append(dim)
                labels.append(self._ds[dim].values)
            else:
                names.append(dim)
                labels.append(np.arange(self._ds.sizes[dim]))
        return dims, names, labels

    def table(self):
        """table

        Table of the best values and errors of all fit parameters and the
        reduced chi-square.

        Returns:
            (tuple):
            - *rows (list[list[str]])* - one row per fit.
            - *headers (list[str])* - names of the columns.
            - *fits (list[lmfit.model.ModelResult])* - fit of each row.

        """
        if 'fit' not in self._ds:
            return [], [], []
        dims, names, labels = self._index()
        pnames = self.param_names
        rows, fits = [], []
        for idx in np.ndindex(*self._ds['fit'].shape):
            sel = dict(zip(dims, idx))
            row = [str(label[i]) for label, i in zip(labels, idx)]
            for pname in pnames:
                value = self._ds[pname].isel(sel).item() if pname in self._ds else np.nan
                error = (self._ds[pname + '_err'].isel(sel).item()
                         if pname + '_err' in self._ds else np.nan)
                row.append(format_value_error(value, error))
            if 'redchi' in self._ds:
                row.append('{:.4g}'.format(self._ds['redchi'].isel(sel).item()))
            rows.append(row)
            fits.append(self._ds['fit'].isel(sel).item())
        headers = names + pnames + (['redchi'] if 'redchi' in self._ds else [])
        return rows, headers, fits

    def print_report(self, full=False):
        """print_report

        Print the fit parameters of all fits as table.

        Args:
            full (bool, optional): print also the full ``lmfit`` reports
                including correlations. Defaults to False.

        """
        rows, headers, fits = self.table()
        if full:
            for row, fit in zip(rows, fits):
                print(tabulate([row], headers=headers, tablefmt='fancy_grid',
                               disable_numparse=True))
                print(fit.fit_report())
        else:
            print(tabulate(rows, headers=headers, tablefmt='fancy_grid', disable_numparse=True))

    def _info(self):
        info = super()._info()
        if len(self.model_names) > 0:
            info.append(['model', ', '.join(self.model_names)])
        stats = [name for name in ['chisqr', 'redchi', 'com', 'sum', 'integral', 'fit']
                 if name in self._ds]
        info.append(['entries', ', '.join(['<parameter>', '<parameter>_err'] + stats)])
        return info

    def _repr_parts(self):
        rows, headers, _ = self.table()
        return [(None, self._info(), None), (None, rows, headers)]

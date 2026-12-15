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

__all__ = ['Result']

__docformat__ = 'restructuredtext'

import numpy as np
import xarray as xr
from tabulate import tabulate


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
        """Names of the data entries without the coordinates."""
        return list(self._ds.data_vars)

    def values(self):
        """Arrays of the data entries."""
        return [var.values for var in self._ds.data_vars.values()]

    def items(self):
        """Names and arrays of the data entries."""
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

    def _rows(self):
        rows = []
        for kind, variables in [('coord', self._ds.coords), ('data', self._ds.data_vars)]:
            for name, var in variables.items():
                rows.append([name, kind, ', '.join(var.dims), str(var.shape), str(var.dtype)])
        return rows

    def _table_representation(self, style):
        header = '{:s}: {:s}'.format(type(self).__name__, self.title)
        table = tabulate(self._rows(), headers=['name', 'type', 'dims', 'shape', 'dtype'],
                         tablefmt=style)
        return header, table

    def __repr__(self):
        header, table = self._table_representation('simple')
        return header + '\n' + table

    def _repr_html_(self):
        header, table = self._table_representation('html')
        return '<b>{:s}</b>\n{:s}'.format(header, table)

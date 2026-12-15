#!/usr/bin/env python
# -*- coding: utf-8 -*-

# The MIT License (MIT)
# Copyright (c) 2015-2021 Daniel Schick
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

import logging

import numpy as np
import xarray as xr

from .. import config
from ..helpers import data_to_dataset, repr_html, repr_text, short_repr

__all__ = ['Scan']

__docformat__ = 'restructuredtext'


class Scan:
    """Scan

    Representation of a scan which holds the relevant data and meta information.

    The data is stored as ``xarray.Dataset`` with the dimension ``point`` for
    the points of the scan. Raw data given as structured ``numpy`` array or
    ``dict`` of arrays is converted automatically.

    Args:
        number (uint): number of the scan.

    Keyword Args:
        cmd (str): scan command.
        user (str): scan user.
        date (str): scan date.
        time (str): scan time.
        int_time (float): integration time.
        init_mopo (dict(float)): initial motor position.
        header (str): full scan header.

    Attributes:
        log (logging.logger): logger instance from logging.
        number (uint): number of the scan.
        meta (dict): meta data dictionary.
        data (xarray.Dataset): scan data.

    """

    def __init__(self, number, **kwargs):
        self.log = logging.getLogger(__name__)
        self.log.setLevel(config.LOG_LEVEL)
        self.log.debug('Creating scan #{:d}'.format(number))
        self.number = np.uint64(number)
        self._data = None
        self.meta = {}
        self.meta['number'] = self.number
        self.meta['cmd'] = kwargs.get('cmd', '')
        self.meta['user'] = kwargs.get('user', '')
        self.meta['date'] = kwargs.get('date', '')
        self.meta['time'] = kwargs.get('time', '')
        self.meta['int_time'] = kwargs.get('int_time', '')
        self.meta['init_mopo'] = kwargs.get('init_mopo', {})
        self.meta['header'] = kwargs.get('header', '')

    def __getattr__(self, attr):
        """__getattr__

        Allows to access the data and meta(init_mopo) keys as scan attributes.

        Returns:
            attr (ndarray[float]|float|str): data/meta values.

        """
        if attr.startswith('__') or attr in ('_data', 'meta'):
            raise AttributeError(attr)
        # check data
        data = self.__dict__.get('_data')
        if data is not None and attr in data.variables:
            return data[attr].values

        meta = self.__dict__.get('meta', {})
        # check meta dict
        if attr in meta:
            return meta[attr]
        # check meta init_mopo dict
        if attr in meta.get('init_mopo', {}):
            return meta['init_mopo'][attr]
        raise AttributeError('\'{:s}\' has no attribute \'{:s}\''.format(__name__, attr))

    def _repr_parts(self):
        info = []
        for key in ['cmd', 'user', 'date', 'time', 'int_time']:
            value = self.meta.get(key, '')
            if value is not None and str(value) != '':
                info.append([key, short_repr(value)])
        if self._data is None:
            info.append(['data', 'not loaded'])
        else:
            info.append(['points', str(self._data.sizes.get('point', 0))])
            for name, names in [('scalar data', self.scalar_data_names),
                                ('1d data', self.oned_data_names),
                                ('2d data', self.twod_data_names)]:
                if len(names) > 0:
                    info.append([name, '{:d}: {:s}'.format(len(names), short_repr(names))])
        init_mopo = self.meta.get('init_mopo', {}) or {}
        if len(init_mopo) > 0:
            info.append(['init_mopo', '{:d}: {:s}'.format(len(init_mopo),
                                                          short_repr(init_mopo))])
        return [(None, info, None)]

    def _repr_header(self):
        return 'Scan #{:d}'.format(int(self.number))

    def __repr__(self):
        return repr_text(self._repr_header(), self._repr_parts())

    def _repr_html_(self):
        return repr_html(self._repr_header(), self._repr_parts())

    def _data_names(self, ndim):
        if self._data is None:
            return []
        return [name for name, var in self._data.data_vars.items()
                if 'point' in var.dims and var.ndim == ndim]

    @property
    def scalar_data_names(self):
        """list[str]: names of the scalar counters, i.e. one value per point."""
        return self._data_names(1)

    @property
    def oned_data_names(self):
        """list[str]: names of the 1d counters, e.g. spectra, per point."""
        return self._data_names(2)

    @property
    def twod_data_names(self):
        """list[str]: names of the 2d counters, e.g. images, per point."""
        return self._data_names(3)

    def get_scalar_data(self):
        """get_scalar_data

        Returns only scalar data from the data.

        Returns:
            data (xarray.Dataset): scalar data.

        """
        if len(self.scalar_data_names) == 0:
            return None
        return self.data[self.scalar_data_names]

    def get_oned_data(self):
        """get_oned_data

        Returns only 1d data from the data.

        Returns:
            data (xarray.Dataset): 1d data.

        """
        if len(self.oned_data_names) == 0:
            return None
        return self.data[self.oned_data_names]

    def get_twod_data(self):
        """get_twod_data

        Returns only 2d data from the data.

        Returns:
            data (xarray.Dataset): 2d data.

        """
        if len(self.twod_data_names) == 0:
            return None
        return self.data[self.twod_data_names]

    def get_dataset(self, add_init_mopo=True):
        """get_dataset

        Returns a copy of the scan data including the meta information
        as attributes and, optionally, the initial motor positions as scalar
        coordinates, if a motor is not already part of the data.

        Args:
            add_init_mopo (bool, optional): add initial motor positions as
                coordinates. Defaults to True.

        Returns:
            data (xarray.Dataset): scan data.

        """
        if self._data is None:
            return None
        ds = self._data.copy()
        for key, value in self.meta.items():
            if key == 'init_mopo':
                continue
            if isinstance(value, (list, tuple)):
                # e.g. the header lines
                value = '\n'.join(str(v) for v in value)
            ds.attrs[key] = value
        if add_init_mopo:
            coords = {name: value for name, value in self.meta['init_mopo'].items()
                      if name not in ds.variables and name not in ds.dims}
            ds = ds.assign_coords(coords)
        return ds

    def clear_data(self):
        """clear_data

        Clears the data to save memory.

        """
        self._data = None
        self.log.debug('Cleared data for scan #{:d}'.format(self.number))

    @property
    def data(self):
        """xarray.Dataset: scan data."""
        return self._data

    @data.setter
    def data(self, data):
        if data is None:
            self.log.info('Scan #{:d} contains no data!'.format(self.number))
            self._data = None
        elif isinstance(data, (xr.Dataset, np.ndarray, dict)):
            self._data = data_to_dataset(data)
        else:
            raise TypeError('Data must be a xarray.Dataset, numpy.recarray, or dict!')

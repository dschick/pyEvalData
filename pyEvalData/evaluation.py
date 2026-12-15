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


import collections
import logging

import lmfit as lf
import matplotlib.pyplot as plt
import numpy as np
import xarray as xr
from uncertainties import unumpy

from . import config
from .helpers import (bin_data, eval_expression, repr_html, repr_text, resolve_counter_name,
                      short_repr, traverse_counters)
from .result import FitResult, Result

__all__ = ['Evaluation', 'Scans', 'Sequence']

__docformat__ = 'restructuredtext'

_trapezoid = getattr(np, 'trapezoid', None) or getattr(np, 'trapz')

# label formats of the legacy ``sequence_type`` argument (< v2.0.0)
_SEQUENCE_TYPE_FORMATS = {
    'fluence': '{:.2f}  mJ/cm²',
    'delay': '{:.2f}  ps',
    'energy': '{:.2f}  eV',
    'theta': '{:.2f}  deg',
    'temperature': '{:.2f}  K',
    'position': '{:.2f}  mm',
    'voltage': '{:.2f}  V',
    'current': '{:.2f}  A',
    'text': '{}',
}

# plotting arguments of the legacy methods (< v2.0.0)
_LEGACY_PLOT_KWARGS = ('ylims', 'xlims', 'fig_size', 'title_text', 'grid_on', 'ytext', 'xtext')


def _abs_err(err):
    """Absolute error bar sizes for matplotlib (>= 3.7 rejects negative errors).

    Propagated errors of e.g. ratios of negative signals can be negative.
    """
    if err is None:
        return err
    try:
        return np.abs(np.asarray(err, dtype=float))
    except (TypeError, ValueError):
        return err


def _pop_legacy_plot_kwargs(kwargs, grid_on=True):
    """Remove the legacy plotting arguments from ``kwargs`` and return them."""
    opts = {'grid_on': grid_on}
    for key in _LEGACY_PLOT_KWARGS:
        if key in kwargs:
            opts[key] = kwargs.pop(key)
    return opts


def _apply_legacy_plot_kwargs(opts):
    """Apply the legacy plotting arguments to the current figure."""
    if len(opts.get('fig_size', [])) > 0:
        plt.gcf().set_size_inches(opts['fig_size'])
    if len(opts.get('xlims', [])) > 0:
        plt.xlim(opts['xlims'])
    if len(opts.get('ylims', [])) > 0:
        plt.ylim(opts['ylims'])
    if len(opts.get('xtext', '')) > 0:
        plt.xlabel(opts['xtext'])
    if len(opts.get('ytext', '')) > 0:
        plt.ylabel(opts['ytext'])
    if len(opts.get('title_text', '')) > 0:
        plt.title(opts['title_text'])
    if opts.get('grid_on', False):
        plt.grid(True)


def _select_counter(obj, counter):
    """Select the fit model or parameters for a counter.

    ``obj`` can be a single object or a ``dict`` with the counters as keys.
    """
    if isinstance(obj, (lf.Parameters, lf.Model)):
        return obj
    elif isinstance(obj, dict):
        try:
            return obj[counter]
        except KeyError:
            raise KeyError('No fit model or parameters given for counter '
                           '\'{:s}\'!'.format(counter)) from None
    elif isinstance(obj, (list, tuple)):
        raise TypeError('Lists of fit models or parameters are only supported by '
                        'Sequence.fit() with one element per element of the sequence. '
                        'Use a dict with the counters as keys for different counters.')
    return obj


def _select_element(obj, i, n):
    """Select the fit model or parameters for the i-th element of a sequence.

    A ``list``/``tuple`` provides one element per element of the sequence.
    """
    if isinstance(obj, (list, tuple)):
        if len(obj) != n:
            raise ValueError('Lists of fit models or parameters must provide one element '
                             'per element of the sequence ({:d} given, {:d} '
                             'expected)!'.format(len(obj), n))
        return obj[i]
    return obj


class Evaluation:
    """Evaluation

    Main class for evaluating data.
    The raw data is accessed via a ``Source`` object.
    The evaluation allows to bin data, calculate errors and propagate them.
    There is also an interface to ``lmfit`` for easy batch-fitting.

    The results of the evaluation are returned as ``Scans`` and ``Sequence``
    objects, which are :class:`~pyEvalData.result.Result` containers of the evaluated
    data and provide methods for fitting and plotting.

    Args:
        source (Source): raw data source.

    Attributes:
        log (logging.logger): logger instance from logging.
        clist (list[str]): list of counter names to evaluate.
        cdef (dict{str:str}): dict of predefined counter names and
            definitions.
        xcol (str): counter or motor for x-axis.
        t0 (float): approx. time zero for delay scans to determine the
            unpumped region of the data for normalization.
        custom_counters (list[str]): list of custom counters - default is []
        math_keys (list[str]): list of keywords which are evaluated as numpy
            functions.
        ignore_keys (list[str]): list of keywords which should not be
            evaluated.
        statistic_type (str): 'gauss' for normal averaging, 'poisson' for
            counting statistics.
        propagate_errors (bool): propagate errors for dependent counters.
        apply_data_filter (bool): apply the data filters.
        data_filters (list[str]): list of evaluatable statements to filter
            the points of the raw data, e.g. ``'delay > 0'``.

    """

    def __init__(self, source):
        self.log = logging.getLogger(__name__)
        self.log.setLevel(config.LOG_LEVEL)
        self.source = source
        self.clist = []
        self.cdef = {}
        self.xcol = ''
        self.t0 = 0
        self.custom_counters = []
        self.math_keys = ['mean', 'sum', 'diff', 'max', 'min', 'round', 'abs',
                          'sin', 'cos', 'tan', 'arcsin', 'arccos', 'arctan',
                          'pi', 'exp', 'log', 'log10', 'sqrt', 'sign']
        self.ignore_keys = []
        self.statistic_type = 'gauss'
        self.propagate_errors = True
        self.apply_data_filter = False
        self.data_filters = ['evaluatable statement']

    def _repr_parts(self):
        source = '{:s} \'{:s}\''.format(type(self.source).__name__, str(self.source.name))
        info = [['source', source],
                ['xcol', self.xcol],
                ['clist', short_repr(self.clist)],
                ['t0', short_repr(self.t0)],
                ['statistic_type', self.statistic_type],
                ['propagate_errors', str(self.propagate_errors)],
                ['apply_data_filter', str(self.apply_data_filter)],
                ['data_filters', short_repr(self.data_filters)]]
        if len(self.custom_counters) > 0:
            info.append(['custom_counters', short_repr(self.custom_counters)])
        if len(self.ignore_keys) > 0:
            info.append(['ignore_keys', short_repr(self.ignore_keys)])
        cdef = [[name, definition] for name, definition in self.cdef.items()]
        return [(None, info, None), ('counter definitions (cdef)', cdef, ['name', 'definition'])]

    def __repr__(self):
        return repr_text('Evaluation', self._repr_parts())

    def _repr_html_(self):
        return repr_html('Evaluation', self._repr_parts())

    @property
    def clist(self):
        """list[str]: counters to evaluate. A single string or the keys of a
        ``dict`` are converted to a list."""
        return self._clist

    @clist.setter
    def clist(self, clist):
        """clist

        In order to keep backwards compatibility and to catch some wrong user
        inputs, the given ``clist`` is converted to a ``list`` when a ``dict``
        or a single string is given.

        """
        if isinstance(clist, dict):
            clist = list(clist.keys())
        elif isinstance(clist, str):
            clist = [clist]
        else:
            clist = list(clist)
        self._clist = clist

    def get_clist(self):
        """get_clist

        Returns the list of counters, kept for backwards compatibility.

        Returns:
            clist (list[str]): list of counter names to evaluate.

        """
        return list(self.clist)

    def eval_expression(self, expression, data, uncertainties=False):
        """eval_expression

        Evaluate a counter expression with the ``math_keys`` and
        ``ignore_keys`` of this evaluation. Predefined counters in ``cdef``
        are resolved before.

        Args:
            expression (str): counter expression.
            data (Mapping): data providing the counters, e.g. a
                ``xarray.Dataset``.
            uncertainties (bool, optional): data contains uncertainties.
                Defaults to False.

        Returns:
            result (ndarray|xarray.DataArray|float): result of the expression.

        """
        expression, _ = resolve_counter_name(self.cdef, expression)
        return eval_expression(expression, data, self.math_keys, self.ignore_keys,
                               uncertainties=uncertainties)

    def add_custom_counters(self, source_data, scan_num, source_counters):
        """Add custom counters to the source data.
        This is a stub for child classes.

        Args:
            source_data (xarray.Dataset): data of the source scan.
            scan_num (int): scan number of the source scan.
            source_counters list(str): List of the source counters and custom
                counters from the clist and xcol.

        Returns:
            source_data (xarray.Dataset): Updated data of the source scan.

        """
        return source_data

    def filter_data(self, data):
        """filter_data

        Apply the data filters to the points of the scan data.

        Args:
            data (xarray.Dataset): input data.

        Returns:
            xarray.Dataset: filtered data.

        """
        mask = None
        for data_filter in self.data_filters:
            idx = np.asarray(self.eval_expression(data_filter, data), dtype=bool)
            mask = idx if mask is None else np.logical_and(mask, idx)
        if mask is None:
            return data
        return data.isel(point=mask)

    def get_scan_data(self, scan_num):
        """get_scan_data

        Get the data for a scan from the source and applying data filters if
        enabled.

        Args:
            scan_num (uint): scan number.

        Returns:
            xarray.Dataset: scan data.

        """
        data, _ = self.source.get_scan_data(scan_num)
        if self.apply_data_filter:
            data = self.filter_data(data)
        return data

    def get_scan_list_data(self, scan_list):
        """get_scan_list_data

        Return a list of data sets for a given list of scan numbers.

        Args:
            scan_list (list[uint]): list of scan numbers.

        Returns:
            (tuple):
            - *data_list (list[xarray.Dataset])* - list of scan data.
            - *meta_list (list[dict])* - list of scan meta information.

        """
        data_list, meta_list = self.source.get_scan_list_data(scan_list)
        if self.apply_data_filter:
            data_list = [self.filter_data(data) for data in data_list]
        return data_list, meta_list

    def _get_xcol_clist(self, xcol=None, clist=None):
        """Return the xcol and clist, falling back to the attributes."""
        xcol = self.xcol if xcol is None else xcol
        if clist is None:
            clist = list(self.clist)
        elif isinstance(clist, dict):
            clist = list(clist.keys())
        elif isinstance(clist, str):
            clist = [clist]
        if not xcol:
            raise ValueError('No xcol is defined. Do not know what to evaluate!')
        # the xcol is evaluated separately
        clist = [counter for counter in clist if counter != xcol]
        if len(clist) == 0:
            raise ValueError('No clist is defined. Do not know what to evaluate!')
        return xcol, clist

    def _eval_points(self, expression, data, length):
        """Evaluate a counter expression to one float per point."""
        values = np.asarray(eval_expression(expression, data, self.math_keys,
                                            self.ignore_keys), dtype=float)
        if values.ndim == 0:
            values = np.full(length, values)
        elif values.ndim > 1:
            raise ValueError('The counter \'{:s}\' has more than one value per point. '
                             'Reduce it to a scalar counter in advance.'.format(expression))
        return values

    def bin_scans(self, scan_list, xgrid=[], binning=True, xcol=None, clist=None):
        """bin_scans

        Average and bin the counters of the clist for a list of scans onto an
        optional xgrid. If no xgrid is given, the x-axis data of the first scan
        in the list is used instead.

        The edges of the bins are fixed by the grid, see
        :func:`~pyEvalData.helpers.edges4grid`, and empty bins are removed.
        The x-values are the mean x-values of the data in each bin and the
        according grid points are returned as coordinate ``<xcol>_grid``,
        which is also the dimension of the data.

        The counters of all scans are concatenated before binning. If errors
        are propagated or Poisson statistics are applied, the binning is done
        for the source counters and the counters of the clist are calculated
        afterwards by propagating the errors with the ``uncertainties`` package.
        Otherwise, the counters of the clist are evaluated for every scan and
        binned afterwards.

        Args:
            scan_list (list[int]): list of scan numbers.
            xgrid (ndarray, optional): grid to bin the data to - default is
                empty so use the x-axis of the first scan.
            binning (bool, optional): enable binning of data - default is True
            xcol (str, optional): counter for the x-axis. Defaults to
                ``self.xcol``.
            clist (list[str], optional): counters to evaluate. Defaults to
                ``self.clist``.

        Returns:
            xarray.Dataset: averages, standard deviations (``<counter>_std``),
            and errors (``<counter>_err``) of all counters and the ``xcol``
            along the dimension ``<xcol>_grid``.

        """
        xcol, clist = self._get_xcol_clist(xcol, clist)
        poisson = self.statistic_type == 'poisson'
        propagate = poisson or self.propagate_errors
        bin_stat = 'sum' if poisson else 'mean'
        all_counters = clist + [xcol]

        data_list, _ = self.get_scan_list_data(scan_list)

        concat_data = collections.defaultdict(list)
        for i, (source_data, scan_num) in enumerate(zip(data_list, scan_list)):
            if source_data is None:
                raise ValueError('Scan #{:d} contains no data!'.format(scan_num))
            if i == 0:
                # the source counters present in the data plus custom counters
                source_cols = list(set(list(source_data.variables) + self.custom_counters))
                # resolve all counters and retrieve the necessary source counters
                resolved_counters, source_counters = traverse_counters(
                    all_counters, self.cdef, source_cols)
                if propagate:
                    # bin only the source counters and the xcol
                    col_names = source_counters + [xcol]
                    col_strings = source_counters + [resolved_counters[-1]]
                else:
                    # evaluate all counters for each scan
                    col_names = all_counters
                    col_strings = resolved_counters

            # add custom counters if defined
            source_data = self.add_custom_counters(source_data, scan_num, source_counters)
            length = source_data.sizes.get('point', 1)
            evaluated = {}
            for col_name, col_string in zip(col_names, col_strings):
                if col_name not in evaluated:
                    evaluated[col_name] = self._eval_points(col_string, source_data, length)
            for col_name, values in evaluated.items():
                concat_data[col_name].append(values)
            if i == 0 and len(xgrid) == 0:
                # if no xgrid is given we use the x-data of the first scan instead
                xgrid = evaluated[xcol]

        concat_data = {key: np.concatenate(values) for key, values in concat_data.items()}
        x_data = concat_data[xcol]

        avg_data, std_data, err_data = {}, {}, {}
        if binning:
            # the mean x-values in the bins and the grid points of non-empty bins
            avg_data[xcol], x_grid, err_data[xcol], _, std_data[xcol], _, _, _, _ = bin_data(
                x_data, x_data, xgrid)
            if propagate:
                # propagate errors using the uncertainties package
                unc_data_err = {}
                unc_data_std = {}
                for col in source_counters:
                    y, _, yerr, _, ystd, _, _, _, _ = bin_data(
                        concat_data[col], x_data, xgrid, statistic=bin_stat)
                    # the uncertainty package cannot handle masked arrays
                    unc_data_std[col] = unumpy.uarray(np.array(y), np.array(ystd))
                    unc_data_err[col] = unumpy.uarray(np.array(y), np.array(yerr))

                for col_name, col_string in zip(clist, resolved_counters[:-1]):
                    res_err = self._eval_uncertainties(col_string, unc_data_err,
                                                       len(x_grid))
                    res_std = self._eval_uncertainties(col_string, unc_data_std,
                                                       len(x_grid))
                    avg_data[col_name] = unumpy.nominal_values(res_err)
                    err_data[col_name] = unumpy.std_devs(res_err)
                    std_data[col_name] = unumpy.std_devs(res_std)
            else:
                # no error propagation but averaging of individual scans
                for col in clist:
                    avg_data[col], _, err_data[col], _, std_data[col], _, _, _, _ = bin_data(
                        concat_data[col], x_data, xgrid, statistic=bin_stat)
        else:
            # no binning
            avg_data[xcol] = x_data
            x_grid = x_data
            for col_name, col_string in zip(clist, resolved_counters[:-1]):
                if propagate:
                    avg_data[col_name] = self._eval_points(col_string, concat_data, len(x_data))
                else:
                    avg_data[col_name] = concat_data[col_name]
            for col_name in all_counters:
                err_data[col_name] = np.zeros_like(x_data)
                std_data[col_name] = np.zeros_like(x_data)

        grid = xcol + '_grid'
        coords = {
            grid: (grid, x_grid),
            xcol: (grid, avg_data[xcol]),
            xcol + '_std': (grid, std_data[xcol]),
            xcol + '_err': (grid, err_data[xcol]),
        }
        data_vars = {}
        for col_name in clist:
            data_vars[col_name] = (grid, avg_data[col_name])
            data_vars[col_name + '_std'] = (grid, std_data[col_name])
            data_vars[col_name + '_err'] = (grid, err_data[col_name])

        title = self.source.name + ' #{0:04d}'.format(scan_list[0])
        attrs = {'title': title, 'xcol': xcol, 'counters': clist,
                 'scan_list': np.asarray(scan_list), 'statistic_type': self.statistic_type,
                 'propagate_errors': int(self.propagate_errors)}
        return xr.Dataset(data_vars, coords=coords, attrs=attrs)

    def _eval_uncertainties(self, expression, data, length):
        """Evaluate a counter expression with uncertainties."""
        res = eval_expression(expression, data, self.math_keys, self.ignore_keys,
                              uncertainties=True)
        if np.ndim(res) == 0:
            res = np.full(length, res, dtype=object)
        return res

    def avg_N_bin_scans(self, scan_list, xgrid=np.array([]), binning=True):
        """avg_N_bin_scans

        Legacy method (< v2.0.0) of ``bin_scans``, which returns the averages,
        standard deviations, and errors as ``numpy.recarray``.

        Args:
            scan_list (list[int]): list of scan numbers.
            xgrid (ndarray, optional): grid to bin the data to - default is
                empty so use the x-axis of the first scan.
            binning (bool, optional): enable binning of data - default is True

        Returns:
            (tuple):
            - *avg_data (ndarray)* - averaged data for the scan list.
            - *std_data (ndarray)* - standard deviation of the data for the scan list.
            - *err_data (ndarray)* - error of the data for the scan list.
            - *name (str)* - name of the data set.

        """
        ds = self.bin_scans(scan_list, xgrid=xgrid, binning=binning)
        xcol = ds.attrs['xcol']
        counters = ds.attrs['counters'] + [xcol]
        results = []
        for suffix in ['', '_std', '_err']:
            arrays = [ds[counter + suffix].values for counter in counters]
            results.append(np.rec.fromarrays(arrays, names=counters))
        return results[0], results[1], results[2], ds.attrs['title']

    def scans(self, scan_list, xgrid=[], yerr='std', xerr='std', norm2one=False, binning=True,
              xcol=None, clist=None):
        """scans

        Evaluate a list of scans and return a ``Scans`` object for further
        plotting and fitting. The data of all scans are averaged and binned
        onto the ``xgrid``.

        Args:
            scan_list (list[int]): list of scan numbers.
            xgrid (ndarray, optional): grid to bin the data to - default is
                empty so use the x-axis of the first scan.
            yerr (str, optional): type of the errors in y: [err, std, none].
                Defaults to 'std'.
            xerr (str, optional): type of the errors in x: [err, std, none].
                Defaults to 'std'.
            norm2one (bool, optional): normalize transient data to 1 for
                ``xcol <= t0``. Defaults to False.
            binning (bool, optional): enable binning of data. Defaults to True.
            xcol (str, optional): counter for the x-axis. Defaults to
                ``self.xcol``.
            clist (list[str], optional): counters to evaluate. Defaults to
                ``self.clist``.

        Returns:
            Scans: evaluated data for plotting and fitting.

        """
        binned = self.bin_scans(scan_list, xgrid=xgrid, binning=binning, xcol=xcol,
                                clist=clist)
        xcol = binned.attrs['xcol']
        grid = xcol + '_grid'
        counters = binned.attrs['counters']
        x_data = binned[xcol].values

        coords = {grid: (grid, binned[grid].values), xcol: (grid, x_data)}
        if xerr in ['std', 'err']:
            coords[xcol + '_err'] = (grid, binned[xcol + '_' + xerr].values)

        data_vars = {}
        for counter in counters:
            y = binned[counter].values
            err = binned[counter + '_' + yerr].values if yerr in ['std', 'err'] else None
            if norm2one:
                # normalize the y-data to 1 for x <= t0, e.g. for delay scans
                norm = np.mean(y[x_data <= self.t0])
                y = y / norm
                if err is not None:
                    err = err / norm
            data_vars[counter] = (grid, y)
            if err is not None:
                data_vars[counter + '_err'] = (grid, err)

        attrs = dict(binned.attrs, yerr=yerr, xerr=xerr, norm2one=int(norm2one))
        return Scans(xr.Dataset(data_vars, coords=coords, attrs=attrs))

    def sequence(self, scan_sequence, xgrid=[], yerr='std', xerr='std', norm2one=False,
                 binning=True, label_format='', xcol=None, clist=None, **kwargs):
        """sequence

        Evaluate a sequence of scan lists, e.g. for different external
        parameters such as temperature, and return a ``Sequence`` object for
        further plotting and fitting.

        Args:
            scan_sequence (list[
                list/tuple[list[int],
                int/str]]): sequence of scan lists and parameters.
            xgrid (ndarray, optional): grid to bin the data to - default is
                empty so use the x-axis of the first scan of the sequence for
                all elements.
            yerr (str, optional): type of the errors in y: [err, std, none].
                Defaults to 'std'.
            xerr (str, optional): type of the errors in x: [err, std, none].
                Defaults to 'std'.
            norm2one (bool, optional): normalize transient data to 1 for
                ``xcol <= t0``. Defaults to False.
            binning (bool, optional): enable binning of data. Defaults to True.
            label_format (str, optional): format string to generate labels from
                parameters, e.g. ``'{:.0f} K'``. Defaults to empty string.
            xcol (str, optional): counter for the x-axis. Defaults to
                ``self.xcol``.
            clist (list[str], optional): counters to evaluate. Defaults to
                ``self.clist``.

        Keyword Args:
            sequence_type (str): legacy (< v2.0.0) type of the sequence to
                generate the labels, if no ``label_format`` is given.
            label_texts (list[str]): explicit labels for each element.

        Returns:
            Sequence: evaluated data for plotting and fitting.

        """
        sequence_type = kwargs.pop('sequence_type', '')
        label_texts = kwargs.pop('label_texts', None)
        if len(kwargs) > 0:
            raise TypeError('Unexpected keyword arguments: {:s}'.format(str(list(kwargs))))

        if binning and len(xgrid) == 0:
            # the first scan of the sequence defines the grid of all elements
            xgrid = self.scans([scan_sequence[0][0][0]], binning=False, xcol=xcol,
                               clist=clist).x2plot

        scans_list = []
        parameters = []
        for scan_list, parameter in scan_sequence:
            scans_list.append(self.scans(scan_list, xgrid=xgrid, yerr=yerr, xerr=xerr,
                                         norm2one=norm2one, binning=binning, xcol=xcol,
                                         clist=clist))
            parameters.append(parameter)

        if label_texts is None and len(label_format) == 0 and len(sequence_type) > 0:
            label_texts = _legacy_label_texts(scan_sequence, sequence_type)

        return Sequence(parameters, scans_list, label_format=label_format,
                        label_texts=label_texts)

    # legacy methods (< v2.0.0)

    def eval_scans(self, scan_list, xgrid=[], yerr='std', xerr='std', norm2one=False,
                   binning=True):
        """eval_scans

        Legacy method (< v2.0.0) to evaluate a list of scans.
        Use ``scans()`` instead.

        Args:
            scan_list (list[int]): list of scan numbers.
            xgrid (ndarray, optional): grid to bin the data to - default is
                empty so use the x-axis of the first scan of the sequence.
            yerr (str, optional): type of the errors in y: [err, std, none]
                default is 'std'.
            xerr (str, optional): type of the errors in x: [err, std, none]
                default is 'std'.
            norm2one (bool, optional): normalize transient data to 1 for
                ``xcol <= t0``. Defaults to False.
            binning (bool, optional): enable binning of data - default is True

        Returns:
            (tuple):
            - *y2plot (OrderedDict)* - evaluated y-data.
            - *x2plot (ndarray)* -evaluated x-data.
            - *yerr2plot (OrderedDict)* - evaluated y-error.
            - *xerr2plot (ndarray)* - evaluated x-error.
            - *name (str)* - name of the data set.

        """
        scans = self.scans(scan_list, xgrid=xgrid, yerr=yerr, xerr=xerr, norm2one=norm2one,
                           binning=binning)
        return scans.y2plot, scans.x2plot, scans.yerr2plot, scans.xerr2plot, scans.name

    def eval_scan_sequence(self, scan_sequence, xgrid=[], yerr='std', xerr='std', norm2one=False,
                           binning=True):
        """eval_scan_sequence

        Legacy method (< v2.0.0) to evaluate a scan sequence.
        Use ``sequence()`` instead.

        Args:
            scan_sequence (list[
                list/tuple[list[int],
                int/str]]): sequence of scan lists and parameters.
            xgrid (ndarray, optional): grid to bin the data to - default is
                empty so use the x-axis of the first scan of the sequence.
            yerr (str, optional): type of the errors in y: [err, std, none]
                default is 'std'.
            xerr (str, optional): type of the errors in x: [err, std, none]
                default is 'std'.
            norm2one (bool, optional): normalize transient data to 1 for
                ``xcol <= t0``. Defaults to False.
            binning (bool, optional): enable binning of data - default is True

        Returns:
            (tuple):
            - *sequence_data (OrderedDict)* - dictionary of the averaged scan data.
            - *parameters (list[str, float])* - parameters of the sequence.
            - *names (list[str])* - list of names of each data set.

        """
        sequence = self.sequence(scan_sequence, xgrid=xgrid, yerr=yerr, xerr=xerr,
                                 norm2one=norm2one, binning=binning)
        return sequence.legacy_data, sequence.parameters, sequence.names

    def plot_scans(self, scan_list, xgrid=[], yerr='std', xerr='std', norm2one=False,
                   binning=True, label_text='', fmt='-o', plot_separate=False, skip_plot=False,
                   **kwargs):
        """plot_scans

        Legacy method (< v2.0.0) to plot a list of scans.
        Use ``scans().plot()`` instead.

        Args:
            scan_list (list[int]): list of scan numbers.
            xgrid (ndarray, optional): grid to bin the data to - default is
                empty so use the x-axis of the first scan.
            yerr (str, optional): type of the errors in y: [err, std, none]
                default is 'std'.
            xerr (str, optional): type of the errors in x: [err, std, none]
                default is 'std'.
            norm2one (bool, optional): normalize transient data to 1 for
                ``xcol <= t0``. Defaults to False.
            binning (bool, optional): enable binning of data - default is True
            label_text (str, optional): Label of the plot - default is none.
            fmt (str, optional): format string of the plot - defaults to '-o'.
            plot_separate (bool, optional): use separate subplots for different
                counters. Defaults to False.
            skip_plot (bool, optional): skip plotting. Defaults to False.

        Keyword Args:
            ylims, xlims, fig_size, title_text, grid_on, ytext, xtext: legacy
                plotting arguments. Other keyword arguments are passed to
                matplotlib.

        Returns:
            (tuple):
            - *y2plot (OrderedDict)* - y-data which was plotted.
            - *x2plot (ndarray)* - x-data which was plotted.
            - *yerr2plot (OrderedDict)* - y-error which was plotted.
            - *xerr2plot (ndarray)* - x-error which was plotted.
            - *name (str)* - Name of the data set.

        """
        legacy_opts = _pop_legacy_plot_kwargs(kwargs)
        scans = self.scans(scan_list, xgrid=xgrid, yerr=yerr, xerr=xerr, norm2one=norm2one,
                           binning=binning)
        if not skip_plot:
            scans.plot(label_text=label_text, fmt=fmt, plot_separate=plot_separate, **kwargs)
            _apply_legacy_plot_kwargs(legacy_opts)

        return scans.y2plot, scans.x2plot, scans.yerr2plot, scans.xerr2plot, scans.name

    def plot_scan_sequence(self, scan_sequence, xgrid=[], yerr='std', xerr='std',
                           norm2one=False, binning=True, label_format='', fmt='-o',
                           plot_separate=False, show_single=False, skip_plot=False,
                           sequence_type='', label_text='', **kwargs):
        """plot_scan_sequence

        Legacy method (< v2.0.0) to plot a scan sequence.
        Use ``sequence().plot()`` instead.

        Args:
            scan_sequence (list[
                list/tuple[list[int],
                int/str]]): sequence of scan lists and parameters.
            xgrid (ndarray, optional): grid to bin the data to - default is
                empty so use the x-axis of the first scan of the sequence.
            yerr (str, optional): type of the errors in y: [err, std, none]
                default is 'std'.
            xerr (str, optional): type of the errors in x: [err, std, none]
                default is 'std'.
            norm2one (bool, optional): normalize transient data to 1 for
                ``xcol <= t0``. Defaults to False.
            binning (bool, optional): enable binning of data - default is True
            label_format (str, optional): format string to generate labels from
                parameters. Defaults to empty string.
            fmt (str, optional): format string of the plot - defaults to '-o'.
            plot_separate (bool, optional): use separate subplots for different
                counters. Defaults to False.
            show_single (bool, optional): show single figure for each sequence
                element.
            skip_plot (bool, optional): skip plotting. Defaults to False.
            sequence_type (str, optional): legacy type of the sequence for the
                labels, e.g. 'temperature' or 'text'.
            label_text (list[str], optional): legacy explicit labels for each
                element of the sequence.

        Returns:
            (tuple):
            - *sequence_data (OrderedDict)* - dictionary of the averaged scan data.
            - *parameters (list[str, float])* - parameters of the sequence.
            - *names (list[str])* - list of names of each data set.
            - *label_texts (list[str])* - list of labels for each data set.

        """
        legacy_opts = _pop_legacy_plot_kwargs(kwargs)
        sequence = self.sequence(scan_sequence, xgrid=xgrid, yerr=yerr, xerr=xerr,
                                 norm2one=norm2one, binning=binning, label_format=label_format,
                                 sequence_type=sequence_type,
                                 label_texts=list(label_text) if len(label_text) > 0 else None)
        if not skip_plot:
            sequence.plot(fmt=fmt, plot_separate=plot_separate, show_single=show_single,
                          **kwargs)
            if not show_single:
                # the single figures are already shown
                _apply_legacy_plot_kwargs(legacy_opts)

        return sequence.legacy_data, sequence.parameters, sequence.names, sequence.label_texts

    def fit_scans(self, scan_list, mod, pars, xgrid=[], yerr='std', xerr='std', norm2one=False,
                  binning=True, fmt='o', select='', fit_report=0, weights=False,
                  fit_method='leastsq', nan_policy='propagate', skip_plot=False,
                  offset_t0=False, plot_separate=False, **kwargs):
        """fit_scans

        Legacy method (< v2.0.0) to evaluate, fit, and plot a list of scans.
        It is a wrapper of ``fit_scan_sequence`` for a single element.
        Use ``scans().fit()`` instead.

        Args:
            scan_list (list[int]): list of scan numbers.
            mod (lmfit.Model): fit model.
            pars (lmfit.Parameters): fit parameters.

        Keyword Args:
            see ``fit_scan_sequence``.

        Returns:
            (tuple):
            - *res (dict)* - fit result dictionary.
            - *parameters (list[str, float])* - parameters of the sequence.
            - *sequence_data (OrderedDict)* - dictionary of the averaged scan data.

        """
        kwargs.setdefault('sequence_type', 'text')
        return self.fit_scan_sequence(
            [(scan_list, kwargs.pop('label_text', ''))], mod, pars, xgrid=xgrid, yerr=yerr,
            xerr=xerr, norm2one=norm2one, binning=binning, fmt=fmt, select=select,
            fit_report=fit_report, weights=weights, fit_method=fit_method,
            nan_policy=nan_policy, skip_plot=skip_plot, offset_t0=offset_t0,
            plot_separate=plot_separate, **kwargs)

    def fit_scan_sequence(self, scan_sequence, mod, pars, xgrid=[], yerr='std', xerr='std',
                          norm2one=False, binning=True, label_format='', fmt='o', select='',
                          fit_report=0, weights=False, fit_method='leastsq', nan_policy='propagate',
                          last_res_as_par=False, skip_plot=False, offset_t0=False,
                          plot_separate=False, show_single=False, sequence_type='',
                          label_text='', **kwargs):
        """fit_scan_sequence

        Legacy method (< v2.0.0) to evaluate, fit, and plot a scan sequence.
        Use ``sequence().fit()`` instead.

        Args:
            scan_sequence (list[
                list/tuple[list[int],
                int/str]]): sequence of scan lists and parameters.
            mod (lmfit.Model|dict|list): fit model, see ``Sequence.fit()``.
            pars (lmfit.Parameters|dict|list): fit parameters, see
                ``Sequence.fit()``.
            xgrid (ndarray, optional): grid to bin the data to - default is
                empty so use the x-axis of the first scan of the sequence.
            yerr (str, optional): type of the errors in y: [err, std, none]
                default is 'std'.
            xerr (str, optional): type of the errors in x: [err, std, none]
                default is 'std'.
            norm2one (bool, optional): normalize transient data to 1 for
                ``xcol <= t0``. Defaults to False.
            binning (bool, optional): enable binning of data. Defaults to True.
            label_format (str, optional): format string to generate labels from
                parameters. Defaults to empty string.
            fmt (str, optional): format string of the plot - defaults to 'o'.
            select (str, optional): evaluatable string to select x-range, e.g.
                ``'x2plot < 10'``. Defaults to empty string.
            fit_report (uint, optional): Default is 0 - no report. 1 - fit
                results. 2 - fit results and correlations.
            weights (bool, optional): enable weighting by inverse of errors.
                Defaults to False.
            fit_method (str, optional): lmfit's fit method. Defaults to 'leastsq'.
            nan_policy (str, optional): lmfit's NaN policy. Defaults to 'propagate'.
            last_res_as_par (bool, optional): use last fit result as start value
                for next fit. Defaults to False.
            skip_plot (bool, optional): Skip plotting. Defaults to False.
            offset_t0 (bool, optional): offset plot by t0 parameter of the fit
                results. Defaults to False.
            plot_separate (bool, optional): use separate subplots for different
                counters. Defaults to False.
            show_single (bool, optional): show single figure for each sequence
                element.
            sequence_type (str, optional): legacy type of the sequence for the
                labels, e.g. 'temperature' or 'text'.
            label_text (list[str], optional): legacy explicit labels for each
                element of the sequence.

        Returns:
            (tuple):
            - *res (dict)* - fit result dictionary.
            - *parameters (list[str, float])* - parameters of the sequence.
            - *sequence_data (OrderedDict)* - dictionary of the averaged scan data.

        """
        legacy_opts = _pop_legacy_plot_kwargs(kwargs)
        sequence = self.sequence(scan_sequence, xgrid=xgrid, yerr=yerr, xerr=xerr,
                                 norm2one=norm2one, binning=binning, label_format=label_format,
                                 sequence_type=sequence_type,
                                 label_texts=list(label_text) if len(label_text) > 0 else None)

        sequence.fit(mod, pars, select=select, report=fit_report, weights=weights,
                     fit_method=fit_method, nan_policy=nan_policy,
                     last_res_as_par=last_res_as_par)

        if not skip_plot:
            sequence.plot(fmt=fmt, plot_separate=plot_separate, show_single=show_single,
                          offset_t0=offset_t0, **kwargs)
            if not show_single:
                # the single figures are already shown
                _apply_legacy_plot_kwargs(legacy_opts)

        return sequence.legacy_fit_results, sequence.parameters, sequence.legacy_data

    def export_scan_sequence(self, scan_sequence, path, fileName, yerr='std', xerr='std',
                             xgrid=[], norm2one=False, binning=True, **kwargs):
        """export_scan_sequence

        Legacy method (< v2.0.0) to export the data of each element of a scan
        sequence as individual text file. Use ``sequence().to_xarray()`` and the
        export methods of ``xarray``, e.g. ``to_netcdf()`` or
        ``to_dataframe().to_csv()``, instead.

        Args:
            scan_sequence (list[
                list/tuple[list[int],
                int/str]]): sequence of scan lists and parameters.
            path (str): path of the file to export to.
            fileName (str): name of the file to export to.
            yerr (str, optional): type of the errors in y: [err, std, none]
                default is 'std'.
            xerr (str, optional): type of the errors in x: [err, std, none]
                default is 'std'.
            xgrid (ndarray, optional): grid to bin the data to - default is
                empty so use the x-axis of the first scan of the sequence.
            norm2one (bool, optional): normalize transient data to 1 for
                ``xcol <= t0``. Defaults to False.
            binning (bool, optional): enable binning of data - default is True

        """
        sequence_data, _, _, label_texts = self.plot_scan_sequence(
            scan_sequence, xgrid=xgrid, yerr=yerr, xerr=xerr, norm2one=norm2one,
            binning=binning, skip_plot=True, **kwargs)
        for i, label_text in enumerate(label_texts):
            header = ''
            save_data = []
            for counter in sequence_data:
                header = header + counter + '\t '
                values = sequence_data[counter][i]
                if values is None:
                    values = np.zeros_like(sequence_data[self.xcol][i])
                save_data.append(values)
            np.savetxt('{:s}/{:s}_{:s}.dat'.format(path, fileName,
                                                   ''.join(x for x in label_text if x.isalnum())),
                       np.r_[save_data].T, delimiter='\t', header=header)


def _legacy_label_texts(scan_sequence, sequence_type):
    """Generate the labels of a sequence by the legacy ``sequence_type``."""
    label_texts = []
    for i, (scan_list, parameter) in enumerate(scan_sequence):
        if sequence_type in _SEQUENCE_TYPE_FORMATS:
            label_texts.append(_SEQUENCE_TYPE_FORMATS[sequence_type].format(parameter))
        elif sequence_type == 'scans':
            label_texts.append(str(scan_list))
        elif sequence_type == 'none':
            label_texts.append('')
        else:
            label_texts.append('#{}'.format(i + 1))
    return label_texts


class Scans(Result):
    """Scans

    This :class:`~pyEvalData.result.Result` holds the evaluated data of a list
    of scans for a given set of counters, which are accessed by their names,
    e.g. ``scans['abs_mag']``. The errors of the counters are stored as
    ``<counter>_err``. The coordinates are the mean x-values ``<xcol>`` of the
    bins, their errors ``<xcol>_err``, and the grid points ``<xcol>_grid`` of
    the bins, which is the dimension of the data.

    The `Scans` objects have no access to their parent `Evaluation` objects
    and are solely meant as containers for storing, fitting, and plotting
    evaluated data. The methods ``fit()`` and ``plot()`` return the object
    itself, so they can be chained.

    Args:
        dataset (xarray.Dataset): evaluated data.

    """

    def __init__(self, dataset):
        super().__init__(dataset=dataset)
        self.log = logging.getLogger(__name__)
        self._fit_result = None

    @property
    def name(self):
        """str: name of the data set, alias of the title."""
        return self.title

    @property
    def xcol(self):
        """str: name of the x-axis."""
        return self.attrs['xcol']

    @property
    def grid(self):
        """str: name of the grid coordinate and dimension of the data."""
        return self.xcol + '_grid'

    @property
    def clist(self):
        """list[str]: evaluated counters."""
        return list(self.attrs['counters'])

    @property
    def x2plot(self):
        """ndarray: x-data."""
        return self._ds[self.xcol].values

    @property
    def xerr2plot(self):
        """ndarray: x-errors or None."""
        name = self.xcol + '_err'
        return self._ds[name].values if name in self._ds.coords else None

    @property
    def y2plot(self):
        """OrderedDict: y-data of all counters."""
        return collections.OrderedDict(
            (counter, self._ds[counter].values) for counter in self.clist)

    @property
    def yerr2plot(self):
        """OrderedDict: y-errors of all counters, None for no errors."""
        res = collections.OrderedDict()
        for counter in self.clist:
            name = counter + '_err'
            res[counter] = self._ds[name].values if name in self._ds else None
        return res

    def fit(self, mod, pars, select='', report=0, weights=False, fit_method='leastsq',
            nan_policy='propagate', start_values=None):
        """fit

        Fit all counters using `lmfit` models and parameters. Sets the
        `fit_result` attribute.

        Args:
            mod (lmfit.Model|dict): fit model or a ``dict`` with the models
                by counter name.
            pars (lmfit.Parameters|dict): fit parameters, same as ``mod``.
                The parameters are not altered.
            select (str|ndarray, optional): boolean array or evaluatable string
                to select the x-range for fitting, e.g. ``'x2plot < 10'``. The
                names ``x2plot``, ``y2plot``, ``xerr2plot``, and ``yerr2plot``
                as well as the ``xcol`` are available. Defaults to empty string.
            report (uint, optional): Default is 0 - print no report.
                1 - print fit results. 2 - print fit results and correlations.
            weights (bool, optional): enable weighting by inverse of errors.
                Defaults to False.
            fit_method (str, optional): lmfit's fit method. Defaults to 'leastsq'.
            nan_policy (str, optional): lmfit's NaN policy. Defaults to 'propagate'.
            start_values (dict{str:dict{str:float}}, optional): start values
                of the varying parameters by counter. Defaults to None.

        Returns:
            Scans: current object.

        """
        clist = self.clist
        results = []
        for counter in clist:
            _mod = _select_counter(mod, counter)
            _pars = _select_counter(pars, counter).copy()
            if start_values is not None and counter in start_values:
                for pname, value in start_values[counter].items():
                    # fixed and constrained parameters keep their values
                    if pname in _pars and _pars[pname].vary and not _pars[pname].expr:
                        _pars[pname].value = value

            x2plot = self.x2plot
            y2plot = self._ds[counter].values
            yerr2plot = self.yerr2plot[counter]
            xerr2plot = self.xerr2plot
            if yerr2plot is None:
                yerr2plot = np.zeros_like(y2plot)
            if xerr2plot is None:
                xerr2plot = np.zeros_like(x2plot)

            sel = self._select(select, x2plot, y2plot, xerr2plot, yerr2plot)
            # remove nans
            sel = sel & ~np.isnan(y2plot)
            x, y, yerr = x2plot[sel], y2plot[sel], yerr2plot[sel]

            if weights:
                out = _mod.fit(y, _pars, x=x, weights=1/yerr, method=fit_method,
                               nan_policy=nan_policy)
            else:
                out = _mod.fit(y, _pars, x=x, method=fit_method, nan_policy=nan_policy)

            res = {}
            for pname in out.params:
                res[pname] = out.params[pname].value
                stderr = out.params[pname].stderr
                res[pname + '_err'] = np.nan if stderr is None else stderr
            res['chisqr'] = out.chisqr
            res['redchi'] = out.redchi
            res['com'] = np.sum(y*x)/np.sum(y)
            res['sum'] = np.sum(y)
            res['integral'] = _trapezoid(y, x=x)
            res['fit'] = out
            results.append(res)

        self.fit_result = FitResult('fit result: ' + self.title,
                                    dataset=_fit_results_to_dataset(clist, results))

        if report == 1:
            self.print_fit_report(full=False)
        elif report == 2:
            self.print_fit_report(full=True)

        return self

    def _select(self, select, x2plot, y2plot, xerr2plot, yerr2plot):
        """Evaluate the select statement for fitting."""
        if isinstance(select, str):
            if select == '':
                return np.ones_like(y2plot, dtype=bool)
            namespace = {'x2plot': x2plot, 'y2plot': y2plot, 'xerr2plot': xerr2plot,
                         'yerr2plot': yerr2plot, 'np': np}
            if self.xcol.isidentifier():
                namespace[self.xcol] = x2plot
            return np.asarray(eval(select, namespace), dtype=bool)
        return np.asarray(select, dtype=bool)

    def plot(self, label_text='', fmt=None, plot_separate=False, offset_t0=False, **kwargs):
        """plot

        Plot the data set. If a `fit_result` is available, it is plotted on top
        of the data.

        Args:
            label_text (str, optional): label of the plot - default is none.
            fmt (str, optional): format string of the plot. Defaults to '-o'
                and 'o' if a fit result is available.
            plot_separate (bool, optional): use separate subplots for different
                counters. Defaults to False.
            offset_t0 (bool, optional): offset plot by t0 parameter of the fit
                results. Defaults to False.
            **kwargs: passed to ``matplotlib.pyplot.errorbar``.

        Returns:
            Scans: current object.

        """
        has_fit = self._fit_result is not None
        if fmt is None:
            fmt = 'o' if has_fit else '-o'

        clist = self.clist
        if plot_separate:
            # the name as title of the figure and the counters as titles of
            # the subplots, which are arranged without overlap
            fig = plt.gcf()
            fig.suptitle(self.name)
            fig.set_layout_engine('constrained')
        for i, counter in enumerate(clist):
            title = self.name
            if plot_separate:
                # use subplot for separate plotting
                plt.subplot(1, len(clist), i+1)
                title = counter

            if len(label_text) == 0:
                # if no label_text is given use the counter name
                lt = counter
            elif len(clist) > 1 and not plot_separate:
                # for multiple counters add the counter name to the label
                lt = label_text + ' | ' + counter
            else:
                lt = label_text

            offset_x = 0
            if has_fit and offset_t0:
                try:
                    offset_x = float(self._fit_result._ds['t0'].sel(counter=counter))
                except KeyError:
                    self.log.warning('No parameter \'t0\' present in model!')

            plot = plt.errorbar(self.x2plot-offset_x, self._ds[counter].values, fmt=fmt,
                                label=lt, xerr=_abs_err(self.xerr2plot),
                                yerr=_abs_err(self.yerr2plot[counter]), **kwargs)

            if has_fit:
                x_fit = np.linspace(np.nanmin(self.x2plot), np.nanmax(self.x2plot), 10000)
                fit = self._fit_result._ds['fit'].sel(counter=counter).item()
                plt.plot(x_fit-offset_x, fit.eval(x=x_fit), '-', lw=2, alpha=1,
                         color=plot[0].get_color())

            plt.xlabel(self.xcol)
            plt.title(title)
            plt.legend(frameon=True, loc=0, numpoints=1)

        return self

    def print_fit_report(self, full=False):
        """print_fit_report

        Print the fit results as table.

        Args:
            full (bool, optional): print also the full ``lmfit`` reports
                including correlations. Defaults to False.

        """
        if self.fit_result is None:
            return
        self.fit_result.print_report(full=full)

    def _info(self):
        info = super()._info()
        fit = 'none' if self._fit_result is None else ', '.join(self._fit_result.model_names)
        info.append(['fit', fit])
        return info

    @property
    def fit_result(self):
        """FitResult: fit results with the dimension ``counter`` and the
        entries ``<parameter>``, ``<parameter>_err``, ``chisqr``, ``redchi``,
        ``com``, ``sum``, ``integral``, and ``fit``, which holds the
        ``lmfit.model.ModelResult``. None, if no fit was done."""
        if self._fit_result is None:
            self.log.warning('No fit result available.\n'
                             'Call .fit() method in advance.')
        return self._fit_result

    @fit_result.setter
    def fit_result(self, res):
        self._fit_result = res

    @property
    def legacy_fit_result(self):
        """dict: fit results in the legacy (< v2.0.0) format, i.e. a ``dict``
        with the counters as keys and ``dict``s with the parameters, their
        errors ``<parameter>Err``, ``chisqr``, ``redchi``, ``CoM``, ``int``, and
        ``fit`` as values."""
        return _legacy_fit_dict(self.fit_result)


class Sequence(Result):
    """Sequence

    This :class:`~pyEvalData.result.Result` holds the evaluated data of a
    sequence of scan lists and parameters for a given set of counters. The
    data of all elements have the dimensions ``sequence`` and ``<xcol>_grid``,
    as all elements share the same grid, and the mean x-values ``<xcol>`` are
    a 2D coordinate. Without binning, the second dimension is ``point``. The coordinate
    ``sequence`` holds the parameters, ``index`` enumerates the elements, and
    ``label`` and ``name`` hold the labels and names of the elements. The
    `Scans` of the elements are available as ``scans_list``.

    The `Sequence` objects have no access to their parent `Evaluation`
    objects and are solely meant as containers for storing, fitting, and
    plotting evaluated data. The methods ``fit()`` and ``plot()`` return the
    object itself, so they can be chained.

    Args:
        parameters (list[str|float]): list of parameters.
        scans_list (list[Scans]): list of `Scans` objects.
        label_format (str, optional): format string to generate labels from
            parameters. Defaults to empty string.
        label_texts (list[str], optional): explicit labels of the elements.
            Defaults to None.

    """

    def __init__(self, parameters, scans_list, label_format='', label_texts=None):
        self.log = logging.getLogger(__name__)
        self.parameters = list(parameters)
        self.scans_list = scans_list
        self.label_format = label_format

        if label_texts is not None:
            self.label_texts = list(label_texts)
        elif len(label_format) > 0:
            try:
                self.label_texts = [label_format.format(p) for p in self.parameters]
            except (ValueError, TypeError, IndexError):
                self.log.warning('Could not apply \'label_format\' to parameter!')
                self.label_texts = [str(p) for p in self.parameters]
        else:
            self.label_texts = ['#{:02d}'.format(i+1) for i in range(len(self.parameters))]

        super().__init__(dataset=self._combine())

    @property
    def xcol(self):
        """str: name of the x-axis."""
        return self.scans_list[0].xcol

    @property
    def clist(self):
        """list[str]: evaluated counters."""
        return self.scans_list[0].clist

    @property
    def names(self):
        """list[str]: names of the elements."""
        return [scans.name for scans in self.scans_list]

    def _sequence_coords(self):
        return {'sequence': ('sequence', self.parameters),
                'index': ('sequence', np.arange(len(self.parameters))),
                'label': ('sequence', self.label_texts),
                'name': ('sequence', self.names)}

    def _combine(self):
        """Combine the data of all elements along the dimension ``sequence``.

        The elements are aligned by their grid points, missing bins are padded
        with ``NaN``. If the grids are not unique, e.g. without binning, the
        elements are aligned by their index along the dimension ``point``.
        """
        datasets = [scans._ds for scans in self.scans_list]
        grid = self.scans_list[0].grid
        if not all(ds.indexes[grid].is_unique for ds in datasets):
            datasets = [ds.swap_dims({grid: 'point'})
                        .assign_coords(point=np.arange(ds.sizes[grid])) for ds in datasets]
        ds = xr.concat(datasets, dim='sequence', join='outer', coords='different',
                       compat='equals', combine_attrs='drop_conflicts')
        ds.attrs.pop('scan_list', None)
        ds.attrs['title'] = 'sequence: ' + ', '.join(str(label) for label in self.label_texts)
        return ds.assign_coords(self._sequence_coords())

    @property
    def legacy_data(self):
        """OrderedDict: data in the legacy (< v2.0.0) format, i.e. the keys
        ``<xcol>``, ``<xcol>Err``, ``<counter>``, ``<counter>Err`` with lists
        of arrays for each element."""
        data = collections.OrderedDict()
        data[self.xcol] = [scans.x2plot for scans in self.scans_list]
        data[self.xcol + 'Err'] = [scans.xerr2plot for scans in self.scans_list]
        for counter in self.clist:
            data[counter] = [scans.y2plot[counter] for scans in self.scans_list]
            data[counter + 'Err'] = [scans.yerr2plot[counter] for scans in self.scans_list]
        return data

    def fit(self, mod, pars, select='', report=0, weights=False, fit_method='leastsq',
            nan_policy='propagate', last_res_as_par=False):
        """fit

        Fit all counters of all elements of the sequence using `lmfit` models
        and parameters. Sets the `fit_result` attribute.

        Args:
            mod (lmfit.Model|dict|list): fit model. A ``dict`` provides the
                models by counter name, a ``list`` one model (or ``dict``) per
                element of the sequence.
            pars (lmfit.Parameters|dict|list): fit parameters, same as ``mod``,
                e.g. a ``list`` with different start values for each element.
                The parameters are not altered.
            select (str|ndarray, optional): boolean array or evaluatable string
                to select the x-range, see ``Scans.fit()``. Defaults to ''.
            report (uint, optional): Default is 0 - print no report.
                1 - print fit results. 2 - print fit results and correlations.
            weights (bool, optional): enable weighting by inverse of errors.
                Defaults to False.
            fit_method (str, optional): lmfit's fit method. Defaults to 'leastsq'.
            nan_policy (str, optional): lmfit's NaN policy. Defaults to 'propagate'.
            last_res_as_par (bool, optional): use the results of the last
                element as start values for the next one. Bounds as well as
                fixed and constrained parameters are still taken from ``pars``.
                Defaults to False.

        Returns:
            Sequence: current object.

        """
        n = len(self.scans_list)
        start_values = None
        for i, scans in enumerate(self.scans_list):
            scans.fit(_select_element(mod, i, n), _select_element(pars, i, n), select=select,
                      report=0, weights=weights, fit_method=fit_method, nan_policy=nan_policy,
                      start_values=start_values)
            if last_res_as_par:
                res = scans.fit_result._ds
                start_values = {
                    counter: {pname: float(res[pname].sel(counter=counter))
                              for pname in res['fit'].sel(counter=counter).item().params}
                    for counter in self.clist}

        if report == 1:
            self.print_fit_report(full=False)
        elif report == 2:
            self.print_fit_report(full=True)

        return self

    @property
    def fit_result(self):
        """FitResult: fit results of all elements along the dimensions
        ``sequence`` and ``counter``, see ``Scans.fit_result``. None, if not
        all elements were fitted."""
        results = [scans._fit_result for scans in self.scans_list]
        if any(res is None for res in results):
            self.log.warning('No fit result available.\n'
                             'Call .fit() method in advance.')
            return None
        ds = xr.concat([res._ds for res in results], dim='sequence', join='outer',
                       combine_attrs='drop')
        return FitResult('fit result: ' + self.title,
                         dataset=ds.assign_coords(self._sequence_coords()))

    @property
    def fit_results(self):
        """FitResult: alias of ``fit_result``."""
        return self.fit_result

    @property
    def legacy_fit_results(self):
        """dict: fit results in the legacy (< v2.0.0) format with arrays for
        each element of the sequence."""
        return _legacy_fit_dict(self.fit_result)

    def plot(self, fmt=None, plot_separate=False, show_single=False, offset_t0=False, **kwargs):
        """plot

        Plot all elements of the sequence, including the fits, if available.

        Args:
            fmt (str, optional): format string of the plot. Defaults to '-o'
                and 'o' if a fit result is available.
            plot_separate (bool, optional): use separate subplots for different
                counters. Defaults to False.
            show_single (bool, optional): show a single figure for each element.
                Defaults to False.
            offset_t0 (bool, optional): offset plot by t0 parameter of the fit
                results. Defaults to False.
            **kwargs: passed to ``matplotlib.pyplot.errorbar``.

        Returns:
            Sequence: current object.

        """
        for label, scans in zip(self.label_texts, self.scans_list):
            if show_single:
                plt.figure()

            scans.plot(label_text=str(label), fmt=fmt, plot_separate=plot_separate,
                       offset_t0=offset_t0, **kwargs)

            if show_single:
                plt.legend(frameon=True, loc=0, numpoints=1)
                plt.show()

        return self

    def print_fit_report(self, full=False):
        """print_fit_report

        Print the fit results of all elements as table.

        Args:
            full (bool, optional): print also the full ``lmfit`` reports
                including correlations. Defaults to False.

        """
        res = self.fit_result
        if res is None:
            return
        res.print_report(full=full)

    def _info(self):
        info = super()._info()
        info.append(['elements', str(len(self.scans_list))])
        info.append(['labels', short_repr(self.label_texts)])
        if any(scans._fit_result is None for scans in self.scans_list):
            fit = 'none'
        else:
            names = []
            for scans in self.scans_list:
                names.extend(n for n in scans._fit_result.model_names if n not in names)
            fit = ', '.join(names)
        info.append(['fit', fit])
        return info


def _fit_results_to_dataset(counters, results):
    """Combine the fit results of the counters into a ``xarray.Dataset``."""
    keys = []
    for res in results:
        keys.extend(key for key in res if key not in keys)
    data_vars = {}
    for key in keys:
        if key == 'fit':
            values = np.empty(len(results), dtype=object)
            values[:] = [res.get('fit') for res in results]
        else:
            values = np.array([res.get(key, np.nan) for res in results], dtype=float)
        data_vars[key] = ('counter', values)
    return xr.Dataset(data_vars, coords={'counter': list(counters)})


def _legacy_fit_dict(res):
    """Convert a fit result to the legacy (< v2.0.0) fit result dict."""
    if res is None:
        return None
    pnames = res.param_names
    res = res._ds
    legacy = {}
    for counter in res['counter'].values:
        r = res.sel(counter=counter)
        legacy[counter] = {}
        for pname in pnames:
            legacy[counter][pname] = r[pname].values
            legacy[counter][pname + 'Err'] = r[pname + '_err'].values
        legacy[counter]['chisqr'] = r['chisqr'].values
        legacy[counter]['redchi'] = r['redchi'].values
        legacy[counter]['CoM'] = r['com'].values
        legacy[counter]['int'] = r['sum'].values
        legacy[counter]['fit'] = r['fit'].values
    return legacy

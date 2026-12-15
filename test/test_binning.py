#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Binning onto a given grid compared to an independent calculation with xarray.

For a given grid, the edges of the bins are fixed in the middle between the
grid points. All points of all scans within a bin are averaged in a single pass
and the x-values are the mean x-values of the points in each bin. Only the grid
points of non-empty bins are returned as ``<xcol>_grid``.
"""
import numpy as np
import pytest
import xarray as xr
from uncertainties import unumpy

import pyEvalData as ped

from .make_v1_reference import CDEF

SCAN_LIST = [1, 2, 3]
# fine enough to have empty bins and an irregular grid for fixed edges
GRID = np.r_[-10:5:0.1, 5:50:2.5]


@pytest.fixture(scope='module')
def spec(tmp_path_factory):
    return ped.io.Spec(file_name='sardana_spec.spec', file_path='example_data/',
                       use_nexus=True, force_overwrite=True,
                       nexus_file_path=tmp_path_factory.mktemp('nexus'), read_and_forget=True)


@pytest.fixture
def ev(spec):
    ev = ped.Evaluation(spec)
    ev.cdef = dict(CDEF)
    ev.xcol = 'delay'
    return ev


@pytest.fixture(scope='module')
def raw(spec):
    """all points of all scans along a single dimension"""
    data = [spec.get_scan_data(scan)[0][['delay', 'Pumped', 'PumpedM', 'Unpumped', 'UnpumpedM']]
            for scan in SCAN_LIST]
    raw = xr.concat([ds.reset_coords(drop=True).drop_vars('point') for ds in data],
                    dim='point', coords='minimal')
    # keep the single precision of the raw data as the evaluation of the counters
    return raw


def grouped(raw):
    # the binning is done in double precision
    raw = raw.astype(float)
    edges = np.concatenate([[GRID[0] - (GRID[1] - GRID[0]) / 2],
                            (GRID[1:] + GRID[:-1]) / 2,
                            [GRID[-1] + (GRID[-1] - GRID[-2]) / 2]])
    labels = np.arange(len(GRID))
    groups = raw.groupby_bins('delay', edges, labels=labels, right=False)
    n = groups.count()['delay']
    non_empty = n > 0
    return groups, n.where(non_empty, drop=True), non_empty


def assert_x(scans, raw):
    groups, n, non_empty = grouped(raw)
    x = groups.mean()['delay'].where(non_empty, drop=True)
    x_std = groups.std()['delay'].where(non_empty, drop=True)
    np.testing.assert_array_equal(scans['delay_grid'], GRID[n['delay_bins'].values])
    np.testing.assert_allclose(scans['delay'], x, rtol=1e-12)
    np.testing.assert_allclose(scans['delay_err'], x_std / np.sqrt(n), rtol=1e-12)


def test_grid_with_empty_bins(ev, raw):
    scans = ev.scans(SCAN_LIST, xgrid=GRID, clist=['Pumped'])
    assert len(scans['delay_grid']) < len(GRID)
    # the x-values are the mean values in the bins, not the grid points
    assert not np.allclose(scans['delay'], scans['delay_grid'])
    # the default errors are the standard deviations
    groups, n, non_empty = grouped(raw)
    np.testing.assert_allclose(scans['delay_err'],
                               groups.std()['delay'].where(non_empty, drop=True), rtol=1e-12)
    np.testing.assert_allclose(scans['Pumped_err'],
                               groups.std()['Pumped'].where(non_empty, drop=True), rtol=1e-12)


def test_binning_without_error_propagation(ev, raw):
    ev.propagate_errors = False
    scans = ev.scans(SCAN_LIST, xgrid=GRID, clist=['rel_mag'], yerr='err', xerr='err')
    assert_x(scans, raw)

    raw = raw.assign(rel_mag=(raw.Pumped - raw.PumpedM) / (raw.Unpumped - raw.UnpumpedM))
    groups, n, non_empty = grouped(raw)
    y = groups.mean()['rel_mag'].where(non_empty, drop=True)
    y_std = groups.std()['rel_mag'].where(non_empty, drop=True)
    np.testing.assert_allclose(scans['rel_mag'], y, rtol=1e-12)
    np.testing.assert_allclose(scans['rel_mag_err'], y_std / np.sqrt(n), rtol=1e-12)


def test_binning_with_error_propagation(ev, raw):
    ev.propagate_errors = True
    scans = ev.scans(SCAN_LIST, xgrid=GRID, clist=['rel_mag'], yerr='err', xerr='err')
    assert_x(scans, raw)

    groups, n, non_empty = grouped(raw)
    mean = groups.mean().where(non_empty, drop=True)
    err = (groups.std() / np.sqrt(groups.count())).where(non_empty, drop=True)
    u = {key: unumpy.uarray(mean[key].values, err[key].values) for key in mean.data_vars}
    rel_mag = (u['Pumped'] - u['PumpedM']) / (u['Unpumped'] - u['UnpumpedM'])
    np.testing.assert_allclose(scans['rel_mag'], unumpy.nominal_values(rel_mag), rtol=1e-12)
    np.testing.assert_allclose(scans['rel_mag_err'], unumpy.std_devs(rel_mag), rtol=1e-12)


def test_binning_poisson(ev, raw):
    ev.statistic_type = 'poisson'
    scans = ev.scans(SCAN_LIST, xgrid=GRID, clist=['Pumped'], yerr='err', xerr='err')
    assert_x(scans, raw)

    groups, n, non_empty = grouped(raw)
    y = groups.sum()['Pumped'].where(non_empty, drop=True)
    np.testing.assert_allclose(scans['Pumped'], y, rtol=1e-12)
    np.testing.assert_allclose(scans['Pumped_err'], np.sqrt(y), rtol=1e-12)


def test_sequence_shares_given_grid(ev, raw):
    seq = ev.sequence([([1], 'a'), (SCAN_LIST, 'b')], xgrid=GRID, clist=['Pumped'])
    scans = ev.scans(SCAN_LIST, xgrid=GRID, clist=['Pumped'])
    # the union of the non-empty grid points of all elements
    assert set(scans['delay_grid']) <= set(seq['delay_grid'])
    idx = np.isin(seq['delay_grid'], scans['delay_grid'])
    np.testing.assert_allclose(seq['Pumped'][1][idx], scans['Pumped'], rtol=1e-12)
    np.testing.assert_allclose(seq['delay'][1][idx], scans['delay'], rtol=1e-12)

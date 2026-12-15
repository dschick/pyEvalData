#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Tests of the xarray-based data model and API of pyEvalData v2."""
import lmfit as lf
import matplotlib
import numpy as np
import pytest
import xarray as xr

import pyEvalData as ped
from pyEvalData.helpers import data_to_dataset, eval_expression

from .make_v1_reference import CDEF, step_exp

matplotlib.use('Agg')

SEQUENCE = [([1], 10), ([2, 3], 20), ([4, 5, 6], 30)]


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
    ev.clist = ['abs_mag']
    return ev


@pytest.fixture
def model():
    mod = lf.Model(step_exp)
    pars = lf.Parameters()
    pars.add('mu', value=0)
    pars.add('tau', value=1, min=0)
    pars.add('A', value=-0.001)
    pars.add('offset', value=0.002)
    return mod, pars


# data model

def test_data_to_dataset_records():
    records = np.rec.fromarrays([np.arange(5.0), np.arange(5) * 2], names=['x', 'y'])
    ds = data_to_dataset(records)
    assert ds.sizes['point'] == 5
    np.testing.assert_array_equal(ds['y'].values, np.arange(5) * 2)
    np.testing.assert_array_equal(ds['point'].values, np.arange(5))


def test_data_to_dataset_multidimensional():
    ds = data_to_dataset({'delay': np.arange(4.0), 'image': np.ones((4, 3, 2)),
                          'axis': np.arange(10.0), 'scalar': 1.0})
    assert ds['delay'].dims == ('point',)
    assert ds['image'].dims == ('point', 'image_dim_1', 'image_dim_2')
    assert ds['axis'].dims == ('axis_dim_0',)
    assert ds['scalar'].dims == ()


def test_scan_data():
    scan = ped.io.Scan(1, init_mopo={'motor': 2.5, 'x': 1.0})
    assert scan.data is None
    scan.data = {'x': np.arange(4.0), 'image': np.ones((4, 3, 2))}
    assert isinstance(scan.data, xr.Dataset)
    assert scan.scalar_data_names == ['x']
    assert scan.twod_data_names == ['image']
    np.testing.assert_array_equal(scan.x, np.arange(4.0))
    assert scan.motor == 2.5
    ds = scan.get_dataset()
    # init_mopo as scalar coordinates, if not already in the data
    assert float(ds['motor']) == 2.5
    assert ds['x'].dims == ('point',)
    assert ds.attrs['number'] == 1
    with pytest.raises(TypeError):
        scan.data = [1, 2, 3]


def test_source_dataset(spec):
    ds, meta = spec.get_scan_data(1)
    assert isinstance(ds, xr.Dataset)
    assert ds.sizes['point'] == 291
    assert 'fluence' in ds.coords
    assert ds.attrs['number'] == meta['number']
    assert isinstance(ds.attrs['header'], str)


def test_source_scan_list_dataset(spec):
    ds = spec.get_scan_list_dataset([1, 2, 3])
    assert ds['Pumped'].dims == ('scan', 'point')
    np.testing.assert_array_equal(ds['scan'].values, [1, 2, 3])
    assert ds['time'].dims == ('scan',)


def test_pal_dataset(tmp_path):
    pal = ped.io.PalH5(name='pal', file_name='{0:07d}',
                       file_path='example_data/example_files_pal', use_nexus=False)
    ds, _ = pal.get_scan_data(40)
    assert ds.sizes['point'] == 3840
    assert pal.name == 'pal'


# counter expressions

def test_eval_expression():
    data = {'a': np.array([1.0, 4.0]), 'b2': np.array([2.0, 2.0])}
    math_keys = ['mean', 'sqrt']
    np.testing.assert_allclose(eval_expression('sqrt(a)*b2', data, math_keys), [2, 4])
    # numbers in scientific notation and explicit numpy calls are kept
    np.testing.assert_allclose(eval_expression('a*1e-3', data, math_keys), [1e-3, 4e-3])
    np.testing.assert_allclose(eval_expression('np.mean(a)', data, math_keys), 2.5)
    with pytest.raises(NameError):
        eval_expression('c*a', data, math_keys)


def test_math_with_error_propagation(ev):
    # v1 failed to apply numpy functions such as sqrt to propagated errors
    ev.clist = ['sqrt(abs(Pumped))', 'exp(Unpumped/max(Unpumped))']
    scans = ev.scans([3, 4], xgrid=np.r_[-5:20:0.5])
    assert np.all(np.isfinite(scans.data['sqrt(abs(Pumped))'].values))
    assert np.all(scans.data['sqrt(abs(Pumped))_err'].values > 0)


# evaluation

def test_scans_dataset(ev):
    scans = ev.scans([1, 2], xgrid=np.r_[-10:50:1])
    ds = scans.data
    assert ds['abs_mag'].dims == ('delay',)
    assert 'abs_mag_err' in ds
    assert 'delay_err' in ds.coords
    assert ds.attrs['counters'] == ['abs_mag']
    np.testing.assert_array_equal(ds.attrs['scan_list'], [1, 2])
    # legacy accessors
    np.testing.assert_array_equal(scans.y2plot['abs_mag'], ds['abs_mag'].values)
    np.testing.assert_array_equal(scans.x2plot, ds['delay'].values)


def test_scans_without_errors(ev):
    scans = ev.scans([1], xgrid=np.r_[-10:50:1], yerr='none', xerr='none')
    assert 'abs_mag_err' not in scans.data
    assert scans.yerr2plot['abs_mag'] is None
    assert scans.xerr2plot is None
    scans.plot()


def test_scans_overrides_do_not_change_attributes(ev):
    scans = ev.scans([1], xgrid=np.r_[-10:50:1], xcol='Pt_No', clist=['Pumped', 'Unpumped'])
    assert scans.xcol == 'Pt_No'
    assert scans.clist == ['Pumped', 'Unpumped']
    assert ev.xcol == 'delay'
    assert ev.clist == ['abs_mag']


def test_init_mopo_as_counter(ev):
    ev.clist = ['Pumped*fluence']
    scans = ev.scans([1], xgrid=np.r_[-10:50:1])
    plain = ev.scans([1], xgrid=np.r_[-10:50:1], clist=['Pumped'])
    fluence = ev.source.get_scan(1).meta['init_mopo']['fluence']
    np.testing.assert_allclose(scans.data['Pumped*fluence'], plain.data['Pumped'] * fluence)


def test_no_binning_multiple_scans(ev):
    # v1 failed for binning=False with more than one scan
    scans = ev.scans([1, 2], binning=False)
    assert scans.data.sizes['delay'] == 2 * 291


def test_norm2one(ev):
    ev.t0 = -1
    scans = ev.scans([1, 2], xgrid=np.r_[-10:50:1], norm2one=True)
    y = scans.data['abs_mag']
    assert float(y.where(y['delay'] <= -1).mean()) == pytest.approx(1)


def test_data_filter(ev):
    ev.apply_data_filter = True
    ev.data_filters = ['delay > 0']
    scans = ev.scans([1, 2])
    assert scans.data['delay'].min() > 0


def test_missing_clist(ev):
    ev.clist = []
    with pytest.raises(ValueError):
        ev.scans([1])


# fitting and plotting

def test_scans_fit_plot_chain(ev, model):
    mod, pars = model
    ev.clist = ['abs_mag', 'rel_mag']
    scans = ev.scans([1, 2], xgrid=np.r_[-10:50:0.5])
    assert scans.fit(mod, pars, select='delay < 40').plot(offset_t0=False) is scans
    res = scans.fit_result
    assert res['A'].dims == ('counter',)
    assert list(res['counter'].values) == ['abs_mag', 'rel_mag']
    assert {'A_err', 'chisqr', 'redchi', 'com', 'sum', 'integral', 'fit'} <= set(res)
    assert isinstance(res['fit'].sel(counter='abs_mag').item(), lf.model.ModelResult)


def test_fit_models_per_counter(ev, model):
    mod, pars = model
    ev.clist = ['abs_mag', 'rel_mag']
    pars2 = pars.copy()
    pars2['A'].set(value=-0.5)
    pars2['offset'].set(value=1)
    scans = ev.scans([1], xgrid=np.r_[-10:50:0.5]).fit(mod, {'abs_mag': pars, 'rel_mag': pars2})
    assert float(scans.fit_result['offset'].sel(counter='rel_mag')) == pytest.approx(1, abs=0.1)
    # lists are only supported for the elements of a sequence
    with pytest.raises(TypeError):
        scans.fit(mod, [pars, pars2])
    with pytest.raises(KeyError):
        scans.fit(mod, {'abs_mag': pars})


def test_fit_report(ev, model, capsys):
    mod, pars = model
    scans = ev.scans([1], xgrid=np.r_[-10:50:0.5]).fit(mod, pars, report=2)
    out = capsys.readouterr().out
    assert 'abs_mag' in out and 'Fit Statistics' in out
    scans.print_fit_report()


def test_no_fit_result(ev):
    scans = ev.scans([1], xgrid=np.r_[-10:50:0.5])
    assert scans.fit_result is None
    scans.plot()


def test_sequence(ev):
    seq = ev.sequence(SEQUENCE, xgrid=np.r_[-10:50:0.5], label_format='{:d} K')
    assert len(seq) == 3
    assert seq.label_texts == ['10 K', '20 K', '30 K']
    ds = seq.data
    assert ds['abs_mag'].dims == ('sequence', 'point')
    assert ds['delay'].dims == ('sequence', 'point')
    np.testing.assert_array_equal(ds['sequence'].values, [10, 20, 30])
    # 2d plot of the sequence
    ds['abs_mag'].plot(x='delay', y='sequence')


def test_sequence_common_x(ev):
    seq = ev.sequence(SEQUENCE, binning=False, label_format='{:d} K')
    if all(np.array_equal(s.x2plot, seq[0].x2plot) for s in seq):
        assert seq.data['abs_mag'].dims == ('sequence', 'delay')


def test_sequence_fit(ev, model, capsys):
    mod, pars = model
    seq = ev.sequence(SEQUENCE, xgrid=np.r_[-10:50:0.5], label_format='{:d} K')
    seq.fit(mod, pars, select='x2plot < 40', report=1, last_res_as_par=True).plot()
    assert '20 K' in capsys.readouterr().out
    res = seq.fit_result
    assert res['A'].dims == ('sequence', 'counter')
    np.testing.assert_array_equal(res['sequence'].values, [10, 20, 30])
    # the parameters are not altered
    assert pars['tau'].value == 1
    legacy = seq.legacy_fit_results
    assert legacy['abs_mag']['A'].shape == (3,)


def test_legacy_sequence_type_labels(ev):
    _, _, _, labels = ev.plot_scan_sequence(SEQUENCE, xgrid=np.r_[-10:50:0.5],
                                            sequence_type='temperature', skip_plot=True)
    assert labels == ['10.00  K', '20.00  K', '30.00  K']
    _, _, _, labels = ev.plot_scan_sequence(SEQUENCE, xgrid=np.r_[-10:50:0.5], skip_plot=True)
    assert labels == ['#01', '#02', '#03']


def test_legacy_plot_kwargs(ev):
    ev.plot_scans([1], xgrid=np.r_[-10:50:1], xlims=[-5, 10], ylims=[0, 1], xtext='t',
                  ytext='M', title_text='title', fig_size=[4, 3])
    ax = matplotlib.pyplot.gca()
    assert ax.get_xlim() == (-5, 10)
    assert ax.get_xlabel() == 't'


def test_legacy_fit_scans(ev, model):
    mod, pars = model
    res, parameters, data = ev.fit_scans([1, 2], mod, pars, xgrid=np.r_[-10:50:0.5],
                                         skip_plot=True)
    assert res['abs_mag']['A'].shape == (1,)
    assert list(data.keys()) == ['delay', 'delayErr', 'abs_mag', 'abs_magErr']


def test_legacy_avg_N_bin_scans(ev):
    avg, std, err, name = ev.avg_N_bin_scans([1], xgrid=np.r_[-10:50:1])
    assert set(avg.dtype.names) == {'abs_mag', 'delay'}
    assert name == 'sardana_spec.spec #0001'


def test_export_scan_sequence(ev, tmp_path):
    ev.export_scan_sequence(SEQUENCE, str(tmp_path), 'export', xgrid=np.r_[-10:50:1],
                            sequence_type='temperature')
    files = sorted(p.name for p in tmp_path.iterdir())
    assert files == ['export_1000K.dat', 'export_2000K.dat', 'export_3000K.dat']
    data = np.loadtxt(tmp_path / files[0])
    assert data.shape[1] == 4


def test_uncertainties_functions():
    from uncertainties import unumpy
    x = unumpy.uarray([-2.0, 1.0, 3.0], [0.1, 0.2, 0.3])
    res = eval_expression('max(abs(x))', {'x': x}, ['max', 'abs'], uncertainties=True)
    assert res.nominal_value == 3.0
    assert res.std_dev == pytest.approx(0.3)
    res = eval_expression('abs(x)', {'x': x}, ['abs'], uncertainties=True)
    np.testing.assert_allclose(unumpy.nominal_values(res), [2, 1, 3])
    np.testing.assert_allclose(unumpy.std_devs(res), [0.1, 0.2, 0.3])


def test_sardana_nexus_dataset(tmp_path):
    for use_nexus in [False, True]:
        source = ped.io.SardanaNeXus(file_name='sardana_nexus.h5', file_path='example_data/',
                                     use_nexus=use_nexus, force_overwrite=True,
                                     nexus_file_path=tmp_path)
        ds, meta = source.get_scan_data(435)
        assert isinstance(ds, xr.Dataset)
        assert ds['pmPump'].dims == ('point',)
        np.testing.assert_array_equal(source.scan435.mhor, ds['mhor'].values)


def test_sequence_fit_parameters_per_element(ev, model):
    mod, pars = model
    pars_list = []
    for offset in [0.0021, 0.0022, 0.0023]:
        p = pars.copy()
        p['offset'].set(value=offset, vary=False)
        pars_list.append(p)
    seq = ev.sequence(SEQUENCE, xgrid=np.r_[-10:50:0.5]).fit(mod, pars_list)
    np.testing.assert_allclose(seq.fit_result['offset'].sel(counter='abs_mag'),
                               [0.0021, 0.0022, 0.0023])
    # the bounds and fixed parameters of each element are kept for last_res_as_par
    seq.fit(mod, pars_list, last_res_as_par=True)
    np.testing.assert_allclose(seq.fit_result['offset'].sel(counter='abs_mag'),
                               [0.0021, 0.0022, 0.0023])
    with pytest.raises(ValueError):
        seq.fit(mod, pars_list[:2])
    # list of dicts: per element and counter
    ev.clist = ['abs_mag', 'rel_mag']
    seq = ev.sequence(SEQUENCE, xgrid=np.r_[-10:50:0.5])
    seq.fit(mod, [{'abs_mag': p, 'rel_mag': pars} for p in pars_list])
    np.testing.assert_allclose(seq.fit_result['offset'].sel(counter='abs_mag'),
                               [0.0021, 0.0022, 0.0023])
    # the legacy method follows the same rule
    res, _, _ = ev.fit_scan_sequence(SEQUENCE, mod, pars_list, xgrid=np.r_[-10:50:0.5],
                                     skip_plot=True)
    np.testing.assert_allclose(res['abs_mag']['offset'], [0.0021, 0.0022, 0.0023])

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
GRID = np.r_[-10:50:0.5]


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
    assert np.all(np.isfinite(scans['sqrt(abs(Pumped))']))
    assert np.all(scans['sqrt(abs(Pumped))_err'] > 0)


# evaluation

def test_scans_result(ev):
    scans = ev.scans([1, 2], xgrid=np.r_[-10:50:1])
    assert isinstance(scans, ped.Result)
    assert scans.keys() == ['abs_mag', 'abs_mag_err']
    assert set(scans.coords) == {'delay_grid', 'delay', 'delay_err'}
    assert scans.dims('abs_mag') == ('delay_grid',)
    assert scans.dims('delay') == ('delay_grid',)
    np.testing.assert_array_equal(scans.abs_mag, scans['abs_mag'])
    assert scans.attrs['counters'] == ['abs_mag']
    np.testing.assert_array_equal(scans.attrs['scan_list'], [1, 2])
    assert scans.title == scans.name == 'sardana_spec.spec #0001'
    # x are the mean values within the bins of the grid points
    assert np.all(np.abs(scans['delay'] - scans['delay_grid']) <= 0.5)
    assert 'abs_mag' in repr(scans)
    with pytest.raises(TypeError):
        a, b = scans
    with pytest.raises(KeyError):
        scans['missing']
    ds = scans.to_xarray()
    assert isinstance(ds, xr.Dataset)
    np.testing.assert_array_equal(ds['abs_mag'].values, scans['abs_mag'])
    sel = scans.select('abs_mag')
    assert sel.keys() == ['abs_mag']
    # legacy accessors
    np.testing.assert_array_equal(scans.y2plot['abs_mag'], scans['abs_mag'])
    np.testing.assert_array_equal(scans.x2plot, scans['delay'])


def test_scans_without_errors(ev):
    scans = ev.scans([1], xgrid=np.r_[-10:50:1], yerr='none', xerr='none')
    assert 'abs_mag_err' not in scans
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
    np.testing.assert_allclose(scans['Pumped*fluence'], plain['Pumped'] * fluence)


def test_no_binning_multiple_scans(ev):
    # v1 failed for binning=False with more than one scan
    scans = ev.scans([1, 2], binning=False)
    assert scans['delay'].shape == (2 * 291,)


def test_norm2one(ev):
    ev.t0 = -1
    scans = ev.scans([1, 2], xgrid=np.r_[-10:50:1], norm2one=True)
    assert np.mean(scans['abs_mag'][scans['delay'] <= -1]) == pytest.approx(1)


def test_data_filter(ev):
    ev.apply_data_filter = True
    ev.data_filters = ['delay > 0']
    scans = ev.scans([1, 2])
    assert scans['delay'].min() > 0


def test_missing_clist(ev):
    ev.clist = []
    with pytest.raises(ValueError):
        ev.scans([1])


# fitting and plotting

def test_scans_fit_plot_chain(ev, model):
    mod, pars = model
    ev.clist = ['abs_mag', 'rel_mag']
    scans = ev.scans([1, 2], xgrid=GRID)
    assert scans.fit(mod, pars, select='delay < 40').plot(offset_t0=False) is scans
    res = scans.fit_result
    assert isinstance(res, ped.Result)
    assert res.dims('A') == ('counter',)
    assert list(res['counter']) == ['abs_mag', 'rel_mag']
    assert {'A_err', 'chisqr', 'redchi', 'com', 'sum', 'integral', 'fit'} <= set(res.keys())
    assert isinstance(res['fit'][0], lf.model.ModelResult)


def test_fit_models_per_counter(ev, model):
    mod, pars = model
    ev.clist = ['abs_mag', 'rel_mag']
    pars2 = pars.copy()
    pars2['A'].set(value=-0.5)
    pars2['offset'].set(value=1)
    scans = ev.scans([1], xgrid=GRID).fit(mod, {'abs_mag': pars, 'rel_mag': pars2})
    assert scans.fit_result['offset'][1] == pytest.approx(1, abs=0.1)
    # lists are only supported for the elements of a sequence
    with pytest.raises(TypeError):
        scans.fit(mod, [pars, pars2])
    with pytest.raises(KeyError):
        scans.fit(mod, {'abs_mag': pars})


def test_fit_report(ev, model, capsys):
    mod, pars = model
    scans = ev.scans([1], xgrid=GRID).fit(mod, pars, report=2)
    out = capsys.readouterr().out
    assert 'abs_mag' in out and 'Fit Statistics' in out
    scans.print_fit_report()


def test_no_fit_result(ev):
    scans = ev.scans([1], xgrid=GRID)
    assert scans.fit_result is None
    scans.plot()


def test_sequence(ev):
    seq = ev.sequence(SEQUENCE, xgrid=GRID, label_format='{:d} K')
    assert isinstance(seq, ped.Result)
    assert len(seq.scans_list) == 3
    assert seq.label_texts == ['10 K', '20 K', '30 K']
    assert seq.dims('abs_mag') == ('sequence', 'delay_grid')
    assert seq.dims('delay') == ('sequence', 'delay_grid')
    np.testing.assert_array_equal(seq['sequence'], [10, 20, 30])
    np.testing.assert_array_equal(seq['label'], ['10 K', '20 K', '30 K'])
    # the elements share the grid
    np.testing.assert_array_equal(seq['delay_grid'], seq.scans_list[0]['delay_grid'])
    np.testing.assert_array_equal(seq['abs_mag'][1], seq.scans_list[1]['abs_mag'])
    # 2d plot of the sequence
    seq.to_xarray()['abs_mag'].plot(x='delay_grid', y='sequence')


def test_sequence_default_grid(ev):
    # without xgrid, the first scan of the sequence defines the grid of all elements
    seq = ev.sequence(SEQUENCE)
    x_first = ev.scans([1], binning=False).x2plot
    for scans, (scan_list, _) in zip(seq.scans_list, SEQUENCE):
        expected = ev.scans(scan_list, xgrid=x_first)
        np.testing.assert_array_equal(scans['abs_mag'], expected['abs_mag'])
        np.testing.assert_array_equal(scans['delay_grid'], expected['delay_grid'])


def test_sequence_without_binning(ev):
    seq = ev.sequence([([1, 2], 'a'), ([3], 'b')], binning=False)
    assert seq.dims('abs_mag') == ('sequence', 'point')
    assert seq['abs_mag'].shape == (2, 2 * 291)


def test_sequence_fit(ev, model, capsys):
    mod, pars = model
    seq = ev.sequence(SEQUENCE, xgrid=GRID, label_format='{:d} K')
    seq.fit(mod, pars, select='x2plot < 40', report=1, last_res_as_par=True).plot()
    assert '20 K' in capsys.readouterr().out
    res = seq.fit_result
    assert res.dims('A') == ('sequence', 'counter')
    np.testing.assert_array_equal(res['sequence'], [10, 20, 30])
    # the parameters are not altered
    assert pars['tau'].value == 1
    legacy = seq.legacy_fit_results
    assert legacy['abs_mag']['A'].shape == (3,)


def test_legacy_sequence_type_labels(ev):
    _, _, _, labels = ev.plot_scan_sequence(SEQUENCE, xgrid=GRID,
                                            sequence_type='temperature', skip_plot=True)
    assert labels == ['10.00  K', '20.00  K', '30.00  K']
    _, _, _, labels = ev.plot_scan_sequence(SEQUENCE, xgrid=GRID, skip_plot=True)
    assert labels == ['#01', '#02', '#03']


def test_legacy_plot_kwargs(ev):
    ev.plot_scans([1], xgrid=np.r_[-10:50:1], xlims=[-5, 10], ylims=[0, 1], xtext='t',
                  ytext='M', title_text='title', fig_size=[4, 3])
    ax = matplotlib.pyplot.gca()
    assert ax.get_xlim() == (-5, 10)
    assert ax.get_xlabel() == 't'


def test_legacy_fit_scans(ev, model):
    mod, pars = model
    res, parameters, data = ev.fit_scans([1, 2], mod, pars, xgrid=GRID,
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
    seq = ev.sequence(SEQUENCE, xgrid=GRID).fit(mod, pars_list)
    np.testing.assert_allclose(seq.fit_result['offset'][:, 0], [0.0021, 0.0022, 0.0023])
    # the bounds and fixed parameters of each element are kept for last_res_as_par
    seq.fit(mod, pars_list, last_res_as_par=True)
    np.testing.assert_allclose(seq.fit_result['offset'][:, 0], [0.0021, 0.0022, 0.0023])
    with pytest.raises(ValueError):
        seq.fit(mod, pars_list[:2])
    # list of dicts: per element and counter
    ev.clist = ['abs_mag', 'rel_mag']
    seq = ev.sequence(SEQUENCE, xgrid=GRID)
    seq.fit(mod, [{'abs_mag': p, 'rel_mag': pars} for p in pars_list])
    np.testing.assert_allclose(seq.fit_result['offset'][:, 0], [0.0021, 0.0022, 0.0023])
    # the legacy method follows the same rule
    res, _, _ = ev.fit_scan_sequence(SEQUENCE, mod, pars_list, xgrid=GRID,
                                     skip_plot=True)
    np.testing.assert_allclose(res['abs_mag']['offset'], [0.0021, 0.0022, 0.0023])


@pytest.mark.filterwarnings('ignore:FigureCanvasAgg is non-interactive')
def test_legacy_show_single_leaves_no_empty_figure(ev, model):
    import matplotlib.pyplot as plt
    mod, pars = model
    plt.close('all')
    ev.fit_scan_sequence(SEQUENCE[:2], mod, pars, xgrid=GRID, show_single=True, grid_on=True)
    ev.plot_scan_sequence(SEQUENCE[:2], xgrid=GRID, show_single=True, grid_on=True)
    assert all(fig.axes for fig in map(plt.figure, plt.get_fignums()))
    plt.close('all')


def test_plot_separate_titles(ev):
    import matplotlib.pyplot as plt
    fig = plt.figure()
    ev.scans([1], xgrid=GRID, clist=['abs_mag', 'rel_mag']).plot(plot_separate=True)
    assert fig.get_suptitle() == 'sardana_spec.spec #0001'
    assert [ax.get_title() for ax in fig.axes] == ['abs_mag', 'rel_mag']
    fig.canvas.draw()
    # the titles of the subplots do not overlap
    boxes = [ax.title.get_window_extent() for ax in fig.axes]
    assert boxes[0].x1 < boxes[1].x0
    plt.close(fig)


def test_representations(spec, ev, model):
    mod, pars = model
    for obj, texts in [(spec, ['Spec: sardana_spec.spec', 'scans', '6 (#1 to #6)', 'regscan']),
                       (spec.scan1, ['Scan #1', 'cmd', 'init_mopo']),
                       (ev, ['Evaluation', 'xcol', 'abs_mag', 'counter definitions', 'rel_mag'])]:
        for text in texts:
            assert text in repr(obj)
        assert obj._repr_html_().startswith('<div>')
    scans = ev.scans([1], xgrid=GRID)
    assert 'fit               none' in repr(scans)
    scans.fit(mod, pars)
    assert 'Model(step_exp)' in repr(scans)
    text = repr(scans.fit_result)
    assert text.startswith('FitResult: fit result: ')
    assert '±' in text and 'redchi' in text
    seq = ev.sequence(SEQUENCE, xgrid=GRID, label_format='{:d} K').fit(mod, pars)
    assert isinstance(seq.fit_result, ped.FitResult)
    rows, headers, fits = seq.fit_result.table()
    assert headers[:2] == ['label', 'counter'] and len(rows) == 3
    assert rows[1][0] == '20 K'
    assert '<table>' in seq.fit_result._repr_html_()
    assert 'labels            10 K, 20 K, 30 K' in repr(seq)


def test_format_value_error():
    from pyEvalData.helpers import format_value_error, short_repr
    assert format_value_error(1.5, 0.03) == '1.500±0.030'
    assert format_value_error(1.5, np.nan) == '1.5'
    assert format_value_error(1.5, None) == '1.5'
    assert format_value_error(np.nan, 1) == 'nan'
    assert short_repr(list(range(100)), width=10) == '0, 1, 2, …'
    assert short_repr({'a': 1.0}) == 'a: 1'

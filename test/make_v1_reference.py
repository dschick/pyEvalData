#!/usr/bin/env python
"""Generate the regression reference of the v1 evaluation (pyEvalData 1.6).

Run this script with pyEvalData v1.6.x (e.g. a worktree of the last v1
release) from the repository root:

    python test/make_v1_reference.py <output.npz>

The resulting file is stored as ``test/data/v1_reference.npz`` and is used by
``test/test_v1_regression.py`` to ensure that v2 reproduces the v1 results.
"""
import sys
import tempfile

import lmfit as lf
import matplotlib
import numpy as np

import pyEvalData as ped

matplotlib.use('Agg')


def step_exp(x, mu, tau, A, offset):
    return offset + np.heaviside(x - mu, 0.5) * A * (1 - np.exp(-(x - mu) / tau))


CDEF = {
    'pumped_mag': 'Pumped-PumpedM',
    'unpumped_mag': 'Unpumped-UnpumpedM',
    'rel_mag': 'pumped_mag/unpumped_mag',
    'abs_mag': 'pumped_mag/unpumped_mag*mean(unpumped_mag)',
}

# name: (scan_list, clist, kwargs for plot_scans, attributes of Evaluation)
SCANS_CASES = {
    'single_nobin': ([1], ['abs_mag'], {}, {}),
    'single_grid': ([1], ['abs_mag'], {'xgrid': np.r_[-10:50:1]}, {}),
    'avg_prop': ([1, 2, 3, 4, 5, 6], ['abs_mag'], {'xgrid': np.r_[-10:50:0.1]}, {}),
    'avg_noprop': ([1, 2, 3, 4, 5, 6], ['abs_mag'], {'xgrid': np.r_[-10:50:0.1]},
                   {'propagate_errors': False}),
    'poisson': ([1, 2], ['Pumped', 'Unpumped/Pumped'], {'xgrid': np.r_[-10:50:5]},
                {'statistic_type': 'poisson'}),
    'norm2one_err': ([1, 2], ['abs_mag', 'Unpumped'],
                     {'xgrid': np.r_[-10:50:2], 'norm2one': True, 'yerr': 'err',
                      'xerr': 'err'}, {'t0': 0}),
    'multi': ([3, 4], ['Pumped-PumpedM', 'Unpumped', 'rel_mag'],
              {'xgrid': np.r_[-5:20:0.5]}, {}),
    # v1 cannot apply numpy functions to propagated errors (uncertainties)
    'math_noprop': ([3, 4], ['sqrt(abs(Pumped))', 'exp(Unpumped/max(Unpumped))'],
                    {'xgrid': np.r_[-5:20:0.5]}, {'propagate_errors': False}),
    # v1 fails for binning=False with more than one scan
    'nobinning': ([1], ['abs_mag'], {'binning': False}, {}),
    'filter': ([1, 2], ['abs_mag'], {'xgrid': np.r_[-10:50:1]},
               {'apply_data_filter': True, 'data_filters': ['delay > 0', 'Pumped > 0']}),
    'xcol_expr': ([2], ['abs_mag'], {'xgrid': np.r_[-20:100:4]}, {'xcol': 'delay*2'}),
}

SEQUENCE = [([1], 'a'), ([2, 3], 'b'), ([4, 5, 6], 'c')]


def new_eval(source, attrs):
    ev = ped.Evaluation(source)
    ev.cdef = dict(CDEF)
    ev.xcol = 'delay'
    for key, value in attrs.items():
        setattr(ev, key, value)
    return ev


def main(out_file):
    ref = {}
    with tempfile.TemporaryDirectory() as tmp:
        spec = ped.io.Spec(file_name='sardana_spec.spec', file_path='example_data/',
                           use_nexus=True, force_overwrite=True, nexus_file_path=tmp,
                           read_and_forget=True)
        for case, (scan_list, clist, kwargs, attrs) in SCANS_CASES.items():
            ev = new_eval(spec, attrs)
            ev.clist = clist
            y, x, yerr, xerr, name = ev.plot_scans(scan_list, skip_plot=True, **kwargs)
            ref[f'{case}/x'] = x
            ref[f'{case}/xerr'] = xerr
            ref[f'{case}/name'] = name
            for counter in clist:
                ref[f'{case}/y/{counter}'] = y[counter]
                ref[f'{case}/yerr/{counter}'] = yerr[counter]

        # scan sequence
        ev = new_eval(spec, {})
        ev.clist = ['abs_mag', 'Unpumped']
        seq_data, parameters, names, labels = ev.plot_scan_sequence(
            SEQUENCE, xgrid=np.r_[-10:50:0.5], skip_plot=True, sequence_type='text')
        for key, values in seq_data.items():
            for i, value in enumerate(values):
                ref[f'sequence/{key}/{i}'] = value
        ref['sequence/names'] = np.array(names)
        ref['sequence/labels'] = np.array(labels)

        # fit of a sequence
        mod = lf.Model(step_exp)
        pars = lf.Parameters()
        pars.add('mu', value=0)
        pars.add('tau', value=1, min=0)
        pars.add('A', value=-0.001)
        pars.add('offset', value=0.002)
        ev.clist = ['abs_mag']
        res, parameters, _ = ev.fit_scan_sequence(
            SEQUENCE, mod, pars, xgrid=np.r_[-10:50:0.5], select='x2plot < 40',
            sequence_type='text')
        for key in ['mu', 'tau', 'A', 'offset', 'muErr', 'tauErr', 'AErr', 'offsetErr',
                    'chisqr', 'redchi', 'CoM', 'int']:
            ref[f'fit/abs_mag/{key}'] = np.asarray(res['abs_mag'][key], dtype=float)

        # raw data of the sources
        data, meta = spec.get_scan_data(1)
        for key in data.dtype.names:
            ref[f'raw_spec/{key}'] = np.asarray(data[key])
        pal = ped.io.PalH5(name='pal', file_name='{0:07d}',
                           file_path='example_data/example_files_pal', use_nexus=True,
                           force_overwrite=True, nexus_file_path=tmp)
        data, meta = pal.get_scan_data(40)
        for key in data.dtype.names:
            ref[f'raw_pal/{key}'] = np.asarray(data[key])

    np.savez_compressed(out_file, **ref)
    print(f'saved {len(ref)} arrays to {out_file}')


if __name__ == '__main__':
    main(sys.argv[1])

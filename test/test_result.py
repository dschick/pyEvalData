#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Tests of the Result container."""
import numpy as np
import pytest
import xarray as xr

from pyEvalData import Result


@pytest.fixture
def result():
    res = Result('test', attrs={'scan_list': [1, 2]})
    res.add_coord('delay', np.arange(3.0))
    res.add_coord('delay_err', np.zeros(3), dims=('delay',))
    res.add('signal', np.ones(3), dims=('delay',))
    res.add('image', np.ones((3, 2)), dims=('delay', 'pixel'))
    res.add('total', 6.0)
    return res


def test_access(result):
    np.testing.assert_array_equal(result['signal'], np.ones(3))
    assert isinstance(result['signal'], np.ndarray)
    np.testing.assert_array_equal(result.delay, np.arange(3.0))
    assert result.total == 6.0
    assert result.get('missing', 1) == 1
    assert 'delay' in result and 'signal' in result and 'missing' not in result
    with pytest.raises(KeyError, match='not part of the result'):
        result['missing']
    with pytest.raises(AttributeError):
        result.missing
    assert 'signal' in dir(result)


def test_data_and_coords(result):
    assert result.keys() == ['signal', 'image', 'total']
    assert len(result) == 3
    assert set(result.data) == {'signal', 'image', 'total'}
    assert set(result.coords) == {'delay', 'delay_err'}
    assert [name for name, _ in result.items()] == result.keys()
    assert len(result.values()) == 3
    assert result.dims('image') == ('delay', 'pixel')
    assert result.dims('delay_err') == ('delay',)
    assert result.dims('total') == ()


def test_metadata(result):
    assert result.title == 'test'
    assert result.attrs['scan_list'] == [1, 2]


def test_name_conflicts(result):
    with pytest.raises(KeyError):
        result.add('delay', np.ones(3), dims=('delay',))
    with pytest.raises(KeyError):
        result.add_coord('signal', np.ones(3))


def test_no_unpacking(result):
    with pytest.raises(TypeError, match='cannot be iterated'):
        a, b, c = result
    with pytest.raises(TypeError):
        list(result)


def test_select(result):
    sel = result.select('signal')
    assert sel.keys() == ['signal']
    assert set(sel.coords) == {'delay', 'delay_err'}
    assert sel.title == 'test'


def test_xarray(result):
    ds = result.to_xarray()
    assert isinstance(ds, xr.Dataset)
    assert ds.attrs['title'] == 'test'
    # a copy
    ds['signal'][:] = 0
    np.testing.assert_array_equal(result['signal'], np.ones(3))
    res = Result.from_xarray(ds)
    assert res.keys() == ['signal', 'image', 'total']
    assert res.title == 'test'
    np.testing.assert_array_equal(res['signal'], np.zeros(3))
    assert Result('new', dataset=ds).title == 'new'


def test_repr(result):
    text = repr(result)
    assert text.startswith('Result: test')
    for name in ['delay', 'delay_err', 'signal', 'image', 'total', 'delay, pixel']:
        assert name in text
    assert '<table>' in result._repr_html_()

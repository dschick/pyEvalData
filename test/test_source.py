#!/usr/bin/env python
# -*- coding: utf-8 -*-
import numpy as np
import pytest


@pytest.mark.parametrize('mysource, sname, scan_num, scan_delay',
                         [
                          ('source_spec', 'example_file_spec.spec', 1, -0.998557475),
                          ('source_pal', 'pal_file', 40, -33)
                         ])
def test_source(mysource, sname, scan_num, scan_delay, request):

    s = request.getfixturevalue(mysource)
    assert s.name == sname
    assert s.get_scan(scan_num).meta['number'] == scan_num
    assert s.get_scan(scan_num).data['delay'][0] == pytest.approx(scan_delay)


def test_scan_list_numpy_array(source_spec, monkeypatch):
    monkeypatch.setattr(source_spec, 'update_before_read', True)
    scans = source_spec.get_scan_list(np.array([1, 1]), read_data=False)
    assert [scan.meta['number'] for scan in scans] == [1, 1]

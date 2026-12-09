import pickle

import numpy as np
import pytest

from lisatools.reftemplate import NativeKnotGrid


def test_native_subset_and_edge_duration():
    times = np.array([0., .1, .2, .5, 1., 3., 6., 9., 10., 14., 14.5, 15.])
    selector = NativeKnotGrid(4, edge_seconds=.5)
    np.testing.assert_array_equal(selector(times, None, None), times[[0, 1, 2, 3, 4, 8, 10, 11]])
    assert pickle.loads(pickle.dumps(selector)) == selector
    np.testing.assert_array_equal(NativeKnotGrid(1)(times, None, None), times)
    np.testing.assert_array_equal(NativeKnotGrid(32)(times, None, None), times[[0, 1, -2, -1]])


@pytest.mark.parametrize("stride,edge", [(0, 0), (1.5, 0), (True, 0), (2, -1), (2, np.inf)])
def test_invalid_density(stride, edge):
    with pytest.raises(ValueError):
        NativeKnotGrid(stride, edge_seconds=edge)

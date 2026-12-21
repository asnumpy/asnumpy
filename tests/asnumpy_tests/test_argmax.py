# *****************************************************************************
# Copyright (c) 2025 AISS Group at Harbin Institute of Technology. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# *****************************************************************************

import numpy as np
import pytest

import asnumpy as ap


@pytest.mark.parametrize("axis", [None, 0, 1, -1])
@pytest.mark.parametrize("keepdims", [False, True])
@pytest.mark.parametrize(
    "dtype", [np.float16, np.float32, np.float64, np.int32, np.int64, np.bool_]
)
def test_argmax_axis_and_ties(axis, keepdims, dtype, monkeypatch):
    a = np.array([[3, 1, 3, 1], [3, 4, 4, 2]], dtype=dtype)
    expected = np.argmax(a, axis=axis, keepdims=keepdims)
    x = ap.asarray(a)
    with monkeypatch.context() as guard:
        if expected.ndim:
            guard.setattr(ap.ndarray, "to_numpy", lambda *_: pytest.fail("unexpected readback"))
        guard.setattr(np, "argmax", lambda *_, **kw: pytest.fail("unexpected host reduction"))
        actual = ap.argmax(x, axis=axis, keepdims=keepdims)
    assert actual.dtype == np.intp
    if expected.ndim:
        assert isinstance(actual, ap.ndarray)
        np.testing.assert_array_equal(actual.to_numpy(), expected)
    else:
        assert isinstance(actual, np.intp)
        assert actual == expected


@pytest.mark.parametrize("dtype", [np.float16, np.float32, np.float64])
def test_argmax_nan_and_infinities(dtype):
    a = np.array([[1, np.nan, np.nan], [np.inf, 0, -np.inf]], dtype=dtype)
    np.testing.assert_array_equal(ap.argmax(a, axis=1).to_numpy(), np.argmax(a, axis=1))


def test_argmax_empty_and_scalar():
    x = ap.asarray(np.empty((2, 0), dtype=np.float32))
    assert ap.argmax(x, axis=0).shape == (0,)
    with pytest.raises(ValueError, match="empty"):
        ap.argmax(x, axis=-1)
    with pytest.raises(ValueError, match="empty"):
        ap.argmax(x)
    with pytest.raises(np.exceptions.AxisError):
        ap.argmax(x, axis=2)
    assert ap.argmax(np.float32(3)) == 0
    with pytest.raises(NotImplementedError):
        ap.argmax(x, out=x)


def test_argmax_double_nan_and_finite_slices(monkeypatch):
    a = np.ones((3, 8191), dtype=np.float64)
    a[0, -4:] = np.nan
    a[1, 25:27] += 1e-13
    a[1, 49:51] -= 1e-13
    a[2, :] = np.nan
    x = ap.asarray(a)
    with monkeypatch.context() as guard:
        guard.setattr(ap.ndarray, "to_numpy", lambda *_: pytest.fail("unexpected readback"))
        result = ap.argmax(x, axis=-1, keepdims=True)
    np.testing.assert_array_equal(result.to_numpy(), np.argmax(a, axis=-1, keepdims=True))
    assert ap.argmax(x) == np.argmax(a)

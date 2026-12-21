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


@pytest.mark.parametrize("dtype", [np.float16, np.float32, np.int32, np.int64, np.uint8, np.bool_])
@pytest.mark.parametrize("axis,n", [(0, 1), (-1, 2), (1, 0), (1, 5)])
def test_diff_on_device(dtype, axis, n, monkeypatch):
    a = np.array([[0, 1, 3, 1], [2, 1, 0, 4]], dtype=dtype)
    x = ap.asarray(a)
    with monkeypatch.context() as guard:
        guard.setattr(ap.ndarray, "to_numpy", lambda *_: pytest.fail("unexpected readback"))
        guard.setattr(np, "diff", lambda *_: pytest.fail("unexpected host difference"))
        result = ap.diff(x, n, axis)
    assert result.dtype == a.dtype
    np.testing.assert_array_equal(result.to_numpy(), np.diff(a, n, axis))


def test_diff_boundaries():
    a = np.arange(6, dtype=np.float32).reshape(2, 3)
    end = np.array([[7], [8]], dtype=np.float32)
    expected = np.diff(a, prepend=np.float32(2), append=end)
    result = ap.diff(ap.asarray(a), prepend=np.float32(2), append=ap.asarray(end))
    np.testing.assert_array_equal(result.to_numpy(), expected)


def test_diff_empty_and_invalid():
    assert ap.diff(np.empty((0, 3), np.float32)).shape == (0, 2)
    with pytest.raises(ValueError):
        ap.diff(1)
    with pytest.raises(ValueError):
        ap.diff([1, 2], n=-1)
    with pytest.raises(np.exceptions.AxisError):
        ap.diff([1, 2], axis=2)


@pytest.mark.parametrize("dtype", [np.float64, np.complex64, np.complex128])
def test_diff_preserves_wide_elements(dtype):
    a = np.array([[1 + 2**-36, -0.0, -3.5], [2**35, 7.25, 0.0]], dtype=dtype)
    if np.issubdtype(dtype, np.complexfloating):
        a.imag = [[3, 2, -1], [4, -2, 9]]
    for axis in (0, 1):
        expected = np.diff(a, axis=axis)
        actual = ap.diff(ap.asarray(a), axis=axis)
        assert actual.dtype == expected.dtype
        np.testing.assert_array_equal(actual.to_numpy(), expected)


@pytest.mark.parametrize("value", [np.float16(1.5), np.complex64(3 - 2j), np.array(2.0), True])
def test_diff_scalar_boundaries(value, monkeypatch):
    a = np.arange(6).reshape(2, 3).astype(np.asarray(value).dtype)
    x, end = ap.asarray(a), ap.asarray(value)
    with monkeypatch.context() as guard:
        guard.setattr(ap.ndarray, "to_numpy", lambda *_: pytest.fail("unexpected readback"))
        result = ap.diff(x, prepend=value, append=end)
    expected = np.diff(a, prepend=value, append=value)
    assert result.dtype == expected.dtype
    np.testing.assert_array_equal(result.to_numpy(), expected)

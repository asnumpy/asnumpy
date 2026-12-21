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


@pytest.mark.parametrize("axis", [None, 0, -1, (0, 2), (2, 0), ()])
@pytest.mark.parametrize("keepdims", [False, True])
@pytest.mark.parametrize("dtype", [np.float16, np.float32, np.float64, np.int32])
def test_std_device_reduction(axis, keepdims, dtype, monkeypatch):
    a = np.arange(24, dtype=dtype).reshape(2, 3, 4)
    expected = np.std(a, axis=axis, keepdims=keepdims)
    x = ap.asarray(a)
    with monkeypatch.context() as guard:
        if expected.ndim:
            guard.setattr(ap.ndarray, "to_numpy", lambda *_: pytest.fail("unexpected readback"))
        guard.setattr(np, "std", lambda *args, **kw: pytest.fail("unexpected host std"))
        result = ap.std(x, axis=axis, keepdims=keepdims)
    assert result.dtype == expected.dtype
    assert result.shape == expected.shape
    if expected.ndim:
        assert isinstance(result, ap.ndarray)
        result = result.to_numpy()
    else:
        assert isinstance(result, np.floating)
    tol = {np.dtype(np.float16): 2e-3, np.dtype(np.float32): 1e-5, np.dtype(np.float64): 1e-12}[
        expected.dtype
    ]
    np.testing.assert_allclose(result, expected, rtol=tol, atol=tol)


@pytest.mark.parametrize("ddof", [-1, 0, 1, 2])
def test_std_correction(ddof):
    x = np.array([3, 5, 8, 13], np.int32)
    np.testing.assert_allclose(
        ap.std(x, ddof=ddof, dtype=np.float32), np.std(x, ddof=ddof, dtype=np.float32), rtol=1e-5
    )


def test_std_empty_and_invalid():
    with pytest.warns(RuntimeWarning):
        result = ap.std(np.empty((0, 3), np.float32), axis=0)
    assert np.isnan(result.to_numpy()).all()
    with pytest.raises(ValueError):
        ap.std(np.ones((2, 2), np.float32), axis=(1, -1))
    with pytest.raises(np.exceptions.AxisError):
        ap.std([1, 2], axis=2)


@pytest.mark.parametrize("values", [[2, 2], [1, 3]])
def test_std_no_degrees_of_freedom(values):
    a = np.array(values, np.float32)
    with pytest.warns(RuntimeWarning):
        actual = ap.std(a, ddof=2)
    with pytest.warns(RuntimeWarning):
        expected = np.std(a, ddof=2)
    np.testing.assert_equal(actual, expected)


def test_std_preserves_double_precision():
    a = np.array([2**40, 2**40 + 1, 2**40 + 2], np.float64)
    np.testing.assert_allclose(ap.std(a), np.std(a), rtol=1e-12)

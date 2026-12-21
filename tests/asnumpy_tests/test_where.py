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


@pytest.mark.parametrize(
    "condition",
    [
        np.array([[True], [False]]),
        np.array([[0], [2]], np.int32),
        np.array(True),
        np.empty((0, 1), dtype=bool),
    ],
)
@pytest.mark.parametrize("dtype", [np.float16, np.float32, np.int32, np.int64])
def test_where_selection(condition, dtype, monkeypatch):
    a = np.arange(3, dtype=dtype)
    expected = np.where(condition, a, -1)
    mask, x = ap.asarray(condition), ap.asarray(a)
    with monkeypatch.context() as guard:
        guard.setattr(ap.ndarray, "to_numpy", lambda *_: pytest.fail("unexpected readback"))
        guard.setattr(np, "where", lambda *_: pytest.fail("unexpected host selection"))
        result = ap.where(mask, x, -1)
    assert result.dtype == expected.dtype
    np.testing.assert_array_equal(result.to_numpy(), expected)


@pytest.mark.parametrize(
    "mask",
    [
        np.array([True, False, True]),
        np.array([[0, 1, 0], [2, 0, 1]]),
        np.zeros((2, 3), bool),
        np.empty((0, 3), bool),
        np.ones((2, 2, 2), bool),
    ],
)
def test_where_indices(mask, monkeypatch):
    x = ap.asarray(mask)
    with monkeypatch.context() as guard:
        guard.setattr(ap.ndarray, "to_numpy", lambda *_: pytest.fail("unexpected readback"))
        result = ap.where(x)
    assert isinstance(result, tuple)
    assert len(result) == mask.ndim
    for actual, expected in zip(result, np.where(mask), strict=True):
        assert actual.dtype == np.intp
        np.testing.assert_array_equal(actual.to_numpy(), expected)


def test_where_mixed_and_invalid():
    x = np.array([1, 2], np.float16)
    y = np.array([3, 4], np.float32)
    result = ap.where([True, False], x, y)
    assert result.dtype == np.float32
    np.testing.assert_array_equal(result.to_numpy(), [1, 4])
    with pytest.raises(ValueError):
        ap.where([True], x)
    with pytest.raises(TypeError, match="object"):
        ap.where([True], None, None)
    with pytest.raises(ValueError):
        ap.where([True, False, False], x, y)


@pytest.mark.parametrize("dtype", [np.complex64, np.complex128])
def test_where_complex_condition(dtype):
    a = np.array([0, 2j, 0, -1, np.nan], dtype=dtype)
    mask = ap.asarray(a)
    np.testing.assert_array_equal(ap.where(mask, a, 1).to_numpy(), np.where(a, a, 1))
    np.testing.assert_array_equal(ap.where(mask)[0].to_numpy(), np.where(a)[0])

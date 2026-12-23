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
    "dtype",
    [
        np.bool_,
        np.uint8,
        np.uint16,
        np.uint32,
        np.uint64,
        np.int16,
        np.int32,
        np.int64,
        np.float16,
        np.float32,
        np.float64,
        np.complex64,
        np.complex128,
    ],
)
@pytest.mark.parametrize("k", [-2, 0, 1])
@pytest.mark.parametrize("shape", [(5,), (4, 3)])
def test_diag_device(dtype, k, shape, monkeypatch):
    a = np.arange(np.prod(shape)).astype(dtype).reshape(shape)
    if np.issubdtype(dtype, np.complexfloating):
        a.imag = a.real + 2
    if dtype == np.uint64:
        a += np.uint64(2**63)
    if dtype == np.float64:
        a += 2**-35
    expected = np.diag(a, k)
    x = ap.ndarray.from_numpy(a)
    with monkeypatch.context() as guard:
        guard.setattr(ap.ndarray, "to_numpy", lambda *_: pytest.fail("unexpected readback"))
        guard.setattr(np, "diag", lambda *_: pytest.fail("unexpected host diagonal"))
        result = ap.diag(x, np.int64(k))
    assert result.dtype == a.dtype
    np.testing.assert_array_equal(result.to_numpy(), expected)
    np.testing.assert_array_equal(x.to_numpy(), a)


@pytest.mark.parametrize(
    "shape,k",
    [
        ((0,), 0),
        ((0,), -3),
        ((0, 3), 1),
        ((4, 0), -1),
        ((2, 3), -2),
        ((2, 3), 3),
        ((2, 3), -(2**63)),
    ],
)
def test_diag_empty(shape, k):
    a = np.empty(shape, np.float32)
    result = ap.diag(a, k)
    # NumPy's offset converter may reject values outside the C int range.
    expected = np.empty(0, a.dtype) if k == -(2**63) else np.diag(a, k)
    np.testing.assert_array_equal(result.to_numpy(), expected)


def test_diag_rank_and_offset():
    with pytest.raises(ValueError):
        ap.diag(1)
    with pytest.raises(ValueError):
        ap.diag(np.zeros((2, 2, 2)))
    with pytest.raises(TypeError):
        ap.diag([1, 2], 0.5)
    with pytest.raises(OverflowError):
        ap.diag([1], -(2**63))
    a = np.arange(12).reshape(3, 4).T
    np.testing.assert_array_equal(np.diag(ap.ndarray.from_numpy(a)).to_numpy(), np.diag(a))

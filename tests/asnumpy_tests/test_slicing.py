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
        np.int8,
        np.uint16,
        np.uint32,
        np.uint64,
        np.int64,
        np.float16,
        np.float32,
        np.float64,
        np.complex64,
        np.complex128,
    ],
)
@pytest.mark.parametrize(
    "key",
    [
        np.s_[::-1],
        np.s_[3:0:-2, 1::2],
        np.s_[::-2, ::-1],
        np.s_[..., ::-1],
        np.s_[2, 4::-2],
        np.s_[1:, -1],
        np.s_[1:4:2, 1:6:3],
        np.s_[8:1],
        np.s_[1:1:-1],
    ],
)
def test_slice_device(dtype, key, monkeypatch):
    a = (np.arange(35).reshape(5, 7) % 13).astype(dtype)
    if a.dtype.kind == "c":
        a.imag = a.real + 2
    if dtype is np.uint64:
        a += np.uint64(2**63)
    x = ap.ndarray.from_numpy(a)
    with monkeypatch.context() as guard:
        guard.setattr(ap.ndarray, "to_numpy", lambda *_: pytest.fail("unexpected input readback"))
        result = x[key]
    assert result.shape == a[key].shape
    assert result.dtype == a.dtype
    np.testing.assert_array_equal(result.to_numpy(), a[key])
    np.testing.assert_array_equal(x.to_numpy(), a)


def test_slice_chained_and_offset():
    a = np.arange(42).reshape(6, 7)
    x = ap.ndarray.from_numpy(a)
    result = x[1:5][::-1][:2]
    np.testing.assert_array_equal(x[1][::-1].to_numpy(), a[1][::-1])
    np.testing.assert_array_equal(x[::-1][0, 1].to_numpy(), a[-1, 1])
    del x
    np.testing.assert_array_equal(result.to_numpy(), a[1:5][::-1][:2])


@pytest.mark.parametrize("shape", [(0,), (2, 0, 4), (1,), (5,)])
def test_slice_empty_and_clipped(shape):
    a = np.zeros(shape, np.float32)
    x = ap.ndarray.from_numpy(a)
    for s in (slice(None, None, -1), slice(-10, 12), slice(10**40, -(10**40), -(10**40))):
        np.testing.assert_array_equal(x[s].to_numpy(), a[s])


def test_slice_validation():
    x = ap.ndarray.from_numpy(np.arange(6).reshape(2, 3))
    with pytest.raises(ValueError, match="step"):
        x[::0]
    with pytest.raises(IndexError):
        x[0, 0, :]
    with pytest.raises(IndexError):
        x[..., ...]
    with pytest.raises(IndexError):
        x[2, ::-1]
    with pytest.raises(TypeError):
        x[True, :]
    with pytest.raises(TypeError):
        x[[1], :]
    with pytest.raises(ValueError):
        x._slice([(0, 1, 2), (1, -2, 3)])


@pytest.mark.parametrize("shape", [(3, 2, 2, 2, 2, 2, 2, 2), (2, 3, 2, 2, 2, 2, 2, 2, 2)])
def test_high_rank_slice(shape):
    a = np.arange(np.prod(shape)).reshape(shape).astype(np.complex128)
    a.imag = a.real + 1
    x = ap.ndarray.from_numpy(a)
    for key in (np.s_[::-1, ..., ::-1], np.s_[1::2, ::-1, ...], np.s_[::-1, ...]):
        np.testing.assert_array_equal(x[key].to_numpy(), a[key])

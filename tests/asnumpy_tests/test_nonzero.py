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
        np.int8,
        np.int16,
        np.int32,
        np.int64,
        np.uint8,
        np.uint16,
        np.uint32,
        np.uint64,
        np.float16,
        np.float32,
        np.float64,
        np.bool_,
        np.complex64,
        np.complex128,
    ],
)
@pytest.mark.parametrize("shape", [(24,), (4, 6), (2, 3, 4)])
def test_nonzero_coordinates(dtype, shape, monkeypatch):
    a = np.arange(24).reshape(shape).astype(dtype)
    a.flat[1::3] = 0
    if a.dtype.kind in "fc":
        a.flat[4] = np.nan
        a.flat[7] = -0.0
    if a.dtype.kind == "c":
        a.flat[1] = 2j
    x = ap.ndarray.from_numpy(a)
    expected = np.nonzero(a)
    with monkeypatch.context() as guard:
        guard.setattr(ap.ndarray, "to_numpy", lambda *_: pytest.fail("unexpected readback"))
        guard.setattr(np, "nonzero", lambda *a, **kw: pytest.fail("unexpected host nonzero"))
        result = ap.nonzero(x)
    assert isinstance(result, tuple)
    assert len(result) == a.ndim
    for coord, ref in zip(result, expected, strict=True):
        assert coord.dtype == np.intp
        np.testing.assert_array_equal(coord.to_numpy(), ref)


@pytest.mark.parametrize(
    "a",
    [
        np.empty(0, dtype=np.complex64),
        np.empty((2, 0, 4), dtype=np.complex128),
        np.empty((2, 0, 3)),
        np.zeros((3, 4)),
        np.ones((4, 1)),
        np.array([0, 2**62, 0]),
        np.array([0.0, np.inf, -np.inf, 2.0**-100]),
    ],
)
def test_nonzero_numpy_dispatch(a):
    result = np.nonzero(ap.ndarray.from_numpy(a))
    for item, expected in zip(result, np.nonzero(a), strict=True):
        np.testing.assert_array_equal(item.to_numpy(), expected)


def test_nonzero_invalid_scalar():
    with pytest.raises(ValueError, match="0d"):
        ap.nonzero(1)

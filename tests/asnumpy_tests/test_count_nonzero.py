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


@pytest.mark.parametrize("axis", [None, -1, 0, (2, 0), ()])
@pytest.mark.parametrize("keepdims", [False, True])
@pytest.mark.parametrize("dtype", [np.int32, np.float32, np.complex128, np.bool_])
def test_count_nonzero_device(axis, keepdims, dtype, monkeypatch):
    a = np.arange(24).reshape(2, 3, 4).astype(dtype)
    a[:, 1, ::2] = 0
    if dtype is np.complex128:
        a[0, 0, 0] = 2j
        a[1, 1, 0] = np.nan
    expected = np.count_nonzero(a, axis=axis, keepdims=keepdims)
    x = ap.ndarray.from_numpy(a)
    with monkeypatch.context() as guard:
        guard.setattr(
            np, "count_nonzero", lambda *a, **kw: pytest.fail("unexpected host reduction")
        )
        if np.ndim(expected):
            guard.setattr(ap.ndarray, "to_numpy", lambda *_: pytest.fail("unexpected readback"))
        result = ap.count_nonzero(x, axis=axis, keepdims=keepdims)
    if np.ndim(expected):
        assert isinstance(result, ap.ndarray)
        assert result.dtype == np.intp
        np.testing.assert_array_equal(result.to_numpy(), expected)
    else:
        assert type(result) is type(expected)
        assert result == expected


@pytest.mark.parametrize("axis", [None, 0, 1, -1, ()])
@pytest.mark.parametrize("dtype", [np.float64, np.complex128])
def test_count_nonzero_empty(axis, dtype):
    a = np.empty((0, 3), dtype)
    result = ap.count_nonzero(a, axis=axis, keepdims=True)
    np.testing.assert_array_equal(result.to_numpy(), np.count_nonzero(a, axis=axis, keepdims=True))


def test_count_nonzero_scalar_and_validation():
    assert ap.count_nonzero(0) == 0
    assert ap.count_nonzero(1, axis=0) == 1
    assert ap.count_nonzero([0, -1, 256, 2**40]) == 3
    assert ap.count_nonzero([0.0, -0.0, np.inf, -np.inf, np.nan, 2.0**-100]) == 4
    with pytest.raises(ValueError, match="duplicate"):
        ap.count_nonzero(np.ones((2, 3)), axis=(1, -1))
    with pytest.raises(np.exceptions.AxisError):
        ap.count_nonzero(np.ones((2, 3)), axis=2)


@pytest.mark.parametrize(
    "a",
    [
        np.empty(0, dtype=np.complex64),
        np.array(3j),
        np.tile(np.array([0, 2**64 - 1, 2**63], dtype=np.uint64), 1024),
        np.array([np.finfo(np.float64).smallest_subnormal, 0.0, -0.0]),
    ],
)
def test_count_nonzero_scalar_result(a):
    assert ap.count_nonzero(a) == np.count_nonzero(a)

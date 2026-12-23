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
    [np.int8, np.uint8, np.int16, np.int32, np.int64, np.float16, np.float32, np.float64, np.bool_],
)
@pytest.mark.parametrize("axis", [None, 0, -1])
@pytest.mark.parametrize("kind", ["mergesort", "stable"])
def test_argsort_index_order(axis, kind, dtype, monkeypatch):
    a = np.array([[4, 2, 4, 1, 0], [3, 0, 4, 1, 3]], dtype=dtype)
    x = ap.ndarray.from_numpy(a)
    expected = np.argsort(a, axis=axis, kind=kind)
    with monkeypatch.context() as guard:
        guard.setattr(ap.ndarray, "to_numpy", lambda *_: pytest.fail("unexpected readback"))
        guard.setattr(np, "argsort", lambda *a, **kw: pytest.fail("unexpected host sort"))
        result = ap.argsort(x, axis=axis, kind=kind)
    assert result.dtype == np.intp
    np.testing.assert_array_equal(result.to_numpy(), expected)
    np.testing.assert_array_equal(x.to_numpy(), a)


@pytest.mark.parametrize("dtype", [np.float16, np.float32, np.float64])
def test_argsort_nan_and_infinity(dtype):
    a = np.array(
        [np.nan, -np.inf, 4, 0, np.inf, -np.nan, -0.0, np.nan, np.finfo(dtype).smallest_subnormal],
        dtype=dtype,
    )
    np.testing.assert_array_equal(ap.argsort(a, stable=True).to_numpy(), np.argsort(a, stable=True))


@pytest.mark.parametrize(
    "a",
    [
        np.array([2**52 + 4, 2**52, 2**52 + 1]),
        np.array([1 + 2**-40, 1.0, -1.0]),
        np.empty((0, 3)),
        np.array(2),
    ],
)
def test_argsort_default(a):
    x = ap.ndarray.from_numpy(a)
    np.testing.assert_array_equal(np.argsort(x).to_numpy(), np.argsort(a))


def test_argsort_validation():
    with pytest.raises(np.exceptions.AxisError):
        ap.argsort([1], axis=2)
    with pytest.raises(ValueError):
        ap.argsort([1], kind="stable", stable=True)
    with pytest.raises(ValueError):
        ap.argsort([1], kind="invalid")
    with pytest.raises(ValueError):
        ap.argsort([1], order="name")
    with pytest.raises(TypeError):
        ap.argsort([1j])


@pytest.mark.parametrize(
    "a",
    [
        np.array(
            [
                np.nan,
                -np.inf,
                -0.0,
                np.inf,
                1 + 2**-50,
                -1.0,
                -np.nan,
                -1.0 - 2**-50,
                -2.0,
                1.0,
                0.0,
                np.nextafter(0.0, 1.0),
                -np.nextafter(0.0, 1.0),
            ]
        ),
        np.array([65535, 10, 65534, 1], dtype=np.uint16),
        np.array([2**32 - 1, 10, 2**32 - 2, 1], dtype=np.uint32),
        np.array([2**64 - 1, 2**63, 10, 2**64 - 2, 2**63 - 1, 0, 1, 10], dtype=np.uint64),
        np.array([2**63 - 1, -(2**63), 2**63 - 2, 0, -(2**63) + 1], dtype=np.int64),
        np.tile([0.0, 4.0, -1.0, 4.0, np.nan], 1025),
    ],
)
def test_argsort_exact_keys(a):
    np.testing.assert_array_equal(ap.argsort(a, stable=True).to_numpy(), np.argsort(a, stable=True))

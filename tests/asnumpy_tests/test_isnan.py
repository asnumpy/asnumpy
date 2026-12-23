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


@pytest.mark.parametrize("dtype", [np.float16, np.float32, np.float64, np.complex64, np.complex128])
def test_isnan_special_values(dtype, monkeypatch):
    a = np.array([[0, -0.0, np.nan], [-np.inf, np.inf, 1.25]], dtype=dtype)
    if np.issubdtype(dtype, np.complexfloating):
        a.imag[1] = [np.nan, 1.0, np.nan]
    expected = np.isnan(a)
    x = ap.ndarray.from_numpy(a)
    with monkeypatch.context() as guard:
        guard.setattr(ap.ndarray, "to_numpy", lambda *_: pytest.fail("unexpected readback"))
        guard.setattr(np, "isnan", lambda *_: pytest.fail("unexpected host classification"))
        result = ap.isnan(x)
    assert result.dtype == np.bool_
    np.testing.assert_array_equal(result.to_numpy(), expected)
    np.testing.assert_array_equal(np.isnan(x).to_numpy(), expected)


@pytest.mark.parametrize(
    "dtype",
    [np.bool_, np.int8, np.int16, np.int32, np.int64, np.uint8, np.uint16, np.uint32, np.uint64],
)
def test_isnan_integral(dtype):
    a = np.array([0, 1, 1], dtype=dtype)
    np.testing.assert_array_equal(ap.isnan(a).to_numpy(), np.isnan(a))


@pytest.mark.parametrize("a", [np.nan, [1.0, np.nan], np.empty((2, 0), np.float64), 4])
def test_isnan_shape_and_dtype(a):
    result = ap.isnan(a, dtype=np.bool_)
    assert isinstance(result, ap.ndarray)
    assert result.shape == np.shape(a)
    np.testing.assert_array_equal(result.to_numpy(), np.isnan(a))
    with pytest.raises(TypeError):
        ap.isnan(a, dtype=np.float32)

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
    "args",
    [(9,), (-3,), (-2, 7), (7, -6, -3), (2, 2), (1, 9, -1), (0.0, 1.0, 0.1), (-1.0, 2.0, 0.25)],
)
@pytest.mark.parametrize("dtype", [None, np.int32, np.int64, np.float16, np.float32, np.float64])
def test_arange_on_device(args, dtype, monkeypatch):
    expected = np.arange(*args, dtype=dtype)
    with monkeypatch.context() as guard:
        guard.setattr(np, "arange", lambda *args, **kwargs: pytest.fail("unexpected host arange"))
        result = ap.arange(*args, dtype=dtype)
    assert isinstance(result, ap.ndarray)
    assert result.dtype == expected.dtype
    np.testing.assert_allclose(
        result.to_numpy(), expected, rtol=1e-3 if dtype == np.float16 else 1e-7, atol=0
    )


def test_arange_large_origin_and_invalid_step():
    start = 2**40 + 1
    np.testing.assert_array_equal(
        ap.arange(start, start + 12, 3).to_numpy(), np.arange(start, start + 12, 3)
    )
    with pytest.raises(ZeroDivisionError):
        ap.arange(0, 5, 0)
    with pytest.raises(ValueError):
        ap.arange(np.nan)


@pytest.mark.parametrize(
    ("args", "dtype"),
    [
        ((np.float32(0), np.float32(0.3), np.float32(0.1)), None),
        ((0, 1, 1e-5), np.float16),
        ((2**35, 2**35 + 100, 5), np.float16),
        ((0.0, 1e-200, 1e200), np.float64),
    ],
)
def test_arange_scalar_precision(args, dtype):
    with np.errstate(over="ignore", invalid="ignore"):
        expected = np.arange(*args, dtype=dtype)
        actual = ap.arange(*args, dtype=dtype)
    assert actual.dtype == expected.dtype
    np.testing.assert_array_equal(actual.to_numpy(), expected)

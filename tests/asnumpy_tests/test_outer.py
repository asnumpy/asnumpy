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


@pytest.mark.parametrize("shape", [(), (0,), (2, 3), (2, 1, 3)])
@pytest.mark.parametrize(
    "a_dtype,b_dtype",
    [
        (np.float32, np.float32),
        (np.float16, np.float32),
        (np.int32, np.int32),
        (np.float64, np.float64),
    ],
)
def test_outer_device_product(shape, a_dtype, b_dtype, monkeypatch):
    a = np.arange(np.prod(shape), dtype=a_dtype).reshape(shape)
    b = np.arange(4, dtype=b_dtype).reshape(2, 2)
    x, y = ap.asarray(a), ap.asarray(b)
    with monkeypatch.context() as guard:
        guard.setattr(ap.ndarray, "to_numpy", lambda *_: pytest.fail("unexpected readback"))
        guard.setattr(np, "outer", lambda *_: pytest.fail("unexpected host outer"))
        result = ap.outer(x, y)
    expected = np.outer(a, b)
    assert result.dtype == expected.dtype
    np.testing.assert_array_equal(result.to_numpy(), expected)


def test_outer_array_like():
    a = np.arange(12, dtype=np.float32).reshape(3, 4).T
    b = np.array([1.5, -1.5], dtype=np.float32)
    np.testing.assert_array_equal(ap.outer(a, b).to_numpy(), np.outer(a, b))

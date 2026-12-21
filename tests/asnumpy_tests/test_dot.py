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


@pytest.mark.parametrize("shape", [(8,), (4, 4)])
@pytest.mark.parametrize("dtype", [np.float16, np.float32])
def test_dot_uses_device_metadata(shape, dtype, monkeypatch):
    a = np.arange(np.prod(shape), dtype=dtype).reshape(shape)
    x = ap.asarray(a)
    with monkeypatch.context() as guard:
        guard.setattr(ap.ndarray, "to_numpy", lambda *_: pytest.fail("unexpected readback"))
        guard.setattr(np, "dot", lambda *_: pytest.fail("unexpected host dot"))
        result = ap.dot(x, x)
    np.testing.assert_array_equal(result.to_numpy(), np.dot(a, a))


def test_dot_retains_double_precision():
    a = np.array([1.0 + 2**-40, -1.0])
    result = ap.dot(ap.asarray(a), ap.asarray(np.ones(2)))
    assert result.dtype == np.float64
    assert result.to_numpy() == 2**-40

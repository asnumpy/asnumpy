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
    "a",
    [
        np.array(False),
        np.array(True),
        np.array([True, False, True]),
        np.empty((2, 0, 3), dtype=bool),
        (np.arange(2 * 3 * 33).reshape(2, 3, 33) % 3 == 0),
    ],
)
def test_invert_boolean_mask(a, monkeypatch):
    x = ap.ndarray.from_numpy(a)
    with monkeypatch.context() as guard:
        guard.setattr(ap.ndarray, "to_numpy", lambda *_: pytest.fail("unexpected mask readback"))
        result = ~x
        again = ~result
    assert result.dtype == np.bool_
    assert result.shape == a.shape
    np.testing.assert_array_equal(result.to_numpy(), ~a)
    np.testing.assert_array_equal(again.to_numpy(), a)
    np.testing.assert_array_equal(x.to_numpy(), a)


def test_invert_predicate():
    a = np.array([0.0, np.nan, np.inf, -np.inf, 1.0], dtype=np.float32)
    result = ~ap.isfinite(ap.ndarray.from_numpy(a))
    np.testing.assert_array_equal(result.to_numpy(), ~np.isfinite(a))


@pytest.mark.parametrize("dtype", [np.int32, np.uint8, np.float32, np.complex64])
def test_invert_does_not_treat_numbers_as_masks(dtype):
    with pytest.raises(TypeError):
        ~ap.ndarray.from_numpy(np.array([0, 1], dtype=dtype))

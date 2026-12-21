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
    "shift,axis",
    [
        (3, None),
        (-1, 0),
        (13, -1),
        ((1, -2), (0, 1)),
        (1, (0, 1)),
        ((2, -1), 1),
        ((1, 3), (0, 0)),
        (0, 1),
    ],
)
@pytest.mark.parametrize("dtype", [np.float32, np.int32, np.int64])
def test_roll_on_device(shift, axis, dtype, monkeypatch):
    a = np.arange(15, dtype=dtype).reshape(3, 5)
    x = ap.asarray(a)
    with monkeypatch.context() as guard:
        guard.setattr(ap.ndarray, "to_numpy", lambda *_: pytest.fail("unexpected readback"))
        guard.setattr(np, "roll", lambda *_: pytest.fail("unexpected host roll"))
        result = ap.roll(x, shift, axis)
    assert result.dtype == a.dtype
    np.testing.assert_array_equal(result.to_numpy(), np.roll(a, shift, axis))
    np.testing.assert_array_equal(x.to_numpy(), a)


def test_roll_empty_and_scalar():
    assert ap.roll(np.empty((0, 2), np.float32), 1, 0).shape == (0, 2)
    assert ap.roll(np.float32(3), -7).to_numpy() == 3


def test_roll_invalid_arguments():
    x = ap.asarray(np.ones((3, 4), np.float32))
    with pytest.raises(np.exceptions.AxisError):
        ap.roll(x, 1, 2)
    with pytest.raises(ValueError):
        ap.roll(x, (1, 2, 3), (0, 1))


@pytest.mark.parametrize("dtype", [np.float64, np.complex64, np.complex128])
def test_roll_preserves_wide_elements(dtype):
    a = np.array([[1 + 2**-36, -0.0, -3.5], [2**35, 7.25, 0.0]], dtype=dtype)
    if np.issubdtype(dtype, np.complexfloating):
        a.imag = [[3, 2, -1], [4, -2, 9]]
    for axis in (0, 1):
        expected = np.roll(a, 1, axis=axis)
        actual = ap.roll(ap.asarray(a), 1, axis=axis)
        assert actual.dtype == expected.dtype
        np.testing.assert_array_equal(actual.to_numpy(), expected)

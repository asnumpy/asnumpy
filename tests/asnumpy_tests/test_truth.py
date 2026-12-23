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


@pytest.mark.parametrize("value", [False, True])
@pytest.mark.parametrize("shape", [(), (1,), (1, 1)])
def test_truth_controls_python_branch(value, shape):
    x = ap.ndarray.from_numpy(np.full(shape, value, dtype=np.bool_))
    assert bool(x) is value
    assert (1 if x else 0) == int(value)
    assert (not x) is (not value)


@pytest.mark.parametrize(
    "value",
    [
        np.int8(0),
        np.int16(-1),
        np.int32(0),
        np.int64(-(2**63)),
        np.uint8(0),
        np.uint16(256),
        np.uint32(0),
        np.uint64(2**63),
        np.float16(-0.0),
        np.float32(np.nan),
        np.float64(np.inf),
        np.finfo(np.float64).smallest_subnormal,
        np.complex64(0j),
        np.complex128(2j),
    ],
)
def test_truth_single_value(value):
    a = np.asarray(value)
    assert bool(ap.ndarray.from_numpy(a)) is bool(a)


@pytest.mark.parametrize("shape", [(0,), (4, 0), (2,), (1, 1, 2)])
@pytest.mark.parametrize("value", [False, True])
def test_truth_ambiguous(shape, value):
    x = ap.ndarray.from_numpy(np.full(shape, value))
    with pytest.raises(ValueError, match="truth value.*ambiguous"):
        bool(x)


def test_truth_of_device_result():
    values = ap.ndarray.from_numpy(np.array(np.inf, dtype=np.float32))
    assert not ap.isfinite(values)
    assert ap.isinf(values)


def test_truth_uses_view_offset():
    a = ap.ndarray.from_numpy(np.array([True, False]))
    assert a[0]
    assert not a[1]

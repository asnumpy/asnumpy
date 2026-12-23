# *****************************************************************************
# Copyright (c) 2025 ISE Group at Harbin Institute of Technology. All Rights Reserved.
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


import operator

import numpy as np

from ._core.sorting import argsort as _argsort
from ._core.sorting import sort as _sort
from ._types import ArrayLike
from .utils import _ensure_ndarray, ndarray


def sort(a: ArrayLike, axis: int | None = -1, stable: bool = False) -> ndarray:
    return ndarray(_sort(a, axis, stable))


def argsort(
    a: ArrayLike,
    axis: int | None = -1,
    kind: str | None = None,
    order=None,
    *,
    stable: bool | None = None,
) -> ndarray:
    """Return device indices that sort an array in ascending order.

    With axis=None, sort in flattened C order. The device supports stable
    and unstable sorting, not selection of a particular sorting algorithm.
    Both 'stable' and 'mergesort' request stable ordering.
    """
    if order is not None:
        raise ValueError("Cannot specify order when the array has no fields")
    if kind is not None and stable is not None:
        raise ValueError("kind and stable cannot be provided together")
    if kind not in (None, "stable", "mergesort", "quicksort", "heapsort"):
        raise ValueError("invalid sort kind")
    x = _ensure_ndarray(a)
    if x.dtype.kind == "c":
        raise TypeError("argsort does not support complex ordering")
    if x.dtype.kind == "b":
        x = x.astype(np.uint8)
    elif x.dtype in (np.uint16, np.uint32):
        x = x.astype(np.int64)
    if axis is not None:
        axis = operator.index(axis)
        ndim = max(x.ndim, 1)
        if not -ndim <= axis < ndim:
            raise np.exceptions.AxisError(axis, ndim=ndim)
    use_stable = bool(stable) or kind in ("stable", "mergesort")
    return ndarray(_argsort(x, axis, use_stable))

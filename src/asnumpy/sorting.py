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

from ._core.sorting import argmax as _argmax
from ._core.sorting import sort as _sort
from ._types import ArrayLike
from .utils import _ensure_ndarray, ndarray


def _arg_reduce(reduce, a, axis, out, keepdims, *, minimum: bool) -> ndarray | np.intp:
    name = "argmin" if minimum else "argmax"
    if out is not None:
        raise NotImplementedError(f"{name} does not support out")
    x = _ensure_ndarray(a)
    if x.dtype.kind == "c":
        raise TypeError(f"{name} does not support complex inputs")
    if x.dtype.kind == "b":
        x = x.astype(np.uint8)
    rank = x.ndim
    flatten = axis is None or rank == 0
    if axis is not None:
        axis = operator.index(axis)
        ndim = max(1, rank)
        if not -ndim <= axis < ndim:
            raise np.exceptions.AxisError(axis, ndim=ndim)
    if flatten:
        x, axis = x.ravel(), 0
    keep_axis = keepdims and not flatten
    result = ndarray(reduce(x, axis, keep_axis))
    if x.dtype == np.float64 and 0 not in x.shape:
        # The double-precision kernel skips NaNs. Reduce a separate byte
        # mask to select the first NaN per slice without reading it back.
        from . import logic

        mask = logic.not_equal(x, x)
        has_nan = logic.any(mask, axis=axis, keepdims=keep_axis).astype(np.int64)
        flags = logic.logical_not(mask) if minimum else mask
        first_nan = ndarray(reduce(flags.astype(np.uint8), axis, keep_axis))
        result = result + has_nan * (first_nan - result)
    if flatten and keepdims and rank:
        return result.reshape((1,) * rank)
    if result.ndim == 0:
        return np.intp(result.to_numpy()[()])
    return result


def sort(a: ArrayLike, axis: int | None = -1, stable: bool = False) -> ndarray:
    return ndarray(_sort(a, axis, stable))


def argmax(
    a: ArrayLike, axis: int | None = None, out=None, *, keepdims: bool = False
) -> ndarray | np.intp:
    """Return indices of the first maximum along an axis, or in C order by default.

    Only a scalar result is copied back to the host. In-place output and
    complex ordering are not supported.
    """
    return _arg_reduce(_argmax, a, axis, out, keepdims, minimum=False)

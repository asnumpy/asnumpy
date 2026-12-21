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


import operator
import warnings
from collections.abc import Sequence

import numpy as np

from ._core.statistics import mean as _mean
from ._core.statistics import std as _std
from ._types import ArrayLike, AxisLike, DTypeLike
from .utils import _convert_dtype, _ensure_ndarray, ndarray


def mean(
    a: ArrayLike,
    axis: AxisLike = None,
    keepdims: bool = False,
    dtype: DTypeLike = None,
) -> ndarray | float:
    if axis is None:
        return _mean(a, _convert_dtype(dtype))  # type: ignore[no-any-return]
    return ndarray(_mean(a, axis, keepdims, _convert_dtype(dtype)))


def std(
    a: ArrayLike,
    axis: AxisLike = None,
    dtype: DTypeLike = None,
    out=None,
    ddof: int = 0,
    keepdims: bool = False,
) -> ndarray | np.floating:
    """Standard deviation over one, several or all axes with integral ddof.

    Array results stay on the device. Scalar results retain the NumPy dtype.
    Complex inputs and in-place output are unsupported.
    """
    if out is not None:
        raise NotImplementedError("std does not support out")
    x = _ensure_ndarray(a)
    if x.dtype.kind == "c":
        raise TypeError("std does not support complex inputs")
    default = np.float64 if x.dtype.kind in "biu" else x.dtype
    target = np.dtype(default if dtype is None else dtype)
    if target.kind != "f":
        raise TypeError("std requires a floating-point dtype")
    ddof = operator.index(ddof)
    if axis is None:
        axes = tuple(range(x.ndim))
    elif isinstance(axis, Sequence):
        axes = tuple(operator.index(i) for i in axis)
    else:
        axes = (operator.index(axis),)
    for i in axes:
        if not -x.ndim <= i < x.ndim:
            raise np.exceptions.AxisError(i, ndim=x.ndim)
    axes = tuple(i % x.ndim for i in axes)
    if len(set(axes)) != len(axes):
        raise ValueError("duplicate value in axis")
    # Reducing no axes computes one deviation per element. Model it as
    # a reduction over a temporary singleton trailing dimension.
    if not axes:
        x = x.reshape((*x.shape, 1))
        axes = (x.ndim - 1,)
        keepdims = False
    count = 1
    for i in axes:
        count *= x.shape[i]
    if ddof >= count:
        warnings.warn("Degrees of freedom <= 0 for slice", RuntimeWarning, stacklevel=2)
    data = x.astype(target, copy=False)
    if target == np.float64 or ddof >= count or count == 0:
        result = _std_from_mean(data, axes, count, ddof, keepdims)
    else:
        result = ndarray(_std(data, axes, ddof, keepdims))
    if result.ndim == 0:
        return target.type(result.to_numpy()[()])
    return result


def _std_from_mean(
    x: ndarray, axes: tuple[int, ...], count: int, ddof: int, keepdims: bool
) -> ndarray:
    """Keep double precision and degenerate reductions on the device.

    aclnnStd does not accept doubles and can return infinity for a constant
    slice with no degrees of freedom. Explicit centering preserves 0 / 0.
    """
    from .array import asarray, full
    from .math import sqrt

    shape = tuple(
        1 if i in axes else size for i, size in enumerate(x.shape) if keepdims or i not in axes
    )
    if 0 in shape:
        return ndarray(shape, x.dtype)
    if count == 0:
        return full(shape, np.nan if ddof >= 0 else 0.0, dtype=np.float32).astype(
            x.dtype, copy=False
        )

    def reduce_mean(value: ndarray) -> ndarray:
        for i in axes:
            value = ndarray(_mean(value, i, True, x.dtype))
        return value

    centered = x - reduce_mean(x)
    variance = reduce_mean(centered * centered)
    if ddof:
        variance = (
            variance * asarray(count, dtype=x.dtype) / asarray(max(0, count - ddof), dtype=x.dtype)
        )
    return sqrt(variance).reshape(shape)

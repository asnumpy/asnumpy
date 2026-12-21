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

import math
import operator

import numpy as np
from loguru import logger

from ._core.array import arange as _arange
from ._core.array import (
    concatenate as _concatenate,
)
from ._core.array import (
    empty as _empty,
)
from ._core.array import (
    empty_like as _empty_like,
)
from ._core.array import (
    expand_dims as _expand_dims,
)
from ._core.array import (
    eye as _eye,
)
from ._core.array import (
    full as _full,
)
from ._core.array import (
    full_like as _full_like,
)
from ._core.array import (
    identity as _identity,
)
from ._core.array import (
    linspace as _linspace,
)
from ._core.array import (
    ones as _ones,
)
from ._core.array import (
    ones_like as _ones_like,
)
from ._core.array import (
    squeeze as _squeeze,
)
from ._core.array import (
    stack as _stack,
)
from ._core.array import (
    zeros as _zeros,
)
from ._core.array import (
    zeros_like as _zeros_like,
)
from ._types import ArrayLike, DTypeLike, ScalarLike, ShapeLike
from .utils import _convert_dtype, _normalize_shape, ndarray


def _transfer_to_device(a: ArrayLike, dtype: DTypeLike, copy: bool) -> ndarray:
    """Convert host or device input, avoiding a device-to-device copy when requested."""
    target_dtype = _convert_dtype(dtype)
    if isinstance(a, ndarray):
        if target_dtype is None or a.dtype == target_dtype:
            return ndarray(a) if copy else a
        return a.astype(target_dtype, copy=copy)

    # A host-to-device transfer necessarily allocates device storage, even when
    # copy=False. np.asarray still avoids an additional host-side copy.
    return ndarray.from_numpy(np.asarray(a, dtype=target_dtype))


@logger.catch(reraise=True)
def array(a: ArrayLike, dtype: DTypeLike = None, copy: bool = True) -> ndarray:
    """Create a device array from host data or another device array."""
    return _transfer_to_device(a, dtype, copy)


@logger.catch(reraise=True)
def asarray(a: ArrayLike, dtype: DTypeLike = None) -> ndarray:
    """Convert input to a device array, reusing device input when possible."""
    return _transfer_to_device(a, dtype, copy=False)


@logger.catch(reraise=True)
def asnumpy(a: ArrayLike) -> np.ndarray:
    """Return input as a NumPy array, copying device data to the host."""
    if isinstance(a, ndarray):
        return a.to_numpy()
    return np.asarray(a)


def get_array_module(*args):
    """Return :mod:`asnumpy` if any argument is a device array, else NumPy."""
    import asnumpy as ap

    if any(isinstance(arg, ndarray) for arg in args):
        return ap
    return np


@logger.catch(reraise=True)
def zeros(shape: ShapeLike, dtype: DTypeLike = None) -> ndarray:
    logger.debug(f"Creating zeros array shape={shape}, dtype={dtype}")
    return ndarray(_zeros(_normalize_shape(shape), _convert_dtype(dtype)))


@logger.catch(reraise=True)
def zeros_like(other: ArrayLike, dtype: DTypeLike = None) -> ndarray:
    logger.debug(f"Creating zeros_like array other={other}, dtype={dtype}")
    return ndarray(_zeros_like(other, _convert_dtype(dtype)))


@logger.catch(reraise=True)
def full(shape: ShapeLike, value: ScalarLike, dtype: DTypeLike = None) -> ndarray:
    logger.debug(f"Creating full array shape={shape}, value={value}, dtype={dtype}")
    return ndarray(_full(_normalize_shape(shape), value, _convert_dtype(dtype)))


@logger.catch(reraise=True)
def full_like(other: ArrayLike, value: ScalarLike, dtype: DTypeLike = None) -> ndarray:
    logger.debug(f"Creating full_like array other={other}, value={value}, dtype={dtype}")
    return ndarray(_full_like(other, value, _convert_dtype(dtype)))


@logger.catch(reraise=True)
def empty(shape: ShapeLike, dtype: DTypeLike = None) -> ndarray:
    logger.debug(f"Creating empty array shape={shape}, dtype={dtype}")
    return ndarray(_empty(_normalize_shape(shape), _convert_dtype(dtype)))


@logger.catch(reraise=True)
def empty_like(prototype: ArrayLike, dtype: DTypeLike = None) -> ndarray:
    logger.debug(f"Creating empty_like array prototype={prototype}, dtype={dtype}")
    return ndarray(_empty_like(prototype, _convert_dtype(dtype)))


@logger.catch(reraise=True)
def eye(n: int, dtype: DTypeLike = None) -> ndarray:
    logger.debug(f"Creating eye array n={n}, dtype={dtype}")
    return ndarray(_eye(n, _convert_dtype(dtype)))


@logger.catch(reraise=True)
def ones(shape: ShapeLike, dtype: DTypeLike = None) -> ndarray:
    logger.debug(f"Creating ones array shape={shape}, dtype={dtype}")
    return ndarray(_ones(_normalize_shape(shape), _convert_dtype(dtype)))


@logger.catch(reraise=True)
def ones_like(other: ArrayLike, dtype: DTypeLike = None) -> ndarray:
    logger.debug(f"Creating ones_like array other={other}, dtype={dtype}")
    return ndarray(_ones_like(other, _convert_dtype(dtype)))


@logger.catch(reraise=True)
def identity(n: int, dtype: DTypeLike = None) -> ndarray:
    logger.debug(f"Creating identity array n={n}, dtype={dtype}")
    return ndarray(_identity(n, _convert_dtype(dtype)))


def arange(start, stop=None, step=1, dtype: DTypeLike = None) -> ndarray:
    """Return evenly spaced values in the half-open interval [start, stop).

    The range length is computed from the original real scalars, before
    casting the start and effective step to the requested dtype.
    """
    if stop is None:
        start, stop = 0, start
    values = (start, stop, step)
    if not all(np.isscalar(x) and np.asarray(x).dtype.kind in "biuf" for x in values):
        raise TypeError("arange requires real scalar arguments")
    if step == 0:
        raise ZeroDivisionError("arange: step must not be zero")
    target = np.dtype(dtype) if dtype is not None else np.result_type(np.intp, *values)
    if target.kind not in "iuf":
        raise TypeError("arange requires an integer or floating-point dtype")
    if all(isinstance(x, (int, np.integer)) for x in values):
        start, stop, step = map(operator.index, values)
        count = len(range(start, stop, step))
    else:
        # Preserve the input scalar precision when computing the length.
        width = (stop - start) / step
        if not math.isfinite(width):
            raise ValueError("arange: cannot compute length")
        count = max(0, math.ceil(width))
        if width == 0 and start != stop and (stop > start) == (step > 0):
            count = 1  # Positive quotient underflowed to zero.

    # Generate exact indices first. Passing rounded floating-point endpoints
    # to the kernel can change the length and lose the final element.
    if count == 0:
        return ndarray((0,), target)
    # NumPy rounds the first two values to the output dtype. It computes
    # later half-precision values in float32, including indices above 65504.
    work = np.dtype(np.float32) if target == np.float16 else target
    first = work.type(target.type(start))
    second = work.type(target.type(start + step)) if count > 1 else first
    delta = second - first if count > 1 else 1
    if not np.isfinite(first) or not np.isfinite(delta):
        # Multiplying a non-finite step by index zero would lose the origin.
        prefix = asarray([first] if count == 1 else [first, second], dtype=target)
        if count <= 2:
            return prefix
        tail = full((count - 2,), float(first + delta), dtype=np.float32)
        return concatenate((prefix, tail.astype(target, copy=False)))
    result = ndarray(_arange(count)).astype(work, copy=False)
    if delta != 1:
        result = result * ndarray.from_numpy(np.asarray(delta, dtype=work))
    if first != 0:
        result = result + ndarray.from_numpy(np.asarray(first, dtype=work))
    return result.astype(target, copy=False)


@logger.catch(reraise=True)
def linspace(
    start: ScalarLike,
    end: ScalarLike,
    steps: int = 50,
    dtype: DTypeLike = None,
) -> ndarray:
    logger.debug(f"Creating linspace array start={start}, end={end}, steps={steps}, dtype={dtype}")
    return ndarray(_linspace(start, end, steps, _convert_dtype(dtype)))


def _as_array_sequence(arrays, func_name: str) -> list:
    """Normalize the array sequence accepted by concatenate/stack.

    NumPy accepts any sequence here, and callers commonly pass a tuple. The
    binding takes a std::vector<NPUArray>, so the elements must already be
    device arrays -- host data is rejected rather than implicitly transferred.
    """
    if isinstance(arrays, ndarray):
        raise TypeError(f"{func_name}: expected a sequence of arrays, got a single ndarray")
    seq = list(arrays)
    if not seq:
        raise ValueError(f"{func_name}: need at least one array")
    for item in seq:
        if not isinstance(item, ndarray):
            raise TypeError(
                f"{func_name}: expected asnumpy ndarray elements, got {type(item).__name__}; "
                "transfer host data with ndarray.from_numpy() first"
            )
    return seq


@logger.catch(reraise=True)
def concatenate(arrays, axis: int = 0) -> ndarray:
    """Join a sequence of arrays along an existing axis."""
    logger.debug(f"Concatenating arrays axis={axis}")
    return ndarray(_concatenate(_as_array_sequence(arrays, "concatenate"), axis))


@logger.catch(reraise=True)
def stack(arrays, axis: int = 0) -> ndarray:
    """Join a sequence of arrays along a new axis."""
    logger.debug(f"Stacking arrays axis={axis}")
    return ndarray(_stack(_as_array_sequence(arrays, "stack"), axis))


@logger.catch(reraise=True)
def vstack(arrays) -> ndarray:
    """Stack arrays in sequence vertically (row wise).

    1-D inputs are promoted to 2-D rows first, matching numpy.vstack, so
    vstack of two (3,) arrays gives (2, 3) rather than (6,).
    """
    seq = _as_array_sequence(arrays, "vstack")
    promoted = [a.reshape((1, a.shape[0])) if a.ndim == 1 else a for a in seq]
    return ndarray(_concatenate(promoted, 0))


@logger.catch(reraise=True)
def hstack(arrays) -> ndarray:
    """Stack arrays in sequence horizontally (column wise).

    1-D inputs concatenate along axis 0, matching numpy.hstack.
    """
    seq = _as_array_sequence(arrays, "hstack")
    axis = 0 if seq[0].ndim == 1 else 1
    return ndarray(_concatenate(seq, axis))


@logger.catch(reraise=True)
def squeeze(a: ndarray, axis=None) -> ndarray:
    """Remove axes of length one from `a`."""
    logger.debug(f"Squeezing array axis={axis}")
    if axis is None:
        axes: list[int] = []
    elif isinstance(axis, int):
        axes = [axis]
    else:
        axes = [int(ax) for ax in axis]
    return ndarray(_squeeze(a, axes))


@logger.catch(reraise=True)
def expand_dims(a: ndarray, axis: int) -> ndarray:
    """Insert a new axis of length one at `axis`."""
    logger.debug(f"Expanding dims axis={axis}")
    return ndarray(_expand_dims(a, axis))

# Copyright 2026 The JAX Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Cumulative reductions (cumsum, cumprod, cummax, cummin) for TensorCore.

The functions in this module are traced with ``lower_fun`` by the Pallas TPU
lowering, so they only use operations that the TensorCore lowering supports.

Moving data along lanes needs a cross-lane unit, which has a long round trip,
while moving data along sublanes or between vregs is cheap. The best algorithm
therefore depends on which axis is scanned, on its length and on the dtype.
``choose_algorithm`` holds all the rules; every algorithm is a separate
function below.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
import math

from jax import lax
from jax._src.pallas.mosaic import primitives as tpu_primitives
from jax._src.typing import Array
import jax.numpy as jnp
import numpy as np

COMBINE_FNS: dict[str, Callable[[Array, Array], Array]] = {
    "sum": lax.add,
    "prod": lax.mul,
    "max": lax.max,
    "min": lax.min,
}

# Thresholds, measured on TPU v7x. Correctness does not depend on them.

# Along lanes, the independent-shift scan rotates every vreg of the operand
# once per lane it moves data by. It is used while
# ``(n - 1) * (vregs per column of lanes)`` is at most this; beyond that,
# transposing to sublanes is faster.
FANOUT_MAX_ROTATIONS = 63
# Along lanes, integer sums use the MXU for rows of at least this many lanes.
# The MXU work grows with the number of bytes in the operand, while the other
# algorithms do a similar amount of work per element whatever its width, so
# 8-bit integers always use the MXU and wider ones only while
# ``rows * bytes per element`` and the total number of bytes are small.
MATMUL_MIN_LANES = 256
MATMUL_MAX_ROW_BYTES = 128
MATMUL_MAX_BYTES = 1 << 18
# Along lanes, with fewer rows than lanes, transposing leaves lanes empty;
# stacking blocks of lanes as rows first is faster for rows of at least this
# many lanes.
LANE_BLOCKS_MIN_LANES = 2048
# Along a major axis, slices of at least this many vregs hide the dependency
# chain of a serial scan, which needs the fewest operations; for smaller
# slices, the shorter chain of a Brent-Kung network is faster.
SERIAL_MIN_VREGS = 2


def choose_algorithm(
    op: str,
    dtype: np.dtype,
    shape: Sequence[int],
    axis: int,
    *,
    bits: int,
    num_sublanes: int,
    num_lanes: int,
) -> str:
  """Returns the name of the algorithm used for a cumulative reduction.

  Args:
    op: One of ``"sum"``, ``"prod"``, ``"max"`` and ``"min"``.
    dtype: The 32-bit dtype the scan is computed in.
    shape: The shape of the operand, with at least two dimensions.
    axis: The (non-negative) axis to scan along.
    bits: The width of the result dtype.
    num_sublanes: The number of sublanes in a vreg.
    num_lanes: The number of lanes in a vreg.
  """
  n = shape[axis]
  if axis == len(shape) - 1:
    rows = math.prod(shape[:-1])
    if (
        op == "sum"
        and jnp.issubdtype(dtype, jnp.integer)
        and n >= MATMUL_MIN_LANES
        and (len(shape) == 2 or shape[-2] % num_sublanes == 0)
    ):
      row_bytes = rows * (bits // 8)
      if bits == 8 or (
          row_bytes <= MATMUL_MAX_ROW_BYTES
          and row_bytes * n <= MATMUL_MAX_BYTES
      ):
        return "matmul"
    column_vregs = math.prod(shape[:-2]) * _cdiv(shape[-2], num_sublanes)
    if (n - 1) * column_vregs <= FANOUT_MAX_ROTATIONS:
      return "fanout"
    if n >= LANE_BLOCKS_MIN_LANES and rows < num_lanes:
      return "lane_blocks"
    return "transpose"
  if axis == len(shape) - 2:
    return "sublane_blocks"
  return _choose_major(
      shape[axis + 1 :], num_sublanes=num_sublanes, num_lanes=num_lanes
  )


def _choose_major(
    slice_shape: Sequence[int], *, num_sublanes: int, num_lanes: int
) -> str:
  """Chooses the algorithm for a major axis, given the shape of a slice."""
  slice_vregs = (
      math.prod(slice_shape[:-2])
      * _cdiv(slice_shape[-2], num_sublanes)
      * _cdiv(slice_shape[-1], num_lanes)
  )
  if slice_vregs >= SERIAL_MIN_VREGS:
    return "serial"
  return "brent_kung"


def _cdiv(a: int, b: int) -> int:
  return -(-a // b)


def identity(op: str, dtype: np.dtype) -> int | float:
  """Returns the identity element of ``op`` for ``dtype``."""
  if op == "sum":
    return 0
  if op == "prod":
    return 1
  if jnp.issubdtype(dtype, jnp.floating):
    return -math.inf if op == "max" else math.inf
  info = np.iinfo(dtype)
  return int(info.min) if op == "max" else int(info.max)


def _pad(x: Array, axis: int, multiple: int, value: int | float) -> Array:
  """Pads ``axis`` of ``x`` with ``value`` to a multiple of ``multiple``."""
  n = x.shape[axis]
  if n % multiple == 0:
    return x
  shape = list(x.shape)
  shape[axis] = multiple - n % multiple
  return lax.concatenate([x, lax.full(shape, value, x.dtype)], axis)


def shift_scan(
    combine: Callable[[Array, Array], Array],
    x: Array,
    *,
    axis: int,
    reverse: bool,
) -> Array:
  """Hillis-Steele scan along a tiled axis (one of the last two).

  Step ``k`` rotates the partial results by ``2**k`` and combines every
  element with the rotated one, except where the rotation wrapped around.
  """
  n = x.shape[axis]
  position = lax.broadcasted_iota(jnp.int32, x.shape, axis)
  shift = 1
  while shift < n:
    if reverse:
      other = tpu_primitives.roll(x, n - shift, axis)
      x = jnp.where(position < n - shift, combine(x, other), x)
    else:
      other = tpu_primitives.roll(x, shift, axis)
      x = jnp.where(position >= shift, combine(other, x), x)
    shift *= 2
  return x


def fanout_scan(
    combine: Callable[[Array, Array], Array],
    x: Array,
    *,
    reverse: bool,
    identity_value: int | float,
    num_lanes: int,
) -> Array:
  """Scan along lanes that only rotates the original input.

  Output ``i`` combines ``x[i - k]`` for ``k = 0, ..., n - 1``. All the
  rotations read ``x``, so they do not wait for each other, and the mask is
  applied to the rotated value before it is combined into the accumulator, so
  the select is not on the accumulator's dependency chain. The cost grows
  linearly with the row length, so this is only used for short rows.
  """
  axis = x.ndim - 1
  n = x.shape[axis]
  # Pad to whole vregs so that each rotation is a single lane rotation.
  x = _pad(x, axis, num_lanes, identity_value)
  padded = x.shape[axis]
  position = lax.broadcasted_iota(jnp.int32, x.shape, axis)
  acc = x
  for k in range(1, n):
    if reverse:
      other = tpu_primitives.roll(x, padded - k, axis)
      valid = position < n - k
    else:
      other = tpu_primitives.roll(x, k, axis)
      valid = position >= k
    acc = combine(
        acc, jnp.where(valid, other, lax.full_like(other, identity_value))
    )
  return lax.slice_in_dim(acc, 0, n, axis=axis)


def serial_scan(
    combine: Callable[[Array, Array], Array],
    x: Array,
    *,
    axis: int,
    reverse: bool,
) -> Array:
  """Scan along a major axis that combines one slice at a time."""
  return _major_scan(combine, x, axis=axis, reverse=reverse, network=False)


def brent_kung_scan(
    combine: Callable[[Array, Array], Array],
    x: Array,
    *,
    axis: int,
    reverse: bool,
) -> Array:
  """Scan along a major axis with a Brent-Kung network.

  Compared with ``serial_scan``, it uses about twice as many operations but
  its dependency chain is only about ``2 * log2(n)`` operations long.
  """
  return _major_scan(combine, x, axis=axis, reverse=reverse, network=True)


def _major_scan(combine, x, *, axis, reverse, network):
  n = x.shape[axis]
  parts = [lax.slice_in_dim(x, i, i + 1, axis=axis) for i in range(n)]
  if reverse:
    parts.reverse()
  if network:
    step = 1
    while step < n:
      for i in range(2 * step - 1, n, 2 * step):
        parts[i] = combine(parts[i - step], parts[i])
      step *= 2
    step = (1 << (n - 1).bit_length()) // 4
    while step:
      for i in range(3 * step - 1, n, 2 * step):
        parts[i] = combine(parts[i - step], parts[i])
      step //= 2
  else:
    for i in range(1, n):
      parts[i] = combine(parts[i - 1], parts[i])
  if reverse:
    parts.reverse()
  return lax.concatenate(parts, axis)


def sublane_blocks_scan(
    combine: Callable[[Array, Array], Array],
    x: Array,
    *,
    reverse: bool,
    identity_value: int | float,
    num_sublanes: int,
    num_lanes: int,
) -> Array:
  """Scan along sublanes in blocks of one vreg.

  Each block of ``num_sublanes`` rows is scanned with ``shift_scan``. The
  total of every block is then scanned across blocks, which only combines
  values at the same position of different vregs, and the total of all the
  preceding blocks is combined into each block.
  """
  axis = x.ndim - 2
  n = x.shape[axis]
  x = _pad(x, axis, num_sublanes, identity_value)
  padded = x.shape[axis]
  if padded == num_sublanes:
    y = shift_scan(combine, x, axis=axis, reverse=reverse)
    return lax.slice_in_dim(y, 0, n, axis=axis)
  num_blocks = padded // num_sublanes
  y = x.reshape(*x.shape[:-2], num_blocks, num_sublanes, x.shape[-1])
  y = shift_scan(combine, y, axis=y.ndim - 2, reverse=reverse)
  last = 0 if reverse else num_sublanes - 1
  totals = lax.slice_in_dim(y, last, last + 1, axis=y.ndim - 2)
  block_axis = y.ndim - 3
  major = _choose_major(
      totals.shape[block_axis + 1 :], num_sublanes=num_sublanes,
      num_lanes=num_lanes,
  )
  totals = _major_scan(
      combine, totals, axis=block_axis, reverse=reverse,
      network=major == "brent_kung",
  )
  # Turn the inclusive scan of the totals into an exclusive one.
  first = lax.full(
      (*totals.shape[:block_axis], 1, *totals.shape[block_axis + 1 :]),
      identity_value,
      totals.dtype,
  )
  if reverse:
    rest = lax.slice_in_dim(totals, 1, num_blocks, axis=block_axis)
    carries = lax.concatenate([rest, first], block_axis)
  else:
    rest = lax.slice_in_dim(totals, 0, num_blocks - 1, axis=block_axis)
    carries = lax.concatenate([first, rest], block_axis)
  y = combine(jnp.broadcast_to(carries, y.shape), y)
  y = y.reshape(*x.shape)
  return lax.slice_in_dim(y, 0, n, axis=axis)


def transpose_scan(
    combine: Callable[[Array, Array], Array],
    x: Array,
    *,
    reverse: bool,
    identity_value: int | float,
    num_sublanes: int,
    num_lanes: int,
) -> Array:
  """Scan along lanes by transposing, scanning along sublanes and back.

  This moves data across lanes only twice. Leading dimensions are merged into
  the rows first (when that does not change the layout), so that the
  transposed rows fill the lanes.
  """
  shape = x.shape
  if x.ndim > 2 and shape[-2] % num_sublanes == 0:
    x = x.reshape(-1, shape[-1])
  y = jnp.swapaxes(x, -1, -2)
  y = sublane_blocks_scan(
      combine, y, reverse=reverse, identity_value=identity_value,
      num_sublanes=num_sublanes, num_lanes=num_lanes,
  )
  return jnp.swapaxes(y, -1, -2).reshape(shape)


def lane_blocks_scan(
    combine: Callable[[Array, Array], Array],
    x: Array,
    *,
    reverse: bool,
    identity_value: int | float,
    num_sublanes: int,
    num_lanes: int,
) -> Array:
  """Scan along long lanes by stacking blocks of lanes as extra rows.

  With few rows, ``transpose_scan`` leaves most lanes empty. Here every block
  of ``num_lanes`` lanes is stacked as extra rows (which only renames vregs),
  so that the transposed operand fills the lanes. After scanning every block
  along sublanes, the block totals are in one row, ordered by block and then
  by row, so the carries between the blocks of a row are found with a short
  rotation scan of that row by multiples of the number of rows.
  """
  shape = x.shape
  n = shape[-1]
  x = _pad(x, x.ndim - 1, num_lanes, identity_value)
  x = _pad(x, x.ndim - 2, num_sublanes, identity_value)
  padded_rows = x.shape[-2]
  x = x.reshape(-1, x.shape[-1])
  rows = x.shape[0]
  num_blocks = x.shape[1] // num_lanes
  stacked = lax.concatenate(
      [
          lax.slice_in_dim(x, b * num_lanes, (b + 1) * num_lanes, axis=1)
          for b in range(num_blocks)
      ],
      0,
  )
  y = sublane_blocks_scan(
      combine, stacked.T, reverse=reverse, identity_value=identity_value,
      num_sublanes=num_sublanes, num_lanes=num_lanes,
  )
  last = 0 if reverse else num_lanes - 1
  totals = lax.slice_in_dim(y, last, last + 1, axis=0)
  # Scan the totals of the blocks of each row, then shift them by one block to
  # get the carries.
  width = totals.shape[1]
  position = lax.broadcasted_iota(jnp.int32, totals.shape, 1)
  shift = rows
  while shift < width:
    if reverse:
      other = tpu_primitives.roll(totals, width - shift, 1)
      totals = jnp.where(
          position < width - shift, combine(totals, other), totals
      )
    else:
      other = tpu_primitives.roll(totals, shift, 1)
      totals = jnp.where(position >= shift, combine(other, totals), totals)
    shift *= 2
  if reverse:
    carries = tpu_primitives.roll(totals, width - rows, 1)
    valid = position < width - rows
  else:
    carries = tpu_primitives.roll(totals, rows, 1)
    valid = position >= rows
  carries = jnp.where(valid, carries, lax.full_like(carries, identity_value))
  y = combine(jnp.broadcast_to(carries, y.shape), y).T
  y = lax.concatenate(
      [
          lax.slice_in_dim(y, b * rows, (b + 1) * rows, axis=0)
          for b in range(num_blocks)
      ],
      1,
  )
  y = y.reshape(*shape[:-2], padded_rows, y.shape[-1])
  y = lax.slice_in_dim(y, 0, shape[-2], axis=y.ndim - 2)
  return lax.slice_in_dim(y, 0, n, axis=y.ndim - 1)


def matmul_sum(
    x: Array,
    *,
    reverse: bool,
    bits: int,
    num_sublanes: int,
    num_lanes: int,
) -> Array:
  """Exact integer cumulative sum along lanes on the MXU.

  The low ``bits`` bits of every element are split into bytes ``d`` (as two's
  complement for signed integers), so that ``x = sum(d[j] << 8 * j)`` modulo
  ``2**bits``. Every byte is an integer in ``[0, 255]`` and is exact in
  bfloat16. For each block of ``num_lanes`` lanes, a matmul with a 0/1 matrix
  ``[T | J]``, where ``T`` is triangular and ``J`` is all ones, gives the
  prefix sums of the bytes within the block and the block total broadcast to
  all lanes. Each of these sums is an integer of at most
  ``255 * num_lanes < 2**24`` (for 128 lanes), so the products and the
  float32 accumulation are exact regardless of the summation order, and so is
  the conversion back to int32. The bytes are then shifted back into place and
  added in uint32 arithmetic, which wraps modulo ``2**32``, and the totals of
  the preceding blocks are added the same way. The low ``bits`` bits of the
  result therefore equal those of the wrapped integer cumulative sum.
  """
  assert 255 * num_lanes < 2**24
  shape = x.shape
  n = shape[-1]
  words = lax.bitcast_convert_type(x.reshape(-1, n), jnp.uint32)
  words = _pad(_pad(words, 1, num_lanes, 0), 0, num_sublanes, 0)
  rows = words.shape[0]
  num_bytes = bits // 8
  digits = lax.concatenate(
      [
          ((words >> (8 * j)) & 0xFF)
          .astype(jnp.int32)
          .astype(jnp.float32)
          .astype(jnp.bfloat16)
          for j in range(num_bytes)
      ],
      0,
  )
  row = lax.broadcasted_iota(jnp.int32, (num_lanes, 2 * num_lanes), 0)
  col = lax.broadcasted_iota(jnp.int32, (num_lanes, 2 * num_lanes), 1)
  in_prefix = (row >= col) if reverse else (row <= col)
  weights = jnp.where((col >= num_lanes) | in_prefix, 1.0, 0.0).astype(
      jnp.bfloat16
  )

  def assemble(sums):
    sums = lax.bitcast_convert_type(sums.astype(jnp.int32), jnp.uint32)
    total = sums[:rows]
    for j in range(1, num_bytes):
      total = total + (sums[j * rows : (j + 1) * rows] << (8 * j))
    return total

  num_blocks = words.shape[1] // num_lanes
  blocks = list(range(num_blocks))
  if reverse:
    blocks.reverse()
  outs: list[Array] = []
  carry = None
  for b in blocks:
    sums = jnp.dot(
        digits[:, b * num_lanes : (b + 1) * num_lanes],
        weights,
        preferred_element_type=jnp.float32,
    )
    prefix = assemble(sums[:, :num_lanes])
    total = assemble(sums[:, num_lanes:])
    if carry is None:
      carry = total
    else:
      prefix = prefix + carry
      carry = carry + total
    outs.append(prefix)
  if reverse:
    outs.reverse()
  y = lax.concatenate(outs, 1)[: math.prod(shape[:-1]), :n]
  return lax.bitcast_convert_type(y, x.dtype).reshape(shape)


def cumulative_reduction(
    op: str,
    x: Array,
    *,
    axis: int,
    reverse: bool,
    bits: int,
    num_sublanes: int,
    num_lanes: int,
    algorithm: str | None = None,
) -> Array:
  """Computes an inclusive cumulative reduction of ``x`` along ``axis``.

  Args:
    op: One of ``"sum"``, ``"prod"``, ``"max"`` and ``"min"``.
    x: The operand, already in the 32-bit dtype the scan is computed in.
    axis: The (non-negative) axis to scan along.
    reverse: Whether to scan from the end.
    bits: The width of the result dtype. Only the low ``bits`` bits of integer
      results are significant.
    num_sublanes: The number of sublanes in a vreg.
    num_lanes: The number of lanes in a vreg.
    algorithm: Overrides ``choose_algorithm``.
  """
  if x.ndim == 1:
    y = cumulative_reduction(
        op, x.reshape(1, -1), axis=1, reverse=reverse, bits=bits,
        num_sublanes=num_sublanes, num_lanes=num_lanes, algorithm=algorithm,
    )
    return y.reshape(-1)
  if algorithm is None:
    algorithm = choose_algorithm(
        op, x.dtype, x.shape, axis, bits=bits, num_sublanes=num_sublanes,
        num_lanes=num_lanes,
    )
  combine = COMBINE_FNS[op]
  identity_value = identity(op, x.dtype)
  match algorithm:
    case "matmul":
      return matmul_sum(
          x, reverse=reverse, bits=bits, num_sublanes=num_sublanes,
          num_lanes=num_lanes,
      )
    case "fanout":
      return fanout_scan(
          combine, x, reverse=reverse, identity_value=identity_value,
          num_lanes=num_lanes,
      )
    case "transpose":
      return transpose_scan(
          combine, x, reverse=reverse, identity_value=identity_value,
          num_sublanes=num_sublanes, num_lanes=num_lanes,
      )
    case "lane_blocks":
      return lane_blocks_scan(
          combine, x, reverse=reverse, identity_value=identity_value,
          num_sublanes=num_sublanes, num_lanes=num_lanes,
      )
    case "shift":
      n = x.shape[axis]
      if axis == x.ndim - 1:
        # Pad to whole vregs so that each rotation is a single lane rotation.
        x = _pad(x, axis, num_lanes, identity_value)
      y = shift_scan(combine, x, axis=axis, reverse=reverse)
      return lax.slice_in_dim(y, 0, n, axis=axis)
    case "sublane_blocks":
      return sublane_blocks_scan(
          combine, x, reverse=reverse, identity_value=identity_value,
          num_sublanes=num_sublanes, num_lanes=num_lanes,
      )
    case "serial":
      return serial_scan(combine, x, axis=axis, reverse=reverse)
    case "brent_kung":
      return brent_kung_scan(combine, x, axis=axis, reverse=reverse)
    case _:
      raise ValueError(f"Unknown algorithm: {algorithm}")

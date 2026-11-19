# Copyright 2026 The TensorFlow Authors. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ==============================================================================
"""A dataset that reads Vortex files."""

import os
import threading

import numpy as np

from tensorflow.python.data.ops import dataset_ops
from tensorflow.python.framework import dtypes
from tensorflow.python.framework import tensor_shape
from tensorflow.python.ops import gen_string_ops
from tensorflow.python.ops import script_ops
from tensorflow.python.ops.ragged import ragged_tensor
from tensorflow.python.util.tf_export import tf_export

# The amount of file data that one unit of work reads. The rows of a unit are read with one scan,
# so a unit must be large enough for the scan to read in parallel, and small enough to shuffle in
# memory and to divide the work among many workers.
_UNIT_NUM_BYTES = 16 << 20

# The number of units that are read at the same time by default. Vortex reads
# each unit with threads of its own, so a few units keep one input pipeline
# busy. In steady state, 4 units gave up to 18% more rows per second than
# AUTOTUNE, which starts with fewer units, and no fewer in any workload.
_NUM_PARALLEL_READS = 4

# The kinds of columns, which set how a column goes from Arrow to a tensor.
_DENSE = "dense"
_RAGGED = "ragged"
_STRING = "string"


# The oldest vortex-data release that this dataset is tested with.
_MIN_VORTEX_VERSION = "0.94.0"


def _require_vortex():
  try:
    import vortex  # pylint: disable=g-import-not-at-top
  except ImportError as e:
    raise ImportError(
        "Reading Vortex files requires the vortex-data package: "
        f'pip install "vortex-data>={_MIN_VORTEX_VERSION}"') from e

  return vortex


def _require_pyarrow():
  try:
    import pyarrow  # pylint: disable=g-import-not-at-top
  except ImportError as e:
    raise ImportError(
        "Reading Vortex files requires the pyarrow package: "
        "pip install pyarrow") from e

  return pyarrow


def _expand_paths(paths):
  if isinstance(paths, (str, bytes, os.PathLike)):
    paths = [paths]

  expanded = []

  for path in paths:
    path = os.fsdecode(path)

    if "://" not in path and os.path.isdir(path):
      expanded.extend(
          sorted(
              os.path.join(root, name)
              for root, _, names in os.walk(path)
              for name in names
              if name.endswith(".vortex")))
    else:
      expanded.append(path)

  if not expanded:
    raise ValueError(f"Found no Vortex files in {paths}")

  return expanded


def _is_local(path):
  return "://" not in path or path.startswith("file://")


def _plain_type(kind):
  """Replaces Arrow view types with the plain types."""
  pa = _require_pyarrow()

  if pa.types.is_struct(kind):
    return pa.struct([field.with_type(_plain_type(field.type)) for field in kind])

  if pa.types.is_string_view(kind):
    return pa.large_string()

  if pa.types.is_binary_view(kind):
    return pa.large_binary()

  if pa.types.is_list_view(kind) or pa.types.is_list(kind):
    return pa.list_(kind.value_field.with_type(_plain_type(kind.value_type)))

  if pa.types.is_large_list_view(kind) or pa.types.is_large_list(kind):
    return pa.large_list(
        kind.value_field.with_type(_plain_type(kind.value_type)))

  if pa.types.is_fixed_size_list(kind):
    return pa.list_(
        kind.value_field.with_type(_plain_type(kind.value_type)),
        kind.list_size)

  return kind


class _Leaf:
  """How one column becomes tensors.

  A dense column becomes one tensor of shape [rows, *inner_shape]. A ragged
  column becomes the flat values and the row splits of a RaggedTensor. A string
  column becomes the bytes of all rows as one scalar, and the start and the
  length of each row in it. The graph then cuts the rows out of the scalar, so
  no Python object is made for each row.
  """

  def __init__(self, kind, dtype, inner_shape=()):
    self.kind = kind
    self.dtype = dtype
    self.inner_shape = tuple(inner_shape)

  @property
  def num_outputs(self):
    return len(self.output_dtypes)

  @property
  def output_dtypes(self):
    if self.kind == _RAGGED:
      return [self.dtype, dtypes.int64]

    if self.kind == _STRING:
      return [dtypes.string, dtypes.int64, dtypes.int64]

    return [self.dtype]


def _leaf_for(arrow_type, name):
  """Plans the conversion of one Arrow column."""
  pa = _require_pyarrow()

  if pa.types.is_struct(arrow_type):
    return {
        field.name: _leaf_for(field.type, f"{name}.{field.name}")
        for field in arrow_type
    }

  if (pa.types.is_string(arrow_type) or pa.types.is_large_string(arrow_type) or
      pa.types.is_binary(arrow_type) or pa.types.is_large_binary(arrow_type)):
    return _Leaf(_STRING, dtypes.string)

  inner_shape = []

  while pa.types.is_fixed_size_list(arrow_type):
    inner_shape.append(arrow_type.list_size)
    arrow_type = arrow_type.value_type

  if pa.types.is_list(arrow_type) or pa.types.is_large_list(arrow_type):
    if inner_shape:
      raise TypeError(
          f"Column {name}: a variable-size list in a fixed-size list is not "
          "supported")

    values = _leaf_for(arrow_type.value_type, name)

    if not isinstance(values, _Leaf) or values.kind != _DENSE:
      raise TypeError(
          f"Column {name}: only variable-size lists of numbers are supported")

    return _Leaf(_RAGGED, values.dtype, values.inner_shape)

  try:
    dtype = dtypes.as_dtype(arrow_type.to_pandas_dtype())
  except (NotImplementedError, TypeError) as e:
    raise TypeError(
        f"Column {name}: Arrow type {arrow_type} has no TensorFlow type") from e

  return _Leaf(_DENSE, dtype, inner_shape)


def _flat_leaves(plan):
  if isinstance(plan, _Leaf):
    return [plan]

  return [leaf for value in plan.values() for leaf in _flat_leaves(value)]


def _numpy_of(array, leaf):
  """Converts one Arrow column to the NumPy arrays of its leaf."""
  pa = _require_pyarrow()

  if leaf.kind == _STRING:
    return _strings_of(array)

  if leaf.kind == _RAGGED:
    if array.null_count:
      raise ValueError("Cannot make a RaggedTensor from a list column with nulls")

    # A slice keeps the offsets of the full array, so make them start at zero.
    offsets = array.offsets.to_numpy()
    values = array.values.slice(offsets[0], offsets[-1] - offsets[0])
    values = _numpy_of(values, _Leaf(_DENSE, leaf.dtype, leaf.inner_shape))[0]
    return [values, (offsets - offsets[0]).astype(np.int64)]

  rows = len(array)

  for _ in leaf.inner_shape:
    if array.null_count:
      raise ValueError("Cannot make a tensor from a list column with nulls")

    array = array.flatten()

  if array.null_count and not pa.types.is_floating(array.type):
    raise ValueError(
        f"Cannot make a tensor from a column of type {array.type} with nulls. "
        "Fill the nulls with a filter or when the file is written.")

  # Tensors cannot change, so a NumPy view of the Arrow memory is safe to give.
  values = array.to_numpy(zero_copy_only=False)
  return [values.reshape((rows,) + leaf.inner_shape)]


def _strings_of(array):
  """Gives the bytes of the rows of a string column, and their starts and lengths."""
  pa = _require_pyarrow()

  if array.null_count:
    raise ValueError(
        f"Cannot make a tensor from a column of type {array.type} with nulls. "
        "Fill the nulls with a filter or when the file is written.")

  large = pa.types.is_large_string(array.type) or pa.types.is_large_binary(
      array.type)
  offsets = np.frombuffer(
      array.buffers()[1], dtype=np.int64 if large else np.int32)
  offsets = offsets[array.offset:array.offset + len(array) + 1].astype(np.int64)

  first, last = int(offsets[0]), int(offsets[-1])
  data = np.array(memoryview(array.buffers()[2])[first:last].tobytes(), dtype=object)

  return [data, offsets[:-1] - first, np.diff(offsets)]


def _permute(outputs, plan, permutation):
  """Puts the rows of the converted columns in the order of `permutation`."""
  permuted = []
  position = 0

  for leaf in _flat_leaves(plan):
    if leaf.kind == _STRING:
      data, starts, lengths = outputs[position:position + 3]
      permuted.extend([data, starts[permutation], lengths[permutation]])
    else:
      permuted.append(outputs[position][permutation])

    position += leaf.num_outputs

  return permuted


def _numpy_of_rows(struct, plan):
  """Converts a struct array of rows to the flat list of NumPy arrays."""
  outputs = []

  for i, (name, value) in enumerate(plan.items()):
    column = struct.field(i)

    if isinstance(value, dict):
      outputs.extend(_numpy_of_rows(column, value))
    else:
      outputs.extend(_numpy_of(column, value))

  return outputs


def _tensors_of(outputs, plan):
  """Builds the element structure from the flat list of tensors."""
  element = {}
  position = 0

  for name, value in plan.items():
    if isinstance(value, dict):
      count = sum(leaf.num_outputs for leaf in _flat_leaves(value))
      element[name] = _tensors_of(outputs[position:position + count], value)
      position += count
      continue

    if value.kind == _STRING:
      data, starts, lengths = outputs[position:position + 3]
      tensor = gen_string_ops.substr(data, starts, lengths, unit="BYTE")
      tensor.set_shape([None])
      element[name] = tensor
      position += 3
    elif value.kind == _RAGGED:
      values, row_splits = outputs[position], outputs[position + 1]
      values.set_shape(tensor_shape.TensorShape([None] + list(value.inner_shape)))
      row_splits.set_shape([None])
      element[name] = ragged_tensor.RaggedTensor.from_row_splits(
          values, row_splits, validate=False)
      position += 2
    else:
      tensor = outputs[position]
      tensor.set_shape(tensor_shape.TensorShape([None] + list(value.inner_shape)))
      element[name] = tensor
      position += 1

  return element


class _Reader:
  """Reads units of rows of the files. One reader is shared by the threads of a map."""

  def __init__(self, paths, columns, filter_expr, memory_map, export_type, plan):
    self._paths = paths
    self._columns = columns
    self._filter = filter_expr
    self._memory_map = memory_map
    self._export_type = export_type
    self._plan = plan
    self._scans = {}
    self._lock = threading.Lock()

    # The number of times that each unit was read. The shuffle of the rows of a
    # unit uses it, so each epoch gives a new order.
    self._reads = {}

  def _scan(self, file_index):
    scan = self._scans.get(file_index)

    if scan is not None:
      return scan

    with self._lock:
      scan = self._scans.get(file_index)

      if scan is None:
        vortex = _require_vortex()
        path = self._paths[file_index]

        if self._memory_map and _is_local(path):
          file = vortex.open(path, memory_map=True)
        else:
          file = vortex.open(path)

        scan = file.to_repeated_scan(self._columns, expr=self._filter)
        self._scans[file_index] = scan

    return scan

  def read(self, file_index, start, stop, seed):
    """Reads the rows [start, stop) of a file and shuffles them if `seed` >= 0."""
    pa = _require_pyarrow()

    rows = (
        self._scan(int(file_index))
        .execute(row_range=(int(start), int(stop)))
        .to_arrow_array(arrow_type=self._export_type, combine_chunks=True))

    if seed < 0 or len(rows) <= 1:
      return _numpy_of_rows(rows, self._plan)

    unit = (int(file_index), int(start))

    with self._lock:
      epoch = self._reads.get(unit, 0)
      self._reads[unit] = epoch + 1

    permutation = np.random.default_rng((int(seed), epoch)).permutation(len(rows))

    # The rows of a ragged column cannot be permuted after the conversion, so
    # Arrow permutes them. Other columns are permuted after the conversion,
    # which moves no string data.
    if any(leaf.kind == _RAGGED for leaf in _flat_leaves(self._plan)):
      return _numpy_of_rows(rows.take(pa.array(permutation)), self._plan)

    return _permute(_numpy_of_rows(rows, self._plan), self._plan, permutation)


def _plan_units(paths, files):
  """Divides the files into (file, start, stop) ranges of about _UNIT_NUM_BYTES each."""
  units = []

  for file_index, (path, file) in enumerate(zip(paths, files)):
    num_rows = len(file)

    try:
      num_bytes = os.path.getsize(path) if _is_local(path) else 0
    except OSError:
      num_bytes = 0

    target_rows = (
        max(1, num_rows * _UNIT_NUM_BYTES // num_bytes) if num_bytes else 1 << 20)

    start = stop = None

    for split_start, split_stop in file.splits():
      if start is not None and split_stop - start <= target_rows:
        stop = split_stop
      else:
        if start is not None:
          units.append((file_index, start, stop))

        start, stop = split_start, split_stop

    if start is not None:
      units.append((file_index, start, stop))

  return units


@tf_export("data.experimental.VortexDataset", v1=[])
def VortexDataset(  # pylint: disable=invalid-name
    paths,
    batch_size,
    columns=None,
    filter=None,  # pylint: disable=redefined-builtin
    shuffle=False,
    seed=None,
    drop_remainder=False,
    num_shards=1,
    shard_index=0,
    num_parallel_reads=_NUM_PARALLEL_READS,
    memory_map=True):
  """Creates a dataset of batches of the rows of Vortex files.

  [Vortex](https://vortex.dev) is a columnar file format. The files are
  divided into units of consecutive rows, about 16 MiB of file data each, on
  the boundaries of the chunks of the files. Each unit is read with one scan,
  and `num_parallel_reads` units are read at the same time. Vortex reads
  without the Python global interpreter lock, so the reads run in parallel.

  Each element is a dict from column name to a batch of values:

  * A column of numbers becomes a tensor of shape `[batch]`.
  * A fixed-size list becomes a tensor with one more dimension.
  * A variable-size list of numbers becomes a `tf.RaggedTensor`.
  * A string or binary column becomes a `tf.string` tensor.
  * A struct column becomes a nested dict.

  >>> dataset = tf.data.experimental.VortexDataset(  # doctest: +SKIP
  ...     "/data/train/", batch_size=32, columns=["input_ids", "label"],
  ...     shuffle=True)

  This function requires the `vortex-data` package, version 0.94.0 or later,
  and the `pyarrow` package.

  Args:
    paths: A Vortex file, a directory of `.vortex` files, or a list of them.
      Paths can also be URLs that Vortex can read, such as `s3://` URLs.
    batch_size: The number of rows in each batch.
    columns: The columns to read. All columns are read by default.
    filter: A `vortex.expr.Expr`. Only the rows where it is true are read.
      Vortex skips the chunks that cannot match.
    shuffle: Read the units in a random order and shuffle the rows in each
      unit. Each iteration uses a different order.
    seed: The seed of the shuffle.
    drop_remainder: Do not give the last batch if it has fewer than
      `batch_size` rows.
    num_shards: The number of shards, such as the number of workers. Each
      shard reads different units.
    shard_index: The shard that this dataset reads.
    num_parallel_reads: The number of units to read at the same time, or
      `tf.data.AUTOTUNE`.
    memory_map: Map local files into memory.

  Returns:
    A `tf.data.Dataset` of dicts of batches.
  """
  if batch_size <= 0:
    raise ValueError(f"batch_size must be a positive integer, got {batch_size}")

  if not 0 <= shard_index < num_shards:
    raise ValueError(
        f"shard_index must be in [0, {num_shards}), got {shard_index}")

  vortex = _require_vortex()
  pa = _require_pyarrow()

  paths = _expand_paths(paths)
  columns = list(columns) if columns is not None else None

  files = [vortex.open(path) for path in paths]
  schema = files[0].dtype.to_arrow_schema()

  if columns is not None:
    schema = pa.schema([schema.field(name) for name in columns])

  export_type = _plain_type(pa.struct(list(schema)))
  plan = {field.name: _leaf_for(field.type, field.name) for field in export_type}
  output_dtypes = [
      dtype for leaf in _flat_leaves(plan) for dtype in leaf.output_dtypes
  ]

  units = _plan_units(paths, files)[shard_index::num_shards]
  reader = _Reader(paths, columns, filter, memory_map, export_type, plan)

  if not units:
    # Read no rows, with the right element structure.
    units = [(0, 0, 0)]

  unit_array = np.array(units, dtype=np.int64).reshape(-1, 3)
  dataset = dataset_ops.Dataset.from_tensor_slices(unit_array)

  if shuffle:
    # A seed for the rows of each unit. A shuffled range gives each unit a
    # different seed, and the seeds change in each iteration. Unlike
    # `Dataset.random`, it needs no seed generator resource, so it also works
    # with one-shot iterators.
    num_units = len(units)
    base = seed if seed is not None else int(np.random.SeedSequence().entropy % (1 << 31))

    dataset = dataset.shuffle(
        num_units, seed=seed, reshuffle_each_iteration=True)
    seeds = dataset_ops.Dataset.range(num_units).shuffle(
        num_units,
        seed=None if seed is None else seed + 1,
        reshuffle_each_iteration=True).map(lambda x: x + base * num_units)
  else:
    seeds = dataset_ops.Dataset.from_tensors(np.int64(-1)).repeat()

  dataset = dataset_ops.Dataset.zip((dataset, seeds))

  def read(unit, unit_seed):
    outputs = script_ops.numpy_function(
        reader.read, [unit[0], unit[1], unit[2], unit_seed],
        output_dtypes,
        stateful=shuffle)
    return _tensors_of(outputs, plan)

  dataset = dataset.map(
      read, num_parallel_calls=num_parallel_reads, deterministic=not shuffle)

  return dataset.rebatch(batch_size, drop_remainder=drop_remainder)

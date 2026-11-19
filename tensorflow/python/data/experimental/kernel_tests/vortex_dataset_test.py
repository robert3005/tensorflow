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
"""Tests for `tf.data.experimental.VortexDataset`."""

import os
import unittest

from absl.testing import parameterized
import numpy as np

from tensorflow.python.data.experimental.ops import vortex_dataset_ops
from tensorflow.python.data.kernel_tests import test_base
from tensorflow.python.framework import combinations
from tensorflow.python.framework import dtypes
from tensorflow.python.ops.ragged import ragged_tensor
from tensorflow.python.platform import test

try:
  import pyarrow as pa  # pylint: disable=g-import-not-at-top
  import vortex  # pylint: disable=g-import-not-at-top
  import vortex.expr as ve  # pylint: disable=g-import-not-at-top

  _HAS_VORTEX = True
except ImportError:
  _HAS_VORTEX = False

_LENGTHS = (3000, 5000, 2000)
_NUM_ROWS = sum(_LENGTHS)
_SEQUENCE_LENGTH = 8


def _table(start, num_rows):
  ids = np.arange(start, start + num_rows, dtype=np.int64)
  tokens = np.arange(
      start * _SEQUENCE_LENGTH, (start + num_rows) * _SEQUENCE_LENGTH,
      dtype=np.int32)

  return pa.table({
      "id": pa.array(ids),
      "score": pa.array((ids * 0.5).astype(np.float32)),
      "tokens": pa.FixedSizeListArray.from_arrays(
          pa.array(tokens), _SEQUENCE_LENGTH),
      "ragged": pa.array([list(range(i % 4)) for i in ids],
                         pa.list_(pa.int64())),
      "text": pa.array([f"row {i}" for i in ids]),
      "nested": pa.StructArray.from_arrays(
          [pa.array(ids % 3, pa.int8())], names=["mod"]),
  })


@unittest.skipIf(not _HAS_VORTEX, "requires vortex-data and pyarrow")
class VortexDatasetTest(test_base.DatasetTestBase, parameterized.TestCase):

  def setUp(self):
    super().setUp()
    self._dir = os.path.join(self.get_temp_dir(), "vortex")
    os.makedirs(self._dir, exist_ok=True)
    start = 0

    for i, length in enumerate(_LENGTHS):
      vortex.io.write(
          _table(start, length), os.path.join(self._dir, f"part-{i}.vortex"))
      start += length

  def _ids(self, dataset, requires_initialization=False):
    batches = self.getDatasetOutput(
        dataset, requires_initialization=requires_initialization)
    return np.concatenate([np.zeros(0, np.int64)] + [b["id"] for b in batches])

  @combinations.generate(test_base.default_test_combinations())
  def testElementSpec(self):
    dataset = vortex_dataset_ops.VortexDataset(self._dir, batch_size=10)
    spec = dataset.element_spec

    self.assertEqual(spec["id"].dtype, dtypes.int64)
    self.assertEqual(spec["score"].dtype, dtypes.float32)
    self.assertEqual(spec["tokens"].shape.as_list(), [None, _SEQUENCE_LENGTH])
    self.assertEqual(spec["text"].dtype, dtypes.string)
    self.assertIsInstance(spec["ragged"], ragged_tensor.RaggedTensorSpec)
    self.assertEqual(spec["nested"]["mod"].dtype, dtypes.int8)

  @combinations.generate(test_base.default_test_combinations())
  def testReadsAllRowsInOrder(self):
    dataset = vortex_dataset_ops.VortexDataset(self._dir, batch_size=128)
    batches = self.getDatasetOutput(dataset)

    self.assertTrue(all(len(b["id"]) == 128 for b in batches[:-1]))

    ids = np.concatenate([b["id"] for b in batches])
    self.assertAllEqual(ids, np.arange(_NUM_ROWS))

    for batch in batches[:3]:
      ids = batch["id"]
      expected = ids[:, None] * _SEQUENCE_LENGTH + np.arange(_SEQUENCE_LENGTH)

      self.assertAllEqual(batch["tokens"], expected)
      self.assertAllClose(batch["score"], ids * 0.5)
      self.assertAllEqual(batch["text"], [f"row {i}".encode() for i in ids])
      self.assertAllEqual(batch["nested"]["mod"], ids % 3)
      self.assertEqual(
          batch["ragged"].to_list(), [list(range(i % 4)) for i in ids])

  @combinations.generate(test_base.default_test_combinations())
  def testDropRemainder(self):
    dataset = vortex_dataset_ops.VortexDataset(
        self._dir, batch_size=3000, drop_remainder=True)
    self.assertLen(self._ids(dataset), 9000)

  @combinations.generate(test_base.default_test_combinations())
  def testColumnsAndFilter(self):
    dataset = vortex_dataset_ops.VortexDataset(
        self._dir, batch_size=100, columns=["id"],
        filter=ve.column("id") >= 4321)

    self.assertEqual(list(dataset.element_spec), ["id"])
    self.assertAllEqual(self._ids(dataset), np.arange(4321, _NUM_ROWS))

  @combinations.generate(test_base.default_test_combinations())
  def testShuffle(self):
    dataset = vortex_dataset_ops.VortexDataset(
        self._dir, batch_size=100, shuffle=True, seed=3)

    first = self._ids(dataset)
    second = self._ids(dataset)

    self.assertAllEqual(np.sort(first), np.arange(_NUM_ROWS))
    self.assertNotAllEqual(first, np.arange(_NUM_ROWS))

    # Each iteration uses a different order.
    self.assertNotAllEqual(first, second)

  @combinations.generate(test_base.default_test_combinations())
  def testShuffleKeepsTheColumnsOfARowTogether(self):
    # With no ragged column, the rows are shuffled after the conversion.
    dataset = vortex_dataset_ops.VortexDataset(
        self._dir, batch_size=1000, shuffle=True, seed=5,
        columns=["id", "tokens", "text", "nested"])
    batches = self.getDatasetOutput(dataset)

    ids = np.concatenate([b["id"] for b in batches])
    self.assertAllEqual(np.sort(ids), np.arange(_NUM_ROWS))
    self.assertNotAllEqual(ids, np.arange(_NUM_ROWS))

    for batch in batches:
      ids = batch["id"]
      expected = ids[:, None] * _SEQUENCE_LENGTH + np.arange(_SEQUENCE_LENGTH)

      self.assertAllEqual(batch["tokens"], expected)
      self.assertAllEqual(batch["text"], [f"row {i}".encode() for i in ids])
      self.assertAllEqual(batch["nested"]["mod"], ids % 3)

  @combinations.generate(test_base.default_test_combinations())
  def testShardsReadEachRowOnce(self):
    ids = np.concatenate([
        self._ids(
            vortex_dataset_ops.VortexDataset(
                self._dir, batch_size=100, num_shards=4, shard_index=i))
        for i in range(4)
    ])

    # There are fewer units than shards, so some shards read no rows.
    self.assertAllEqual(np.sort(ids), np.arange(_NUM_ROWS))

  @combinations.generate(test_base.default_test_combinations())
  def testInvalidArguments(self):
    with self.assertRaises(ValueError):
      vortex_dataset_ops.VortexDataset(self._dir, batch_size=0)

    with self.assertRaises(ValueError):
      vortex_dataset_ops.VortexDataset(
          self._dir, batch_size=1, num_shards=2, shard_index=2)

    empty = os.path.join(self.get_temp_dir(), "empty")
    os.makedirs(empty, exist_ok=True)

    with self.assertRaises(ValueError):
      vortex_dataset_ops.VortexDataset(empty, batch_size=1)


if __name__ == "__main__":
  test.main()

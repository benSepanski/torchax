# Copyright 2025 Google LLC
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

import unittest

import torch
from torch.testing._internal.common_utils import TestCase

import torchax


class TestMutations(TestCase):
  def setUp(self):
    self.env = torchax.tensor.Environment()
    self.env.config.debug_print_each_op = True

  def test_add(self):
    with self.env:
      x = torch.tensor([1, 2, 3], device="jax", dtype=torch.int32)
      y = torch.tensor([4, 5, 6], device="jax", dtype=torch.int32)
      x.add_(y)
      torch.testing.assert_close(x.cpu(), torch.tensor([5, 7, 9], dtype=torch.int32))

  def test_sub(self):
    with self.env:
      x = torch.tensor([1, 2, 3], device="jax", dtype=torch.int32)
      y = torch.tensor([4, 5, 6], device="jax", dtype=torch.int32)
      x.sub_(y)
      torch.testing.assert_close(x.cpu(), torch.tensor([-3, -3, -3], dtype=torch.int32))

  def test_mul(self):
    with self.env:
      x = torch.tensor([1, 2, 3], device="jax", dtype=torch.int32)
      y = torch.tensor([4, 5, 6], device="jax", dtype=torch.int32)

      x.mul_(y)
      torch.testing.assert_close(x.cpu(), torch.tensor([4, 10, 18], dtype=torch.int32))

  def test_index_copy(self):
    with self.env:
      x = torch.zeros(5, 3, device="jax")
      t = torch.tensor(
        [[1, 2, 3], [4, 5, 6], [7, 8, 9]], device="jax", dtype=torch.float
      )
      index = torch.tensor([0, 4, 2], device="jax")
      x.index_copy_(0, index, t)
      expected = torch.tensor(
        [
          [1.0, 2.0, 3.0],
          [0.0, 0.0, 0.0],
          [7.0, 8.0, 9.0],
          [0.0, 0.0, 0.0],
          [4.0, 5.0, 6.0],
        ]
      )
      torch.testing.assert_close(x.cpu(), expected)

  def test_batch_norm_updates_running_stats(self):
    for bn_cls, shape in (
      (torch.nn.BatchNorm1d, (8, 3)),
      (torch.nn.BatchNorm2d, (8, 3, 4, 4)),
      (torch.nn.BatchNorm3d, (8, 3, 2, 4, 4)),
    ):
      with self.subTest(bn_cls.__name__):
        expected, actual = bn_cls(3, momentum=0.3), bn_cls(3, momentum=0.3)
        with self.env:
          actual.to("jax")
        for _ in range(2):
          x = torch.randn(shape) * 2 + 5
          expected(x)
          with self.env:
            actual(x.to("jax"))
        self._assert_same_buffers(actual, expected)

        # Evaluation uses the running statistics and leaves them unchanged.
        x = torch.randn(shape)
        expected_out = expected.eval()(x)
        with self.env:
          actual_out = actual.eval()(x.to("jax"))
        torch.testing.assert_close(
          self.env.j2t_copy(actual_out.jax()), expected_out, atol=1e-5, rtol=1e-5
        )
        self._assert_same_buffers(actual, expected)

  def test_batch_norm_without_running_stats(self):
    bn = torch.nn.BatchNorm2d(3, track_running_stats=False)
    x = torch.randn(8, 3, 4, 4)
    expected = bn(x)
    with self.env:
      actual = bn.to("jax")(x.to("jax"))
    torch.testing.assert_close(
      self.env.j2t_copy(actual.jax()), expected, atol=1e-5, rtol=1e-5
    )

  def _assert_same_buffers(self, actual, expected):
    expected_buffers = dict(expected.named_buffers())
    for name, buffer in actual.named_buffers():
      torch.testing.assert_close(
        self.env.j2t_copy(buffer.jax()),
        expected_buffers[name],
        atol=1e-5,
        rtol=1e-5,
        check_dtype=False,
        msg=name,
      )


if __name__ == "__main__":
  unittest.main()

# coding=utf-8
# Copyright 2025 The Google Research Authors.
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


"""PyTorch tests for ScaNN PyTorch wrapper."""

import unittest
import importlib
import numpy as np
import torch

from scann.scann_ops_pt import scann_create_searcher_pt
from scann.scann_ops.py import scann_builder


class TestTorchScann(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        try:
            importlib.import_module("scann.scann_ops.cc.python.scann_pybind")
        except Exception as e:  # pragma: no cover
            raise unittest.SkipTest(f"ScaNN core not available: {e}")

    def numpy_brute_force_dp(self, dataset: np.ndarray, queries: np.ndarray, k: int):
        product = np.matmul(queries, np.transpose(dataset))
        indices = (-product).argsort()[:, :k]
        distances = np.sort(product)[:, :-k - 1 : -1]
        return distances.astype(np.float32), indices.astype(np.int32)

    def test_brute_force(self):
        np.random.seed(7)
        np_dataset = np.random.rand(10000, 32).astype(np.float32)
        np_queries = np.random.rand(100, 32).astype(np.float32)
        dataset = torch.from_numpy(np_dataset)
        queries = torch.from_numpy(np_queries)
        k = 10

        cfg = (
            scann_builder.ScannBuilder(dataset, k, "dot_product")
            .score_brute_force()
            .create_config()
        )
        searcher = scann_create_searcher_pt(dataset, cfg, training_threads=0)

        idx, dis = searcher.search_batched(
            queries, final_num_neighbors=k, pre_reordering_num_neighbors=-1, leaves_to_search=-1
        )
        np_dis, np_idx = self.numpy_brute_force_dp(np_dataset, np_queries, k)

        np.testing.assert_allclose(dis.cpu().numpy(), np_dis, rtol=1e-5, atol=1e-6)
        np.testing.assert_array_equal(idx.cpu().numpy(), np_idx)

        idx2, dis2 = searcher.search_batched(
            queries, final_num_neighbors=20, pre_reordering_num_neighbors=-1, leaves_to_search=-1
        )
        np_dis2, np_idx2 = self.numpy_brute_force_dp(np_dataset, np_queries, 20)
        np.testing.assert_allclose(dis2.cpu().numpy(), np_dis2, rtol=1e-5, atol=1e-6)
        np.testing.assert_array_equal(idx2.cpu().numpy(), np_idx2)

        idx3, dis3 = searcher.search(
            queries[0], final_num_neighbors=20, pre_reordering_num_neighbors=-1, leaves_to_search=-1
        )
        np.testing.assert_allclose(dis3.cpu().numpy(), np_dis2[0], rtol=1e-5, atol=1e-6)
        np.testing.assert_array_equal(idx3.cpu().numpy(), np_idx2[0])

    def test_parallel_batched(self):
        rng = np.random.default_rng(518)
        np_dataset = rng.random((10000, 32), dtype=np.float32)
        np_queries = rng.random((1000, 32), dtype=np.float32)
        dataset = torch.from_numpy(np_dataset)
        queries = torch.from_numpy(np_queries)
        k = 10

        cfg = (
            scann_builder.ScannBuilder(dataset, k, "dot_product")
            .tree(50, 6)
            .score_ah(2)
            .create_config()
        )
        searcher = scann_create_searcher_pt(dataset, cfg, training_threads=0)

        idx, dis = searcher.search_batched(
            queries, final_num_neighbors=k, pre_reordering_num_neighbors=-1, leaves_to_search=-1, parallel=False
        )
        idx_p, dis_p = searcher.search_batched(
            queries, final_num_neighbors=k, pre_reordering_num_neighbors=-1, leaves_to_search=-1, parallel=True
        )

        np.testing.assert_allclose(dis.cpu().numpy(), dis_p.cpu().numpy(), rtol=1e-5, atol=1e-6)
        np.testing.assert_array_equal(idx.cpu().numpy(), idx_p.cpu().numpy())

    def test_reordering_shapes(self):
        np.random.seed(11)
        np_dataset = np.random.rand(10000, 32).astype(np.float32)
        np_queries = np.random.rand(100, 32).astype(np.float32)
        dataset = torch.from_numpy(np_dataset)
        queries = torch.from_numpy(np_queries)
        k = 5

        cfg = (
            scann_builder.ScannBuilder(dataset, k, "dot_product")
            .score_ah(2)
            .reorder(25)
            .create_config()
        )
        searcher = scann_create_searcher_pt(dataset, cfg, training_threads=0)

        idx, dis = searcher.search_batched(
            queries, final_num_neighbors=k, pre_reordering_num_neighbors=-1, leaves_to_search=-1
        )
        self.assertEqual(dis.shape, (100, k))
        self.assertEqual(idx.shape, (100, k))

        idx, dis = searcher.search_batched(
            queries, final_num_neighbors=8, pre_reordering_num_neighbors=-1, leaves_to_search=-1
        )
        self.assertEqual(dis.shape, (100, 8))
        self.assertEqual(idx.shape, (100, 8))

        idx, dis = searcher.search_batched(
            queries, final_num_neighbors=k, pre_reordering_num_neighbors=8, leaves_to_search=-1
        )
        self.assertEqual(dis.shape, (100, k))
        self.assertEqual(idx.shape, (100, k))

        idx, dis = searcher.search_batched(
            queries, final_num_neighbors=6, pre_reordering_num_neighbors=8, leaves_to_search=-1
        )
        self.assertEqual(dis.shape, (100, 6))
        self.assertEqual(idx.shape, (100, 6))

        idx1, dis1 = searcher.search(
            queries[0], final_num_neighbors=k, pre_reordering_num_neighbors=-1, leaves_to_search=-1
        )
        self.assertEqual(dis1.shape, (k,))
        self.assertEqual(idx1.shape, (k,))

        idx2, dis2 = searcher.search(
            queries[0], final_num_neighbors=8, pre_reordering_num_neighbors=-1, leaves_to_search=-1
        )
        self.assertEqual(dis2.shape, (8,))
        self.assertEqual(idx2.shape, (8,))

        idx3, dis3 = searcher.search(
            queries[0], final_num_neighbors=k, pre_reordering_num_neighbors=8, leaves_to_search=-1
        )
        self.assertEqual(dis3.shape, (k,))
        self.assertEqual(idx3.shape, (k,))

        idx4, dis4 = searcher.search(
            queries[0], final_num_neighbors=6, pre_reordering_num_neighbors=8, leaves_to_search=-1
        )
        self.assertEqual(dis4.shape, (6,))
        self.assertEqual(idx4.shape, (6,))


if __name__ == "__main__":
    unittest.main()
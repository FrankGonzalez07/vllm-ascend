# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project

import unittest
from types import SimpleNamespace
from unittest.mock import patch

from vllm.v1.core.sched.async_scheduler import AsyncScheduler
from vllm.v1.core.sched.scheduler import Scheduler, SpecDecodingStats
from vllm.v1.core.single_type_kv_cache_manager import FullAttentionManager, MambaManager
from vllm.v1.metrics.stats import RequestSpecDecodeMetrics

from vllm_ascend.core.tree_scheduler import TreeAsyncScheduler, TreeScheduler


class TestTreeScheduler(unittest.TestCase):
    def _make(
        self,
        scheduler_cls=TreeScheduler,
        *,
        additional_config=None,
        lookahead=2,
        legacy=True,
        block_sizes=(8, 16, 4),
    ):
        if additional_config is None:
            additional_config = {"tree_spec_config": {"budget": 7}}

        def initialize(scheduler):
            scheduler.vllm_config = SimpleNamespace(additional_config=additional_config)
            scheduler.num_spec_tokens = 3
            scheduler.num_lookahead_tokens = lookahead
            scheduler.requests = {}
            scheduler.collect_stats = True
            scheduler.parallel_config = SimpleNamespace(pipeline_parallel_size=1)
            if legacy:
                scheduler._decode_step_tokens = 0
                scheduler._spec_decode_step_blocks = 0
            scheduler.kv_cache_config = SimpleNamespace(
                kv_cache_groups=[
                    SimpleNamespace(manager_cls=FullAttentionManager),
                    SimpleNamespace(manager_cls=MambaManager),
                    SimpleNamespace(manager_cls=FullAttentionManager),
                ]
            )
            scheduler.kv_cache_manager = SimpleNamespace(coordinator=SimpleNamespace(group_block_sizes=block_sizes))

        with patch.object(Scheduler, "__init__", initialize):
            return scheduler_cls()

    def test_tree_budget_reserves_target_blocks_and_keeps_draft_depth(self):
        for cls in (TreeScheduler, TreeAsyncScheduler):
            for legacy in (False, True):
                with self.subTest(scheduler=cls.__name__, legacy=legacy):
                    scheduler = self._make(cls, legacy=legacy)
                    self.assertEqual(scheduler.draft_depth, 3)
                    self.assertEqual(scheduler.num_spec_tokens, 7)
                    self.assertEqual(scheduler.num_lookahead_tokens, 2)
                    if legacy:
                        # One target token, seven tree nodes and two lookahead tokens.
                        self.assertEqual(scheduler._decode_step_tokens, 10)
                        self.assertEqual(scheduler._spec_decode_step_blocks, 2 + 3)
                    else:
                        self.assertFalse(hasattr(scheduler, "_decode_step_tokens"))
                        self.assertFalse(hasattr(scheduler, "_spec_decode_step_blocks"))
        self.assertIsInstance(self._make(TreeAsyncScheduler), AsyncScheduler)

    def test_initialization_rejects_invalid_configuration(self):
        for additional_config in ({}, {"tree_spec_config": {}}, {"tree_spec_config": None}):
            with self.subTest(additional_config=additional_config):
                if additional_config == {"tree_spec_config": None}:
                    message = "Invalid additional_config.tree_spec_config"
                else:
                    message = "TreeScheduler requires tree_spec_config.budget"
                with self.assertRaisesRegex(ValueError, message):
                    self._make(additional_config=additional_config)

        with self.assertRaises(AssertionError):
            self._make(lookahead=None)
        with self.assertRaises(ValueError):
            self._make(block_sizes=(8, 16))

    def test_request_metrics_use_draft_depth_and_survive_streaming_updates(self):
        def add_request(scheduler, request):
            scheduler.requests[request.request_id] = request

        scheduler = self._make()
        request = SimpleNamespace(request_id="r1", spec_decode_metrics=RequestSpecDecodeMetrics.new(7))
        rejected = SimpleNamespace(request_id="r2", spec_decode_metrics=RequestSpecDecodeMetrics.new(7))
        no_metrics = SimpleNamespace(request_id="r3", spec_decode_metrics=None)
        rejected_metrics = rejected.spec_decode_metrics

        with patch.object(Scheduler, "add_request", add_request):
            scheduler.add_request(request)
            scheduler.add_request(no_metrics)
            self.assertEqual(request.spec_decode_metrics.num_spec_tokens, 3)
            self.assertEqual(len(request.spec_decode_metrics.histogram), 4)
            self.assertIsNone(no_metrics.spec_decode_metrics)

            metrics = request.spec_decode_metrics
            metrics.observe(num_draft_tokens=3, num_accepted=2, num_verified_tokens=3)
            scheduler.add_request(request)
            self.assertIs(request.spec_decode_metrics, metrics)
            self.assertEqual(metrics.histogram, [0, 0, 1, 0])

        with (
            patch.object(Scheduler, "add_request", side_effect=RuntimeError("rejected")),
            self.assertRaisesRegex(RuntimeError, "rejected"),
        ):
            scheduler.add_request(rejected)
        self.assertIs(rejected.spec_decode_metrics, rejected_metrics)
        self.assertNotIn("r2", scheduler.requests)

    def test_stats_count_all_tree_nodes_but_only_draft_depth_positions(self):
        scheduler = self._make()
        stats = scheduler.make_spec_decoding_stats(
            None, num_draft_tokens=7, num_accepted_tokens=2, num_verified_tokens=6
        )
        self.assertIsNotNone(stats)
        self.assertEqual(stats.num_spec_tokens, 3)
        self.assertEqual((stats.num_draft_tokens, stats.num_verified_tokens, stats.num_accepted_tokens), (7, 6, 2))
        self.assertEqual(stats.num_draft_tokens_per_pos, [1, 1, 1])
        self.assertEqual(stats.num_verified_tokens_per_pos, [1, 1, 1])
        self.assertEqual(stats.num_accepted_tokens_per_pos, [1, 1, 0])

        accumulated = scheduler.make_spec_decoding_stats(
            stats, num_draft_tokens=1, num_accepted_tokens=1, num_verified_tokens=1
        )
        self.assertIs(accumulated, stats)
        self.assertEqual((stats.num_drafts, stats.num_draft_tokens, stats.num_verified_tokens), (2, 8, 7))
        self.assertEqual(stats.num_accepted_tokens_per_pos, [2, 1, 0])

    def test_disabled_stats_are_not_updated(self):
        scheduler = self._make()
        scheduler.collect_stats = False
        args = {"num_draft_tokens": 7, "num_accepted_tokens": 2, "num_verified_tokens": 6}
        self.assertIsNone(scheduler.make_spec_decoding_stats(None, **args))
        existing = SpecDecodingStats.new(3)
        before = SpecDecodingStats.new(3)
        self.assertIsNone(scheduler.make_spec_decoding_stats(existing, **args))
        self.assertEqual(existing, before)

# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project

import unittest
from contextlib import ExitStack
from types import SimpleNamespace
from unittest.mock import Mock, patch

from vllm_ascend.attention.context_parallel import generic_dcp as dcp


def _config(architecture="LlamaForCausalLM", *, transfer=True):
    kv = SimpleNamespace(
        kv_connector="MooncakeConnectorV2",
        is_kv_producer=True,
        is_kv_consumer=False,
        is_kv_transfer_instance=True,
        has_connector=lambda name: name == "MooncakeConnectorV2",
    )
    return SimpleNamespace(
        model_config=SimpleNamespace(
            architecture=architecture,
            hf_config=SimpleNamespace(),
            hf_text_config=SimpleNamespace(
                indexer_n_heads=4,
                layer_types=["indexed_attention"],
                indexer_compress_ratio=4,
            ),
        ),
        parallel_config=SimpleNamespace(
            decode_context_parallel_size=2,
            prefill_context_parallel_size=2,
            cp_kv_cache_interleave_size=128,
            dcp_kv_cache_interleave_size=1,
            _allow_auto_resolve_cp_interleave_size=True,
        ),
        cache_config=SimpleNamespace(block_size=128, cache_dtype="auto"),
        kv_transfer_config=kv if transfer else None,
    )


class TestGenericDCP(unittest.TestCase):
    def setUp(self):
        from vllm_ascend import utils
        from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.layerwise import cache_planner
        from vllm_ascend.models.deepseek_v41 import cache_config
        from vllm_ascend.models.qwen4_exp import qsa_dcp

        self.stack = ExitStack()
        self.addCleanup(self.stack.close)
        self.config = _config()
        self.pool = {"backend": "memcache"}
        self.qwen = qsa_dcp
        self.deepseek = cache_config

        def replace(module, **attributes):
            for name, value in attributes.items():
                self.stack.enter_context(patch.object(module, name, value))

        for module in (qsa_dcp, cache_config):
            replace(
                module,
                validate_topology=Mock(),
                validate_kv_interleave=Mock(),
                validate_producer_dcp_cache_layout=Mock(),
            )
        replace(cache_config, prepare_pool_model_identity=Mock())
        replace(cache_planner, get_layerwise_ascend_store_config=lambda transfer: self.pool)
        self.memcache = Mock(return_value=False)
        self.sparse = Mock(return_value=False)
        replace(utils, uses_ascend_store_memcache=self.memcache, model_uses_sfa_sparse=self.sparse)
        self.logger = self.stack.enter_context(patch.object(dcp, "logger"))

    def test_model_dispatch_and_pool_identity(self):
        self.assertIsNone(dcp.get_producer_dcp_validator(self.config.model_config))
        for model in (None, _config("LlamaForCausalLM").model_config):
            self.assertIsNone(dcp.get_producer_dcp_validator(model))

        qwen = _config("Qwen4ExpForCausalLM")
        self.assertIs(dcp.get_producer_dcp_validator(qwen.model_config), self.qwen)

        deepseek = _config("DeepseekV41ForCausalLM")
        self.assertIs(dcp.get_producer_dcp_validator(deepseek.model_config), self.deepseek)
        deepseek.parallel_config.decode_context_parallel_size = 1
        dcp.prepare_producer_dcp_pool_identity(deepseek)
        self.deepseek.prepare_pool_model_identity.assert_not_called()
        deepseek.parallel_config.decode_context_parallel_size = 2
        dcp.prepare_producer_dcp_pool_identity(deepseek)
        self.deepseek.prepare_pool_model_identity.assert_called_once_with(deepseek)

    def test_producer_validation_requires_every_deployment_condition(self):
        config = _config("Qwen4ExpForCausalLM")
        order = []
        self.qwen.validate_topology.side_effect = lambda parallel: order.append(("topology", parallel))
        self.qwen.validate_producer_dcp_cache_layout.side_effect = lambda cfg: order.append(("layout", cfg))
        dcp.validate_producer_dcp_config(config, self.qwen)
        self.assertEqual(order, [("topology", config.parallel_config), ("layout", config)])

        cases = [
            ("missing transfer", lambda c: setattr(c, "kv_transfer_config", None)),
            ("not producer", lambda c: setattr(c.kv_transfer_config, "is_kv_producer", False)),
            ("also consumer", lambda c: setattr(c.kv_transfer_config, "is_kv_consumer", True)),
            ("single pcp rank", lambda c: setattr(c.parallel_config, "prefill_context_parallel_size", 1)),
            ("other connector", lambda c: setattr(c.kv_transfer_config, "has_connector", lambda name: False)),
        ]
        for name, change in cases:
            with self.subTest(name=name):
                invalid = _config("Qwen4ExpForCausalLM")
                change(invalid)
                order.clear()
                with self.assertRaisesRegex(ValueError, "DCP for Qwen4ExpForCausalLM is only supported"):
                    dcp.validate_producer_dcp_config(invalid, self.qwen)
                self.assertEqual(order, [])

        self.pool = None
        self.config.model_config.architecture = None
        with self.assertRaisesRegex(ValueError, "DCP for this model is only supported"):
            dcp.validate_producer_dcp_config(self.config, self.qwen)

    def test_model_specific_validation_errors_propagate(self):
        config = _config("Qwen4ExpForCausalLM")
        self.qwen.validate_topology.side_effect = ValueError("bad topology")
        with self.assertRaisesRegex(ValueError, "bad topology"):
            dcp.validate_producer_dcp_config(config, self.qwen)
        self.qwen.validate_producer_dcp_cache_layout.assert_not_called()

        self.qwen.validate_kv_interleave.side_effect = ValueError("bad compression ratio")
        with self.assertRaisesRegex(ValueError, "bad compression ratio"):
            dcp.validate_dcp_kv_interleave(config, 128)
        config.parallel_config.cp_kv_cache_interleave_size = 1
        with self.assertRaisesRegex(ValueError, "bad compression ratio"):
            dcp.adjust_dcp_kv_cache_interleave_size(config, [SimpleNamespace(block_size=128, prefix_cacheable=True)])
        self.assertEqual(config.parallel_config.cp_kv_cache_interleave_size, 1)

    def test_mooncake_kernel_block_alignment(self):
        kernel = Mock(return_value=16)
        self.config.model_config.hf_config.get_kv_transfer_kernel_block_size = kernel
        self.config.cache_config.cache_dtype = "fp8"
        for interleave, valid in [
            (16, True),
            (64, True),
            (128, True),
            (-16, False),
            (0, False),
            (8, False),
            (24, False),
            (256, False),
        ]:
            with self.subTest(interleave=interleave):
                self.config.parallel_config.cp_kv_cache_interleave_size = interleave
                if valid:
                    dcp.validate_dcp_kv_interleave(self.config, 128)
                else:
                    with self.assertRaisesRegex(ValueError, "positive multiple of the kernel block size"):
                        dcp.validate_dcp_kv_interleave(self.config, 128)
        kernel.assert_called_with("fp8", 128)

    def test_connector_support_controls_kernel_block_selection(self):
        self.config.model_config.hf_config.get_kv_transfer_kernel_block_size = lambda dtype, size: 16
        cases = [
            ("MooncakeConnectorV2", True, False, True),
            ("MooncakePullConnector", False, False, True),
            ("MultiConnector", True, True, True),
            ("MultiConnector", True, False, False),
            ("MultiConnector", False, True, False),
            ("AscendStoreConnector", False, True, False),
        ]
        self.config.parallel_config.cp_kv_cache_interleave_size = 32
        for connector, contains_mooncake, memcache, valid in cases:
            with self.subTest(connector=connector, contains_mooncake=contains_mooncake, memcache=memcache):
                transfer = self.config.kv_transfer_config
                transfer.kv_connector = connector
                transfer.has_connector = lambda name, enabled=contains_mooncake: enabled
                self.memcache.return_value = memcache
                if valid:
                    dcp.validate_dcp_kv_interleave(self.config, 128)
                else:
                    with self.assertRaisesRegex(ValueError, "interleave size to match the KV cache block size"):
                        dcp.validate_dcp_kv_interleave(self.config, 128)

    def test_legacy_interleave_precedence(self):
        parallel = self.config.parallel_config
        parallel.cp_kv_cache_interleave_size = 32
        dcp.validate_dcp_kv_interleave(self.config, 32)
        self.assertEqual(parallel.cp_kv_cache_interleave_size, 32)
        self.logger.warning_once.assert_not_called()

        parallel.dcp_kv_cache_interleave_size = 128
        self.config.kv_transfer_config.is_kv_transfer_instance = False
        dcp.validate_dcp_kv_interleave(self.config, 32)
        self.assertEqual(parallel.cp_kv_cache_interleave_size, 32)

        self.config.kv_transfer_config.is_kv_transfer_instance = True
        dcp.validate_dcp_kv_interleave(self.config, 128)
        self.assertEqual(parallel.cp_kv_cache_interleave_size, 128)
        self.logger.warning_once.assert_called_once()

        parallel.decode_context_parallel_size = 1
        parallel.cp_kv_cache_interleave_size = 32
        dcp.validate_dcp_kv_interleave(self.config, 64)
        self.assertEqual(parallel.cp_kv_cache_interleave_size, 32)

    def test_colocated_sparse_model_corrects_interleave(self):
        for sparse, expected in [(False, 32), (True, 128)]:
            with self.subTest(sparse=sparse):
                config = _config(transfer=False)
                config.parallel_config.cp_kv_cache_interleave_size = 32
                self.sparse.reset_mock()
                self.sparse.return_value = sparse
                dcp.validate_dcp_kv_interleave(config, 128)
                self.assertEqual(config.parallel_config.cp_kv_cache_interleave_size, expected)
                self.sparse.assert_called_once_with(config.model_config, include_kpool=True)

    def test_auto_resolution_selects_cache_group_and_respects_explicit_settings(self):
        def group(size, prefix):
            return SimpleNamespace(block_size=size, prefix_cacheable=prefix)

        cases = [
            ([group(16, False), group(256, True), group(128, True)], 128),
            ([group(64, False), group(256, False)], 64),
            ([group(1, True)], 1),
            ([], 1),
        ]
        for groups, expected in cases:
            with self.subTest(groups=groups):
                config = _config()
                config.parallel_config.cp_kv_cache_interleave_size = 1
                dcp.adjust_dcp_kv_cache_interleave_size(config, groups)
                self.assertEqual(config.parallel_config.cp_kv_cache_interleave_size, expected)

        cases = [
            ("explicit", "cp_kv_cache_interleave_size", 64, 64),
            ("legacy", "dcp_kv_cache_interleave_size", 32, 1),
            ("disabled auto", "_allow_auto_resolve_cp_interleave_size", False, 1),
            ("no dcp", "decode_context_parallel_size", 1, 1),
        ]
        for name, field, value, expected in cases:
            with self.subTest(name=name):
                config = _config()
                config.parallel_config.cp_kv_cache_interleave_size = 1
                setattr(config.parallel_config, field, value)
                dcp.adjust_dcp_kv_cache_interleave_size(config, [group(128, True)])
                self.assertEqual(config.parallel_config.cp_kv_cache_interleave_size, expected)

    def test_initial_validation_defers_only_resolvable_defaults(self):
        parallel = self.config.parallel_config
        parallel.cp_kv_cache_interleave_size = 1
        dcp._validate_initial_dcp_kv_interleave(self.config)

        parallel._allow_auto_resolve_cp_interleave_size = False
        with self.assertRaisesRegex(ValueError, "interleave=1, block_size=128"):
            dcp._validate_initial_dcp_kv_interleave(self.config)

        local = _config(transfer=False)
        self.assertFalse(dcp.allows_dcp_kv_interleave_auto_resolution(local))
        del local.kv_transfer_config
        self.assertFalse(dcp.allows_dcp_kv_interleave_auto_resolution(local))

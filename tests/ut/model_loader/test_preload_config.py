# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from vllm_ascend.device.hardware_profile import HardwareCapability, WeightLayoutPolicy
from vllm_ascend.model_loader.preload import config as preload


class TestPreloadConfig(unittest.TestCase):
    def setUp(self):
        self.ascend = SimpleNamespace(weight_nz_mode=0, enable_fused_mc2=False)
        self.supported = True
        self.hardware = SimpleNamespace(
            supports=lambda capability: self.supported and capability == HardwareCapability.PRELOAD_WEIGHT_CACHE,
            weight_layout_policy=WeightLayoutPolicy.CONFIGURABLE,
        )
        self.config = SimpleNamespace(
            model_config=SimpleNamespace(
                dtype=torch.bfloat16,
                quantization=None,
                hf_config=SimpleNamespace(),
                use_mla=False,
                is_multimodal_model=False,
                is_moe=False,
                runner_type="generate",
                enable_sleep_mode=False,
            ),
            parallel_config=SimpleNamespace(
                tensor_parallel_size=2,
                pipeline_parallel_size=1,
                data_parallel_size=1,
                enable_expert_parallel=False,
                enable_eplb=False,
                prefill_context_parallel_size=1,
                decode_context_parallel_size=1,
            ),
            speculative_config=None,
            lora_config=None,
            offload_config=SimpleNamespace(
                uva=SimpleNamespace(cpu_offload_gb=0),
                prefetch=SimpleNamespace(offload_group_size=0),
            ),
        )
        init = patch.object(preload, "init_ascend_config", return_value=self.ascend)
        hardware = patch.object(preload, "get_current_hardware_profile", return_value=self.hardware)
        init.start()
        self.addCleanup(init.stop)
        hardware.start()
        self.addCleanup(hardware.stop)

    def test_supported_configurations_are_accepted(self):
        cases = [
            (torch.bfloat16, False, False),
            (torch.float16, False, False),
            (torch.bfloat16, True, False),
            (torch.bfloat16, False, True),
        ]
        self.ascend.finegrained_tp_config = SimpleNamespace(mlp_tensor_parallel_size=1)
        for dtype, is_moe, fused_mc2 in cases:
            with self.subTest(dtype=dtype, is_moe=is_moe, fused_mc2=fused_mc2):
                self.config.model_config.dtype = dtype
                self.config.model_config.is_moe = is_moe
                self.ascend.enable_fused_mc2 = fused_mc2
                preload.validate_preload_config(self.config)

    def test_unsupported_configurations_are_rejected(self):
        cases = [
            ("ascend.weight_nz_mode", 1, "weight_nz_mode"),
            ("hardware.weight_layout_policy", WeightLayoutPolicy.FORCE_NZ, "hardware requiring NZ"),
            ("model_config.dtype", torch.float32, "only BF16 and FP16"),
            ("model_config.quantization", "awq", "quantized weights"),
            ("model_config.hf_config", SimpleNamespace(quantization_config={"bits": 8}), "quantized weights"),
            ("model_config.use_mla", True, "only non-MLA text models"),
            ("model_config.is_multimodal_model", True, "only non-MLA text models"),
            ("model_config.is_hybrid", True, "hybrid and attention-free"),
            ("model_config.is_attention_free", True, "hybrid and attention-free"),
            ("model_config.runner_type", "pooling", "only the generate runner"),
            ("speculative_config", object(), "speculative decoding"),
            ("lora_config", object(), "LoRA"),
            ("kv_transfer_config", object(), "KV and encoder cache transfer"),
            ("ec_transfer_config", object(), "KV and encoder cache transfer"),
            ("model_config.enable_sleep_mode", True, "sleep mode"),
            ("offload_config.uva.cpu_offload_gb", 0.5, "CPU weight offloading"),
            ("offload_config.prefetch.offload_group_size", 1, "CPU weight offloading"),
            ("weight_transfer_config", object(), "weight transfer"),
        ]
        parallel = [
            ("pipeline_parallel_size", 2),
            ("data_parallel_size", 2),
            ("enable_expert_parallel", True),
            ("enable_eplb", True),
            ("prefill_context_parallel_size", 2),
            ("decode_context_parallel_size", 2),
        ]
        cases += [(f"parallel_config.{name}", value, "PP, DP, EP") for name, value in parallel]
        for name in (
            "oproj_tensor_parallel_size",
            "lmhead_tensor_parallel_size",
            "embedding_tensor_parallel_size",
            "mlp_tensor_parallel_size",
        ):
            cases.append(("ascend.finegrained_tp_config", SimpleNamespace(**{name: 2}), "fine-grained tensor"))

        for path, value, message in cases:
            with self.subTest(path=path, value=value):
                parts = path.split(".")
                owner = self if parts[0] in ("ascend", "hardware") else self.config
                for part in parts[:-1]:
                    owner = getattr(owner, part)
                missing = object()
                previous = getattr(owner, parts[-1], missing)
                setattr(owner, parts[-1], value)
                try:
                    with self.assertRaisesRegex(ValueError, message) as caught:
                        preload.validate_preload_config(self.config)
                    self.assertEqual(str(caught.exception).count("; "), 0)
                finally:
                    if previous is missing:
                        delattr(owner, parts[-1])
                    else:
                        setattr(owner, parts[-1], previous)

    def test_aggregated_errors_report_every_incompatibility(self):
        self.supported = False
        self.config.model_config.is_moe = True
        self.ascend.enable_fused_mc2 = True
        self.config.lora_config = object()
        with self.assertRaises(ValueError) as caught:
            preload.validate_preload_config(self.config)
        self.assertEqual(
            str(caught.exception),
            "Unsupported Ascend preload configuration: "
            "preload is currently supported only on Atlas A2 and Atlas A3 hardware; "
            "MoE preload requires enable_fused_mc2=0; LoRA is unsupported",
        )

    def test_only_daemon_owned_weights_reject_mutation(self):
        shared = torch.nn.Linear(2, 2)
        private = torch.nn.Linear(2, 2)
        preload.mark_daemon_owned_weights(shared)

        self.assertNotIn(preload.SHARED_WEIGHTS_ATTR, shared.state_dict())
        with self.assertRaisesRegex(ValueError, "reload is unsupported with daemon-owned zero_copy weights"):
            preload.require_private_weights(shared, "reload")
        preload.require_private_weights(private, "reload")
        preload.require_private_weights(None, "reload")

# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project

from copy import deepcopy

import pytest
import torch

from vllm_ascend.models.qwen4_exp.qsa_quantization import (
    INDEXER_METADATA_FIELDS,
    indexer_quant_mode,
    modelslim_layer_prefixes,
    modelslim_layer_recipe,
)

pytestmark = pytest.mark.cpu_test

TEXT_PREFIXES = ("model.language_model.", "language_model.model.", "model.", "language_model.", "")


@pytest.mark.parametrize("base", TEXT_PREFIXES)
def test_text_layer_aliases_preserve_input_first(base):
    prefix = base + "layers.3.self_attn"
    aliases = modelslim_layer_prefixes(prefix)
    assert aliases[0] == prefix
    assert len(aliases) == len(set(aliases)) == len(TEXT_PREFIXES)
    assert set(aliases) == {p + "layers.3.self_attn" for p in TEXT_PREFIXES}
    assert not any("mtp" in alias or "visual" in alias for alias in aliases)


def test_mtp_aliases_remain_separate_from_target_layers():
    suffix = "layers.0.self_attn.indexer"
    assert modelslim_layer_prefixes("model.mtp." + suffix) == ("model.mtp." + suffix, "mtp." + suffix)


@pytest.mark.parametrize(
    "prefix,expected",
    [
        ("lm_head", ("lm_head", "model.lm_head")),
        ("", ("", "model.")),
        ("mtp.layers.1", ("mtp.layers.1", "model.mtp.layers.1")),
        ("model.visual.layers.2", ("model.visual.layers.2", "model.model.visual.layers.2")),
    ],
)
def test_other_prefix_uses_optional_model_namespace(prefix, expected):
    assert modelslim_layer_prefixes(prefix) == expected


def test_nested_layer_component_is_preserved():
    aliases = modelslim_layer_prefixes("model.layers.2.inner.layers.1")
    assert aliases[0] == "model.layers.2.inner.layers.1"
    assert "layers.2.inner.layers.1" in aliases
    assert all(a.endswith("layers.2.inner.layers.1") for a in aliases)


def test_exact_recipe_takes_precedence_without_mutating_input():
    exact = {"type": "exact"}
    recipe = {
        "layers.1.indexer": {"type": "fallback"},
        "model.layers.1.indexer": exact,
        "model.layers.1.indexer.extra": {"type": "extra"},
    }
    before = deepcopy(recipe)
    assert modelslim_layer_recipe(recipe, "model.layers.1", "indexer") is exact
    assert recipe == before


def test_fallback_recipe_follows_alias_order():
    first = object()
    recipe = {
        "layers.4.qkv": object(),
        "language_model.model.layers.4.qkv": first,
        "language_model.layers.4.qkv": object(),
    }
    assert modelslim_layer_recipe(recipe, "model.language_model.layers.4", "qkv") is first


def test_present_falsy_recipe_does_not_fall_through():
    for value in (None, False, 0, {}):
        recipe = {"model.layers.0.qkv": value, "layers.0.qkv": "fallback"}
        assert modelslim_layer_recipe(recipe, "model.layers.0", "qkv") is value


def test_mtp_recipe_falls_back_only_to_mtp_checkpoint_name():
    recipe = {"layers.0.qkv": "target", "mtp.layers.0.qkv": "draft"}
    assert modelslim_layer_recipe(recipe, "model.mtp.layers.0", "qkv") == "draft"
    assert modelslim_layer_recipe({"layers.0.qkv": "target"}, "model.mtp.layers.0", "qkv") is None
    assert modelslim_layer_recipe({"mtp.layers.0.qkv": "draft"}, "model.layers.0", "qkv") is None


@pytest.mark.parametrize(
    "recipe",
    [{}, {"model.layers.10.indexer": "wrong layer"}, {"model.layers.1.indexer_scale": "wrong suffix"}],
)
def test_recipe_requires_exact_layer_and_suffix(recipe):
    assert modelslim_layer_recipe(recipe, "model.layers.1", "indexer") is None


@pytest.mark.parametrize(
    "dtype,width,mode,metadata",
    [
        (torch.bfloat16, 256, 0, "qsa_lightning_v2_metadata"),
        (None, -1, 0, "qsa_lightning_v2_metadata"),
        (torch.int8, 128, 2, "qsa_c8_lightning_v2_metadata"),
        (torch.int8, 0, 2, "qsa_c8_lightning_v2_metadata"),
        (torch.uint8, 132, 1, "qsa_quant_lightning_v2_metadata"),
        (torch.uint8, 68, 5, "qsa_mxfp4_lightning_v2_metadata"),
    ],
)
def test_indexer_cache_format_selects_metadata(dtype, width, mode, metadata):
    actual = indexer_quant_mode(dtype, width)
    assert actual == mode
    assert INDEXER_METADATA_FIELDS[actual] == metadata


@pytest.mark.parametrize("width", [-1, 0, 67, 69, 131, 133])
def test_unknown_packed_indexer_width_is_rejected(width):
    with pytest.raises(ValueError, match=f"Unexpected QSA indexer cache packet width {width}$"):
        indexer_quant_mode(torch.uint8, width)

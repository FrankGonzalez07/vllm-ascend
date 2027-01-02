# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project

import importlib.util
import sys
from contextlib import contextmanager
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock

import pytest
import safetensors.torch
import torch
from vllm import platforms
from vllm.utils import gpu_sync_debug

import vllm_ascend
from vllm_ascend import utils

pytestmark = pytest.mark.cpu_test


class Metadata:
    def __init__(self, *hashes):
        self.mm_datas = [SimpleNamespace(mm_hash=h) for h in hashes]


@pytest.fixture
def load_patch(monkeypatch):
    """Load an isolated copy so the globally installed connector stays untouched."""

    def load(legacy=False):
        events = []
        state = SimpleNamespace(events=events, active=False)
        original = Mock(return_value="original result")

        class Connector:
            start_load_caches = original

        new = ModuleType("vllm.distributed.ec_transfer.ec_connector.example.connector")
        old = ModuleType("vllm.distributed.ec_transfer.ec_connector.example_connector")
        for module in (new, old):
            module.ECExampleConnector = Mock(name="unused connector")
            module.ECExampleConnectorMetadata = type("UnusedMetadata", (), {})
        selected = old if legacy else new
        selected.ECExampleConnector = Connector
        selected.ECExampleConnectorMetadata = Metadata

        monkeypatch.setitem(sys.modules, new.__name__, new)
        monkeypatch.setitem(sys.modules, old.__name__, old)

        @contextmanager
        def sync_allowed():
            state.active = True
            events.append("enter")
            try:
                yield
            finally:
                state.active = False
                events.append("exit")

        def load_file(filename, device):
            assert state.active
            events.append((filename, device))
            return {"ec_cache": torch.tensor([len(filename)], dtype=torch.float32)}

        platform = SimpleNamespace(
            device_type="npu",
            is_cuda_alike=Mock(return_value=False),
            current_device=Mock(return_value=3),
        )
        reader = Mock(side_effect=load_file)
        monkeypatch.setattr(platforms, "current_platform", platform)
        monkeypatch.setattr(gpu_sync_debug, "gpu_sync_allowed", sync_allowed)
        monkeypatch.setattr(safetensors.torch, "load_file", reader)

        spec = importlib.util.spec_from_file_location(
            "vllm_ascend.patch.platform._isolated_example_connector",
            Path(next(iter(vllm_ascend.__path__))) / "patch/platform/patch_example_connector.py",
        )
        module = importlib.util.module_from_spec(spec)
        # Install the version lookup before executing the isolated module.
        version = Mock(side_effect=lambda value: legacy and value == "0.36.0")
        monkeypatch.setattr(utils, "vllm_version_is", version)
        monkeypatch.setitem(sys.modules, "vllm_ascend.utils", utils)
        spec.loader.exec_module(module)

        connector = Connector()
        connector.is_consumer = True
        connector._get_connector_metadata = Mock(return_value=Metadata("a"))
        connector._generate_filename_debug = Mock(side_effect=lambda h: f"/cache/{h}.safetensors")
        state.module = module
        state.connector = connector
        state.original = original
        state.platform = platform
        state.reader = reader
        state.version = version
        return state

    return load


@pytest.fixture
def env(load_patch):
    return load_patch()


@pytest.mark.parametrize("legacy", [False, True])
def test_installs_patch_for_supported_connector_locations(load_patch, legacy):
    env = load_patch(legacy=legacy)
    assert type(env.connector).start_load_caches is env.module._patched_start_load_caches
    assert env.module._original_start_load_caches is env.original
    env.version.assert_called_once_with("0.36.0")
    cache = {}
    env.connector.start_load_caches(cache)
    assert set(cache) == {"a"}
    env.reader.assert_called_once_with("/cache/a.safetensors", device="npu:3")


@pytest.mark.parametrize("consumer", [False, 0, None])
def test_nonconsumer_delegates_arguments_and_return_value(env, consumer):
    env.connector.is_consumer = consumer
    marker = object()
    assert env.connector.start_load_caches(marker, layer="x") == "original result"
    env.original.assert_called_once_with(env.connector, marker, layer="x")
    env.connector._get_connector_metadata.assert_not_called()
    env.reader.assert_not_called()


def test_missing_consumer_flag_delegates_even_without_cache(env):
    del env.connector.is_consumer
    assert env.connector.start_load_caches(None) == "original result"
    env.original.assert_called_once_with(env.connector, None)
    env.reader.assert_not_called()


@pytest.mark.parametrize(
    "device,cuda_alike,index,expected",
    [
        ("npu", False, 0, "npu:0"),
        ("npu", False, 7, "npu:7"),
        ("cuda", True, 2, "cuda:2"),
        ("rocm", True, 1, "rocm:1"),
        ("cpu", False, 4, "cpu"),
    ],
)
def test_load_uses_current_accelerator_index(env, device, cuda_alike, index, expected):
    env.platform.device_type = device
    env.platform.is_cuda_alike.return_value = cuda_alike
    env.platform.current_device.return_value = index
    cache = {}
    env.connector.start_load_caches(cache)
    env.reader.assert_called_once_with("/cache/a.safetensors", device=expected)
    torch.testing.assert_close(cache["a"], torch.tensor([float(len("/cache/a.safetensors"))]))
    assert env.events == ["enter", ("/cache/a.safetensors", expected), "exit"]
    if device == "cpu":
        env.platform.current_device.assert_not_called()


def test_cached_and_duplicate_entries_are_not_reloaded(env):
    existing = torch.tensor([42.0])
    cache = {"cached": existing, "unrelated": torch.tensor([1.0])}
    env.connector._get_connector_metadata.return_value = Metadata("cached", "b", "b", "a")
    env.connector.start_load_caches(cache)

    assert cache["cached"] is existing
    assert set(cache) == {"cached", "unrelated", "a", "b"}
    assert [call.args[0] for call in env.connector._generate_filename_debug.call_args_list] == ["b", "a"]
    assert env.reader.call_count == 2
    env.connector.start_load_caches(cache)
    assert env.reader.call_count == 2


def test_empty_metadata_keeps_cache_unchanged(env):
    env.connector._get_connector_metadata.return_value = Metadata()
    cache = {}
    assert env.connector.start_load_caches(cache) is None
    assert cache == {}
    env.reader.assert_not_called()


@pytest.mark.parametrize("metadata", [None, SimpleNamespace(mm_datas=[])])
def test_invalid_metadata_is_rejected(env, metadata):
    env.connector._get_connector_metadata.return_value = metadata
    cache = {}
    with pytest.raises(AssertionError):
        env.connector.start_load_caches(cache)
    assert cache == {}
    env.reader.assert_not_called()


def test_consumer_requires_encoder_cache(env):
    with pytest.raises(AssertionError):
        env.connector.start_load_caches(None)
    env.reader.assert_not_called()


def test_file_error_propagates_and_retry_resumes_remaining_entries(env):
    env.connector._get_connector_metadata.return_value = Metadata("a", "b", "c")
    original_reader = env.reader.side_effect
    cache = {}

    def fail_on_b(filename, device):
        if filename == "/cache/b.safetensors":
            raise FileNotFoundError(filename)
        return original_reader(filename, device)

    env.reader.side_effect = fail_on_b
    with pytest.raises(FileNotFoundError, match="b.safetensors"):
        env.connector.start_load_caches(cache)
    assert set(cache) == {"a"}
    assert not env.active
    assert env.events[-1] == "exit"

    env.reader.side_effect = original_reader
    env.reader.reset_mock()
    env.connector.start_load_caches(cache)
    assert set(cache) == {"a", "b", "c"}
    assert [call.args[0] for call in env.reader.call_args_list] == [
        "/cache/b.safetensors",
        "/cache/c.safetensors",
    ]


def test_missing_encoder_tensor_does_not_insert_cache_entry(env):
    env.reader.side_effect = None
    env.reader.return_value = {"other": torch.zeros(1)}
    cache = {}
    with pytest.raises(KeyError, match="ec_cache"):
        env.connector.start_load_caches(cache)
    assert cache == {}
    assert not env.active


def test_filename_error_does_not_start_synchronized_read(env):
    env.connector._generate_filename_debug.side_effect = ValueError("invalid hash")
    cache = {}
    with pytest.raises(ValueError, match="invalid hash"):
        env.connector.start_load_caches(cache)
    assert env.events == []
    env.reader.assert_not_called()

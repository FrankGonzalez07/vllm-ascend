# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project

import builtins
import logging
import os
import signal
import sys
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock, patch

import pytest
from vllm.config.compilation import CUDAGraphMode

from vllm_ascend.compilation import static_kernel as module

pytestmark = pytest.mark.cpu_test


@pytest.fixture
def runtime(monkeypatch):
    backend = ModuleType("npugraph_ex._acl_concrete_graph.static_kernel")
    backend._use_process_isolation = True
    backend._set_static_kernel_blacklist = Mock()
    backend.compile_static_kernel = Mock()
    backend.uninstall_static_kernel = Mock()

    package = ModuleType("npugraph_ex")
    package.__path__ = []
    package._finalize = Mock()
    concrete = ModuleType("npugraph_ex._acl_concrete_graph")
    concrete.__path__ = []
    concrete.static_kernel = backend
    package._acl_concrete_graph = concrete

    original_handlers = {signal.SIGINT: signal.default_int_handler, signal.SIGTERM: signal.SIG_DFL}
    handlers = dict(original_handlers)
    rt = SimpleNamespace(
        backend=backend,
        package=package,
        handlers=handlers,
        original_handlers=original_handlers,
        import_error=None,
        unregister=Mock(),
        world_size=Mock(return_value=8),
        synchronize=Mock(),
        node_count=Mock(return_value=2),
    )

    real_import = builtins.__import__

    def import_with_handler_changes(name, globals=None, locals=None, fromlist=(), level=0):
        if name == "npugraph_ex" and globals is module.__dict__:
            handlers[signal.SIGINT] = signal.SIG_IGN
            handlers[signal.SIGTERM] = signal.SIG_IGN
            if rt.import_error is not None:
                raise rt.import_error
        return real_import(name, globals, locals, fromlist, level)

    def set_handler(sig, handler):
        previous = handlers[sig]
        handlers[sig] = handler
        return previous

    monkeypatch.setattr(builtins, "__import__", import_with_handler_changes)
    monkeypatch.setattr(
        module,
        "signal",
        SimpleNamespace(
            SIGINT=signal.SIGINT, SIGTERM=signal.SIGTERM, getsignal=handlers.__getitem__, signal=set_handler
        ),
    )
    monkeypatch.setattr(module, "atexit", SimpleNamespace(unregister=rt.unregister))
    monkeypatch.setattr(
        module,
        "torch",
        SimpleNamespace(
            distributed=SimpleNamespace(get_world_size=rt.world_size),
            npu=SimpleNamespace(synchronize=rt.synchronize),
        ),
    )
    monkeypatch.setattr(module, "get_node_count", rt.node_count)
    monkeypatch.setattr(module, "envs", SimpleNamespace(VLLM_DISABLE_COMPILE_CACHE=False))

    with (
        patch.dict(
            sys.modules,
            {
                "npugraph_ex": package,
                "npugraph_ex._acl_concrete_graph": concrete,
                "npugraph_ex._acl_concrete_graph.static_kernel": backend,
            },
        ),
        patch.dict(os.environ),
    ):
        os.environ.pop("LOCAL_WORLD_SIZE", None)
        yield rt


def make_config(**parallel_overrides):
    parallel = dict(
        pipeline_parallel_size=1,
        tensor_parallel_size=2,
        local_world_size=2,
        data_parallel_size_local=3,
        data_parallel_external_lb=False,
        world_size_across_dp=8,
    )
    parallel.update(parallel_overrides)
    return SimpleNamespace(parallel_config=SimpleNamespace(**parallel), speculative_config=None)


def test_regular_initialization_sets_local_world_size_and_blacklist(runtime):
    module.initialize_static_kernel_runtime(make_config())

    assert os.environ["LOCAL_WORLD_SIZE"] == "6"
    runtime.backend._set_static_kernel_blacklist.assert_called_once_with(list(module.STATIC_KERNEL_BLACKLIST))
    runtime.unregister.assert_not_called()
    runtime.world_size.assert_not_called()
    runtime.node_count.assert_not_called()

    # The backend receives its own list and cannot mutate the shared blacklist.
    runtime.backend._set_static_kernel_blacklist.call_args.args[0].clear()
    assert "TopKV2" in module.STATIC_KERNEL_BLACKLIST


@pytest.mark.parametrize("existing", ["1", "16", ""])
def test_existing_local_world_size_is_preserved(runtime, existing):
    os.environ["LOCAL_WORLD_SIZE"] = existing
    module.initialize_static_kernel_runtime(make_config(data_parallel_external_lb=True))

    assert os.environ["LOCAL_WORLD_SIZE"] == existing
    runtime.world_size.assert_not_called()
    runtime.node_count.assert_not_called()
    runtime.backend._set_static_kernel_blacklist.assert_called_once()


def test_single_worker_initialization(runtime):
    module.initialize_static_kernel_runtime(make_config(local_world_size=1, data_parallel_size_local=1))
    assert os.environ["LOCAL_WORLD_SIZE"] == "1"


@pytest.mark.parametrize("world_size,nodes,expected", [(8, 2, "4"), (8, 1, "8"), (1, 1, "1")])
def test_external_load_balancing_divides_workers_across_nodes(runtime, world_size, nodes, expected):
    runtime.world_size.return_value = world_size
    runtime.node_count.return_value = nodes

    module.initialize_static_kernel_runtime(
        make_config(data_parallel_external_lb=True, world_size_across_dp=world_size)
    )

    assert os.environ["LOCAL_WORLD_SIZE"] == expected
    runtime.world_size.assert_called_once_with()
    runtime.node_count.assert_called_once_with()
    runtime.backend._set_static_kernel_blacklist.assert_called_once()


def test_external_load_balancing_rejects_incomplete_worker_world(runtime):
    runtime.world_size.return_value = 6

    with pytest.raises(RuntimeError, match="complete DP worker world"):
        module.initialize_static_kernel_runtime(make_config(data_parallel_external_lb=True))

    runtime.node_count.assert_not_called()
    assert "LOCAL_WORLD_SIZE" not in os.environ
    runtime.backend._set_static_kernel_blacklist.assert_not_called()


def test_external_load_balancing_rejects_uneven_nodes(runtime):
    runtime.node_count.return_value = 3

    with pytest.raises(RuntimeError, match="equal worker counts on each node"):
        module.initialize_static_kernel_runtime(make_config(data_parallel_external_lb=True))

    assert "LOCAL_WORLD_SIZE" not in os.environ
    runtime.backend._set_static_kernel_blacklist.assert_not_called()


@pytest.mark.parametrize(
    "speculative",
    [
        None,
        SimpleNamespace(enforce_eager=True, draft_parallel_config=SimpleNamespace(tensor_parallel_size=4)),
        SimpleNamespace(enforce_eager=False, draft_parallel_config=None),
        SimpleNamespace(enforce_eager=False, draft_parallel_config=SimpleNamespace(tensor_parallel_size=2)),
    ],
)
def test_capture_accepts_supported_speculation_and_restores_signals(runtime, speculative):
    config = make_config()
    config.speculative_config = speculative

    module.initialize_static_kernel_runtime(config, capture=True)

    assert runtime.handlers == runtime.original_handlers
    runtime.unregister.assert_called_once_with(runtime.package._finalize)
    assert os.environ["LOCAL_WORLD_SIZE"] == "6"
    runtime.backend._set_static_kernel_blacklist.assert_called_once()


def test_capture_rejects_pipeline_parallelism_before_loading_backend(runtime):
    config = make_config(pipeline_parallel_size=2)

    with pytest.raises(RuntimeError, match="requires PP=1"):
        module.initialize_static_kernel_runtime(config, capture=True)

    runtime.unregister.assert_not_called()
    runtime.backend._set_static_kernel_blacklist.assert_not_called()
    assert "LOCAL_WORLD_SIZE" not in os.environ

    # The same topology is allowed outside capture.
    module.initialize_static_kernel_runtime(config, capture=False)
    runtime.backend._set_static_kernel_blacklist.assert_called_once()


def test_capture_rejects_mismatched_draft_tensor_parallelism(runtime):
    config = make_config()
    config.speculative_config = SimpleNamespace(
        enforce_eager=False, draft_parallel_config=SimpleNamespace(tensor_parallel_size=4)
    )

    with pytest.raises(RuntimeError, match="same TP ranks"):
        module.initialize_static_kernel_runtime(config, capture=True)

    runtime.unregister.assert_not_called()
    runtime.backend._set_static_kernel_blacklist.assert_not_called()
    assert "LOCAL_WORLD_SIZE" not in os.environ


def test_capture_restores_signals_when_backend_import_fails(runtime):
    error = ImportError("backend unavailable")
    runtime.import_error = error

    with pytest.raises(ImportError) as exc:
        module.initialize_static_kernel_runtime(make_config(), capture=True)

    assert exc.value is error
    assert runtime.handlers == runtime.original_handlers
    runtime.unregister.assert_not_called()
    runtime.backend._set_static_kernel_blacklist.assert_not_called()
    assert "LOCAL_WORLD_SIZE" not in os.environ


def test_capture_requires_process_isolation(runtime):
    runtime.backend._use_process_isolation = False

    with pytest.raises(RuntimeError, match="isolated installation support"):
        module.initialize_static_kernel_runtime(make_config(), capture=True)

    assert runtime.handlers == runtime.original_handlers
    runtime.unregister.assert_called_once_with(runtime.package._finalize)
    runtime.backend._set_static_kernel_blacklist.assert_not_called()
    assert "LOCAL_WORLD_SIZE" not in os.environ


@pytest.mark.parametrize("super_kernel,disable_cache", [(False, False), (False, True), (True, False), (True, True)])
def test_prepare_collects_forward_and_synchronizes(runtime, monkeypatch, caplog, super_kernel, disable_cache):
    monkeypatch.setattr(module, "envs", SimpleNamespace(VLLM_DISABLE_COMPILE_CACHE=disable_cache))
    events = Mock()
    events.attach_mock(Mock(), "forward")
    events.attach_mock(runtime.synchronize, "synchronize")
    forward = events.forward
    runtime.backend.compile_static_kernel.side_effect = lambda collect, config: collect()

    with caplog.at_level(logging.WARNING, logger=module.__name__):
        module.prepare_static_kernels(forward, SimpleNamespace(enable_super_kernel=super_kernel))

    runtime.backend.compile_static_kernel.assert_called_once()
    assert runtime.backend.compile_static_kernel.call_args.kwargs == {
        "config": {
            "force_eager": True,
            "static_kernel_compile": True,
            "super_kernel_optimize": super_kernel,
            "disable_static_kernel_compile_cache": disable_cache,
        }
    }
    assert [entry[0] for entry in events.mock_calls] == ["forward", "synchronize"]
    forward.assert_called_once_with(CUDAGraphMode.NONE)
    assert not caplog.records


def test_prepare_falls_back_to_warmup_when_compiler_skips_collection(runtime, caplog):
    forward = Mock()

    with caplog.at_level(logging.WARNING, logger=module.__name__):
        module.prepare_static_kernels(forward, SimpleNamespace(enable_super_kernel=False))

    forward.assert_called_once_with(CUDAGraphMode.NONE)
    runtime.synchronize.assert_not_called()
    assert "skipped operator collection" in caplog.text


@pytest.mark.parametrize("failure", ["compiler", "forward", "synchronize"])
def test_prepare_propagates_errors_without_running_fallback(runtime, caplog, failure):
    error = RuntimeError(failure)
    forward = Mock()
    runtime.backend.compile_static_kernel.side_effect = lambda collect, config: collect()
    if failure == "compiler":
        runtime.backend.compile_static_kernel.side_effect = error
    elif failure == "forward":
        forward.side_effect = error
    else:
        runtime.synchronize.side_effect = error

    with caplog.at_level(logging.WARNING, logger=module.__name__), pytest.raises(RuntimeError) as exc:
        module.prepare_static_kernels(forward, SimpleNamespace(enable_super_kernel=True))

    assert exc.value is error
    assert forward.call_count == (0 if failure == "compiler" else 1)
    assert runtime.synchronize.call_count == (1 if failure == "synchronize" else 0)
    assert "skipped operator collection" not in caplog.text


def test_release_uninstalls_static_kernels(runtime):
    module.release_static_kernels()
    runtime.backend.uninstall_static_kernel.assert_called_once_with()


def test_release_propagates_backend_error(runtime):
    runtime.backend.uninstall_static_kernel.side_effect = RuntimeError("uninstall failed")
    with pytest.raises(RuntimeError, match="uninstall failed"):
        module.release_static_kernels()

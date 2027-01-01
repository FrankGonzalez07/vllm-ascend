# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project

from types import SimpleNamespace
from unittest.mock import Mock, call

import pytest

from vllm_ascend.core.scheduler_output import make_cached_request_data, take_step_cache_operations

pytestmark = pytest.mark.cpu_test


def make_scheduler(copies=None, retained=None, checkpoints=None, checkpoint_blocks=None, step=0):
    events = Mock()
    manager = SimpleNamespace(
        take_kv_cache_block_copies=events.take_copies,
        take_mamba_prefill_checkpoints=events.take_checkpoints,
    )
    events.take_copies.return_value = (copies, [] if retained is None else retained)
    events.take_checkpoints.return_value = (checkpoints, [] if checkpoint_blocks is None else checkpoint_blocks)
    scheduler = SimpleNamespace(
        kv_cache_manager=manager,
        _free_cow_retained_blocks=events.free,
        sched_step_seq=step,
    )
    return scheduler, events


@pytest.mark.parametrize("explicit", [False, True])
def test_cached_request_data_defaults_iteration_details_to_none(explicit):
    result = object()
    scheduler = SimpleNamespace(_make_cached_request_data=Mock(return_value=result))
    running = [object()]
    scheduled = {"r1": 4}
    speculative = {"r1": [7, 8]}
    new_blocks = {"r1": ([3],)}

    if explicit:
        actual = make_cached_request_data(scheduler, running, scheduled, speculative, new_blocks, None)
    else:
        actual = make_cached_request_data(scheduler, running, scheduled, speculative, new_blocks)

    assert actual is result
    scheduler._make_cached_request_data.assert_called_once_with(
        running, scheduled, speculative, new_blocks, iteration_details=None
    )
    args = scheduler._make_cached_request_data.call_args.args
    for actual_arg, expected in zip(args, (running, scheduled, speculative, new_blocks)):
        assert actual_arg is expected


@pytest.mark.parametrize("positional", [False, True])
def test_cached_request_data_forwards_iteration_details(positional):
    scheduler = SimpleNamespace(_make_cached_request_data=Mock(return_value=object()))
    details = object()
    if positional:
        result = make_cached_request_data(scheduler, [], {}, {}, {}, details)
    else:
        result = make_cached_request_data(scheduler, [], {}, {}, {}, iteration_details=details)

    assert result is scheduler._make_cached_request_data.return_value
    scheduler._make_cached_request_data.assert_called_once_with([], {}, {}, {}, iteration_details=details)


def test_cached_request_data_propagates_upstream_error():
    error = ValueError("invalid cached request")
    scheduler = SimpleNamespace(_make_cached_request_data=Mock(side_effect=error))

    with pytest.raises(ValueError, match="invalid cached request") as exc:
        make_cached_request_data(scheduler, [], {}, {}, {})
    assert exc.value is error


@pytest.mark.parametrize("empty_copies", [None, [], ()])
@pytest.mark.parametrize("empty_checkpoints", [None, [], {}])
def test_empty_step_normalizes_metadata_and_skips_block_release(empty_copies, empty_checkpoints):
    scheduler, events = make_scheduler(copies=empty_copies, checkpoints=empty_checkpoints)

    assert take_step_cache_operations(scheduler) == {
        "kv_cache_block_copies": None,
        "mamba_prefill_checkpoints": None,
    }
    assert events.mock_calls == [call.take_copies(), call.take_checkpoints()]


@pytest.mark.parametrize(
    "retained,checkpoint_blocks,expected",
    [
        ([1, 2], [], [1, 2]),
        ([], [3, 4], [3, 4]),
        ([1, 2], [3, 4], [1, 2, 3, 4]),
        ([1, 2], [2, 3], [1, 2, 2, 3]),
    ],
)
def test_retained_blocks_are_combined_and_released_after_both_queues_are_read(retained, checkpoint_blocks, expected):
    copies = [(10, 11)]
    checkpoints = {"r1": 12}
    original_retained = retained.copy()
    original_checkpoints = checkpoint_blocks.copy()
    scheduler, events = make_scheduler(copies, retained, checkpoints, checkpoint_blocks, step=7)

    metadata = take_step_cache_operations(scheduler)

    assert metadata["kv_cache_block_copies"] is copies
    assert metadata["mamba_prefill_checkpoints"] is checkpoints
    assert events.mock_calls == [call.take_copies(), call.take_checkpoints(), call.free(expected, 8)]
    assert retained == original_retained
    assert checkpoint_blocks == original_checkpoints


def test_tuple_retention_lists_are_supported():
    first, second = object(), object()
    scheduler, events = make_scheduler(retained=(first,), checkpoint_blocks=(second,), step=0)

    metadata = take_step_cache_operations(scheduler)

    assert events.free.call_args == call((first, second), 1)
    # Retention is independent of whether the operation metadata is empty.
    assert metadata == {"kv_cache_block_copies": None, "mamba_prefill_checkpoints": None}


@pytest.mark.parametrize("kind", ["copies", "checkpoints"])
def test_metadata_can_exist_without_retained_blocks(kind):
    operations = [object()]
    scheduler, events = make_scheduler(
        copies=operations if kind == "copies" else None,
        checkpoints=operations if kind == "checkpoints" else None,
    )

    metadata = take_step_cache_operations(scheduler)

    assert metadata == {
        "kv_cache_block_copies": operations if kind == "copies" else None,
        "mamba_prefill_checkpoints": operations if kind == "checkpoints" else None,
    }
    events.free.assert_not_called()


def test_successive_steps_drain_each_queue_once():
    scheduler, events = make_scheduler()
    copy_queue = [(5, 6)]
    checkpoint_queue = [9]

    def take_copies():
        values = copy_queue.copy()
        copy_queue.clear()
        return values, [5] if values else []

    def take_checkpoints():
        values = checkpoint_queue.copy()
        checkpoint_queue.clear()
        return values, [9] if values else []

    events.take_copies.side_effect = take_copies
    events.take_checkpoints.side_effect = take_checkpoints

    first = take_step_cache_operations(scheduler)
    scheduler.sched_step_seq = 1
    second = take_step_cache_operations(scheduler)

    assert first == {"kv_cache_block_copies": [(5, 6)], "mamba_prefill_checkpoints": [9]}
    assert second == {"kv_cache_block_copies": None, "mamba_prefill_checkpoints": None}
    events.free.assert_called_once_with([5, 9], 1)


def test_copy_queue_failure_stops_before_reading_checkpoints():
    scheduler, events = make_scheduler()
    events.take_copies.side_effect = RuntimeError("copy queue failed")

    with pytest.raises(RuntimeError, match="copy queue failed"):
        take_step_cache_operations(scheduler)

    assert events.mock_calls == [call.take_copies()]


@pytest.mark.parametrize("failure", ["checkpoint", "release"])
def test_later_failures_propagate_without_returning_partial_metadata(failure):
    scheduler, events = make_scheduler(copies=[1], retained=[2], checkpoint_blocks=[3])
    error = RuntimeError(failure)
    if failure == "checkpoint":
        events.take_checkpoints.side_effect = error
    else:
        events.free.side_effect = error

    with pytest.raises(RuntimeError) as exc:
        take_step_cache_operations(scheduler)

    assert exc.value is error
    expected = [call.take_copies(), call.take_checkpoints()]
    if failure == "release":
        expected.append(call.free([2, 3], 1))
    assert events.mock_calls == expected

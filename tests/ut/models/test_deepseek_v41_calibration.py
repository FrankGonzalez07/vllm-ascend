# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project

from types import SimpleNamespace

import pytest
import torch

from vllm_ascend.models.deepseek_v41 import calibration
from vllm_ascend.models.deepseek_v41.calibration import C2Calibration

pytestmark = pytest.mark.cpu_test


def group(state=False):
    backend = calibration.DeepseekV41StateBackend if state else object
    return SimpleNamespace(backend=backend)


@pytest.mark.parametrize(
    "attn_groups",
    [[], [[]], [[group()]], [[group(), group()], []]],
)
def test_runner_without_state_groups_needs_no_calibration(attn_groups):
    # Cache configuration is unnecessary when the runner has no state rings.
    assert C2Calibration.for_runner(SimpleNamespace(attn_groups=attn_groups)) is None


def test_runner_selects_every_group_containing_state_backend():
    runner = SimpleNamespace(
        attn_groups=[[group()], [group(), group(True)], [], [group(True), group(True)]],
        kv_cache_config=SimpleNamespace(num_blocks=12),
    )
    result = C2Calibration.for_runner(runner)
    assert result.ring_groups == (1, 3)
    assert result.num_blocks == 12


def test_subclass_backend_is_not_treated_as_state_backend():
    class OtherBackend(calibration.DeepseekV41StateBackend):
        pass

    runner = SimpleNamespace(attn_groups=[[SimpleNamespace(backend=OtherBackend)]])
    assert C2Calibration.for_runner(runner) is None


@pytest.mark.parametrize(
    "num_blocks,num_reqs,expected",
    [
        (0, 1, False),
        (1, 1, False),
        (2, 1, True),
        (8, -1, False),
        (8, 0, False),
        (8, 7, True),
        (8, 8, False),
        (8, 9, False),
    ],
)
def test_capacity_reserves_padding_page(num_blocks, num_reqs, expected):
    assert C2Calibration((0,), num_blocks).fits(num_reqs) is expected


@pytest.mark.parametrize("dtype", [torch.int32, torch.int64])
def test_prepare_separates_ring_writes_from_kv_reads(dtype):
    ring0 = torch.full((4, 3), 7, dtype=dtype)
    kv = torch.tensor([[0, 1, 5], [6, 7, 11], [2, 3, 4], [9, 9, 9]], dtype=dtype)
    ring1 = torch.full((4, 2), 3, dtype=dtype)

    C2Calibration((0, 2), 8).prepare((ring0, kv, ring1), 2)

    assert ring0.tolist() == [[6, 0, 0], [7, 0, 0], [0, 0, 0], [0, 0, 0]]
    assert ring1.tolist() == [[6, 0], [7, 0], [0, 0], [0, 0]]
    assert kv.tolist() == [[0, 1, 5], [0, 1, 5], [2, 3, 4], [9, 9, 9]]
    assert ring0.dtype == dtype
    writes = set(ring0[:2, 0].tolist())
    assert 0 not in writes
    assert writes.isdisjoint(kv[:2].flatten().tolist())


@pytest.mark.parametrize("num_reqs", [-1, 0, 6, 10])
def test_unfittable_batch_clears_only_ring_groups(num_reqs):
    kv = torch.tensor([[1, 2], [3, 4]])
    ring = torch.tensor([[5, 5], [5, 5]])
    before = kv.clone()
    C2Calibration((1,), 6).prepare((kv, ring), num_reqs)
    assert torch.count_nonzero(ring) == 0
    torch.testing.assert_close(kv, before)


@pytest.mark.parametrize("tables", [(), (torch.ones((2, 2), dtype=torch.int32),)])
def test_missing_later_ring_table_leaves_earlier_tables_unchanged(tables):
    original = tuple(t.clone() for t in tables)
    C2Calibration((0, 1), 5).prepare(tables, 1)
    for actual, expected in zip(tables, original):
        torch.testing.assert_close(actual, expected)


def test_maximum_fitting_batch_uses_all_nonzero_pages():
    ring = torch.zeros((3, 1), dtype=torch.int32)
    kv = torch.tensor([[3, 4], [5, 6], [7, 8]], dtype=torch.int32)
    C2Calibration((0,), 4).prepare((ring, kv), 3)
    assert ring[:, 0].tolist() == [1, 2, 3]
    # Only the reserved padding page remains available for synthetic reads.
    assert torch.count_nonzero(kv) == 0


def test_repeated_preparation_replaces_previous_assignment():
    ring = torch.zeros((4, 2), dtype=torch.int64)
    kv = torch.zeros((4, 2), dtype=torch.int64)
    cal = C2Calibration((0,), 10)
    cal.prepare((ring, kv), 3)
    assert ring[:, 0].tolist() == [7, 8, 9, 0]
    cal.prepare((ring, kv), 1)
    assert ring.tolist() == [[9, 0], [0, 0], [0, 0], [0, 0]]
    cal.prepare((ring, kv), 0)
    assert torch.count_nonzero(ring) == 0


def test_noncontiguous_tables_do_not_modify_other_storage():
    base_ring = torch.full((6, 4), 9, dtype=torch.int32)
    base_kv = torch.arange(24, dtype=torch.int32).reshape(6, 4)
    expected_ring = base_ring.clone()
    expected_kv = base_kv.clone()

    C2Calibration((0,), 6).prepare((base_ring[::2, ::2], base_kv[::2, ::2]), 2)

    expected_ring[::2, ::2] = 0
    expected_ring[0, 0] = 4
    expected_ring[2, 0] = 5
    expected_kv[0, ::2] %= 4
    expected_kv[2, ::2] %= 4
    torch.testing.assert_close(base_ring, expected_ring)
    torch.testing.assert_close(base_kv, expected_kv)


def test_incompatible_destination_row_raises():
    ring = torch.zeros((1, 2), dtype=torch.int32)
    with pytest.raises(RuntimeError):
        C2Calibration((0,), 6).prepare((ring,), 2)

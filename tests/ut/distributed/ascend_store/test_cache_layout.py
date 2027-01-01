# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project

from dataclasses import FrozenInstanceError

import pytest

from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.cache_layout import GroupBufferLayout

pytestmark = pytest.mark.cpu_test


def test_default_layout_uses_contiguous_blocks():
    layout = GroupBufferLayout.from_buffers([1000, 5000], [64, 128])

    assert layout.base_addresses == (1000, 5000)
    assert layout.block_lengths == (64, 128)
    assert layout.block_strides == (64, 128)
    assert layout.segments == ((0, 1), (0, 1))
    assert layout.layer_offsets is None
    assert layout.num_layers == 1
    assert layout.address_spans(0, 16, block_id=2, block_size=16) == ([1128, 5256], [64, 128])


def test_broadcasts_lengths_and_strides_to_all_buffers():
    layout = GroupBufferLayout.from_buffers([1000, 3000, 5000, 7000, 9000], [64, 128], [80, 160])

    assert layout.block_lengths == (64, 128, 64, 128, 64)
    assert layout.block_strides == (80, 160, 80, 160, 80)


def test_layout_is_immutable_snapshot_of_input_lists():
    bases = [1000, 2000]
    lengths = [64]
    strides = [96]
    segments = [(0, 2), (1, 2)]
    offsets = [0, 1, 2]
    layout = GroupBufferLayout.from_buffers(bases, lengths, strides, segments, offsets, num_layers=2)
    snapshot = GroupBufferLayout.from_buffers(bases, lengths, strides, segments, offsets, num_layers=2)

    for values in (bases, lengths, strides, segments, offsets):
        values.clear()

    assert layout == snapshot
    assert {layout: "cached"}[snapshot] == "cached"
    assert layout.base_addresses == (1000, 2000)
    with pytest.raises(FrozenInstanceError):
        layout.num_layers = 3


@pytest.mark.parametrize("bases", [[], [1000, 2000]])
def test_missing_block_lengths_produces_no_transfers(bases):
    layout = GroupBufferLayout.from_buffers(bases, [], block_strides=[128])

    assert layout.block_lengths == ()
    assert layout.block_strides == ()
    assert layout.address_spans(0, 8, block_id=0, block_size=8) == ([], [])


def test_empty_buffer_list_produces_empty_layout():
    layout = GroupBufferLayout.from_buffers([], [64], block_strides=[80])

    assert layout.base_addresses == ()
    assert layout.block_lengths == ()
    assert layout.block_strides == ()
    assert layout.segments == ()
    assert layout.address_spans(0, 4, block_id=1, block_size=4) == ([], [])


def test_empty_optional_lists_restore_contiguous_defaults():
    layout = GroupBufferLayout.from_buffers([1000, 2000], [32], block_strides=[], segments=[])

    assert layout.block_strides == (32, 32)
    assert layout.segments == ((0, 1), (0, 1))


@pytest.mark.parametrize(
    "layer,expected",
    [(0, (0, 2)), (1, (2, 4)), (2, (4, 6))],
)
def test_uniform_layer_ranges(layer, expected):
    layout = GroupBufferLayout.from_buffers([1000, 2000, 3000, 4000, 5000, 6000], [32], num_layers=3)
    assert layout.layer_range(layer) == expected


def test_single_layer_spans_all_buffers_and_zero_layers_gives_empty_range():
    layout = GroupBufferLayout.from_buffers([1000, 2000, 3000], [32])
    assert layout.layer_range(0) == (0, 3)

    empty = GroupBufferLayout.from_buffers([1000], [32], num_layers=0)
    assert empty.layer_range(0) == (0, 0)


def test_explicit_layer_offsets_support_uneven_and_empty_layers():
    layout = GroupBufferLayout.from_buffers(
        [1000, 2000, 3000],
        [32, 64, 128],
        layer_offsets=[0, 1, 1, 3],
        num_layers=3,
    )

    assert [layout.layer_range(i) for i in range(3)] == [(0, 1), (1, 1), (1, 3)]
    start, end = layout.layer_range(2)
    assert layout.address_spans(2, 6, block_id=3, block_size=8, entry_start=start, entry_end=end) == (
        [2000 + 3 * 64 + 16, 3000 + 3 * 128 + 32],
        [32, 64],
    )
    start, end = layout.layer_range(1)
    assert layout.address_spans(0, 8, block_id=0, block_size=8, entry_start=start, entry_end=end) == ([], [])


@pytest.mark.parametrize(
    "offsets,layer",
    [([], 0), ([0, 1], 1), ([0, 1], 10)],
)
def test_explicit_offsets_reject_layers_without_a_following_boundary(offsets, layer):
    layout = GroupBufferLayout.from_buffers([1000], [32], layer_offsets=offsets, num_layers=1)
    with pytest.raises(IndexError):
        layout.layer_range(layer)


@pytest.mark.parametrize(
    "start,end,block_id,expected_address,expected_size",
    [
        (0, 16, 0, 1000, 128),
        (0, 1, 0, 1000, 8),
        (15, 16, 1, 1270, 8),
        (16, 32, 4, 1600, 128),
        (35, 39, 2, 1324, 32),
        (63, 64, 0, 1120, 8),
    ],
)
def test_partial_ranges_use_offsets_within_their_block(start, end, block_id, expected_address, expected_size):
    layout = GroupBufferLayout.from_buffers([1000], [128], [150])
    assert layout.address_spans(start, end, block_id=block_id, block_size=16) == (
        [expected_address],
        [expected_size],
    )


@pytest.mark.parametrize("start,end", [(0, 0), (5, 5), (16, 16), (9, 3)])
def test_empty_or_reversed_token_ranges_copy_nothing(start, end):
    layout = GroupBufferLayout.from_buffers([1000, 2000], [64])
    assert layout.address_spans(start, end, block_id=0, block_size=16) == ([], [])


@pytest.fixture
def segmented_layout():
    # Store the later segment first to verify that result order follows buffer order.
    return GroupBufferLayout.from_buffers(
        [8000, 1000, 4000],
        [32, 64, 16],
        block_strides=[100, 200, 300],
        segments=[(2, 3), (0, 3), (1, 3)],
    )


@pytest.mark.parametrize(
    "start,end,addresses,sizes",
    [
        (12, 24, [8200, 1400, 4600], [32, 64, 16]),
        (12, 16, [1400], [64]),
        (16, 20, [4600], [16]),
        (20, 24, [8200], [32]),
        (15, 17, [1448, 4600], [16, 4]),
        (17, 22, [8200, 4604], [16, 12]),
        (21, 23, [8208], [16]),
        (25, 28, [1416], [48]),
    ],
)
def test_segmented_layout_clips_each_intersecting_segment(segmented_layout, start, end, addresses, sizes):
    assert segmented_layout.address_spans(start, end, block_id=2, block_size=12) == (addresses, sizes)


@pytest.mark.parametrize(
    "entry_start,entry_end,expected",
    [
        (0, None, ([8000, 1000, 4000], [32, 64, 16])),
        (0, 0, ([], [])),
        (1, 2, ([1000], [64])),
        (1, None, ([1000, 4000], [64, 16])),
        (2, 3, ([4000], [16])),
        (2, 1, ([], [])),
        (3, None, ([], [])),
    ],
)
def test_entry_selection_is_half_open(segmented_layout, entry_start, entry_end, expected):
    assert (
        segmented_layout.address_spans(0, 12, block_id=0, block_size=12, entry_start=entry_start, entry_end=entry_end)
        == expected
    )


def test_split_ranges_cover_the_same_bytes_when_bytes_per_token_is_fractional():
    layout = GroupBufferLayout.from_buffers([1000], [5])
    copied = []
    previous_end = 1000
    for token in range(8):
        addresses, sizes = layout.address_spans(token, token + 1, block_id=0, block_size=8)
        assert addresses == [previous_end]
        copied.extend(range(addresses[0], addresses[0] + sizes[0]))
        previous_end += sizes[0]

    assert copied == list(range(1000, 1005))


def test_zero_block_size_is_rejected_for_nonempty_layout():
    layout = GroupBufferLayout.from_buffers([1000], [32])
    with pytest.raises(ZeroDivisionError):
        layout.address_spans(0, 1, block_id=0, block_size=0)


def test_out_of_range_entry_end_raises_index_error(segmented_layout):
    with pytest.raises(IndexError):
        segmented_layout.address_spans(0, 12, block_id=0, block_size=12, entry_start=2, entry_end=4)

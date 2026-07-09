# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Regression tests for the Dynamic SD batch-size schedule helpers.

These tests exercise the pure schedule-lookup builder and are CPU-only (no
model load / GPU required). Scheduler-integration and end-to-end draft-model
tests require a GPU and are run separately.
"""

import pytest

from vllm.v1.spec_decode.dynamic.utils import (
    build_dynamic_sd_q0_lookup,
    build_dynamic_sd_schedule_lookup,
)


def _make_lookup(
    num_speculative_tokens_per_batch_size,
    *,
    max_batch_size: int = 256,
    runtime_num_speculative_tokens: int = 3,
) -> list[int]:
    return build_dynamic_sd_schedule_lookup(
        num_speculative_tokens_per_batch_size=num_speculative_tokens_per_batch_size,
        vllm_max_batch_size=max_batch_size,
        vllm_num_speculative_tokens=runtime_num_speculative_tokens,
    )


def test_dynamic_sd_uses_batch_size_schedule():
    dynamic_sd_lookup = _make_lookup(
        [
            (1, 16, 3),
            (32, 128, 2),
            (256, 2048, 0),
        ]
    )

    assert dynamic_sd_lookup[1] == 3
    assert dynamic_sd_lookup[16] == 3
    assert dynamic_sd_lookup[17] == 3
    assert dynamic_sd_lookup[31] == 3
    assert dynamic_sd_lookup[32] == 2
    assert dynamic_sd_lookup[128] == 2
    assert dynamic_sd_lookup[129] == 2
    assert dynamic_sd_lookup[255] == 2
    assert dynamic_sd_lookup[256] == 0


def test_dynamic_sd_requires_schedule_starting_at_batch_size_one():
    with pytest.raises(ValueError, match="must start at 1"):
        _make_lookup([(2, 16, 3)])


def test_dynamic_sd_clamps_k_to_runtime_max():
    dynamic_sd_lookup = _make_lookup(
        [(1, 256, 4)],
        runtime_num_speculative_tokens=3,
    )

    assert dynamic_sd_lookup[1] == 3
    assert dynamic_sd_lookup[256] == 3


def test_dynamic_sd_rejects_invalid_schedule_entry():
    with pytest.raises(ValueError, match="3-item sequence"):
        _make_lookup([(1, 16, 3), (32, 64)])  # type: ignore[list-item]


def test_dynamic_sd_rejects_overlapping_ranges():
    with pytest.raises(ValueError, match="non-overlapping and sorted"):
        _make_lookup([(1, 16, 3), (16, 32, 2)])


def test_dynamic_sd_rejects_negative_k():
    with pytest.raises(ValueError, match="values must be >= 0"):
        _make_lookup([(1, 16, -1)])


def test_dynamic_sd_rejects_empty_schedule():
    with pytest.raises(ValueError, match="must not be empty"):
        _make_lookup([])


def test_dynamic_sd_requires_schedule_config():
    with pytest.raises(
        ValueError, match="num_speculative_tokens_per_batch_size is required"
    ):
        build_dynamic_sd_schedule_lookup(
            None,
            vllm_max_batch_size=256,
            vllm_num_speculative_tokens=3,
        )


def test_dynamic_sd_lookup_rejects_invalid_batch_size_queries():
    dynamic_sd_lookup = _make_lookup([(1, 256, 3)])

    assert dynamic_sd_lookup[0] == 0
    with pytest.raises(IndexError):
        _ = dynamic_sd_lookup[257]


def test_dynamic_sd_carries_forward_k_in_gaps():
    # Gap 17-31 should carry forward K=3 from the preceding range.
    dynamic_sd_lookup = _make_lookup([(1, 16, 3), (32, 128, 2)])
    assert dynamic_sd_lookup[16] == 3
    assert dynamic_sd_lookup[17] == 3
    assert dynamic_sd_lookup[31] == 3
    assert dynamic_sd_lookup[32] == 2
    # Tail beyond the last configured range carries forward the last K.
    assert dynamic_sd_lookup[129] == 2
    assert dynamic_sd_lookup[256] == 2


def _make_q0_lookup(
    num_speculative_tokens_per_batch_size,
    *,
    max_batch_size: int = 256,
    runtime_num_speculative_tokens: int = 3,
    extra_slots: int = 2,
) -> list[int]:
    return build_dynamic_sd_q0_lookup(
        num_speculative_tokens_per_batch_size=num_speculative_tokens_per_batch_size,
        vllm_max_batch_size=max_batch_size,
        vllm_num_speculative_tokens=runtime_num_speculative_tokens,
        extra_slots=extra_slots,
    )


def test_dynamic_sd_q0_lookup_is_k_lookup_plus_extra_slots():
    # forward_0's per-batch-size q0 (num_reqs * q0 == its FULL-cudagraph
    # warmup shape) must track the K the scheduler chose for that batch size,
    # offset by the bonus token + extend_all_queries_by_N's extra slot.
    schedule = [(1, 16, 3), (32, 128, 2), (256, 2048, 0)]
    k_lookup = _make_lookup(schedule)
    q0_lookup = _make_q0_lookup(schedule)

    for batch_size in (1, 16, 17, 31, 32, 128, 129, 255, 256):
        assert q0_lookup[batch_size] == k_lookup[batch_size] + 2


def test_dynamic_sd_q0_lookup_respects_extra_slots_arg():
    q0_lookup = _make_q0_lookup([(1, 256, 3)], extra_slots=5)
    assert q0_lookup[1] == 3 + 5


def test_dynamic_sd_q0_lookup_handles_k_zero_bucket():
    # A batch size mapped to K=0 (drafting disabled at that load) still needs
    # a forward_0 shape -- it keeps the drafter KV cache in sync even though
    # it produces no draft tokens.
    q0_lookup = _make_q0_lookup([(1, 16, 3), (256, 2048, 0)])
    assert q0_lookup[256] == 2

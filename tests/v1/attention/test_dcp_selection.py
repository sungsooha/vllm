# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The arithmetic that places keys on DCP ranks and merges their selections."""

import pytest
import torch

from vllm.v1.attention.ops.dcp import (
    dcp_global_position,
    dcp_key_owner,
    dcp_local_bound,
    dcp_local_count,
    dcp_merge_topk,
    dcp_own_selection,
)

SHAPES = [(2, 1), (2, 64), (4, 1), (4, 64), (8, 16)]


@pytest.mark.parametrize("world,interleave", SHAPES)
def test_owner_and_local_index_round_trip(world, interleave):
    positions = torch.arange(1000)
    owner, local = dcp_key_owner(positions, world, interleave)
    for rank in range(world):
        mine = owner == rank
        back = dcp_global_position(local[mine], rank, world, interleave)
        assert torch.equal(back, positions[mine])


@pytest.mark.parametrize("world,interleave", SHAPES)
def test_local_count_matches_owner(world, interleave):
    lengths = torch.tensor([0, 1, 7, 63, 64, 65, 300, 999], dtype=torch.int32)
    positions = torch.arange(int(lengths.max()))
    owner, _ = dcp_key_owner(positions, world, interleave)
    for rank in range(world):
        expected = torch.tensor(
            [int((owner[:n] == rank).sum()) for n in lengths], dtype=torch.int32
        )
        counted = dcp_local_count(lengths, rank, world, interleave)
        assert counted.dtype == lengths.dtype
        assert torch.equal(counted, expected)


@pytest.mark.parametrize("world,interleave", SHAPES)
def test_local_bound_covers_every_rank(world, interleave):
    for length in (1, 7, 64, 65, 300, 999):
        lengths = torch.tensor([length])
        counts = [
            int(dcp_local_count(lengths, rank, world, interleave))
            for rank in range(world)
        ]
        bound = dcp_local_bound(length, world, interleave)
        assert bound >= max(counts)
        assert bound <= length


@pytest.mark.parametrize("world,interleave", SHAPES)
def test_merged_top_k_is_the_global_top_k(world, interleave):
    torch.manual_seed(0)
    rows, k, context = 4, 8, 600
    positions = torch.arange(context)
    owner, local = dcp_key_owner(positions, world, interleave)
    scores = torch.randn(rows, context)

    shard_scores, shard_ids = [], []
    for rank in range(world):
        mine = positions[owner == rank]
        top = scores[:, mine].topk(k, dim=-1)
        shard_scores.append(top.values)
        shard_ids.append(local[owner == rank][top.indices])
    merged = dcp_merge_topk(
        torch.stack(shard_scores), torch.stack(shard_ids), world, interleave, k
    )

    expected = scores.topk(k, dim=-1).indices
    assert torch.equal(merged.sort(-1).values, expected.sort(-1).values)


@pytest.mark.parametrize("world,interleave", SHAPES)
def test_own_selection_keeps_only_this_rank_keys(world, interleave):
    torch.manual_seed(0)
    rows, k, context = 4, 16, 600
    selected = torch.stack(
        [torch.randperm(context)[:k] for _ in range(rows)]
    ).contiguous()
    owner, local = dcp_key_owner(selected, world, interleave)
    for rank in range(world):
        out = torch.full((rows, k), -1, dtype=torch.int32)
        dcp_own_selection(selected, world, rank, interleave, out)
        for row in range(rows):
            kept = out[row][out[row] >= 0]
            assert torch.equal(kept, local[row][owner[row] == rank].to(kept.dtype))

# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""When an indexer cache may share its core's block table, on CPU."""

import pytest

from vllm.config import (
    CacheConfig,
    DeviceConfig,
    ModelConfig,
    ParallelConfig,
    VllmConfig,
)
from vllm.config.vllm import set_current_vllm_config
from vllm.models.nemotron_shortcut.nvidia.sdsa import SdsaConfig
from vllm.models.nemotron_shortcut.nvidia.sdsa.attention import SdsaIndexerCache
from vllm.models.nemotron_shortcut.nvidia.sdsa.kv_cache_grouping import _token_span
from vllm.models.nemotron_shortcut.nvidia.sdsa.prefill import indexer_page_factor

BLOCK = 64


def parallel(world: int) -> ParallelConfig:
    return ParallelConfig(tensor_parallel_size=world, decode_context_parallel_size=world)


@pytest.mark.parametrize("world", [1, 2, 4])
@pytest.mark.parametrize("shard_indexer", [False, True])
def test_page_factor_is_one_unless_the_indexer_is_whole(world, shard_indexer):
    config = SdsaConfig(indexer_dtype="bf16", shard_indexer=shard_indexer)
    factor = indexer_page_factor(config, parallel(world))
    assert factor == (1 if shard_indexer else world)


@pytest.mark.parametrize("world", [1, 2, 4])
@pytest.mark.parametrize("shard_indexer", [False, True])
def test_indexer_block_spans_what_the_core_block_spans(world, shard_indexer):
    """The core is always divided, so its block id spans BLOCK * world tokens.
    The indexer must span the same, whole or divided."""
    cache_config = CacheConfig(block_size=BLOCK)
    vllm_config = VllmConfig(
        model_config=ModelConfig(model="deepseek-ai/DeepSeek-V2-Lite"),
        cache_config=cache_config,
        parallel_config=parallel(world),
        device_config=DeviceConfig(device="cpu"),
    )
    sdsa_config = SdsaConfig(indexer_dtype="bf16", shard_indexer=shard_indexer)
    with set_current_vllm_config(vllm_config):
        cache = SdsaIndexerCache(sdsa_config, "layer.indexer.cache", cache_config)
        spec = cache.get_kv_cache_config(vllm_config).spec

    core_span = _token_span(BLOCK, True, world)
    assert _token_span(spec.block_size, spec.dcp_sharded, world) == core_span


def test_a_wrong_block_size_is_not_admitted():
    assert _token_span(BLOCK, False, 4) != _token_span(BLOCK, True, 4)

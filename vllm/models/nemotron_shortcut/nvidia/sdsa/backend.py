# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import math
import os
from dataclasses import dataclass, replace
from typing import ClassVar

import numpy as np
import torch

from vllm import _custom_ops as ops
from vllm.config import VllmConfig, get_current_vllm_config
from vllm.config.cache import CacheDType
from vllm.distributed.parallel_state import get_dcp_group
from vllm.forward_context import get_forward_context
from vllm.logger import init_logger
from vllm.models.nemotron_shortcut.nvidia.sdsa.flashinfer_ops import (
    has_nvfp4_kv_conversion,
)
from vllm.models.nemotron_shortcut.nvidia.sdsa.prefill import (
    GROUP_UNION_MASKS_KERNEL,
    PAGE,
    SdsaConfig,
    SdsaPrefillPlan,
    _fused,
    _sample_capacity,
    _sample_offsets,
    indexer_block_factor,
    union_columns,
    union_group,
)
from vllm.platforms.interface import DeviceCapability
from vllm.utils.platform_utils import num_compute_units
from vllm.utils.torch_utils import (
    async_tensor_h2d,
    nvfp4_kv_cache_full_dim,
    nvfp4_split_data_scale,
)
from vllm.v1.attention.backend import (
    AttentionBackend,
    AttentionCGSupport,
    AttentionImpl,
    AttentionMetadata,
    AttentionMetadataBuilder,
    AttentionType,
    CommonAttentionMetadata,
    MultipleOf,
)
from vllm.v1.attention.backends.utils import split_decodes_and_prefills
from vllm.v1.attention.ops.dcp import (
    cp_lse_ag_out_rs,
    dcp_a2a_lse_reduce,
    dcp_local_count,
    dcp_own_selection,
)
from vllm.v1.kv_cache_interface import (
    AttentionSpec,
    KVCacheLayout,
    KVCacheSpec,
    is_quantized_kv_cache,
)
from vllm.v1.worker.workspace import current_workspace_manager

logger = init_logger(__name__)

_LOG2E = math.log2(math.e)
_LSE_PROBE = os.environ.get("SDSA_LSE_PROBE") == "1"
_OUT_PROBE = os.environ.get("SDSA_OUT_PROBE") == "1"
_RANK_PROBE = os.environ.get("SDSA_RANK_PROBE") == "1"

# Does this core already return its LSE in base 2? The combine takes one flag.
_CORE_LSE_IS_BASE2 = {
    "token": True,  # trtllm-gen: lse = log2e * m + log2(d)
    "fa4": False,  # FA4 multiplies its base-2 value by ln 2 on the way out
    "union": False,  # FA4 over a group's union of keys
}

SDSA_CORE_HEAD_SIZE = 256


class SdsaIndexerBackend(AttentionBackend):
    """The indexer's key cache: packed NVFP4 keys and their scales."""

    @staticmethod
    def get_name() -> str:
        return "NEMOTRON_SHORTCUT_SDSA_INDEXER"

    @staticmethod
    def get_builder_cls() -> type[AttentionMetadataBuilder]:
        return SdsaIndexerMetadataBuilder

    @staticmethod
    def get_supported_kernel_block_sizes(
        kv_cache_spec: KVCacheSpec | None = None,
    ) -> list[int | MultipleOf]:
        return [PAGE]

    @classmethod
    def supports_device_cpu_query_lens_mismatch(cls) -> bool:
        return False


@dataclass
class SdsaPagesMetadata(AttentionMetadata):
    """A step's token count and each request's pages, shared by the indexer
    cache and the core: they locate the indexer's keys and map its selected
    keys to core cache slots."""

    num_actual_tokens: int
    block_table: torch.Tensor


class SdsaPagesMetadataBuilder(AttentionMetadataBuilder[SdsaPagesMetadata]):
    # CUDA graphs for pure-decode steps, speculative ones included.
    _cudagraph_support: ClassVar[AttentionCGSupport] = AttentionCGSupport.UNIFORM_BATCH

    # AttentionMetadataBuilder declares __init__ abstract.
    def __init__(
        self,
        kv_cache_spec: KVCacheSpec,
        layer_names: list[str],
        vllm_config: VllmConfig,
        device: torch.device,
    ) -> None:
        super().__init__(kv_cache_spec, layer_names, vllm_config, device)

    def build(
        self,
        common_prefix_len: int,
        common_attn_metadata: CommonAttentionMetadata,
        fast_build: bool = False,
    ) -> SdsaPagesMetadata:
        return SdsaPagesMetadata(
            num_actual_tokens=common_attn_metadata.num_actual_tokens,
            block_table=common_attn_metadata.block_table_tensor,
        )


def indexer_pages(
    table: torch.Tensor, world: int, *, out: torch.Tensor | None = None
) -> torch.Tensor:
    """The indexer's pages inside the core's blocks: c becomes c*W .. c*W+W-1.

    The indexer is whole on every rank while the core is shared out, so a
    block id locates W times as many indexer pages as core pages.
    """
    if world == 1:
        return table
    offsets = torch.arange(world, device=table.device, dtype=table.dtype)
    if out is None:
        return (table[:, :, None] * world + offsets).flatten(1)
    pages = out.unflatten(1, (table.shape[1], world))
    torch.mul(table[:, :, None].expand_as(pages), world, out=pages)
    pages.add_(offsets)
    return out


def indexer_slots(
    table: torch.Tensor,
    common: CommonAttentionMetadata,
    world: int,
    *,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Where each live token's indexer key goes, by its whole-context position.

    Every rank writes every token, so this cannot come from the core's slot
    mapping, which holds -1 for a key another rank owns. int64 throughout, as
    the NVFP4 writer takes and so the page product cannot overflow.

    `num_actual_tokens` counts the padding too. Only the rows a query covers
    get a place; the rest keep -1 and are not written.
    """
    if world == 1:
        # Nothing is shared out, so the engine's own mapping is already right,
        # and it marks the rows a dummy step must not write.
        return common.slot_mapping
    starts = common.query_start_loc
    covered = int(common.query_start_loc_cpu[-1])
    if out is None:
        out = torch.empty(
            common.num_actual_tokens, dtype=torch.int64, device=starts.device
        )
    slots = out.fill_(-1)
    if not covered:
        return slots
    lens = starts[1:] - starts[:-1]
    request = torch.arange(common.num_reqs, device=starts.device).repeat_interleave(
        lens, output_size=covered
    )
    positions = common.positions
    if positions is None:
        # Microbatch splitting drops them, so read them off the lengths.
        within = torch.arange(covered, device=starts.device) - starts[request]
        positions = common.seq_lens[request] - lens[request] + within
    positions = positions[:covered].to(torch.int64)
    page = table[request, positions // PAGE].to(torch.int64)
    # Block 0 is the reserved null block. A row with no block of its own
    # points there, and it must never be written.
    place = torch.where(page > 0, page * PAGE + positions % PAGE, -1)
    slots[:covered] = place
    return slots


@dataclass
class SdsaIndexerMetadata(SdsaPagesMetadata):
    """Decode requests come first, `decode_rows` tokens each (1 + k with k
    drafts; unequal ones as one-row requests), with their pages in
    `block_table`; the prefill plan covers the rest of the batch. A decode
    request takes the dense or the fused selector (SdsaConfig.decode_fused):
    its length for the one it does not take is 0, and a selector that takes
    none has no lengths. `fused_ends` are its rows' ends in its 128-row tile.
    The step's query tokens go to query rows query_slots: decode tokens to
    their own rows, then prefill tokens to their rows in the plan's tiles."""

    num_decodes: int
    decode_rows: int
    query_slots: torch.Tensor
    token_requests: torch.Tensor
    dense_lens: torch.Tensor | None
    fused_lens: torch.Tensor | None
    fused_ends: torch.Tensor
    sample_offsets: torch.Tensor
    prefill: SdsaPrefillPlan | None
    kv_interleave: int
    # Set when this rank scores only its own keys and the ranks merge.
    shard_indexer: bool
    dcp_rank: int
    dcp_world_size: int
    # The indexer's own addressing. `block_table` stays the core's.
    indexer_table: torch.Tensor
    indexer_slots: torch.Tensor


class SdsaIndexerMetadataBuilder(SdsaPagesMetadataBuilder):
    # The JIT warm-up of the union core needs the block table's width.
    requires_block_table_width = True

    def __init__(self, *args, block_table_width: int, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self._init_reorder_batch_threshold(
            1, supports_spec_as_decode=True, supports_dcp_with_varlen=True
        )
        assert self.reorder_batch_threshold is not None
        config, device = self.vllm_config, self.device
        # Only the attention impl gets this from its base; a builder asks.
        try:
            self.dcp_world_size = get_dcp_group().world_size
            self.dcp_rank = get_dcp_group().rank_in_group
        except AssertionError:  # not initialised, as in a test
            self.dcp_world_size, self.dcp_rank = 1, 0
        # The SDSA layers of a model share one config; their indexer caches,
        # this builder's layers, hold it.
        context = config.compilation_config.static_forward_context
        self.sdsa_config = context[self.layer_names[0]].sdsa_config
        # Divided, the ranks score different keys and merge their selections.
        self.shard_indexer = (
            indexer_block_factor(self.sdsa_config, config.parallel_config) == 1
            and self.dcp_world_size > 1
        )
        # Pages of PAGE keys that one core block holds, and 1 wherever the
        # indexer shares the core's addressing, which keeps the engine's own
        # slot mapping in use. A whole indexer under DCP is the one case that
        # addresses its cache itself, and there its block spans what this rank
        # must reach for a core block, so its block size answers it. The block
        # factor answers it only when the block size is PAGE, and it need not
        # be: a mamba layer can force a larger one.
        whole_under_dcp = self.dcp_world_size > 1 and not self.shard_indexer
        block_factor = indexer_block_factor(self.sdsa_config, config.parallel_config)
        self.page_factor = (
            self.kv_cache_spec.block_size * block_factor // PAGE
            if whole_under_dcp
            else 1
        )
        # Decode requests, or their tokens when flattened.
        rows = config.scheduler_config.max_num_seqs * self.reorder_batch_threshold
        self.token_requests = torch.zeros(rows, dtype=torch.int32, device=device)
        self.decode_slots = torch.arange(rows, dtype=torch.int64, device=device)
        self.dense_lens, self.fused_lens = torch.zeros(2, rows).to(self.token_requests)
        self.fused_ends = torch.zeros(rows, 128).to(self.token_requests)
        self._indexer_table: torch.Tensor | None = None
        self._indexer_slots: torch.Tensor | None = None
        self._decode_indexer_table: torch.Tensor | None = None
        self._decode_core_table: torch.Tensor | None = None
        self._indexer_table_width = block_table_width
        if self.page_factor > 1:
            columns = block_table_width * self.page_factor
            # Flat storage keeps narrower tables contiguous without copying.
            self._indexer_table = torch.empty(
                config.scheduler_config.max_num_seqs * columns,
                dtype=torch.int32,
                device=device,
            )
            self._decode_indexer_table = torch.empty(
                rows * columns, dtype=torch.int32, device=device
            )
            self._indexer_slots = torch.empty(
                config.scheduler_config.max_num_batched_tokens,
                dtype=torch.int64,
                device=device,
            )
        if self.shard_indexer and self.reorder_batch_threshold > 1:
            # Uniform multi-row DCP verification is flattened as well, so its
            # gathered tables can be consumed inside a FULL graph.
            self._decode_core_table = torch.empty(
                rows * block_table_width, dtype=torch.int32, device=device
            )
            self._decode_indexer_table = self._decode_core_table
        capacity = _sample_capacity(config.model_config.max_model_len)
        self.sample_offsets = _sample_offsets(capacity, device)
        self.heads = config.model_config.get_num_attention_heads(config.parallel_config)
        # The JIT warm-up builds the union core's kernels at startup. The
        # config can pick the union core if it picks it for a small step.
        small_step_core = self.sdsa_config.prefill(
            heads=self.heads,
            context=PAGE,
            rows=PAGE,
            kv_cache_dtype=config.cache_config.cache_dtype,
        )
        if small_step_core == "union":
            group = union_group(self.heads)
            max_model_len = config.model_config.max_model_len
            columns = union_columns(group, self.sdsa_config.top_k, max_model_len)
            GROUP_UNION_MASKS_KERNEL.register_warmup(
                group=group,
                top_k=self.sdsa_config.top_k,
                max_model_len=max_model_len,
                table_pages=block_table_width,
                columns=columns,
            )

    def build(
        self,
        common_prefix_len: int,
        common_attn_metadata: CommonAttentionMetadata,
        fast_build: bool = False,
    ) -> SdsaIndexerMetadata:
        common = common_attn_metadata
        # vLLM's indexer builder (DeepseekV32IndexerMetadataBuilder) uses this
        # split too. It puts the decode requests first in the batch.
        assert self.reorder_batch_threshold is not None
        num_decodes, num_prefills, _, _ = split_decodes_and_prefills(
            common, decode_threshold=self.reorder_batch_threshold
        )
        query_lens = torch.diff(common.query_start_loc_cpu)
        rows = int(query_lens[:num_decodes].max()) if num_decodes else 1
        lengths = common.seq_lens[:num_decodes]
        # Read here, not when a layer is built: the engine settles it while it
        # sizes the caches, and the builder runs after that.
        interleave = self.vllm_config.parallel_config.cp_kv_cache_interleave_size
        # Built over the whole batch and before the flattening below, so the
        # two decode tables stay row for row.
        page_out = slot_out = None
        if self._indexer_table is not None:
            requests, columns = common.block_table_tensor.shape
            if (
                requests > self.vllm_config.scheduler_config.max_num_seqs
                or columns > self._indexer_table_width
            ):
                raise ValueError("SDSA indexer block table exceeds builder capacity")
            assert self._indexer_slots is not None
            if common.num_actual_tokens > len(self._indexer_slots):
                raise ValueError("SDSA indexer tokens exceed builder capacity")
            columns *= self.page_factor
            page_out = self._indexer_table[: requests * columns].view(requests, columns)
            slot_out = self._indexer_slots[: common.num_actual_tokens]
        whole_indexer = indexer_pages(
            common.block_table_tensor, self.page_factor, out=page_out
        )
        write_slots = indexer_slots(
            whole_indexer, common, self.page_factor, out=slot_out
        )
        table = common.block_table_tensor[:num_decodes]
        decode_indexer = whole_indexer[:num_decodes]
        unequal_rows = bool(
            ((query_lens[:num_decodes] != rows) & (query_lens[:num_decodes] > 0)).any()
        )
        if unequal_rows or (self.shard_indexer and rows > 1):
            # Decodes of unequal lengths: each token a one-row decode of its own
            # length, as vLLM's indexer builder flattens them. A divided indexer
            # flattens its verification rows too, because consecutive global
            # tokens need not extend this rank's own prefix by one key.
            starts = common.query_start_loc[: num_decodes + 1]
            # Not num_tokens: a uniform step pads it, and this branch now takes
            # uniform steps too.
            covered = int(common.query_start_loc_cpu[num_decodes])
            request = torch.arange(num_decodes, device=self.device).repeat_interleave(
                starts.diff(), output_size=covered
            )
            token = torch.arange(covered, device=self.device)
            lengths = lengths[request] - starts[request + 1] + token + 1
            if self._decode_core_table is None:
                table = table[request]
            else:
                columns = table.shape[1]
                if covered * columns > self._decode_core_table.numel():
                    raise ValueError("SDSA core decode table exceeds builder capacity")
                core_out = self._decode_core_table[: covered * columns].view(
                    covered, columns
                )
                torch.index_select(table, 0, request, out=core_out)
                table = core_out
            if self._decode_core_table is not None:
                decode_indexer = table
            elif self._decode_indexer_table is None:
                decode_indexer = decode_indexer[request]
            else:
                columns = decode_indexer.shape[1]
                if covered * columns > self._decode_indexer_table.numel():
                    raise ValueError(
                        "SDSA indexer decode table exceeds builder capacity"
                    )
                out = self._decode_indexer_table[: covered * columns].view(
                    covered, columns
                )
                torch.index_select(decode_indexer, 0, request, out=out)
                decode_indexer = out
            num_decodes, rows = covered, 1
        if self.shard_indexer:
            # The rows hold whole-context lengths; a divided indexer scores
            # only this rank's share of them.
            lengths = dcp_local_count(
                lengths, self.dcp_rank, self.dcp_world_size, interleave
            )
        rule = self.sdsa_config.fused("decode", self.dcp_world_size)
        fused = _fused(rule, lengths)
        dense_lens = fused_lens = None
        if rule is not True:
            dense_lens = self.dense_lens[:num_decodes]
            dense_lens.copy_(lengths.masked_fill(fused, 0))
        if rule is not False:
            fused_lens = self.fused_lens[:num_decodes]
            fused_lens.copy_(lengths.masked_fill(~fused, 0))
            column = torch.arange(128, device=self.device)
            ends = (fused_lens[:, None] - rows + 1 + column).clamp(min=0)
            self.fused_ends[:num_decodes] = ends.masked_fill(column >= rows, 0)
        tokens = self.token_requests[: num_decodes * rows]
        torch.arange(len(tokens), out=tokens).floor_divide_(rows)
        prefill = None
        if num_prefills or rule is not False:
            self.sample_offsets.copy_(
                _sample_offsets(len(self.sample_offsets), self.device)
            )
        if num_prefills:
            requests = slice(common.num_reqs - num_prefills, common.num_reqs)
            seq_lens = common.seq_lens_cpu_upper_bound
            assert seq_lens is not None
            prefill = SdsaPrefillPlan(
                first_row=num_decodes * rows,
                query_lens=tuple(query_lens[requests].tolist()),
                context_lens=tuple(seq_lens[requests].tolist()),
                seq_lens=common.seq_lens[requests],
                block_table=common.block_table_tensor[requests],
                indexer_table=whole_indexer[requests],
                sample_offsets=self.sample_offsets,
                heads=self.heads,
                config=self.sdsa_config,
                kv_cache_dtype=self.vllm_config.cache_config.cache_dtype,
                interleave=interleave,
            )
        return SdsaIndexerMetadata(
            num_actual_tokens=common.num_actual_tokens,
            block_table=table,
            num_decodes=num_decodes,
            decode_rows=rows,
            query_slots=(
                self.decode_slots[: len(tokens)]
                if prefill is None
                else prefill.query_slots
            ),
            token_requests=tokens,
            dense_lens=dense_lens,
            fused_lens=fused_lens,
            fused_ends=self.fused_ends.view(-1),
            sample_offsets=self.sample_offsets,
            prefill=prefill,
            kv_interleave=interleave,
            shard_indexer=self.shard_indexer,
            dcp_rank=self.dcp_rank,
            dcp_world_size=self.dcp_world_size,
            indexer_table=decode_indexer,
            indexer_slots=write_slots,
        )


class SdsaAttentionBackend(AttentionBackend):
    """Core attention over the tokens the indexer selected, in FlashAttention's
    cache layout; K/V BF16, FP8 E4M3, or packed NVFP4."""

    supported_dtypes: ClassVar[list[torch.dtype]] = [torch.bfloat16]
    supported_kv_cache_dtypes: ClassVar[list[CacheDType]] = [
        "auto",
        "bfloat16",
        "fp8",
        "fp8_e4m3",
        "nvfp4",
    ]

    @classmethod
    def customize_spec(cls, spec: AttentionSpec) -> AttentionSpec:
        # NVFP4 keeps K and V in separate head slots, each its packed values
        # followed by their block scales.
        if spec.state_content_bytes is not None or not spec.kv_quant_mode.is_nvfp4:
            return spec
        return replace(
            spec,
            num_head_slots=2 * spec.num_kv_heads,
            state_content_bytes=nvfp4_kv_cache_full_dim(spec.head_size),
        )

    # Attention caches the K/V first, with SdsaAttentionImpl.do_kv_cache_update.
    forward_includes_kv_cache_update: bool = False

    @staticmethod
    def get_supported_kernel_block_sizes(
        kv_cache_spec: KVCacheSpec | None = None,
    ) -> list[int | MultipleOf]:
        return [PAGE]  # the indexer's page; the Top-K maps keys to slots with it

    @staticmethod
    def get_name() -> str:
        return "NEMOTRON_SHORTCUT_SDSA"

    @staticmethod
    def get_impl_cls() -> type["SdsaAttentionImpl"]:
        return SdsaAttentionImpl

    @staticmethod
    def get_builder_cls() -> type["SdsaPagesMetadataBuilder"]:
        return SdsaPagesMetadataBuilder

    @classmethod
    def supports_head_size(cls, head_size: int) -> bool:
        return head_size == SDSA_CORE_HEAD_SIZE

    @classmethod
    def is_sparse(cls) -> bool:
        return True

    @classmethod
    def supports_compute_capability(cls, capability: DeviceCapability) -> bool:
        return capability.major == 10

    @classmethod
    def supported_kv_cache_layouts(cls) -> tuple[KVCacheLayout, ...]:
        # The core reads each layer's pages as one pool of token rows, so the
        # layer stays outermost and its pages dense. NVFP4 separates the K and
        # V head slots and swizzles its block scales per head (HND).
        return (KVCacheLayout.LBHNC,)


# The core kernel runs one request per CTA row of its grid (grid z <= 65535).
_CORE_MAX_ROWS = 65535
# The kernel's smaller query tile (Q64). A token's heads may be split into
# requests of at most this many heads each.
_CORE_HEADS_PER_REQUEST = 64
# FlashInfer's recommended trtllm-gen workspace size (decode.py: "The
# recommended size is 128MB"); the launcher's multi-CTA scratch takes it all.
_CORE_WORKSPACE_BYTES = 128 << 20
# NVFP4 K/V converted to FP8 (rows of [K | V]): workspace shared by the decode
# and prefill conversions; one launch converts as many rows as fit.
_NVFP4_FAST_WORKSPACE_BYTES = 512 << 20
# Decode batches of at least this many requests that verify drafts convert
# each request's selected keys once (compact_nvfp4_kv_cache); smaller ones
# convert each row's (gather_nvfp4_kv_cache_by_position, one launch).
_NVFP4_UNION_MIN_DECODES = 16
# Most row groups (requests, or parts of a long prefill) per compaction launch;
# sizes its key bitmap (a bit per key of max_model_len per group).
_NVFP4_MAX_GROUPS = 256
# Rows per trtllm-gen launch over the converted K/V: 32 (decode) and 256
# (prefill), the launches of the earlier per-row conversion. trtllm-gen picks
# its kernel (split-KV or not, hence the summation order) by the launch's rows,
# so these keep the outputs bit-identical to it.
_NVFP4_DECODE_FMHA_ROWS = 32
_NVFP4_PREFILL_FMHA_ROWS = 256
# Conversion launch tuning (tokens per program, warps); no numerical effect.
_NVFP4_CONVERT_TOKENS = 16
_NVFP4_CONVERT_WARPS = 4
# An LSE carves 2 KiB per row per head out of the core workspace, which is the
# kernel's own arithmetic; an over-carve fails kernel selection, not silently.
# The split-KV scratch's own need is bounded by the SM count, near 4.7 MiB.
_CORE_SOFTMAX_STATS_BYTES = 256 * 8  # per row, per head
_CORE_MULTI_CTA_RESERVE = 16 << 20


def _lse_row_cap(num_heads: int) -> int:
    """Rows per launch whose softmax-statistics carve still leaves the
    split-KV scratch its reserve."""
    usable = _CORE_WORKSPACE_BYTES - _CORE_MULTI_CTA_RESERVE
    return max(1, usable // (num_heads * _CORE_SOFTMAX_STATS_BYTES))


def _own_context_lens(
    context_lens: tuple[int, ...], rank: int, world: int, interleave: int
) -> tuple[int, ...]:
    """The requests' contexts as this rank holds them.

    A conversion that walks a context by position reaches this rank's own keys
    through this rank's own block table, so the count it may walk is this
    rank's share, not the whole context.

    >>> _own_context_lens((256, 300), 0, 4, 64)
    (64, 108)
    >>> _own_context_lens((256, 300), 1, 4, 64)
    (64, 64)
    >>> sum(_own_context_lens((300,), r, 4, 64)[0] for r in range(4))
    300
    """
    return tuple(
        dcp_local_count(
            torch.tensor(context_lens, dtype=torch.int64), rank, world, interleave
        ).tolist()
    )


def _nvfp4_prefill_launches(
    query_lens: tuple[int, ...],
    context_lens: tuple[int, ...],
    top_k: int,
    region_rows: int,
    max_rows: int,
    max_groups: int,
    allow_dense: bool = True,
) -> tuple[list[tuple[int, int, int, int, int]], np.ndarray]:
    """Split prefill requests' tokens into compaction groups and launches.

    A group is a run of one request's tokens whose selected keys get one
    region of the FP8 workspace: all its tokens when the region fits, else
    runs of region_rows // top_k tokens. A group is dense (its region holds
    every key up to its context, by position) when its rows select at least
    as many keys as its context holds, else a union (its region holds each
    selected key once; at most rows * top_k of them). Launches take whole
    groups while their regions fit region_rows, their tokens max_rows and
    they number at most max_groups.

    Returns the launches as (first group, end group, first token, end token,
    largest region), and per group (request, first token, tokens, region
    offset in its launch, dense).

    >>> launches, groups = _nvfp4_prefill_launches(
    ...     (2816, 50), (200_000, 150_000), 2048, 1 << 20, 65535, 256
    ... )
    >>> launches
    [(0, 2, 0, 2866, 200000)]
    >>> groups.tolist()
    [[0, 0, 2816, 0, 1], [1, 2816, 50, 200000, 0]]
    >>> launches, _ = _nvfp4_prefill_launches(
    ...     (3000,), (900_000,), 2048, 300_000, 65535, 256
    ... )
    >>> len(launches), launches[0], launches[-1]
    (21, (0, 1, 0, 146, 299008), (20, 21, 2920, 3000, 163840))
    """
    groups = []
    token = 0
    for request, (tokens, context) in enumerate(zip(query_lens, context_lens)):
        if min(tokens * top_k, context) <= region_rows:
            run = tokens
        else:
            run = max(1, region_rows // top_k)
        run = max(1, min(run, max_rows))
        for first in range(0, tokens, run):
            count = min(run, tokens - first)
            dense = allow_dense and context <= count * top_k
            region = context if dense else count * top_k
            groups.append([request, token + first, count, region, int(dense)])
        token += tokens
    launches, begin, used, rows = [], 0, 0, 0
    for index, group in enumerate(groups):
        count, region = group[2], group[3]
        if index > begin and (
            used + region > region_rows
            or rows + count > max_rows
            or index - begin >= max_groups
        ):
            launches.append((begin, index))
            begin, used, rows = index, 0, 0
        group[3] = used  # the region's offset in its launch
        used += region
        rows += count
        group.append(region)
    launches.append((begin, len(groups)))
    table = np.array(groups, dtype=np.int64).reshape(-1, 6)
    result = []
    for begin, end in launches:
        part = table[begin:end]
        result.append(
            (
                begin,
                end,
                int(part[0, 1]),
                int(part[-1, 1] + part[-1, 2]),
                int(part[:, 5].max()),
            )
        )
    return result, table[:, :5]


class SdsaAttentionImpl(AttentionImpl):
    """MQA over each query's selected tokens. K and V are views of the cache's
    [K | V] rows as page-size-1 pages, so there is no paging and no plan.

    Each phase's core (SdsaConfig) attends in one of three ways. "token": a
    token runs FlashInfer's trtllm-gen head-dim-256 static token-sparse kernel
    as one or more requests, each with an equal share of its heads, whose page
    list is its selected slots, as vLLM's FlashInfer sparse MLA backend
    (FlashInferMLASparseImpl) gives that kernel its selections. "fa4": a token
    is a FlashAttention 4 batch over its selected slots. "union": a group of
    consecutive prefill tokens is an FA4 batch over the union of their
    selections (SdsaPrefillPlan.run), each token's bitmask over it its mask,
    the group's heads in one tile (PackGQA).
    K/V are BF16, FP8 E4M3 or packed NVFP4 with the layer's per-tensor scales;
    for FP8 and NVFP4 the query arrives quantized to FP8 by Attention with the
    layer's q scale, as in vLLM's FlashInfer backend. NVFP4 K/V take the token
    core: their selected tokens are first converted to FP8 scratch by key
    position (FlashInfer's compact_nvfp4_kv_cache, once per request, or
    gather_nvfp4_kv_cache_by_position, per row), divided by 6 to fit E4M3's
    range, which the BMM scales restore.
    """

    # Every core's rows are normalised to base 2 before the combine.
    lse_base_on_e: bool = False

    # The indexer localizes every verification prefix before selection.
    supports_mtp_with_cp_non_trivial_interleave_size = True
    supports_dcp: bool = True
    # The merge needs a weight per decode row, and the cores give us one.
    can_return_lse_for_decode: bool = True

    supports_quant_query_input = True

    def __init__(
        self,
        num_heads: int,
        head_size: int,
        scale: float,
        num_kv_heads: int,
        alibi_slopes: list[float] | None,
        sliding_window: int | None,
        kv_cache_dtype: str,
        logits_soft_cap: float | None = None,
        attn_type: str = AttentionType.DECODER,
        kv_sharing_target_layer_name: str | None = None,
        sinks: torch.Tensor | None = None,
        *,
        topk_indices_buffer: torch.Tensor,
        valid_counts_buffer: torch.Tensor,
        indexer_name: str,
        sdsa_config: SdsaConfig,
    ) -> None:
        if num_kv_heads != 1:
            raise ValueError("SDSA requires one KV head")
        if head_size != SDSA_CORE_HEAD_SIZE:
            raise NotImplementedError("SDSA core attention serves head size 256")
        # dcp_world_size and dcp_rank come from the base. Sharding gathers the
        # group's head shards, so each rank attends that many heads.
        self.core_heads = num_heads * self.dcp_world_size
        # trtllm_fmha_kernel_launcher.cu: num_qo_heads / num_kv_heads <= 128.
        if self.core_heads > 128:
            raise NotImplementedError(
                "SDSA core attention serves at most 128 heads, and decode "
                f"context parallelism asks for {num_heads} x {self.dcp_world_size}"
            )
        if kv_cache_dtype not in SdsaAttentionBackend.supported_kv_cache_dtypes:
            raise NotImplementedError(
                f"SDSA core does not support {kv_cache_dtype} K/V"
            )
        if alibi_slopes is not None or sliding_window is not None or sinks is not None:
            raise NotImplementedError(
                "SDSA does not support ALiBi, sliding window, or sinks"
            )
        if logits_soft_cap:
            raise NotImplementedError("SDSA does not support logits soft cap")
        if attn_type != AttentionType.DECODER:
            raise NotImplementedError("SDSA supports decoder self-attention only")
        if kv_sharing_target_layer_name is not None:
            raise NotImplementedError("SDSA does not support KV sharing")
        self.num_heads = num_heads
        # The fewest core requests per token that each fit the Q64 tile. Over
        # the gathered heads, which is what the cores are given.
        self.requests_per_token = next(
            n
            for n in range(1, self.core_heads + 1)
            if self.core_heads % n == 0
            and self.core_heads // n <= _CORE_HEADS_PER_REQUEST
        )
        self.head_size = head_size
        self.scale = float(scale)
        self.num_kv_heads = 1
        self.kv_cache_dtype = kv_cache_dtype
        self.attn_type = attn_type
        # The core attends in FP8 for FP8 and NVFP4 caches alike (NVFP4 K/V are
        # converted to FP8); nvfp4_kv adds the packed layout and the conversion.
        self.fp8_kv = is_quantized_kv_cache(kv_cache_dtype)
        self.nvfp4_kv = kv_cache_dtype == "nvfp4"
        if self.nvfp4_kv and not has_nvfp4_kv_conversion():
            raise NotImplementedError(
                "SDSA with NVFP4 K/V needs FlashInfer's conversion by key position "
                "(flashinfer.sdsa.token_sparse.compact_nvfp4_kv_cache and "
                "gather_nvfp4_kv_cache_by_position, FlashInfer 0.7.6 or later)"
            )
        self.topk_indices_buffer = topk_indices_buffer
        self.valid_counts_buffer = valid_counts_buffer
        self.indexer_name = indexer_name
        self.counter_bytes: int | None = None  # needs the device, known in forward
        vllm_config = get_current_vllm_config()
        drafts = vllm_config.num_speculative_tokens
        self.decode_core = sdsa_config.decode(
            heads=num_heads, drafts=drafts, kv_cache_dtype=kv_cache_dtype
        )
        # Key positions are below the context length; the compaction bitmap
        # takes a bit per possible key.
        self.max_keys = vllm_config.model_config.max_model_len + drafts + 1
        self.decode_rows = 1 + drafts
        # The engine chooses how the ranks exchange their partials. Both take
        # the same arguments, so this is the whole of the choice.
        self.combine = (
            dcp_a2a_lse_reduce
            if vllm_config.parallel_config.dcp_comm_backend == "a2a"
            else cp_lse_ag_out_rs
        )

    def do_kv_cache_update(
        self,
        layer: torch.nn.Module,
        key: torch.Tensor,
        value: torch.Tensor,
        kv_cache: torch.Tensor,
        slot_mapping: torch.Tensor,
    ) -> None:
        # (B, 1, N, 2*D) -> ((B, N, 1, D), (B, N, 1, D)), as FlashAttention's;
        # NVFP4 (B, 2, N, C) -> K and V head slots.
        if self.nvfp4_kv:
            key_cache, value_cache = kv_cache.transpose(1, 2).chunk(2, dim=-2)
        else:
            key_cache, value_cache = kv_cache.transpose(1, 2).split(
                self.head_size, dim=-1
            )
        ops.reshape_and_cache_flash(
            key,
            value,
            key_cache,
            value_cache,
            slot_mapping,
            self.kv_cache_dtype,
            layer._k_scale,
            layer._v_scale,
        )

    def forward(
        self,
        layer: torch.nn.Module,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        kv_cache: torch.Tensor,
        attn_metadata: SdsaPagesMetadata | None,
        output: torch.Tensor,
        output_scale: torch.Tensor | None = None,
        output_block_scale: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if output_scale is not None or output_block_scale is not None:
            raise NotImplementedError("SDSA does not support fused output quantization")
        from flashinfer.decode import trtllm_batch_decode_with_kv_cache
        from flashinfer.token_sparse import token_sparse_kv_indices

        from vllm.models.nemotron_shortcut.nvidia.sdsa.mask import sdsa_mask_mod
        from vllm.vllm_flash_attn.cute.interface import _flash_attn_fwd

        # Requested before the profiling run returns, so their memory is counted.
        manager = current_workspace_manager()
        workspace = manager.get_persistent(
            "sdsa_core_workspace", (_CORE_WORKSPACE_BYTES,), torch.uint8, zero_init=True
        )
        # Zeroed once; the kernel leaves its split-KV semaphores zeroed.
        if self.counter_bytes is None:
            from flashinfer.utils import get_trtllm_gen_multi_ctas_kv_counter_bytes

            self.counter_bytes = get_trtllm_gen_multi_ctas_kv_counter_bytes(
                _CORE_MAX_ROWS, self.core_heads, num_compute_units(query.device.index)
            )
        counters = manager.get_persistent(
            ("sdsa_core_counters", self.core_heads),
            (self.counter_bytes,),
            torch.uint8,
            zero_init=True,
        )
        sharded = self.dcp_world_size > 1
        lse_head_major = None
        if sharded:
            # Head-major for FA4. Asked for here because the profiling run
            # locks the manager, and a later key is refused.
            lse_head_major = manager.get_persistent(
                ("sdsa_lse_head_major", self.core_heads),
                (self.core_heads * self.topk_indices_buffer.shape[0],),
                torch.float32,
            )
        # The kernel reads a K and a V slot list per request; ours are one list
        # per token, repeated for each of its requests.
        max_tokens, top_k = self.topk_indices_buffer.shape
        layout = [((max_tokens, 2, top_k), torch.int32), ((max_tokens,), torch.int32)]
        # NVFP4 conversion: FP8 [K | V] rows, then one zero row.
        fast_rows = _NVFP4_FAST_WORKSPACE_BYTES // (2 * self.head_size)
        decode_region = self.decode_rows * top_k
        decode_groups = max(1, min(_NVFP4_MAX_GROUPS, fast_rows // decode_region))
        if self.nvfp4_kv:
            from flashinfer.sdsa.token_sparse import (
                compact_nvfp4_bitmap_numel,
                compact_nvfp4_scratch_numel,
            )

            layout.extend(
                [
                    ((fast_rows + 1, 1, 1, 2 * self.head_size), torch.float8_e4m3fn),
                    (
                        (
                            compact_nvfp4_scratch_numel(
                                _NVFP4_MAX_GROUPS, self.max_keys, fast_rows + 1
                            ),
                        ),
                        torch.int32,
                    ),
                ]
            )
            # Zeroed once; every compaction leaves it zeroed.
            bitmap = manager.get_persistent(
                ("sdsa_nvfp4_bitmap", self.max_keys),
                (compact_nvfp4_bitmap_numel(_NVFP4_MAX_GROUPS, self.max_keys),),
                torch.int32,
                zero_init=True,
            )
            # Decode request i is group i, at region i * decode_region of a launch.
            device = query.device
            group_ids = manager.get_persistent_resource(
                ("sdsa_nvfp4_group_ids", max_tokens),
                lambda: torch.arange(max_tokens, dtype=torch.int32, device=device),
            )
            decode_offsets = manager.get_persistent_resource(
                ("sdsa_nvfp4_decode_offsets", decode_groups, decode_region),
                lambda: (
                    torch.arange(decode_groups, dtype=torch.int64, device=device)
                    * decode_region
                ),
            )
        if sharded:
            layout.extend(
                [
                    ((max_tokens, self.core_heads, self.head_size), output.dtype),
                    ((max_tokens, self.core_heads), torch.float32),
                ]
            )
        scratch = manager.get_simultaneous(*layout)
        block_tables, counts = scratch[:2]
        cursor = 2
        if self.nvfp4_kv:
            converted, compact_scratch = scratch[cursor : cursor + 2]
            cursor += 2
        dest, core_lse = output, None
        if sharded:
            dest, core_lse = scratch[cursor : cursor + 2]
            own_keys = manager.get_persistent(
                ("sdsa_own_keys", self.dcp_world_size),
                (max_tokens, top_k),
                torch.int32,
            )
        if attn_metadata is None:
            return output.zero_()
        num_tokens = attn_metadata.num_actual_tokens
        metadata = get_forward_context().attn_metadata
        assert isinstance(metadata, dict)
        indexer = metadata[self.indexer_name]
        assert isinstance(indexer, SdsaIndexerMetadata)
        decode_tokens = min(indexer.num_decodes * indexer.decode_rows, num_tokens)
        prefill = indexer.prefill
        # The ranks pick the same keys, in whole-context positions, but each
        # holds only the ones dealt to it. The slot and NVFP4 conversion kernels
        # read this rank's own block table, so they take its own positions.
        picked = self.topk_indices_buffer
        if sharded:
            picked = dcp_own_selection(
                picked[:decode_tokens],
                self.dcp_world_size,
                self.dcp_rank,
                indexer.kv_interleave,
                own_keys[:decode_tokens],
            )
            query = get_dcp_group().all_gather(query, dim=1)

        block_scales = None
        if self.nvfp4_kv:
            # (B, 2, N, C): the K and V head slots, values then block scales.
            key_cache, value_cache = kv_cache.chunk(2, dim=1)
            key_cache, key_scales = nvfp4_split_data_scale(key_cache)
            value_cache, value_scales = nvfp4_split_data_scale(value_cache)
            block_scales = (key_scales, value_scales)
            kv_dtype = torch.float8_e4m3fn
        else:
            # (B, 1, N, 2*D) -> token rows [K | V]; K and V as (B*N, 1, 1, D).
            kv_cache = kv_cache.transpose(1, 2)
            if kv_cache.stride(0) != kv_cache.shape[1] * kv_cache.stride(1):
                raise RuntimeError("SDSA core attention requires contiguous KV pages")
            rows = kv_cache.reshape(-1, 1, 1, 2 * self.head_size)
            if self.fp8_kv:
                rows = rows.view(torch.float8_e4m3fn)
            kv_dtype = rows.dtype
            key_cache, value_cache = rows.split(self.head_size, dim=-1)
        if query.dtype != kv_dtype:
            raise TypeError("SDSA core attention needs the query in the K/V dtype")
        bmm1_scale, bmm2_scale = self.scale, 1.0
        if self.fp8_kv:
            bmm1_scale *= layer._q_scale_float * layer._k_scale_float
            bmm2_scale = layer._v_scale_float
        if self.nvfp4_kv:
            # NVFP4's range is 6 * 448: the conversion divides by 6 to fit E4M3.
            bmm1_scale *= 6.0
            bmm2_scale *= 6.0

        def flash(q, out, page_table, lengths, *, lse_out=None, **kwargs) -> None:
            # A 0-dim scale expands to stride 0 everywhere; for one row PyTorch
            # calls that contiguous, so FA4 passes it on and CuTe rejects the 0
            # last stride.
            v_descale = (
                layer._v_scale.reshape(1, 1).expand(len(lengths), 1)
                if self.fp8_kv
                else None
            )
            # FA4 layout: [batch, heads, seqlen], or [heads, total_q] with
            # cu_seqlens_q. The last stride must be 1.
            if lse_out is not None:
                kwargs.update(lse=lse_out, return_lse=True)
            _flash_attn_fwd(
                q,
                key_cache,
                value_cache,
                page_table=page_table,
                seqused_k=lengths,
                softmax_scale=bmm1_scale,
                v_descale=v_descale,
                out=out,
                **kwargs,
            )

        def per_token(core, tokens, slots, lengths) -> None:
            """Each of `tokens` attends to its lengths[t] slots: as an FA4 batch
            whose page table is slots[t] ("fa4"), or as trtllm-gen requests of
            an equal share of its heads, whose K and V lists are slots[r]
            ("token")."""
            q = query[tokens].reshape(len(lengths), -1, self.head_size)
            out = dest[tokens].view_as(q)
            lse = None if core_lse is None else core_lse[tokens].view(len(lengths), -1)
            if core == "fa4":
                # q is [rows, 1, heads, D], so FA4 wants [rows, heads, 1].
                # Not lse[:, None]: same numbers, wrong axis order.
                flash(
                    q[:, None],
                    out[:, None],
                    slots,
                    lengths,
                    num_splits=0,
                    lse_out=None if lse is None else lse[..., None],
                )
                return
            trtllm_batch_decode_with_kv_cache(
                q,
                (key_cache, value_cache),
                workspace,
                slots,
                lengths,
                top_k,
                bmm1_scale=bmm1_scale,
                bmm2_scale=bmm2_scale,
                out=out,
                backend="trtllm-gen",
                uses_shared_paged_kv_idx=False,
                multi_ctas_kv_counter_buffer=counters,
                sparse_top_k=top_k,
                lse=lse,
                return_lse=lse is not None,
            )

        def converted_attention(tokens, tables, lengths, launch_rows) -> None:
            """trtllm-gen token-sparse attention of `tokens` (len(lengths)
            requests, `split` per token) over the converted FP8 K/V rows, in
            launches of launch_rows requests (0: one launch)."""
            keys, values = converted.chunk(2, dim=-1)
            q = query[tokens].reshape(len(lengths), -1, self.head_size)
            out = dest[tokens].view_as(q)
            lse = None if core_lse is None else core_lse[tokens].view(len(lengths), -1)
            step = launch_rows or len(lengths)
            for first in range(0, len(lengths), step):
                part = slice(first, first + step)
                trtllm_batch_decode_with_kv_cache(
                    q[part],
                    (keys, values),
                    workspace,
                    tables[part],
                    lengths[part],
                    top_k,
                    bmm1_scale=bmm1_scale,
                    bmm2_scale=bmm2_scale,
                    out=out[part],
                    backend="trtllm-gen",
                    uses_shared_paged_kv_idx=False,
                    multi_ctas_kv_counter_buffer=counters,
                    sparse_top_k=top_k,
                    lse=None if lse is None else lse[part],
                    return_lse=lse is not None,
                )

        # Each decode token is `split` core requests. The token core splits a
        # token's heads to fit its Q64 tile, only while the split grid has at
        # most one request per SM and fits the table.
        split = self.requests_per_token if self.decode_core == "token" else 1
        if decode_tokens * split > min(
            num_compute_units(query.device.index), max_tokens
        ):
            split = 1
        tokens_per_launch = min(max_tokens, _CORE_MAX_ROWS) // split
        if core_lse is not None and self.decode_core == "token":
            tokens_per_launch = min(tokens_per_launch, _lse_row_cap(self.core_heads))
        if self.nvfp4_kv and decode_tokens:
            from flashinfer.sdsa.token_sparse import (
                compact_nvfp4_kv_cache,
                gather_nvfp4_kv_cache_by_position,
            )

            # Decode request i owns tokens i * n .. i * n + n - 1 (token_requests).
            rows_per_request = indexer.decode_rows
            requests = -(-decode_tokens // rows_per_request)
            union = rows_per_request > 1 and requests >= _NVFP4_UNION_MIN_DECODES
            logger.info_once(
                "SDSA NVFP4 decode: %s conversion (%d+ requests x %d rows), "
                "FMHA launches of %s rows",
                "union (once per request)" if union else "per-row",
                _NVFP4_UNION_MIN_DECODES if union else 1,
                rows_per_request,
                _NVFP4_DECODE_FMHA_ROWS or "all",
            )
            if union:
                # Each request's selected keys once: its rows overlap.
                per_launch = min(decode_groups, tokens_per_launch // rows_per_request)
                for first in range(0, requests, per_launch):
                    end = min(first + per_launch, requests)
                    tokens = slice(
                        first * rows_per_request,
                        min(end * rows_per_request, decode_tokens),
                    )
                    num_rows = (tokens.stop - tokens.start) * split
                    compact_nvfp4_kv_cache(
                        (key_cache, value_cache),
                        block_scales,
                        picked[tokens],
                        indexer.token_requests[tokens],
                        group_ids[first:end],
                        indexer.block_table,
                        decode_offsets[: end - first],
                        out=converted,
                        block_tables=block_tables,
                        seq_lens=counts,
                        scratch=compact_scratch,
                        bitmap=bitmap,
                        max_keys=self.max_keys,
                        max_capacity=decode_region,
                        zero_row=fast_rows,
                        group_base=first,
                        requests_per_row=split,
                        tokens_per_program=_NVFP4_CONVERT_TOKENS,
                        num_warps=_NVFP4_CONVERT_WARPS,
                    )
                    converted_attention(
                        tokens,
                        block_tables[:num_rows],
                        counts[:num_rows],
                        _NVFP4_DECODE_FMHA_ROWS,
                    )
            else:
                per_launch = min(tokens_per_launch, fast_rows // top_k)
                for start in range(0, decode_tokens, per_launch):
                    tokens = slice(start, min(start + per_launch, decode_tokens))
                    num_rows = (tokens.stop - tokens.start) * split
                    gather_nvfp4_kv_cache_by_position(
                        (key_cache, value_cache),
                        block_scales,
                        picked[tokens],
                        indexer.token_requests[tokens],
                        indexer.block_table,
                        out=converted,
                        block_tables=block_tables,
                        seq_lens=counts,
                        requests_per_row=split,
                        tokens_per_program=_NVFP4_CONVERT_TOKENS,
                        num_warps=_NVFP4_CONVERT_WARPS,
                    )
                    converted_attention(
                        tokens,
                        block_tables[:num_rows],
                        counts[:num_rows],
                        _NVFP4_DECODE_FMHA_ROWS,
                    )
            decode_tokens_left = 0
        else:
            decode_tokens_left = decode_tokens
        for start in range(0, decode_tokens_left, tokens_per_launch):
            stop = min(start + tokens_per_launch, decode_tokens_left)
            num_rows = (stop - start) * split
            token_sparse_kv_indices(
                picked[start:stop],
                indexer.token_requests[start:stop],
                indexer.block_table,
                block_tables=block_tables,
                seq_lens=counts,
                requests_per_token=split,
            )
            slots = block_tables[:num_rows]
            if self.decode_core == "fa4":
                slots = slots[:, 0]
            per_token(self.decode_core, slice(start, stop), slots, counts[:num_rows])
        # This rank's own key count per prefill row, when the divided NVFP4
        # path works it out. The empty-row mask below needs this rank's count,
        # not the group's, and only this branch knows it.
        own_counts: torch.Tensor | None = None
        if prefill is not None and self.nvfp4_kv:
            from flashinfer.sdsa.token_sparse import compact_nvfp4_kv_cache

            # The step's plan, made by its first layer: each request's selected
            # keys once, its tokens' rows holding key positions.
            assert prefill.keep_positions
            if prefill.nvfp4_launches is None:
                # A group is dense when its rows select at least as many keys
                # as its context holds, and the conversion then walks that
                # context by position through THIS rank's block table. Under
                # division the rank holds its own share, so the whole context
                # would walk off the end of the table: give the planner this
                # rank's own count, which is what its positions can reach.
                context_lens = prefill.context_lens
                if sharded:
                    context_lens = _own_context_lens(
                        context_lens,
                        self.dcp_rank,
                        self.dcp_world_size,
                        indexer.kv_interleave,
                    )
                launches, groups = _nvfp4_prefill_launches(
                    prefill.query_lens,
                    context_lens,
                    top_k,
                    fast_rows,
                    min(max_tokens, _CORE_MAX_ROWS),
                    _NVFP4_MAX_GROUPS,
                    # A dense group walks a context by position; a union group
                    # reads the rows, which are this rank's own keys. Under
                    # division only the second is proven, so take it until a
                    # divided run has served with dense groups allowed.
                    allow_dense=not sharded,
                )
                device = query.device
                token_groups = np.repeat(
                    np.arange(len(groups), dtype=np.int32), groups[:, 2]
                )
                columns = [groups[:, i].copy() for i in (0, 3, 4)]
                prefill.nvfp4_launches = [
                    launches,
                    async_tensor_h2d(token_groups, device, torch.int32),
                    async_tensor_h2d(columns[0].astype(np.int32), device),
                    async_tensor_h2d(columns[1], device, torch.int64),
                    async_tensor_h2d(columns[2].astype(np.int32), device),
                ]
            launches, token_groups, requests, offsets, dense = prefill.nvfp4_launches
            # The rows hold whole-context key positions, and this rank's cache
            # holds the keys dealt to it. The conversion indexes this rank's own
            # block table, so give it this rank's own positions, as the decode
            # path already does. Each row keeps the keys it owns, packed to the
            # front; the sizes follow, because the rest of the row is -1 and the
            # kernel would otherwise walk into it.
            union_rows, union_sizes = prefill.unions, self.valid_counts_buffer
            if sharded:
                columns = torch.arange(union_rows.shape[1], device=union_rows.device)
                whole = torch.where(
                    columns < union_sizes[: len(union_rows), None],
                    union_rows,
                    union_rows.new_full((), -1),
                )
                union_rows = dcp_own_selection(
                    whole,
                    self.dcp_world_size,
                    self.dcp_rank,
                    indexer.kv_interleave,
                    torch.empty_like(whole),
                )
                union_sizes = (union_rows >= 0).sum(-1).to(union_sizes.dtype)
                own_counts = union_sizes
            logger.info_once(
                "SDSA NVFP4 prefill: once-per-request conversion (dense when a "
                "chunk's rows x %d >= its context, else union), FMHA launches of "
                "%s rows",
                top_k,
                _NVFP4_PREFILL_FMHA_ROWS or "all",
            )
            for begin, end, first, stop, region in launches:
                num_rows = stop - first
                compact_nvfp4_kv_cache(
                    (key_cache, value_cache),
                    block_scales,
                    union_rows[first:stop],
                    token_groups[first:stop],
                    requests[begin:end],
                    prefill.block_table,
                    offsets[begin:end],
                    out=converted,
                    block_tables=block_tables,
                    seq_lens=counts,
                    scratch=compact_scratch,
                    bitmap=bitmap,
                    max_keys=self.max_keys,
                    max_capacity=region,
                    zero_row=fast_rows,
                    group_base=begin,
                    group_dense=dense[begin:end],
                    # Valid counts: TP ranks all-gather only the rows' columns
                    # that short contexts can fill; later ones may be stale.
                    lengths=union_sizes[first:stop],
                    tokens_per_program=_NVFP4_CONVERT_TOKENS,
                    num_warps=_NVFP4_CONVERT_WARPS,
                )
                converted_attention(
                    slice(decode_tokens + first, decode_tokens + stop),
                    block_tables[:num_rows],
                    counts[:num_rows],
                    _NVFP4_PREFILL_FMHA_ROWS,
                )
        elif prefill is not None:
            tokens, unions = slice(decode_tokens, num_tokens), prefill.unions
            sizes = self.valid_counts_buffer[: len(unions)]
            if prefill.core == "union":
                # A union is varlen, so FA4 wants [heads, total_q]. A transpose
                # gives the wrong last stride, so copy back.
                lse_scratch = None
                if core_lse is not None:
                    # Flat then viewed: a column slice is not contiguous.
                    wide = num_tokens - decode_tokens
                    lse_scratch = lse_head_major[: self.core_heads * wide].view(
                        self.core_heads, wide
                    )
                    # Persistent and not zeroed, and the copy-back overwrites
                    # every prefill row, so seed it.
                    lse_scratch.fill_(-torch.inf)
                flash(
                    query[tokens].view(-1, self.core_heads, self.head_size),
                    dest[tokens].view(-1, self.core_heads, self.head_size),
                    unions,
                    sizes,
                    cu_seqlens_q=prefill.batch_starts,
                    max_seqlen_q=prefill.group,
                    mask_mod=sdsa_mask_mod,
                    aux_tensors=[prefill.mask],
                    lse_out=lse_scratch,
                )
                if lse_scratch is not None:
                    core_lse[tokens].copy_(lse_scratch.T)
            else:  # each one-token group's union is its token's slots
                chunk = _CORE_MAX_ROWS
                if core_lse is not None and prefill.core == "token":
                    chunk = min(chunk, _lse_row_cap(self.core_heads))
                for start in range(0, len(unions), chunk):
                    part = slice(start, start + chunk)
                    slots, first = unions[part], decode_tokens + start
                    if prefill.core == "token":  # as the K and the V list
                        slots = block_tables[: len(slots)]
                        slots.copy_(unions[part, None, :top_k])
                    tokens = slice(first, first + len(slots))
                    per_token(prefill.core, tokens, slots, sizes[part])
        if core_lse is not None:
            # An empty row is undefined, so the combine needs -inf there.
            # After the launches: a launch covers every live row.
            # This rank's keys, not the group's: a row can have keys and none
            # of them here, and that row must weigh nothing in the merge.
            # Decode rows only: union prefill repacks this buffer by group,
            # so its rows are not tokens.
            empty = (picked[:decode_tokens] == -1).all(-1)
            core_lse[:decode_tokens].masked_fill_(empty[:, None], -torch.inf)
            # A prefill row has keys of the whole context and may hold none of
            # them here. FlashAttention 4 already writes -inf for a row it
            # attends nothing for; the token core leaves what was there.
            if prefill is not None and prefill.core == "token":
                # This rank's counts when the divided path worked them out;
                # the buffer counts the whole group, and a row with group keys
                # and none here would then keep a finite weight in the merge.
                counts_here = (
                    self.valid_counts_buffer if own_counts is None else own_counts
                )
                none_here = counts_here[: num_tokens - decode_tokens] == 0
                core_lse[decode_tokens:num_tokens].masked_fill_(
                    none_here[:, None], -torch.inf
                )
            # One conversion per phase, not one per launch.
            if not _CORE_LSE_IS_BASE2[self.decode_core]:
                core_lse[:decode_tokens].mul_(_LOG2E)
            if prefill is not None and not _CORE_LSE_IS_BASE2[prefill.core]:
                core_lse[decode_tokens:num_tokens].mul_(_LOG2E)
            # PROBE, task 1083: say what the rows the merge weighs look like.
            # Set SDSA_LSE_PROBE=1 only with --enforce-eager: these reads
            # synchronise and a graph capture forbids that. If the spread is
            # near zero the merge cannot be weighing anything, whatever base
            # the rows are in.
            if _LSE_PROBE:
                rows = core_lse[:num_tokens].float()
                finite = rows[torch.isfinite(rows)]
                logger.info(
                    "SDSA_LSE_PROBE rank %d rows %d finite %d min %.4f max %.4f "
                    "mean %.4f std %.4f spread %.4f",
                    self.dcp_rank, rows.numel(), finite.numel(),
                    finite.min().item() if finite.numel() else float("nan"),
                    finite.max().item() if finite.numel() else float("nan"),
                    finite.mean().item() if finite.numel() else float("nan"),
                    finite.std().item() if finite.numel() > 1 else float("nan"),
                    (finite.max() - finite.min()).item() if finite.numel() else float("nan"),
                )
            # PROBE, task 1083: what each rank brings to the merge, before
            # the merge. The merged output alone cannot say whether a rank
            # computed the wrong attention or only described it with the wrong
            # weight, because the merge mixes the two. These two lines can:
            # a row's weight is exp2 of its LSE, so a rank whose LSE is far
            # from its key count's worth of keys takes a share it did not earn.
            # Prefill rows only, and the last row, which has the whole context.
            # Set SDSA_RANK_PROBE=1 only with --enforce-eager: these reads
            # synchronise.
            if _RANK_PROBE and num_tokens - decode_tokens >= 16:
                keys_here = (
                    self.valid_counts_buffer if own_counts is None else own_counts
                )[: num_tokens - decode_tokens].float()
                parts = dest[decode_tokens:num_tokens].float()
                lses = core_lse[decode_tokens:num_tokens].float()
                last_lse = lses[-1]
                finite = last_lse[torch.isfinite(last_lse)]
                logger.info(
                    "SDSA_RANK_PROBE layer %s rank %d tokens %d keys_sum %.0f "
                    "keys_min %.0f keys_max %.0f keys_last %.0f out_norm %.6f "
                    "last_norm %.6f lse_last_finite %d lse_last_min %.4f "
                    "lse_last_mean %.4f lse_last_max %.4f",
                    self.indexer_name, self.dcp_rank, parts.shape[0],
                    keys_here.sum().item(), keys_here.min().item(),
                    keys_here.max().item(), keys_here[-1].item(),
                    parts.norm().item(), parts[-1].norm().item(),
                    finite.numel(),
                    finite.min().item() if finite.numel() else float("nan"),
                    finite.mean().item() if finite.numel() else float("nan"),
                    finite.max().item() if finite.numel() else float("nan"),
                )
            # Every core's rows are base 2 by here, so the combine is told so.
            output[:num_tokens].copy_(
                self.combine(
                    dest[:num_tokens],
                    core_lse[:num_tokens],
                    get_dcp_group(),
                    is_lse_base_on_e=False,
                )
            )
        # PROBE, task 1083: a signature of this layer's attention output, so a
        # divided run and an undivided one can be compared layer by layer and
        # the first layer where they part can be named. Prefill rows only: a
        # decode step would flood the log and bury them: a decode call has no
        # prefill rows at all, so any floor above zero leaves only prefill.
        # Set SDSA_OUT_PROBE=1
        # only with --enforce-eager, because these reads synchronise.
        if _OUT_PROBE and num_tokens - decode_tokens >= 16:
            rows = output[decode_tokens:num_tokens].float()
            last = rows[-1]
            logger.info(
                "SDSA_OUT_PROBE layer %s tokens %d norm %.6f absmean %.6f "
                "last_norm %.6f last_absmean %.6f last_max %.6f",
                self.indexer_name, rows.shape[0],
                rows.norm().item(), rows.abs().mean().item(),
                last.norm().item(), last.abs().mean().item(),
                last.abs().max().item(),
            )
        return output[:num_tokens]

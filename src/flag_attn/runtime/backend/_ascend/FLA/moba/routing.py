# Copyright 2026 FlagOS Contributors
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Ascend routing kernels for MoBA.

``tl.topk`` with K > 1 and ``tl.bitonic_merge`` are not usable on Triton-Ascend
3.5: the first fails to lower, the second produces a non-sorted tile.  Routing
selection is therefore an exact rank-by-rank argmax over FP32 scores with the
same tie-break as the CUDA implementation (equal scores choose the smaller
chunk id).  Invalid candidates use a finite sentinel because masked lanes must
never feed ``-inf`` into an FP32 maximum.
"""

import torch
import triton
import triton.language as tl

from flag_attn.FLA.moba.routing import (
    _build_dense_chunk_metadata_triton,
    _expand_kv_heads_triton,
    _gather_moba_backward_inputs_triton,
    _gather_moba_kv_triton,
    _linear_offsets_triton,
    _target_chunk_bounds_triton,
    _validated_chunk_metadata,
    calc_chunks,
    cdiv,
)

_NEGATIVE_SENTINEL = -3.0e38
_INT_MAX = 0x7FFFFFFF


@triton.jit
def _best_score_and_id(scores, ids):
    """Row-wise best valid score, breaking ties with the smallest chunk id.

    Only candidates with a non-negative id participate, so a lane holding NaN
    (possible when a masked operand degenerates) can never be selected. Rows
    with no valid candidate report id -1 and the negative sentinel score so the
    callers never propagate a fabricated chunk index.
    """
    valid = ids >= 0
    masked_scores = tl.where(valid, scores, -3.0e38)
    best = tl.max(masked_scores, axis=1)
    selected = tl.where(valid & (scores == best[:, None]), ids, 0x7FFFFFFF)
    best_id = tl.min(selected, axis=1)
    best_id = tl.where(best_id == 0x7FFFFFFF, -1, best_id)
    best = tl.where(best_id >= 0, best, -3.0e38)
    return best, best_id


@triton.jit
def _rank_candidates(scores, ids, keep_scores, keep_ids, BLOCK_K: tl.constexpr):
    """Keep the best BLOCK_K candidates of a score tile, best rank first."""
    slots = tl.arange(0, BLOCK_K)
    for rank in tl.static_range(0, BLOCK_K):
        best, best_id = _best_score_and_id(scores, ids)
        keep_scores = tl.where(slots[None, :] == rank, best[:, None], keep_scores)
        keep_ids = tl.where(slots[None, :] == rank, best_id[:, None], keep_ids)
        dropped = ids == best_id[:, None]
        scores = tl.where(dropped, -3.0e38, scores)
        ids = tl.where(dropped, -1, ids)
    return keep_scores, keep_ids


@triton.jit
def _merge_candidates(best_scores, best_ids, tile_scores, tile_ids, BLOCK_TOK: tl.constexpr, BLOCK_K: tl.constexpr):
    """Merge two rank-sorted candidate lists keeping the global best BLOCK_K."""
    candidates_scores = tl.reshape(tl.join(best_scores, tile_scores), (BLOCK_TOK, 2 * BLOCK_K))
    candidates_ids = tl.reshape(tl.join(best_ids, tile_ids), (BLOCK_TOK, 2 * BLOCK_K))
    merged_scores = tl.full([BLOCK_TOK, BLOCK_K], -3.0e38, dtype=tl.float32)
    merged_ids = tl.full([BLOCK_TOK, BLOCK_K], -1, dtype=tl.int32)
    slots = tl.arange(0, BLOCK_K)
    for rank in tl.static_range(0, BLOCK_K):
        best, best_id = _best_score_and_id(candidates_scores, candidates_ids)
        merged_scores = tl.where(slots[None, :] == rank, best[:, None], merged_scores)
        merged_ids = tl.where(slots[None, :] == rank, best_id[:, None], merged_ids)
        dropped = candidates_ids == best_id[:, None]
        candidates_scores = tl.where(dropped, -3.0e38, candidates_scores)
        candidates_ids = tl.where(dropped, -1, candidates_ids)
    return merged_scores, merged_ids


@triton.jit
def _chunk_topk_batched_streaming_kernel(
    q_ptr,
    chunk_means_ptr,
    chunk_end_ptr,
    cu_seqlens_ptr,
    selected_chunks_ptr,
    num_heads,
    stride_q_seq,
    stride_q_head,
    stride_q_d,
    stride_chunk_mean_chunk,
    stride_chunk_mean_head,
    stride_chunk_mean_d,
    stride_selected_rank,
    stride_selected_head,
    stride_selected_token,
    HEAD_DIM: tl.constexpr,
    GROUP_SIZE: tl.constexpr,
    MAX_CHUNKS_PER_SEQUENCE: tl.constexpr,
    CHUNK_SIZE: tl.constexpr,
    TOPK: tl.constexpr,
    BLOCK_TOPK: tl.constexpr,
    BLOCK_TOK: tl.constexpr,
    BLOCK_CHUNK: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    """Dense-slot streaming top-k for the inference path (no host readback)."""
    pid_tok = tl.program_id(0)
    pid_head = tl.program_id(1)
    batch = tl.program_id(2)
    if pid_head >= num_heads:
        return

    kv_head = pid_head // GROUP_SIZE
    sequence_start = tl.load(cu_seqlens_ptr + batch)
    sequence_end = tl.load(cu_seqlens_ptr + batch + 1)

    local_tokens = pid_tok * BLOCK_TOK + tl.arange(0, BLOCK_TOK)
    offs_token = sequence_start + local_tokens
    token_mask = offs_token < sequence_end
    offs_d = tl.arange(0, BLOCK_D)
    mask_d = offs_d < HEAD_DIM
    chunk_rows = tl.arange(0, BLOCK_CHUNK)

    q_values = tl.load(
        q_ptr + offs_token[:, None] * stride_q_seq + pid_head * stride_q_head + offs_d[None, :] * stride_q_d,
        mask=token_mask[:, None] & mask_d[None, :],
        other=0.0,
    )

    best_scores = tl.full([BLOCK_TOK, BLOCK_TOPK], -3.0e38, dtype=tl.float32)
    best_ids = tl.full([BLOCK_TOK, BLOCK_TOPK], -1, dtype=tl.int32)
    chunk_base = batch * MAX_CHUNKS_PER_SEQUENCE

    # A historical chunk c ends at start + (c + 1) * CHUNK_SIZE, so only the
    # chunks below the causal frontier of this tile's last token can be
    # selected. Scanning that prefix instead of the per-sequence capacity is
    # exact: every excluded chunk fails the ``token >= chunk_end`` test anyway.
    if CHUNK_SIZE > 0:
        local_last = tl.minimum(
            pid_tok * BLOCK_TOK + BLOCK_TOK - 1,
            sequence_end - sequence_start - 1,
        )
        history_chunks = tl.maximum(local_last // CHUNK_SIZE, 0)
        history_chunks = tl.minimum(history_chunks, MAX_CHUNKS_PER_SEQUENCE)
        num_chunk_tiles = (history_chunks + BLOCK_CHUNK - 1) // BLOCK_CHUNK
    else:
        num_chunk_tiles = (MAX_CHUNKS_PER_SEQUENCE + BLOCK_CHUNK - 1) // BLOCK_CHUNK

    for chunk_tile in range(0, num_chunk_tiles):
        local_start = chunk_tile * BLOCK_CHUNK
        local_chunks = local_start + chunk_rows
        chunk_mask = local_chunks < MAX_CHUNKS_PER_SEQUENCE
        chunk_offsets = chunk_base + local_chunks
        safe_offsets = tl.where(chunk_mask, chunk_offsets, chunk_base)

        chunk_values = tl.load(
            chunk_means_ptr
            + safe_offsets[:, None] * stride_chunk_mean_chunk
            + kv_head * stride_chunk_mean_head
            + offs_d[None, :] * stride_chunk_mean_d,
            mask=chunk_mask[:, None] & mask_d[None, :],
            other=0.0,
        )
        gating = tl.dot(q_values, tl.trans(chunk_values), out_dtype=tl.float32)

        chunk_end = tl.load(chunk_end_ptr + safe_offsets, mask=chunk_mask, other=0)
        valid = (
            chunk_mask[None, :]
            & token_mask[:, None]
            & (chunk_end[None, :] > sequence_start)
            & (offs_token[:, None] >= chunk_end[None, :])
        )
        scores = tl.where(valid, gating, -3.0e38)
        ids = tl.where(valid, chunk_offsets[None, :], -1)

        tile_scores = tl.full([BLOCK_TOK, BLOCK_TOPK], -3.0e38, dtype=tl.float32)
        tile_ids = tl.full([BLOCK_TOK, BLOCK_TOPK], -1, dtype=tl.int32)
        tile_scores, tile_ids = _rank_candidates(scores, ids, tile_scores, tile_ids, BLOCK_TOPK)
        best_scores, best_ids = _merge_candidates(
            best_scores,
            best_ids,
            tile_scores,
            tile_ids,
            BLOCK_TOK,
            BLOCK_TOPK,
        )

    rank_offsets = tl.arange(0, BLOCK_TOPK)
    selected = tl.trans(best_ids)
    tl.store(
        selected_chunks_ptr
        + rank_offsets[:, None] * stride_selected_rank
        + pid_head * stride_selected_head
        + offs_token[None, :] * stride_selected_token,
        selected,
        mask=(rank_offsets[:, None] < TOPK) & token_mask[None, :] & (selected >= 0),
    )


def _compute_selected_chunks_batched_streaming_triton(
    q: torch.Tensor,
    chunk_means: torch.Tensor,
    chunk_end: torch.Tensor,
    cu_seqlens: torch.Tensor,
    max_seqlen: int,
    max_chunks_per_sequence: int,
    topk: int,
    chunk_size: int | None = None,
) -> torch.Tensor:
    num_chunk_slots, num_kv_heads, head_dim = chunk_means.shape
    num_heads = q.shape[1]
    batch_size = cu_seqlens.numel() - 1
    expected_slots = batch_size * max_chunks_per_sequence
    if num_chunk_slots != expected_slots:
        raise ValueError(
            "dense chunk metadata must contain batch_size * "
            "max_chunks_per_sequence slots, got "
            f"{num_chunk_slots} and expected {expected_slots}"
        )
    if num_heads % num_kv_heads != 0:
        raise ValueError(f"q heads ({num_heads}) must be divisible by kv heads ({num_kv_heads})")
    if topk <= 0 or num_chunk_slots == 0:
        return torch.empty(
            (0, num_heads, q.shape[0]),
            device=q.device,
            dtype=torch.int32,
        )
    if topk >= max_chunks_per_sequence:
        raise ValueError(
            f"historical topk ({topk}) must be smaller than the per-sequence chunk capacity ({max_chunks_per_sequence})"
        )

    # One-element rank tiles cannot be legalized by Triton-Ascend, so rank 0 of
    # a Top-1 request runs with a masked second lane.
    block_topk = max(2, triton.next_power_of_2(topk))
    if block_topk > 64:
        raise ValueError(f"streaming Top-K currently supports topk <= 64, got topk={topk}")
    selected_chunks = torch.full(
        (topk, num_heads, q.shape[0]),
        -1,
        device=q.device,
        dtype=torch.int32,
    )

    block_chunk = 32
    # The rank loop is unrolled, so wider tiles multiply the compiled body. A
    # 32-token tile is the widest that fits the 910B unified buffer at K=8.
    block_tok = 32 if block_topk <= 16 else 16
    block_d = max(16, triton.next_power_of_2(head_dim))
    grid = (cdiv(max_seqlen, block_tok), num_heads, batch_size)
    _chunk_topk_batched_streaming_kernel[grid](
        q,
        chunk_means,
        chunk_end,
        cu_seqlens,
        selected_chunks,
        num_heads,
        q.stride(0),
        q.stride(1),
        q.stride(2),
        chunk_means.stride(0),
        chunk_means.stride(1),
        chunk_means.stride(2),
        selected_chunks.stride(0),
        selected_chunks.stride(1),
        selected_chunks.stride(2),
        HEAD_DIM=head_dim,
        GROUP_SIZE=num_heads // num_kv_heads,
        MAX_CHUNKS_PER_SEQUENCE=max_chunks_per_sequence,
        CHUNK_SIZE=chunk_size if chunk_size is not None else 0,
        TOPK=topk,
        BLOCK_TOPK=block_topk,
        BLOCK_TOK=block_tok,
        BLOCK_CHUNK=block_chunk,
        BLOCK_D=block_d,
        num_warps=4,
        num_stages=1,
    )
    return selected_chunks


@triton.jit
def _chunk_topk_streaming_kernel(
    q_ptr,
    chunk_means_ptr,
    chunk_end_ptr,
    batch_end_ptr,
    selected_chunks_ptr,
    num_heads,
    seqlen,
    stride_q_seq,
    stride_q_head,
    stride_q_d,
    stride_chunk_mean_chunk,
    stride_chunk_mean_head,
    stride_chunk_mean_d,
    stride_selected_rank,
    stride_selected_head,
    stride_selected_token,
    HEAD_DIM: tl.constexpr,
    GROUP_SIZE: tl.constexpr,
    NUM_CHUNKS: tl.constexpr,
    TOPK: tl.constexpr,
    BLOCK_TOPK: tl.constexpr,
    BLOCK_TOK: tl.constexpr,
    BLOCK_CHUNK: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    """Streaming top-k over compacted training chunks."""
    pid_tok = tl.program_id(0)
    pid_head = tl.program_id(1)
    if pid_head >= num_heads:
        return

    kv_head = pid_head // GROUP_SIZE
    offs_token = pid_tok * BLOCK_TOK + tl.arange(0, BLOCK_TOK)
    token_mask = offs_token < seqlen
    offs_d = tl.arange(0, BLOCK_D)
    mask_d = offs_d < HEAD_DIM
    chunk_rows = tl.arange(0, BLOCK_CHUNK)

    q_values = tl.load(
        q_ptr + offs_token[:, None] * stride_q_seq + pid_head * stride_q_head + offs_d[None, :] * stride_q_d,
        mask=token_mask[:, None] & mask_d[None, :],
        other=0.0,
    )

    best_scores = tl.full([BLOCK_TOK, BLOCK_TOPK], -3.0e38, dtype=tl.float32)
    best_ids = tl.full([BLOCK_TOK, BLOCK_TOPK], -1, dtype=tl.int32)

    for chunk_start in range(0, NUM_CHUNKS, BLOCK_CHUNK):
        chunk_offsets = chunk_start + chunk_rows
        chunk_mask = chunk_offsets < NUM_CHUNKS
        safe_offsets = tl.where(chunk_mask, chunk_offsets, 0)

        chunk_values = tl.load(
            chunk_means_ptr
            + safe_offsets[:, None] * stride_chunk_mean_chunk
            + kv_head * stride_chunk_mean_head
            + offs_d[None, :] * stride_chunk_mean_d,
            mask=chunk_mask[:, None] & mask_d[None, :],
            other=0.0,
        )
        gating = tl.dot(q_values, tl.trans(chunk_values), out_dtype=tl.float32)

        chunk_end = tl.load(chunk_end_ptr + safe_offsets, mask=chunk_mask, other=0)
        batch_end = tl.load(batch_end_ptr + safe_offsets, mask=chunk_mask, other=0)
        valid = (
            chunk_mask[None, :]
            & token_mask[:, None]
            & (offs_token[:, None] >= chunk_end[None, :])
            & (offs_token[:, None] < batch_end[None, :])
        )
        scores = tl.where(valid, gating, -3.0e38)
        ids = tl.where(valid, chunk_offsets[None, :], -1)

        tile_scores = tl.full([BLOCK_TOK, BLOCK_TOPK], -3.0e38, dtype=tl.float32)
        tile_ids = tl.full([BLOCK_TOK, BLOCK_TOPK], -1, dtype=tl.int32)
        tile_scores, tile_ids = _rank_candidates(scores, ids, tile_scores, tile_ids, BLOCK_TOPK)
        best_scores, best_ids = _merge_candidates(
            best_scores,
            best_ids,
            tile_scores,
            tile_ids,
            BLOCK_TOK,
            BLOCK_TOPK,
        )

    rank_offsets = tl.arange(0, BLOCK_TOPK)
    selected = tl.trans(best_ids)
    tl.store(
        selected_chunks_ptr
        + rank_offsets[:, None] * stride_selected_rank
        + pid_head * stride_selected_head
        + offs_token[None, :] * stride_selected_token,
        selected,
        mask=(rank_offsets[:, None] < TOPK) & token_mask[None, :] & (selected >= 0),
    )


@triton.jit
def _single_chunk_selection_kernel(
    chunk_end_ptr,
    batch_end_ptr,
    selected_chunks_ptr,
    seqlen,
    stride_selected_head,
    stride_selected_token,
    NUM_HEADS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """Top-1 of the only historical chunk.

    Triton-Ascend crashes lowering the streaming kernel when a single chunk is
    live; the degenerate case is a masked fill instead.
    """
    tokens = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = tokens < seqlen
    chunk_end = tl.load(chunk_end_ptr)
    batch_end = tl.load(batch_end_ptr)
    valid = mask & (tokens >= chunk_end) & (tokens < batch_end)
    for head in range(0, NUM_HEADS):
        tl.store(
            selected_chunks_ptr + head * stride_selected_head + tokens * stride_selected_token,
            0,
            mask=valid,
        )


def _compute_selected_chunks_streaming_triton(
    q: torch.Tensor,
    chunk_means: torch.Tensor,
    chunk_end: torch.Tensor,
    batch_end: torch.Tensor,
    topk: int,
) -> torch.Tensor:
    num_chunks, num_kv_heads, head_dim = chunk_means.shape
    num_heads = q.shape[1]
    if num_heads % num_kv_heads != 0:
        raise ValueError(f"q heads ({num_heads}) must be divisible by kv heads ({num_kv_heads})")
    if topk <= 0 or num_chunks == 0:
        return torch.empty(
            (0, num_heads, q.shape[0]),
            device=q.device,
            dtype=torch.int32,
        )
    if topk > num_chunks:
        raise ValueError(f"topk ({topk}) must not exceed the available chunks ({num_chunks})")
    if num_chunks == 1:
        # Triton-Ascend fails to lower the streaming kernel's single-iteration
        # chunk loop; the only reachable top-k is rank 0.
        selected_chunks = torch.full(
            (topk, num_heads, q.shape[0]),
            -1,
            device=q.device,
            dtype=torch.int32,
        )
        block = 512
        _single_chunk_selection_kernel[(cdiv(q.shape[0], block),)](
            chunk_end,
            batch_end,
            selected_chunks,
            q.shape[0],
            selected_chunks.stride(1),
            selected_chunks.stride(2),
            NUM_HEADS=num_heads,
            BLOCK=block,
        )
        return selected_chunks

    # See `_compute_selected_chunks_batched_streaming_triton`: rank 0 of a
    # Top-1 request keeps a masked second lane so no tile is one element wide.
    block_topk = max(2, triton.next_power_of_2(topk))
    if block_topk > 64:
        raise ValueError(f"streaming Top-K currently supports topk <= 64, got topk={topk}")
    selected_chunks = torch.full(
        (topk, num_heads, q.shape[0]),
        -1,
        device=q.device,
        dtype=torch.int32,
    )

    block_chunk = 32
    block_tok = 32 if block_topk <= 16 else 16
    block_d = max(16, triton.next_power_of_2(head_dim))
    grid = (cdiv(q.shape[0], block_tok), num_heads)
    _chunk_topk_streaming_kernel[grid](
        q,
        chunk_means,
        chunk_end,
        batch_end,
        selected_chunks,
        num_heads,
        q.shape[0],
        q.stride(0),
        q.stride(1),
        q.stride(2),
        chunk_means.stride(0),
        chunk_means.stride(1),
        chunk_means.stride(2),
        selected_chunks.stride(0),
        selected_chunks.stride(1),
        selected_chunks.stride(2),
        HEAD_DIM=head_dim,
        GROUP_SIZE=num_heads // num_kv_heads,
        NUM_CHUNKS=num_chunks,
        TOPK=topk,
        BLOCK_TOPK=block_topk,
        BLOCK_TOK=block_tok,
        BLOCK_CHUNK=block_chunk,
        BLOCK_D=block_d,
        num_warps=4,
        num_stages=1,
    )
    return selected_chunks


def gather_moba_q(q: torch.Tensor, indices: torch.Tensor) -> torch.Tensor:
    """Gather flattened query rows, accepting NPU tensors."""
    if q.ndim != 3:
        raise ValueError(f"q must have shape [seqlen, heads, head_dim], got {q.shape}")
    if indices.ndim != 1:
        raise ValueError(f"indices must be one-dimensional, got {indices.shape}")
    if q.device != indices.device:
        raise ValueError("q and indices must be on the same device")
    if indices.dtype not in (torch.int32, torch.int64):
        raise TypeError(f"indices must use int32 or int64, got {indices.dtype}")

    if torch.is_grad_enabled() and q.requires_grad:
        return _GatherMobaQNpu.apply(q, indices)
    return _gather_moba_q_forward(q, indices)


def _gather_moba_q_forward(q: torch.Tensor, indices: torch.Tensor) -> torch.Tensor:
    """Row gather without the CUDA-tuned autotune kernel (whose configs use
    ``cache_modifier=".cg"`` and L1-bypass hints that do not exist on 910B)."""
    head_dim = q.shape[-1]
    if indices.numel() == 0:
        return torch.empty((0, 1, head_dim), device=q.device, dtype=q.dtype)
    gathered = q.reshape(-1, head_dim).index_select(0, indices.to(torch.int64))
    return gathered.view(indices.numel(), 1, head_dim)


class _GatherMobaQNpu(torch.autograd.Function):
    """Gather MoBA query rows and scatter-accumulate their gradients.

    Triton-Ascend returns non-unique values from ``tl.atomic_add`` when several
    lanes hit the same address, so the CUDA backward kernel cannot be used.
    ``index_add_`` performs the same segmented reduction on the vendor side.
    """

    @staticmethod
    def forward(ctx, q: torch.Tensor, indices: torch.Tensor) -> torch.Tensor:
        ctx.save_for_backward(indices)
        ctx.q_shape = q.shape
        return _gather_moba_q_forward(q, indices)

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        (indices,) = ctx.saved_tensors
        flat = grad_output.reshape(indices.numel(), -1).to(torch.float32)
        grad_q = torch.zeros(
            (ctx.q_shape[0] * ctx.q_shape[1], ctx.q_shape[2]),
            device=grad_output.device,
            dtype=torch.float32,
        )
        grad_q.index_add_(0, indices.to(torch.int64), flat)
        return grad_q.to(grad_output.dtype).view(ctx.q_shape), None


_ROUTE_SCATTER_BLOCK = 4096


@triton.jit
def _scatter_route_metadata_kernel(
    order_ptr,
    route_positions_ptr,
    num_slots,
    num_routes_ptr,
    BLOCK: tl.constexpr,
):
    """Invert the expert-sorted permutation into compacted route positions.

    ``order[j]`` is the slot of the j-th compacted route, so ``route_positions``
    receives the global compacted position ``j`` at slot ``order[j]``.  Every
    address is written exactly once (``order`` is a permutation), which is what
    ``tl.atomic_add`` cannot guarantee on this hardware.  Invalid routes sort
    past ``num_routes`` and get -1.

    Only the scatter is done here: Triton-Ascend's integer ``//``/``%`` are
    approximate for values near 2**24 and would mangle the tail routes of every
    rank, so ``query_indices`` is derived with an exact torch remainder instead.
    """
    offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = offsets < num_slots
    slot = tl.load(order_ptr + offsets, mask=mask, other=0)
    num_routes = tl.load(num_routes_ptr)
    tl.store(
        route_positions_ptr + slot,
        tl.where(offsets < num_routes, offsets, -1),
        mask=mask,
    )


def _compact_routes_int64(selected_chunks: torch.Tensor, num_chunks: int, num_heads: int, seqlen: int):
    """Fallback for expert spaces that float32 cannot represent exactly.

    ``num_chunks * num_heads`` reaching 2**24 needs >128M chunks, which no
    supported sequence length produces; keep the exact int64 path anyway.
    """
    topk = selected_chunks.shape[0]
    device = selected_chunks.device
    num_slots = selected_chunks.numel()
    num_experts = num_chunks * num_heads

    flat = selected_chunks.permute(0, 2, 1).reshape(-1)
    slots = torch.arange(num_slots, device=device, dtype=torch.int64)
    heads = slots.remainder(num_heads)
    tokens = slots.div(num_heads, rounding_mode="floor").remainder(seqlen)
    valid = (flat >= 0) & (flat < num_chunks)
    experts = torch.where(valid, flat.to(torch.int64) * num_heads + heads, num_experts)

    order = torch.argsort(experts * num_slots + slots)
    sorted_experts = experts.index_select(0, order)
    positions_of_slot = torch.empty_like(slots)
    positions_of_slot.scatter_(0, order, slots)

    query_indices = (tokens.index_select(0, order) * num_heads + heads.index_select(0, order)).to(torch.int32)

    route_positions = torch.full((num_slots,), -1, device=device, dtype=torch.int32)
    route_positions[valid] = positions_of_slot[valid].to(torch.int32)
    route_positions = route_positions.view(topk, seqlen, num_heads).reshape(topk, seqlen * num_heads)

    valid_experts = sorted_experts[sorted_experts < num_experts]
    expert_counts = torch.bincount(valid_experts, minlength=num_experts).to(torch.int32)
    expert_offsets = torch.cat(
        (torch.zeros(1, device=device, dtype=torch.int32), expert_counts.cumsum(0, dtype=torch.int32))
    )
    return query_indices, route_positions, expert_counts, expert_offsets


def _compact_routes(selected_chunks: torch.Tensor, num_chunks: int, num_heads: int, seqlen: int):
    """Exact, atomic-free compaction of (rank, head, token) routes.

    ``tl.atomic_add`` cannot allocate unique slots on Ascend, so routes are
    ordered by a sort on the expert id.  The sort key is FP32 because
    ``torch.sort`` runs int64 on AiCPU (6.5 s of a 7.6 s stage at 29.4M slots)
    while FP32 sort runs on AiCore (52 ms); every expert id is below 2**24, so
    the key is exact.  The resulting expert slices and per-route positions are
    equivalent to the CUDA counter-based compaction (any within-expert order is
    valid).

    Invalid routes (chunk id out of range) sort last under the sentinel
    ``num_experts``; they are not counted and their route position stays -1.
    """
    topk = selected_chunks.shape[0]
    device = selected_chunks.device
    num_slots = selected_chunks.numel()
    num_experts = num_chunks * num_heads
    if num_experts >= (1 << 24):
        return _compact_routes_int64(selected_chunks, num_chunks, num_heads, seqlen)
    if num_slots == 0:
        route_positions = torch.empty(
            (topk, seqlen * num_heads), device=device, dtype=torch.int32
        )
        return (
            torch.empty((0,), device=device, dtype=torch.int32),
            route_positions,
            torch.zeros((num_experts,), device=device, dtype=torch.int32),
            torch.zeros((num_experts + 1,), device=device, dtype=torch.int32),
        )

    # [rank, token, head] order makes expert = chunk * heads + head.
    flat = selected_chunks.permute(0, 2, 1).reshape(-1)
    heads_of_slot = torch.arange(num_slots, device=device, dtype=torch.int32) % num_heads
    valid = (flat >= 0) & (flat < num_chunks)
    experts = torch.where(valid, flat * num_heads + heads_of_slot, num_experts)

    sorted_experts, order = torch.sort(experts.to(torch.float32))
    # Offsets come from a binary search over the sorted key: no bincount (which
    # is also AiCPU) and no cumsum over the route axis are needed.
    limits = torch.arange(num_experts + 1, device=device, dtype=torch.float32)
    expert_offsets = torch.searchsorted(sorted_experts, limits).to(torch.int32)
    expert_counts = expert_offsets[1:] - expert_offsets[:-1]

    route_positions = torch.empty((num_slots,), device=device, dtype=torch.int32)
    # slots are laid out as [rank, token, head], so the compacted query index of
    # a slot is exactly slot % (seqlen * num_heads).
    order = order.to(torch.int32)
    query_indices = order % (seqlen * num_heads)
    _scatter_route_metadata_kernel[(cdiv(num_slots, _ROUTE_SCATTER_BLOCK),)](
        order,
        route_positions,
        num_slots,
        expert_offsets[num_experts:],
        BLOCK=_ROUTE_SCATTER_BLOCK,
        num_warps=4,
        num_stages=1,
    )
    route_positions = route_positions.view(topk, seqlen, num_heads).reshape(topk, seqlen * num_heads)
    return query_indices, route_positions, expert_counts, expert_offsets


def _build_route_descriptors(expert_counts, expert_offsets, num_experts, num_slots, block_m, device):
    """Deterministic (expert, tile start) list sized by the CUDA capacity bound.

    Descriptors are expert-major, one per ``block_m`` routes of an expert.  They
    are derived with a vectorized binary search over the inclusive tile prefix
    sum instead of ``repeat_interleave``, which ran on AiCPU (167 ms at 491K
    descriptors).  No route counts are read back to Python.
    """
    capacity = cdiv(num_slots, block_m) + num_experts
    if num_experts == 0:
        empty = torch.full((capacity,), -1, device=device, dtype=torch.int32)
        return empty, torch.full_like(empty, -1)

    tile_counts = (expert_counts + (block_m - 1)) // block_m
    tile_ends = tile_counts.cumsum(0, dtype=torch.int32)
    tile_offsets = tile_ends - tile_counts
    total_tiles = tile_ends[-1]
    positions = torch.arange(capacity, device=device, dtype=torch.int32)
    # First expert whose inclusive tile end exceeds the descriptor index. Empty
    # experts share their end with the previous expert and are skipped.
    expert_of_tile = torch.searchsorted(tile_ends, positions, right=True).to(torch.int32)
    live = positions < total_tiles
    safe_experts = torch.where(live, expert_of_tile, 0).clamp_(0, num_experts - 1).to(torch.int64)
    descriptor_experts = torch.where(live, expert_of_tile, -1)
    descriptor_starts = torch.where(
        live,
        expert_offsets.index_select(0, safe_experts)
        + (positions - tile_offsets.index_select(0, safe_experts)) * block_m,
        -1,
    )
    return descriptor_experts, descriptor_starts


def _build_sparse_routes_device_triton(
    selected_chunks: torch.Tensor,
    num_chunks: int,
    num_heads: int,
    seqlen: int,
    block_m: int,
):
    """Build route metadata without reading route counts back to Python."""
    num_slots = selected_chunks.numel()
    (
        query_indices,
        route_positions,
        _expert_counts,
        expert_offsets,
    ) = _compact_routes(selected_chunks, num_chunks, num_heads, seqlen)
    num_experts = num_chunks * num_heads
    descriptor_experts, descriptor_starts = _build_route_descriptors(
        _expert_counts,
        expert_offsets,
        num_experts,
        num_slots,
        block_m,
        selected_chunks.device,
    )
    return query_indices, route_positions, expert_offsets, descriptor_experts, descriptor_starts


def _build_sparse_routes_triton(
    selected_chunks: torch.Tensor,
    num_chunks: int,
    num_heads: int,
    seqlen: int,
):
    """Group selected queries by (target chunk, head) for the autograd path."""
    (
        query_indices,
        route_positions,
        expert_counts,
        expert_offsets,
    ) = _compact_routes(selected_chunks, num_chunks, num_heads, seqlen)
    num_routes = int(expert_offsets[-1].item())
    max_count = int(expert_counts.max().item()) if expert_counts.numel() else 0
    return (
        query_indices[:num_routes],
        route_positions,
        expert_counts,
        expert_offsets,
        max_count,
    )


def _compute_chunk_means_triton(
    k: torch.Tensor,
    cu_chunk: torch.Tensor,
    filtered_chunk_indices: torch.Tensor,
    chunk_size: int,
) -> torch.Tensor:
    """Ascend launch policy for the shared per-chunk key-mean kernel.

    The generic launch requests two pipeline stages, which the BiSheng compiler
    turns into an over-sized unified buffer for strided inputs. A single stage
    keeps the same arithmetic with a discrete-program footprint.
    """
    from flag_attn.FLA.moba.routing import _chunk_mean_kernel

    num_chunks = filtered_chunk_indices.numel()
    _, num_heads, head_dim = k.shape
    if num_chunks == 0:
        return torch.empty((0, num_heads, head_dim), device=k.device, dtype=k.dtype)
    chunk_means = torch.empty((num_chunks, num_heads, head_dim), device=k.device, dtype=k.dtype)
    block_tok = min(64, triton.next_power_of_2(chunk_size))
    block_d = max(16, triton.next_power_of_2(head_dim))
    _chunk_mean_kernel[(num_chunks, num_heads)](
        k,
        cu_chunk,
        filtered_chunk_indices,
        chunk_means,
        k.stride(0),
        k.stride(1),
        k.stride(2),
        chunk_means.stride(0),
        chunk_means.stride(1),
        chunk_means.stride(2),
        num_chunks,
        num_heads,
        CHUNK_SIZE=chunk_size,
        HEAD_DIM=head_dim,
        BLOCK_TOK=block_tok,
        BLOCK_D=block_d,
        num_warps=4 if block_d >= 64 else 2,
        num_stages=1,
    )
    return chunk_means


def _compute_dense_chunk_means_triton(
    k: torch.Tensor,
    cu_chunk: torch.Tensor,
    valid_historical: torch.Tensor,
    chunk_size: int,
) -> torch.Tensor:
    """Ascend launch policy for the dense-slot key-mean kernel."""
    from flag_attn.FLA.moba.routing import _dense_chunk_mean_kernel

    num_chunk_slots = valid_historical.numel()
    _, num_kv_heads, head_dim = k.shape
    chunk_means = torch.empty(
        (num_chunk_slots, num_kv_heads, head_dim), device=k.device, dtype=k.dtype
    )
    block_tok = min(64, triton.next_power_of_2(chunk_size))
    block_d = max(16, triton.next_power_of_2(head_dim))
    _dense_chunk_mean_kernel[(num_chunk_slots, num_kv_heads)](
        k,
        cu_chunk,
        valid_historical,
        chunk_means,
        k.stride(0),
        k.stride(1),
        k.stride(2),
        chunk_means.stride(0),
        chunk_means.stride(1),
        chunk_means.stride(2),
        num_chunk_slots,
        num_kv_heads,
        CHUNK_SIZE=chunk_size,
        HEAD_DIM=head_dim,
        BLOCK_TOK=block_tok,
        BLOCK_D=block_d,
        num_warps=4 if block_d >= 64 else 2,
        num_stages=1,
    )
    return chunk_means


__all__ = [
    "_build_dense_chunk_metadata_triton",
    "_build_sparse_routes_device_triton",
    "_build_sparse_routes_triton",
    "_compute_chunk_means_triton",
    "_compute_dense_chunk_means_triton",
    "_compute_selected_chunks_batched_streaming_triton",
    "_compute_selected_chunks_streaming_triton",
    "_expand_kv_heads_triton",
    "_gather_moba_backward_inputs_triton",
    "_gather_moba_kv_triton",
    "_linear_offsets_triton",
    "_target_chunk_bounds_triton",
    "_validated_chunk_metadata",
    "calc_chunks",
    "gather_moba_q",
]

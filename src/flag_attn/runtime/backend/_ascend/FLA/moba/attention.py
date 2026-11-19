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

"""Ascend Triton MoBA kernels.

The generic implementation relies on CUDA device queries, autotuned merge
kernels and Triton primitives (``tl.topk`` with K > 1, ``tl.bitonic_merge``)
that the Ascend compiler either rejects or lowers incorrectly.  This module
keeps the shared ``@triton.jit`` attention kernels, but replaces the launch
policy, the merge entry point and the routed top-k selection.
"""

import torch
import triton
import triton.language as tl

from flag_attn.FLA.moba.attention import (
    _routed_gqa_attn_fwd_kernel,
    _varlen_attn_bwd_dkdv_kernel,
    _varlen_attn_bwd_dq_kernel,
    _varlen_attn_fwd_kernel,
)
from flag_attn.FLA.moba.routing import cdiv

# ``tl.dot`` needs a 16-wide reduction.  BLOCK_M=BLOCK_N=64 keeps the FP32
# score tile and both K/V tiles inside the 910B unified buffer with one stage.
_BLOCK_M = 64
_BLOCK_N = 64
_BLOCK_M_SMALL_D = 32
_BLOCK_N_SMALL_D = 32
_NUM_WARPS = 4
_NUM_STAGES = 1


def _attention_launch_config(head_dim: int, device: torch.device):
    block_d = max(16, triton.next_power_of_2(head_dim))
    if head_dim <= 128:
        return _BLOCK_M, _BLOCK_N, block_d, _NUM_WARPS, _NUM_STAGES
    return _BLOCK_M_SMALL_D, _BLOCK_N_SMALL_D, block_d, _NUM_WARPS, _NUM_STAGES


def _triton_varlen_forward(
    q,
    k,
    v,
    cu_seqlens_q,
    cu_seqlens_k,
    max_seqlen_q,
    max_seqlen_k,
    softmax_scale,
    causal,
):
    total_q, num_heads, head_dim = q.shape
    num_kv_heads = k.shape[1]
    if num_heads % num_kv_heads != 0:
        raise ValueError(f"q heads ({num_heads}) must be divisible by kv heads ({num_kv_heads})")
    group_size = num_heads // num_kv_heads
    num_sequences = cu_seqlens_q.numel() - 1
    out = torch.empty(q.shape, device=q.device, dtype=q.dtype)
    lse = torch.empty((num_heads, total_q), device=q.device, dtype=torch.float32)
    block_m, block_n, block_d, num_warps, num_stages = _attention_launch_config(head_dim, q.device)
    num_blocks = cdiv(max_seqlen_q, block_m)
    grid = (num_blocks * num_sequences * num_heads,)
    _varlen_attn_fwd_kernel[grid](
        q,
        k,
        v,
        out,
        lse,
        cu_seqlens_q,
        cu_seqlens_k,
        q.stride(0),
        q.stride(1),
        q.stride(2),
        k.stride(0),
        k.stride(1),
        k.stride(2),
        v.stride(0),
        v.stride(1),
        v.stride(2),
        out.stride(0),
        out.stride(1),
        out.stride(2),
        lse.stride(0),
        lse.stride(1),
        num_heads=num_heads,
        GROUP_SIZE=group_size,
        softmax_scale=softmax_scale,
        HEAD_DIM=head_dim,
        MAX_SEQLEN_K=max_seqlen_k,
        BLOCK_M=block_m,
        BLOCK_N=block_n,
        BLOCK_D=block_d,
        NUM_BLOCKS=num_blocks,
        CAUSAL=causal,
        num_warps=num_warps,
        num_stages=num_stages,
    )
    return out, lse


def _triton_varlen_backward(
    dout,
    q,
    k,
    v,
    out,
    softmax_lse,
    dq,
    dk,
    dv,
    cu_seqlens_q,
    cu_seqlens_k,
    max_seqlen_q,
    max_seqlen_k,
    softmax_scale,
    causal,
):
    _, num_heads, head_dim = q.shape
    num_sequences = cu_seqlens_q.numel() - 1
    block_m, block_n, block_d, num_warps, num_stages = _attention_launch_config(head_dim, q.device)
    common = (q, k, v, out, dout, softmax_lse)
    strides = (
        q.stride(0),
        q.stride(1),
        q.stride(2),
        k.stride(0),
        k.stride(1),
        k.stride(2),
        v.stride(0),
        v.stride(1),
        v.stride(2),
        out.stride(0),
        out.stride(1),
        out.stride(2),
        dout.stride(0),
        dout.stride(1),
        dout.stride(2),
        softmax_lse.stride(0),
        softmax_lse.stride(1),
    )
    num_q_blocks = cdiv(max_seqlen_q, block_m)
    dq_grid = (num_q_blocks * num_sequences * num_heads,)
    _varlen_attn_bwd_dq_kernel[dq_grid](
        *common,
        dq,
        cu_seqlens_q,
        cu_seqlens_k,
        *strides,
        dq.stride(0),
        dq.stride(1),
        dq.stride(2),
        num_heads=num_heads,
        softmax_scale=softmax_scale,
        HEAD_DIM=head_dim,
        MAX_SEQLEN_K=max_seqlen_k,
        BLOCK_M=block_m,
        BLOCK_N=block_n,
        BLOCK_D=block_d,
        NUM_BLOCKS=num_q_blocks,
        CAUSAL=causal,
        num_warps=num_warps,
        num_stages=num_stages,
    )
    num_k_blocks = cdiv(max_seqlen_k, block_n)
    dkdv_grid = (num_k_blocks * num_sequences * num_heads,)
    _varlen_attn_bwd_dkdv_kernel[dkdv_grid](
        *common,
        dk,
        dv,
        cu_seqlens_q,
        cu_seqlens_k,
        *strides,
        dk.stride(0),
        dk.stride(1),
        dk.stride(2),
        dv.stride(0),
        dv.stride(1),
        dv.stride(2),
        num_heads=num_heads,
        softmax_scale=softmax_scale,
        HEAD_DIM=head_dim,
        MAX_SEQLEN_Q=max_seqlen_q,
        BLOCK_M=block_m,
        BLOCK_N=block_n,
        BLOCK_D=block_d,
        NUM_BLOCKS=num_k_blocks,
        CAUSAL=causal,
        num_warps=num_warps,
        num_stages=num_stages,
    )


def _routed_sparse_attention_triton(
    q,
    k,
    v,
    query_indices,
    expert_offsets,
    descriptor_experts,
    descriptor_starts,
    cu_seqlens,
    max_chunks_per_sequence,
    chunk_size,
):
    num_q_heads = q.shape[1]
    num_kv_heads = k.shape[1]
    group_size = num_q_heads // num_kv_heads
    head_dim = q.shape[2]
    block_m, block_n, block_d, num_warps, num_stages = _attention_launch_config(head_dim, q.device)
    route_out = torch.empty((query_indices.numel(), head_dim), device=q.device, dtype=q.dtype)
    route_lse = torch.empty((query_indices.numel(),), device=q.device, dtype=torch.float32)
    _routed_gqa_attn_fwd_kernel[(descriptor_experts.numel(),)](
        q,
        k,
        v,
        query_indices,
        expert_offsets,
        descriptor_experts,
        descriptor_starts,
        cu_seqlens,
        route_out,
        route_lse,
        q.stride(0),
        q.stride(1),
        q.stride(2),
        k.stride(0),
        k.stride(1),
        k.stride(2),
        v.stride(0),
        v.stride(1),
        v.stride(2),
        route_out.stride(0),
        route_out.stride(1),
        q.shape[-1] ** -0.5,
        NUM_Q_HEADS=num_q_heads,
        GROUP_SIZE=group_size,
        MAX_CHUNKS_PER_SEQUENCE=max_chunks_per_sequence,
        CHUNK_SIZE=chunk_size,
        HEAD_DIM=head_dim,
        BLOCK_M=block_m,
        BLOCK_N=block_n,
        BLOCK_D=block_d,
        num_warps=num_warps,
        num_stages=num_stages,
    )
    return route_out, route_lse


class _TritonVarlenAttention(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, k, v, cu_q, cu_k, max_q, max_k, causal):
        scale = q.shape[-1] ** -0.5
        out, lse = _triton_varlen_forward(q, k, v, cu_q, cu_k, max_q, max_k, scale, causal)
        ctx.save_for_backward(q, k, v, out, lse, cu_q, cu_k)
        ctx.max_q, ctx.max_k, ctx.scale, ctx.causal = max_q, max_k, scale, causal
        return out

    @staticmethod
    def backward(ctx, dout):
        q, k, v, out, lse, cu_q, cu_k = ctx.saved_tensors
        dq, dk, dv = torch.empty_like(q), torch.empty_like(k), torch.empty_like(v)
        _triton_varlen_backward(
            dout,
            q,
            k,
            v,
            out,
            lse,
            dq,
            dk,
            dv,
            cu_q,
            cu_k,
            ctx.max_q,
            ctx.max_k,
            ctx.scale,
            ctx.causal,
        )
        return dq, dk, dv, None, None, None, None, None


def _triton_varlen_func(q, k, v, cu_seqlens_q, cu_seqlens_k, max_seqlen_q, max_seqlen_k, causal):
    return _TritonVarlenAttention.apply(
        q,
        k,
        v,
        cu_seqlens_q,
        cu_seqlens_k,
        max_seqlen_q,
        max_seqlen_k,
        causal,
    )


def _fused_merge_softmax_triton(
    self_out,
    self_lse,
    moba_out,
    moba_lse,
    route_positions,
    final_out,
    final_lse,
):
    """Merge local and routed outputs.

    The shared kernel cannot be used: Triton-Ascend fails to legalize its
    ``tl.where(mask, positions, 0)`` scalar materialization, and its autotune
    key issues CUDA capability queries.
    """
    from flag_attn.FLA.moba.routing import _copy_triton

    num_rows, head_dim = self_out.shape
    topk = route_positions.shape[0]
    if topk == 0 or moba_out.numel() == 0:
        _copy_triton(self_out, final_out)
        _copy_triton(self_lse, final_lse)
        return

    block_d = min(128, max(16, triton.next_power_of_2(head_dim)))
    # TOPK == 1 lowers to one-element tiles, which Triton-Ascend cannot
    # legalize; padding the rank axis to two lanes keeps every load masked.
    block_topk = max(2, triton.next_power_of_2(topk))
    _fused_merge_softmax_kernel[(num_rows,)](
        self_out,
        self_lse,
        moba_out,
        moba_lse,
        route_positions,
        final_out,
        final_lse,
        num_rows,
        head_dim,
        self_out.stride(0),
        self_out.stride(1),
        self_lse.stride(0),
        self_lse.stride(1),
        moba_out.stride(0),
        moba_out.stride(1),
        route_positions.stride(0),
        route_positions.stride(1),
        final_out.stride(0),
        final_out.stride(1),
        final_lse.stride(0),
        final_lse.stride(1),
        num_heads=self_lse.shape[0],
        NUM_ROUTES=topk,
        BLOCK_D=block_d,
        TOPK=block_topk,
        num_warps=4,
        num_stages=1,
    )


@triton.jit
def _fused_merge_softmax_kernel(
    self_out_ptr,
    self_lse_ptr,
    moba_out_ptr,
    moba_lse_ptr,
    route_positions_ptr,
    out_ptr,
    final_lse_ptr,
    num_rows,
    head_dim,
    stride_self_row,
    stride_self_d,
    stride_self_lse_head,
    stride_self_lse_token,
    stride_moba_row,
    stride_moba_d,
    stride_route_rank,
    stride_route_row,
    stride_out_row,
    stride_out_d,
    stride_final_lse_head,
    stride_final_lse_token,
    num_heads: tl.constexpr,
    BLOCK_D: tl.constexpr,
    TOPK: tl.constexpr,
    NUM_ROUTES: tl.constexpr,
):
    row_id = tl.program_id(0)
    if row_id >= num_rows:
        return

    offs_k = tl.arange(0, TOPK)
    route_mask = offs_k < NUM_ROUTES
    positions = tl.load(
        route_positions_ptr + offs_k * stride_route_rank + row_id * stride_route_row,
        mask=route_mask,
        other=-1,
    )
    mask_k = route_mask & (positions >= 0)
    # The rank axis is padded to at least two lanes, so a zero materialization
    # legalizes; clamping keeps the masked loads free of negative offsets.
    safe_positions = tl.maximum(positions, tl.zeros((TOPK,), dtype=tl.int32))

    token = row_id // num_heads
    head = row_id - token * num_heads
    self_lse = tl.load(self_lse_ptr + head * stride_self_lse_head + token * stride_self_lse_token).to(tl.float32)
    moba_lse = tl.load(
        moba_lse_ptr + safe_positions,
        mask=mask_k,
        other=-float("inf"),
    ).to(tl.float32)

    max_lse = tl.maximum(self_lse, tl.max(moba_lse, axis=0))
    self_se = tl.exp(self_lse - max_lse)
    moba_se = tl.exp(moba_lse - max_lse)
    moba_se = tl.where(mask_k, moba_se, 0.0)
    total_se = self_se + tl.sum(moba_se, axis=0)
    merged_lse = tl.log(total_se) + max_lse
    tl.store(
        final_lse_ptr + head * stride_final_lse_head + token * stride_final_lse_token,
        merged_lse,
    )

    inv_total = 1.0 / total_se
    self_factor = self_se * inv_total
    moba_factor = moba_se * inv_total

    offs_d = tl.arange(0, BLOCK_D)
    for d_start in range(0, head_dim, BLOCK_D):
        mask_d = (d_start + offs_d) < head_dim

        self_vals = tl.load(
            self_out_ptr + row_id * stride_self_row + (d_start + offs_d) * stride_self_d,
            mask=mask_d,
            other=0.0,
        ).to(tl.float32)
        acc = self_vals * self_factor

        moba_vals = tl.load(
            moba_out_ptr + safe_positions[:, None] * stride_moba_row + (d_start + offs_d)[None, :] * stride_moba_d,
            mask=mask_k[:, None] & mask_d[None, :],
            other=0.0,
        ).to(tl.float32)
        acc = acc + tl.sum(moba_vals * moba_factor[:, None], axis=0)

        tl.store(
            out_ptr + row_id * stride_out_row + (d_start + offs_d) * stride_out_d,
            acc,
            mask=mask_d,
        )

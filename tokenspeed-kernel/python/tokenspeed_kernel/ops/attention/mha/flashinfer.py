# Copyright (c) 2026 LightSeek Foundation
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in
# all copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.

from __future__ import annotations

import math
from collections import deque
from collections.abc import Sequence
from functools import wraps
from inspect import signature
from itertools import accumulate

import torch
from tokenspeed_kernel.ops.tuning import untuned
from tokenspeed_kernel.platform import (
    ArchVersion,
    CapabilityRequirement,
    current_platform,
    resolve_enable_pdl,
    with_pdl_default,
)
from tokenspeed_kernel.registry import ErrorClass, Priority, error_fn, register_kernel
from tokenspeed_kernel.signature import (
    ScaleFormat,
    dense_tensor_format,
    format_signature,
    format_signatures,
    tensor_format,
)

platform = current_platform()

BatchDecodeWithPagedKVCacheWrapper = ErrorClass
BatchMLAPagedAttentionWrapper = ErrorClass
BatchPrefillWithPagedKVCacheWrapper = ErrorClass
BatchPrefillWithRaggedKVCacheWrapper = ErrorClass
cudnn_batch_prefill_with_kv_cache = error_fn
get_trtllm_gen_multi_ctas_kv_counter_bytes = error_fn
trtllm_batch_context_with_kv_cache = error_fn
trtllm_batch_decode_with_kv_cache = error_fn
trtllm_batch_decode_with_kv_cache_mla = error_fn
trtllm_ragged_attention_deepseek = error_fn


def _untuned_with_lse(function):
    """MLA decode tunes batches up to 8192, and with ``return_lse`` each one
    reserves 256 rows of softmax stats per request and head from the workspace,
    more than it holds: a log-sum-exp call takes the cached or heuristic tactic."""
    return_lse_index = tuple(signature(function).parameters).index("return_lse")

    @wraps(function)
    def wrapper(*args, **kwargs):
        if len(args) > return_lse_index:
            return_lse = args[return_lse_index]
        else:
            return_lse = kwargs.get("return_lse", False)
        if not return_lse:
            return function(*args, **kwargs)
        with untuned("trtllm_batch_decode_mla"):
            return function(*args, **kwargs)

    return wrapper


if platform.is_nvidia:
    from flashinfer.decode import (
        BatchDecodeWithPagedKVCacheWrapper,
    )
    from flashinfer.decode import (
        trtllm_batch_decode_with_kv_cache as _trtllm_batch_decode_with_kv_cache,
    )
    from flashinfer.decode import (
        trtllm_batch_decode_with_kv_cache_mla as _trtllm_batch_decode_with_kv_cache_mla,
    )
    from flashinfer.prefill import (
        BatchPrefillWithPagedKVCacheWrapper,
        BatchPrefillWithRaggedKVCacheWrapper,
        cudnn_batch_prefill_with_kv_cache,
    )
    from flashinfer.prefill import (
        trtllm_batch_context_with_kv_cache as _trtllm_batch_context_with_kv_cache,
    )
    from flashinfer.prefill import (
        trtllm_ragged_attention_deepseek as _trtllm_ragged_attention_deepseek,
    )
    from flashinfer.utils import get_trtllm_gen_multi_ctas_kv_counter_bytes

    trtllm_batch_context_with_kv_cache = with_pdl_default(
        _trtllm_batch_context_with_kv_cache
    )
    trtllm_batch_decode_with_kv_cache = with_pdl_default(
        _trtllm_batch_decode_with_kv_cache
    )
    trtllm_batch_decode_with_kv_cache_mla = _untuned_with_lse(
        with_pdl_default(_trtllm_batch_decode_with_kv_cache_mla)
    )
    trtllm_ragged_attention_deepseek = with_pdl_default(
        _trtllm_ragged_attention_deepseek
    )


if platform.is_blackwell or platform.is_hopper:
    from flashinfer.mla import BatchMLAPagedAttentionWrapper


# ------------------------------------------------------------------------------
# Kernel registration
# ------------------------------------------------------------------------------

_workspace_buffer: torch.Tensor | None = None
# trtllm-gen's multi-CTA KV semaphores, one zeroed buffer per device. The
# decode kernel resets them at the end of every launch, so every decode shares
# it; FlashInfer would otherwise zero-fill a fresh buffer per call (one more
# launch per attention layer).
_kv_counter_buffers: dict[torch.device, torch.Tensor] = {}
_KV_COUNTER_BYTES = 1 << 20


def _kv_counter_buffer(
    device: torch.device, batch_size: int, num_qo_heads: int
) -> torch.Tensor | None:
    """The device's shared counter buffer, or None (FlashInfer then zero-fills
    its own) for a decode that needs more semaphores, or while a CUDA graph
    captures before an eager decode allocated the buffer."""
    sm_count = torch.cuda.get_device_properties(device).multi_processor_count
    required = get_trtllm_gen_multi_ctas_kv_counter_bytes(
        batch_size, num_qo_heads, sm_count
    )
    if required > _KV_COUNTER_BYTES:
        return None
    counter = _kv_counter_buffers.get(device)
    if counter is None and not torch.cuda.is_current_stream_capturing():
        counter = torch.zeros(_KV_COUNTER_BYTES, dtype=torch.uint8, device=device)
        _kv_counter_buffers[device] = counter
    return counter


if platform.is_nvidia and platform.is_hopper_plus:
    # Dense caches, plus an FP8 cache at per-tensor scales (``fp8_kv_scales``).
    _SCALED_FP8_CACHE = tensor_format(
        "scaled-fp8",
        torch.float8_e4m3fn,
        scale=ScaleFormat(storage_dtype=torch.float32, granularity="tensor"),
    )
    _TRTLLM_GEN_SIGNATURES = format_signatures(
        ("q", "k_cache", "v_cache"),
        "dense",
        {torch.float16, torch.bfloat16, torch.float8_e4m3fn},
    ) | {
        format_signature(
            q=dense_tensor_format(torch.float8_e4m3fn),
            k_cache=_SCALED_FP8_CACHE,
            v_cache=_SCALED_FP8_CACHE,
        )
    }

    @register_kernel(
        "attention",
        "mha_extend_with_kvcache",
        name="flashinfer_trtllm_mha_extend_with_kvcache",
        solution="flashinfer",
        capability=CapabilityRequirement(
            min_arch_version=ArchVersion(10, 0),
            # SM12x has no context kernel.
            max_arch_version=ArchVersion(10, 7),
            vendors=frozenset({"nvidia"}),
        ),
        signatures=_TRTLLM_GEN_SIGNATURES,
        priority=Priority.SPECIALIZED,
        traits={
            "head_dim": frozenset({64, 128, 256}),
            "is_causal": frozenset({False, True}),
            "logit_cap": frozenset({False}),
            "return_lse": frozenset({False}),
            "sinks": frozenset({False, True}),
            "sliding_window": frozenset({False, True}),
        },
    )
    def flashinfer_trtllm_mha_extend_with_kvcache(
        q: torch.Tensor,
        cu_seqlens_q: torch.Tensor,
        cu_seqlens_kv: torch.Tensor,
        k_cache: torch.Tensor,
        v_cache: torch.Tensor,
        page_table: torch.Tensor,
        cache_seqlens: torch.Tensor,
        max_seqlen_q: int,
        max_seqlen_k: int,
        is_causal: bool = False,
        window_left: int = -1,
        logit_cap: float = 0.0,
        sinks: torch.Tensor | None = None,
        return_lse: bool = False,
        softmax_scale: float | None = None,
        q_scale: torch.Tensor | None = None,
        k_scale: torch.Tensor | None = None,
        v_scale: torch.Tensor | None = None,
        fp8_kv_scales: tuple[float, float] | None = None,
        enable_pdl: bool | None = None,
    ) -> torch.Tensor:
        if softmax_scale is None:
            softmax_scale = 1.0 / math.sqrt(q.shape[-1])
        # A scaled cache's rows are K / k and V / v: k joins the logit scale, v the output's.
        k_descale, v_descale = (1.0, 1.0) if fp8_kv_scales is None else fp8_kv_scales
        global _workspace_buffer
        if _workspace_buffer is None:
            _workspace_buffer = torch.zeros(
                512 * 1024 * 1024,
                dtype=torch.uint8,
                device=q.device,
            )
        # TRTLLM kernels require fp32 sinks.
        if sinks is not None and sinks.dtype != torch.float32:
            sinks = sinks.to(torch.float32)

        return trtllm_batch_context_with_kv_cache(
            query=q,
            kv_cache=(
                k_cache.permute(0, 2, 1, 3),
                v_cache.permute(0, 2, 1, 3),
            ),
            workspace_buffer=_workspace_buffer,
            block_tables=page_table,
            seq_lens=cache_seqlens,
            max_q_len=max_seqlen_q,
            max_kv_len=max_seqlen_k,
            bmm1_scale=softmax_scale * k_descale,
            bmm2_scale=v_descale,
            batch_size=cache_seqlens.shape[0],
            cum_seq_lens_q=cu_seqlens_q,
            cum_seq_lens_kv=cu_seqlens_kv,
            window_left=window_left,
            sinks=sinks,
            out_dtype=(torch.bfloat16 if q.dtype == torch.float8_e4m3fn else q.dtype),
            causal=is_causal,
            enable_pdl=resolve_enable_pdl(enable_pdl),
        )

    @register_kernel(
        "attention",
        "mha_decode_with_kvcache",
        name="flashinfer_trtllm_mha_decode_with_kvcache",
        solution="flashinfer",
        capability=CapabilityRequirement(
            min_arch_version=ArchVersion(10, 0),
            # On SM121 FlashInfer runs XQA here, 2-3x slower than Triton for one
            # request.
            max_arch_version=ArchVersion(10, 7),
            vendors=frozenset({"nvidia"}),
        ),
        signatures=_TRTLLM_GEN_SIGNATURES,
        priority=Priority.SPECIALIZED,
        traits={
            "logit_cap": frozenset({False}),
            "return_lse": frozenset({False}),
            "sinks": frozenset({False, True}),
            "sliding_window": frozenset({False, True}),
            # FA3/FA4/flashinfer take no token sink; the Triton leaf does.
            "window_sink": frozenset({False}),
        },
    )
    def flashinfer_trtllm_mha_decode_with_kvcache(
        q: torch.Tensor,
        k_cache: torch.Tensor,
        v_cache: torch.Tensor,
        page_table: torch.Tensor,
        cache_seqlens: torch.Tensor,
        max_seqlen_k: int,
        max_seqlen_q: int = 1,
        window_left: int = -1,
        logit_cap: float = 0.0,
        sinks: torch.Tensor | None = None,
        return_lse: bool = False,
        softmax_scale: float | None = None,
        q_scale: torch.Tensor | None = None,
        k_scale: torch.Tensor | None = None,
        v_scale: torch.Tensor | None = None,
        fp8_kv_scales: tuple[float, float] | None = None,
        enable_pdl: bool | None = None,
    ) -> torch.Tensor:
        if softmax_scale is None:
            softmax_scale = 1.0 / math.sqrt(q.shape[-1])
        # A scaled cache's rows are K / k and V / v: k joins the logit scale, v the output's.
        k_descale, v_descale = (1.0, 1.0) if fp8_kv_scales is None else fp8_kv_scales
        global _workspace_buffer
        if _workspace_buffer is None:
            _workspace_buffer = torch.zeros(
                512 * 1024 * 1024,
                dtype=torch.uint8,
                device=q.device,
            )

        # TRTLLM kernels require fp32 sinks
        if sinks is not None and sinks.dtype != torch.float32:
            sinks = sinks.to(torch.float32)

        return trtllm_batch_decode_with_kv_cache(
            query=q,
            kv_cache=(
                k_cache.permute(0, 2, 1, 3),
                v_cache.permute(0, 2, 1, 3),
            ),
            workspace_buffer=_workspace_buffer,
            block_tables=page_table,
            seq_lens=cache_seqlens,
            max_seq_len=max_seqlen_k,
            bmm1_scale=softmax_scale * k_descale,
            bmm2_scale=v_descale,
            window_left=window_left,
            sinks=sinks,
            out_dtype=(torch.bfloat16 if q.dtype == torch.float8_e4m3fn else q.dtype),
            q_len_per_req=max_seqlen_q,
            enable_pdl=resolve_enable_pdl(enable_pdl),
            multi_ctas_kv_counter_buffer=_kv_counter_buffer(
                q.device, q.shape[0] // max_seqlen_q, q.shape[1]
            ),
        )


if platform.is_sm121:

    class _PagedPrefillPlans:
        """FlashInfer paged-prefill wrappers, planned once per forward and geometry.

        ``plan`` fills a pinned buffer and copies it to the device
        asynchronously, so planning a wrapper again before the GPU has run that
        copy would change an earlier launch. Each geometry therefore cycles
        through several wrappers, and waits only when all are still queued.
        """

        _WRAPPERS = 4

        def __init__(self) -> None:
            self._rings: dict[tuple, deque] = {}
            self._current: dict[tuple, tuple] = {}

        def get(
            self,
            q: torch.Tensor,
            k_cache: torch.Tensor,
            page_table: torch.Tensor,
            cu_seqlens_q_cpu: Sequence[int],
            cache_seqlens_cpu: Sequence[int],
            is_causal: bool,
            window_left: int,
            softmax_scale: float,
        ) -> BatchPrefillWithPagedKVCacheWrapper:
            geometry = (
                q.device,
                q.shape[1:],
                k_cache.shape[1:],
                is_causal,
                window_left,
                softmax_scale,
            )
            # A forward passes the same objects to each of its layers and the
            # next forward passes new ones. Holding them keeps their identity.
            inputs = (page_table, cu_seqlens_q_cpu, cache_seqlens_cpu)
            current = self._current.get(geometry)
            if current is not None and all(
                a is b for a, b in zip(current[0], inputs, strict=True)
            ):
                return current[1]

            ring = self._rings.setdefault(geometry, deque())
            if len(ring) < self._WRAPPERS:
                wrapper = BatchPrefillWithPagedKVCacheWrapper(
                    _paged_prefill_workspace(q.device), "NHD"
                )
            else:
                wrapper, planned = ring.popleft()
                planned.synchronize()
            page_size = k_cache.shape[1]
            pages = [-(-length // page_size) for length in cache_seqlens_cpu]
            wrapper.plan(
                torch.tensor(cu_seqlens_q_cpu, dtype=torch.int32),
                torch.tensor([0, *accumulate(pages)], dtype=torch.int32),
                torch.cat([row[:n] for row, n in zip(page_table, pages, strict=True)]),
                torch.tensor(
                    [(length - 1) % page_size + 1 for length in cache_seqlens_cpu],
                    dtype=torch.int32,
                ),
                q.shape[1],
                k_cache.shape[2],
                q.shape[2],
                page_size,
                causal=is_causal,
                window_left=window_left,
                sm_scale=softmax_scale,
                q_data_type=q.dtype,
                kv_data_type=k_cache.dtype,
            )
            planned = torch.cuda.Event()
            planned.record()
            ring.append((wrapper, planned))
            self._current[geometry] = (inputs, wrapper)
            return wrapper

    _paged_prefill_plans = _PagedPrefillPlans()
    _paged_prefill_workspaces: dict[torch.device, torch.Tensor] = {}

    def _paged_prefill_workspace(device: torch.device) -> torch.Tensor:
        """The device's float workspace; launches on one stream can share it."""
        workspace = _paged_prefill_workspaces.get(device)
        if workspace is None:
            workspace = torch.empty(256 << 20, dtype=torch.uint8, device=device)
            _paged_prefill_workspaces[device] = workspace
        return workspace

    @register_kernel(
        "attention",
        "mha_extend_with_kvcache",
        name="flashinfer_paged_mha_extend_with_kvcache",
        solution="flashinfer",
        capability=CapabilityRequirement(
            min_arch_version=ArchVersion(12, 1),
            max_arch_version=ArchVersion(12, 1),
            vendors=frozenset({"nvidia"}),
        ),
        signatures=format_signatures(
            ("q", "k_cache", "v_cache"), "dense", {torch.bfloat16}
        ),
        priority=Priority.SPECIALIZED,
        traits={
            "host_lengths": frozenset({True}),
            "is_causal": frozenset({False, True}),
            "logit_cap": frozenset({False}),
            "return_lse": frozenset({False}),
            "sinks": frozenset({False}),
            "sliding_window": frozenset({False, True}),
        },
    )
    def flashinfer_paged_mha_extend_with_kvcache(
        q: torch.Tensor,
        cu_seqlens_q: torch.Tensor,
        cu_seqlens_kv: torch.Tensor,
        k_cache: torch.Tensor,
        v_cache: torch.Tensor,
        page_table: torch.Tensor,
        cache_seqlens: torch.Tensor,
        max_seqlen_q: int,
        max_seqlen_k: int,
        *,
        cu_seqlens_q_cpu: Sequence[int],
        cache_seqlens_cpu: Sequence[int],
        is_causal: bool = False,
        window_left: int = -1,
        logit_cap: float = 0.0,
        sinks: torch.Tensor | None = None,
        return_lse: bool = False,
        softmax_scale: float | None = None,
        q_scale: torch.Tensor | None = None,
        k_scale: torch.Tensor | None = None,
        v_scale: torch.Tensor | None = None,
        enable_pdl: bool | None = None,
    ) -> torch.Tensor:
        """Paged prefill on the GB10, which has no TRT-LLM context kernel."""
        wrapper = _paged_prefill_plans.get(
            q,
            k_cache,
            page_table,
            cu_seqlens_q_cpu,
            cache_seqlens_cpu,
            is_causal,
            window_left,
            1.0 / math.sqrt(q.shape[-1]) if softmax_scale is None else softmax_scale,
        )
        return wrapper.run(q, (k_cache, v_cache))


# ------------------------------------------------------------------------------
# Direct export
# ------------------------------------------------------------------------------

__all__ = [
    "BatchDecodeWithPagedKVCacheWrapper",
    "BatchMLAPagedAttentionWrapper",
    "BatchPrefillWithPagedKVCacheWrapper",
    "BatchPrefillWithRaggedKVCacheWrapper",
    "cudnn_batch_prefill_with_kv_cache",
    "get_trtllm_gen_multi_ctas_kv_counter_bytes",
    "trtllm_batch_context_with_kv_cache",
    "trtllm_batch_decode_with_kv_cache",
    "trtllm_batch_decode_with_kv_cache_mla",
    "trtllm_ragged_attention_deepseek",
]

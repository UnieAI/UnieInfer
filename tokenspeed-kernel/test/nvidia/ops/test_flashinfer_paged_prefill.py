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

"""The GB10's paged prefill attention against the Triton kernel."""

from __future__ import annotations

import pytest
import torch
from tokenspeed_kernel.ops.attention.mha import mha_extend_with_kvcache
from tokenspeed_kernel.platform import current_platform

pytestmark = pytest.mark.skipif(
    not (torch.cuda.is_available() and current_platform().is_sm121),
    reason="needs an SM121 GPU",
)

KERNEL = "flashinfer_paged_mha_extend_with_kvcache"
PAGE, HEADS, KV_HEADS, DIM = 64, 32, 2, 128


class _Prefill:
    """One forward's inputs: each request's new rows and the length they end at."""

    def __init__(self, new: list[int], total: list[int], seed: int) -> None:
        generator = torch.Generator("cuda").manual_seed(seed)

        def randn(*shape: int) -> torch.Tensor:
            return torch.randn(
                shape, device="cuda", dtype=torch.bfloat16, generator=generator
            )

        pages = [-(-length // PAGE) for length in total]
        self.k = randn(sum(pages) + 1, PAGE, KV_HEADS, DIM)
        self.v = randn(sum(pages) + 1, PAGE, KV_HEADS, DIM)
        self.q = randn(sum(new), HEADS, DIM)
        # Scattered page ids; unused table entries stay 0, the reserved page.
        ids = torch.randperm(sum(pages), device="cuda", generator=generator) + 1
        self.table = torch.zeros(len(new), max(pages), dtype=torch.int32, device="cuda")
        start = 0
        for row, count in enumerate(pages):
            self.table[row, :count] = ids[start : start + count]
            start += count
        self.cu_q = [sum(new[:i]) for i in range(len(new) + 1)]
        self.cu_kv = [sum(total[:i]) for i in range(len(new) + 1)]
        self.new, self.total = new, total

    def __call__(self, window_left: int, override: str) -> torch.Tensor:
        def device(values: list[int]) -> torch.Tensor:
            return torch.tensor(values, dtype=torch.int32, device="cuda")

        return mha_extend_with_kvcache(
            self.q,
            device(self.cu_q),
            device(self.cu_kv),
            self.k,
            self.v,
            self.table,
            device(self.total),
            max_seqlen_q=max(self.new),
            max_seqlen_k=max(self.total),
            is_causal=True,
            window_left=window_left,
            cu_seqlens_q_cpu=self.cu_q,
            cache_seqlens_cpu=self.total,
            override=override,
        )


def _assert_close(output: torch.Tensor, reference: torch.Tensor) -> None:
    output, reference = output.float(), reference.float()
    assert (output - reference).norm() < 0.01 * reference.norm()


@pytest.mark.parametrize("window_left", [-1, 256])
@pytest.mark.parametrize(
    "new, total",
    [([1], [1]), ([300], [300]), ([64], [1000]), ([5, 130, 1], [70, 130, 640])],
)
def test_matches_triton(new: list[int], total: list[int], window_left: int) -> None:
    prefill = _Prefill(new, total, seed=0)
    _assert_close(
        prefill(window_left, KERNEL),
        prefill(window_left, "triton_mha_extend_with_kvcache"),
    )


def test_queued_forwards_keep_their_own_plans() -> None:
    """Later plans do not change launches the GPU has not reached yet."""
    prefills = [_Prefill([64], [500 + 70 * i], seed=i) for i in range(12)]
    references = [p(-1, "triton_mha_extend_with_kvcache") for p in prefills]
    prefills[0](-1, KERNEL)
    torch.cuda.synchronize()
    busy = torch.randn(8192, 8192, device="cuda")
    for _ in range(4):
        busy = torch.nn.functional.normalize(busy @ busy)
    outputs = [p(-1, KERNEL) for p in prefills]
    for output, reference in zip(outputs, references, strict=True):
        _assert_close(output, reference)

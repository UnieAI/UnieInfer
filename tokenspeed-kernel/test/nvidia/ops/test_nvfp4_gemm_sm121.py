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

"""NVFP4 products longer than one SM121 run against their exact values."""

from __future__ import annotations

import pytest
import torch
from tokenspeed_kernel.numerics.torch.quantization import dequantize_nvfp4_blocks
from tokenspeed_kernel.ops.gemm import mm, swizzle_blockscale_2d
from tokenspeed_kernel.ops.quantization.flashinfer import fp4_quantize
from tokenspeed_kernel.platform import current_platform

pytestmark = pytest.mark.skipif(
    not current_platform().is_sm121, reason="requires SM121"
)


@pytest.mark.parametrize("supply_out", [False, True])
@pytest.mark.parametrize("m", [1024, 1025, 2500])
def test_long_products_keep_every_row(m: int, supply_out: bool) -> None:
    torch.manual_seed(m)
    n, k = 512, 256
    # Rows of very different sizes: a block scale taken from another row shows.
    rows = (
        torch.randn(m, k, device="cuda")
        * torch.logspace(-1, 1, m, device="cuda")[
            torch.randperm(m, device="cuda"), None
        ]
    )
    activation = rows.bfloat16()
    weight = (torch.randn(n, k, device="cuda") * 0.05).bfloat16()
    a_scale, w_scale = (6 * 448 / t.abs().max().float() for t in (activation, weight))
    codes, scales = fp4_quantize(activation, a_scale)
    linear = fp4_quantize(activation, a_scale, is_sf_swizzled_layout=False)
    packed, w_scales = fp4_quantize(weight, w_scale, is_sf_swizzled_layout=False)

    def values(q: torch.Tensor, s: torch.Tensor, scale: torch.Tensor):
        return dequantize_nvfp4_blocks(q, s.view(torch.float8_e4m3fn)).float() / scale

    want = values(*linear, a_scale) @ values(packed, w_scales, w_scale).T
    out = torch.empty(m, n, device="cuda", dtype=torch.bfloat16) if supply_out else None
    got = mm(
        codes,
        packed.T,
        A_scales=scales,
        B_scales=swizzle_blockscale_2d(w_scales.view(torch.float8_e4m3fn)).T,
        alpha=(1 / (a_scale * w_scale)).reshape(1),
        out_dtype=torch.bfloat16,
        out=out,
        quant="nvfp4",
    )
    error = (got.float() - want).norm(dim=1) / want.norm(dim=1)
    assert got.shape == (m, n) and error.max() < 0.01, error.max()
    if supply_out:
        assert got.data_ptr() == out.data_ptr()

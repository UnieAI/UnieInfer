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

"""The fused SwiGLU and NVFP4 quantization writes what the two kernels write."""

import pytest
import torch
from tokenspeed_kernel.platform import current_platform

pytestmark = pytest.mark.skipif(
    not current_platform().is_blackwell_plus, reason="NVFP4 needs Blackwell"
)


@pytest.mark.parametrize("rows", [1, 16, 128, 1000, 2500])
def test_fused_swiglu_quant_matches_separate_kernels(rows: int) -> None:
    from tokenspeed_kernel.ops.activation.cuda import silu_and_mul_fuse_nvfp4_quant
    from tokenspeed_kernel.ops.activation.flashinfer import silu_and_mul
    from tokenspeed_kernel.ops.quantization.flashinfer import fp4_quantize

    width = 1024
    torch.manual_seed(rows)
    gate_up = torch.randn(rows, 2 * width, device="cuda", dtype=torch.bfloat16) * 2
    scale = torch.tensor([6 * 448 / 8.0], device="cuda")

    codes, scales = silu_and_mul_fuse_nvfp4_quant(gate_up, scale)
    expected_codes, expected_scales = fp4_quantize(silu_and_mul(gate_up), scale)

    assert torch.equal(codes, expected_codes)

    # Scales are swizzled in blocks of 128 rows by 4 columns, where row ``r``
    # is at ``(r % 32) * 4 + r // 32``. Rows that pad the last block are unused.
    def by_row(swizzled: torch.Tensor) -> torch.Tensor:
        blocks = swizzled.view(torch.uint8).reshape(-1, width // 64, 32, 4, 4)
        return blocks.permute(0, 3, 2, 1, 4).reshape(-1, width // 16)[:rows]

    assert torch.equal(by_row(scales), by_row(expected_scales))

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

"""Checkpoints whose every quantized projection is NVFP4 under BF16 activations."""

from __future__ import annotations

from types import MappingProxyType

import pytest
import torch
from tokenspeed_kernel.ops.gemm import has_flashinfer_cute_dsl_nvfp4_a16

from tokenspeed.runtime.layers.dense import UnquantizedLinearMethod
from tokenspeed.runtime.layers.linear import MergedColumnParallelLinear
from tokenspeed.runtime.layers.quantization import QUANTIZATION_METHODS
from tokenspeed.runtime.layers.quantization.nvfp4 import (
    Nvfp4Config,
    Nvfp4W4A16Config,
)

# The quantization_config of a released DFlash2 draft.
DRAFT = MappingProxyType(
    {
        "quant_method": "modelopt",
        "quant_algo": "W4A16_NVFP4",
        "group_size": 16,
        "kv_cache_quant_algo": None,
        "exclude_modules": ["candidate_selector*", "*mlp_conv*"],
    }
)

requires_kernel = pytest.mark.skipif(
    not has_flashinfer_cute_dsl_nvfp4_a16(),
    reason="requires the BF16 x NVFP4 GEMM",
)


def detected(config: dict) -> str | None:
    """The method the first claiming config names, as ModelConfig resolves it."""
    names = (
        method.override_quantization_method(config, None)
        for method in QUANTIZATION_METHODS.values()
    )
    return next((name for name in names if name), None)


@pytest.mark.parametrize("nested", [False, True])
@pytest.mark.parametrize(
    ("algo", "config_cls"),
    [("NVFP4", Nvfp4Config), ("W4A16_NVFP4", Nvfp4W4A16Config)],
)
def test_checkpoint_selects_the_config_of_its_activations(algo, config_cls, nested):
    config = {**DRAFT, "quant_algo": algo}
    config = {"quantization": config} if nested else config
    name = detected(config)
    assert QUANTIZATION_METHODS[name] is config_cls
    parsed = QUANTIZATION_METHODS[name].from_config(config)
    assert parsed.exclude_modules == DRAFT["exclude_modules"]


def test_configs_refuse_each_others_checkpoints():
    with pytest.raises(ValueError, match="only supports NVFP4, got W4A16_NVFP4"):
        Nvfp4Config.from_config(dict(DRAFT))
    with pytest.raises(ValueError, match="only supports W4A16_NVFP4, got NVFP4"):
        Nvfp4W4A16Config.from_config({**DRAFT, "quant_algo": "NVFP4"})


def test_excluded_projection_stays_unquantized():
    layer = MergedColumnParallelLinear(
        32,
        [16, 16],
        bias=False,
        quant_config=Nvfp4W4A16Config.from_config(dict(DRAFT)),
        prefix="layers.0.mlp_conv.kernel_projection",
    )
    assert isinstance(layer.quant_method, UnquantizedLinearMethod)


@requires_kernel
def test_fused_projections_must_share_their_tensor_scale():
    with torch.device("cuda"):
        layer = MergedColumnParallelLinear(
            64,
            [64, 64],
            bias=False,
            quant_config=Nvfp4W4A16Config.from_config(dict(DRAFT)),
            prefix="layers.0.mlp.gate_up_proj",
        )
    layer.weight.data.zero_()
    layer.weight_scale.data.fill_(1.0)
    layer.weight_scale_2.data.copy_(torch.tensor([0.5, 0.25]))
    with pytest.raises(ValueError, match="must share weight_scale_2"):
        layer.quant_method.process_weights_after_loading(layer)

"""
2026.12.16
2026.12.19
5.27.1
0.23.1
__UNSLOTH_VERSIONING__
"""

# Unsloth auto generated code
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.
#
# This program is free software: you can redistribute it and/or modify
# it under the terms of the GNU Lesser General Public License as published by
# the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version.
#
# This program is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
# GNU General Public License for more details.
#
# You should have received a copy of the GNU Lesser General Public License
# along with this program.  If not, see <https://www.gnu.org/licenses/>.


try:
    from peft.tuners.lora.layer import VARIANT_KWARG_KEYS
except ImportError:
    VARIANT_KWARG_KEYS = ['alora_offsets']
torch_compile_options = {'epilogue_fusion': True, 'max_autotune': False, 'shape_padding': True, 'trace.enabled': False, 'triton.cudagraphs': False, 'debug': False, 'dce': True, 'memory_planning': True, 'coordinate_descent_tuning': False, 'trace.graph_diagram': False, 'compile_threads': 24, 'disable_progress': True, 'verbose_progress': False, 'triton.multi_kernel': 0, 'triton.use_block_ptr': False, 'triton.enable_persistent_tma_matmul': True, 'triton.autotune_at_compile_time': False, 'triton.cooperative_reductions': False, 'combo_kernels': True, 'benchmark_combo_kernel': False, 'combo_kernel_foreach_dynamic_shapes': True, 'triton.mix_order_reduction': False}

from unsloth_zoo.temporary_patches.misc import _lora_integer_input as _unsloth_lora_integer_input
from torch import Tensor
import torch
import torch.nn as nn
from torch.nn import functional as F
from unsloth_zoo.temporary_patches.common import torch_compile
from typing import Any, List, Optional, Tuple, Union, Dict, Set, Callable
from peft.tuners.lora.bnb import (Linear4bit, VARIANT_KWARG_KEYS, torch)


torch_addmm = torch.addmm
torch_add   = torch.add
torch_is_compiling = torch.compiler.is_compiling
# torch 2.8 / 2.9 inductor miscompiles addmm(alpha = scaling, beta = 1) traced inside a
# compiled block (e.g. the VLM decoder MLP), forward and backward; fixed in 2.10 (unsloth#3271).
torch_lora_no_compiled_addmm = tuple(int(v) for v in torch.__version__.split(".")[:2]) < (2, 10)
# ROCm gfx12: the A / B weight gradients contract over tokens; pad that GEMM's K tail (rocm_gemm_ktail.py).
# Empty (and so never taken, with no guard on x) everywhere else.
from unsloth_zoo.rocm_gemm_ktail import (
    KTAIL_DEVICES as torch_lora_ktail_devices,
    KTAIL_FORCE as torch_lora_ktail_force,
    ktail_pad as torch_lora_ktail_pad,
    lora_ktail_forward as torch_lora_ktail_forward,
)
# @torch.compile(fullgraph = False, dynamic = True, options = torch_compile_options)
def lora_forward(result, lora_A, lora_B, dropout, x, scaling):
    # Use result.dtype (bfloat16 from base layer) since x may have been cast to float32
    # by _cast_input_dtype when autocast is disabled
    target_dtype = result.dtype
    if (torch_lora_ktail_devices or torch_lora_ktail_force) and torch_lora_ktail_pad(x):
        no_addmm = torch_lora_no_compiled_addmm and torch_is_compiling()
        output = torch_lora_ktail_forward(
            result,
            dropout(x).to(target_dtype),
            lora_A.weight.to(target_dtype),
            lora_B.weight.to(target_dtype),
            scaling,
            no_addmm,
        )
        bias = lora_B.bias
        if bias is not None:
            bias = bias.to(target_dtype)
            output = output + scaling * bias if no_addmm else torch_add(output, bias, alpha = scaling)
        return output
    xA = dropout(x).to(target_dtype) @ lora_A.weight.to(target_dtype).t()
    if torch_lora_no_compiled_addmm and torch_is_compiling():
        output = result + scaling * (xA @ lora_B.weight.to(target_dtype).t())
        bias = lora_B.bias
        if bias is not None:
            output = output + scaling * bias.to(target_dtype)
        return output
    # output = result + scaling * xA @ lora_B.weight.t()
    shape = result.shape
    output = torch_addmm(
        result.view(-1, shape[-1]),
        xA.view(-1, xA.shape[-1]),
        lora_B.weight.to(target_dtype).t(),
        alpha = scaling,
        beta = 1,
    ).view(shape)

    bias = lora_B.bias
    if bias is not None:
        output = torch_add(
            output,
            bias.to(target_dtype),
            alpha = scaling,
        )
    return output
pass

import sys
import os as torch_os
import types as torch_types
torch_bfloat16 = torch.bfloat16
torch_float32 = torch.float32
torch_nn_Linear = torch.nn.Linear
torch_lora_first = torch_os.environ.get("UNSLOTH_LORA_FIRST_PEFT", "1") != "0"
# Packed layers of a split model or with several adapters: for fewer rows (batch x tokens) this order was up to 0.8% slower
# (1 x 512 tokens, RTX 3060). Compiled layers have no limit: it would add a guard on the shape.
torch_lora_first_min_rows = 768

def lora_first_wanted():
    # GRPO with vLLM turns this off for its steps: vLLM rounds the base product before it adds the LoRA term.
    utils = sys.modules.get("unsloth.kernels.utils")
    return torch_lora_first and (utils is None or getattr(utils, "LORA_FUSED_PASSES", True))

def lora_input_already_there(module, x):
    # A model split over several cards has accelerate's hook on every layer. It moves the input to the layer's card.
    state = module.__dict__
    hook, forward = state["_hf_hook"], state.get("forward")
    if not (
        # Not the plain name: create_new_function would import the peft module's over the generated module's own.
        type(hook).__qualname__ == "AlignDevicesHook"
        and type(hook).__module__ == "accelerate.hooks"
        and not (hook.offload or hook.no_grad)
        and hook.execution_device in (x.device, str(x.device), x.device.index)
    ):
        return False
    inside = getattr(getattr(forward, "func", None), "__module__", None) == "accelerate.hooks"
    if inside:
        if "_old_forward" not in state:
            return False
        forward = module._old_forward
    if not isinstance(forward, torch_types.MethodType):
        return False
    if "_unsloth_lora_add" in state and str(forward.__func__.__module__).startswith("unsloth."):
        return True  # an int8 or FP8 base: Unsloth binds its own forward, inside or in place of accelerate's
    # Dynamo of torch 2.10 and 2.11 finds __func__ only this way, not with getattr or in __dict__.
    return inside and module._old_forward.__func__ is type(module).forward

def lora_plain_module(module, x):
    # Nothing replaced the module's forward or hooked it. An int8 base sets both forward and _unsloth_lora_add.
    state = module.__dict__
    if state["_forward_hooks"] or state["_forward_pre_hooks"] or state["_backward_hooks"] or state["_backward_pre_hooks"]:
        return False
    if "_hf_hook" in state:
        return lora_input_already_there(module, x)
    return "forward" not in state or "_unsloth_lora_add" in state

def lora_first_decode(x, base):
    # One token of generation, on the terms of Core's own decode (UNSLOTH_DECODE_LORA_FIRST).
    utils = sys.modules.get("unsloth.kernels.utils")
    packed = getattr(type(base), "_unsloth_gguf_packed_linear", False)
    if (
        (packed or (type(base) is torch_nn_Linear and not hasattr(base, "_unsloth_lora_add")))
        and not torch.is_grad_enabled()
        and getattr(utils, "_DECODE_LORA_FIRST", False)
        and hasattr(utils, "_add_product")
    ):
        return utils
    return None

def lora_first_forward(self, x, args, kwargs):
    # base_layer(x) + LoRA with one rounding: the LoRA term is written first and the base GEMM adds itself onto it.
    # The other order rounds the base output to bfloat16 first, so a LoRA term under half a step of it is lost.
    # Same GEMMs and one output buffer less. None: base_layer(x), then lora_forward.
    compiling = torch_is_compiling()
    if compiling and torch_lora_no_compiled_addmm:
        return None  # before any look at a hook: torch 2.6 breaks the graph there
    adapters = [adapter for adapter in self.active_adapters if adapter in self.lora_A.keys()]
    base = self.base_layer
    if args or kwargs or not adapters or x.dim() < 2 or not lora_first_wanted() or not lora_plain_module(base, x):
        return None
    for adapter in adapters:
        lora_A = self.lora_A[adapter]
        if (
            adapter in getattr(self, "lora_variant", {})
            or type(lora_A) is not torch_nn_Linear
            or type(self.lora_B[adapter]) is not torch_nn_Linear
            or lora_A.weight.device != x.device
        ):
            return None
    ktail = (torch_lora_ktail_devices or torch_lora_ktail_force) and torch_lora_ktail_pad(x)
    decode = None
    if not (self.training or x.shape[-2] > 1):
        ktail, decode = False, lora_first_decode(x, base)
        if decode is None:
            return None
    if ktail and len(adapters) > 1:
        return None
    autocast = torch.is_autocast_enabled(x.device.type)
    dtype = torch.get_autocast_dtype(x.device.type) if autocast else x.dtype
    if dtype is not torch_bfloat16:
        return None
    # 4-bit and int8 bases carry this method, set by Unsloth. Asked first: on a packed layer `weight` unpacks it all.
    add = getattr(base, "_unsloth_lora_add", None)
    if add is None and type(base) is not torch_nn_Linear:
        return None
    if (
        add is not None
        and not compiling
        and (len(self.active_adapters) > 1 or "_hf_hook" in base.__dict__)
        and x.numel() < torch_lora_first_min_rows * x.shape[-1]
    ):
        return None
    x2 = x.reshape(-1, x.shape[-1])
    # A compiled 4-bit layer of a model loaded in float32 multiplies in float32 and returns x's dtype.
    if not (
        compiling
        and x.dtype is torch_float32
        and type(base).__qualname__ == "Linear4bit"
        and base.compute_dtype is torch_float32
        and "_unsloth_lora_add" not in base.__dict__
    ):
        x2 = x2.to(dtype)
    if add is not None:
        add = add(x2)
        if add is None:
            return None
    else:
        W = base.weight
        if (
            W.requires_grad
            or W.device != x.device
            # Autocast rounds the product of a float32 weight too.
            or not (W.dtype is torch_bfloat16 or (autocast and W.dtype is torch_float32))
            or W.dim() != 2
            or type(W) is not torch.nn.Parameter
            or type(W.data) is not torch.Tensor
        ):
            return None
        W = W.to(dtype)
    delta = base.bias
    for adapter in adapters:
        lora_bias = self.lora_B[adapter].bias
        if lora_bias is not None:
            lora_bias = self.scaling[adapter] * lora_bias.to(dtype)
            delta = lora_bias if delta is None else delta.to(dtype) + lora_bias
    if delta is not None:
        delta = delta.to(dtype)
    # The scale goes into the next product, as in Core's decode: the LoRA needs no buffer filled with zeros.
    scale_later = decode is not None and add is None and delta is None and not compiling
    scale = 1
    # Several adapters on a packed layer: one product for all, or each more pass over the output costs 0.5% of a step (1 x 512).
    joined = [] if add is not None and len(adapters) > 1 else None
    for adapter in adapters:
        A, B, scaling = self.lora_A[adapter].weight, self.lora_B[adapter].weight, self.scaling[adapter]
        if decode is not None and not compiling:
            A, B = decode._fast_lora_weights(A, B, dtype)  # cast once per update, not once per token
        dropped = self.lora_dropout[adapter](x).to(dtype)
        if ktail:
            # Radeon gfx12: the same order, with the padded weight gradients of lora_forward.
            delta = torch_lora_ktail_forward(delta, dropped, A.to(dtype), B.to(dtype), scaling)
            break
        xA = dropped @ A.to(dtype).t()
        xA = xA.reshape(-1, xA.shape[-1])
        Bt = B.to(dtype).t()
        if joined is not None:
            joined.append((xA, Bt, scaling))
        elif scale_later:
            if delta is None:
                delta, scale = xA @ Bt, scaling
            else:
                delta, scale = delta.addmm_(xA, Bt, beta = scale, alpha = scaling), 1
        elif delta is None:
            delta = torch_addmm(xA.new_zeros(1), xA, Bt, alpha = scaling, beta = 0)
        else:
            delta = torch_addmm(delta, xA, Bt, alpha = scaling)
    if joined:
        same = all(part[2] == scaling for part in joined)
        xA = torch.cat([part[0] for part in joined], dim = 1)
        Bt = torch.cat([part[1] if same else part[1] * part[2] for part in joined], dim = 0)
        alpha, beta = scaling if same else 1, 0 if delta is None else 1
        delta = torch_addmm(xA.new_zeros(1) if delta is None else delta, xA, Bt, alpha = alpha, beta = beta)
    if add is not None:
        output = add(delta)
    elif scale_later:
        if len(adapters) == 1 and x2.shape[0] < 8:
            output = decode._add_product(delta.addmm_, x2, W.t(), scale)
        else:
            # Core's product costs 8% more time per token from 8 rows on (RTX 3090) and keeps no more of the LoRA there.
            output = delta.addmm_(x2, W.t(), beta = scale)
    else:
        output = torch_addmm(delta, x2, W.t()) if compiling else delta.addmm_(x2, W.t())
    return output.view(*x.shape[:-1], output.shape[-1])
pass

def unsloth_forward(self, x: torch.Tensor, *args, **kwargs) -> torch.Tensor:
    if not x.is_floating_point(): x = _unsloth_lora_integer_input(self, x)
    adapter_names = kwargs.pop("adapter_names", None)
    variant_kwargs = {k: kwargs.pop(k, None) for k in VARIANT_KWARG_KEYS}  # don't pass these to base_layer

    if self.disable_adapters:
        if self.merged:
            self.unmerge()
        if not torch.is_autocast_enabled() and getattr(type(self.base_layer), '_unsloth_mxfp4_packed_linear', False):
            if getattr(self.base_layer, 'compute_dtype', None) in (torch.float16, torch.bfloat16, torch.float32) and x.dtype != self.base_layer.compute_dtype:
                x = x.to(self.base_layer.compute_dtype)
        elif not torch.is_autocast_enabled() and hasattr(self.base_layer, 'weight') and self.base_layer.weight is not None and not hasattr(self.base_layer.weight, 'quant_state') and self.base_layer.weight.is_floating_point() and self.base_layer.weight.element_size() > 1 and x.dtype != self.base_layer.weight.dtype:
            x = x.to(self.base_layer.weight.dtype)
        result = self.base_layer(x, *args, **kwargs)
    elif adapter_names is not None:
        result = self._mixed_batch_forward(x, *args, adapter_names=adapter_names, **variant_kwargs, **kwargs)
    elif self.merged:
        if not torch.is_autocast_enabled() and getattr(type(self.base_layer), '_unsloth_mxfp4_packed_linear', False):
            if getattr(self.base_layer, 'compute_dtype', None) in (torch.float16, torch.bfloat16, torch.float32) and x.dtype != self.base_layer.compute_dtype:
                x = x.to(self.base_layer.compute_dtype)
        elif not torch.is_autocast_enabled() and hasattr(self.base_layer, 'weight') and self.base_layer.weight is not None and not hasattr(self.base_layer.weight, 'quant_state') and self.base_layer.weight.is_floating_point() and self.base_layer.weight.element_size() > 1 and x.dtype != self.base_layer.weight.dtype:
            x = x.to(self.base_layer.weight.dtype)
        result = self.base_layer(x, *args, **kwargs)
    else:
        _unsloth_first = lora_first_forward(self, x, args, kwargs)
        if _unsloth_first is not None:
            return _unsloth_first
        if not torch.is_autocast_enabled() and getattr(type(self.base_layer), '_unsloth_mxfp4_packed_linear', False):
            if getattr(self.base_layer, 'compute_dtype', None) in (torch.float16, torch.bfloat16, torch.float32) and x.dtype != self.base_layer.compute_dtype:
                x = x.to(self.base_layer.compute_dtype)
        elif not torch.is_autocast_enabled() and hasattr(self.base_layer, 'weight') and self.base_layer.weight is not None and not hasattr(self.base_layer.weight, 'quant_state') and self.base_layer.weight.is_floating_point() and self.base_layer.weight.element_size() > 1 and x.dtype != self.base_layer.weight.dtype:
            x = x.to(self.base_layer.weight.dtype)
        result = self.base_layer(x, *args, **kwargs)
        # As per Tim Dettmers, for 4bit, we need to defensively clone here.
        # The reason is that in some cases, an error can occur that backprop
        # does not work on a manipulated view. This issue may be solved with
        # newer PyTorch versions but this would need extensive testing to be
        # sure.
        

        for active_adapter in self.active_adapters:
            if active_adapter not in self.lora_A.keys():
                continue
            lora_A = self.lora_A[active_adapter]
            lora_B = self.lora_B[active_adapter]
            dropout = self.lora_dropout[active_adapter]
            scaling = self.scaling[active_adapter]

            requires_conversion = not torch.is_autocast_enabled()
            if requires_conversion:
                expected_dtype = result.dtype
                x = self._cast_input_dtype(x, lora_A.weight.dtype)

            if active_adapter not in self.lora_variant:  # vanilla LoRA
                result = lora_forward(result, lora_A, lora_B, dropout, x, scaling).to(result.dtype); continue
                if requires_conversion:
                    output = output.to(expected_dtype)
                result = result + output
            else:
                result = self.lora_variant[active_adapter].forward(
                    self,
                    active_adapter=active_adapter,
                    x=x,
                    result=result,
                    **variant_kwargs,
                    **kwargs,
                )
                if requires_conversion:
                    result = result.to(expected_dtype)

    return result

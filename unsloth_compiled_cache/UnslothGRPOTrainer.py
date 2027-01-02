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

from torch import Tensor
import torch
import torch.nn as nn
from torch.nn import functional as F
from unsloth_zoo.temporary_patches.utils import torch_compile_with_fallback
from unsloth_zoo.temporary_patches.common import torch_compile
from unsloth_zoo.temporary_patches.common import _maybe_compile
import functools
import transformers
from typing import Any, List, Optional, Tuple, Union, Dict, Set, Callable
from trl.trainer.grpo_trainer import (Any, AutoConfig, AutoModelForSequenceClassification, AutoProcessor, AutoTokenizer, DataLoader, Dataset, FSDP, GRPOConfig, GRPOTrainer, GenerationConfig, IterableDataset, Optional, Path, PeftConfig, PreTrainedModel, PreTrainedTokenizerBase, ProcessorMixin, RepeatSampler, RewardFunc, Sampler, SyncRefModelCallback, Trainer, TrainerCallback, Union, VLLMClient, _ForwardRedirection, apply_chat_template, broadcast_object_list, copy, datasets, defaultdict, deque, disable_dropout_in_model, gather, gather_object, generate_model_card, get_comet_experiment_url, identity, inspect, is_conversational, is_datasets_available, is_flash_attn_2_available, is_liger_kernel_available, is_peft_model, is_rich_available, is_vllm_available, is_wandb_available, logger, logging, maybe_apply_chat_template, nanmax, nanmin, nanstd, nn, nullcontext, os, pad, partial, prepare_deepspeed, prepare_fsdp, prepare_multimodal_messages, prepare_peft_model, print_prompt_completions_sample, profiling_context, profiling_decorator, re, seed_worker, selective_log_softmax, set_seed, shuffle_sequence_dict, split_pixel_values_by_grid, split_tensor_dict, textwrap, torch, transformers, truncate_with_protected_tokens, unsplit_pixel_values_by_grid, unwrap_model_for_generation, AutoConfig, AutoModelForSequenceClassification, AutoProcessor, AutoTokenizer, Dataset, FSDP, GRPOConfig, GRPOTrainer, GenerationConfig, IterableDataset, Optional, PeftConfig, PreTrainedModel, PreTrainedTokenizerBase, ProcessorMixin, RewardFunc, SyncRefModelCallback, Trainer, TrainerCallback, Union, VLLMClient, copy, datasets, defaultdict, deque, disable_dropout_in_model, identity, inspect, is_liger_kernel_available, is_peft_model, is_vllm_available, logger, nn, os, pad, prepare_deepspeed, prepare_fsdp, re, set_seed, torch, transformers, apply_chat_template, gather, is_conversational, logger, nn, os, pad, profiling_context, profiling_decorator, re, torch, Any, FSDP, Union, apply_chat_template, broadcast_object_list, copy, gather, gather_object, is_conversational, is_flash_attn_2_available, logging, maybe_apply_chat_template, nanmax, nanmin, nanstd, nullcontext, os, pad, prepare_multimodal_messages, profiling_context, re, torch, transformers, truncate_with_protected_tokens, unwrap_model_for_generation, FSDP, copy, gather, inspect, nn, os, pad, partial, re, selective_log_softmax, torch, transformers, Dataset, Optional, RepeatSampler, Sampler, os, re, FSDP, gather, is_peft_model, nn, nullcontext, os, profiling_decorator, re, Any, Union, profiling_decorator, re, shuffle_sequence_dict, split_pixel_values_by_grid, split_tensor_dict, torch, unsplit_pixel_values_by_grid, PreTrainedModel, Trainer, gather, logger, os, re, torch, transformers, GRPOTrainer, Trainer, gather, inspect, nanmax, nanmin, os, pad, re, torch, DataLoader, Dataset, IterableDataset, Trainer, datasets, is_datasets_available, partial, re, seed_worker, torch)


import os
import math
import logging
from typing import *
from dataclasses import dataclass, field
from packaging.version import Version
import torch
import numpy as np
from contextlib import nullcontext
from torch.nn import functional as F
import inspect
from transformers import DataCollatorForSeq2Seq, DataCollatorForLanguageModeling as TransformersDataCollatorForLanguageModeling
from transformers.training_args import ParallelMode
from unsloth._optimizer_groups import _KW_ONLY
from unsloth_zoo.device_type import DEVICE_TYPE, DEVICE_TYPE_TORCH, device_synchronize

# Wrap trainer with padding to right and enable training mode
import functools
from types import MethodType
try:
    from unsloth_zoo.gradient_checkpointing import reset_unsloth_gradient_checkpointing_buffers
except:
    def reset_unsloth_gradient_checkpointing_buffers(): pass
# Canonical reset lives in unsloth.models._utils so the SFT auto-packing wrapper and the plain
# Trainer loop can import the same helper; fall back to a no-op only if it can't be imported.
try:
    from unsloth.models._utils import _unsloth_reset_stray_compile_cache
except Exception:
    def _unsloth_reset_stray_compile_cache(self): pass
try:
    from unsloth.models._utils import _inside_training_step
except Exception:
    def _inside_training_step(): return False
try:
    from unsloth.models._utils import _unsloth_dataset_column_names
except Exception:
    def _unsloth_dataset_column_names(dataset): return dataset.column_names
try:
    from unsloth.models._utils import _unsloth_tp_skip_ref_adapter
except Exception:
    def _unsloth_tp_skip_ref_adapter(model, trainer = None): return False
# Drops/renames config arguments the installed TRL no longer accepts, so a
# script pinned to an older TRL keeps working after an upgrade. Falls back to
# the historical raw passthrough so this can never break trainer construction.
try:
    from unsloth.models.rl_config_compat import filter_config_init_kwargs as _unsloth_filter_config_init_kwargs
    # A cache file generated here can be imported by an older Unsloth whose filter
    # predates `mirrored_from`, so drop the argument rather than raise TypeError.
    if "mirrored_from" not in inspect.signature(_unsloth_filter_config_init_kwargs).parameters:
        _unsloth_filter_config_init_kwargs_old = _unsloth_filter_config_init_kwargs
        def _unsloth_filter_config_init_kwargs(config_class, kwargs, **kw):
            return _unsloth_filter_config_init_kwargs_old(config_class, kwargs)
except Exception:
    def _unsloth_filter_config_init_kwargs(config_class, kwargs, **kw): return kwargs
def prepare_for_training_mode(f):
    @functools.wraps(f)
    def wrapper(self, *args, **kwargs):
        # Drop any torch.compile graph cache poisoned by a stray pre-train forward.
        try:
            _unsloth_reset_stray_compile_cache(self)
        except Exception as e:
            if type(e).__name__ == "UnsupportedBf16PlacementError":
                raise
        # Finish the previous W&B run if this is a subsequent train() call.
        # We do this at the START of train() (not the end) so that
        # evaluate() / log() still work after train() completes.
        # HF's WandbCallback.setup() will call wandb.init() for the new run.
        # See: https://github.com/unslothai/unsloth/issues/3954
        if getattr(self, '_unsloth_training_completed', False):
            try:
                import wandb
                if wandb.run is not None:
                    wandb.finish()
                    # Reset HF's WandbCallback so it calls wandb.init() for the new run
                    for cb in self.callback_handler.callbacks:
                        if type(cb).__name__ == 'WandbCallback':
                            cb._initialized = False
                            break
            except:
                pass
        # Enable training mode
        _was_training = None
        # Restore the GC mode the model was configured with at setup; fall back to
        # the training args only when it wasn't recorded (issue #4735). Use hasattr,
        # not a None sentinel, so a deliberately-recorded None is restored verbatim.
        _model = getattr(self, 'model', None)
        if hasattr(_model, '_unsloth_gradient_checkpointing'):
            use_gc = _model._unsloth_gradient_checkpointing
        else:
            use_gc = getattr(self.args, 'gradient_checkpointing', True)
        # Restored after a callback's for_inference(): the config's own True outranks the model's False.
        self._unsloth_run_checkpointing = getattr(self.args, 'gradient_checkpointing', False) if use_gc is False else use_gc
        if hasattr(self, 'model') and hasattr(self.model, "training"):
            _was_training = self.model.training
        if hasattr(self, 'model') and hasattr(self.model, "for_training"):
            self.model.for_training(use_gradient_checkpointing=use_gc)
        try:
            from unsloth.models.media_towers import keep_media_towers_in_ram_for_training
            keep_media_towers_in_ram_for_training(self)
        except Exception as e:
            print("Unsloth: The vision / audio weights stay on the GPU (" + type(e).__name__ + ": " + str(e)[:200] + ")")
        try:
            output = f(self, *args, **kwargs)
        except BaseException:
            # A second Ctrl-C starts the reset again. Several processes: it would wait for a rank that may be gone.
            alone = int(os.environ.get("WORLD_SIZE", "1") or 1) == 1
            for _ in range(3 if alone and not _inside_training_step() else 0):
                try:
                    reset_unsloth_gradient_checkpointing_buffers()
                    break
                except KeyboardInterrupt:
                    pass
                except Exception:
                    break
            raise
        # Restore previous mode when possible
        if hasattr(self, 'model') and hasattr(self.model, "for_inference"):
            if _was_training is False and getattr(self, '_unsloth_tensor_parallel', False):
                # Tensor / pipeline parallel: for_inference gathers a whole replica (refused for some layouts);
                # restoring the mode needs only eval, and generate gathers when it is asked for.
                self.model.eval()
            else:
                try:
                    if _was_training is False:
                        self.model.for_inference()
                    elif _was_training is True and hasattr(self.model, "for_training"):
                        self.model.for_training(use_gradient_checkpointing=use_gc)
                except Exception as e:
                    # Training is complete: a mode switch must not cost the caller its result. Several ranks still
                    # raise, since one of them carrying on alone would hang the others.
                    if int(os.environ.get("WORLD_SIZE", "1") or 1) > 1:
                        raise
                    # No braces: this source goes through str.format.
                    print(
                        "Unsloth: Training is complete, but switching the model back to its previous mode failed ("
                        + type(e).__name__ + ": " + str(e)[:300]
                        + "). Save the adapter with model.save_pretrained first."
                    )
        # Reset gradient checkpointing buffers to free memory while staying ready for next run
        try:
            reset_unsloth_gradient_checkpointing_buffers()
        except:
            pass
        # Mark that training completed so the next train() call can
        # finish this W&B run before starting a new one
        self._unsloth_training_completed = True
        return output
    return wrapper
pass

def _unsloth_train_to_wrap(self):
    # The train() prepare_for_training_mode wraps. An instance-level train is kept: the context parallel
    # wrapper (bound with MethodType) or a closure an __init__ hook set over it (optimizers/auto_fit.py),
    # which still calls the context parallel one. Falling back to the class method would drop both.
    train = self.__dict__.get('train')
    if train is None:
        return self.__class__.train
    if getattr(train, '__self__', None) is self and hasattr(train, '__func__'):
        return train.__func__
    @functools.wraps(train)
    def instance_train(self, *args, **kwargs):
        return train(*args, **kwargs)
    return instance_train
pass

torch_compile_options = {
            "epilogue_fusion"   : True,
            "max_autotune"      : False,
            "shape_padding"     : True,
            "trace.enabled"     : False,
            "triton.cudagraphs" : False,
        }

@_maybe_compile(dynamic = True, fullgraph = True, options = torch_compile_options,)
def chunked_hidden_states_selective_log_softmax(
    hidden_states: torch.Tensor,
    lm_head: torch.Tensor,
    index: torch.Tensor,
    chunks: int = 4,
    logit_scale_multiply: float = 0.0,
    logit_scale_divide: float = 0.0,
    logit_softcapping: float = 0.0,
    temperature: float = 1.0,
    # Read the env in the default, not the body: Dynamo cannot trace os.environ on torch 2.4.
    max_rows_per_chunk: int = (
        int(os.environ.get("UNSLOTH_GRPO_MAX_ROWS_PER_CHUNK", "0").strip())
        if os.environ.get("UNSLOTH_GRPO_MAX_ROWS_PER_CHUNK", "0").strip().isdigit()
        else 0
    ),
    lm_head_bias: Optional[torch.Tensor] = None,
    support_top_k: int = 0,
    support_top_p: float = 1.0,
    support_min_p: float = 0.0,
    support_triton_sampler: bool = False,
    support_excluded_ids: Optional[torch.Tensor] = None,
    # Env read in the default for Dynamo; pairs with the head_dtype=float32 that load_vllm requests.
    fp32_lm_head: bool = (
        os.environ.get("UNSLOTH_VLLM_FP32_LM_HEAD", "0").strip().lower() in ("1", "true", "on", "yes")
    ),
    # When the flag is unset, a non-ROCm CUDA head may use fp32 to match vLLM's default fp32 rollout head.
    fp32_lm_head_cuda: bool = (
        os.environ.get("UNSLOTH_VLLM_FP32_LM_HEAD", "").strip() == ""
        # Inline import: this source is also copied into the compiled trainer.
        and not __import__("unsloth_zoo.rocm_build", fromlist = ["is_rocm_torch"]).is_rocm_torch(torch)
        and torch.cuda.is_available()
        and os.environ.get("UNSLOTH_LOGPROB_FP32_LOGITS", "1") == "1"
        and hasattr(torch.ops.aten.mm, "dtype")
    ),
    # Older Unsloth scores old / ref here and the policy with the fused kernel: one scorer keeps ratio at 1.
    fused_linear: bool = (
        os.environ.get("UNSLOTH_FUSED_LINEAR", "1") != "0"
        and os.environ.get("UNSLOTH_GRPO_CHUNKED_LOGPROBS", "1") != "0"
    ),
) -> torch.Tensor:
    # All Unsloth Zoo code licensed under AGPL3
    from unsloth_zoo.fused_losses import chunked_logprob as _chunked_logprob
    fp32_lm_head = fp32_lm_head or (fp32_lm_head_cuda and _chunked_logprob.fp32_lm_head_auto_ok(lm_head))
    # The fused kernel's logits are already float32-out where fused_fp32_logits_ok holds.
    if (fused_linear and _chunked_logprob._FUSED_LINEAR
            and (not fp32_lm_head or _chunked_logprob.fused_fp32_logits_ok(lm_head))
            and support_top_k == 0 and support_top_p == 1.0 and support_min_p == 0.0
            and support_excluded_ids is None):
        return _chunked_logprob.unsloth_chunked_logprobs(
            hidden_states, lm_head, index,
            temperature = temperature,
            logit_scale_multiply = logit_scale_multiply,
            logit_scale_divide = logit_scale_divide,
            logit_softcapping = logit_softcapping,
            lm_head_bias = lm_head_bias,
            max_rows_per_chunk = max_rows_per_chunk if max_rows_per_chunk > 0 else None,
        ).reshape((hidden_states.shape[0], hidden_states.shape[1]))
    # No torch._check for width: it reports only "Expected cond to be True"; the matmul prints both operands.
    flat_hidden_states = hidden_states.reshape(-1, hidden_states.shape[-1])
    flat_index = index.reshape(-1)

    # Caps the rows x vocab logits held per chunk; the concatenated result is unchanged.
    if max_rows_per_chunk > 0:
        n_rows = flat_hidden_states.shape[0]
        chunks = max(chunks, -(-n_rows // max_rows_per_chunk))
        chunks = min(chunks, max(n_rows, 1))

    # One-row chunks with a trainable head can crash or give NaN head gradients in Inductor (torch 2.13).
    lm_head_grad = torch.is_grad_enabled() and lm_head.requires_grad
    if lm_head_grad and flat_hidden_states.shape[0] < 2 * chunks:
        chunks = max(flat_hidden_states.shape[0] // 2, 1)

    n_rows = flat_hidden_states.shape[0]
    chunks = max(1, min(chunks, n_rows))
    bounds = [(i * n_rows) // chunks for i in range(chunks + 1)]
    chunked_hidden_states = [flat_hidden_states[a:b] for a, b in zip(bounds[:-1], bounds[1:])]
    chunked_index = [flat_index[a:b] for a, b in zip(bounds[:-1], bounds[1:])]

    # A 16-bit CUDA head projects to float32 without a copy; else cast once so all chunks share one fp32 head.
    fp32_out = fp32_lm_head and _chunked_logprob.fp32_out_linear_ok(lm_head)
    if fp32_lm_head and not fp32_out:
        lm_head = lm_head.to(torch.float32)
        if lm_head_bias is not None:
            lm_head_bias = lm_head_bias.to(torch.float32)

    all_per_token_logps = []

    for chunk_hidden_states, chunk_index in zip(chunked_hidden_states, chunked_index):
        # accelerate can place the output head on a different device from the hidden states.
        chunk_hidden_states = chunk_hidden_states.to(device = lm_head.device, dtype = lm_head.dtype)
        chunk_index = chunk_index.to(lm_head.device)
        if fp32_out:
            with torch.autocast(device_type = chunk_hidden_states.device.type, enabled = False):
                chunk_logits = _chunked_logprob.fp32_out_linear(chunk_hidden_states, lm_head, lm_head_bias)
        elif fp32_lm_head:
            # The GRPO loss runs this under bf16 / fp16 autocast, which would downcast the matmul.
            with torch.autocast(device_type = chunk_hidden_states.device.type, enabled = False):
                chunk_logits = torch.nn.functional.linear(chunk_hidden_states, lm_head, lm_head_bias)
        elif lm_head_bias is None:
            chunk_logits = chunk_hidden_states @ lm_head.t()
        else:
            chunk_logits = torch.nn.functional.linear(chunk_hidden_states, lm_head, lm_head_bias)

        if logit_scale_multiply != 0.0:
            chunk_logits = chunk_logits * logit_scale_multiply
        if logit_scale_divide != 0.0:
            chunk_logits = chunk_logits / logit_scale_divide
        if logit_softcapping != 0.0:
            chunk_logits = logit_softcapping * torch.tanh(chunk_logits / logit_softcapping)

        chunk_logits = chunk_logits.to(torch.float32)

        if temperature != 1.0:
            chunk_logits = chunk_logits / temperature

        if support_top_k > 0 or support_top_p < 1.0 or support_min_p > 0.0 or support_excluded_ids is not None:
            per_token_logps = _truncated_support_logps(
                chunk_logits, chunk_index, support_top_k, support_top_p, support_min_p,
                support_triton_sampler, support_excluded_ids,
            )
        else:
            # Target excluded from the normaliser: x_i - logsumexp(x) drops the gradient of confident tokens.
            is_target = torch.arange(chunk_logits.shape[-1], device = chunk_logits.device) == chunk_index.unsqueeze(-1)
            selected_logits = torch.where(is_target, chunk_logits, 0.0).sum(-1)
            others = torch.where(is_target, torch.finfo(chunk_logits.dtype).min, chunk_logits)
            per_token_logps = -torch.nn.functional.softplus(torch.logsumexp(others, dim = -1) - selected_logits)
        all_per_token_logps.append(per_token_logps.to(hidden_states.device))

    all_per_token_logps = torch.concat(all_per_token_logps)

    all_per_token_logps = all_per_token_logps.reshape((hidden_states.shape[0], hidden_states.shape[1]))
    return all_per_token_logps

@_maybe_compile(dynamic = True, fullgraph = True, options = torch_compile_options,)
def chunked_selective_log_softmax(
    logits,
    index,
    temperature: float = 1.0,
    chunks: int = 4,
    support_top_k: int = 0,
    support_top_p: float = 1.0,
    support_min_p: float = 0.0,
    support_triton_sampler: bool = False,
    support_excluded_ids: Optional[torch.Tensor] = None,
):
    # Fixed `chunks` row ranges; see chunked_hidden_states_selective_log_softmax.
    flat_logits = logits.reshape(-1, logits.shape[-1])
    flat_index = index.reshape(-1)
    # Fewer rows than chunks: one row per range, never empty ranges.
    chunks = max(1, min(chunks, flat_logits.shape[0]))
    bounds = [(i * flat_logits.shape[0]) // chunks for i in range(chunks + 1)]
    chunked_logits = [flat_logits[a:b] for a, b in zip(bounds[:-1], bounds[1:])]
    chunked_index  = [flat_index[a:b] for a, b in zip(bounds[:-1], bounds[1:])]
    all_per_token_logps = []
    for chunk_logits, chunk_index in zip(chunked_logits, chunked_index):
        chunk_logits = chunk_logits.to(torch.float32)
        if temperature != 1.0:
            chunk_logits = chunk_logits / temperature
        if support_top_k > 0 or support_top_p < 1.0 or support_min_p > 0.0 or support_excluded_ids is not None:
            all_per_token_logps.append(_truncated_support_logps(
                chunk_logits, chunk_index, support_top_k, support_top_p, support_min_p,
                support_triton_sampler, support_excluded_ids,
            ))
            continue
        # Target excluded from the normaliser: x_i - logsumexp(x) drops the gradient of confident tokens.
        is_target = torch.arange(chunk_logits.shape[-1], device = chunk_logits.device) == chunk_index.unsqueeze(-1)
        selected_logits = torch.where(is_target, chunk_logits, 0.0).sum(-1)
        others = torch.where(is_target, torch.finfo(chunk_logits.dtype).min, chunk_logits)
        per_token_logps = -torch.nn.functional.softplus(torch.logsumexp(others, dim = -1) - selected_logits)
        all_per_token_logps.append(per_token_logps)
    pass
    all_per_token_logps = torch.concat(all_per_token_logps)
    all_per_token_logps = all_per_token_logps.reshape((logits.shape[0], logits.shape[1]))
    return all_per_token_logps

def calculate_pad_tokens_in_prompt(
    input_ids: torch.Tensor,
    logits_to_keep: int,
    pad_token_id: int
) -> torch.Tensor:
    if logits_to_keep >= input_ids.shape[1]:
        raise ValueError("logits_to_keep must be smaller than the sequence length.")

    prompt_section = input_ids[:, :-logits_to_keep]

    padding_mask = (prompt_section == pad_token_id)

    pad_token_counts = padding_mask.sum(dim=1)

    return pad_token_counts

def create_completion_attention_mask(
    completion_input_ids: torch.Tensor,
    left_pad_tokens_per_prompt: torch.Tensor,
    max_left_pad: int,
    pad_token_id: int,
    eos_rows: Optional[torch.Tensor] = None,
    real_mask: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Masks prompt and pad tokens; eos_rows keep their first pad-id token (the EOS), real_mask replaces the id rule."""
    batch_size, completion_len = completion_input_ids.shape
    device = completion_input_ids.device

    num_tokens_to_mask = max_left_pad - left_pad_tokens_per_prompt

    indices = torch.arange(completion_len, device=device).unsqueeze(0)
    shift_mask = indices >= num_tokens_to_mask.unsqueeze(1)

    non_padding_mask = (completion_input_ids != pad_token_id)
    if real_mask is not None:
        non_padding_mask = real_mask.to(device = device, dtype = torch.bool)

    if eos_rows is not None:
        # Left packing puts pad-id tokens after the real ones, so the first past the start is the completion's EOS.
        pad_after_start = shift_mask & ~non_padding_mask
        first_pad = pad_after_start.int().argmax(dim = 1, keepdim = True)
        keep_eos = pad_after_start.any(dim = 1, keepdim = True) & eos_rows.to(device = device, dtype = torch.bool).reshape(-1, 1)
        non_padding_mask = non_padding_mask | ((indices == first_pad) & keep_eos)

    final_mask = shift_mask & non_padding_mask

    return final_mask

def left_pack_padding(tensor: torch.Tensor, pad_id: int) -> torch.Tensor:
    mask = (tensor != pad_id)
    # stable=True since the binary mask is unordered.
    sorted_indices = torch.argsort(mask, dim=1, descending=True, stable=True)
    packed_tensor = torch.gather(tensor, 1, sorted_indices)
    return packed_tensor

def align_logprobs_with_mask(
    logprob_tensor: torch.Tensor,
    attention_mask: torch.Tensor,
    pad_value: float = 0.0
) -> torch.Tensor:
    """Aligns logprobs to the mask: each row starts at its first nonzero mask column; a gather avoids a host sync."""

    device = logprob_tensor.device
    logprob_seq_len = logprob_tensor.shape[1]
    mask_seq_len = attention_mask.shape[1]

    if logprob_seq_len == 0:
        return torch.full(attention_mask.shape, fill_value=pad_value, dtype=logprob_tensor.dtype, device=device)

    left_pad_counts = torch.argmax(attention_mask, dim=1)

    src = torch.arange(mask_seq_len, device=device).unsqueeze(0) - left_pad_counts.unsqueeze(1)
    valid = (src >= 0) & (src < logprob_seq_len)
    aligned = logprob_tensor.gather(1, src.clamp(0, logprob_seq_len - 1))
    return aligned.masked_fill(~valid, pad_value)

def align_completion_tool_mask(
    tool_mask: torch.Tensor,
    completion_mask: torch.Tensor,
) -> torch.Tensor:
    if tool_mask is None:
        return completion_mask
    if tool_mask.shape[0] != completion_mask.shape[0]:
        raise ValueError("tool_mask batch size must match completion_mask batch size.")

    tool_mask = tool_mask.to(device=completion_mask.device)
    if tool_mask.shape == completion_mask.shape:
        aligned_tool_mask = tool_mask
    else:
        aligned_tool_mask = align_logprobs_with_mask(
            tool_mask,
            completion_mask,
            pad_value=0,
        )
    return completion_mask * aligned_tool_mask.to(dtype=completion_mask.dtype)

def autotune_batch_and_chunks(
    total_input_rows,
    seq_len,
    hidden_size,
    vocab_size,
    dtype_bytes=16,
    multiplier=None
):
    if multiplier is None:
        final_m = max(4, seq_len // 4096)
    else:
        final_m = multiplier

    if torch.cuda.is_available():
        # Body is copied into the generated trainer, hence the local import.
        try:
            from unsloth_zoo.memory_budget import cuda_usable_bytes
            free_bytes = cuda_usable_bytes()
        except Exception:
            free_bytes, _ = torch.cuda.mem_get_info()
        limit_gb = (free_bytes / (1024**3))*.80
    elif hasattr(torch, "xpu") and torch.xpu.is_available():
        total_mem = torch.xpu.get_device_properties(0).total_memory
        reserved_mem = torch.xpu.memory_reserved()
        free_bytes = total_mem - reserved_mem
        limit_gb = (free_bytes / (1024**3)) * 0.80
    else:
        limit_gb = 8.0

    bytes_to_gb = 1024**3

    b_vals = torch.arange(total_input_rows, 0, -1, device='cpu', dtype=torch.float32)

    hidden_gb = (b_vals * seq_len * hidden_size * dtype_bytes) / bytes_to_gb

    base_logits = ((b_vals/total_input_rows) * b_vals * seq_len * vocab_size * dtype_bytes) / bytes_to_gb
    logits_gb = base_logits / final_m

    total_mem_gb = hidden_gb + logits_gb

    valid_mask = total_mem_gb <= limit_gb
    valid_indices = torch.nonzero(valid_mask, as_tuple=False)

    if valid_indices.shape[0] == 0:
        # Capped at the row count: unsloth's no-grad pass divides rows by this without max(1, ...).
        return max(1, min(4, total_input_rows)), final_m

    best_idx = valid_indices[0].item()
    final_b = int(b_vals[best_idx].item())

    return final_b, final_m

def sanitize_logprob(logprob):
    """Local port of trl.scripts.vllm_serve.sanitize_logprob."""
    value = logprob.logprob
    if math.isnan(value):
        logging.getLogger(__name__).warning(
            f"Generated NaN logprob, token logprob '{logprob}' will be ignored"
        )
        return None
    return value
def _unsloth_dpo_reference_loadable(
    policy_sd,
    ref_sd,
    policy = None,
):
    # Equal tying: an untied policy loaded into a tied reference writes twice into one tensor.
    if policy_sd.keys() != ref_sd.keys():
        return False
    policy_first, ref_first = {}, {}
    params = None
    for key, value in policy_sd.items():
        ref = ref_sd[key]
        if type(ref) is not torch.Tensor or ref.is_meta:
            return False
        if type(value) is torch.Tensor:
            source = value.data_ptr()
        else:
            if policy is None or not hasattr(value, "device_mesh"):
                return False
            from torch.distributed.tensor import DTensor

            # _local_tensor, not to_local(): its view fails on some subclasses and hides Params4bit under grad.
            if (
                type(value) is not DTensor
                or type(getattr(value, "_local_tensor", None)) is not torch.Tensor
            ):
                return False
            if params is None:
                from unsloth.models import fsdp2_native, tp_native
                if not (
                    tp_native.is_tensor_parallel(policy) or fsdp2_native.is_native_fsdp2(policy)
                ):
                    return False
                params = dict(policy.named_parameters(remove_duplicate = False))
            if key not in params:
                return False
            # Empty local shards have a null data_ptr: detect ties by parameter identity.
            source = ("shard", id(params[key]))
        if value.shape != ref.shape or value.is_meta:
            return False
        if policy_first.setdefault(source, key) != ref_first.setdefault(ref.data_ptr(), key):
            return False
    return True

def _unsloth_sync_reference_rope(model, ref):
    """Share the policy's rotary modules and RoPE config: TRL's reload drops them, state dicts lack inv_freq."""
    while hasattr(model, "_orig_mod"):
        model = model._orig_mod
    while hasattr(ref, "_orig_mod"):
        ref = ref._orig_mod

    def frequencies(module):
        return {
            k: v
            for k, v in getattr(module, "_buffers", {}).items()
            if "inv_freq" in k and v is not None
        }

    pairs, differs = [], False
    for name, module in model.named_modules(remove_duplicate = False):
        source = frequencies(module)
        if not source or not name or next(module.parameters(), None) is not None:
            continue
        try:
            target = ref.get_submodule(name)
        except AttributeError:
            continue
        current = frequencies(target)
        if not current or target is module:
            continue
        pairs.append(name)
        differs = (
            differs
            or type(module) is not type(target)
            or source.keys() != current.keys()
            or any(
                v.shape != current[k].shape
                or not torch.equal(v.detach().cpu(), current[k].detach().cpu())
                for k, v in source.items()
            )
        )
    configs = [(getattr(model, "config", None), getattr(ref, "config", None))]
    if all(hasattr(c, "get_text_config") for c in configs[0]):
        text = (configs[0][0].get_text_config(), configs[0][1].get_text_config())
        if text[0] is not configs[0][0]:
            configs.append(text)
    fields = (
        "rope_parameters",
        "rope_scaling",
        "rope_theta",
        "max_position_embeddings",
        "original_max_position_embeddings",
    )
    changes = [
        (dst, field, getattr(src, field))
        for src, dst in configs
        if src is not None and dst is not None
        for field in fields
        if hasattr(src, field) and repr(getattr(src, field)) != repr(getattr(dst, field, None))
    ]
    if not pairs or not (differs or changes):
        return False
    import copy

    for name in pairs:
        parent, _, child = name.rpartition(".")
        setattr(ref.get_submodule(parent) if parent else ref, child, model.get_submodule(name))
    for dst, field, value in changes:
        try:
            setattr(dst, field, copy.deepcopy(value))
        except Exception:
            pass
    return True

def _unsloth_dpo_copy_policy_into_reference(
    ref_model,
    policy_sd,
    policy = None,
):
    # Recast first: load_state_dict would round FP32 norms into a BF16 reference; .data keeps ties.
    tensors = dict(ref_model.named_parameters(remove_duplicate = False))
    tensors.update(ref_model.named_buffers(remove_duplicate = False))
    layouts = None
    for key, value in policy_sd.items():
        tensor = tensors.get(key)
        if tensor is not None and tensor.dtype != value.dtype:
            tensor.data = tensor.data.to(value.dtype)
        if type(value) is not torch.Tensor:
            if layouts is None:
                from unsloth.models.tp_native import _full, _param_layouts
                layouts = _param_layouts(policy)
                params = dict(policy.named_parameters(remove_duplicate = False))
            param = params[key]
            local = value._local_tensor
            mesh_type = value.device_mesh.device_type
            if local.device.type == "cpu" and mesh_type != "cpu":
                # FSDP2 CPUOffloadPolicy keeps shards on the host; NCCL can only gather device tensors.
                device = torch.device(mesh_type, getattr(torch, mesh_type).current_device())
                value = type(value).from_local(
                    local.to(device),
                    value.device_mesh,
                    value.placements,
                    shape = value.shape,
                    stride = value.stride(),
                )
            tensor.detach().copy_(_full(value, param, layouts.get(id(param))))
            # Alias the reference's storage: this temporary state dict keeps no gathered weights.
            policy_sd[key] = tensor.detach()
    ref_model.load_state_dict(policy_sd)
    # Without the policy's bf16 autocast, the reference's FP32 norm outputs would reach BF16 projections.
    compute_dtype = getattr(type(policy), "_unsloth_autocast_dtype", None)
    if compute_dtype is not None and getattr(policy, "_unsloth_bf16_autocast_wrapped", False):
        try:
            from unsloth_zoo.training_utils import _wrap_forward_in_bf16_autocast
        except ImportError:
            return
        _wrap_forward_in_bf16_autocast(ref_model, compute_dtype)

def _unsloth_resize_reference_vocab(policy, ref_model, policy_sd, ref_sd):
    # TRL reloads the reference at the checkpoint's vocabulary size, but the policy's tables may have grown.
    if policy_sd.keys() != ref_sd.keys():
        return False
    mismatched = [
        key
        for key, value in policy_sd.items()
        if type(value) is torch.Tensor
        and type(ref_sd[key]) is torch.Tensor
        and value.shape != ref_sd[key].shape
    ]
    if not mismatched or not callable(getattr(ref_model, "resize_token_embeddings", None)):
        return False
    pairs = []
    for getter in ("get_input_embeddings", "get_output_embeddings"):
        left = getattr(policy, getter, lambda: None)()
        right = getattr(ref_model, getter, lambda: None)()
        if left is None and right is None:
            continue
        if type(left) is not type(right) or getattr(left, "weight", None) is None:
            return False
        pairs.append((left.weight, right.weight))
        if getattr(left, "bias", None) is not None and getattr(right, "bias", None) is not None:
            pairs.append((left.bias, right.bias))
    allowed = {(a.data_ptr(), b.data_ptr()) for a, b in pairs}
    rows = {a.shape[0] for a, _ in pairs}
    for key in mismatched:
        src, dst = policy_sd[key], ref_sd[key]
        if (
            (src.data_ptr(), dst.data_ptr()) not in allowed
            or src.ndim != dst.ndim
            or src.shape[1:] != dst.shape[1:]
        ):
            return False
    if len(rows) != 1:
        return False
    # The policy overwrites every new row next: keep their random init off the training RNG.
    device = pairs[0][1].device
    with torch.random.fork_rng(devices = [device] if device.type == "cuda" else []):
        ref_model.resize_token_embeddings(rows.pop(), mean_resizing = False)
    return True

def _unsloth_drop_trainer_reference(model):
    # Their reference is the base model; a DPO / KTO copy would also enter the checkpoints and come back on resume.
    if getattr(model, "_unsloth_trainer_ref", False) and "ref" in model.peft_config:
        model.delete_adapter("ref")

def _unsloth_generate_takes_mm_types(trainer):
    """Transformers 4 has no mm_token_type_ids, and generate() of a model Unsloth did not load refuses it."""
    from unsloth.models.vision import _unsloth_generate_accepts_kwarg

    model = trainer.accelerator.unwrap_model(trainer.model)
    get_base_model = getattr(model, "get_base_model", None)
    model = get_base_model() if callable(get_base_model) else model
    # torch.compile's wrapper hides the names of forward's inputs, but generate() runs on the model inside.
    model = getattr(model, "_orig_mod", model)
    return _unsloth_generate_accepts_kwarg(model, "mm_token_type_ids")

from unsloth._row_tools import (
    drop_row_settings as _unsloth_drop_row_settings,
    grpo_batch_tools as _unsloth_grpo_batch_tools,
    grpo_chat_template as _unsloth_grpo_chat_template,
    prompts_with_tools as _unsloth_prompts_with_tools,
    row_prompt_text as _unsloth_row_prompt_text,
    row_template_options as _unsloth_row_template_options,
    row_tool_suffix_ids as _unsloth_row_tool_suffix_ids,
    row_tools as _unsloth_row_tools,
    tool_loop_rows as _unsloth_tool_loop_rows,
)

def _unsloth_prompt_no_padding_kwargs(
    processing_class,
    chat_template_kwargs = None,
    needs_padding_workaround = False,
):
    """TRL 1.1 to 1.20: keep processor pad tokens (Gemma 4) out of prompt_mask; a user's padding wins."""
    import inspect as _inspect

    kwargs = dict(chat_template_kwargs or {})
    if needs_padding_workaround:
        return {"padding": True, **kwargs}
    processor_kwargs = kwargs.get("processor_kwargs")
    if "padding" in kwargs or (
        isinstance(processor_kwargs, dict) and "padding" in processor_kwargs
    ):
        return kwargs
    try:
        from transformers import ProcessorMixin as _ProcessorMixin
    except Exception:
        _ProcessorMixin = ()
    if isinstance(processing_class, _ProcessorMixin):
        try:
            if (
                "processor_kwargs"
                in _inspect.signature(type(processing_class).apply_chat_template).parameters
            ):
                kwargs["processor_kwargs"] = {**(processor_kwargs or {}), "padding": False}
                return kwargs
        except (TypeError, ValueError):
            pass
    kwargs["padding"] = False
    return kwargs

def _unsloth_vision_prompt_kwargs(processing_class, prompts_text):
    """Match the prompt_ids layout: left padded, and a BOS only where apply_chat_template adds one."""
    bos = getattr(getattr(processing_class, "tokenizer", processing_class), "bos_token", None)
    return {
        "padding_side": "left",
        "add_special_tokens": not (bos is not None and prompts_text[0].startswith(bos)),
    }

def _unsloth_reward_completions(trainer, reward_func, completions):
    """With pictures the rewards get text, as user functions expect, but TRL's own ones index the messages."""
    messages = getattr(trainer, "_unsloth_reward_messages", None)
    module = f"{getattr(reward_func, '__module__', '')}."
    return completions if messages is None or not module.startswith("trl.rewards.") else messages[1]

from unsloth.utils.single_bos import tokenize_prompts as _unsloth_tokenize_prompts

def _unsloth_own_rollouts(self):
    rollout = getattr(self, "rollout_func", None)
    if rollout is not None:
        return not getattr(rollout, "_unsloth_tp_shared", False)
    return getattr(self, "use_vllm", False) and not getattr(self, "_unsloth_tp_shared_vllm", False)

def _unsloth_rollout_copies(self):
    if _unsloth_own_rollouts(self):
        return 1
    return getattr(self.accelerator, "_unsloth_tp_rollout_copies", 1)

def _unsloth_pipeline_peers(self):
    """The tensor parallel peers of a pipeline stage: its gathers leave them out."""
    if _unsloth_own_rollouts(self):
        return None
    return getattr(self.accelerator, "_unsloth_tp_reward_group", None)

def _unsloth_rollout_copy(self, rows):
    """One copy of world-gathered rows: tensor parallel peers gather duplicates, which shrink batch std."""
    copies = _unsloth_rollout_copies(self)
    world = self.accelerator.num_processes
    if copies == 1 or rows.dim() != 1 or rows.size(0) % world:
        return rows
    return rows.reshape(world // copies, copies, -1)[:, 0].reshape(-1)

def _unsloth_rollout_share(self, rows):
    """Peers take their replica's first-rank rewards, so stochastic rewards cannot split advantages."""
    peers = _unsloth_pipeline_peers(self)
    if peers is not None:
        rows = rows.contiguous()
        torch.distributed.broadcast(
            rows, src = torch.distributed.get_global_rank(peers, 0), group = peers
        )
        return rows
    copies = _unsloth_rollout_copies(self)
    world = self.accelerator.num_processes
    if copies == 1 or rows.dim() == 0 or rows.size(0) % world:
        return rows
    one = rows.reshape(world // copies, copies, -1, *rows.shape[1:])[:, :1]
    return one.expand(-1, copies, *one.shape[2:]).reshape(rows.shape)

def _unsloth_extend_rollout_log(self, columns, key, rows):
    """The completion table takes one copy of world-gathered rows; equal answers of one rank all stay."""
    copies = _unsloth_rollout_copies(self)
    world = self.accelerator.num_processes
    if copies > 1 and rows and len(rows) % world == 0:
        local = len(rows) // world
        rows = [row for i, row in enumerate(rows) if i // local % copies == 0]
        # TRL sizes the window for every rank, so the previous step's rows would stay in it.
        replicas = 1 if self.accelerator.split_batches else world // copies
        size = self.args.per_device_train_batch_size * self.args.steps_per_generation * replicas
        if columns[key].maxlen is not None and size < columns[key].maxlen:
            columns[key] = type(columns[key])(columns[key], maxlen = size)
    columns[key].extend(rows)

def _unsloth_keep_shared_rng(self):
    """Called before the rewards. Context parallel broadcasts its shuffled batch, so it needs no state."""
    if (
        self.model.training
        and getattr(self, "_context_parallel_manager", None) is None
        and (_unsloth_rollout_copies(self) > 1 or _unsloth_pipeline_peers(self) is not None)
    ):
        self._unsloth_shared_rng = torch.get_rng_state()

def _unsloth_shuffle_like_peers(self):
    """A reward can draw more random numbers on one peer: go back to the shared state, return the own one for afterwards."""
    shared = self.__dict__.pop("_unsloth_shared_rng", None)
    if shared is None:
        return None
    own = torch.get_rng_state()
    if torch.equal(own, shared):
        return None
    torch.set_rng_state(shared)
    return own

from unsloth.utils.repeat_sampler import (
    make_repeat_sampler_resumable as _unsloth_make_repeat_sampler_resumable,
    forward_repeat_sampler_set_epoch as _unsloth_forward_repeat_sampler_set_epoch,
)
def _unsloth_grpo_autocast_forced_float32(self):
    # UNSLOTH_FORCE_FLOAT32 is process wide, so read the per-model stamp set by from_pretrained.
    from unsloth.models._utils import _model_forced_float32
    return _model_forced_float32(getattr(self, "model", None))

def _unsloth_grpo_autocast(self):
    """Latched per trainer: ACCELERATE_MIXED_PRECISION is process wide and a later trainer may change it."""
    if not hasattr(self, "_autocast_enabled"):
        args = getattr(self, "args", None)
        precision = getattr(args, "mixed_precision", None)
        use_bf16 = getattr(args, "bf16", None)
        use_fp16 = getattr(args, "fp16", None)
        if not isinstance(precision, str):
            # transformers < 5 has no args.mixed_precision; rl.py sets fp16 / bf16 on these args.
            if isinstance(use_bf16, bool) and isinstance(use_fp16, bool):
                precision = "bf16" if use_bf16 else ("fp16" if use_fp16 else "no")
            else:
                precision = os.environ.get("ACCELERATE_MIXED_PRECISION", "fp16")
        self._autocast_dtype = torch.float16 if precision == "fp16" else torch.bfloat16
        # "no" is a real value (full finetuning, float32 load); reading it as bfloat16 raises on a T4 or V100.
        self._autocast_enabled = precision != "no"
        self._autocast_force_float32 = False
        forced = _unsloth_grpo_autocast_forced_float32(self)
        if forced and precision != "bf16":
            # Gemma3 / gpt-oss set "no" but still need float16 autocast; a trainer on bf16 keeps it.
            self._autocast_dtype = torch.float16
            self._autocast_enabled = True
            self._autocast_force_float32 = True

    return self._autocast_enabled, self._autocast_dtype

def _unsloth_grpo_training_stance():
    """Reset the eager_on_recompile stance inference leaves on, or the ref forward runs eagerly and logps differ."""
    if torch.compiler.is_compiling():
        return
    try:
        import torch._dynamo.eval_frame as _eval_frame
        from unsloth_zoo.temporary_patches.utils import (
            UNSLOTH_INFERENCE_RUNS,
            unsloth_owns_stance,
            unsloth_release_stance,
        )
    except Exception:
        return
    current = getattr(_eval_frame, "_stance", None)
    if getattr(current, "stance", None) != "eager_on_recompile" or not unsloth_owns_stance(current):
        return
    UNSLOTH_INFERENCE_RUNS[0] = 0
    previous = unsloth_release_stance(current)
    if previous is not None and hasattr(_eval_frame, "_set_stance"):
        _eval_frame._set_stance(previous)
    else:
        torch.compiler.set_stance(stance = "default", skip_guard_eval_unsafe = False)

def _unsloth_grpo_packing_leaks(self, unwrapped):
    """True if a packed doc sees an earlier one (self-verify misses it); None = no answer, see check_error attribute."""
    if os.environ.get("UNSLOTH_GRPO_PACKING_LEAK_PROBE", "1").lower() in (
        "0",
        "false",
        "no",
        "off",
    ):
        return None
    try:
        from unsloth_zoo.rl_replacements import grpo_forwards_are_collective

        # Rank-local forwards hang a sharded collective.
        if grpo_forwards_are_collective(unwrapped):
            return None
    except Exception:
        pass
    was_training = None
    try:
        embed = unwrapped.get_input_embeddings()
        vocab = int(embed.weight.shape[0])
        if vocab < 8:
            return None
        from unsloth.models._compute_device import compute_device

        # An embedding offloaded to RAM is not where the model runs: with inputs on the CPU this check failed.
        device = compute_device(embed, unwrapped)
        if device.type == "meta":
            raise RuntimeError("its weights are not in this process's memory")
        n1, n2 = 8, 8
        gen = torch.Generator(device = "cpu").manual_seed(3407)
        lo = min(100, vocab // 2)
        doc_a = torch.randint(lo, vocab, (n1,), generator = gen)
        doc_b = torch.randint(lo, vocab, (n1,), generator = gen)
        doc_2 = torch.randint(lo, vocab, (n2,), generator = gen)
        pos = torch.cat([torch.arange(n1), torch.arange(n2)]).unsqueeze(0).to(device)
        lengths = torch.tensor([n1, n2], dtype = torch.int32, device = device)
        enabled = bool(getattr(self, "_autocast_enabled", False))
        dtype = getattr(self, "_autocast_dtype", torch.bfloat16)
        # Save every submodule's flag: a recursive .train() would flip children kept in eval on purpose.
        was_training = [(m, m.training) for m in unwrapped.modules()]
        unwrapped.eval()
        outs = []
        with torch.no_grad():
            with torch.amp.autocast(device_type = device.type, dtype = dtype, enabled = enabled):
                for first in (doc_a, doc_b):
                    ids = torch.cat([first, doc_2]).unsqueeze(0).to(device)
                    out = unwrapped(
                        input_ids = ids,
                        position_ids = pos,
                        packed_seq_lengths = lengths,
                        use_cache = False,
                    ).logits
                    outs.append(out[0, n1:].float())
        diff = float((outs[0] - outs[1]).abs().max())
        scale = float(outs[0].abs().max())
        leaks = not (diff <= 1e-3 * max(scale, 1.0))
        if UNSLOTH_ENABLE_LOGGING or leaks:
            print(
                f"Unsloth: GRPO sequence packing leak probe on {type(unwrapped).__name__}: "
                f"second document moved by {diff:.3g} (scale {scale:.3g}) when only the first changed"
                + (", so packed GRPO forwards are off for this model." if leaks else "."),
                flush = True,
            )
        return leaks
    except Exception as e:
        unwrapped._unsloth_packing_check_error = e
        return None
    finally:
        # Restore through train(), since modules may sync state there (Int4PackedLinear).
        for module, training in was_training or ():
            module.train(training)
        # A later parent's recursive train() can flip a shared child again, so set every saved flag directly.
        for module, training in was_training or ():
            module.training = training

def _unsloth_grpo_enable_packed_varlen(self, unwrapped):
    """Dense [T, T] block-mask SDPA is slower than padded, so install the varlen attention wrapper."""
    if os.environ.get("UNSLOTH_GRPO_SEQ_PACKING", "1").lower() in ("0", "false", "no", "off"):
        return
    try:
        from unsloth.utils.packing import (
            _enable_hf_packed_attention,
            pack_rows_past_window,
            set_relayout_min_rows,
        )

        # Packed scorer bins honour a token cap: a per-document relayout must not widen past it.
        set_relayout_min_rows(unwrapped, True)
        _enable_hf_packed_attention(unwrapped, self)
        pack_rows_past_window(unwrapped, self)
    except Exception as e:
        if UNSLOTH_ENABLE_LOGGING:
            print(f"Unsloth: GRPO packed varlen attention not enabled: {e!r}", flush = True)

def _unsloth_grpo_refuse_boundary_blind_packing(self, model):
    try:
        unwrapped = self.accelerator.unwrap_model(model, keep_fp32_wrapper = False)
        if getattr(unwrapped, "_unsloth_packing_boundary_checked", False):
            return
    except Exception:
        return
    packing_on = os.environ.get("UNSLOTH_GRPO_SEQ_PACKING", "1").lower() not in (
        "0",
        "false",
        "no",
        "off",
    )
    blocker = leaks = error = None
    mixers = ()
    try:
        import contextlib

        from unsloth.utils.packing import (
            _hybrid_varlen_dispatched,
            _iter_stateful_mixers,
            packing_boundary_blocker,
            patch_hybrid_linear_attention_varlen,
            uncompiled,
        )

        config = getattr(unwrapped, "config", None)
        blocker = packing_boundary_blocker(unwrapped, (getattr(config, "model_type", None),))
        mixers = _iter_stateful_mixers(unwrapped) if blocker is None else ()
        wrapped = getattr(unwrapped, "_unsloth_varlen_forward_wrapped", False)
        if mixers and not wrapped and packing_on:
            # Without this shim a stateful mixer carries conv / recurrent state across a packed reset.
            try:
                wrapped = bool(patch_hybrid_linear_attention_varlen(unwrapped))
            except Exception:
                wrapped = False
        if mixers and not (
            wrapped and all(getattr(m, "_unsloth_varlen_wrapped", False) for m, _ in mixers)
        ):
            blocker = "missing_mixer_boundaries"
        if blocker is None:
            if packing_on:
                # Probe with the mask packed forwards use (OPT / AFMoE / XGLM / BioGPT need the position_ids hook).
                try:
                    from unsloth.utils.packing import _install_packed_mask_position_ids
                    _install_packed_mask_position_ids(unwrapped)
                except Exception:
                    pass
            # Hybrid mixers stay compiled: the probe must show that their compiled code keeps documents apart.
            with contextlib.nullcontext() if mixers else uncompiled():
                leaks = _unsloth_grpo_packing_leaks(self, unwrapped)
            error = unwrapped.__dict__.pop("_unsloth_packing_check_error", None)
        mixes = (
            blocker is not None
            or leaks is True
            or bool(mixers)
            and not (leaks is False and all(_hybrid_varlen_dispatched(m) for m, _ in mixers))
        )
    except Exception as e:
        error = e
        mixes = blocker is not None or leaks is True or bool(mixers)
    unwrapped._unsloth_packing_boundary_checked = True
    from unsloth._packed_rows import _check_failed, _on_any_rank, _unchecked_packed_rows

    # Every rank gets here, whatever its own check said: a vote that one rank skips would hang the others.
    failed, mixes = _on_any_rank(error is not None, mixes)
    reason = None
    if failed:
        reason = (
            "the check for mixed rows failed on another rank"
            if error is None
            else _check_failed(error)
        )
        if packing_on:
            if not mixes:
                reason = _unchecked_packed_rows(unwrapped, reason)
            if reason is not None:
                name = type(unwrapped).__name__
                print(f"Unsloth: GRPO does not pack rows for {name}: {reason}.", flush = True)
    if not mixes and reason is None:
        _unsloth_grpo_enable_packed_varlen(self, unwrapped)
        return
    unwrapped._unsloth_seq_packing_nograd_ok = False
    unwrapped._unsloth_seq_packing_grad_ok = False
    unwrapped._unsloth_prefix_grouper_nograd_disabled = True

def _unsloth_grpo_collective_notice(model, layout = None):
    import sys

    owner = sys.modules.get("unsloth.models.rl_replacements") or sys.modules.get(__name__)
    if getattr(owner, "_UNSLOTH_GRPO_COLLECTIVE_NOTICE_SHOWN", False):
        return False
    setattr(owner, "_UNSLOTH_GRPO_COLLECTIVE_NOTICE_SHOWN", True)
    off = ("0", "false", "no", "off")
    disabled = []
    if os.environ.get("UNSLOTH_GRPO_SEQ_PACKING", "1").lower() not in off:
        disabled.append("sequence packing")
        if os.environ.get("UNSLOTH_GRPO_PREFIX_GROUPER", "1").lower() not in off:
            disabled.append("PrefixGrouper")
    if not disabled:
        return False
    try:
        import torch.distributed as dist
        if dist.is_available() and dist.is_initialized() and dist.get_rank() != 0:
            return False
    except Exception:
        pass
    if layout is None:
        layout = "FSDP / DeepSpeed ZeRO-3"
        attrs = getattr(model, "__dict__", {})
        if attrs.get("_unsloth_ep", None) is not None:
            layout = "expert parallel"
        elif attrs.get("_unsloth_tp", None) is not None:
            layout = "tensor parallel"
    print(
        f"Unsloth: GRPO {' and '.join(disabled)} turned off under {layout}: every rank must run the "
        "same forwards there, and their layout and self-verify forwards are rank-local. GRPO uses the "
        "padded path (DDP and single-GPU runs keep them).",
        flush = True,
    )
    return True

def _unsloth_grpo_refuse_rank_local_forwards(self, model):
    """Under sharded FSDP2 the rank-local verify forwards would hang the collective."""
    try:
        from unsloth_zoo.rl_replacements import grpo_forwards_are_collective
        unwrapped = self.accelerator.unwrap_model(model, keep_fp32_wrapper = False)
        if not grpo_forwards_are_collective(unwrapped):
            return False
    except Exception:
        return False
    unwrapped._unsloth_seq_packing_nograd_ok = False
    unwrapped._unsloth_seq_packing_grad_ok = False
    unwrapped._unsloth_prefix_grouper_nograd_disabled = True
    try:
        _unsloth_grpo_collective_notice(unwrapped)
    except Exception:
        pass
    return True

def _unsloth_grpo_autocast_unscored(self):
    """Without vLLM, a forced float32 model not on bf16 that ran no scoring forward must record no loss autocast."""
    fresh = not hasattr(self, "_autocast_enabled")
    latched = _unsloth_grpo_autocast(self)
    if (
        fresh
        and not getattr(self, "use_vllm", False)
        and getattr(self, "_autocast_force_float32", False)
    ):
        self._autocast_dtype = torch.float16
        self._autocast_enabled = False
        latched = (self._autocast_enabled, self._autocast_dtype)
    return latched

def _unsloth_grpo_autocast_kwargs(self, device_type = DEVICE_TYPE_TORCH):
    enabled, dtype = _unsloth_grpo_autocast(self)
    if not getattr(self, "_autocast_force_float32", False) and torch.is_autocast_enabled(
        device_type
    ):
        # Omit dtype to inherit the outer autocast's: autocast passes whatever it gets to set_autocast_dtype.
        return {"enabled": enabled}
    return {"enabled": enabled, "dtype": dtype}

def _unsloth_grpo_support_mismatch(self):
    """[] means kept-set scoring can run: it is valid only while the scored weights are the rollout's."""
    reasons = []
    # Body-local: this source is copied out without this module's imports.
    from unsloth.models._grpo_subclass_loss import grpo_subclass_compute_loss

    if grpo_subclass_compute_loss(self) is not None:
        # Its scorer normalises over the full vocabulary or over vLLM's recorded candidates.
        reasons.append(f"{type(self).__name__} overrides _compute_loss, which scores TRL's way")
    if getattr(self, "_unsloth_vllm_sync_skip", False):
        reasons.append("vLLM weight sync is skipped, so rollouts use the initial weights")
    beta = getattr(self, "beta", 0.0)
    if beta is not None and float(beta) != 0.0:
        reasons.append(f"beta={beta} scores a reference model")
    args = getattr(self, "args", None)
    accumulation = int(getattr(args, "gradient_accumulation_steps", 1) or 1)
    steps_per_generation = int(getattr(args, "steps_per_generation", None) or accumulation)
    num_iterations = getattr(self, "num_iterations", None)
    if num_iterations is None:
        num_iterations = getattr(args, "num_iterations", 1)
    num_iterations = int(num_iterations or 1)
    if accumulation % (steps_per_generation * num_iterations) != 0:
        reasons.append(
            f"num_iterations={num_iterations} / steps_per_generation={steps_per_generation} "
            f"reuse rollouts across optimizer steps"
        )
    return reasons

def _unsloth_grpo_refuse_unscored_support(self):
    """With compute_efficient no logps are scored here, so the usual support check never runs."""
    if getattr(self, "_unsloth_truncated_support_refused", False) or getattr(
        self, "_unsloth_grpo_sampling_mask", False
    ):
        return
    try:
        from unsloth_zoo.rl_replacements import grpo_truncated_support_kwargs
        if not grpo_truncated_support_kwargs(self):
            return
    except Exception:
        return
    mismatch = _unsloth_grpo_support_mismatch(self)
    if mismatch:
        import warnings
        warnings.warn(
            "Unsloth: not scoring over the rollouts' top_k / top_p / min_p kept set "
            "(UNSLOTH_GRPO_TRUNCATED_SUPPORT=1, or automatic when truncated vLLM rollouts feed the IS "
            "correction) because "
            f"{', '.join(mismatch)}: the scored policy is not the sampler, so its top_k / top_p / "
            "min_p kept set differs from vLLM's and the PPO ratio would be unnormalised. "
            "Scoring over the full vocabulary instead.",
            stacklevel = 2,
        )
        self._unsloth_truncated_support_refused = True

try:
    from unsloth.models._grpo_subclass_loss import grpo_subclass_compute_loss as _unsloth_grpo_subclass_owner
except Exception:
    def _unsloth_grpo_subclass_owner(trainer):
        return None

def _unsloth_get_model_config(model):
    config = getattr(model, "config", None)
    if config is None and hasattr(model, "module"):
        config = getattr(model.module, "config", None)
    return config

def _unsloth_text_configs(config):
    """Transforms live on config or its text sub-config; T5Gemma only exposes that via get_text_config()."""
    if config is None:
        return []
    holders = [config]
    text_cfg = getattr(config, "text_config", None)
    if text_cfg is None:
        get_text_config = getattr(config, "get_text_config", None)
        if callable(get_text_config):
            try:
                text_cfg = get_text_config()
            except (TypeError, ValueError):
                text_cfg = None
    if text_cfg is not None and text_cfg is not config:
        holders.append(text_cfg)
    return holders

def _unsloth_get_final_logit_softcapping(model):
    """The final logit soft cap under any of its three config spellings; 0 if unset."""
    config = _unsloth_get_model_config(model)
    if config is None:
        return 0
    for holder in _unsloth_text_configs(config):
        for name in ("final_logit_softcapping", "logits_soft_cap", "output_logit_soft_cap"):
            softcap = getattr(holder, name, None)
            if softcap:
                return softcap
    return 0

def _unsloth_resolve_logit_scales(model_config):
    """(multiply, divide) for logits if unsloth_zoo is too old; match resolve_logit_transforms in models/llama.py."""
    # Granite divides, HyperCLOVA X multiplies, MiniCPM3 scales hidden states (not a logit transform).
    overrides = {
        ("logits_scaling", "hyperclovax"): "multiply",
        ("logits_scaling", "minicpm3"): None,
    }
    found = {"multiply": 0, "divide": 0}
    for holder in _unsloth_text_configs(model_config):
        model_type = getattr(holder, "model_type", "") or ""
        for bucket, names in (
            ("multiply", ("logit_scale", "lm_head_multiplier", "output_multiplier")),
            ("divide", ("logits_scaling",)),
        ):
            for name in names:
                target = overrides.get((name, model_type), bucket)
                if target is None or found[target]:
                    continue
                value = getattr(holder, name, 0) or 0
                if value:
                    found[target] = value
                    break
    return found["multiply"], found["divide"]

def _unsloth_grpo_returns_hidden_states(model, tensor, lm_head):
    """Whether a forward's .logits holds hidden states; for a square head only the forward's marker can tell."""
    if tensor.shape[-1] != lm_head.shape[1]:
        return False  # vocab-wide: real logits, whatever any signal claims
    if lm_head.shape[0] != lm_head.shape[1]:
        return True
    return _unsloth_grpo_hidden_states_signal(model) is not False

def _unsloth_grpo_head_hooked(model):
    """True when GRPO must score logits from the head's own call: reading lm_head.weight bypasses hooks and LoRA."""
    try:
        head = model.get_output_embeddings()
    except Exception:
        return False
    if not isinstance(head, torch.nn.Module):
        return False
    if isinstance(getattr(head, "token_adapter", None), torch.nn.Module):
        # Its `.weight` writes the trained rows into a copy of the table, which fails on an FSDP2 shard.
        for _unit in (model, head):  # accelerate shards the head outside the root's unit
            if callable(getattr(_unit, "unshard", None)):
                _unit.unshard()
    weight = getattr(head, "unsloth_scoring_weight", lambda: getattr(head, "weight", None))()
    # accelerate keeps it in RAM or on disk and loads it for the head's own call only.
    if isinstance(weight, torch.Tensor) and weight.device.type == "meta":
        return True
    if (
        isinstance(weight, torch.Tensor)
        and weight.dim() == 2
        and weight.shape[0] == weight.shape[1]
    ):
        return False
    if isinstance(weight, torch.Tensor) and weight.dim() == 2:
        # Inlined, not a helper call: generated trainers embed this source and may lack the helper.
        _config = getattr(model, "config", None)
        for _holder in (_config, getattr(_config, "text_config", None)):
            _unpadded = getattr(_holder, "unpadded_vocab_size", None)
            if type(_unpadded) is int and 0 < _unpadded < weight.shape[0]:
                return True
    # Quantization runs in forward(), which hidden-states scorers skip. Never import torchao here.
    if not (type(head) is torch.nn.Linear and type(weight) in (torch.Tensor, torch.nn.Parameter)):
        _sys = __import__("sys")
        _quant_classes = []
        for _mod_name, _attr_names in (
            ("torchao.float8.float8_linear", ("Float8Linear",)),
            ("torchao.prototype.qat", ("NVFP4FakeQuantizedLinear", "MXFakeQuantizedLinear")),
            ("unsloth.kernels.int8_training", ("Int8TrainingLinear",)),
        ):
            _qmod = _sys.modules.get(_mod_name)
            for _attr in _attr_names if _qmod is not None else ():
                _cls = getattr(_qmod, _attr, None)
                if isinstance(_cls, type):
                    _quant_classes.append(_cls)
        _quant_targets = tuple(_quant_classes)
        _ao_base = getattr(_sys.modules.get("torchao.utils"), "TorchAOBaseTensor", None)
        if not isinstance(_ao_base, type):
            _ao_base = None
        for _sub in head.modules():
            if (
                getattr(_sub, "activation_fake_quantizer", None) is not None
                or getattr(_sub, "weight_fake_quantizer", None) is not None
                or (_quant_targets and isinstance(_sub, _quant_targets))
                or (
                    _ao_base is not None
                    and isinstance(_sub._parameters.get("weight", None), _ao_base)
                )
            ):
                return True
    from torch.nn.modules import module as _module

    if (
        getattr(_module, "_global_forward_hooks", None)
        or getattr(_module, "_global_forward_pre_hooks", None)
        or getattr(_module, "_global_backward_hooks", None)
        or getattr(_module, "_global_backward_pre_hooks", None)
    ):
        return True
    if (
        head.__dict__.get("_unsloth_vocab_parallel")
        and type(weight).__name__ == "DTensor"
        and not (
            head._forward_hooks
            or head._forward_pre_hooks
            or head._backward_hooks
            or getattr(head, "_backward_pre_hooks", None)
        )
        # Head LoRA dropout cannot be merged into the gathered weight the sampler-option scorers read.
        and not (
            head.training
            and any(getattr(_d, "p", 0) > 0 for _d in getattr(head, "lora_dropout", {}).values())
        )
    ):
        # tp_native's head.forward is not a hook, unless FSDP2 reshards it or the offloaded scorer drops LoRA grads.
        _sys = __import__("sys")
        _enabled = getattr(
            _sys.modules.get("unsloth.models.tp_native"), "_vocab_logprobs_enabled", None
        )
        if not (callable(_enabled) and _enabled()):
            return True
        _fsdp2 = getattr(_sys.modules.get("unsloth.models.fsdp2_native"), "is_native_fsdp2", None)
        if callable(_fsdp2) and _fsdp2(model):
            return True
        if __import__("os").environ.get("UNSLOTH_GRPO_KEPT_SET_RECOMPUTE", "1") == "0" and (
            "lora_A" in head._modules and not getattr(head, "disable_adapters", False)
        ):
            return True
        return False
    if "forward" in vars(head) and not hasattr(head, "_hf_hook"):
        return True
    # generate() samples with an unmerged head adapter; under fast inference vLLM samples without it.
    try:
        from peft.tuners.tuners_utils import BaseTunerLayer as _TunerLayer
    except Exception:
        _TunerLayer = None
    if _TunerLayer is not None and getattr(model, "vllm_engine", None) is None:
        for _module in head.modules():
            if not isinstance(_module, _TunerLayer) or getattr(_module, "disable_adapters", False):
                continue
            _merged = set(getattr(_module, "merged_adapters", None) or ())
            _held = set()
            for _layer_name in getattr(_module, "adapter_layer_names", None) or ():
                _held.update(getattr(_module, _layer_name, None) or ())
            for _adapter in getattr(_module, "active_adapters", None) or ():
                if _adapter in _held and _adapter not in _merged:
                    return True
    for _name in ("_forward_hooks", "_forward_pre_hooks", "_backward_hooks", "_backward_pre_hooks"):
        for _hook in (getattr(head, _name, None) or {}).values():
            _fn = getattr(_hook, "func", _hook)  # functools.partial
            _owner = getattr(_fn, "__module__", None) or ""
            if not _owner.startswith(
                ("unsloth.", "unsloth_zoo.", "deepspeed.", "torch.distributed.")
            ):
                return True
    return False

def _unsloth_forward_returns_hidden_states(model):
    """Whether the forward honours UNSLOTH_RETURN_HIDDEN_STATES itself; GRPO's fallback wrapper must not wrap it."""
    import functools
    import sys

    import torch

    def _made_by(function, factory):
        code = getattr(function, "__code__", None)
        outer = getattr(getattr(factory, "__func__", factory), "__code__", None)
        return code is not None and outer is not None and any(code is c for c in outer.co_consts)

    def _closure(function, name):
        try:
            return function.__closure__[function.__code__.co_freevars.index(name)].cell_contents
        except (AttributeError, IndexError, TypeError, ValueError):
            return None

    parallel = [torch.nn.DataParallel, torch.nn.parallel.DistributedDataParallel]
    for module_name, class_name in (
        ("torch.distributed.fsdp.fully_sharded_data_parallel", "FullyShardedDataParallel"),
        ("deepspeed.runtime.engine", "DeepSpeedEngine"),
    ):
        cls = getattr(sys.modules.get(module_name), class_name, None)
        if isinstance(cls, type):
            parallel.append(cls)
    target = model
    for _ in range(8):
        if not isinstance(target, tuple(parallel)) or "forward" in vars(target):
            break
        target = getattr(target, "module", None)
    if target is None:
        return False
    # Must pick the head owner as _grpo_hidden_states_wrap_target does.
    get_base_model = getattr(target, "get_base_model", None)
    base_model = None
    if callable(get_base_model):
        try:
            base_model = get_base_model()
        except Exception:
            base_model = None
    if base_model is not None and base_model is not target:
        target = base_model
    else:
        for attr in ("base_model", "model"):
            child = getattr(target, attr, None)
            if child is None or child is target or not hasattr(child, "forward"):
                continue
            try:
                owns_head = child.get_output_embeddings() is not None
            except Exception:
                owns_head = False
            if owns_head:
                target = child
                break

    marker = "__UNSLOTH_SUPPORTS_RETURN_HIDDEN_STATES__"
    gate = getattr(sys.modules.get("unsloth.models.llama"), "_gated_method", None)
    hooks = sys.modules.get("accelerate.hooks")
    operations = sys.modules.get("accelerate.utils.operations")
    autocast = sys.modules.get("torch.amp.autocast_mode")
    owner = target
    forward = getattr(target, "forward", None)
    for _ in range(8):
        if hasattr(forward, "__func__") and getattr(forward, "__self__", None) is not None:
            owner = forward.__self__
            forward = forward.__func__
        if forward is None or getattr(
            forward, "_unsloth_grpo_hidden_states_forward_wrapped", False
        ):
            return False
        if getattr(forward, marker, None) is forward:
            return True
        # An Unsloth wrapper names the forward it calls unchanged, keyed on itself so a copy does not count.
        delegate = getattr(forward, "_unsloth_forward_delegate", None)
        code = getattr(forward, "__code__", None)
        if isinstance(delegate, tuple) and len(delegate) == 2 and delegate[0] is forward:
            forward = delegate[1]
        elif (
            code is not None
            and code.co_name == "_fused_forward"
            and "original_forward" in code.co_freevars
            and code.co_filename.replace("\\", "/").endswith("trl/trainer/utils.py")
        ):
            # TRL >= 1.15 add_fused_lm_head: without fused_lm_head = True it calls the forward it replaced.
            forward = _closure(forward, "original_forward")
        elif gate is not None and _made_by(forward, gate):
            if not getattr(owner, "_unsloth_fast_path", False):
                return False
            forward = _closure(forward, "fast")
        elif (
            isinstance(forward, functools.partial)
            and forward.args
            and _made_by(forward.func, getattr(hooks, "add_hook_to_module", None))
        ):
            owner = forward.args[0]
            forward = getattr(owner, "_old_forward", None)
        elif _made_by(forward, getattr(operations, "convert_outputs_to_fp32", None)):
            converter = _closure(forward, "model_forward")
            if type(converter) is not getattr(operations, "ConvertOutputsToFp32", None):
                return False
            forward = converter.model_forward
        elif _made_by(forward, getattr(autocast, "autocast_decorator", None)):
            forward = _closure(forward, "func")
        else:
            return False
    return False

def _unsloth_grpo_hidden_states_signal(model):
    """Whether the forward honours UNSLOTH_RETURN_HIDDEN_STATES; None when no marker is present."""
    candidates = []
    pending = [model]
    while pending and len(candidates) < 8:
        candidate = pending.pop(0)
        if candidate is None or any(candidate is seen for seen in candidates):
            continue
        candidates.append(candidate)
        get_base_model = getattr(candidate, "get_base_model", None)
        if callable(get_base_model):
            try:
                pending.append(get_base_model())
            except Exception:
                pass
        for _attr in ("module", "base_model", "model"):
            child = getattr(candidate, _attr, None)
            if child is not None and hasattr(child, "forward"):
                pending.append(child)
    for candidate in candidates:
        if getattr(candidate, "__UNSLOTH_SUPPORTS_RETURN_HIDDEN_STATES__", False):
            return True
        if getattr(type(candidate), "__UNSLOTH_SUPPORTS_RETURN_HIDDEN_STATES__", False):
            return True
    if any(
        getattr(candidate, "_unsloth_grpo_hidden_states_forward_wrapped", False)
        for candidate in candidates
    ):
        # The wrapper honours the flag unless it recorded that this call could not.
        if any(
            hasattr(candidate, "_unsloth_grpo_hidden_states_degraded") for candidate in candidates
        ):
            return not any(
                getattr(candidate, "_unsloth_grpo_hidden_states_degraded", False)
                for candidate in candidates
            )
        # An older unsloth/models/rl.py sets only this warn-once flag, not the per-call attribute.
        return not any(
            getattr(candidate, "_unsloth_grpo_hidden_states_warning_issued", False)
            for candidate in candidates
        )
    # Must follow the wrapper's per-call status, which describes the forward that just ran.
    if _unsloth_forward_returns_hidden_states(model):
        return True
    return None

def _unsloth_get_mm_token_id(processing_class, attr_name, token):
    tokenizer = getattr(processing_class, "tokenizer", processing_class)
    token_id = getattr(processing_class, attr_name, None)
    if token_id is None:
        token_id = getattr(tokenizer, attr_name, None)

    convert_tokens_to_ids = getattr(tokenizer, "convert_tokens_to_ids", None)
    if token_id is None and convert_tokens_to_ids is not None:
        token_id = convert_tokens_to_ids(token)

    if type(token_id) is int and token_id >= 0:
        if token_id != getattr(tokenizer, "unk_token_id", None):
            return token_id
    return None

def _unsloth_fix_mm_token_type_ids(
    processing_class, input_ids, mm_token_type_ids = None, completion_ids = None
):
    image_token_id = _unsloth_get_mm_token_id(
        processing_class, "image_token_id", "<|image_pad|>"
    )
    video_token_id = _unsloth_get_mm_token_id(
        processing_class, "video_token_id", "<|video_pad|>"
    )

    if image_token_id is not None or video_token_id is not None:
        rebuilt = input_ids.new_zeros(input_ids.shape)
        if image_token_id is not None:
            rebuilt = rebuilt.masked_fill(input_ids == image_token_id, 1)
        if video_token_id is not None:
            rebuilt = rebuilt.masked_fill(input_ids == video_token_id, 2)
        return rebuilt

    if (
        mm_token_type_ids is not None
        and completion_ids is not None
        and mm_token_type_ids.shape[0] == input_ids.shape[0]
        and mm_token_type_ids.shape[1] + completion_ids.shape[1] == input_ids.shape[1]
    ):
        return torch.cat(
            [mm_token_type_ids, mm_token_type_ids.new_zeros(completion_ids.shape)],
            dim = 1,
        )
    return mm_token_type_ids

def _unsloth_grpo_completion_limit(trainer):
    args = getattr(trainer, "args", None)
    limit = getattr(trainer, "max_completion_length", getattr(args, "max_completion_length", None))
    # Tools have a separate total budget and custom rollouts may not use generation_config.
    if getattr(trainer, "rollout_func", None) is not None or getattr(trainer, "tools", None):
        return "max_completion_length", limit
    generation_kwargs = getattr(args, "generation_kwargs", None) or {}
    if getattr(trainer, "use_vllm", False):
        # TRL's vLLM routes apply generation_kwargs over max_tokens = max_completion_length.
        key = "max_tokens"
        cap = generation_kwargs.get(key, None)
    else:
        key = "max_new_tokens"
        cap = getattr(getattr(trainer, "generation_config", None), "max_new_tokens", None)
    if key in generation_kwargs and isinstance(cap, int) and not isinstance(cap, bool) and cap > 0:
        return f"generation_kwargs['{key}']", cap
    return "max_completion_length", limit

def _unsloth_grpo_is_truncated(trainer, completion_ids, prompt_ids, eos_and_pad):
    """Stop-string endings lack EOS but are not truncated; vLLM also caps prompt + completion at max_model_len."""
    _, limit = _unsloth_grpo_completion_limit(trainer)
    # Without stop strings, a short native result that lacks EOS can only have run out of max_time.
    generation = getattr(trainer, "generation_config", None)
    timed = (
        getattr(generation, "max_time", None) is not None
        and not getattr(generation, "stop_strings", None)
        and not getattr(trainer, "use_vllm", False)
        and not getattr(trainer, "use_transformers_continuous_batching", False)
        and not getattr(trainer, "use_transformers_paged", False)
        and getattr(trainer, "rollout_func", None) is None
        and not getattr(trainer, "tools", None)
    )
    if timed:
        # eos_token_id in generation_kwargs also stops generate, but TRL 1.20 leaves it out of eos_and_pad.
        stops = getattr(generation, "eos_token_id", None)
        eos_and_pad = [*eos_and_pad, *(stops if isinstance(stops, (list, tuple)) else [stops])]
    max_model_len = None
    if getattr(trainer, "use_vllm", False):
        llm = getattr(trainer, "llm", None)
        if llm is None:
            llm = getattr(getattr(trainer, "vllm_generation", None), "llm", None)
        engine = getattr(llm, "llm_engine", None)
        model_config = getattr(engine, "model_config", None)
        if model_config is None:
            model_config = getattr(getattr(engine, "vllm_config", None), "model_config", None)
        max_model_len = getattr(model_config, "max_model_len", None)
        if model_config is None:
            # Server mode: only rank 0 holds a client, so use the args URL; older TRL servers lack /v1/models.
            args = getattr(trainer, "args", None)
            max_model_len = getattr(trainer, "_unsloth_server_max_model_len", False)
            if max_model_len is False:
                max_model_len = None
                try:
                    import requests

                    url = getattr(args, "vllm_server_base_url", None) or (
                        f"http://{args.vllm_server_host}:{args.vllm_server_port}"
                    )
                    response = requests.get(f"{url.rstrip('/')}/v1/models", timeout = 10)
                    if response.status_code == 200:
                        max_model_len = response.json()["data"][0]["max_model_len"]
                except Exception:
                    pass
                trainer._unsloth_server_max_model_len = max_model_len
            if not isinstance(max_model_len, int) or max_model_len <= 0:
                max_model_len = getattr(args, "vllm_max_model_length", None)
            # vLLM reads -1 as "auto"; the resolved server value is unknown here.
            if not isinstance(max_model_len, int) or max_model_len <= 0:
                config = getattr(getattr(trainer, "model", None), "config", None)
                get_text_config = getattr(config, "get_text_config", None)
                if callable(get_text_config):
                    config = get_text_config()
                elif getattr(config, "text_config", None) is not None:
                    config = config.text_config
                max_model_len = getattr(config, "max_position_embeddings", None)
        if not isinstance(max_model_len, int) or isinstance(max_model_len, bool):
            max_model_len = None
    if (
        max_model_len is not None
        and isinstance(prompt_ids, (list, tuple))
        and len(prompt_ids) == len(completion_ids)
    ):
        prompt_lengths = [len(ids) for ids in prompt_ids]
    else:
        prompt_lengths = None
    tail_cut = None
    if getattr(trainer, "_unsloth_tail_cut_rows", None):
        from unsloth.models._rollout_tail_cut import cut_row_flags
        tail_cut = cut_row_flags(trainer, completion_ids)
    is_truncated = []
    for i, ids in enumerate(completion_ids):
        if tail_cut is not None and tail_cut[i]:
            is_truncated.append(True)
        elif len(ids) == 0:
            # Without this branch, ids[-1] raises on one rank and desyncs.
            is_truncated.append(False)
        elif ids[-1] in eos_and_pad:
            is_truncated.append(False)
        elif timed or limit is None or len(ids) >= limit:
            is_truncated.append(True)
        else:
            is_truncated.append(
                prompt_lengths is not None and prompt_lengths[i] + len(ids) >= max_model_len
            )
    return is_truncated

def _unsloth_rollout_scope(trainer):
    """Fold the adapter once per tool-calling rollout, since weights do not change between turns."""
    import contextlib
    import os

    if os.environ.get("UNSLOTH_VLLM_ROLLOUT_SCOPE", "1").strip().lower() in (
        "0",
        "false",
        "no",
        "off",
    ):
        return contextlib.nullcontext()
    # A custom rollout_func may run the training model, which must not see the fold.
    if not getattr(trainer, "use_vllm", False) or not getattr(trainer, "tools", None):
        return contextlib.nullcontext()
    if getattr(trainer, "rollout_func", None) is not None:
        return contextlib.nullcontext()
    # The held fold keeps the merged-rollout lock, so an async tool calling vLLM would deadlock.
    import inspect

    async_tools = any(bool(d) for d in (getattr(trainer, "_async_tool_dicts", None) or ())) or any(
        inspect.iscoroutinefunction(t) for t in (getattr(trainer, "tools", None) or ())
    )
    if async_tools:
        return contextlib.nullcontext()
    llm = getattr(getattr(trainer, "vllm_generation", None), "llm", None)
    if llm is None:
        llm = getattr(trainer, "llm", None)
    if llm is None or not getattr(llm, "shared_weights", False):
        return contextlib.nullcontext()
    try:
        from unsloth_zoo.vllm_utils import vllm_rollout_scope
    except ImportError:
        return contextlib.nullcontext()
    return vllm_rollout_scope(llm)

def _unsloth_tail_cut_scope(trainer):
    import contextlib
    import os

    if os.environ.get("UNSLOTH_ROLLOUT_TAIL_CUT", "").strip().lower() in (
        "",
        "0",
        "false",
        "no",
        "off",
    ):
        trainer._unsloth_tail_cut_rows = None
        return contextlib.nullcontext()
    from unsloth.models._rollout_tail_cut import rollout_tail_cut_scope

    return rollout_tail_cut_scope(trainer)

def _unsloth_rollout_sleep_scope(trainer):
    """TRL <= 1.20 sleeps a standby engine after every tool turn: sleep once per rollout."""
    from unsloth.models._grpo_tool_loop import rollout_sleep_scope
    return rollout_sleep_scope(trainer)

def _unsloth_grpo_accumulation_steps(trainer):
    """Return 1 in eval: Trainer never clears current_gradient_accumulation_steps, which would shrink eval_loss."""
    model = getattr(trainer, "model", None)
    if model is not None and not getattr(model, "training", True):
        return 1
    return getattr(trainer, "current_gradient_accumulation_steps", 1)

def _unsloth_grpo_is_metric_values(delta, flat_is_ratio, mask, sequence_level):
    # Inputs are zero-filled outside the mask; TRL reduces over masked tokens only, else min ratio reads 0.
    if mask is None or delta.shape != mask.shape or flat_is_ratio.shape != mask.shape:
        return delta.reshape(-1), flat_is_ratio.reshape(-1)
    keep = mask.to(torch.bool)
    # nan = token not scored (skipped zero-advantage row); left out, as TRL does.
    scored = ~torch.isnan(delta)
    if not sequence_level:
        keep = keep & scored
        return delta[keep], flat_is_ratio[keep]
    # A row with no kept tokens is exp(0) = 1, as in TRL.
    counts = keep.sum(dim = -1)
    per_row = torch.where(
        counts > 0,
        (flat_is_ratio * keep).sum(dim = -1) / counts.clamp(min = 1),
        torch.ones_like(counts, dtype = flat_is_ratio.dtype),
    )
    return delta[keep & scored], per_row[scored.all(dim = -1)]

def _unsloth_grpo_is_sequence_level(args_mode):
    # True if the mode uses one IS ratio per sequence; env override as in unsloth_zoo's grpo_accumulated_loss.
    import os as _os
    mode = _os.environ.get("UNSLOTH_GRPO_VLLM_IS_MODE", "") or args_mode or "token_truncate"
    return str(mode).startswith(("sequence_", "geometric_"))

def _unsloth_grpo_nanmin(tensor):
    # Sync-free trl nanmin: all-NaN still returns NaN.
    is_nan = torch.isnan(tensor)
    smallest = torch.where(is_nan, float("inf"), tensor).min()
    return torch.where(is_nan.all(), float("nan"), smallest)

def _unsloth_grpo_nanmax(tensor):
    is_nan = torch.isnan(tensor)
    largest = torch.where(is_nan, float("-inf"), tensor).max()
    return torch.where(is_nan.all(), float("nan"), largest)

def _unsloth_grpo_flush_metrics(trainer):
    # float32 holds fp16 / bf16 / fp32 exactly and avoids float64 on FP64-less XPUs.
    pending = trainer.__dict__.get("_unsloth_pending_metrics")
    if not pending:
        return
    trainer._unsloth_pending_metrics = []
    by_key = {}
    for i, (_, value) in enumerate(pending):
        if value.dtype == torch.float64 or not value.is_floating_point():
            dtype = value.dtype if value.dtype == torch.float64 else torch.int64
        else:
            dtype = torch.float32
        by_key.setdefault((value.device, dtype), []).append(i)
    values = [None] * len(pending)
    for (_, dtype), idx in by_key.items():
        host = torch.stack([pending[i][1].reshape(()).to(dtype) for i in idx]).tolist()
        for i, v in zip(idx, host):
            values[i] = v
    for (target, _), v in zip(pending, values):
        target.append(v)

def _unsloth_grpo_defer_metric(trainer, target, value):
    # Values are read once per log to avoid one device sync per metric.
    if not torch.is_tensor(value):
        target.append(value)
        return
    pending = trainer.__dict__.get("_unsloth_pending_metrics")
    if pending is None:
        pending = trainer._unsloth_pending_metrics = []
        _instance_log = trainer.__dict__.get("log")
        # A strong ref from trainer.__dict__ would be a reference cycle keeping the trainer alive.
        import weakref

        try:
            _trainer_ref = weakref.ref(trainer)
        except TypeError:
            _trainer_ref = lambda: trainer  # noqa: E731  objects without weakref support

        def log(*args, **kwargs):
            owner = _trainer_ref()
            _unsloth_grpo_flush_metrics(owner)
            if _instance_log is not None:
                return _instance_log(*args, **kwargs)
            return type(owner).log(owner, *args, **kwargs)

        trainer.log = log
    pending.append((target, value.detach()))
    if len(pending) >= 4096:
        _unsloth_grpo_flush_metrics(trainer)

def _unsloth_grpo_sample_weight_mode():
    import os

    exclude = os.environ.get("UNSLOTH_GRPO_ZERO_VARIANCE_EXCLUDE", "0") == "1"
    aggregation = os.environ.get("UNSLOTH_GRPO_LOSS_AGGREGATION", "").strip().lower()
    if aggregation not in ("", "prompt"):
        raise ValueError(
            f"Unsloth: UNSLOTH_GRPO_LOSS_AGGREGATION must be 'prompt' or unset, got {aggregation}."
        )
    if not exclude and aggregation != "prompt":
        return None
    return exclude, aggregation == "prompt"

def _unsloth_grpo_rollout_logps_as_old(
    trainer,
    sampling_per_token_logps,
    completion_mask,
    tool_mask = None,
):
    """Opt-in: rollout logprobs as pi_old; the PPO clip is the correction, so no vLLM IS weight (verl bypass_mode)."""
    import os

    if os.environ.get("UNSLOTH_GRPO_ROLLOUT_LOGPROBS_AS_OLD", "0") != "1":
        return False

    def _skip(reason):
        trainer._unsloth_rollout_logps_as_old_fallbacks = (
            getattr(trainer, "_unsloth_rollout_logps_as_old_fallbacks", 0) + 1
        )
        warned = getattr(trainer, "_unsloth_rollout_logps_as_old_warned", None)
        if not isinstance(warned, set):
            warned = set()
            trainer._unsloth_rollout_logps_as_old_warned = warned
        if reason not in warned:
            warned.add(reason)
            import warnings
            warnings.warn(
                f"Unsloth: UNSLOTH_GRPO_ROLLOUT_LOGPROBS_AS_OLD=1 is not applied to this batch: "
                f"{reason}. The trainer scores pi_old itself instead.",
                stacklevel = 2,
            )
        return False

    from unsloth.models._grpo_subclass_loss import grpo_subclass_compute_loss

    reason = None
    if sampling_per_token_logps is None:
        reason = "there are no rollout logprobs (needs use_vllm=True or a rollout_func)"
    elif grpo_subclass_compute_loss(trainer) is not None:
        reason = f"{type(trainer).__name__} overrides _compute_loss, which reads TRL's old_per_token_logps"
    elif getattr(trainer, "loss_type", getattr(trainer.args, "loss_type", None)) == "vespo":
        reason = "loss_type='vespo' weights by the vLLM importance ratio itself"
    elif not hasattr(trainer.args, "loss_type"):
        reason = "this TRL version predates loss_type"
    else:
        try:
            from unsloth_zoo.rl_replacements import grpo_rollout_logps_as_old  # noqa: F401
        except Exception:
            reason = "it needs a newer unsloth_zoo: pip install -U unsloth_zoo"
    if reason is None:
        loss_mask = completion_mask.to(torch.bool)
        if tool_mask is not None:
            loss_mask = loss_mask & tool_mask.to(device = loss_mask.device, dtype = torch.bool)
        if not bool(torch.isfinite(sampling_per_token_logps[loss_mask]).all()):
            reason = "some rollout logprobs on loss tokens are not finite"
    accelerator = getattr(trainer, "accelerator", None)
    if getattr(accelerator, "num_processes", 1) > 1:
        # Reduce on every rank before any returns: under FSDP / ZeRO-3 the fallback forward is collective.
        eligible = torch.tensor(
            [int(reason is None)], dtype = torch.int32, device = completion_mask.device
        )
        if not bool(accelerator.gather(eligible).min()) and reason is None:
            reason = "another process cannot use its rollout logprobs for this batch"
    if reason is not None:
        return _skip(reason)
    trainer._unsloth_rollout_logps_as_old_batches = (
        getattr(trainer, "_unsloth_rollout_logps_as_old_batches", 0) + 1
    )
    return True

def _unsloth_grpo_old_logps_from_new(trainer):
    """Skip TRL's old-policy forward under vLLM IS when generation is aligned to the optimizer step:
    pi_old is then the policy the loss scores (TRL uses per_token_logps.detach() too). Not with a
    stochastic forward (dropout, NEFTune), where two passes score different policies."""
    import os
    from unsloth.models._grpo_subclass_loss import grpo_subclass_compute_loss

    if grpo_subclass_compute_loss(trainer) is not None:
        # A subclass _compute_loss reads TRL's old_per_token_logps, not Unsloth's markers: let TRL score pi_old.
        return False

    if os.environ.get("UNSLOTH_GRPO_OLD_LOGPS_FROM_POLICY", "1") == "0":
        return False
    if not (
        getattr(trainer, "use_vllm", False)
        and getattr(trainer, "vllm_importance_sampling_correction", False)
    ):
        return False
    try:
        generate_every = int(trainer.args.steps_per_generation) * int(trainer.num_iterations)
        if (
            generate_every <= 0
            or int(trainer.args.gradient_accumulation_steps) % generate_every != 0
        ):
            return False
    except Exception:
        return False
    supported = getattr(trainer, "_unsloth_old_logps_from_new_ok", None)
    if supported is None:
        try:
            from unsloth_zoo.rl_replacements import grpo_old_logps_from_new  # noqa: F401
            from unsloth_zoo.rl_replacements import grpo_policy_is_stochastic
            supported = not (
                grpo_policy_is_stochastic(getattr(trainer, "model", None))
                or getattr(trainer.args, "neftune_noise_alpha", None)
            )
        except Exception:
            supported = False
        trainer._unsloth_old_logps_from_new_ok = supported
    if supported:
        trainer._unsloth_old_logps_from_new_batches = (
            getattr(trainer, "_unsloth_old_logps_from_new_batches", 0) + 1
        )
    return supported

def _unsloth_grpo_old_logps_store(trainer):
    """num_iterations > 1, generation aligned to an optimizer step: the first loss pass of each micro-batch
    scores the rollout policy (pi_old), so reuse it."""
    import os
    from unsloth.models._grpo_subclass_loss import grpo_subclass_compute_loss

    if grpo_subclass_compute_loss(trainer) is not None:
        # A subclass _compute_loss reads TRL's old_per_token_logps, not Unsloth's markers: let TRL score pi_old.
        return False

    if os.environ.get("UNSLOTH_GRPO_OLD_LOGPS_FROM_POLICY", "1") == "0":
        return False
    try:
        accumulation = int(trainer.args.gradient_accumulation_steps)
        steps_per_generation = int(trainer.args.steps_per_generation)
        generate_every = steps_per_generation * int(trainer.num_iterations)
        if (
            int(trainer.num_iterations) <= 1
            or accumulation <= 0
            or steps_per_generation > accumulation
            or generate_every % accumulation != 0
            or accumulation % generate_every == 0
        ):
            return False
    except Exception:
        return False
    supported = getattr(trainer, "_unsloth_old_logps_store_ok", None)
    if supported is None:
        try:
            from unsloth_zoo.rl_replacements import grpo_old_logps_store  # noqa: F401
            from unsloth_zoo.rl_replacements import grpo_policy_is_stochastic
            supported = not (
                grpo_policy_is_stochastic(getattr(trainer, "model", None))
                or getattr(trainer.args, "neftune_noise_alpha", None)
            )
        except Exception:
            supported = False
        trainer._unsloth_old_logps_store_ok = supported
    if supported:
        trainer._unsloth_old_logps_store_batches = (
            getattr(trainer, "_unsloth_old_logps_store_batches", 0) + 1
        )
    return supported

def _unsloth_grpo_policy_micro_batches(
    trainer,
    input_ids,
    args,
    kwargs,
    attention_mask = None,
    logits_to_keep = None,
):
    """The loss's micro-batch rows, or None; row order matters: Gemma 3's packed flex attention rounds by row offset."""
    import os
    import torch

    if os.environ.get("UNSLOTH_GRPO_MICRO_BATCH_SCORING", "1").strip().lower() in (
        "0",
        "false",
        "off",
        "no",
    ):
        return None
    if (
        args
        or torch.is_grad_enabled()
        or getattr(trainer, "_unsloth_grpo_micro_batch_scoring", False)
    ):
        return None
    if not torch.is_tensor(input_ids) or input_ids.ndim != 2:
        return None
    model = getattr(trainer, "model", None)
    if model is None or not getattr(model, "training", False):
        return None
    try:
        rows = int(trainer.args.per_device_train_batch_size)
        steps = int(trainer.args.steps_per_generation)
    except Exception:
        return None
    total = int(input_ids.shape[0])
    if rows < 1 or steps < 1 or total != rows * steps:
        return None
    # Image / per-sample extras would need slicing by sample: those batches are scored whole.
    for value in kwargs.values():
        if value is not None and not isinstance(value, (bool, int, float, str)):
            return None
    # The permutation shuffle_sequence_dict draws next, read without advancing the CPU generator.
    state = torch.get_rng_state()
    try:
        order = torch.randperm(total)
    finally:
        torch.set_rng_state(state)
    order = order.to(input_ids.device)
    if getattr(trainer, "_unsloth_grpo_length_sorted", False):
        # TRL >= 1.20 then stably sorts each optimizer step's rows by completion length (_prepare_inputs).
        if attention_mask is None or not isinstance(logits_to_keep, int):
            return None
        try:
            accumulation = int(trainer.args.gradient_accumulation_steps)
            iterations = int(trainer.num_iterations)
            step = int(trainer._step)
        except Exception:
            return None
        lengths = attention_mask[:, -logits_to_keep:].sum(dim = 1)[order]
        batch_index = torch.arange(total, device = lengths.device) // rows
        start = step - step % (steps * iterations)
        optimizer_steps = sum(
            (start + i * steps + batch_index) // accumulation for i in range(iterations)
        )
        keys = optimizer_steps * (logits_to_keep + 1) + lengths
        order = order[keys.argsort(stable = True).to(order.device)]
    return [order[start : start + rows] for start in range(0, total, rows)]

def _unsloth_grpo_score_micro_batches(
    trainer,
    model,
    input_ids,
    attention_mask,
    logits_to_keep,
    batch_size,
    compute_entropy,
    row_groups,
    kwargs,
    max_left_pad,
):
    outputs = []
    excesses = []
    # TRL >= 1.20 drops each micro-batch's trailing all-padding completion columns before the loss.
    trims = getattr(trainer, "_unsloth_grpo_length_sorted", False)
    multiple = getattr(trainer, "pad_to_multiple_of", None) if trims else None
    trainer._unsloth_grpo_micro_batch_scoring = True
    trainer._unsloth_grpo_micro_batch_left_pad = int(max_left_pad)
    try:
        for rows in row_groups:
            ids, mask, keep = input_ids[rows], attention_mask[rows], logits_to_keep
            if trims:
                used = mask[:, -logits_to_keep:].any(dim = 0).nonzero()
                keep = int(used[-1]) + 1 if len(used) else 1
                if isinstance(multiple, int) and multiple > 0:
                    keep = -(-keep // multiple) * multiple
                keep = min(keep, logits_to_keep)
                if keep < logits_to_keep:
                    ids = ids[:, : ids.shape[1] - (logits_to_keep - keep)]
                    mask = mask[:, : mask.shape[1] - (logits_to_keep - keep)]
            excesses.append(logits_to_keep - keep)
            outputs.append(
                trainer._get_per_token_logps_and_entropies(
                    model,
                    ids,
                    mask,
                    keep,
                    batch_size,
                    compute_entropy,
                    False,
                    **kwargs,
                )
            )
    finally:
        trainer._unsloth_grpo_micro_batch_scoring = False
        trainer._unsloth_grpo_micro_batch_left_pad = None

    def _merge(parts):
        if any(part is None for part in parts):
            return None
        merged = parts[0].new_zeros(
            (input_ids.shape[0], parts[0].shape[1] + excesses[0]) + tuple(parts[0].shape[2:])
        )
        for rows, part in zip(row_groups, parts):
            # A trimmed micro-batch's window ends `excess` padding columns early; TRL drops those before the loss.
            merged[rows, : part.shape[1]] = part
        return merged

    trainer._unsloth_grpo_micro_batch_scored = (
        getattr(trainer, "_unsloth_grpo_micro_batch_scored", 0) + 1
    )
    merged = [_merge([out[0] for out in outputs]), _merge([out[1] for out in outputs])]
    return tuple(merged + list(outputs[0][2:]))

def _unsloth_trl_masks_unscorable():
    try:
        import trl
        from packaging.version import Version
        return Version(trl.__version__) >= Version("1.6.0")
    except Exception:
        return True

def _unsloth_grpo_zero_constant_objectives(grouped, reward_k):
    """Zero objectives equal within a group (NaN stays): float32 mean residue over a tiny std becomes an advantage."""
    missing = torch.isnan(grouped)
    largest = grouped.masked_fill(missing, -float("inf")).amax(dim = 1, keepdim = True)
    smallest = grouped.masked_fill(missing, float("inf")).amin(dim = 1, keepdim = True)
    constant = (largest == smallest) & ~missing
    return reward_k.masked_fill(constant.view_as(reward_k), 0.0)

def _unsloth_grpo_sample_weight(
    trainer, mode, rewards_per_func, completion_mask, tool_mask, process_slice
):
    """Per-completion loss weights normalised over all processes, None when off. ScaleRL (arXiv 2510.13786)."""
    settings = _unsloth_grpo_sample_weight_mode()
    if settings is None or mode != "train":
        return None
    from unsloth.models._grpo_subclass_loss import grpo_subclass_compute_loss

    if grpo_subclass_compute_loss(trainer) is not None:
        # The weights feed only the fused GRPO loss: do not log exclusions a subclass objective never applies.
        if not getattr(trainer, "_unsloth_sample_weight_warned", False):
            import warnings
            warnings.warn(
                "Unsloth: UNSLOTH_GRPO_ZERO_VARIANCE_EXCLUDE / UNSLOTH_GRPO_LOSS_AGGREGATION need the fused GRPO "
                f"loss; {type(trainer).__name__} supplies its own _compute_loss, so they are ignored.",
                stacklevel = 2,
            )
            trainer._unsloth_sample_weight_warned = True
        return None
    exclude, prompt_level = settings
    loss_type = getattr(trainer, "loss_type", getattr(trainer.args, "loss_type", None))
    if (prompt_level and loss_type == "luspo") or (
        not prompt_level and loss_type not in ("bnpo", "dapo", "cispo", "vespo")
    ):
        if not getattr(trainer, "_unsloth_sample_weight_warned", False):
            import warnings
            warnings.warn(
                f"Unsloth: zero-variance exclusion alone needs a token-normalised loss_type "
                f"(bnpo, dapo, cispo, vespo) and prompt-level aggregation does not support "
                f"luspo; ignored for loss_type={loss_type}.",
                stacklevel = 2,
            )
            trainer._unsloth_sample_weight_warned = True
        return None
    num_generations = trainer.num_generations
    loss_mask = completion_mask if tool_mask is None else completion_mask * tool_mask
    lengths = trainer.accelerator.gather(loss_mask.sum(dim = 1).to(torch.float32))

    def nan_variance(x, dim):
        # TRL's nanstd squared: Bessel corrected, nan (never "zero") with fewer than two values.
        centred = x - torch.nanmean(x, dim = dim, keepdim = True)
        count = (~torch.isnan(x)).sum(dim = dim, keepdim = True)
        variance = torch.nansum(centred * centred, dim = dim, keepdim = True) / (count - 1).clamp(min = 1)
        return torch.where(count > 1, variance, torch.full_like(variance, torch.nan))

    weights = trainer.reward_weights.to(rewards_per_func.device).unsqueeze(0)
    if getattr(trainer, "multi_objective_aggregation", None) == "normalize_then_sum":
        # TRL normalises each reward function within its group before the weighted sum.
        grouped = rewards_per_func.view(-1, num_generations, rewards_per_func.shape[1])
        per_func = (grouped - torch.nanmean(grouped, dim = 1, keepdim = True)) / (
            nan_variance(grouped, 1).sqrt() + 1e-4
        )
        per_func = _unsloth_grpo_zero_constant_objectives(grouped, per_func)
        rewards = (per_func.view_as(rewards_per_func) * weights).nansum(dim = 1)
    else:
        rewards = (rewards_per_func * weights).nansum(dim = 1)
    if _unsloth_trl_masks_unscorable():
        # TRL >= 1.6 leaves a completion no reward function scored out of its group's statistics; older TRL scores it 0.
        rewards[torch.isnan(rewards_per_func).all(dim = 1)] = torch.nan
    grouped = rewards.view(-1, num_generations)
    if exclude:
        grouped = _unsloth_grpo_zero_constant_objectives(grouped, grouped)
        variance = nan_variance(grouped, 1).squeeze(1)
        # nan, fewer than two scored completions, is dropped: TRL gives such a group no advantage.
        group_keep = variance.sqrt() > 1e-8
    else:
        group_keep = torch.ones(grouped.shape[0], dtype = torch.bool, device = grouped.device)
    keep = group_keep.repeat_interleave(num_generations).to(torch.float32).to(lengths.device)
    if prompt_level:
        group_tokens = (lengths * keep).view(-1, num_generations).sum(dim = 1)
        # Counting all-masked groups would shrink every active group's gradient.
        active = group_tokens > 0
        groups = active.sum().to(torch.float32).clamp(min = 1.0)
        keep = keep * active.repeat_interleave(num_generations).to(keep.dtype)
        weight = keep / (group_tokens.clamp(min = 1.0).repeat_interleave(num_generations) * groups)
    else:
        weight = keep / (lengths * keep).sum().clamp(min = 1.0)
    trainer._metrics[mode]["frac_reward_zero_std_excluded"].append(
        float(1.0 - group_keep.float().mean()) if exclude else 0.0
    )
    return weight[process_slice].to(completion_mask.device)

def _unsloth_grpo_npr_settings():
    """ScaleRL No-Positive-Resampling (arXiv 2510.13786), opt-in: (pass_reward, pass_rate), or None when off."""
    import os

    if os.environ.get("UNSLOTH_GRPO_NO_POSITIVE_RESAMPLING", "0").strip().lower() not in (
        "1",
        "true",
        "on",
        "yes",
    ):
        return None
    pass_reward = float(os.environ.get("UNSLOTH_GRPO_NPR_PASS_REWARD", "1.0"))
    pass_rate = float(os.environ.get("UNSLOTH_GRPO_NPR_PASS_RATE", "0.9"))
    if not 0.0 < pass_rate <= 1.0:
        raise ValueError(f"Unsloth: UNSLOTH_GRPO_NPR_PASS_RATE must be in (0, 1], got {pass_rate}.")
    return pass_reward, pass_rate

def _unsloth_grpo_npr_key(row):
    import hashlib

    if not isinstance(row, dict):
        return hashlib.sha1(repr(row).encode("utf-8", "surrogatepass")).hexdigest()
    media = set()

    def visit(value):
        if isinstance(value, (list, tuple)):
            for item in value:
                visit(item)
        elif isinstance(value, dict):
            for item in value.values():
                visit(item)
        elif hasattr(value, "tobytes") and (hasattr(value, "size") or hasattr(value, "shape")):
            # PIL images, numpy arrays, tensors: hash the content, never the repr (it holds an address).
            if hasattr(value, "detach"):
                value = value.detach().cpu().contiguous().numpy()
            digest = hashlib.sha1(value.tobytes())
            digest.update(
                repr(
                    (
                        getattr(value, "mode", None),
                        getattr(value, "size", None),
                        getattr(value, "shape", None),
                    )
                ).encode()
            )
            media.add(digest.hexdigest())

    scalars = []
    for name in sorted(row):
        value = row[name]
        if name != "prompt" and isinstance(value, (str, int, float, bool)):
            scalars.append((name, value))
        elif name not in ("prompt", "image", "images") and isinstance(value, (dict, list, tuple)):
            import json
            try:
                encoded = json.dumps(value, sort_keys = True, separators = (",", ":"))
            except (TypeError, ValueError):
                pass  # Opaque objects have no stable repr; visit below still hashes their media.
            else:
                # The "json" tag keeps this apart from a string column holding the same text.
                scalars.append((name, "json", encoded))
        visit(value)
    prompt = row.get("prompt", None)
    text = repr((_unsloth_grpo_npr_text(prompt), scalars, sorted(media)))
    return hashlib.sha1(text.encode("utf-8", "surrogatepass")).hexdigest()

def _unsloth_grpo_npr_text(value):
    # The prompt without its media, which is hashed separately.
    if isinstance(value, (list, tuple)):
        return [_unsloth_grpo_npr_text(item) for item in value]
    if isinstance(value, dict):
        return {name: _unsloth_grpo_npr_text(item) for name, item in sorted(value.items())}
    if hasattr(value, "tobytes") and (hasattr(value, "size") or hasattr(value, "shape")):
        return "<media>"
    return value

def _unsloth_grpo_npr_row_keys(inputs):
    """Take the keys on entry: TRL edits prompts in place before scoring, but the sampler hashes untouched rows."""
    if _unsloth_grpo_npr_settings() is None:
        return None
    return [_unsloth_grpo_npr_key(x) for x in inputs]

def _unsloth_grpo_npr_record(trainer, mode, keys, rewards_per_func):
    """Accumulate each prompt's (passes, attempts), gathered over processes so all ranks drop the same prompts."""
    settings = _unsloth_grpo_npr_settings()
    if settings is None or mode != "train" or keys is None:
        return
    pass_reward, pass_rate = settings
    num_generations = int(trainer.num_generations)
    if getattr(trainer.accelerator, "num_processes", 1) > 1:
        from accelerate.utils import gather_object
        keys = gather_object(keys)
    weights = trainer.reward_weights.to(rewards_per_func.device).unsqueeze(0)
    rewards = (rewards_per_func * weights).nansum(dim = 1)
    # A completion no reward function scored is not an attempt.
    scored = ~torch.isnan(rewards_per_func).all(dim = 1)
    passed = ((rewards >= pass_reward) & scored).float().cpu()
    scored = scored.float().cpu()
    if len(keys) != passed.numel() or passed.numel() % num_generations != 0:
        return
    stats = trainer.__dict__.setdefault("_unsloth_npr_stats", {})
    solved = trainer.__dict__.setdefault("_unsloth_npr_solved", set())
    passed = passed.view(-1, num_generations).sum(dim = 1).tolist()
    scored = scored.view(-1, num_generations).sum(dim = 1).tolist()
    for group, (p, n) in enumerate(zip(passed, scored)):
        key = keys[group * num_generations]
        passes, attempts = stats.get(key, (0.0, 0.0))
        passes, attempts = passes + p, attempts + n
        stats[key] = (passes, attempts)
        if attempts > 0 and passes / attempts >= pass_rate:
            solved.add(key)
    trainer._metrics[mode]["npr/solved_prompts"].append(float(len(solved)))
    trainer._metrics[mode]["npr/batch_pass_rate"].append(sum(passed) / max(sum(scored), 1.0))

def _unsloth_grpo_npr_sampler(trainer, sampler):
    """Skip solved prompts, keeping TRL's random stream and chunk / repeat layout so groups and ranks stay aligned."""
    if _unsloth_grpo_npr_settings() is None:
        return sampler
    needed = (
        "data_source",
        "mini_repeat_count",
        "batch_size",
        "repeat_count",
        "shuffle",
        "num_samples",
    )
    # TRL creates the generator only when it shuffles.
    if not all(hasattr(sampler, name) for name in needed) or (
        getattr(sampler, "shuffle", False) and not hasattr(sampler, "generator")
    ):
        import warnings
        warnings.warn(
            "Unsloth: UNSLOTH_GRPO_NO_POSITIVE_RESAMPLING needs TRL's RepeatSampler; it is ignored here.",
            stacklevel = 2,
        )
        return sampler
    from unsloth.utils.repeat_sampler import install_npr_checkpointing

    install_npr_checkpointing(trainer)
    base = type(sampler)

    class _UnslothNPRSampler(base):
        def _unsloth_npr_indexes(self):
            previous, rng = trainer.__dict__.pop("_unsloth_npr_replay", (None, None))
            # Prompts solved during this epoch affect only the NEXT permutation.
            solved = (
                trainer.__dict__.get("_unsloth_npr_solved", ()) if previous is None else previous
            )
            solved = frozenset(solved)
            generator = self.generator if self.shuffle else None
            if generator is not None and rng is not None:
                generator.set_state(torch.tensor(rng, dtype = torch.uint8, device = "cpu"))
            start_rng = generator.get_state() if self.shuffle else None
            trainer._unsloth_npr_epoch = (solved, generator, start_rng)
            if self.shuffle:
                indexes = torch.randperm(self.num_samples, generator = self.generator).tolist()
            else:
                indexes = list(range(self.num_samples))
            if not solved:
                return indexes
            keys = self.__dict__.setdefault("_unsloth_npr_keys", {})

            def unsolved(order):
                kept = []
                for index in order:
                    key = keys.get(index, None)
                    if key is None:
                        key = _unsloth_grpo_npr_key(self.data_source[index])
                        keys[index] = key
                    if key not in solved:
                        kept.append(index)
                return kept

            kept = unsolved(indexes)
            trainer.__dict__["_unsloth_npr_dropped"] = len(indexes) - len(kept)
            if not kept:
                if not trainer.__dict__.get("_unsloth_npr_all_solved_warned", False):
                    import warnings
                    warnings.warn(
                        "Unsloth: No-Positive-Resampling marked every prompt solved; sampling all of them again.",
                        stacklevel = 2,
                    )
                    trainer._unsloth_npr_all_solved_warned = True
                return indexes
            # The trainer fixed its epoch count from this length: a shorter epoch would end training before max_steps.
            target = len(indexes)
            if len(kept) < target:
                pool = sorted(kept)
                while len(kept) < target:
                    if self.shuffle:
                        order = torch.randperm(len(pool), generator = self.generator).tolist()
                        kept.extend(pool[j] for j in order)
                    else:
                        kept.extend(pool)
            return kept[:target]

        def __iter__(self):
            indexes = self._unsloth_npr_indexes()
            chunks = [
                indexes[i : i + self.batch_size] for i in range(0, len(indexes), self.batch_size)
            ]
            chunks = [chunk for chunk in chunks if len(chunk) == self.batch_size]
            for chunk in chunks:
                for _ in range(self.repeat_count):
                    for index in chunk:
                        for _ in range(self.mini_repeat_count):
                            yield index

    sampler.__class__ = _UnslothNPRSampler
    return sampler

def _unsloth_grpo_truncation_warn(trainer, mode):
    """Warn above UNSLOTH_GRPO_TRUNCATION_WARN: ScaleRL (arXiv 2510.13786) finds 10-15% truncation destabilises RL."""
    import os

    try:
        threshold = float(os.environ.get("UNSLOTH_GRPO_TRUNCATION_WARN", "0.10"))
    except ValueError:
        threshold = 0.10
    if threshold <= 0 or mode != "train":
        return
    values = trainer._metrics[mode].get("completions/clipped_ratio", None)
    if not values:
        return
    rate = float(values[-1])
    if rate <= threshold:
        return
    step = int(getattr(trainer.state, "global_step", 0))
    limit_name, max_length = _unsloth_grpo_completion_limit(trainer)
    max_time = getattr(getattr(trainer, "generation_config", None), "max_time", None)
    raise_name = limit_name
    if max_time is not None:
        raise_name = f"{limit_name} or generation_kwargs['max_time']"
        max_length = f"{max_length} or generation_kwargs['max_time'] = {max_time}"
    masked = getattr(trainer, "mask_truncated_completions", None)
    if masked is None:
        masked = getattr(trainer.args, "mask_truncated_completions", False)
    from unsloth_zoo.log import logger as _unsloth_logger

    if masked and rate >= 1.0:
        if not trainer.__dict__.get("_unsloth_truncation_all_masked_warned", False):
            trainer._unsloth_truncation_all_masked_warned = True
            _unsloth_logger.warning(
                f"Unsloth: every completion hit {limit_name} = {max_length} at step {step} and "
                "mask_truncated_completions = True masks every row, so this step learns nothing (loss and "
                f"gradients are 0). Raise {raise_name} or set mask_truncated_completions = False. "
                "UNSLOTH_GRPO_TRUNCATION_WARN=0 turns this warning off."
            )
        return
    last = trainer.__dict__.get("_unsloth_truncation_warned_step", None)
    if last is not None and step - last < 50:
        return
    trainer._unsloth_truncation_warned_step = step
    advice = (
        f"raise {raise_name} (mask_truncated_completions = True already drops these rows from the loss)"
        if masked
        else f"raise {raise_name} or set mask_truncated_completions = True"
    )
    _unsloth_logger.warning(
        f"Unsloth: {rate:.0%} of completions hit {limit_name} = "
        f"{max_length} at step {step} "
        f"(warning above {threshold:.0%}). Truncation rates of 10-15% destabilise RL training (ScaleRL, "
        f"arXiv 2510.13786): {advice}. "
        "UNSLOTH_GRPO_TRUNCATION_WARN=0 turns this warning off."
    )

def _unsloth_grpo_vision_inputs(source):
    """The fallback key tuple below must match GRPO_VISION_KEYS in unsloth_zoo."""
    try:
        from unsloth_zoo.rl_replacements import grpo_get_vision_inputs
        return grpo_get_vision_inputs(source)
    except Exception:
        pass
    if source is None:
        return {}
    get = getattr(source, "get", None)
    if get is None:
        return {}
    return {
        key: get(key, None)
        for key in (
            "pixel_values",
            "image_grid_thw",
            "pixel_attention_mask",
            "image_sizes",
            "spatial_shapes",
            "num_tiles",
            # both Gemma 4 spellings: image_position_ids is TRL >= 1.1.0
            "image_position_ids",
            "pixel_position_ids",
            "num_images",
            "token_type_ids",
            "mm_token_type_ids",
            "pixel_values_videos",
            "video_grid_thw",
            "second_per_grid_ts",
            "num_videos",
        )
    }

def _unsloth_grpo_split_vision_by_sample(batch):
    """TRL before 1.1.0 splits only the image_grid_thw layout, so shuffling separates tiles from their samples."""

    def _counts(value):
        if value is None:
            return None
        if hasattr(value, "tolist"):
            value = value.tolist()
        try:
            return [int(count) for count in value]
        except TypeError:
            return None

    batch = _unsloth_grpo_split_videos_by_sample(batch)
    pixel_values = batch.get("pixel_values", None)
    if pixel_values is None:
        return batch
    image_grid_thw = batch.get("image_grid_thw", None)
    num_images = _counts(batch.get("num_images", None))

    if isinstance(pixel_values, list):
        # TRL 0.22.x-0.23.x splits by grid row, leaving image_grid_thw flat: regroup even if lengths match.
        _prompt_ids = batch.get("prompt_ids", None)
        if (
            image_grid_thw is None
            or isinstance(image_grid_thw, list)
            or not num_images
            or not pixel_values
            or len(pixel_values) != sum(num_images)
            or all(_count == 1 for _count in num_images)
            or (_prompt_ids is not None and len(num_images) != _prompt_ids.shape[0])
        ):
            return batch
        split = dict(batch)
        _empty = pixel_values[0][:0]
        _grouped = []
        _offset = 0
        for _count in num_images:
            _group = pixel_values[_offset : _offset + _count]
            _offset += _count
            _grouped.append(torch.cat(_group, dim = 0) if _group else _empty)
        split["pixel_values"] = _grouped
        split["image_grid_thw"] = list(torch.split(image_grid_thw, num_images, dim = 0))
        for _image_key in ("pixel_attention_mask", "image_sizes"):
            _per_image = batch.get(_image_key, None)
            if (
                _per_image is not None
                and not isinstance(_per_image, list)
                and _per_image.shape[0] == sum(num_images)
                and _per_image.shape[0] != len(num_images)
            ):
                split[_image_key] = list(torch.split(_per_image, num_images, dim = 0))
        return split

    if image_grid_thw is not None:
        # TRL owns the unsplit grid layout in every version that persists it.
        return batch
    if not num_images:
        return batch
    rows = pixel_values.shape[0]
    num_tiles = _counts(batch.get("num_tiles", None))
    split = dict(batch)
    for _position_key in ("image_position_ids", "pixel_position_ids"):
        _position_ids = batch.get(_position_key, None)
        if _position_ids is None or isinstance(_position_ids, list):
            continue
        if rows != sum(num_images) or _position_ids.shape[0] != sum(num_images):
            continue
        split["pixel_values"] = list(torch.split(pixel_values, num_images, dim = 0))
        split[_position_key] = list(torch.split(_position_ids, num_images, dim = 0))
        return split
    if num_tiles and rows == sum(num_tiles):
        split["pixel_values"] = list(torch.split(pixel_values, num_tiles, dim = 0))
        for _tile_key in ("pixel_attention_mask", "spatial_shapes"):
            _tiled = batch.get(_tile_key, None)
            if (
                _tiled is not None
                and not isinstance(_tiled, list)
                and _tiled.shape[0] == sum(num_tiles)
            ):
                split[_tile_key] = list(torch.split(_tiled, num_tiles, dim = 0))
        return split
    if rows != sum(num_images):
        # One padded row per sample already (Idefics, SmolVLM): TRL leaves this alone.
        return batch
    if rows == len(num_images) and any(_count != 1 for _count in num_images):
        # Padded-sample and flat-image axes are ambiguous: keep TRL layout, else [2, 0] misassigns images
        return batch
    split["pixel_values"] = list(torch.split(pixel_values, num_images, dim = 0))
    _image_sizes = batch.get("image_sizes", None)
    if (
        _image_sizes is not None
        and not isinstance(_image_sizes, list)
        and _image_sizes.shape[0] == sum(num_images)
    ):
        split["image_sizes"] = list(torch.split(_image_sizes, num_images, dim = 0))
    return split

def _unsloth_grpo_unsplit_vision(batch):
    """TRL's own unsplit merges only pixel_values before 1.1.0."""
    merged = None
    bank_rows = batch.get("video_bank_rows", None)
    videos = batch.get("pixel_values_videos", None)
    if isinstance(bank_rows, list) and isinstance(videos, list) and len(videos) == len(bank_rows):
        # Pass the shared bank and its rows, not a copy per sample.
        bank = videos[0]._base if len(videos) else None
        ok = (
            bank is not None
            and bank.dim() == 2
            and bank.is_contiguous()
            and all(
                v._base is bank
                and v.dim() == 2
                and v.stride() == bank.stride()
                and (v.storage_offset() - bank.storage_offset()) % bank.stride(0) == 0
                for v in videos
            )
        )
        merged = dict(batch)
        if ok:
            rows = []
            for v, r in zip(videos, bank_rows):
                start = (v.storage_offset() - bank.storage_offset()) // bank.stride(0)
                sizes = (r[:, 1] - r[:, 0]).tolist()
                if sum(sizes) != v.shape[0]:
                    ok = False
                    break
                ends = torch.tensor(sizes, dtype = torch.long).cumsum(0) + start
                rows.append(
                    torch.stack([ends - torch.tensor(sizes, dtype = torch.long), ends], dim = -1)
                )
        if ok:
            merged["pixel_values_videos"] = bank
            merged["video_bank_rows"] = (
                torch.cat(rows, dim = 0) if rows else torch.zeros(0, 2, dtype = torch.long)
            )
        else:
            merged["pixel_values_videos"] = torch.cat(videos, dim = 0)
            merged.pop("video_bank_rows", None)
        batch = merged
        merged = None
    for key in (
        "pixel_values",
        "image_grid_thw",
        "pixel_attention_mask",
        "spatial_shapes",
        "image_sizes",
        "image_position_ids",
        "pixel_position_ids",
        "pixel_values_videos",
        "video_grid_thw",
        "second_per_grid_ts",
    ):
        value = batch.get(key, None)
        if not isinstance(value, list) or len(value) == 0:
            continue
        if not hasattr(value[0], "shape"):
            # num_images and num_tiles are plain counts, not tensors to merge.
            continue
        if merged is None:
            merged = dict(batch)
        merged[key] = torch.cat(value, dim = 0)
    return batch if merged is None else merged

def _unsloth_grpo_split_videos_by_sample(batch):
    """The _prepare_inputs shuffle must keep videos with their sample; _unsloth_grpo_unsplit_vision merges back."""
    pixel_values_videos = batch.get("pixel_values_videos", None)
    video_grid_thw = batch.get("video_grid_thw", None)
    num_videos = batch.get("num_videos", None)
    if (
        pixel_values_videos is None
        or video_grid_thw is None
        or num_videos is None
        or isinstance(pixel_values_videos, list)
    ):
        return batch
    num_videos = [int(n) for n in num_videos]
    if sum(num_videos) != video_grid_thw.shape[0]:
        return batch
    split = dict(batch)
    video_bank_rows = split.pop("video_bank_rows", None)
    if video_bank_rows is not None and not isinstance(video_bank_rows, list):
        # Contiguous rows stay views, so the shuffled buffer still references the one bank copy.
        video_bank_rows = torch.as_tensor(video_bank_rows).long().reshape(-1, 2)
        per_sample, per_rows, offset = [], [], 0
        for count in num_videos:
            rows = video_bank_rows[offset : offset + count]
            offset += count
            ranges = rows.tolist()
            if not ranges:
                per_sample.append(pixel_values_videos[:0])
            elif all(ranges[i][1] == ranges[i + 1][0] for i in range(len(ranges) - 1)):
                per_sample.append(pixel_values_videos[ranges[0][0] : ranges[-1][1]])
            else:
                per_sample.append(torch.cat([pixel_values_videos[a:b] for a, b in ranges], dim = 0))
            per_rows.append(rows)
        split["pixel_values_videos"] = per_sample
        split["video_bank_rows"] = per_rows
    else:
        rows_per_sample = [
            int(group.prod(dim = -1).sum()) for group in torch.split(video_grid_thw, num_videos)
        ]
        split["pixel_values_videos"] = list(torch.split(pixel_values_videos, rows_per_sample))
    split["video_grid_thw"] = list(torch.split(video_grid_thw, num_videos))
    second_per_grid_ts = batch.get("second_per_grid_ts", None)
    if second_per_grid_ts is not None:
        second_per_grid_ts = torch.as_tensor(second_per_grid_ts)
        split["second_per_grid_ts"] = list(torch.split(second_per_grid_ts, num_videos))
    return split

def _unsloth_grpo_prompt_videos(prompt, kind = "video"):
    if not isinstance(prompt, list):
        return 0
    count = 0
    for message in prompt:
        content = message.get("content", None) if isinstance(message, dict) else None
        if isinstance(content, list):
            count += sum(
                1 for part in content if isinstance(part, dict) and part.get("type") == kind
            )
    return count

def _unsloth_grpo_has_video_key(prompt):
    if not isinstance(prompt, list):
        return False
    for message in prompt:
        content = message.get("content", None) if isinstance(message, dict) else None
        if isinstance(content, list) and any(
            isinstance(part, dict) and "video" in part for part in content
        ):
            return True
    return False

def _unsloth_grpo_clean_video_prompts(prompts, trainer = None):
    """In a column with videos Arrow adds `video: None` to every part; Qwen2-VL templates render each as a video."""
    if not any(_unsloth_grpo_has_video_key(prompt) for prompt in prompts):
        return prompts
    if getattr(trainer, "use_vllm", False) and any(
        _unsloth_grpo_prompt_videos(prompt) for prompt in prompts
    ):
        # vLLM would otherwise generate without the videos.
        raise NotImplementedError(
            "Unsloth: video GRPO runs on the transformers generation path only. "
            "Load the model with fast_inference = False (use_vllm = False)."
        )
    cleaned = []
    for prompt in prompts:
        if not _unsloth_grpo_has_video_key(prompt):
            cleaned.append(prompt)
            continue
        messages = []
        for message in prompt:
            content = message.get("content", None)
            if isinstance(content, list):
                message = dict(message)
                message["content"] = [
                    {k: v for k, v in part.items() if v is not None}
                    if isinstance(part, dict)
                    else part
                    for part in content
                ]
            messages.append(message)
        cleaned.append(messages)
    return cleaned

def _unsloth_grpo_prompt_key(value):
    """Dedup key for prompts: repr() truncates arrays, so in-memory frames are keyed by identity."""
    if isinstance(value, dict):
        return tuple((k, _unsloth_grpo_prompt_key(v)) for k, v in value.items())
    if isinstance(value, (list, tuple)):
        return tuple(_unsloth_grpo_prompt_key(v) for v in value)
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    return ("id", id(value))

def _unsloth_grpo_video_inputs(
    trainer,
    prompts,
    images = None,
):
    """Video tensors for logprob forwards, rendered with generation's chat template call; None without video."""
    num_videos = [_unsloth_grpo_prompt_videos(prompt) for prompt in prompts]
    if not any(num_videos):
        return None
    if getattr(trainer, "use_vllm", False):
        raise NotImplementedError(
            "Unsloth: video GRPO runs on the transformers generation path only. "
            "Load the model with fast_inference = False (use_vllm = False)."
        )
    if (images is not None and any(images)) or any(
        _unsloth_grpo_prompt_videos(prompt, "image") for prompt in prompts
    ):
        raise NotImplementedError(
            "Unsloth: GRPO does not support image and video inputs in the same batch yet."
        )
    try:
        from unsloth_zoo.rl_replacements import GRPO_VISION_KEYS
    except Exception:
        GRPO_VISION_KEYS = ()
    if "pixel_values_videos" not in GRPO_VISION_KEYS:
        raise RuntimeError(
            "Unsloth: video GRPO needs a newer unsloth_zoo that forwards video inputs to "
            "both GRPO logprob passes. Please upgrade: pip install -U unsloth_zoo"
        )
    unique, order = {}, []
    for prompt in prompts:
        order.append(unique.setdefault(_unsloth_grpo_prompt_key(prompt), len(unique)))
    first = {}
    for i, u in enumerate(order):
        first.setdefault(u, i)
    unique_prompts = [prompts[first[u]] for u in range(len(unique))]
    template_kwargs = dict(getattr(trainer, "chat_template_kwargs", None) or {})
    if getattr(trainer, "chat_template", None) is not None:
        # GRPOConfig.chat_template, which generation renders with too
        template_kwargs["chat_template"] = trainer.chat_template
    processed = trainer.processing_class.apply_chat_template(
        conversation = unique_prompts,
        add_generation_prompt = True,
        tokenize = True,
        return_dict = True,
        padding = True,
        return_tensors = "pt",
        **template_kwargs,
    )
    pixel_values_videos = processed.get("pixel_values_videos", None)
    video_grid_thw = processed.get("video_grid_thw", None)
    if pixel_values_videos is None or video_grid_thw is None:
        raise NotImplementedError(
            f"Unsloth: video GRPO supports processors that return pixel_values_videos and "
            f"video_grid_thw (Qwen2-VL, Qwen2.5-VL, Qwen3-VL, Qwen3.5); "
            f"{type(trainer.processing_class).__name__} does not."
        )
    second_per_grid_ts = processed.get("second_per_grid_ts", None)
    if second_per_grid_ts is not None:
        second_per_grid_ts = torch.as_tensor(second_per_grid_ts)
    unique_counts = [num_videos[first[u]] for u in range(len(unique))]
    video_index = torch.split(torch.arange(video_grid_thw.shape[0]), unique_counts)
    row_ends = video_grid_thw.prod(dim = -1).cumsum(0)
    row_starts = row_ends - video_grid_thw.prod(dim = -1)
    videos = [v for u in order for v in video_index[u].tolist()]
    device = trainer.accelerator.device
    # Keep one copy per distinct prompt; a zoo that cannot read video_bank_rows gets the flat layout.
    use_bank = len(unique) < len(prompts) and os.environ.get("UNSLOTH_GRPO_VIDEO_BANK", "1") != "0"
    if use_bank:
        try:
            from unsloth_zoo.rl_replacements import grpo_video_bank_supported
            use_bank = bool(grpo_video_bank_supported())
        except Exception:
            use_bank = False
    if use_bank:
        out = {
            "pixel_values_videos": pixel_values_videos.to(device),
            "video_bank_rows": torch.stack([row_starts[videos], row_ends[videos]], dim = -1).long(),
        }
    else:
        out = {
            "pixel_values_videos": torch.cat(
                [pixel_values_videos[int(row_starts[v]) : int(row_ends[v])] for v in videos], dim = 0
            ).to(device),
        }
    out["video_grid_thw"] = video_grid_thw[videos].to(device)
    out["num_videos"] = num_videos
    if second_per_grid_ts is not None:
        out["second_per_grid_ts"] = second_per_grid_ts[videos].to(device)
    return out

def _unsloth_grpo_image_cell(value):
    if value is None:
        return None
    if isinstance(value, (list, tuple)):
        return list(value)
    return [value]

def _unsloth_reject_grpo_image_list(inputs, trainer = None):
    """The legacy TRL vLLM server path cannot carry multi-image rows; colocate and no-vLLM modes can."""
    if trainer is not None:
        if not getattr(trainer, "use_vllm", False):
            return
        if getattr(trainer, "vllm_mode", None) != "server":
            return
    # Every row: one list cell anywhere desyncs the images and the placeholders.
    try:
        rows = list(inputs)
    except Exception:
        return
    for _row_index, _row in enumerate(rows):
        value = _row.get("image", None) if isinstance(_row, dict) else None
        if isinstance(value, (list, tuple)) and len(value) > 1:
            raise ValueError(
                f"Unsloth: GRPO received a singular `image` column holding {len(value)} "
                f"images in row {_row_index}, and this TRL version cannot carry more than "
                "one image per row through to the model. "
                "Rename the column to `images`, which TRL reads as the per example list of "
                "images, or keep one image per row. "
                "See https://github.com/unslothai/unsloth/issues/3605"
            )

def _unsloth_clear_stateful_mrope(model):
    modules = getattr(model, "modules", None)
    if modules is None:
        return False

    cleared = False
    for module in modules():
        if hasattr(module, "compute_3d_position_ids") and hasattr(module, "rope_deltas"):
            module.rope_deltas = None
            cleared = True
    return cleared

def grpo_compute_loss(
    ref,
    new,
    old,
    sampling_per_token_logps,
    input_ids,
    mask,
    beta,
    advantages,
    **kwargs
):
    # All Unsloth Zoo code licensed under AGPL3
    loss_type = kwargs.get("loss_type", "grpo")
    epsilon_low = kwargs.get("epsilon_low", 0.2)
    epsilon_high = kwargs.get("epsilon_high", 0.2)
    max_completion_length = kwargs.get("max_completion_length", 8192)
    delta = kwargs.get("delta", None)
    importance_sampling_level = kwargs.get("importance_sampling_level", "token")
    num_items_in_batch = kwargs.get("num_items_in_batch", None)
    current_gradient_accumulation_steps = kwargs.get("current_gradient_accumulation_steps", 1)
    steps_per_generation = kwargs.get("steps_per_generation", None)
    num_processes = kwargs.get("num_processes", 1)
    use_vllm = kwargs.get("use_vllm", False)
    # The off-policy mask uses vLLM logprobs even when this is off; it gates the IS ratio on the loss.
    vllm_importance_sampling_correction = kwargs.get("vllm_importance_sampling_correction", False)
    vllm_importance_sampling_mode = kwargs.get("vllm_importance_sampling_mode", "sequence_mask")
    vllm_importance_sampling_cap = kwargs.get("vllm_importance_sampling_cap", 2.0)
    vllm_importance_sampling_clip_min = kwargs.get("vllm_importance_sampling_clip_min", None)
    vllm_importance_sampling_clip_max = kwargs.get("vllm_importance_sampling_clip_max", 3.0)
    get_sapo_token_loss = kwargs.get("get_sapo_token_loss", None)
    sapo_temperature_pos = kwargs.get("sapo_temperature_pos", 1.0)
    sapo_temperature_neg = kwargs.get("sapo_temperature_neg", 1.05)
    get_gamma_weights = kwargs.get("get_gamma_weights", None)
    vespo_k_pos = kwargs.get("vespo_k_pos", 2.0)
    vespo_lambda_pos = kwargs.get("vespo_lambda_pos", 3.0)
    vespo_k_neg = kwargs.get("vespo_k_neg", 3.0)
    vespo_lambda_neg = kwargs.get("vespo_lambda_neg", 2.0)
    get_off_policy_mask = kwargs.get("get_off_policy_mask", None)
    off_policy_mask_threshold  = kwargs.get("off_policy_mask_threshold", None)
    # TRL top_entropy_quantile: masks the policy term, not the KL.
    entropy_mask = kwargs.get("entropy_mask", None)
    # Parsed (option, lower_log, upper) tuples from grpo_parse_rollout_rs, or None.
    rollout_rs = kwargs.get("rollout_rs", None)
    # Per-completion weights normalised over the whole generation batch; replaces the loss_type normaliser.
    sample_weight = kwargs.get("sample_weight", None)
    # Full micro-batch counts when zero-advantage rows were skipped, so the normaliser is unchanged.
    full_batch_rows = kwargs.get("full_batch_rows", None)
    full_batch_tokens = kwargs.get("full_batch_tokens", None)
    use_bias_correction_kl = kwargs.get("use_bias_correction_kl", False)
    # UNSLOTH_GRPO_KL_CAP: "clamp" caps k3 at 10, "linear" continues it by its tangent, "none" adds no cap.
    kl_cap = kwargs.get("kl_cap", "clamp")
    # StableReinforce (Tinker): coef * KL(sampler || policy) on the sampled tokens; 0 is off.
    sampler_kl_coef = kwargs.get("sampler_kl_coef", 0.0)
    sampler_kl_estimator = kwargs.get("sampler_kl_estimator", "k1")
    # With rollout logps as pi_old, the raw logps only mark tokens the engine left unscored (nan).
    sampler_kl_valid = None
    if sampler_kl_coef != 0.0 and kwargs.get("rollout_logps_as_old", False) and sampling_per_token_logps is not None:
        sampler_kl_valid = ~torch.isnan(sampling_per_token_logps)
        sampling_per_token_logps = None
    # loss_type="reinforce": per-token score-centering term (arXiv 2609.20807), [B, T] with gradient.
    score_centering_correction = kwargs.get("score_centering_correction", None)
    input_ids = input_ids.unsqueeze(-1)

    importance_sampling_ratio = None
    # Bool (B, T) keep mask from rollout_rs; None when rejection is off.
    rs_keep = None

    # Masked columns may disagree between logp paths: exp can overflow to inf, and inf * 0 is nan.
    if mask is not None:
        _keep = mask.to(torch.bool)
        new = torch.where(_keep, new, 0.0)
        if old is not None: old = torch.where(_keep, old, 0.0)
        if ref is not None: ref = torch.where(_keep, ref, 0.0)

    if advantages.dim() == 1:
        advantages = advantages.unsqueeze(1)

    if off_policy_mask_threshold is not None:
        # new.detach() mirrors TRL's default when old is None: a zero-KL mask that keeps all.
        off_policy_mask = get_off_policy_mask(
            advantages=advantages,
            per_token_logps=new,
            sampling_per_token_logps=sampling_per_token_logps if sampling_per_token_logps is not None else (old if old is not None else new.detach()),
            mask=mask,
            off_policy_threshold=off_policy_mask_threshold,
        )

    with torch.no_grad():
        if use_vllm and sampling_per_token_logps is not None and vllm_importance_sampling_correction:
            # Match TRL: aggregate log-ratios then exp (product), not sum of exp ratios.
            importance_sampling_ratio = (old - sampling_per_token_logps) * mask
            # Unscored vLLM tokens arrive as nan and nan * 0 survives the mask: ratio 1, as TRL does.
            importance_sampling_ratio = torch.nan_to_num(importance_sampling_ratio, nan = 0.0)

            if vllm_importance_sampling_mode in ["sequence_mask", "sequence_truncate"]:
                importance_sampling_ratio = importance_sampling_ratio.sum(dim=-1, keepdim=True)
            elif vllm_importance_sampling_mode in ["geometric_mask", "geometric_truncate"]:
                # Geometric mean of the token ratios (verl seq_mean_k1): the product blows up on long rows.
                importance_sampling_ratio = importance_sampling_ratio.sum(dim=-1, keepdim=True) / mask.sum(dim=-1, keepdim=True).clamp(min=1.0)

            # Bounded like verl (SAFETY_BOUND): log ratios past ~88 overflow float32 exp to inf.
            importance_sampling_ratio = torch.exp(torch.clamp(importance_sampling_ratio, min = -20.0, max = 20.0))

            if vllm_importance_sampling_mode in ["token_truncate", "sequence_truncate", "geometric_truncate"]:
                importance_sampling_ratio = torch.clamp(
                    importance_sampling_ratio, 
                    min=vllm_importance_sampling_clip_min,
                    max=vllm_importance_sampling_clip_max
                )
            elif vllm_importance_sampling_mode in ["token_mask", "sequence_mask", "geometric_mask"]:
                min_val = (
                    vllm_importance_sampling_clip_min
                    if vllm_importance_sampling_clip_min is not None
                    else -math.inf
                )

                max_val = (
                    vllm_importance_sampling_clip_max
                    if vllm_importance_sampling_clip_max is not None
                    else math.inf
                )

                invalid_mis_mask = (importance_sampling_ratio < min_val) | (
                        importance_sampling_ratio > max_val
                )

                importance_sampling_ratio = importance_sampling_ratio.masked_fill(
                        invalid_mis_mask, value=0.0
                )
            else:
                raise ValueError(
                        f"Unknown vLLM importance sampling mode: {vllm_importance_sampling_mode}. Possible values are 'token_truncate', 'token_mask', 'sequence_truncate', 'sequence_mask', 'geometric_truncate' and 'geometric_mask'."
                )

        # verl compute_rollout_rejection_mask: rejected tokens leave policy and KL terms, not the default normaliser.
        rs_log_ratio = None
        if rollout_rs is not None:
            if use_vllm and sampling_per_token_logps is not None and vllm_importance_sampling_correction:
                rs_log_ratio = old - sampling_per_token_logps
            elif kwargs.get("rollout_logps_as_old", False) and old is not None:
                rs_log_ratio = new.detach() - old
        rs_fixed_keep = kwargs.get("rollout_rs_keep", None)
        if rs_log_ratio is not None and rs_fixed_keep is not None:
            # Apply the caller's keep mask, not a second threshold decision that float rounding can flip.
            rs_keep = rs_fixed_keep.to(device = rs_log_ratio.device, dtype = torch.bool)
            if importance_sampling_ratio is not None:
                importance_sampling_ratio = torch.where(rs_keep, importance_sampling_ratio, 0.0)
        elif rs_log_ratio is not None:
            rs_log_ratio = torch.clamp(torch.nan_to_num(rs_log_ratio * mask, nan = 0.0), min = -20.0, max = 20.0)
            rs_mask = mask.to(rs_log_ratio.dtype)
            rs_count = rs_mask.sum(dim=-1, keepdim=True).clamp(min=1.0)
            rs_keep = torch.ones_like(rs_log_ratio)
            for rs_option, rs_lower, rs_upper in rollout_rs:
                if rs_option.endswith("k1"):
                    rs_stat = -rs_log_ratio
                elif rs_option.endswith("k2"):
                    rs_stat = 0.5 * rs_log_ratio * rs_log_ratio
                else:
                    rs_stat = torch.expm1(rs_log_ratio) - rs_log_ratio
                rs_stat = rs_stat * rs_mask
                if rs_option.startswith("seq_sum"):
                    rs_stat = rs_stat.sum(dim=-1, keepdim=True)
                elif rs_option.startswith("seq_mean"):
                    rs_stat = rs_stat.sum(dim=-1, keepdim=True) / rs_count
                elif rs_option.startswith("seq_max"):
                    # k2, k3 >= 0 and masked entries are 0, so this is the masked max.
                    rs_stat = rs_stat.amax(dim=-1, keepdim=True)
                if rs_lower is not None:
                    rs_pass = (rs_stat >= rs_lower) & (rs_stat <= rs_upper)
                else:
                    rs_pass = rs_stat <= rs_upper
                rs_keep = rs_keep * rs_pass.to(rs_keep.dtype)
            rs_keep = rs_keep > 0
            if importance_sampling_ratio is not None:
                # Select, not multiply: an unclipped ratio can overflow to inf and inf * 0 is nan.
                importance_sampling_ratio = torch.where(rs_keep, importance_sampling_ratio, 0.0)
    pass

    # Must detach when old is None: exp(new - new.detach()) == 1 but keeps grads correct.
    if old is not None:
        log_ratio = new - old
    else:
        log_ratio = new - new.detach()
    if kwargs.get("rollout_logps_as_old", False):
        # The rollout gap can pass 88 nats (float32 exp overflow); verl clamps to [-20, 20] too.
        log_ratio = torch.clamp(log_ratio, min = -20.0, max = 20.0)

    # Select before exp: an overflowing exp on a rejected token would backprop inf * 0 = nan.
    ratio_log_ratio = log_ratio
    ratio_mask = mask
    if rs_keep is not None:
        ratio_log_ratio = torch.where(rs_keep, log_ratio, 0.0)
        ratio_mask = mask * rs_keep.to(mask.dtype)

    if importance_sampling_level == "token":
        log_importance_weights = ratio_log_ratio
    elif importance_sampling_level == "sequence":
        log_importance_weights = (ratio_log_ratio * ratio_mask).sum(-1) / ratio_mask.sum(-1).clamp(min=1.0)
        log_importance_weights = log_importance_weights.unsqueeze(-1)
    else:
        raise ValueError(
            f"Unknown importance sampling level: {importance_sampling_level}. Possible values are 'token' "
            "and 'sequence'."
        )

    # Last fp32 input with finite exp: past it, a clipped token's backward is 0 * inf = NaN.
    # Clamp after sequence reduction, not per token; +/-20 would wrongly clip representable terms.
    if old is not None and log_importance_weights.dtype == torch.float32:
        limit = 88.72283172607422
        log_importance_weights = torch.where(log_importance_weights > limit, limit, log_importance_weights)
    coef_1 = torch.exp(log_importance_weights)

    # Reverse KL: low-variance low-bias estimator as used in the GRPO paper.
    if beta != 0.0:
        # Keep expm1 finite (TRL does not clamp).
        kl_log_ratio = torch.clamp(ref - new, min = -20.0, max = 20.0)
        if kl_cap == "linear" and not use_bias_correction_kl:
            # k3(2.6108686381498756) = 10, and the slope there is 12.61086863814987.
            kl_x = torch.clamp(kl_log_ratio, max = 2.6108686381498756)
            kl_i = torch.expm1(kl_x) - kl_x + 12.61086863814987 * (kl_log_ratio - kl_x)
        else:
            kl_i = torch.expm1(kl_log_ratio) - kl_log_ratio
        # TRL #8664: pre-clamp non-detached per-token ratio at any level, before the loss_type dispatch.
        if use_bias_correction_kl:
            # Sequence coef_1 is the mean; clamp the per-token exp (past ~88 nats inf * 0 backprops nan).
            kl_i = kl_i * (coef_1 if importance_sampling_level == "token"
                           else torch.exp(torch.clamp(ratio_log_ratio, min = -20.0, max = 20.0)))
        # Clamp after correction so a saturated KL also stops the ratio's gradient.
        if kl_cap == "clamp" or (kl_cap == "linear" and use_bias_correction_kl):
            kl_i = torch.clamp(kl_i, min = -10.0, max = 10.0)
    else:
        if importance_sampling_level == "sequence":
            kl_i = new.new_zeros(new.size(0), 1)
        else:
            kl_i = torch.zeros_like(new)

    if loss_type == "cispo":
        clamped_ratios = torch.clamp(coef_1, max=epsilon_high).detach()
        loss_i = -clamped_ratios * advantages * new
    elif loss_type in ["grpo", "bnpo", "dr_grpo", "dapo", "luspo"]:
        coef_2 = torch.clamp(coef_1, 1 - epsilon_low, 1 + epsilon_high)

        if delta is not None:
            loss_1 = torch.clamp(coef_1, max=delta) * advantages
        else:
            loss_1 = coef_1 * advantages
        pass
        loss_2 = coef_2 * advantages
        loss_i = -torch.min(loss_1, loss_2)
    elif loss_type == "sapo":
        temperatures = torch.where(advantages > 0, sapo_temperature_pos, sapo_temperature_neg)
        soft_coef_1 = torch.sigmoid(temperatures * (coef_1 - 1)) * 4 / temperatures
        loss_i = -soft_coef_1 * advantages
    elif loss_type == "vespo":
        if get_gamma_weights is None:
            raise Exception("vespo is only available in TRL 1.0.0+")
        # TRL >= 1.18 keeps only tokens with IS ratio > 0; a neutral IS factor of 1 makes TRL < 1.18 match.
        vespo_mask = ratio_mask
        vespo_is_ratio = importance_sampling_ratio
        if importance_sampling_ratio is not None:
            vespo_keep = importance_sampling_ratio > 0
            vespo_mask = ratio_mask * vespo_keep.to(ratio_mask.dtype)
            vespo_is_ratio = torch.where(vespo_keep, importance_sampling_ratio, 1.0)
        phi_seq = get_gamma_weights(
            advantages=advantages,
            log_ratio_per_token=ratio_log_ratio,
            mask=vespo_mask,
            importance_sampling_ratio=vespo_is_ratio,
            k_pos=vespo_k_pos,
            lambda_pos=vespo_lambda_pos,
            k_neg=vespo_k_neg,
            lambda_neg=vespo_lambda_neg,
        )
        loss_i = -phi_seq * advantages * new * vespo_mask
    elif loss_type == "reinforce":
        # verl compute_policy_loss_reinforce: -sg[w] * A * log pi, no PPO clip.
        with torch.no_grad():
            if kwargs.get("rollout_logps_as_old", False) and old is not None:
                reinforce_log_w = torch.nan_to_num((new.detach() - old) * mask, nan = 0.0)
                # Aggregate first, then bound, as verl does.
                if vllm_importance_sampling_mode in ["sequence_mask", "sequence_truncate"]:
                    reinforce_log_w = reinforce_log_w.sum(dim = -1, keepdim = True)
                elif vllm_importance_sampling_mode in ["geometric_mask", "geometric_truncate"]:
                    reinforce_log_w = reinforce_log_w.sum(dim = -1, keepdim = True) / mask.sum(dim = -1, keepdim = True).clamp(min = 1.0)
                reinforce_w = torch.exp(torch.clamp(reinforce_log_w, min = -20.0, max = 20.0))
                if vllm_importance_sampling_mode in ["token_truncate", "sequence_truncate", "geometric_truncate"]:
                    reinforce_w = torch.clamp(reinforce_w, min = vllm_importance_sampling_clip_min, max = vllm_importance_sampling_clip_max)
                else:
                    reinforce_low = vllm_importance_sampling_clip_min if vllm_importance_sampling_clip_min is not None else -math.inf
                    reinforce_high = vllm_importance_sampling_clip_max if vllm_importance_sampling_clip_max is not None else math.inf
                    reinforce_w = torch.where(
                        (reinforce_w >= reinforce_low) & (reinforce_w <= reinforce_high), reinforce_w, 0.0,
                    )
            elif importance_sampling_ratio is not None:
                reinforce_w = importance_sampling_ratio
            else:
                reinforce_w = torch.ones_like(new)
        loss_i = -reinforce_w * advantages * new
        if score_centering_correction is not None:
            # Added after the IS weight (verl): an IcePop-zeroed token keeps its centering term.
            loss_i = loss_i + advantages * torch.where(mask.to(torch.bool), score_centering_correction, 0.0)
    else:
        raise ValueError(f"Unknown loss type: {loss_type}")

    if off_policy_mask_threshold is not None:
        loss_i = loss_i * off_policy_mask

    if entropy_mask is not None:
        loss_i = loss_i * entropy_mask

    if use_vllm and sampling_per_token_logps is not None and vllm_importance_sampling_correction:
        # vespo applies the IS ratio inside get_gamma_weights, reinforce in its own branch.
        if loss_type not in ("vespo", "reinforce"):
            loss_i = loss_i * importance_sampling_ratio
        with torch.no_grad():
            delta = torch.abs(old - sampling_per_token_logps)
            delta = delta * mask
            # Zeroed rather than filtered like TRL, to keep the returned shape.
            delta = torch.nan_to_num(delta, nan = 0.0, posinf = math.inf)
            flat_is_ratio = importance_sampling_ratio * mask
    else:
        delta = torch.tensor([]).detach()
        flat_is_ratio = torch.tensor([]).detach()
    if beta != 0.0:
        loss_i = loss_i + beta * kl_i
    if sampler_kl_coef != 0.0:
        # Not IS-weighted: the tokens are already drawn from the sampler.
        if sampling_per_token_logps is not None:
            sampler_logps = sampling_per_token_logps
        elif old is not None:
            sampler_logps = old
        else:
            sampler_logps = new.detach()
        # Unscored vLLM tokens (nan) and masked columns add no value and no gradient.
        sampler_valid = ~torch.isnan(sampler_logps)
        if sampler_kl_valid is not None:
            sampler_valid = sampler_valid & sampler_kl_valid
        if mask is not None:
            sampler_valid = sampler_valid & mask.to(torch.bool)
        sampler_logps = torch.where(sampler_valid, sampler_logps, new.detach())
        sampler_log_ratio = torch.clamp(new - sampler_logps, min = -20.0, max = 20.0)
        if sampler_kl_estimator == "k3":
            # r - 1 - log r with r = p / q: >= 0, gradient (r - 1) * grad log p.
            sampler_kl_i = torch.expm1(sampler_log_ratio) - sampler_log_ratio
        else:
            # k1 = log q - log p: gradient -grad log p on every sampled token.
            sampler_kl_i = -sampler_log_ratio
        loss_i = loss_i + sampler_kl_coef * torch.where(sampler_valid, sampler_kl_i, 0.0)
    if rs_keep is not None:
        # Select, so an inf or nan on a rejected token neither reaches the loss nor makes a nan gradient.
        loss_i = torch.where(rs_keep, loss_i, 0.0)

    mask = mask.to(torch.float32)
    n_mask_per_reward = mask.sum(1)
    # UNSLOTH_GRPO_ROLLOUT_RS_NORMALIZE=retained: grpo / sapo / bnpo divide by the kept tokens only.
    norm_mask = mask
    if kwargs.get("rollout_rs_retained", False) and rs_keep is not None:
        norm_mask = mask * rs_keep.to(mask.dtype)

    # https://github.com/huggingface/trl/blob/e8b8499f1f8d76838155b515e414ee98f757d6d5/trl/trainer/grpo_trainer.py#L1624
    if sample_weight is not None:
        # Same process / accumulation rescale as the dapo branch, whose weights are 1 / num_items_in_batch.
        normalizer = 1.0 / num_processes
        if steps_per_generation:
            normalizer = normalizer * current_gradient_accumulation_steps / steps_per_generation
        loss = (loss_i * mask * sample_weight.to(loss_i.dtype).unsqueeze(-1)).sum() / normalizer
    elif loss_type in ["grpo", "sapo"]:
        loss = (loss_i * mask).sum(-1) / norm_mask.sum(-1).clamp(min=1.0)
        loss = loss.mean() if full_batch_rows is None else loss.sum() / full_batch_rows
        loss = loss / current_gradient_accumulation_steps
    elif loss_type == "bnpo":
        # BNPO uses the local micro-batch token count even when TRL supplies a global count.
        n_tokens = norm_mask.sum() if full_batch_tokens is None else full_batch_tokens
        loss = (loss_i * mask).sum() / n_tokens.clamp(min=1.0)
        loss = loss / current_gradient_accumulation_steps
    elif loss_type == "dr_grpo":
        n_rows = loss_i.size(0) if full_batch_rows is None else full_batch_rows
        loss = (loss_i * mask).sum() / (n_rows * max_completion_length)
        loss = loss / current_gradient_accumulation_steps
    elif loss_type in ["cispo", "dapo", "vespo"]:
        # Floor at 1 like TRL: a fully masked batch (mask_truncated_completions) is 0/0 = nan otherwise.
        if torch.is_tensor(num_items_in_batch):
            normalizer = num_items_in_batch.clamp(min = 1.0) / num_processes
        else:
            normalizer = max(float(num_items_in_batch), 1.0) / num_processes
        # num_items_in_batch spans the whole generation batch; rescale to one accumulation window like TRL.
        if steps_per_generation:
            normalizer = normalizer * current_gradient_accumulation_steps / steps_per_generation
        loss = (loss_i * mask).sum() / normalizer
    elif loss_type == "reinforce":
        # verl seq-mean-token-sum: token sum per completion, mean over all rows of the micro-batch.
        n_rows = loss_i.size(0) if full_batch_rows is None else full_batch_rows
        loss = (loss_i * mask).sum() / n_rows
        loss = loss / current_gradient_accumulation_steps
    elif loss_type == "luspo":
        # loss_i is (B, T) unless sequence level with beta 0, so mask elementwise (TRL >= 1.10).
        loss = (loss_i * mask).sum(-1)
        loss = loss.mean() if full_batch_rows is None else loss.sum() / full_batch_rows
        normalizer = current_gradient_accumulation_steps
        loss = loss / normalizer
    else:
        raise ValueError(f"Unknown loss type: {loss_type}")

    # Token-mean as in TRL; rejected tokens add no KL but still count in the denominator.
    kl_metric = kl_i if rs_keep is None or beta == 0.0 else torch.where(rs_keep, kl_i, 0.0)
    with torch.inference_mode():
        completion_length = n_mask_per_reward.mean()
        mean_kl = (kl_metric * mask).sum() / n_mask_per_reward.sum().clamp(min = 1.0)
    return loss, completion_length, mean_kl, delta, flat_is_ratio, coef_1, mask

class UnslothEfficientGRPO(torch.autograd.Function):
    # All Unsloth Zoo code licensed under AGPL3
    @staticmethod
    def forward(ctx, _new_logps, _old_logps, _ref_logps, _sampling_per_token_logps, lm_head, _input_ids, _mask, _advantages, beta, scaler = None, n_chunks = 1, extra_kwargs=None, upstream_scale = None, _sc_correction = None):
        if extra_kwargs is None:
            extra_kwargs = {}
        def compute_loss(new_logps, old_logps, ref_logps, sampling_per_token_logps, input_ids, mask, advantages, scaling, sc_correction = None):
            sc_kwargs = {} if sc_correction is None else {"score_centering_correction": sc_correction}
            loss, completion_length, mean_kl, delta, flat_is_ratio, coef_1, _mask  = grpo_compute_loss(
                ref_logps,
                new_logps,
                old_logps,
                sampling_per_token_logps,
                input_ids,
                mask,
                beta,
                advantages,
                **extra_kwargs,
                **sc_kwargs,
            )

            # Return loss.detach() or autograd uses 2x VRAM.
            scaled_loss = loss * scaling
            return scaled_loss, (loss.detach(), completion_length, mean_kl, delta, flat_is_ratio, coef_1)
        pass

        device =_new_logps.device
        # The loss is linear in the correction, so its gradient is taken here and chained in backward.
        sc_grad_inputs = None if _sc_correction is None else torch.empty_like(_sc_correction, dtype = torch.float32)
        accumulated_loss              = torch.zeros(1, device = device)[0]
        accumulated_completion_length = torch.zeros(1, device = device)[0]
        accumulated_mean_kl           = torch.zeros(1, device = device)[0]
        accumulated_delta             = []
        accumulated_flat_is_ratio     = []
        accumulated_coef_1            = []

        def accumulate_chunk(
            new_logps_j,
            old_logps_j,
            ref_logps_j,
            sampling_per_token_logps_j,
            input_ids_j,
            mask_j,
            advantages_j,
            scaling,
            grad_inputs_j,
        ):
            (chunk_grad_input,), (chunk_loss, (unscaled_loss, chunk_completion_length, chunk_mean_kl, chunk_delta, chunk_flat_is_ratio, chunk_coef_1)) = torch.func.grad_and_value(
                compute_loss,
                argnums = (0,),
                has_aux = True,
            )(new_logps_j, old_logps_j, ref_logps_j, sampling_per_token_logps_j, input_ids_j, mask_j, advantages_j, scaling)
            accumulated_loss             .add_(unscaled_loss)
            accumulated_completion_length.add_(chunk_completion_length)
            accumulated_mean_kl          .add_(chunk_mean_kl)
            accumulated_delta            .append(chunk_delta)
            accumulated_flat_is_ratio    .append(chunk_flat_is_ratio)
            accumulated_coef_1           .append(chunk_coef_1)
            grad_inputs_j[:] = chunk_grad_input
        pass

        def accumulate_chunk_sc(
            new_logps_j,
            old_logps_j,
            ref_logps_j,
            sampling_per_token_logps_j,
            input_ids_j,
            mask_j,
            advantages_j,
            scaling,
            grad_inputs_j,
            sc_correction_j,
            sc_grad_inputs_j,
        ):
            (chunk_grad_input, chunk_sc_grad), (chunk_loss, (unscaled_loss, chunk_completion_length, chunk_mean_kl, chunk_delta, chunk_flat_is_ratio, chunk_coef_1)) = torch.func.grad_and_value(
                compute_loss,
                argnums = (0, 8),
                has_aux = True,
            )(new_logps_j, old_logps_j, ref_logps_j, sampling_per_token_logps_j, input_ids_j, mask_j, advantages_j, scaling, sc_correction_j)
            accumulated_loss             .add_(unscaled_loss)
            accumulated_completion_length.add_(chunk_completion_length)
            accumulated_mean_kl          .add_(chunk_mean_kl)
            accumulated_delta            .append(chunk_delta)
            accumulated_flat_is_ratio    .append(chunk_flat_is_ratio)
            accumulated_coef_1           .append(chunk_coef_1)
            grad_inputs_j[:] = chunk_grad_input
            sc_grad_inputs_j[:] = chunk_sc_grad
        pass

        from unsloth_zoo.temporary_patches.utils import torch_compile_with_fallback
        accumulate_chunk = torch_compile_with_fallback(
            fullgraph = True,
            # [TODO] Dynamic marking causes torch.compile errors if sequence length is long
            dynamic = True,
            options = torch_compile_options,
        )(accumulate_chunk if _sc_correction is None else accumulate_chunk_sc)

        # Dynamo recompiles when a column slice's storage offset changes; contiguous() resets it to 0.
        _new_logps, _input_ids, _mask, _advantages = (
            x.contiguous() for x in (_new_logps, _input_ids, _mask, _advantages)
        )
        _old_logps, _ref_logps, _sampling_per_token_logps = (
            None if x is None else x.contiguous() for x in (_old_logps, _ref_logps, _sampling_per_token_logps)
        )
        grad_inputs = torch.empty_like(_new_logps)
        grad_inputs_chunks = torch.chunk(grad_inputs,        chunks = n_chunks, dim = 0)
        new_logps  = torch.chunk(_new_logps, chunks = n_chunks, dim = 0)
        if _old_logps is not None:
            old_logps  = torch.chunk(_old_logps, chunks = n_chunks, dim = 0)
        else:
            old_logps = [None] * n_chunks
        if _ref_logps is not None:
            ref_logps  = torch.chunk(_ref_logps, chunks = n_chunks, dim = 0)
        else:
            ref_logps = [None] * n_chunks
        if _sampling_per_token_logps is not None:
            sampling_per_token_logps  = torch.chunk(_sampling_per_token_logps, chunks = n_chunks, dim = 0)
        else:
            sampling_per_token_logps = [None] * n_chunks
        input_ids          = torch.chunk(_input_ids,         chunks = n_chunks, dim = 0)
        mask               = torch.chunk(_mask,              chunks = n_chunks, dim = 0)
        advantages         = torch.chunk(_advantages,        chunks = n_chunks, dim = 0)
        if _sc_correction is not None:
            sc_correction  = torch.chunk(_sc_correction.detach().to(torch.float32), chunks = n_chunks, dim = 0)
            sc_grad_chunks = torch.chunk(sc_grad_inputs,     chunks = n_chunks, dim = 0)

        scaling = scaler.get_scale() if scaler is not None else 1.0
        # A float scale is a dynamo guard (recompile per change); a float32 0-dim tensor is not.
        if scaler is not None and not torch.is_tensor(scaling):
            scaling = torch.full((), float(scaling), dtype = torch.float32, device = device)

        for _chunk_index, (grad_inputs_j, new_logps_j, old_logps_j, ref_logps_j, sampling_per_token_logps_j, input_ids_j, mask_j, advantages_j, ) in \
            enumerate(zip(grad_inputs_chunks, new_logps, old_logps, ref_logps, sampling_per_token_logps, input_ids, mask, advantages)):
            if _sc_correction is not None:
                accumulate_chunk(
                    new_logps_j, old_logps_j, ref_logps_j, sampling_per_token_logps_j, input_ids_j, mask_j,
                    advantages_j, scaling, grad_inputs_j, sc_correction[_chunk_index], sc_grad_chunks[_chunk_index],
                )
                continue

            accumulate_chunk(
                new_logps_j,
                old_logps_j,
                ref_logps_j,
                sampling_per_token_logps_j,
                input_ids_j,
                mask_j,
                advantages_j,
                scaling,
                grad_inputs_j,
            )
        pass

        grad_inputs                  .div_(n_chunks)
        if sc_grad_inputs is not None:
            sc_grad_inputs.div_(n_chunks)
        accumulated_loss             .div_(n_chunks)
        accumulated_completion_length.div_(n_chunks)
        accumulated_mean_kl          .div_(n_chunks)

        if _sampling_per_token_logps is not None:
            accumulated_delta = torch.cat(accumulated_delta, dim=0)
            accumulated_flat_is_ratio = torch.cat(accumulated_flat_is_ratio, dim=0)
        else:
            accumulated_delta = None
            accumulated_flat_is_ratio = None
        accumulated_coef_1  = torch.cat(accumulated_coef_1, dim=0)
        ctx.save_for_backward(grad_inputs)
        ctx.sc_grad_inputs = sc_grad_inputs
        ctx.upstream_scale = upstream_scale
        return (
            accumulated_loss,
            accumulated_completion_length,
            accumulated_mean_kl,
            accumulated_delta,
            accumulated_flat_is_ratio,
            accumulated_coef_1
        )
    pass

    @staticmethod
    def backward(ctx, grad_output, dcompletion_length, dmean_kl, ddelta, ddflat_is_ratio, dcoef_1):
        (grad_input,) = ctx.saved_tensors
        sc_grad_input = getattr(ctx, "sc_grad_inputs", None)
        if ctx.upstream_scale is not None:
            grad_input = grad_input * (grad_output * ctx.upstream_scale)
            if sc_grad_input is not None:
                sc_grad_input = sc_grad_input * (grad_output * ctx.upstream_scale)
        return (grad_input, None, None, None, None, None, None, None, None, None, None, None, None, sc_grad_input)

def _unsloth_seq_packing_verify_verdict(model, kind, diff, result, ref, cmask):
    """Returns kill/cap/skip; one narrow mismatch (few tokens, small share) on verified packing only skips."""
    strikes_attr = f"_unsloth_seq_packing_{kind}_strikes"
    strikes = int(getattr(model, strikes_attr, 0) or 0)
    verified_T_attr = f"_unsloth_seq_packing_{kind}_verified_T"
    verified = int(getattr(model, verified_T_attr, 0) or 0) > 0
    if verified and strikes < 1:
        live = cmask > 0
        bad = int((((result.detach().float() - ref.float()).abs() >= 7e-1) & live).sum())
        if bad <= 2 and bad * 100 <= int(live.sum()):
            setattr(model, strikes_attr, strikes + 1)
            # Even a smaller batch must verify again before its packed scores can be trusted.
            setattr(model, verified_T_attr, 0)
            setattr(model, f"_unsloth_seq_packing_{kind}_verified_seg", 0)
            return "skip"
    setattr(model, strikes_attr, strikes + 1)
    return "kill" if diff >= 1.5 else "cap"

def _unsloth_seq_packing_moe_noise(model, result, ref, cmask):
    """True when a failed MoE self-verify looks like sparse top-k routing noise, not a cross-document leak."""
    import os

    if os.environ.get("UNSLOTH_GRPO_PACKING_MOE_NOISE", "1").strip().lower() in (
        "0",
        "false",
        "no",
        "off",
    ):
        return False
    try:
        config = getattr(model, "config", None)
        configs = [config]
        get_text_config = getattr(config, "get_text_config", None)
        if callable(get_text_config):
            configs.append(get_text_config())
        keys = ("num_experts", "num_local_experts", "n_routed_experts", "moe_num_experts")
        if not any(
            isinstance(getattr(c, k, None), int) and getattr(c, k) > 1
            for c in configs
            if c is not None
            for k in keys
        ):
            return False
        live = cmask > 0
        n = int(live.sum())
        if n < 64:
            return False
        d = (result.detach().float() - ref.detach().float()).abs().masked_fill(~live, 0.0)
        if not bool(d.isfinite().all()):
            return False
        if float(d.sum()) > 0.1 * n or int((d >= 0.7).sum()) * 50 > n:
            return False
        row_n = live.sum(dim = -1)
        row_bad = (d >= 0.25).sum(dim = -1)
        if bool(((row_n >= 8) & (row_bad * 2 >= row_n)).any()):
            return False
    except Exception:
        return False
    model._unsloth_seq_packing_moe_noise_passes = (
        int(getattr(model, "_unsloth_seq_packing_moe_noise_passes", 0) or 0) + 1
    )
    return True

def _unsloth_seq_packing_shape_noise(model, result, ref, cmask):
    """cuBLAS rounds a row differently inside a packed stream; a real packing bug shifts whole-document means."""
    import os

    if os.environ.get("UNSLOTH_GRPO_PACKING_SHAPE_NOISE", "1").strip().lower() in (
        "0",
        "false",
        "no",
        "off",
    ):
        return False
    try:
        live = cmask > 0
        n = int(live.sum())
        if n < 64:
            return False
        d = (result.detach().float() - ref.detach().float()).abs().masked_fill(~live, 0.0)
        if not bool(d.isfinite().all()):
            return False
        if int((d >= 0.7).sum()) * 100 > n:
            return False
        row_n = live.sum(dim = -1)
        rows = row_n >= 8
        if not bool(rows.any()):
            return False
        if float((d.sum(dim = -1)[rows] / row_n[rows]).max()) > 0.1:
            return False
    except Exception:
        return False
    model._unsloth_seq_packing_shape_noise_passes = (
        int(getattr(model, "_unsloth_seq_packing_shape_noise_passes", 0) or 0) + 1
    )
    return True

def _unsloth_seq_packing_rounding(
    model,
    input_ids,
    keep,
    lengths,
    bins,
    result,
    ref,
    cmask,
    autocast = None,
):
    """Rounding, not a leak: bf16 MoE moved one token 6.9 nats packed against alone (gpt-oss-20b)."""
    import os

    if os.environ.get("UNSLOTH_GRPO_PACKING_ROUNDING", "1").strip().lower() in (
        "0",
        "false",
        "no",
        "off",
    ):
        return False
    try:
        from unsloth.models.rl_replacements import _unsloth_seq_packing_rows_agree
        from unsloth.utils.packing import packed_texts_stay_apart

        if not _unsloth_seq_packing_rows_agree(result, ref, cmask):
            return False
        lo, hi = max(
            bins or [(0, len(lengths))], key = lambda b: sum(1 for n in lengths[b[0] : b[1]] if n > 0)
        )
        flat = input_ids[lo:hi][keep[lo:hi]].unsqueeze(0)
        apart = packed_texts_stay_apart(model, flat, [n for n in lengths[lo:hi] if n > 0], autocast)
        if UNSLOTH_ENABLE_LOGGING:
            print(f"[Unsloth] GRPO seq-packing: only rounding = {apart}", flush = True)
        if not apart:
            return False
    except Exception as error:
        if UNSLOTH_ENABLE_LOGGING:
            print(
                f"[Unsloth] GRPO seq-packing: the check for rounding could not run ({error!r})",
                flush = True,
            )
        return False
    model._unsloth_seq_packing_rounding_passes = (
        int(getattr(model, "_unsloth_seq_packing_rounding_passes", 0) or 0) + 1
    )
    return True

def _unsloth_seq_packing_rope_switch(model):
    """Length where the model's RoPE changes its frequencies (LongRoPE, dynamic NTK), else None."""
    config = getattr(model, "config", None)
    if hasattr(config, "get_text_config"):
        try:
            config = config.get_text_config()
        except Exception:
            pass
    scalings = []
    for scaling in (
        getattr(config, "rope_scaling", None),
        getattr(config, "rope_parameters", None),
    ):
        if isinstance(scaling, dict):
            # transformers 5 can key rope_parameters by layer type
            scalings.append(scaling)
            scalings.extend(v for v in scaling.values() if isinstance(v, dict))
    for scaling in scalings:
        if str(scaling.get("rope_type", scaling.get("type", ""))).lower() in (
            "longrope",
            "su",
            "dynamic",
        ):
            switch = (
                scaling.get("original_max_position_embeddings", None)
                or getattr(config, "original_max_position_embeddings", None)
                or getattr(config, "max_position_embeddings", None)
            )
            return int(switch) if switch else None
    return None

def _unsloth_seq_packing_verify_rows(
    lengths,
    completion_counts,
    trusted,
    limit = 3,
    model = None,
):
    """A trusted re-verify scores the last row (leaks reach it); every row if RoPE switches with length."""
    import os

    rows = [i for i, (n, c) in enumerate(zip(lengths, completion_counts)) if n >= 2 and c > 0]
    if (
        (not trusted)
        or limit is None
        or limit <= 0
        or len(rows) <= limit
        or os.environ.get("UNSLOTH_GRPO_SEQ_PACKING_VERIFY", "0") == "1"
        or (model is not None and _unsloth_seq_packing_rope_switch(model) is not None)
    ):
        return [i for i, n in enumerate(lengths) if n >= 2]
    pick = [rows[-1]]
    for i in (
        max(rows, key = lambda r: lengths[r]),
        max(rows, key = lambda r: completion_counts[r]),
    ):
        if i not in pick:
            pick.append(i)
    for i in sorted(rows, key = lambda r: -completion_counts[r]):
        if len(pick) >= limit:
            break
        if i not in pick:
            pick.append(i)
    return sorted(pick)

def _unsloth_seq_packing_trusted_bound(model, value):
    """Never widen across a RoPE frequency switch: a verify on one side does not cover the other."""
    import os

    value = int(value)
    # UNSLOTH_GRPO_SEQ_PACKING_VERIFY_GROWTH=1 trusts only the exact verified shape.
    try:
        growth = float(os.environ.get("UNSLOTH_GRPO_SEQ_PACKING_VERIFY_GROWTH", "2"))
    except ValueError:
        growth = 2.0
    if not growth > 1:
        return value
    switch = _unsloth_seq_packing_rope_switch(model)
    if switch is None:
        return int(growth * value)
    return min(int(growth * value), switch) if value <= switch else value

def grpo_accumulated_loss(
    trainer,
    input_ids,
    attention_mask,
    logits_to_keep,
    completion_mask,
    advantages,
    old_logps,
    ref_logps,
    n_chunks = -1,
    tool_mask = None,
    **kwargs,
):
    # All Unsloth Zoo code licensed under AGPL3
    # Body-local import so the copy inlined into the generated trainer cache resolves.
    try:
        from unsloth_zoo.rl_replacements import _warn_unsupported_grpo_options
        _warn_unsupported_grpo_options(trainer)
    except Exception:
        pass
    if not getattr(trainer, "_unsloth_grpo_penalty_warned", False):
        try:
            from unsloth_zoo.rl_replacements import grpo_warn_unreplayed_penalties
            grpo_warn_unreplayed_penalties(trainer)
        except Exception:
            pass
    if not getattr(trainer, "_unsloth_grpo_fp8_kv_warned", False):
        try:
            from unsloth_zoo.rl_replacements import grpo_warn_fp8_kv_cache_without_is
            grpo_warn_fp8_kv_cache_without_is(trainer)
        except Exception:
            pass

    # Body-local: this source is copied into the generated trainer without its imports.
    from unsloth_zoo.rl_replacements import (
        grpo_shared_vision_inputs as _grpo_get_vision_inputs,
        grpo_vision_chunks as _grpo_vision_chunks,
        grpo_chunked_hidden_states_logprobs as chunked_hidden_states_selective_log_softmax,
        chunked_selective_log_softmax,
        grpo_rollout_logps_as_old,
        grpo_rollout_as_old_ratio_metrics,
        grpo_rollout_old_fill_unscored,
        grpo_score_centering_term,
        grpo_score_centering_k,
        grpo_trainer_setting,
    )
    if os.environ.get("UNSLOTH_GRPO_LOGPROB_RECOMPUTE", "0") == "1":
        from unsloth_zoo.rl_replacements import (
            chunked_hidden_states_selective_log_softmax_recompute as chunked_hidden_states_selective_log_softmax,
        )
    _entropy_quantile = grpo_trainer_setting(trainer, "top_entropy_quantile", 1.0)
    _entropy_mask_on = (
        _entropy_quantile is not None and _entropy_quantile < 1.0
        and hasattr(trainer, "get_high_entropy_mask")
    )
    _entropy_coef = float(getattr(trainer, "entropy_coef", getattr(trainer.args, "entropy_coef", 0.0)) or 0.0)
    _adaptive_entropy = bool(grpo_trainer_setting(trainer, "use_adaptive_entropy", False)) and hasattr(trainer.args, "entropy_target")
    if _adaptive_entropy:
        from unsloth_zoo.rl_replacements import grpo_adaptive_entropy_coef as _grpo_adaptive_entropy_coef
        _entropy_coef = _grpo_adaptive_entropy_coef(trainer)
    _entropy_bonus_on = _entropy_coef != 0.0 or _adaptive_entropy
    _need_entropy = _entropy_mask_on or _entropy_bonus_on
    if _need_entropy:
        from unsloth_zoo.rl_replacements import (
            chunked_hidden_states_selective_log_softmax_recompute as _entropy_log_softmax,
            UnslothGRPOEntropyBonus as _UnslothGRPOEntropyBonus,
            grpo_entropy_bonus_weights as _grpo_entropy_bonus_weights,
            grpo_high_entropy_mask as _grpo_high_entropy_mask,
        )
    vision_inputs = _grpo_get_vision_inputs(kwargs)
    pixel_values = vision_inputs.get('pixel_values', None)
    image_grid_thw = vision_inputs.get('image_grid_thw', None)
    video_grid_thw = vision_inputs.get('video_grid_thw', None)
    if pixel_values is None:
        # Sentinel: video rows must take the vision path, as left and sequence packing move M-RoPE positions.
        pixel_values = vision_inputs.get('pixel_values_videos', None)
    # unsloth 2026.9.4 greps this source for "num_images", else raises "Please upgrade unsloth_zoo".
    num_images = vision_inputs.get('num_images', None)
    # Transformers 5.x requires these ids for some vision models.
    token_type_ids = vision_inputs.get('token_type_ids', None)
    mm_token_type_ids = vision_inputs.get('mm_token_type_ids', None)
    if mm_token_type_ids is not None or image_grid_thw is not None or video_grid_thw is not None:
        mm_token_type_ids = _unsloth_fix_mm_token_type_ids(
            trainer.processing_class, input_ids, mm_token_type_ids
        )
        vision_inputs['mm_token_type_ids'] = mm_token_type_ids
    # Set by unsloth when UNSLOTH_GRPO_ROLLOUT_LOGPROBS_AS_OLD=1 skipped the old-policy forward.
    _rollout_logps_as_old = bool(kwargs.pop("rollout_logps_as_old", False))
    _old_from_new = bool(kwargs.pop("old_logps_from_new", False)) and old_logps is None and not _rollout_logps_as_old
    _store_old = bool(kwargs.pop("store_old_logps", False)) and _old_from_new
    _row_keep = None
    _no_signal = False
    if torch.is_grad_enabled() and getattr(trainer, "state", None) is not None:
        # The state is new in each train(), so a resumed run counts its own steps.
        vars(trainer.state).setdefault("_unsloth_grpo_first_step", getattr(trainer.state, "global_step", 0))
    # StableReinforce sampler KL: an explicit kwarg wins over the config field; 0 is off.
    _sampler_kl_coef = kwargs.get("sampler_kl_coef", None)
    if _sampler_kl_coef is None:
        _sampler_kl_coef = getattr(trainer.args, "unsloth_sampler_kl_coef", 0.0)
    _sampler_kl_coef = float(_sampler_kl_coef or 0.0)
    _sampler_kl_estimator = kwargs.get("sampler_kl_estimator", None) or getattr(trainer.args, "unsloth_sampler_kl_estimator", None) or "k1"
    if _sampler_kl_estimator not in ("k1", "k3"):
        raise ValueError(f"Unsloth: sampler_kl_estimator must be 'k1' or 'k3', not {_sampler_kl_estimator!r}.")
    if not (0.0 <= _sampler_kl_coef < float("inf")):
        raise ValueError(f"Unsloth: sampler_kl_coef must be a finite float >= 0, not {_sampler_kl_coef!r}.")
    kwargs["sampler_kl_coef"] = _sampler_kl_coef
    kwargs["sampler_kl_estimator"] = _sampler_kl_estimator
    # TRL defaults the correction flag to True without vLLM too, but only applies the ratio with use_vllm.
    _sampling_logps_used = (
        (getattr(trainer, "use_vllm", False) and getattr(trainer, "vllm_importance_sampling_correction", False))
        or grpo_trainer_setting(trainer, "off_policy_mask_threshold") is not None
        or _rollout_logps_as_old
        or _sampler_kl_coef != 0.0
    )
    sampling_per_token_logps = kwargs.get("sampling_per_token_logps", None) if _sampling_logps_used else None
    temperature = kwargs.get("temperature", 1.0)
    logit_scale_multiply = kwargs.get("logit_scale_multiply", 0.0)
    logit_scale_divide   = kwargs.get("logit_scale_divide", 0.0)
    logit_softcapping    = kwargs.get("logit_softcapping", 0.0)
    prev_max_left_pad    = kwargs.get("max_left_pad", 0)

    _ = kwargs.pop("sampling_per_token_logps", None)
    kwargs["vllm_importance_sampling_cap"] = grpo_trainer_setting(trainer, "vllm_importance_sampling_cap")
    # Older TRL lacks this arg; token_truncate is its legacy clamp(max=cap) behavior.
    kwargs["vllm_importance_sampling_mode"] = grpo_trainer_setting(trainer, "vllm_importance_sampling_mode") or "token_truncate"
    # Opt-in for TRL versions without the field or the geometric modes.
    if os.environ.get("UNSLOTH_GRPO_VLLM_IS_MODE", ""):
        kwargs["vllm_importance_sampling_mode"] = os.environ["UNSLOTH_GRPO_VLLM_IS_MODE"]
    # Like TRL, only check the mode where it is used: with the correction off it stays a no-op.
    if getattr(trainer, "use_vllm", False) and getattr(trainer, "vllm_importance_sampling_correction", False) and kwargs["vllm_importance_sampling_mode"] not in (
        "token_truncate", "token_mask", "sequence_truncate", "sequence_mask", "geometric_truncate", "geometric_mask",
    ):
        raise ValueError(f"Unsloth: unknown vLLM importance sampling mode {kwargs['vllm_importance_sampling_mode']}.")
    # TRL validates this in __init__, before the env override: get_gamma_weights sums a per-token log ratio.
    if (
        kwargs.get("loss_type", getattr(trainer, "loss_type", None)) == "vespo"
        and getattr(trainer, "use_vllm", False)
        and getattr(trainer, "vllm_importance_sampling_correction", False)
        and kwargs["vllm_importance_sampling_mode"] not in ("token_truncate", "token_mask")
    ):
        raise ValueError(
            "Unsloth: VESPO loss requires vllm_importance_sampling_mode to be 'token_truncate' or 'token_mask'. "
            f"Got: {kwargs['vllm_importance_sampling_mode']}."
        )
    kwargs["vllm_importance_sampling_clip_min"] = grpo_trainer_setting(trainer, "vllm_importance_sampling_clip_min")
    kwargs["vllm_importance_sampling_clip_max"] = grpo_trainer_setting(trainer, "vllm_importance_sampling_clip_max")
    kwargs["get_sapo_token_loss"] = trainer.get_sapo_token_loss if hasattr(trainer, "get_sapo_token_loss") else None
    kwargs["sapo_temperature_pos"] = trainer.args.sapo_temperature_pos if hasattr(trainer.args, "sapo_temperature_pos") else None
    kwargs["sapo_temperature_neg"] = trainer.args.sapo_temperature_neg if hasattr(trainer.args, "sapo_temperature_neg") else None
    kwargs["get_gamma_weights"] = trainer.get_gamma_weights if hasattr(trainer, "get_gamma_weights") else None
    kwargs["vespo_k_pos"] = trainer.args.vespo_k_pos if hasattr(trainer.args, "vespo_k_pos") else 2.0
    kwargs["vespo_k_neg"] = trainer.args.vespo_k_neg if hasattr(trainer.args, "vespo_k_neg") else 3.0
    kwargs["vespo_lambda_pos"] = trainer.args.vespo_lambda_pos if hasattr(trainer.args, "vespo_lambda_pos") else 3.0
    kwargs["vespo_lambda_neg"] = trainer.args.vespo_lambda_neg if hasattr(trainer.args, "vespo_lambda_neg") else 2.0
    off_policy_mask_threshold = grpo_trainer_setting(trainer, "off_policy_mask_threshold")
    kwargs["off_policy_mask_threshold"] = off_policy_mask_threshold
    # TRL 0.27.1 renamed a get_off_policy_mask argument (trl#4857): cache one adapter, new closures recompile.
    _off_policy_mask_fn = trainer.get_off_policy_mask if hasattr(trainer, "get_off_policy_mask") else None
    if _off_policy_mask_fn is None or off_policy_mask_threshold is None:
        kwargs["get_off_policy_mask"] = None
    else:
        _adapter = getattr(trainer, "_unsloth_off_policy_mask_adapter", None)
        # Compare with !=, not `is not`: each access returns a fresh bound method, which would force recompiles.
        if getattr(_adapter, "_unsloth_wrapped", None) != _off_policy_mask_fn:
            import inspect as _inspect
            try:
                _params = _inspect.signature(_off_policy_mask_fn).parameters
            except (TypeError, ValueError):
                _params = {}
            if "old_per_token_logps" in _params and "sampling_per_token_logps" not in _params:
                # TRL 0.27.0 named the mismatch-logprobs parameter old_per_token_logps.
                def _adapter(advantages, per_token_logps, sampling_per_token_logps, mask, off_policy_threshold):
                    return _off_policy_mask_fn(
                        advantages=advantages,
                        per_token_logps=per_token_logps,
                        old_per_token_logps=sampling_per_token_logps,
                        mask=mask,
                        off_policy_threshold=off_policy_threshold,
                    )
            else:
                def _adapter(advantages, per_token_logps, sampling_per_token_logps, mask, off_policy_threshold):
                    return _off_policy_mask_fn(
                        advantages=advantages,
                        per_token_logps=per_token_logps,
                        sampling_per_token_logps=sampling_per_token_logps,
                        mask=mask,
                        off_policy_threshold=off_policy_threshold,
                    )
            _adapter._unsloth_wrapped = _off_policy_mask_fn
            trainer._unsloth_off_policy_mask_adapter = _adapter
        kwargs["get_off_policy_mask"] = _adapter
    # Read inside the compiled loss to gate the IS ratio, which the off-policy mask must not gate.
    kwargs["vllm_importance_sampling_correction"] = getattr(trainer, "vllm_importance_sampling_correction", False)
    # Older TRL has no such field and False is correct there.
    kwargs["use_bias_correction_kl"] = getattr(trainer.args, "use_bias_correction_kl", False)
    kwargs["use_vllm"] = trainer.use_vllm
    # Eval batches are not split or accumulated, so keep the full count.
    _training = getattr(getattr(trainer, "model", None), "training", True)
    kwargs["steps_per_generation"] = getattr(trainer.args, "steps_per_generation", None) if _training else None
    # Generated trainers still pass unsloth_num_chunks; nothing downstream reads it.
    try:
        from unsloth_zoo.rl_replacements import _warn_deprecated_n_chunks
        _warn_deprecated_n_chunks(n_chunks)
    except Exception:
        pass

    if kwargs["vllm_importance_sampling_clip_max"] is None and kwargs["vllm_importance_sampling_cap"] is not None:
        kwargs["vllm_importance_sampling_clip_min"] = 0
        kwargs["vllm_importance_sampling_clip_max"] = kwargs["vllm_importance_sampling_cap"]
    # "lower_upper" (either side may be empty), e.g. "0.999_1.001".
    _is_clip_env = os.environ.get("UNSLOTH_GRPO_VLLM_IS_CLIP", "")
    if _is_clip_env:
        from unsloth_zoo.rl_replacements import grpo_parse_is_clip as _grpo_parse_is_clip
        kwargs["vllm_importance_sampling_clip_min"], kwargs["vllm_importance_sampling_clip_max"] = _grpo_parse_is_clip(
            _is_clip_env, kwargs["vllm_importance_sampling_mode"],
        )
    _kl_cap = os.environ.get("UNSLOTH_GRPO_KL_CAP", "clamp").strip().lower() or "clamp"
    if _kl_cap not in ("clamp", "linear", "none"):
        raise ValueError(f"Unsloth: UNSLOTH_GRPO_KL_CAP must be 'clamp', 'linear' or 'none', not {_kl_cap!r}.")
    kwargs["kl_cap"] = _kl_cap
    # verl rollout_rs rejection, applied with the vLLM IS ratio.
    from unsloth_zoo.rl_replacements import grpo_parse_rollout_rs as _grpo_parse_rollout_rs
    _rollout_rs = _grpo_parse_rollout_rs(
        os.environ.get("UNSLOTH_GRPO_ROLLOUT_RS", ""), os.environ.get("UNSLOTH_GRPO_ROLLOUT_RS_THRESHOLD", ""),
    )
    if _rollout_rs is not None:
        kwargs["rollout_rs"] = _rollout_rs
    _rs_retained = False
    _rs_fixed_keep = None
    # grpo_compute_loss rejects only with the vLLM IS correction on, or rollout logprobs as pi_old.
    if _rollout_rs is not None and (
        (kwargs["use_vllm"] and kwargs["vllm_importance_sampling_correction"]) or _rollout_logps_as_old
    ):
        from unsloth_zoo.rl_replacements import grpo_parse_rollout_rs_normalize as _grpo_parse_rollout_rs_normalize
        _rs_retained = _grpo_parse_rollout_rs_normalize(os.environ.get("UNSLOTH_GRPO_ROLLOUT_RS_NORMALIZE", "")) == "retained"
    if _rs_retained:
        if kwargs.get("sample_weight", None) is not None:
            raise ValueError("Unsloth: UNSLOTH_GRPO_ROLLOUT_RS_NORMALIZE=retained cannot combine with GRPO sample weights, which fix the normaliser at generation.")
        # grpo / sapo / bnpo: counted per row or micro-batch inside grpo_compute_loss.
        kwargs["rollout_rs_retained"] = True
        if _training and kwargs.get("loss_type", "grpo") in ("cispo", "dapo", "vespo"):
            # The generation batch's retained count over every process.
            from unsloth_zoo.rl_replacements import grpo_rollout_rs_retained_items as _grpo_rollout_rs_retained_items
            kwargs["num_items_in_batch"] = _grpo_rollout_rs_retained_items(trainer, _rollout_rs)
            _rs_fixed_keep = getattr(old_logps, "_unsloth_rollout_rs_keep", None)
            if _rs_fixed_keep is None:
                raise ValueError("Unsloth: UNSLOTH_GRPO_ROLLOUT_RS_NORMALIZE=retained cannot find this micro-batch among the buffered generation batch.")
    # =1 also forwards zero-advantage rows; =0 logs none.
    _rollout_metrics_env = os.environ.get("UNSLOTH_GRPO_ROLLOUT_METRICS", "").strip().lower()
    _rollout_metrics_all_rows = _rollout_metrics_env in ("1", "true", "yes", "on")
    _rollout_metrics_on = _rollout_metrics_all_rows or (
        _rollout_metrics_env == "" and isinstance(getattr(trainer, "_metrics", None), dict)
    )

    if not hasattr(trainer, '_autocast_dtype'):
        # "no" is float32 training (a T4 / V100 without bfloat16): autocasting it to bfloat16 raises there.
        _mixed_precision = os.environ.get('ACCELERATE_MIXED_PRECISION', 'fp16')
        trainer._autocast_dtype = None if _mixed_precision == 'no' else (torch.float16 if _mixed_precision == 'fp16' else torch.bfloat16)
        if os.environ.get('UNSLOTH_FORCE_FLOAT32', '0') == '1': trainer._autocast_dtype = None
    pass
    # Restored in `finally`: an OOM or interrupt must not leave later forwards returning hidden states.
    _manual_ddp_token = None
    _unsloth_prior_hidden_states = os.environ.get("UNSLOTH_RETURN_HIDDEN_STATES")
    os.environ["UNSLOTH_RETURN_HIDDEN_STATES"] = "0" if _unsloth_grpo_head_hooked(trainer.model) else "1"
    try:
        output_embeddings = trainer.model.get_output_embeddings()
        # A packed GGUF head gives a PackedHeadWeight here, which is scored without decoding all of it.
        _head_weight = getattr(output_embeddings, "unsloth_scoring_weight", lambda: output_embeddings.weight)
        lm_head = _head_weight()
        lm_head_bias = getattr(output_embeddings, "bias", None)
        # ZeRO-3 released the head after the forward: score with one gathered copy per call.
        _zero3_head = None
        from unsloth_zoo.fused_losses.cross_entropy_loss import unsloth_zero3_partitioned, unsloth_zero3_gathered
        if unsloth_zero3_partitioned(lm_head) or unsloth_zero3_partitioned(lm_head_bias):
            _zero3_head = (unsloth_zero3_gathered(lm_head), unsloth_zero3_gathered(lm_head_bias))
            lm_head, lm_head_bias = _zero3_head

        # UNSLOTH_VLLM_FP32_LM_HEAD: eager scorers share one fp32 head copy per call across mini-batches.
        import inspect as _inspect
        from unsloth_zoo.rl_replacements import chunked_hidden_states_selective_log_softmax as _projector
        from unsloth_zoo.temporary_patches.common import UNSLOTH_COMPILE_DISABLE as _scorer_eager
        from unsloth_zoo.temporary_patches.utils import (
            zero3_partitioned_training as _zero3_training,
            _devices_without_native_bf16 as _no_native_bf16,
        )
        from unsloth_zoo.fused_losses import chunked_logprob as _chunked_lp
        _projector_params = _inspect.signature(_projector).parameters
        _fp32_lm_head = _projector_params["fp32_lm_head"].default is True or (
            "fp32_lm_head_cuda" in _projector_params and _projector_params["fp32_lm_head_cuda"].default is True
            and _chunked_lp.fp32_lm_head_auto_ok(lm_head)
        )
        try:
            import torch._functorch.config as _functorch_config
            # A backward compiled outside autocast saves the scorer's in-graph fp32 cast per call: pre-cast once.
            _backward_autocast_off = getattr(_functorch_config, "backward_pass_autocast", None) == "off"
        except Exception:
            _backward_autocast_off = False
        # Pre-cast only heads without a float32-out path: a copy would turn those kernels into fp32 GEMMs.
        _fp32_copy = _fp32_lm_head and not (
            _chunked_lp.fused_fp32_logits_ok(lm_head) or _chunked_lp.fp32_out_linear_ok(lm_head)
        )
        _fp32_precast = _fp32_copy and (
            os.environ.get("UNSLOTH_GRPO_LOGPROB_RECOMPUTE", "0") == "1"
            or _scorer_eager or _zero3_training()
            # Without autocast the compiled scorer keeps its fp32 head as given: share one pre-cast copy.
            or trainer._autocast_dtype is None or not getattr(trainer, "_autocast_enabled", True)
            or _backward_autocast_off
            or (lm_head.dtype == torch.bfloat16 and (lm_head.device.type, lm_head.device.index) in _no_native_bf16())
        )
        _fp32_cache = {}

        def _fp32_bind(entropy = False):
            nonlocal lm_head, lm_head_bias
            if not _fp32_copy or lm_head.dtype == torch.float32 or not (_fp32_precast or entropy):
                return
            # FSDP2 unshard / ZeRO-3 gather swap the objects; a grad-mode change needs a fresh cast too.
            key = (lm_head, lm_head_bias, torch.is_grad_enabled())
            if _fp32_cache.get("key") is None or any(a is not b for a, b in zip(_fp32_cache["key"], key)):
                bias = None if lm_head_bias is None else lm_head_bias.to(torch.float32)
                _fp32_cache.update(key = key, value = (lm_head.to(torch.float32), bias))
            lm_head, lm_head_bias = _fp32_cache["value"]

        def _refresh_lm_head():
            # FSDP2's forward unshard swaps the Parameters: earlier bindings are metadata-only until then.
            nonlocal lm_head, lm_head_bias
            if _zero3_head is not None:
                lm_head, lm_head_bias = _zero3_head
                return
            from unsloth_zoo.fused_losses.cross_entropy_loss import unsloth_fsdp_unshard
            unsloth_fsdp_unshard(output_embeddings)
            lm_head = _head_weight()
            lm_head_bias = getattr(output_embeddings, "bias", None)

        from unsloth_zoo.rl_replacements import grpo_sampling_mask_support, grpo_truncated_support_kwargs
        _sampling_support = grpo_sampling_mask_support(trainer, kwargs.pop("sampling_mask", None))
        _support_kwargs = grpo_truncated_support_kwargs(trainer) if _sampling_support is None else {}
        # old / ref logps must be scored over the same kept set: mixing normalisations would bias every ratio.
        if _support_kwargs and (old_logps is not None or ref_logps is not None) \
                and not getattr(trainer, "_unsloth_truncated_support_scored", False):
            if not getattr(trainer, "_unsloth_truncated_support_refused", False):
                from unsloth_zoo.log import logger as _zoo_logger
                _zoo_logger.warning(
                    "Unsloth: kept-set scoring (UNSLOTH_GRPO_TRUNCATED_SUPPORT=1, or automatic for truncated "
                    "vLLM rollouts feeding the IS correction) needs an unsloth build that scores the "
                    "old / reference logprobs over the same kept set. Ignoring it: pip install -U unsloth"
                )
                trainer._unsloth_truncated_support_refused = True
            _support_kwargs = {}
        if _support_kwargs and getattr(trainer, "_unsloth_truncated_support_refused", False):
            # Unsloth found the scored policy is not the sampler, so its own kept set would not be vLLM's either.
            _support_kwargs = {}
        if _support_kwargs:
            from functools import partial
            from unsloth_zoo.rl_replacements import _GRPO_TRUNCATED_SUPPORT_STATS as _support_stats
            _support_stats["on"] += 1
            if os.environ.get("UNSLOTH_GRPO_LOGPROB_RECOMPUTE", "0") == "1":
                # The recompute helper is full-vocabulary only; the kept set needs the GRPO dispatcher.
                from unsloth_zoo.rl_replacements import (
                    grpo_chunked_hidden_states_logprobs as chunked_hidden_states_selective_log_softmax,
                )
                if not getattr(trainer, "_unsloth_truncated_support_recompute_warned", False):
                    from unsloth_zoo.log import logger as _zoo_logger
                    _zoo_logger.warning(
                        "Unsloth: UNSLOTH_GRPO_LOGPROB_RECOMPUTE=1 is not used with UNSLOTH_GRPO_TRUNCATED_SUPPORT=1; "
                        "the logprobs are scored with the standard helper over the kept set."
                    )
                    trainer._unsloth_truncated_support_recompute_warned = True
            chunked_hidden_states_selective_log_softmax = partial(
                chunked_hidden_states_selective_log_softmax, **_support_kwargs,
            )
            chunked_selective_log_softmax = partial(chunked_selective_log_softmax, **_support_kwargs)
        if _sampling_support is not None:
            _support_kwargs = {"support_sampling_mask": _sampling_support}
            chunked_hidden_states_selective_log_softmax = _sampling_support.hidden_logps
            chunked_selective_log_softmax = _sampling_support.raw_logps
        # Unsloth keeps _autocast_dtype set when it turns autocast off (float32 training without bfloat16).
        _autocast_on = trainer._autocast_dtype is not None and getattr(trainer, "_autocast_enabled", True)
        dtype_bytes = 16 if _autocast_on and trainer._autocast_dtype in [torch.float16, torch.bfloat16] else 32
        if _support_kwargs:
            # Kept-set scoring saves one more float32 [rows, vocab] tensor per chunk for the backward.
            dtype_bytes = dtype_bytes * 2

        total_rows = input_ids.shape[0]
        seq_len = input_ids.shape[1]
        hidden_dim = lm_head.shape[1]
        vocab_dim = lm_head.shape[0]
        # Imported here: this body is copied into the generated trainer.
        from unsloth_zoo.rl_replacements import grpo_forwards_are_collective, grpo_agree_mini_batch
        # Covers FSDP2 sharding and DeepSpeed ZeRO-3; Core's old / ref scoring uses the same predicate.
        _collective_forwards = grpo_forwards_are_collective(trainer.model)

        if trainer.args.unsloth_grpo_mini_batch is None:
            # Sized per call: caching in args would freeze the first step's plan.
            B, multiplier = autotune_batch_and_chunks(
                total_rows, seq_len, hidden_dim, vocab_dim, dtype_bytes, trainer.args.unsloth_logit_chunk_multiplier
            )
            # Rows per forward -> split count; floor division would put more rows in one forward than fit.
            B = max(1, -(-total_rows // B))
            if _collective_forwards:
                B = grpo_agree_mini_batch(B, input_ids.device)
        else:
            if trainer.args.unsloth_grpo_mini_batch > total_rows:
                B = total_rows
            else:
                B = trainer.args.unsloth_grpo_mini_batch

            if trainer.args.unsloth_logit_chunk_multiplier is None:
                multiplier = max(4, seq_len // 4096)
            else:
                multiplier = trainer.args.unsloth_logit_chunk_multiplier

        # Score centering: the vLLM top-k head of every completion token, in TRL's [prompt | completion] layout.
        _sc_ids = _sc_logps = None
        _sc_head_list = []
        _sc_k = 0
        if kwargs.get("loss_type", "grpo") == "reinforce" and getattr(trainer, "use_vllm", False):
            from unsloth_zoo.rl_replacements import grpo_score_centering_k as _sc_enabled_k
            _sc_k = _sc_enabled_k(trainer, kwargs, _rollout_logps_as_old, bool(_support_kwargs))
            if _sc_k:
                from unsloth_zoo.score_centering import lookup_rollout_topk as _sc_lookup
                _sc_ids, _sc_logps, _sc_matched = _sc_lookup(
                    input_ids, logits_to_keep, _sc_k, trainer.processing_class.pad_token_id,
                )
        if not _sc_k and os.environ.get("UNSLOTH_GRPO_SCORE_CENTERING", "0").strip().lower() not in ("", "0", "false", "off", "no"):
            if not (kwargs.get("loss_type", "grpo") == "reinforce" and getattr(trainer, "use_vllm", False)) \
                    and not getattr(trainer, "_unsloth_score_centering_off_warned", False):
                # grpo_score_centering_k already warns for its own refusals; only uncalled runs warn here.
                from unsloth_zoo.log import logger as _zoo_logger
                _zoo_logger.warning(
                    "Unsloth: UNSLOTH_GRPO_SCORE_CENTERING is set, but score centering needs loss_type = "
                    f"\"reinforce\" with vLLM rollouts (use_vllm = True); this run has loss_type = "
                    f"{kwargs.get('loss_type', 'grpo')!r}, use_vllm = {getattr(trainer, 'use_vllm', False)}. "
                    "Score centering is off for this run."
                )
                trainer._unsloth_score_centering_off_warned = True
            # Score centering is off for this loss: stop the generate wrapper recording heads nobody reads.
            from unsloth_zoo.score_centering import pause_score_centering_record as _sc_pause
            _sc_pause()

        # The text path rebuilds completion_mask from ids, which would undo TRL's mask_truncated_completions zeroing.
        kept_completion_rows = None
        if (
            pixel_values is None
            and getattr(trainer, "mask_truncated_completions", False)
            and torch.is_tensor(completion_mask)
            and completion_mask.dim() == 2
            and completion_mask.shape[0] == input_ids.shape[0]
        ):
            kept_completion_rows = completion_mask.sum(dim = 1, keepdim = True) > 0

        prompt_real_mask = None
        if pixel_values is None:
            left_pad_tokens_per_prompt = calculate_pad_tokens_in_prompt(input_ids, logits_to_keep, trainer.processing_class.pad_token_id)

            # When pad == eos, a prompt may hold that id as a real token: take padding from TRL's attention mask.
            from unsloth_zoo.rl_replacements import grpo_prompt_real_mask, grpo_trainer_eos_token_ids
            _pad_id = trainer.processing_class.pad_token_id
            _eos_ids = grpo_trainer_eos_token_ids(trainer)
            _distinct_pad = _pad_id not in _eos_ids
            _defer_pad_check = _distinct_pad and old_logps is None and ref_logps is None
            prompt_real_mask = grpo_prompt_real_mask(
                input_ids, attention_mask, logits_to_keep, _pad_id,
                eos_token_ids = _eos_ids, host_read = not _distinct_pad,
            )
            # Old / ref logps must use the same prompt layout, or the columns do not line up.
            _logps_prompt_from_mask = getattr(trainer, "_unsloth_grpo_logps_prompt_from_mask", False)
            if prompt_real_mask is not None and not (
                (old_logps is None or _logps_prompt_from_mask or getattr(old_logps, "_unsloth_grpo_prompt_from_mask", False))
                and (ref_logps is None or _logps_prompt_from_mask)
            ):
                prompt_real_mask = None
            if prompt_real_mask is not None and not _defer_pad_check:
                left_pad_tokens_per_prompt = (~prompt_real_mask[:, :-logits_to_keep]).sum(dim = 1)

            from unsloth_zoo.rl_replacements import grpo_pad_is_eos_rows
            # TRL's completion_mask (still the incoming one here) tells the EOS from pad-id padding.
            pad_eos_rows = grpo_pad_is_eos_rows(trainer, input_ids[:, -logits_to_keep:], completion_mask = completion_mask)
            # Old / ref logps must have scored the EOS slot too, or a 0 logp would be mixed in.
            _logps_cover_eos = getattr(trainer, "_unsloth_grpo_logps_cover_eos", False)
            if pad_eos_rows is not None and not (
                (old_logps is None or _logps_cover_eos or getattr(old_logps, "_unsloth_grpo_covers_eos", False))
                and (ref_logps is None or _logps_cover_eos)
            ):
                pad_eos_rows = None
            if prompt_real_mask is not None:
                # The real-token mask already keeps every EOS TRL keeps, in place.
                pad_eos_rows = None

            # Precomputed logps fix the window width.
            _eos_any = None
            if old_logps is not None:
                max_left_pad = old_logps.shape[1] - logits_to_keep
            elif ref_logps is not None:
                max_left_pad = ref_logps.shape[1] - logits_to_keep
            elif _defer_pad_check and prompt_real_mask is not None:
                kept = prompt_real_mask[:, -logits_to_keep:] & (input_ids[:, -logits_to_keep:] == _pad_id)
                max_left_pad, _has_kept_pad = torch.stack(
                    [torch.max(left_pad_tokens_per_prompt), kept.any().to(left_pad_tokens_per_prompt.dtype)]
                ).tolist()
                if not _has_kept_pad:
                    prompt_real_mask = None
            elif pad_eos_rows is not None:
                max_left_pad, _eos_any = torch.stack(
                    [torch.max(left_pad_tokens_per_prompt), pad_eos_rows.any().to(left_pad_tokens_per_prompt.dtype)]
                ).tolist()
            else:
                max_left_pad = torch.max(left_pad_tokens_per_prompt).item()
            # No row ends on an EOS that shares the pad id: the id rule is exact, and PrefixGrouper can stay on.
            if pad_eos_rows is not None and not (pad_eos_rows.any().item() if _eos_any is None else _eos_any):
                pad_eos_rows = None

            if prompt_real_mask is None:
                input_ids = left_pack_padding(input_ids, trainer.processing_class.pad_token_id)
            else:
                # left_pack_padding, keyed on the real-token mask instead of the pad id.
                _real_order = torch.argsort(prompt_real_mask, dim = 1, descending = True, stable = True)
                input_ids = torch.gather(input_ids, 1, _real_order)
                prompt_real_mask = torch.gather(prompt_real_mask, 1, _real_order)

            completion_input_ids = input_ids[:, -(logits_to_keep +max_left_pad):]
            completion_mask = create_completion_attention_mask(
                completion_input_ids, left_pad_tokens_per_prompt, max_left_pad, trainer.processing_class.pad_token_id,
                eos_rows = pad_eos_rows,
                real_mask = None if prompt_real_mask is None else prompt_real_mask[:, -completion_input_ids.shape[1]:],
            ).to(attention_mask.dtype)

            if _sampling_support is not None:
                _sampling_support.starts = max_left_pad - left_pad_tokens_per_prompt
            if sampling_per_token_logps is not None:
                sampling_per_token_logps = align_logprobs_with_mask(sampling_per_token_logps, completion_mask)
            else:
                sampling_per_token_logps = None
            # Per-token advantages arrive in the completion layout; (B, 1) stays a row broadcast.
            if torch.is_tensor(advantages) and advantages.dim() == 2 and advantages.shape[1] > 1 \
                    and advantages.shape != completion_mask.shape:
                advantages = align_logprobs_with_mask(advantages, completion_mask)
            if _sc_ids is not None:
                from unsloth_zoo.score_centering import align_topk_with_mask as _sc_align
                _sc_ids = _sc_align(_sc_ids, completion_mask, -1)
                _sc_logps = _sc_align(_sc_logps, completion_mask, float("-inf"))
            completion_mask = align_completion_tool_mask(tool_mask, completion_mask)
            attention_mask =  input_ids != trainer.processing_class.pad_token_id
            if prompt_real_mask is not None:
                # Real tokens that share the pad id stay visible.
                attention_mask = prompt_real_mask.clone()
            if pad_eos_rows is not None:
                # The kept EOS is a real token: the packed forward below must score it.
                _eos_width = completion_input_ids.shape[1]
                attention_mask[:, -_eos_width:] |= create_completion_attention_mask(
                    completion_input_ids, left_pad_tokens_per_prompt, max_left_pad,
                    trainer.processing_class.pad_token_id, eos_rows = pad_eos_rows,
                )
            attention_mask = attention_mask.to(attention_mask.dtype)
        else:
            pad_eos_rows = None
            completion_input_ids = input_ids[:, -logits_to_keep:]
            completion_mask = align_completion_tool_mask(tool_mask, completion_mask)

        if _rollout_logps_as_old:
            old_logps, sampling_per_token_logps = grpo_rollout_logps_as_old(sampling_per_token_logps, old_logps)

        # Taken before the zero-advantage row skip: the early compile below judges the whole micro-batch.
        _pg_warm_src = None
        if pixel_values is None:   # text only: vision paths have no left-pad counts here
            _pg_warm_real = attention_mask.to(torch.bool) if (pad_eos_rows is not None or prompt_real_mask is not None) \
                and torch.is_tensor(attention_mask) else None
            _pg_warm_src = (input_ids, left_pad_tokens_per_prompt, -(-total_rows // max(B, 1)) * input_ids.shape[1],
                            _pg_warm_real)
        # Skip zero-advantage rows (beta = 0, no entropy). Off for vision, rollout-logps pi_old, DeepSpeed /
        # FSDP (collective forwards), random forwards (masks shift), per-expert MoE layouts (None grads change AdamW).
        # cispo / sapo / vespo: per-token loss is A times a finite weight, so loss and grad are 0 at A = 0.
        _row_keep = None
        _full_rows = total_rows
        _zero_advantage_ok = (
            os.environ.get("UNSLOTH_GRPO_SKIP_ZERO_ADVANTAGE", "1") != "0"
            and float(getattr(trainer, "beta", 0.0) or 0.0) == 0.0
            # The sampler KL, like the reference KL, gives zero-advantage rows a gradient.
            and _sampler_kl_coef == 0.0
            and kwargs.get("loss_type", "grpo") in ("grpo", "bnpo", "dr_grpo", "dapo", "cispo", "sapo", "vespo", "luspo")
            and not _need_entropy
            and not _rollout_logps_as_old
            and not _rollout_metrics_all_rows
            # Retained bnpo counts the skipped rows' kept tokens, which needs their forward.
            and not (_rs_retained and kwargs.get("loss_type", "grpo") == "bnpo")
            and not _collective_forwards
            and not getattr(trainer, "is_deepspeed_enabled", False)
            and not getattr(trainer, "is_fsdp_enabled", False)
        )
        _row_policy_ok = False
        from unsloth_zoo.rl_replacements import grpo_no_signal as _grpo_no_signal
        if _zero_advantage_ok and (
            (pixel_values is None and token_type_ids is None and mm_token_type_ids is None)
            # Pictures: without other log-probs to compare with, no metric needs the scores.
            or (pixel_values is not None and old_logps is None and ref_logps is None and sampling_per_token_logps is None
                and not _store_old and _sc_ids is None and _grpo_no_signal(trainer, advantages))
        ):
            _row_policy_ok = getattr(trainer, "_unsloth_zero_advantage_policy_ok", None)
            if _row_policy_ok is None:
                from unsloth_zoo.rl_replacements import grpo_policy_is_stochastic, grpo_policy_rows_change_experts
                _row_policy_ok = not (
                    grpo_policy_is_stochastic(trainer.model) or grpo_policy_rows_change_experts(trainer.model, trainer)
                )
                trainer._unsloth_zero_advantage_policy_ok = _row_policy_ok
        if _row_policy_ok and pixel_values is not None:
            from unsloth_zoo.rl_replacements import grpo_pictures_reach_every_weight as _reach_every_weight
            _no_signal = _reach_every_weight(trainer.model, getattr(trainer, "optimizer", None))
            _row_policy_ok = False
        if _row_policy_ok:
            from unsloth_zoo.rl_replacements import grpo_zero_advantage_keep as _grpo_zero_advantage_keep
            # PrefixGrouper groups rows by prompt: pass the groups so a dropped row never makes its forward larger.
            from unsloth_zoo.rl_replacements import grpo_prefix_grouper_model_ok as _grpo_pg_model_ok
            _row_groups = None
            _row_any_zero = True
            if (
                not getattr(trainer, "use_vllm", False)
                and os.environ.get("UNSLOTH_GRPO_PREFIX_GROUPER", "1").lower() not in ("0", "false", "no", "off")
                and torch.is_tensor(advantages) and advantages.shape[0] == total_rows
                and _grpo_pg_model_ok(
                    trainer.accelerator.unwrap_model(trainer.model, keep_fp32_wrapper = False)
                    if hasattr(getattr(trainer, "accelerator", None), "unwrap_model") else trainer.model,
                    getattr(trainer, "num_generations", None),
                )
            ):
                _row_any_zero = bool((advantages.detach().reshape(total_rows, -1) == 0).all(dim = 1).any())
                if _row_any_zero:
                    from unsloth_zoo.rl_replacements import grpo_prompt_groups as _grpo_prompt_groups
                    _row_groups = _grpo_prompt_groups(
                        input_ids, attention_mask.to(torch.bool), logits_to_keep, left_pad_tokens_per_prompt,
                    )
            _row_keep = None if not _row_any_zero else _grpo_zero_advantage_keep(
                advantages, total_rows, prompt_groups = _row_groups,
            )
            if (_row_keep is not None or _row_groups is not None or total_rows <= 2) and _grpo_no_signal(trainer, advantages):
                # The rows are still scored, for the metrics.
                _no_signal = True
                torch.set_grad_enabled(False)
            _row_metrics = getattr(trainer, "_metrics", None)
            if isinstance(_row_metrics, dict):
                if "train" in _row_metrics:
                    _row_metrics = _row_metrics["train" if _training else "eval"]
                _row_metrics.setdefault("unsloth/zero_advantage_rows_skipped", []).append(
                    0.0 if _row_keep is None else 1.0 - _row_keep.numel() / max(total_rows, 1)
                )
        if _row_policy_ok:
            # Full-batch counts are passed even if nothing is dropped: a step without them compiles a second loss graph.
            _full_mask = completion_mask
            if kept_completion_rows is not None:
                _full_mask = _full_mask * kept_completion_rows.to(device = _full_mask.device, dtype = _full_mask.dtype)
            kwargs["full_batch_rows"] = torch.tensor(float(total_rows), dtype = torch.float32, device = completion_mask.device)
            kwargs["full_batch_tokens"] = _full_mask.to(torch.float32).sum()
        if _row_keep is not None:
            _row_keep = _row_keep.to(input_ids.device)
            _full = dict(
                mask = _full_mask, old = old_logps, sampling = sampling_per_token_logps,
                ids = completion_input_ids, advantages = advantages,
            )

            def _rows(x):
                if torch.is_tensor(x) and x.dim() > 0 and x.shape[0] == _full_rows:
                    return x.index_select(0, _row_keep.to(x.device))
                return x
            input_ids = _rows(input_ids)
            attention_mask = _rows(attention_mask)
            completion_input_ids = _rows(completion_input_ids)
            completion_mask = _rows(completion_mask)
            advantages = _rows(advantages)
            old_logps = _rows(old_logps)
            ref_logps = _rows(ref_logps)
            sampling_per_token_logps = _rows(sampling_per_token_logps)
            kept_completion_rows = _rows(kept_completion_rows)
            if _sampling_support is not None:
                _sampling_support.select(_row_keep)
            if pixel_values is None:
                left_pad_tokens_per_prompt = _rows(left_pad_tokens_per_prompt)
                pad_eos_rows = _rows(pad_eos_rows)
                prompt_real_mask = _rows(prompt_real_mask)
            if kwargs.get("sample_weight", None) is not None:
                kwargs["sample_weight"] = _rows(kwargs["sample_weight"])
            total_rows = input_ids.shape[0]
            if trainer.args.unsloth_grpo_mini_batch is None:
                B, multiplier = autotune_batch_and_chunks(
                    total_rows, seq_len, hidden_dim, vocab_dim, dtype_bytes, trainer.args.unsloth_logit_chunk_multiplier
                )
                B = max(1, -(-total_rows // B))
            else:
                # B is a split count: keep the rows per forward, or the kept two rows run as two one-row forwards.
                B = max(1, -(-total_rows // -(-_full_rows // B)))
            trainer._unsloth_zero_advantage_rows_skipped = (
                getattr(trainer, "_unsloth_zero_advantage_rows_skipped", 0) + _full_rows - total_rows
            )

        unwrapped_model = trainer.accelerator.unwrap_model(trainer.model, keep_fp32_wrapper = False)
        # Core's GRPO wrapper averages .grad itself after backward when the loss bypasses DDP.forward.
        if _training and not _collective_forwards and getattr(lm_head, "requires_grad", False):
            _ddp = getattr(trainer, "model_wrapped", None)
            if (type(_ddp) is torch.nn.parallel.DistributedDataParallel and _ddp.module is unwrapped_model
                    and getattr(_ddp, "_unsloth_ddp_forward_with_grad", None) is False
                    and getattr(trainer.training_step, "_unsloth_grpo_ddp_sync_wrapped", False)):
                from unsloth_zoo.fused_losses.fused_linear import _GRPO_MANUAL_DDP
                _manual_ddp_token = _GRPO_MANUAL_DDP.set((lm_head, _ddp))
        if pixel_values is not None:
            # Encode each prompt's image once, not num_generations times (idempotent).
            try:
                from unsloth_zoo.vision_dedup import install_image_dedup as _install_image_dedup
                _install_image_dedup(unwrapped_model)
            except Exception:
                pass

        for module in unwrapped_model.modules():
            if hasattr(module, "_hf_hook") and hasattr(module._hf_hook, "io_same_decice"):
                module._hf_hook.io_same_decice = False
        pass

        all_logprobs_list = []
        all_entropies_list = []

        # Fused route: lm_head inputs are deferred so fused_linear_grpo_loss takes loss and gradient in one pass.
        from unsloth_zoo.rl_replacements import grpo_fused_route_ok as _grpo_fused_route_ok
        _fused_route = _grpo_fused_route_ok(
            kwargs, entropy_mask_on = _entropy_mask_on, rollout_logps_as_old = _rollout_logps_as_old,
            support_kwargs = _support_kwargs, pixel_values = pixel_values, zero3_head = _zero3_head, lm_head = lm_head,
            entropy_bonus_on = _entropy_bonus_on,
            # Below scale 2^7 the fused op's float16 gradients are less accurate than the log-prob op's.
            fp16_unscaled = (
                trainer._autocast_dtype == torch.float16 if _autocast_on else lm_head.dtype == torch.float16
            ) and (trainer.accelerator.scaler is None or trainer.accelerator.scaler.get_scale() < 128.0),
        )
        # The fused op needs pi_old before scoring and weights by scored-row counts.
        _fused_route = _fused_route and not _old_from_new and _row_keep is None and _sc_ids is None
        _fused_W = logits_to_keep + max_left_pad if pixel_values is None else logits_to_keep
        _fused_pad = []
        _fused_pack = _fused_pg = None

        def _fused_slots(rows, cols, L):
            # [rows, L] columns -> [rows, W] grid of the last W columns; anything left of it -> the spare slot
            col = cols - (L - _fused_W)
            return torch.where(col >= 0, rows * _fused_W + col, torch.full_like(col, total_rows * _fused_W))

        # No width dispatch here: unsloth rewrites every `if <x>.shape[-1] == lm_head.shape[1]:` in this function.
        def _hidden_logps_and_entropies(hidden_states, ids, chunks):
            logps, entropies = _entropy_log_softmax(
                hidden_states, lm_head, ids, chunks,
                logit_scale_multiply, logit_scale_divide, logit_softcapping, temperature,
                lm_head_bias = lm_head_bias, return_entropy = True,
                # Entropy reaches the loss only through the entropy bonus; a mask / metric needs no gradient.
                entropy_requires_grad = _entropy_bonus_on,
            )
            if _support_kwargs:
                # Entropies stay full-vocabulary as TRL's; the logprobs take the kept set
                logps = chunked_hidden_states_selective_log_softmax(
                    hidden_states, lm_head, ids, chunks,
                    logit_scale_multiply, logit_scale_divide, logit_softcapping, temperature,
                    lm_head_bias = lm_head_bias,
                )
            return logps, entropies

        def _raw_logits_entropies(logits):
            # The forward already scaled / softcapped these logits.
            if _entropy_bonus_on:
                # Recomputed in backward: autograd would keep two fp32 [rows, V] tensors for the bonus gradient.
                from unsloth_zoo.rl_replacements import grpo_raw_logits_entropy
                return grpo_raw_logits_entropy(logits, temperature)
            # Mask only (top_entropy_quantile): TRL scores entropies under no_grad.
            from unsloth_zoo.rl_replacements import grpo_raw_entropy_rows
            with torch.no_grad():
                out = grpo_raw_entropy_rows(logits.reshape(-1, logits.shape[-1]), temperature)[0]
                return out.reshape(logits.shape[:-1])

        import math
        total_samples = input_ids.shape[0]
        batch_size = math.ceil(total_samples / B)
        input_ids_chunks = []
        attention_mask_chunks = []
        completion_ids_chunks = []
        for start in range(0, total_samples, batch_size):
            end = min(start + batch_size, total_samples)
            input_ids_chunks.append(input_ids[start:end])
            attention_mask_chunks.append(attention_mask[start:end])
            completion_ids_chunks.append(completion_input_ids[start:end])

        # Shared with the no-grad pass, so the two cannot slice the same tensors differently.
        vision_chunks = _grpo_vision_chunks(vision_inputs, total_samples, batch_size)

        zipped_inputs = zip(
            input_ids_chunks,
            attention_mask_chunks,
            vision_chunks,
            completion_ids_chunks,
        )

        # Imported in the body: the generated trainer copies this source without the module imports.
        from contextlib import nullcontext

        if not _autocast_on:
            autocaster = nullcontext()
        else:
            autocaster = torch.amp.autocast(device_type = trainer.model.device.type, dtype = trainer._autocast_dtype)

        from unsloth_zoo.temporary_patches.common import UNSLOTH_ENABLE_LOGGING

        # The env gate is checked first so =0 never imports PrefixGrouper code; () means off.
        _pg_funcs = getattr(grpo_accumulated_loss, "_pg_funcs", None)
        if _pg_funcs is None:
            _pg_funcs = ()
            if os.environ.get("UNSLOTH_GRPO_PREFIX_GROUPER", "1").lower() not in (
                "0", "false", "no", "off",
            ):
                try:
                    from unsloth.utils.prefix_grouper import (
                        build_group_layout as _pg_build_layout,
                        prefix_grouper_enabled as _pg_enabled_fn,
                        verify_on as _pg_verify_on,
                        tol_ok as _pg_tol_ok,
                        TOL_KILL as _PG_TOL_KILL,
                    )
                    _pg_funcs = (
                        _pg_build_layout, _pg_enabled_fn, _pg_verify_on, _pg_tol_ok, _PG_TOL_KILL,
                    )
                except Exception:
                    _pg_funcs = ()
            grpo_accumulated_loss._pg_funcs = _pg_funcs
        # Off under vLLM: rollout dominates the step, so the first-use self-verify is net overhead.
        _pg_engage = bool(_pg_funcs) and (UNSLOTH_GRPO_PREFIX_GROUPER_VLLM_ON or not getattr(trainer, "use_vllm", False))
        # PrefixGrouper's forward counts are rank-local. Its own line: unsloth rewrites the one above.
        _pg_engage = _pg_engage and not _collective_forwards
        # An older builder finds real tokens by pad id, so it would drop kept pad-id tokens.
        _pg_real_mask = None
        if pad_eos_rows is not None or prompt_real_mask is not None:
            if _pg_engage and getattr(_pg_funcs[0], "_unsloth_real_mask", False) and torch.is_tensor(attention_mask):
                _pg_real_mask = attention_mask.to(torch.bool)
            else:
                _pg_engage = False
        # Score centering gathers its heads in the packed or padded forward; PrefixGrouper's would skip them.
        _pg_engage = _pg_engage and _sc_ids is None and "support_sampling_mask" not in (_support_kwargs or {})

        # PrefixGrouper forwards each shared prompt once plus its G suffixes; if off or unverified, rows run packed.
        _pg_result = None
        _pg_entropies = None
        _pg_use = False
        _pg_skip_pack = False
        _pg_num_gen = getattr(trainer, "num_generations", None)
        if _pg_engage and _pg_funcs:
            try:
                _pg_build_layout, _pg_enabled_fn, _pg_verify_on, _pg_tol_ok, _PG_TOL_KILL = _pg_funcs
                # Older unsloth takes no argument.
                try:
                    _pg_model_ok = _pg_enabled_fn(unwrapped_model)
                except TypeError:
                    _pg_model_ok = _pg_enabled_fn(unwrapped_model)
                from unsloth_zoo.rl_replacements import grpo_prefix_grouper_model_ok as _grpo_pg_static_ok
                _pg_engage = (
                    _pg_model_ok
                    and pixel_values is None
                    and token_type_ids is None
                    and mm_token_type_ids is None
                    and _grpo_pg_static_ok(unwrapped_model, _pg_num_gen)
                )
            except Exception:
                _pg_engage = False
        else:
            _pg_engage = False
        _pg_layout = None
        _pg_trusted = False
        if _pg_engage:
            try:
                _pg_pad_id = trainer.processing_class.pad_token_id
                # Original left-pad counts keep the prefix/suffix split equal to the packed path's _pack_cstart.
                _pg_sw = getattr(getattr(unwrapped_model, "config", None), "sliding_window", None)
                if not (isinstance(_pg_sw, int) and _pg_sw > 0):
                    _pg_sw = None
                _pg_layout = _pg_build_layout(
                    input_ids, logits_to_keep, _pg_pad_id, _pg_num_gen, left_pad_tokens_per_prompt,
                    max_segment_cap = _pg_sw,
                    **({} if _pg_real_mask is None else {"real_mask": _pg_real_mask}),
                )
                _pg_unsafe = getattr(unwrapped_model, "_unsloth_prefix_grouper_grad_unsafe", None)
                if _pg_unsafe is None:
                    _pg_unsafe = set()
                if _pg_layout is not None and _pg_layout.signature in _pg_unsafe:
                    _pg_layout = None
                elif _pg_layout is not None and _pg_layout.flat_ids.shape[1] > batch_size * input_ids.shape[1]:
                    # Over one padded mini-batch's tokens: the chunked loop keeps the mini-batch cap.
                    _pg_layout = None
                elif _pg_layout is not None:
                    _pg_layout.W = logits_to_keep + max_left_pad
                    _pg_verified = getattr(unwrapped_model, "_unsloth_prefix_grouper_grad_verified", None)
                    # Trust only lengths within the verified envelope: re-verify when T or the longest segment grows.
                    _pg_T = int(_pg_layout.flat_ids.shape[1])
                    _pg_maxseg = int(_pg_layout.position_ids.max()) + 1
                    _pg_env = (
                        _pg_verified.get(_pg_layout.signature)
                        if isinstance(_pg_verified, dict) else None
                    )
                    if (not _pg_verify_on()) or (
                        _pg_env is not None and _pg_T <= _pg_env[0] and _pg_maxseg <= _pg_env[1]
                    ):
                        _pg_trusted = True
                        _pg_skip_pack = True
            except Exception as _pg_err:
                from unsloth_zoo.out_of_memory import is_out_of_memory
                _pg_layout = None
                _pg_trusted = False
                _pg_skip_pack = False
                if is_out_of_memory(_pg_err):
                    torch.cuda.empty_cache()
                os.environ["UNSLOTH_RETURN_HIDDEN_STATES"] = "0" if _unsloth_grpo_head_hooked(trainer.model) else "1"
                if UNSLOTH_ENABLE_LOGGING:
                    print(f"[Unsloth] GRPO PrefixGrouper (grad) disabled (fell back to packed): {_pg_err!r}", flush = True)
        # Compile PrefixGrouper's kernels early even below min_saved: a later batch can engage it and stall mid-run.
        if (
            _pg_engage
            and _pg_layout is None
            and _pg_warm_src is not None
            and input_ids.is_cuda
            and not getattr(unwrapped_model, "_unsloth_prefix_grouper_warmed", False)
            and os.environ.get("UNSLOTH_GRPO_PREFIX_GROUPER_WARMUP", "1").lower() not in ("0", "false", "no", "off")
        ):
            _pg_warm = None
            try:
                _pg_warm_ids, _pg_warm_lp, _pg_warm_cap, _pg_warm_real = _pg_warm_src
                _pg_warm = _pg_build_layout(
                    _pg_warm_ids, logits_to_keep, _pg_pad_id, _pg_num_gen, _pg_warm_lp,
                    apply_tokr_gate = False, max_segment_cap = _pg_sw,
                    **({} if _pg_warm_real is None else {"real_mask": _pg_warm_real}),
                )
                _pg_warm_T = None if _pg_warm is None else int(_pg_warm.flat_ids.shape[1])
                if _pg_warm_T is not None and _pg_warm_T <= _pg_warm_cap:
                    _pg_warm_dev = [_pg_warm_ids.device] if _pg_warm_ids.device.type == "cuda" else []
                    # The packing probe's eager_on_recompile may still be on, and nothing would compile.
                    from unsloth_zoo.temporary_patches.utils import unsloth_training_stance
                    unsloth_training_stance()
                    with torch.no_grad(), torch.random.fork_rng(devices = _pg_warm_dev), autocaster:
                        unwrapped_model(
                            input_ids = _pg_warm.flat_ids,
                            position_ids = _pg_warm.position_ids,
                            prefix_seg_info = _pg_warm.prefix_seg_info,
                            use_cache = False,
                        )
                    unwrapped_model._unsloth_prefix_grouper_warmed = True
                    if UNSLOTH_ENABLE_LOGGING:
                        print(f"[Unsloth] GRPO PrefixGrouper (grad) first-use kernels compiled early (T={_pg_warm_T})", flush = True)
            except Exception as _pg_err:
                from unsloth_zoo.out_of_memory import is_out_of_memory
                unwrapped_model._unsloth_prefix_grouper_warmed = True
                # A compile failure already turned PG off in its kernel module.
                if is_out_of_memory(_pg_err):
                    torch.cuda.empty_cache()
                if UNSLOTH_ENABLE_LOGGING:
                    print(f"[Unsloth] GRPO PrefixGrouper (grad) early compile skipped: {_pg_err!r}", flush = True)
            _pg_warm = None
        _pg_warm_src = None

        # ---- Sequence packing (default-on; disable with UNSLOTH_GRPO_SEQ_PACKING=0) ----
        # One block-diagonal [1, sum L] forward replaces the padded loop, verified against per-row forwards.
        _sc_pack_head = None
        if _sc_ids is not None and pixel_values is None and _sc_ids.shape[1] != logits_to_keep + max_left_pad:
            _pg_skip_pack = True  # heads not in the [rows, W] loss window: the padded loop gathers them
        new_logprobs = None
        _pack_result = None
        _pack_use = False
        _pack_T = None
        # True only while the packed forward and scatter run: an OOM elsewhere is not a length limit.
        _pack_in_packed = False
        _pack_enabled = os.environ.get("UNSLOTH_GRPO_SEQ_PACKING", "1").lower() not in ("0", "false", "no", "off")
        _pack_ok = getattr(unwrapped_model, "_unsloth_seq_packing_grad_ok", None)
        # Collective forwards: the packed forward and its per-row verify are rank-local, like PG above.
        if (_pack_enabled and not _pg_skip_pack and not _collective_forwards and pixel_values is None
                and token_type_ids is None and mm_token_type_ids is None and _pack_ok is not False):
            try:
                # Imported here: this body is copied into the generated trainer.
                from unsloth_zoo.rl_replacements import (
                    grpo_nonzero_static, grpo_host_lengths_to_device, grpo_packing_verify_rows, grpo_packing_trusted_bound,
                    grpo_packing_reference_forward, grpo_first_packed_batch_diff,
                )
                _pack_pad_id = trainer.processing_class.pad_token_id
                _pack_keep = input_ids != _pack_pad_id
                if pad_eos_rows is not None or prompt_real_mask is not None:
                    # Keep the real EOS / prompt tokens that share the pad id, as attention_mask does.
                    _pack_keep = attention_mask.to(torch.bool)
                _pack_lengths = _pack_keep.sum(dim = 1)
                _pack_L = input_ids.shape[1]
                _pack_csum = _pack_keep.cumsum(dim = 1)
                # Per-row completion start after left-packing; must match create_completion_attention_mask.
                _pack_cstart = (_pack_L - logits_to_keep) - left_pad_tokens_per_prompt  # [rows]
                # Loss targets; their count sizes the index below without a mask sync.
                _pack_ctgt_2d = (_pack_keep & (_pack_csum > 1)) & (
                    torch.arange(_pack_L, device = input_ids.device) >= _pack_cstart.to(input_ids.device).unsqueeze(1)
                )
                # The one host read per packed batch: keep every count in this single transfer.
                _pack_rows = _pack_lengths.shape[0]
                _pack_ccount = completion_mask.sum(dim = 1).to(device = _pack_lengths.device, dtype = torch.long)
                _pack_meta_cpu = torch.cat([
                    _pack_lengths.to(torch.long),
                    _pack_ccount,
                    _pack_ctgt_2d.sum(dim = 1).to(torch.long),
                    (_pack_ccount > 0).sum().reshape(1),
                    _pack_ctgt_2d.sum().to(torch.long).reshape(1),
                ]).tolist()
                _pack_lengths_cpu = _pack_meta_cpu[:_pack_rows]
                _pack_ccount_cpu = _pack_meta_cpu[_pack_rows : 2 * _pack_rows]
                _pack_ntgt_cpu = _pack_meta_cpu[2 * _pack_rows : 3 * _pack_rows]
                _pack_active_cpu, _pack_ntgt = _pack_meta_cpu[-2], _pack_meta_cpu[-1]
                _pack_nz_cpu = [_n for _n in _pack_lengths_cpu if _n > 0]
                _pack_T = sum(_pack_nz_cpu)
                _pack_W = logits_to_keep + max_left_pad
                _pack_maxseg = max(_pack_nz_cpu) if _pack_nz_cpu else 0
                # Rows past the sliding window pack only if split per document or the attention is known to keep the window.
                _pack_sw = getattr(getattr(unwrapped_model, "config", None), "sliding_window", None)
                _pack_sw_ok = (
                    getattr(unwrapped_model, "_unsloth_packed_rows_per_document", False) is True
                    or getattr(unwrapped_model, "_unsloth_packed_rows_keep_window", False)
                    == getattr(getattr(unwrapped_model, "config", None), "_attn_implementation", None)
                    or not (isinstance(_pack_sw, int) and _pack_sw > 0 and _pack_maxseg > _pack_sw)
                )
                _pack_unsafe = getattr(unwrapped_model, "_unsloth_seq_packing_grad_unsafe_T", None)
                # Each bin of whole rows stays within one padded mini-batch's tokens; None: one row alone does not fit.
                from unsloth_zoo.rl_replacements import (
                    grpo_packing_bins, grpo_packing_forward_tokens, grpo_packing_multirow_counts,
                )
                # The model re-pads each packed forward to one row per document: bins and sizes count that.
                _pack_per_doc = getattr(unwrapped_model, "_unsloth_packed_rows_per_document", False) is True
                _pack_bins = grpo_packing_bins(_pack_lengths_cpu, batch_size * _pack_L, padded = _pack_per_doc)
                _pack_capped = _pack_bins is None
                if _pack_bins is not None and (_pack_per_doc or len(_pack_bins) > 1):
                    # _pack_T becomes the largest packed forward's tokens, which the trust, unsafe and OOM limits refer to.
                    _pack_T = grpo_packing_forward_tokens(_pack_lengths_cpu, _pack_bins, padded = _pack_per_doc)
                # Skip known-unsafe lengths before the flatten, so a capped batch costs one sync.
                _pack_capped = _pack_capped or (_pack_unsafe is not None and _pack_T >= _pack_unsafe)
                if not _pack_capped:
                    _pack_active = _pack_active_cpu
                    if len(_pack_bins) > 1:
                        # Only a bin with >= 2 scored rows tests cross-row isolation: count the fullest bin's.
                        _pack_active = max(
                            sum(1 for _c in _pack_ccount_cpu[_b_lo:_b_hi] if _c > 0) for _b_lo, _b_hi in _pack_bins
                        )

                def _pack_row_logps(hidden_states, ids):
                    _refresh_lm_head()
                    if _unsloth_grpo_returns_hidden_states(unwrapped_model, hidden_states, lm_head):
                        _fp32_bind()
                        return chunked_hidden_states_selective_log_softmax(
                            hidden_states, lm_head, ids, 1,
                            logit_scale_multiply, logit_scale_divide, logit_softcapping, temperature,
                            lm_head_bias = lm_head_bias,
                        )[0]
                    return chunked_selective_log_softmax(
                        hidden_states, ids, temperature = temperature, chunks = 1,
                    )[0]

                def _pack_first_batch_ok():
                    # Compare the first packed batch uncompiled: a refused one would have compiled its blocks for nothing.
                    if _sampling_support is not None:
                        return True
                    lo, hi = max(_pack_bins, key = lambda b: sum(1 for c in _pack_ccount_cpu[b[0]:b[1]] if c > 0))
                    with torch.no_grad(), autocaster:
                        diff = grpo_first_packed_batch_diff(
                            unwrapped_model, lambda: [input_ids[i][_pack_keep[i]] for i in range(lo, hi)],
                            _pack_ntgt_cpu[lo:hi], _pack_row_logps,
                        )
                    if diff is None or diff < 7e-1:
                        return True
                    if diff >= 1.5:
                        unwrapped_model._unsloth_seq_packing_grad_ok = False
                    else:
                        unwrapped_model._unsloth_seq_packing_grad_unsafe_T = _pack_T
                    if UNSLOTH_ENABLE_LOGGING:
                        print(f"[Unsloth] GRPO seq-packing (grad) refused before compiling at T={_pack_T} (diff={diff:.3f})", flush = True)
                    return False

                # A single row stays padded: a one-document stream would recompile every compiled decoder layer.
                if (not _pack_capped) and _pack_T >= 2 and len(_pack_nz_cpu) >= 2 and _pack_sw_ok \
                        and (_pack_ok is True or (_pack_active >= 2 and _pack_first_batch_ok())):
                    _pack_defer = (
                        _fused_route and _pg_layout is None and _pack_ok is True
                        and os.environ.get("UNSLOTH_GRPO_SEQ_PACKING_VERIFY", "0") != "1"
                        and _pack_T <= int(getattr(unwrapped_model, "_unsloth_seq_packing_grad_verified_T", 0))
                        and _pack_maxseg <= int(getattr(unwrapped_model, "_unsloth_seq_packing_grad_verified_seg", 0))
                    )
                    _pack_tgts, _pack_sels, _pack_ents, _fused_pack = [], [], [], ([] if _pack_defer else None)
                    _sc_pack_parts = []
                    _pack_in_packed = True
                    for _b_lo, _b_hi in _pack_bins:
                        _pack_bin_T = sum(_pack_lengths_cpu[_b_lo:_b_hi])
                        if _pack_bin_T == 0:
                            continue
                        _pack_nz_idx = grpo_nonzero_static(_pack_keep[_b_lo:_b_hi], _pack_bin_T)     # [T, 2] = (row, col)
                        if _b_lo:
                            _pack_nz_idx = _pack_nz_idx + torch.tensor(
                                [_b_lo, 0], dtype = _pack_nz_idx.dtype, device = _pack_nz_idx.device,
                            )
                        _pack_flat_ids = input_ids[_pack_nz_idx[:, 0], _pack_nz_idx[:, 1]].unsqueeze(0)
                        _pack_psl = grpo_host_lengths_to_device(
                            [_n for _n in _pack_lengths_cpu[_b_lo:_b_hi] if _n > 0], input_ids.device,
                        )
                        # 0-based position_ids per segment
                        _pack_pos = (_pack_csum - 1)[_pack_nz_idx[:, 0], _pack_nz_idx[:, 1]].unsqueeze(0)
                        _pack_chunks = max(1, (_b_hi - _b_lo) * multiplier)
                        _pack_within = _pack_nz_idx[1:, 0] == _pack_nz_idx[:-1, 0]     # [T-1]
                        _pack_ctgt = (_pack_nz_idx[1:, 1] >= _pack_cstart[_pack_nz_idx[1:, 0]]) & _pack_within
                        _pack_ctgt_idx = grpo_nonzero_static(_pack_ctgt, sum(_pack_ntgt_cpu[_b_lo:_b_hi])).squeeze(1)
                        _fused_bin = None
                        _sc_both = None
                        with autocaster:
                            # use_cache=False: a KV cache silently disables varlen packing
                            _pack_hidden = unwrapped_model(
                                input_ids = _pack_flat_ids,
                                position_ids = _pack_pos,
                                packed_seq_lengths = _pack_psl,
                                use_cache = False,
                            ).logits
                            _refresh_lm_head()
                            # `.logits` may hold hidden states or real [T, vocab] logits: dispatch on width.
                            _pack_h   = _pack_hidden[0, :-1, :][_pack_ctgt_idx].unsqueeze(0)
                            _pack_tid = _pack_flat_ids[0, 1:][_pack_ctgt_idx].unsqueeze(0)
                            if _sampling_support is not None:
                                _sampling_support.at(
                                    _pack_nz_idx[1:, 0][_pack_ctgt_idx],
                                    _pack_nz_idx[1:, 1][_pack_ctgt_idx] - (_pack_L - _pack_W),
                                )
                            if _unsloth_grpo_returns_hidden_states(unwrapped_model, _pack_h, lm_head):
                                _fp32_bind(_need_entropy)
                                if _pack_defer:
                                    # trusted shape, so no verify reads these values: the loss scores them
                                    _fused_bin = (_pack_h[0], _pack_tid[0])
                                    _pack_sel = _pack_h.new_zeros(_pack_tid.shape[1], dtype = torch.float32)
                                    _pack_ent = _pack_sel
                                elif _need_entropy:
                                    _pack_sel, _pack_ent = _hidden_logps_and_entropies(_pack_h, _pack_tid, _pack_chunks)
                                    _pack_sel, _pack_ent = _pack_sel[0], _pack_ent[0]
                                else:
                                    _sc_both = None
                                    if _sc_ids is not None:
                                        from unsloth_zoo.score_centering import grpo_fused_logps_and_head as _sc_fused
                                        _sc_r = _pack_nz_idx[1:, 0][_pack_ctgt_idx]
                                        _sc_c = _pack_nz_idx[1:, 1][_pack_ctgt_idx] - (_pack_L - _pack_W)
                                        _sc_ids = _sc_ids.to(_sc_r.device)
                                        _sc_both = _sc_fused(
                                            _pack_h, lm_head, _pack_tid, _sc_ids[_sc_r, _sc_c].unsqueeze(0),
                                            logit_scale_multiply, logit_scale_divide, logit_softcapping, temperature,
                                            lm_head_bias = lm_head_bias,
                                        )
                                    if _sc_both is not None:
                                        _pack_sel = _sc_both[0][0]
                                        _sc_pack_parts.append((_sc_r, _sc_c, _sc_both[1][0]))
                                    else:
                                        _pack_sel = chunked_hidden_states_selective_log_softmax(
                                            _pack_h, lm_head, _pack_tid, _pack_chunks,
                                            logit_scale_multiply, logit_scale_divide, logit_softcapping, temperature,
                                            lm_head_bias = lm_head_bias,
                                        )[0]
                            else:
                                # Raw logits: the forward already applied scale/softcap.
                                _pack_sel = chunked_selective_log_softmax(
                                    _pack_h, _pack_tid,
                                    temperature = temperature, chunks = _pack_chunks,
                                )[0]
                                if _need_entropy:
                                    _pack_ent = _raw_logits_entropies(_pack_h)[0]
                            if _sc_ids is not None and _sc_both is None:
                                # The centering head at the same packed rows, at the padded loop's rows per chunk.
                                from unsloth_zoo.score_centering import grpo_topk_head_logprobs as _sc_head_logprobs
                                _sc_r = _pack_nz_idx[1:, 0][_pack_ctgt_idx]
                                _sc_c = _pack_nz_idx[1:, 1][_pack_ctgt_idx] - (_pack_L - _pack_W)
                                _sc_ids = _sc_ids.to(_sc_r.device)
                                _sc_n = sum(_pack_ntgt_cpu[_b_lo:_b_hi])
                                _sc_pack_parts.append((_sc_r, _sc_c, _sc_head_logprobs(
                                    _pack_h, lm_head, _sc_ids[_sc_r, _sc_c].unsqueeze(0),
                                    max(1, -(-_sc_n * multiplier // max(1, _pack_W))),
                                    logit_scale_multiply, logit_scale_divide, logit_softcapping, temperature,
                                    lm_head_bias = lm_head_bias,
                                )[0]))
                        # GPT-OSS offload race guard
                        device_synchronize()
                        # each completion logprob's (row, col), so [:, -_pack_W:] matches padded
                        _pack_tgt = (_pack_nz_idx[1:, 0] * _pack_L + _pack_nz_idx[1:, 1])[_pack_ctgt_idx]
                        if _fused_bin is not None:
                            _fused_pack.append(_fused_bin + (_fused_slots(_pack_tgt // _pack_L, _pack_tgt % _pack_L, _pack_L),))
                        _pack_tgts.append(_pack_tgt)
                        _pack_sels.append(_pack_sel.to(torch.float32))
                        if _need_entropy:
                            _pack_ents.append(_pack_ent.to(torch.float32))
                        _pack_hidden = _pack_h = None
                    _pack_tgt = _pack_tgts[0] if len(_pack_tgts) == 1 else torch.cat(_pack_tgts)
                    _pack_result = torch.zeros(
                        total_rows * _pack_L, dtype = torch.float32, device = input_ids.device,
                    ).index_put(
                        (_pack_tgt,), _pack_sels[0] if len(_pack_sels) == 1 else torch.cat(_pack_sels),
                    ).view(total_rows, _pack_L)[:, -_pack_W:]
                    if _need_entropy:
                        _pack_entropies = torch.zeros(
                            total_rows * _pack_L, dtype = torch.float32, device = input_ids.device,
                        ).index_put(
                            (_pack_tgt,), _pack_ents[0] if len(_pack_ents) == 1 else torch.cat(_pack_ents),
                        ).view(total_rows, _pack_L)[:, -_pack_W:]
                    _pack_tgts = _pack_sels = _pack_ents = None
                    if _sc_pack_parts:
                        _sc_r = torch.cat([_x[0] for _x in _sc_pack_parts])
                        _sc_c = torch.cat([_x[1] for _x in _sc_pack_parts])
                        _sc_ph = torch.cat([_x[2] for _x in _sc_pack_parts])
                        _sc_pack_head = _sc_ph.new_zeros((total_rows, _pack_W, _sc_ph.shape[-1])).index_put(
                            (_sc_r, _sc_c), _sc_ph,
                        )
                        _sc_pack_cov = torch.zeros(
                            (total_rows, _pack_W), dtype = torch.bool, device = _sc_r.device,
                        ).index_put((_sc_r, _sc_c), torch.ones_like(_sc_r, dtype = torch.bool))
                    _sc_pack_parts = _sc_r = _sc_c = _sc_ph = None
                    _pack_in_packed = False
                    # Re-verify when T or the longest segment grows: a LongRoPE cache switch can change the result.
                    _pack_vT = int(getattr(unwrapped_model, "_unsloth_seq_packing_grad_verified_T", 0))
                    _pack_vS = int(getattr(unwrapped_model, "_unsloth_seq_packing_grad_verified_seg", 0))
                    _pack_force_verify = os.environ.get("UNSLOTH_GRPO_SEQ_PACKING_VERIFY", "0") == "1"
                    if (not _pack_force_verify) and _pack_ok is True and _pack_T <= _pack_vT and _pack_maxseg <= _pack_vS:
                        _pack_use = True
                    else:
                        # Verify against the per-row forward; a re-verify of trusted packing scores only a few rows.
                        _pack_vrows = grpo_packing_verify_rows(
                            _pack_lengths_cpu, grpo_packing_multirow_counts(_pack_ccount_cpu, _pack_bins),
                            _pack_ok is True and _pack_vT > 0,
                            model = unwrapped_model,
                        )
                        _pack_ref = torch.zeros_like(_pack_result)
                        with torch.no_grad(), autocaster:
                            for _pack_i in _pack_vrows:
                                _pack_ni = _pack_lengths_cpu[_pack_i]
                                if _pack_ni < 2: continue
                                _pack_rmask = _pack_keep[_pack_i]
                                _pack_real = input_ids[_pack_i][_pack_rmask].unsqueeze(0)
                                _pack_rpos = torch.arange(_pack_ni, device = input_ids.device).unsqueeze(0)
                                _pack_rh = grpo_packing_reference_forward(
                                    unwrapped_model, input_ids = _pack_real, position_ids = _pack_rpos, use_cache = False,
                                ).logits
                                _refresh_lm_head()
                                _pack_rcols = _pack_rmask.nonzero(as_tuple = False).squeeze(1)[1:] - (_pack_L - _pack_W)
                                if _sampling_support is not None:
                                    _sampling_support.at(_pack_i, _pack_rcols)
                                _pack_rsel = _pack_row_logps(_pack_rh[:, :-1, :], _pack_real[:, 1:])
                                _pack_rkeep = _pack_rcols >= 0
                                _pack_ref[_pack_i, _pack_rcols[_pack_rkeep]] = _pack_rsel[_pack_rkeep].to(torch.float32)
                        device_synchronize()
                        # Compare over the loss-mask region, before any tool_mask is applied.
                        _pack_cm = create_completion_attention_mask(
                            input_ids[:, -_pack_W:], left_pad_tokens_per_prompt, max_left_pad, _pack_pad_id,
                            eos_rows = pad_eos_rows,
                            real_mask = None if prompt_real_mask is None else _pack_keep[:, -_pack_W:],
                        ).float()
                        if len(_pack_vrows) < total_rows:
                            # rows not scored alone have no reference: leave them out of the compare
                            _pack_vsel = torch.zeros(total_rows, 1, dtype = _pack_cm.dtype, device = _pack_cm.device)
                            _pack_vsel[_pack_vrows] = 1
                            _pack_cm = _pack_cm * _pack_vsel
                        _pack_diff = float(((_pack_result.detach() - _pack_ref).abs() * _pack_cm).max())
                        if UNSLOTH_ENABLE_LOGGING:
                            print(f"[Unsloth] GRPO seq-packing (grad) verify: T={_pack_T} bins={len(_pack_bins)} maxseg={_pack_maxseg} rows={len(_pack_vrows)}/{total_rows} packed-vs-perrow max|d|={_pack_diff:.4f}", flush = True)
                        # floor ~0.25 through different kernels; cross-sample contamination is >= 2.4
                        if _pack_diff < 7e-1 or _unsloth_seq_packing_moe_noise(unwrapped_model, _pack_result, _pack_ref, _pack_cm) or _unsloth_seq_packing_shape_noise(unwrapped_model, _pack_result, _pack_ref, _pack_cm) or _unsloth_seq_packing_rounding(unwrapped_model, input_ids, _pack_keep, _pack_lengths_cpu, _pack_bins, _pack_result, _pack_ref, _pack_cm, autocaster):
                            unwrapped_model._unsloth_seq_packing_grad_ok = True
                            unwrapped_model._unsloth_seq_packing_grad_strikes = 0
                            # Widen the trusted shape only when >= 2 completion rows exercised cross-sample packing.
                            if _pack_active >= 2:
                                unwrapped_model._unsloth_seq_packing_grad_verified_T = max(
                                    _pack_vT, grpo_packing_trusted_bound(unwrapped_model, _pack_T),
                                )
                                unwrapped_model._unsloth_seq_packing_grad_verified_seg = max(
                                    _pack_vS, grpo_packing_trusted_bound(unwrapped_model, _pack_maxseg),
                                )
                            _pack_ok = True
                            _pack_use = True
                        else:
                            _pack_use = False
                            _pack_vd = _unsloth_seq_packing_verify_verdict(unwrapped_model, "grad", _pack_diff, _pack_result, _pack_ref, _pack_cm)
                            if _pack_vd == "skip":
                                pass
                            elif _pack_vd == "kill":
                                # A large mismatch means contamination (attention ignores the packed mask): disable packing for this model.
                                unwrapped_model._unsloth_seq_packing_grad_ok = False
                            else:
                                # A moderate mismatch is likely a length boundary (LongRoPE): keep packing smaller shapes.
                                unwrapped_model._unsloth_seq_packing_grad_unsafe_T = (
                                    _pack_T if _pack_unsafe is None else min(_pack_unsafe, _pack_T)
                                )
                            if UNSLOTH_ENABLE_LOGGING:
                                print(f"[Unsloth] GRPO seq-packing (grad) fell back at T={_pack_T} (diff={_pack_diff:.3f})", flush = True)
            except Exception as _pack_err:
                from unsloth_zoo.out_of_memory import is_out_of_memory
                # Drop every finished bin's graph too, before the padded loop runs.
                _pack_hidden = _pack_h = None
                _pack_sel = _pack_ent = None
                _pack_tgts = _pack_sels = _pack_ents = None
                _sc_pack_parts = _sc_pack_head = _sc_ph = _sc_pack_cov = None
                _fused_pack = None
                _pack_result = None
                _pack_use = False
                if is_out_of_memory(_pack_err):
                    torch.cuda.empty_cache()
                if is_out_of_memory(_pack_err) and _pack_in_packed and _pack_T is not None:
                    # an OOM in the packed forward means this length does not fit, not that packing is wrong
                    _pack_unsafe = getattr(unwrapped_model, "_unsloth_seq_packing_grad_unsafe_T", None)
                    _pack_unsafe = _pack_T if _pack_unsafe is None else min(_pack_unsafe, _pack_T)
                    unwrapped_model._unsloth_seq_packing_grad_unsafe_T = _pack_unsafe
                    if UNSLOTH_ENABLE_LOGGING:
                        print(f"[Unsloth] GRPO sequence-packing OOM at T={_pack_T}: packing capped below T={_pack_unsafe}, this batch uses the padded loop: {_pack_err!r}", flush = True)
                else:
                    unwrapped_model._unsloth_seq_packing_grad_ok = False
                    if UNSLOTH_ENABLE_LOGGING:
                        print(f"[Unsloth] GRPO sequence-packing disabled (fell back to padded): {_pack_err!r}", flush = True)
        # ---- PrefixGrouper resolution + first-use self-verify (grad) ----
        # Verify runs under no_grad and a separate grad forward follows, so backward sees no inference tensors.
        def _pg_grad_forward(defer = False, entropy = False):
            _pg_chunks = max(1, total_rows * multiplier)
            _pg_raw = False
            try:
                from unsloth_zoo.temporary_patches.moe_gc_keep_base import keep_base_suspended as _pg_no_keep
            except ImportError:
                from contextlib import nullcontext as _pg_no_keep
            with autocaster:
                # Eager PG layers would keep each MoE layer's 16-bit expert outputs until backward: replay them.
                with _pg_no_keep():
                    _h = unwrapped_model(
                        input_ids = _pg_layout.flat_ids,
                        position_ids = _pg_layout.position_ids,
                        prefix_seg_info = _pg_layout.prefix_seg_info,
                        use_cache = False,
                    ).logits
                # PG's kernels are compiled now, so no early warm-up forward later.
                unwrapped_model._unsloth_prefix_grouper_warmed = True
                _refresh_lm_head()
                # Raw logits already have scale/softcap applied; the helper keeps the signature extract_logps calls.
                if not _unsloth_grpo_returns_hidden_states(unwrapped_model, _h, lm_head):
                    _pg_raw = True
                    def _pg_fn(_pg_h, _pg_lm, _pg_ids, _pg_n, _pg_lsm, _pg_lsd, _pg_lsc, _pg_t):
                        return chunked_selective_log_softmax(
                            _pg_h, _pg_ids, temperature = _pg_t, chunks = _pg_n,
                        )
                else:
                    _fp32_bind(entropy)
                    if defer:
                        # The loss scores these rows: return (placeholder log-probs, (hidden, ids, slots)).
                        _pg_lay = _pg_layout
                        _pg_dev = _h.device
                        _pg_items = (
                            _h[0, _pg_lay.tgt_pred.to(_pg_dev), :],
                            _pg_lay.flat_ids[0, _pg_lay.tgt_flat].to(_pg_dev),
                            _fused_slots(_pg_lay.tgt_rows.to(_pg_dev), _pg_lay.tgt_cols.to(_pg_dev), _pg_lay.L),
                        )
                        device_synchronize()
                        return torch.zeros(total_rows, _fused_W, device = _pg_dev, dtype = torch.float32), _pg_items
                    _pg_fn = chunked_hidden_states_selective_log_softmax
                    if lm_head_bias is not None:
                        from functools import partial
                        _pg_fn = partial(_pg_fn, lm_head_bias = lm_head_bias)
                if entropy:
                    _pg_lay = _pg_layout
                    _pg_dev = _h.device
                    _pg_ph = _h[0, _pg_lay.tgt_pred.to(_pg_dev), :].unsqueeze(0)
                    _pg_ids = _pg_lay.flat_ids[0, _pg_lay.tgt_flat].to(_pg_dev).unsqueeze(0)
                    if _pg_raw:
                        _pg_sel = chunked_selective_log_softmax(
                            _pg_ph, _pg_ids, temperature = temperature, chunks = _pg_chunks,
                        )
                        _pg_en = _raw_logits_entropies(_pg_ph)
                    else:
                        _pg_sel, _pg_en = _hidden_logps_and_entropies(_pg_ph, _pg_ids, _pg_chunks)
                    _pg_dest = _pg_lay.tgt_rows.to(_pg_dev) * _pg_lay.L + _pg_lay.tgt_cols.to(_pg_dev)
                    _pg_grid = lambda v: torch.zeros(  # noqa: E731
                        _pg_lay.total_rows * _pg_lay.L, dtype = torch.float32, device = _pg_dev,
                    ).index_put((_pg_dest,), v[0].to(torch.float32)).view(_pg_lay.total_rows, _pg_lay.L)[:, -_pg_lay.W:]
                    _pg_lp = (_pg_grid(_pg_sel), _pg_grid(_pg_en))
                    _pg_ph = _pg_sel = _pg_en = None
                else:
                    _pg_lp = _pg_layout.extract_logps(
                        _h, lm_head, _pg_fn,
                        _pg_chunks, logit_scale_multiply, logit_scale_divide,
                        logit_softcapping, temperature,
                    )
                # GPT-OSS offload race guard
                device_synchronize()
                return _pg_lp

        if _pg_layout is not None:
            # A verify-phase OOM does not prove PrefixGrouper alone cannot fit; only one after the packed graph is freed does.
            _pg_phase_verify = False
            try:
                if not _pg_trusted:
                    # Diff vs packed logprobs: < tol_ok trusts PG; >= TOL_KILL is unsafe forever; between falls back for this shape.
                    if _pack_use and _pack_result is not None:
                        _pg_phase_verify = True
                        with torch.no_grad():
                            _pg_ref = _pg_grad_forward()
                        _pg_W2 = logits_to_keep + max_left_pad
                        # Kept pad-id EOS tokens are real: compare them too.
                        _pg_cm = create_completion_attention_mask(
                            input_ids[:, -_pg_W2:], left_pad_tokens_per_prompt, max_left_pad,
                            trainer.processing_class.pad_token_id,
                            eos_rows = pad_eos_rows,
                            real_mask = None if prompt_real_mask is None else prompt_real_mask[:, -_pg_W2:],
                        ).float()
                        _pg_a = _pg_ref[:, -_pg_W2:].float()
                        _pg_b = _pack_result.detach()[:, -_pg_W2:].float()
                        _pg_diff = float(((_pg_a - _pg_b).abs() * _pg_cm).max())
                        if UNSLOTH_ENABLE_LOGGING:
                            print(
                                f"[Unsloth] GRPO PrefixGrouper (grad) verify: sig={_pg_layout.signature} "
                                f"shared-prefix vs full-row-packed max|d|={_pg_diff:.4f}", flush = True,
                            )
                        if _pg_diff < _pg_tol_ok() or _unsloth_seq_packing_moe_noise(unwrapped_model, _pg_a, _pg_b, _pg_cm):
                            _pg_v = getattr(unwrapped_model, "_unsloth_prefix_grouper_grad_verified", None)
                            if not isinstance(_pg_v, dict):
                                _pg_v = {}
                            # Power-of-two envelope (per signature): an exact max re-verified nearly every step.
                            _pg_vT = 1 << (int(_pg_layout.flat_ids.shape[1]) - 1).bit_length()
                            _pg_vS = 1 << int(_pg_layout.position_ids.max()).bit_length()
                            _pg_old = _pg_v.get(_pg_layout.signature, (0, 0))
                            _pg_v[_pg_layout.signature] = (
                                max(_pg_vT, _pg_old[0]), max(_pg_vS, _pg_old[1]),
                            )
                            unwrapped_model._unsloth_prefix_grouper_grad_verified = _pg_v
                            _pg_trusted = True
                        else:
                            _pg_u = getattr(unwrapped_model, "_unsloth_prefix_grouper_grad_unsafe", None)
                            if _pg_u is None:
                                _pg_u = set()
                            if _pg_diff >= _PG_TOL_KILL and _pg_layout.signature not in (getattr(unwrapped_model, "_unsloth_prefix_grouper_grad_verified", None) or {}):
                                _pg_u.add(_pg_layout.signature)
                                unwrapped_model._unsloth_prefix_grouper_grad_unsafe = _pg_u
                            _pg_trusted = False
                if _pg_trusted:
                    # Free the packed graph before the grad forward: holding both can OOM when PrefixGrouper alone would fit.
                    _pack_hidden = _pack_sel = _pack_result = None
                    _pack_ent = _pack_entropies = None
                    _pg_phase_verify = False   # packed freed: an OOM below is PG-alone
                    _pg_result = _pg_grad_forward(defer = _fused_route, entropy = _need_entropy)
                    if isinstance(_pg_result, tuple):
                        # 2nd item: entropies, or (fused route) deferred lm_head inputs; the 1st is then a placeholder.
                        _pg_result, _pg_second = _pg_result
                        if torch.is_tensor(_pg_second):
                            _pg_entropies = _pg_second
                        else:
                            _fused_pg = _pg_second
                        _pg_second = None
                    _pg_use = True
            except Exception as _pg_err2:
                from unsloth_zoo.out_of_memory import is_out_of_memory
                _pg_use = False
                _pg_result = _pg_entropies = None
                os.environ["UNSLOTH_RETURN_HIDDEN_STATES"] = "0" if _unsloth_grpo_head_hooked(trainer.model) else "1"
                # untrust this signature so the next batch runs the packed path again
                _pg_v = getattr(unwrapped_model, "_unsloth_prefix_grouper_grad_verified", None)
                if isinstance(_pg_v, dict):
                    _pg_v.pop(_pg_layout.signature, None)
                if is_out_of_memory(_pg_err2):
                    # Only a PrefixGrouper-alone OOM marks it unsafe; a verify-phase OOM had the packed graph resident too.
                    if not _pg_phase_verify:
                        _pg_u = getattr(unwrapped_model, "_unsloth_prefix_grouper_grad_unsafe", None)
                        if _pg_u is None:
                            _pg_u = set()
                        _pg_u.add(_pg_layout.signature)
                        unwrapped_model._unsloth_prefix_grouper_grad_unsafe = _pg_u
                    torch.cuda.empty_cache()
                if UNSLOTH_ENABLE_LOGGING:
                    print(f"[Unsloth] GRPO PrefixGrouper (grad) forward failed -> packed/padded fallback: {_pg_err2!r}", flush = True)

        if _pg_use and _pg_result is not None:
            new_logprobs = _pg_result
            if _pg_entropies is not None:
                all_entropies_list = [_pg_entropies]
            _pg_entropies = None
            zipped_inputs = []
        elif _pack_use and _pack_result is not None:
            new_logprobs = _pack_result
            if _sc_pack_head is not None:
                _sc_head_list.append(_sc_pack_head)
                # A position the packed rows did not score has no trainer head: leave it out of the term.
                _sc_ids = _sc_ids.masked_fill(~_sc_pack_cov.unsqueeze(-1), -1)
            if _need_entropy:
                all_entropies_list = [_pack_entropies]
            zipped_inputs = []
        else:
            # packing rejected/unused: drop the packed graph and index buffers before the padded loop, as for a declined PrefixGrouper layout.
            _pack_hidden = _pack_sel = _pack_result = None
            _sc_pack_head = _sc_pack_cov = None
            _pg_layout = None
            _pack_ent = _pack_entropies = None
            _fused_pack = None
            if _pack_T is not None:
                _pack_keep = _pack_lengths = _pack_flat_ids = _pack_pos = _pack_psl = None
                _pack_nz_idx = _pack_within = _pack_cstart = _pack_ctgt = _pack_tgt = None
                _pack_csum = _pack_ctgt_2d = _pack_ctgt_idx = None
                _pack_h = _pack_tid = _pack_ref = _pack_cm = None

        def to_device(tensor, device, non_blocking=True):
            if tensor is None: return None
            return tensor.to(device, non_blocking=non_blocking)

        def _offload_device_module(tensor_or_device):
            # torch.cuda also covers ROCm; None (CPU, MPS) takes the pageable copy.
            device = getattr(tensor_or_device, "device", tensor_or_device)
            if device.type == "cuda": return torch.cuda
            if device.type == "xpu": return getattr(torch, "xpu", None)
            return None

        class Unsloth_Offloaded_Log_Softmax(torch.autograd.Function):
            @staticmethod
            def forward(ctx, hidden_states, lm_head, index, chunks,
                        logit_scale_multiply, logit_scale_divide,
                        logit_softcapping, temperature, lm_head_bias = None):
                detached_hidden_states = hidden_states.detach().contiguous()
                ctx.device = hidden_states.device
                ctx.copy_event = None
                # Backward runs outside autocast; the recompute must match forward.
                ctx.autocast_kwargs = dict(
                    device_type = lm_head.device.type,
                    enabled = torch.is_autocast_enabled(lm_head.device.type),
                    dtype = torch.get_autocast_dtype(lm_head.device.type),
                    cache_enabled = torch.is_autocast_cache_enabled(),
                )

                saved_hidden_states = None
                device_module = _offload_device_module(detached_hidden_states)
                if device_module is not None:
                    # Backward must wait on copy_event before the H2D reload or it races the copy.
                    try:
                        pinned_buffer = torch.empty_like(detached_hidden_states, device = "cpu", pin_memory = True)
                        if pinned_buffer is not None:
                            current_stream = device_module.current_stream(detached_hidden_states.device)
                            copy_stream = device_module.Stream(device = detached_hidden_states.device)
                            copy_stream.wait_stream(current_stream)
                            with device_module.stream(copy_stream):
                                pinned_buffer.copy_(detached_hidden_states, non_blocking = True)
                            # Keeps the GPU storage alive until the side-stream copy finishes.
                            detached_hidden_states.record_stream(copy_stream)
                            copy_event = device_module.Event()
                            copy_event.record(copy_stream)
                            saved_hidden_states = pinned_buffer
                            ctx.copy_event = copy_event
                    except (RuntimeError, OSError, AttributeError):
                        # Accelerators without pinned side-stream copies use the pageable copy below.
                        saved_hidden_states = None
                        ctx.copy_event = None
                if saved_hidden_states is None:
                    saved_hidden_states = detached_hidden_states.to("cpu", non_blocking = True)
                ctx.saved_hidden_states = saved_hidden_states
                # Free the contiguous copy before the log-softmax; record_stream blocks reuse until the D2H copy lands.
                del detached_hidden_states

                ctx.lm_head = lm_head
                ctx.lm_head_requires_grad = lm_head.requires_grad
                ctx.lm_head_bias = lm_head_bias
                ctx.bias_requires_grad = lm_head_bias is not None and lm_head_bias.requires_grad
                ctx.index = index
                ctx.args = (chunks, logit_scale_multiply, logit_scale_divide, logit_softcapping, temperature)

                bias_kwargs = {} if lm_head_bias is None else {"lm_head_bias": lm_head_bias}
                with torch.no_grad():
                    output = chunked_hidden_states_selective_log_softmax(
                        hidden_states, lm_head, index, *ctx.args, **bias_kwargs,
                    )

                return output

            @staticmethod
            def backward(ctx, grad_output):
                if ctx.copy_event is not None:
                    device_module = _offload_device_module(ctx.device)
                    ctx.copy_event.wait(device_module.current_stream(ctx.device))
                hidden_states = to_device(ctx.saved_hidden_states, ctx.device)
                hidden_states.requires_grad_(True)

                lm_head = ctx.lm_head
                if ctx.lm_head_requires_grad:
                    # Private leaf: hooks on the real lm_head would fire here and again when the returned gradient reaches it.
                    lm_head = lm_head.detach().requires_grad_(True)
                lm_head_bias = ctx.lm_head_bias
                if ctx.bias_requires_grad:
                    lm_head_bias = lm_head_bias.detach().requires_grad_(True)
                index = ctx.index

                bias_kwargs = {} if lm_head_bias is None else {"lm_head_bias": lm_head_bias}
                with torch.enable_grad(), torch.autocast(**ctx.autocast_kwargs):
                    output = chunked_hidden_states_selective_log_softmax(
                        hidden_states, lm_head, index, *ctx.args, **bias_kwargs,
                    )

                # autograd.grad, not backward: backward writes leaf .grad, which the outer AccumulateGrad double-counts.
                inputs = [hidden_states]
                if ctx.lm_head_requires_grad:
                    inputs.append(lm_head)
                if ctx.bias_requires_grad:
                    inputs.append(lm_head_bias)
                grad_inputs = torch.autograd.grad(output, inputs, grad_output)

                return (
                    grad_inputs[0],
                    grad_inputs[1] if ctx.lm_head_requires_grad else None,
                    None,
                    None,
                    None,
                    None,
                    None,
                    None,
                    grad_inputs[-1] if ctx.bias_requires_grad else None,
                )

        def efficient_log_softmax(hidden_states, lm_head, index, chunks=32,
                                logit_scale_multiply=0.0, logit_scale_divide=0.0,
                                logit_softcapping=0.0, temperature=1, batch_size=8,
                                lm_head_bias=None):
            # Scorers that keep every chunk's logits use the offloaded scorer for long completions.
            from unsloth_zoo.rl_replacements import grpo_scorer_keeps_logits as _keeps_logits
            _plain = os.environ.get("UNSLOTH_GRPO_LOGPROB_RECOMPUTE", "0") != "1"
            _kept_set_keeps = bool(_support_kwargs) and os.environ.get("UNSLOTH_GRPO_KEPT_SET_RECOMPUTE", "1") == "0"
            # sampling_mask scoring always recomputes, and names its rows only for the forward.
            if "support_sampling_mask" not in (_support_kwargs or {}) \
                    and not ((index.shape[1] <= 1024 and batch_size <= 8) or batch_size == 1) \
                    and (_kept_set_keeps or (_plain and _keeps_logits(lm_head = lm_head))):
                return Unsloth_Offloaded_Log_Softmax.apply(
                    hidden_states, lm_head, index, chunks,
                    logit_scale_multiply, logit_scale_divide,
                    logit_softcapping, temperature, lm_head_bias,
                )
            return chunked_hidden_states_selective_log_softmax(
                hidden_states,
                lm_head,
                index,
                chunks,
                logit_scale_multiply,
                logit_scale_divide,
                logit_softcapping,
                temperature,
                lm_head_bias = lm_head_bias,
            )

        def compute_logprobs_chunk(new_hidden_states_chunk, completion_ids, input_ids_chunk):
            _refresh_lm_head()
            # Raw logits skip the matmul and scale/softcap: the model forward already applied them.
            chunks = input_ids_chunk.shape[0] * multiplier
            if _sampling_support is not None:
                _sampling_support.grid(sum(_x.shape[0] for _x in all_logprobs_list), completion_ids.shape)
            _sc_chunk_ids = _sc_head_pending = None
            if _sc_ids is not None:
                from unsloth_zoo.score_centering import grpo_topk_head_logprobs as _sc_head_logprobs
                _sc_row = sum(_x.shape[0] for _x in _sc_head_list)
                _sc_chunk_ids = _sc_ids[_sc_row : _sc_row + completion_ids.shape[0]]
                # Capture the head before _fp32_bind runs below.
                _sc_head_pending = (lm_head, lm_head_bias)
            if _unsloth_grpo_returns_hidden_states(unwrapped_model, new_hidden_states_chunk, lm_head):
                _fp32_bind(_need_entropy)
                if _sc_chunk_ids is not None and not _need_entropy and not _fused_route:
                    from unsloth_zoo.score_centering import grpo_fused_logps_and_head as _sc_fused
                    _sc_both = _sc_fused(
                        new_hidden_states_chunk, lm_head, completion_ids, _sc_chunk_ids,
                        logit_scale_multiply, logit_scale_divide, logit_softcapping, temperature,
                        lm_head_bias = lm_head_bias,
                    )
                    if _sc_both is not None:
                        _sc_head_list.append(_sc_both[1])
                        return _sc_both[0]
            if _sc_head_pending is not None:
                _sc_head_list.append(_sc_head_logprobs(
                    new_hidden_states_chunk, _sc_head_pending[0], _sc_chunk_ids, chunks,
                    logit_scale_multiply, logit_scale_divide, logit_softcapping, temperature,
                    lm_head_bias = _sc_head_pending[1],
                ))
                _sc_head_pending = None
            if _unsloth_grpo_returns_hidden_states(unwrapped_model, new_hidden_states_chunk, lm_head):
                _fp32_bind(_need_entropy)
                if _fused_route:
                    # The loss scores these rows; placeholder log-probs keep the [rows, W] layout
                    _rows = completion_ids.shape[0]
                    _row0 = sum(_x[1].shape[0] for _x in _fused_pad) // _fused_W
                    _fused_pad.append((
                        new_hidden_states_chunk.reshape(-1, new_hidden_states_chunk.shape[-1]),
                        completion_ids.reshape(-1),
                        torch.arange(_row0 * _fused_W, (_row0 + _rows) * _fused_W, device = completion_ids.device),
                    ))
                    return new_hidden_states_chunk.new_zeros(completion_ids.shape, dtype = torch.float32)
                if _need_entropy:
                    logps, entropies = _hidden_logps_and_entropies(new_hidden_states_chunk, completion_ids, chunks)
                    all_entropies_list.append(entropies)
                    return logps
                return efficient_log_softmax(
                    new_hidden_states_chunk,
                    lm_head,
                    completion_ids,
                    chunks = chunks,
                    logit_scale_multiply = logit_scale_multiply,
                    logit_scale_divide = logit_scale_divide,
                    logit_softcapping = logit_softcapping,
                    temperature = temperature,
                    batch_size = B,
                    lm_head_bias = lm_head_bias,
                )
            if _need_entropy:
                all_entropies_list.append(_raw_logits_entropies(new_hidden_states_chunk))
            return chunked_selective_log_softmax(
                new_hidden_states_chunk,
                completion_ids,
                temperature = temperature,
                chunks = chunks,
            )
        for (
            input_ids_chunk,
            attention_mask_chunk,
            vision_chunk,
            completion_ids
        ) in zipped_inputs:
                with autocaster:
                    if pixel_values is None:
                        new_hidden_states_chunk = unwrapped_model(
                            input_ids = input_ids_chunk,
                            attention_mask = attention_mask_chunk,
                            **vision_chunk,
                        ).logits

                        new_hidden_states_chunk = new_hidden_states_chunk[:, -(logits_to_keep + max_left_pad + 1): , :]
                        new_hidden_states_chunk = new_hidden_states_chunk[:, :-1, :]
                        logprobs_chunk = compute_logprobs_chunk(new_hidden_states_chunk, completion_ids, input_ids_chunk)
                    elif _no_signal:
                        logprobs_chunk = torch.zeros(completion_ids.shape, device = completion_ids.device)
                    else:
                        new_hidden_states_chunk = unwrapped_model(
                            input_ids = input_ids_chunk,
                            attention_mask = attention_mask_chunk,
                            logits_to_keep = logits_to_keep + 1,
                            **vision_chunk,
                        ).logits

                        new_hidden_states_chunk = new_hidden_states_chunk[:, :-1, :]
                        logprobs_chunk = compute_logprobs_chunk(new_hidden_states_chunk, completion_ids, input_ids_chunk)
                    # Avoids race conditions with GPT OSS offload_embbed=True; no measurable slowdown.
                    device_synchronize()
                all_logprobs_list.append(logprobs_chunk)

        if new_logprobs is None:
            new_logprobs = torch.cat(all_logprobs_list, dim=0)
            _fused_items = _fused_pad
        elif _pg_use and _pg_result is not None:
            _fused_items = [_fused_pg] if _fused_pg is not None else []
        else:
            _fused_items = list(_fused_pack) if _fused_pack else []
        _fused_pad = _fused_pack = _fused_pg = None

        def _score_deferred(items, need_entropy):
            _one = len(items) == 1
            h = (items[0][0].contiguous() if _one else torch.cat([_x[0] for _x in items])).unsqueeze(0)
            t = (items[0][1] if _one else torch.cat([_x[1] for _x in items])).unsqueeze(0)
            slots = items[0][2] if _one else torch.cat([_x[2] for _x in items])
            grid = lambda v: torch.zeros(  # noqa: E731
                total_rows * _fused_W + 1, dtype = torch.float32, device = slots.device,
            ).index_put((slots,), v[0].to(torch.float32))[:-1].view(total_rows, _fused_W)
            with autocaster:
                if need_entropy:
                    lp, en = _hidden_logps_and_entropies(h, t, total_rows * multiplier)
                    return grid(lp), grid(en)
                lp = chunked_hidden_states_selective_log_softmax(
                    h, lm_head, t, total_rows * multiplier,
                    logit_scale_multiply, logit_scale_divide, logit_softcapping, temperature,
                    lm_head_bias = lm_head_bias,
                )
            return grid(lp), None

        if _fused_items:
            from unsloth_zoo.rl_replacements import (
                grpo_fused_head_fits as _grpo_fused_head_fits,
                GRPO_FUSED_ROUTE_STATS as _fused_stats,
            )
            _refresh_lm_head()
            if not _grpo_fused_head_fits(lm_head):
                _fused_stats["head_budget"] += 1
                new_logprobs, _fused_en = _score_deferred(_fused_items, _need_entropy)
                _fused_items = None
                if _fused_en is not None:
                    all_entropies_list = [_fused_en]
                _fused_en = None

        if kept_completion_rows is not None:
            completion_mask = completion_mask * kept_completion_rows.to(
                device = completion_mask.device, dtype = completion_mask.dtype,
            )

        entropy_mask = None
        new_entropies = None
        if _need_entropy and not _fused_items:
            new_entropies = torch.cat(all_entropies_list, dim = 0)
            if _entropy_mask_on:
                # TRL's own method per version, but multi-process TRL < 0.24 pads the gather so an empty rank cannot hang it.
                entropy_mask = _grpo_high_entropy_mask(
                    trainer, new_entropies.detach(), completion_mask, 1 - _entropy_quantile,
                    sample_weight = kwargs.get("sample_weight", None),
                )
                kwargs["entropy_mask"] = entropy_mask

        # DeepSpeed, no scaler: undo training_step's 1/GAS (transformers >= 5.19 skips it if loss_is_scaled_for_ga).
        upstream_scale = None
        if trainer.accelerator.scaler is None and getattr(trainer, "is_deepspeed_enabled", False):
            import transformers as _unsloth_transformers
            loss_is_scaled_for_ga = None
            if hasattr(_unsloth_transformers.Trainer, "loss_is_scaled_for_ga"):
                loss_is_scaled_for_ga = getattr(trainer, "loss_is_scaled_for_ga", None)
            if loss_is_scaled_for_ga is None:
                loss_is_scaled_for_ga = getattr(trainer, "compute_loss_func", None) is not None
            upstream_scale = 1.0
            if not loss_is_scaled_for_ga:
                upstream_scale = float(kwargs.get("current_gradient_accumulation_steps", 1))

        if _old_from_new:
            from unsloth_zoo.rl_replacements import grpo_old_logps_from_new as _grpo_old_logps_from_new
            old_logps = _grpo_old_logps_from_new(new_logprobs)
            if _store_old:
                from unsloth_zoo.rl_replacements import grpo_old_logps_store as _grpo_old_logps_store
                trainer._unsloth_grpo_stored_old_logps = _grpo_old_logps_store(
                    old_logps, _row_keep, _full_rows if _row_keep is not None else None,
                )
                if pad_eos_rows is not None:
                    # Scored with the EOS slot kept: later num_iterations passes must keep it too.
                    trainer._unsloth_grpo_stored_old_logps._unsloth_grpo_covers_eos = True
                if prompt_real_mask is not None:
                    # Later num_iterations passes get these back as old_logps: they keep this layout.
                    trainer._unsloth_grpo_stored_old_logps._unsloth_grpo_prompt_from_mask = True
        _rollout_unscored = None
        if _rollout_logps_as_old:
            old_logps, _rollout_unscored = grpo_rollout_old_fill_unscored(old_logps, new_logprobs)
            # grpo_compute_loss then clamps log(pi_theta / pi_rollout) to [-20, 20] like verl.
            kwargs["rollout_logps_as_old"] = True
        _rs_keep = None
        _rs_fixed_full = None
        if _rs_fixed_keep is not None:
            _rs_fixed_full = _rs_fixed_keep.to(completion_mask.device)
            _rs_keep = _rs_fixed_full if _row_keep is None else _rs_fixed_full.index_select(0, _row_keep.to(completion_mask.device))
            if _rs_keep.shape != completion_mask.shape:
                raise ValueError("Unsloth: UNSLOTH_GRPO_ROLLOUT_RS_NORMALIZE=retained cannot line up the buffered old-policy logprobs with the completion mask.")
        elif kwargs.get("rollout_rs", None) is not None and old_logps is not None and old_logps.shape == completion_mask.shape:
            _rs_log_ratio = None
            if _rollout_logps_as_old:
                _rs_log_ratio = new_logprobs.detach() - old_logps
            elif trainer.use_vllm and sampling_per_token_logps is not None and kwargs.get("vllm_importance_sampling_correction", False):
                _rs_log_ratio = old_logps - sampling_per_token_logps
            if _rs_log_ratio is not None:
                from unsloth_zoo.rl_replacements import grpo_rollout_rs_keep as _grpo_rollout_rs_keep
                _rs_keep = _grpo_rollout_rs_keep(_rs_log_ratio, completion_mask, kwargs["rollout_rs"])
        if _rs_retained and _rs_keep is not None:
            # The loss, its normaliser, the IS metrics and the entropy bonus must share one keep decision.
            kwargs["rollout_rs_keep"] = _rs_keep
        _fused_done = False
        if _fused_items:
            from unsloth_zoo.rl_replacements import grpo_fused_policy_loss as _grpo_fused_policy_loss
            _fused_ent_w = None
            if _entropy_bonus_on:
                _fused_ent_w = _grpo_entropy_bonus_weights(
                    completion_mask, None, _entropy_coef, kwargs, training = _training,
                )
            try:
                with autocaster:
                    loss, completion_length, mean_kl, delta, flat_is_ratio, coef_1, new_logprobs, new_entropies = _grpo_fused_policy_loss(
                        _fused_items, lm_head, lm_head_bias, total_rows, _fused_W,
                        old_logps, ref_logps, sampling_per_token_logps, completion_input_ids, completion_mask,
                        advantages, trainer.beta, trainer.accelerator.scaler, kwargs, upstream_scale, _fused_ent_w,
                        temperature, logit_scale_multiply, logit_scale_divide, logit_softcapping,
                        return_entropies = True,
                    )
                _fused_done = True
            except RuntimeError as _fused_err:
                from unsloth_zoo.out_of_memory import is_out_of_memory
                if not is_out_of_memory(_fused_err):
                    raise
                # Rescore after the handler, so the failed call's traceback and its buffers are freed first.
                _fused_stats["oom"] += 1
            if not _fused_done:
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                new_logprobs, new_entropies = _score_deferred(_fused_items, _entropy_bonus_on)
            _fused_items = _fused_ent_w = None
        if _adaptive_entropy and _training and new_entropies is not None and new_entropies.shape == completion_mask.shape:
            from unsloth_zoo.rl_replacements import grpo_adaptive_entropy_update as _grpo_adaptive_entropy_update
            _grpo_adaptive_entropy_update(
                trainer, new_entropies, completion_mask if entropy_mask is None else completion_mask * entropy_mask,
                sample_weight = kwargs.get("sample_weight", None),
            )
        # TRL's `entropy` metric, from already-scored entropies; compute_loss pops it.
        trainer._unsloth_grpo_entropy_mean = None
        if new_entropies is not None and new_entropies.shape == completion_mask.shape:
            with torch.no_grad():
                _ent_mask = completion_mask.to(device = new_entropies.device, dtype = torch.float32)
                trainer._unsloth_grpo_entropy_mean = (
                    (new_entropies.detach().to(torch.float32) * _ent_mask).sum() / _ent_mask.sum().clamp(min = 1.0)
                )
        _loss_sampling_logps = sampling_per_token_logps
        if _rollout_logps_as_old and _sampler_kl_coef != 0.0 and _rollout_unscored is not None:
            # NaN marks tokens the rollout left unscored, so the sampler KL skips them.
            _loss_sampling_logps = old_logps.masked_fill(_rollout_unscored, float("nan"))
        _sc_correction = None
        if _sc_ids is not None and not _fused_done:
            _sc_correction = grpo_score_centering_term(
                trainer, kwargs, _sc_head_list, _sc_ids, _sc_logps, completion_mask, _rollout_logps_as_old, _training,
            )
        _sc_head_list = None
        if not _fused_done:
            with autocaster:
                loss, completion_length, mean_kl, delta, flat_is_ratio, coef_1 = UnslothEfficientGRPO.apply(
                    new_logprobs,
                    old_logps,
                    ref_logps,
                    _loss_sampling_logps,
                    lm_head,
                    completion_input_ids,
                    completion_mask,
                    advantages,
                    trainer.beta,
                    trainer.accelerator.scaler,
                    1,
                    kwargs,
                    upstream_scale,
                    *(() if _sc_correction is None else (_sc_correction,)),
                )
        _rollout_stats_args = None
        _rollout_stats_kwargs = {}
        _rollout_bucket_args = None
        if _rollout_logps_as_old:
            # Unclamped log(pi_theta / pi_rollout) for the KL diagnostics; the loss ratio is clamped to [-20, 20].
            _raw_log_ratio = new_logprobs.detach().to(torch.float64) - old_logps.detach().to(torch.float64)
            if _raw_log_ratio.shape != completion_mask.shape:
                _raw_log_ratio = torch.log(coef_1.detach().to(torch.float64))
            delta, flat_is_ratio = grpo_rollout_as_old_ratio_metrics(coef_1, completion_mask, _raw_log_ratio)
            if _rs_keep is not None and flat_is_ratio is not None:
                # Rejected tokens get IS weight 0, so rejected_frac counts them and ESS drops them.
                flat_is_ratio = torch.where(_rs_keep, flat_is_ratio, torch.zeros_like(flat_is_ratio))
            if _rollout_metrics_on and flat_is_ratio is not None:
                _log_ratio = torch.nan_to_num(_raw_log_ratio, nan = 0.0, posinf = 670.0, neginf = -670.0)
                _log_ratio = torch.where(completion_mask.to(torch.bool), _log_ratio, torch.zeros_like(_log_ratio))
                if _rollout_unscored is not None:
                    # Unscored tokens carry no mismatch information: NaN leaves them out of the sums.
                    _log_ratio = torch.where(_rollout_unscored, torch.full_like(_log_ratio, float("nan")), _log_ratio)
                # An overflowed ratio is capped (finite squares) so ESS tends to its 1 / N limit, not nan.
                _ess_weights = torch.clamp(flat_is_ratio.to(torch.float64), max = 1e100)
                _rollout_stats_args = (_log_ratio, torch.zeros_like(_log_ratio), completion_mask, _ess_weights)
                _rollout_stats_kwargs = {"logps": False}
                if new_logprobs.shape == completion_mask.shape and old_logps.shape == completion_mask.shape:
                    _bucket_mask = completion_mask.to(torch.bool)
                    if _rollout_unscored is not None:
                        _bucket_mask = _bucket_mask & ~_rollout_unscored
                    _rollout_bucket_args = (new_logprobs, old_logps, _bucket_mask, new_entropies)
        elif (
            _rollout_metrics_on and old_logps is not None and sampling_per_token_logps is not None
            and flat_is_ratio is not None and flat_is_ratio.numel() > 0
        ):
            _rollout_stats_args = (old_logps, sampling_per_token_logps, completion_mask, flat_is_ratio)
            _rollout_stats_kwargs = {
                "clip_max": kwargs.get("vllm_importance_sampling_clip_max", None),
                "clip_min": kwargs.get("vllm_importance_sampling_clip_min", None),
            }
            if old_logps.shape == sampling_per_token_logps.shape == completion_mask.shape:
                _rollout_bucket_args = (old_logps, sampling_per_token_logps, completion_mask, new_entropies)
        if _rollout_stats_args is not None:
            from unsloth_zoo.rl_replacements import (
                grpo_rollout_mismatch_stats as _grpo_rollout_mismatch_stats,
                grpo_rollout_mismatch_metrics as _grpo_rollout_mismatch_metrics,
                grpo_rollout_bucket_stats as _grpo_rollout_bucket_stats,
                grpo_rollout_bucket_metrics as _grpo_rollout_bucket_metrics,
                grpo_rollout_stats_reduce as _grpo_rollout_stats_reduce,
                grpo_warn_rollout_mismatch as _grpo_warn_rollout_mismatch,
            )
            _rollout_stats = _grpo_rollout_mismatch_stats(*_rollout_stats_args, **_rollout_stats_kwargs)
            # Appended bucket sums pool as sums; zeros keep the gather length equal.
            _n_mismatch = _rollout_stats.numel()
            if _rollout_bucket_args is not None:
                _bucket_stats = _grpo_rollout_bucket_stats(*_rollout_bucket_args)
            else:
                _bucket_stats = torch.zeros(10, dtype = torch.float64)
            _rollout_stats = torch.cat([_rollout_stats, _bucket_stats.to(_rollout_stats.device)])
            _rollout_gather = getattr(getattr(trainer, "accelerator", None), "gather", None)
            if _rollout_gather is not None:
                _rollout_stats = _rollout_gather(_rollout_stats.reshape(1, -1)).reshape(-1, _rollout_stats.numel())
            else:
                _rollout_stats = _rollout_stats.reshape(1, -1)
            _rollout_stats = _grpo_rollout_stats_reduce(_rollout_stats)
            _metrics = trainer._metrics
            _bucket = "train" if _training else "eval"
            if "train" in _metrics:
                _metrics = _metrics[_bucket]
            # Pool sums since the last log, not average ratios; TRL's log() clears _metrics, restarting the window.
            _rollout_acc = getattr(trainer, "_unsloth_rollout_mismatch_stats", None)
            if not isinstance(_rollout_acc, dict):
                _rollout_acc = {}
                trainer._unsloth_rollout_mismatch_stats = _rollout_acc
            _prev = _rollout_acc.get(_bucket)
            if _prev is not None and "sampling/rollout_kl_k1/mean" in _metrics:
                _prev = _prev.to(_rollout_stats.device)
                _rollout_stats = _grpo_rollout_stats_reduce(torch.stack([_prev, _rollout_stats]))
            _rollout_acc[_bucket] = _rollout_stats.detach()
            _mismatch_metrics = _grpo_rollout_mismatch_metrics(_rollout_stats[:_n_mismatch])
            for _name, _value in _mismatch_metrics.items():
                _metrics[_name] = [_value]
            if _training:
                _grpo_warn_rollout_mismatch(trainer, _mismatch_metrics)
            for _name, _value in _grpo_rollout_bucket_metrics(_rollout_stats[_n_mismatch:]).items():
                _metrics[_name] = [_value]
        if _entropy_bonus_on and not _fused_done:
            # (the fused loss already carries the entropy bonus)
            _entropy_weights = _grpo_entropy_bonus_weights(
                completion_mask * _rs_keep.to(completion_mask.dtype) if (_rs_retained and _rs_keep is not None) else completion_mask,
                entropy_mask, _entropy_coef, kwargs, training = _training,
            )
            if _rs_keep is not None:
                # Rejected tokens leave the entropy bonus as in verl; by default its normaliser still counts them.
                _entropy_weights = torch.where(_rs_keep.to(_entropy_weights.device), _entropy_weights, 0.0)
            _scaler = trainer.accelerator.scaler
            loss = loss + _UnslothGRPOEntropyBonus.apply(
                new_entropies, _entropy_weights.to(new_entropies.device),
                _scaler.get_scale() if _scaler is not None else 1.0, upstream_scale,
            )
        if _no_signal:
            from unsloth_zoo.rl_replacements import grpo_zero_gradient_loss as _grpo_zero_gradient_loss
            torch.set_grad_enabled(True)
            _refresh_lm_head()
            with autocaster:
                loss = loss + _grpo_zero_gradient_loss(
                    unwrapped_model, lm_head, lm_head_bias, input_ids, pictures = pixel_values is not None,
                ).to(loss.device)
    finally:
        if _manual_ddp_token is not None:
            _GRPO_MANUAL_DDP.reset(_manual_ddp_token)
        if _no_signal:
            torch.set_grad_enabled(True)
        if _unsloth_prior_hidden_states is None:
            os.environ.pop("UNSLOTH_RETURN_HIDDEN_STATES", None)
        else:
            os.environ["UNSLOTH_RETURN_HIDDEN_STATES"] = _unsloth_prior_hidden_states

    # Force logits (not hidden states) again or output is gibberish.
    os.environ["UNSLOTH_RETURN_HIDDEN_STATES"] = "0"

    if _row_keep is not None:
        # Metrics cover every row: dropped rows use ratio 1, and nan IS values without pi_old.
        from unsloth_zoo.rl_replacements import grpo_zero_advantage_expand as _expand
        _dropped = torch.ones(_full_rows, dtype = torch.bool, device = _row_keep.device)
        _dropped[_row_keep] = False
        _dropped = _dropped.nonzero().squeeze(1)
        _is_metric = (
            torch.is_tensor(delta) and delta.dim() == 2 and delta.shape[0] == _row_keep.numel()
            and torch.is_tensor(flat_is_ratio) and flat_is_ratio.shape == delta.shape
        )
        if _is_metric:
            delta = _expand(_row_keep, _full_rows, delta, float("nan"))
            flat_is_ratio = _expand(_row_keep, _full_rows, flat_is_ratio, float("nan"))
            if _full["old"] is not None and _full["sampling"] is not None:
                from unsloth_zoo.rl_replacements import grpo_compute_loss as _grpo_compute_loss_eager
                _pick = lambda x: x.index_select(0, _dropped.to(x.device))
                _kw = {k: v for k, v in kwargs.items() if k not in ("full_batch_rows", "full_batch_tokens", "sample_weight", "rollout_rs_keep")}
                if _rs_fixed_full is not None:
                    _kw["rollout_rs_keep"] = _pick(_rs_fixed_full)
                with torch.no_grad():
                    _out = _grpo_compute_loss_eager(
                        None, _pick(_full["old"]), _pick(_full["old"]), _pick(_full["sampling"]),
                        _pick(_full["ids"]), _pick(_full["mask"]), 0.0, _pick(_full["advantages"]), **_kw,
                    )
                _d_delta, _d_ratio = _out[3], _out[4]
                # Stored pi_old is NaN for these rows: keep them unscored.
                _unscored = torch.isnan(_pick(_full["old"])).all(dim = -1, keepdim = True)
                if bool(_unscored.any()):
                    _d_delta = _d_delta.masked_fill(_unscored.to(_d_delta.device), float("nan"))
                    _d_ratio = _d_ratio.masked_fill(_unscored.to(_d_ratio.device), float("nan"))
                delta = delta.index_copy(0, _dropped.to(delta.device), _d_delta.to(delta.dtype))
                flat_is_ratio = flat_is_ratio.index_copy(0, _dropped.to(flat_is_ratio.device), _d_ratio.to(flat_is_ratio.dtype))
        coef_1 = _expand(_row_keep, _full_rows, coef_1, 1.0)
        completion_mask = _full["mask"]
        completion_length = completion_mask.to(torch.float32).sum(1).mean()

    return loss, completion_length, mean_kl, delta, flat_is_ratio, coef_1, completion_mask

from unsloth_zoo.temporary_patches.utils import torch_compile_with_fallback
@torch_compile_with_fallback(dynamic = True, fullgraph = True, options = torch_compile_options)
def grpo_compute_loss_slow(
    ref,
    new,
    old,
    sampling_per_token_logps,
    input_ids,
    mask,
    beta,
    advantages,
    **kwargs
):
    # All Unsloth Zoo code licensed under AGPL3
    loss_type = kwargs.get("loss_type", "grpo")
    epsilon_low = kwargs.get("epsilon_low", 0.2)
    epsilon_high = kwargs.get("epsilon_high", 0.2)
    max_completion_length = kwargs.get("max_completion_length", 8192)
    delta = kwargs.get("delta", None)
    importance_sampling_level = kwargs.get("importance_sampling_level", "token")
    num_items_in_batch = kwargs.get("num_items_in_batch", None)
    current_gradient_accumulation_steps = kwargs.get("current_gradient_accumulation_steps", 1)
    steps_per_generation = kwargs.get("steps_per_generation", None)
    num_processes = kwargs.get("num_processes", 1)
    use_vllm = kwargs.get("use_vllm", False)
    # The off-policy mask uses vLLM logprobs even when this is off; it gates the IS ratio on the loss.
    vllm_importance_sampling_correction = kwargs.get("vllm_importance_sampling_correction", False)
    vllm_importance_sampling_mode = kwargs.get("vllm_importance_sampling_mode", "sequence_mask")
    vllm_importance_sampling_cap = kwargs.get("vllm_importance_sampling_cap", 2.0)
    vllm_importance_sampling_clip_min = kwargs.get("vllm_importance_sampling_clip_min", None)
    vllm_importance_sampling_clip_max = kwargs.get("vllm_importance_sampling_clip_max", 3.0)
    get_sapo_token_loss = kwargs.get("get_sapo_token_loss", None)
    sapo_temperature_pos = kwargs.get("sapo_temperature_pos", 1.0)
    sapo_temperature_neg = kwargs.get("sapo_temperature_neg", 1.05)
    get_gamma_weights = kwargs.get("get_gamma_weights", None)
    vespo_k_pos = kwargs.get("vespo_k_pos", 2.0)
    vespo_lambda_pos = kwargs.get("vespo_lambda_pos", 3.0)
    vespo_k_neg = kwargs.get("vespo_k_neg", 3.0)
    vespo_lambda_neg = kwargs.get("vespo_lambda_neg", 2.0)
    get_off_policy_mask = kwargs.get("get_off_policy_mask", None)
    off_policy_mask_threshold  = kwargs.get("off_policy_mask_threshold", None)
    # TRL top_entropy_quantile: masks the policy term, not the KL.
    entropy_mask = kwargs.get("entropy_mask", None)
    # Parsed (option, lower_log, upper) tuples from grpo_parse_rollout_rs, or None.
    rollout_rs = kwargs.get("rollout_rs", None)
    # Per-completion weights normalised over the whole generation batch; replaces the loss_type normaliser.
    sample_weight = kwargs.get("sample_weight", None)
    # Full micro-batch counts when zero-advantage rows were skipped, so the normaliser is unchanged.
    full_batch_rows = kwargs.get("full_batch_rows", None)
    full_batch_tokens = kwargs.get("full_batch_tokens", None)
    use_bias_correction_kl = kwargs.get("use_bias_correction_kl", False)
    # UNSLOTH_GRPO_KL_CAP: "clamp" caps k3 at 10, "linear" continues it by its tangent, "none" adds no cap.
    kl_cap = kwargs.get("kl_cap", "clamp")
    # StableReinforce (Tinker): coef * KL(sampler || policy) on the sampled tokens; 0 is off.
    sampler_kl_coef = kwargs.get("sampler_kl_coef", 0.0)
    sampler_kl_estimator = kwargs.get("sampler_kl_estimator", "k1")
    # With rollout logps as pi_old, the raw logps only mark tokens the engine left unscored (nan).
    sampler_kl_valid = None
    if sampler_kl_coef != 0.0 and kwargs.get("rollout_logps_as_old", False) and sampling_per_token_logps is not None:
        sampler_kl_valid = ~torch.isnan(sampling_per_token_logps)
        sampling_per_token_logps = None
    # loss_type="reinforce": per-token score-centering term (arXiv 2609.20807), [B, T] with gradient.
    score_centering_correction = kwargs.get("score_centering_correction", None)
    input_ids = input_ids.unsqueeze(-1)

    importance_sampling_ratio = None
    # Bool (B, T) keep mask from rollout_rs; None when rejection is off.
    rs_keep = None

    # Masked columns may disagree between logp paths: exp can overflow to inf, and inf * 0 is nan.
    if mask is not None:
        _keep = mask.to(torch.bool)
        new = torch.where(_keep, new, 0.0)
        if old is not None: old = torch.where(_keep, old, 0.0)
        if ref is not None: ref = torch.where(_keep, ref, 0.0)

    if advantages.dim() == 1:
        advantages = advantages.unsqueeze(1)

    if off_policy_mask_threshold is not None:
        # new.detach() mirrors TRL's default when old is None: a zero-KL mask that keeps all.
        off_policy_mask = get_off_policy_mask(
            advantages=advantages,
            per_token_logps=new,
            sampling_per_token_logps=sampling_per_token_logps if sampling_per_token_logps is not None else (old if old is not None else new.detach()),
            mask=mask,
            off_policy_threshold=off_policy_mask_threshold,
        )

    with torch.no_grad():
        if use_vllm and sampling_per_token_logps is not None and vllm_importance_sampling_correction:
            # Match TRL: aggregate log-ratios then exp (product), not sum of exp ratios.
            importance_sampling_ratio = (old - sampling_per_token_logps) * mask
            # Unscored vLLM tokens arrive as nan and nan * 0 survives the mask: ratio 1, as TRL does.
            importance_sampling_ratio = torch.nan_to_num(importance_sampling_ratio, nan = 0.0)

            if vllm_importance_sampling_mode in ["sequence_mask", "sequence_truncate"]:
                importance_sampling_ratio = importance_sampling_ratio.sum(dim=-1, keepdim=True)
            elif vllm_importance_sampling_mode in ["geometric_mask", "geometric_truncate"]:
                # Geometric mean of the token ratios (verl seq_mean_k1): the product blows up on long rows.
                importance_sampling_ratio = importance_sampling_ratio.sum(dim=-1, keepdim=True) / mask.sum(dim=-1, keepdim=True).clamp(min=1.0)

            # Bounded like verl (SAFETY_BOUND): log ratios past ~88 overflow float32 exp to inf.
            importance_sampling_ratio = torch.exp(torch.clamp(importance_sampling_ratio, min = -20.0, max = 20.0))

            if vllm_importance_sampling_mode in ["token_truncate", "sequence_truncate", "geometric_truncate"]:
                importance_sampling_ratio = torch.clamp(
                    importance_sampling_ratio, 
                    min=vllm_importance_sampling_clip_min,
                    max=vllm_importance_sampling_clip_max
                )
            elif vllm_importance_sampling_mode in ["token_mask", "sequence_mask", "geometric_mask"]:
                min_val = (
                    vllm_importance_sampling_clip_min
                    if vllm_importance_sampling_clip_min is not None
                    else -math.inf
                )

                max_val = (
                    vllm_importance_sampling_clip_max
                    if vllm_importance_sampling_clip_max is not None
                    else math.inf
                )

                invalid_mis_mask = (importance_sampling_ratio < min_val) | (
                        importance_sampling_ratio > max_val
                )

                importance_sampling_ratio = importance_sampling_ratio.masked_fill(
                        invalid_mis_mask, value=0.0
                )
            else:
                raise ValueError(
                        f"Unknown vLLM importance sampling mode: {vllm_importance_sampling_mode}. Possible values are 'token_truncate', 'token_mask', 'sequence_truncate', 'sequence_mask', 'geometric_truncate' and 'geometric_mask'."
                )

        # verl compute_rollout_rejection_mask: rejected tokens leave policy and KL terms, not the default normaliser.
        rs_log_ratio = None
        if rollout_rs is not None:
            if use_vllm and sampling_per_token_logps is not None and vllm_importance_sampling_correction:
                rs_log_ratio = old - sampling_per_token_logps
            elif kwargs.get("rollout_logps_as_old", False) and old is not None:
                rs_log_ratio = new.detach() - old
        rs_fixed_keep = kwargs.get("rollout_rs_keep", None)
        if rs_log_ratio is not None and rs_fixed_keep is not None:
            # Apply the caller's keep mask, not a second threshold decision that float rounding can flip.
            rs_keep = rs_fixed_keep.to(device = rs_log_ratio.device, dtype = torch.bool)
            if importance_sampling_ratio is not None:
                importance_sampling_ratio = torch.where(rs_keep, importance_sampling_ratio, 0.0)
        elif rs_log_ratio is not None:
            rs_log_ratio = torch.clamp(torch.nan_to_num(rs_log_ratio * mask, nan = 0.0), min = -20.0, max = 20.0)
            rs_mask = mask.to(rs_log_ratio.dtype)
            rs_count = rs_mask.sum(dim=-1, keepdim=True).clamp(min=1.0)
            rs_keep = torch.ones_like(rs_log_ratio)
            for rs_option, rs_lower, rs_upper in rollout_rs:
                if rs_option.endswith("k1"):
                    rs_stat = -rs_log_ratio
                elif rs_option.endswith("k2"):
                    rs_stat = 0.5 * rs_log_ratio * rs_log_ratio
                else:
                    rs_stat = torch.expm1(rs_log_ratio) - rs_log_ratio
                rs_stat = rs_stat * rs_mask
                if rs_option.startswith("seq_sum"):
                    rs_stat = rs_stat.sum(dim=-1, keepdim=True)
                elif rs_option.startswith("seq_mean"):
                    rs_stat = rs_stat.sum(dim=-1, keepdim=True) / rs_count
                elif rs_option.startswith("seq_max"):
                    # k2, k3 >= 0 and masked entries are 0, so this is the masked max.
                    rs_stat = rs_stat.amax(dim=-1, keepdim=True)
                if rs_lower is not None:
                    rs_pass = (rs_stat >= rs_lower) & (rs_stat <= rs_upper)
                else:
                    rs_pass = rs_stat <= rs_upper
                rs_keep = rs_keep * rs_pass.to(rs_keep.dtype)
            rs_keep = rs_keep > 0
            if importance_sampling_ratio is not None:
                # Select, not multiply: an unclipped ratio can overflow to inf and inf * 0 is nan.
                importance_sampling_ratio = torch.where(rs_keep, importance_sampling_ratio, 0.0)
    pass

    # Must detach when old is None: exp(new - new.detach()) == 1 but keeps grads correct.
    if old is not None:
        log_ratio = new - old
    else:
        log_ratio = new - new.detach()
    if kwargs.get("rollout_logps_as_old", False):
        # The rollout gap can pass 88 nats (float32 exp overflow); verl clamps to [-20, 20] too.
        log_ratio = torch.clamp(log_ratio, min = -20.0, max = 20.0)

    # Select before exp: an overflowing exp on a rejected token would backprop inf * 0 = nan.
    ratio_log_ratio = log_ratio
    ratio_mask = mask
    if rs_keep is not None:
        ratio_log_ratio = torch.where(rs_keep, log_ratio, 0.0)
        ratio_mask = mask * rs_keep.to(mask.dtype)

    if importance_sampling_level == "token":
        log_importance_weights = ratio_log_ratio
    elif importance_sampling_level == "sequence":
        log_importance_weights = (ratio_log_ratio * ratio_mask).sum(-1) / ratio_mask.sum(-1).clamp(min=1.0)
        log_importance_weights = log_importance_weights.unsqueeze(-1)
    else:
        raise ValueError(
            f"Unknown importance sampling level: {importance_sampling_level}. Possible values are 'token' "
            "and 'sequence'."
        )

    # Last fp32 input with finite exp: past it, a clipped token's backward is 0 * inf = NaN.
    # Clamp after sequence reduction, not per token; +/-20 would wrongly clip representable terms.
    if old is not None and log_importance_weights.dtype == torch.float32:
        limit = 88.72283172607422
        log_importance_weights = torch.where(log_importance_weights > limit, limit, log_importance_weights)
    coef_1 = torch.exp(log_importance_weights)

    # Reverse KL: low-variance low-bias estimator as used in the GRPO paper.
    if beta != 0.0:
        # Keep expm1 finite (TRL does not clamp).
        kl_log_ratio = torch.clamp(ref - new, min = -20.0, max = 20.0)
        if kl_cap == "linear" and not use_bias_correction_kl:
            # k3(2.6108686381498756) = 10, and the slope there is 12.61086863814987.
            kl_x = torch.clamp(kl_log_ratio, max = 2.6108686381498756)
            kl_i = torch.expm1(kl_x) - kl_x + 12.61086863814987 * (kl_log_ratio - kl_x)
        else:
            kl_i = torch.expm1(kl_log_ratio) - kl_log_ratio
        # TRL #8664: pre-clamp non-detached per-token ratio at any level, before the loss_type dispatch.
        if use_bias_correction_kl:
            # Sequence coef_1 is the mean; clamp the per-token exp (past ~88 nats inf * 0 backprops nan).
            kl_i = kl_i * (coef_1 if importance_sampling_level == "token"
                           else torch.exp(torch.clamp(ratio_log_ratio, min = -20.0, max = 20.0)))
        # Clamp after correction so a saturated KL also stops the ratio's gradient.
        if kl_cap == "clamp" or (kl_cap == "linear" and use_bias_correction_kl):
            kl_i = torch.clamp(kl_i, min = -10.0, max = 10.0)
    else:
        if importance_sampling_level == "sequence":
            kl_i = new.new_zeros(new.size(0), 1)
        else:
            kl_i = torch.zeros_like(new)

    if loss_type == "cispo":
        clamped_ratios = torch.clamp(coef_1, max=epsilon_high).detach()
        loss_i = -clamped_ratios * advantages * new
    elif loss_type in ["grpo", "bnpo", "dr_grpo", "dapo", "luspo"]:
        coef_2 = torch.clamp(coef_1, 1 - epsilon_low, 1 + epsilon_high)

        if delta is not None:
            loss_1 = torch.clamp(coef_1, max=delta) * advantages
        else:
            loss_1 = coef_1 * advantages
        pass
        loss_2 = coef_2 * advantages
        loss_i = -torch.min(loss_1, loss_2)
    elif loss_type == "sapo":
        temperatures = torch.where(advantages > 0, sapo_temperature_pos, sapo_temperature_neg)
        soft_coef_1 = torch.sigmoid(temperatures * (coef_1 - 1)) * 4 / temperatures
        loss_i = -soft_coef_1 * advantages
    elif loss_type == "vespo":
        if get_gamma_weights is None:
            raise Exception("vespo is only available in TRL 1.0.0+")
        # TRL >= 1.18 keeps only tokens with IS ratio > 0; a neutral IS factor of 1 makes TRL < 1.18 match.
        vespo_mask = ratio_mask
        vespo_is_ratio = importance_sampling_ratio
        if importance_sampling_ratio is not None:
            vespo_keep = importance_sampling_ratio > 0
            vespo_mask = ratio_mask * vespo_keep.to(ratio_mask.dtype)
            vespo_is_ratio = torch.where(vespo_keep, importance_sampling_ratio, 1.0)
        phi_seq = get_gamma_weights(
            advantages=advantages,
            log_ratio_per_token=ratio_log_ratio,
            mask=vespo_mask,
            importance_sampling_ratio=vespo_is_ratio,
            k_pos=vespo_k_pos,
            lambda_pos=vespo_lambda_pos,
            k_neg=vespo_k_neg,
            lambda_neg=vespo_lambda_neg,
        )
        loss_i = -phi_seq * advantages * new * vespo_mask
    elif loss_type == "reinforce":
        # verl compute_policy_loss_reinforce: -sg[w] * A * log pi, no PPO clip.
        with torch.no_grad():
            if kwargs.get("rollout_logps_as_old", False) and old is not None:
                reinforce_log_w = torch.nan_to_num((new.detach() - old) * mask, nan = 0.0)
                # Aggregate first, then bound, as verl does.
                if vllm_importance_sampling_mode in ["sequence_mask", "sequence_truncate"]:
                    reinforce_log_w = reinforce_log_w.sum(dim = -1, keepdim = True)
                elif vllm_importance_sampling_mode in ["geometric_mask", "geometric_truncate"]:
                    reinforce_log_w = reinforce_log_w.sum(dim = -1, keepdim = True) / mask.sum(dim = -1, keepdim = True).clamp(min = 1.0)
                reinforce_w = torch.exp(torch.clamp(reinforce_log_w, min = -20.0, max = 20.0))
                if vllm_importance_sampling_mode in ["token_truncate", "sequence_truncate", "geometric_truncate"]:
                    reinforce_w = torch.clamp(reinforce_w, min = vllm_importance_sampling_clip_min, max = vllm_importance_sampling_clip_max)
                else:
                    reinforce_low = vllm_importance_sampling_clip_min if vllm_importance_sampling_clip_min is not None else -math.inf
                    reinforce_high = vllm_importance_sampling_clip_max if vllm_importance_sampling_clip_max is not None else math.inf
                    reinforce_w = torch.where(
                        (reinforce_w >= reinforce_low) & (reinforce_w <= reinforce_high), reinforce_w, 0.0,
                    )
            elif importance_sampling_ratio is not None:
                reinforce_w = importance_sampling_ratio
            else:
                reinforce_w = torch.ones_like(new)
        loss_i = -reinforce_w * advantages * new
        if score_centering_correction is not None:
            # Added after the IS weight (verl): an IcePop-zeroed token keeps its centering term.
            loss_i = loss_i + advantages * torch.where(mask.to(torch.bool), score_centering_correction, 0.0)
    else:
        raise ValueError(f"Unknown loss type: {loss_type}")

    if off_policy_mask_threshold is not None:
        loss_i = loss_i * off_policy_mask

    if entropy_mask is not None:
        loss_i = loss_i * entropy_mask

    if use_vllm and sampling_per_token_logps is not None and vllm_importance_sampling_correction:
        # vespo applies the IS ratio inside get_gamma_weights, reinforce in its own branch.
        if loss_type not in ("vespo", "reinforce"):
            loss_i = loss_i * importance_sampling_ratio
        with torch.no_grad():
            delta = torch.abs(old - sampling_per_token_logps)
            delta = delta * mask
            # Zeroed rather than filtered like TRL, to keep the returned shape.
            delta = torch.nan_to_num(delta, nan = 0.0, posinf = math.inf)
            flat_is_ratio = importance_sampling_ratio * mask
    else:
        delta = torch.tensor([]).detach()
        flat_is_ratio = torch.tensor([]).detach()
    if beta != 0.0:
        loss_i = loss_i + beta * kl_i
    if sampler_kl_coef != 0.0:
        # Not IS-weighted: the tokens are already drawn from the sampler.
        if sampling_per_token_logps is not None:
            sampler_logps = sampling_per_token_logps
        elif old is not None:
            sampler_logps = old
        else:
            sampler_logps = new.detach()
        # Unscored vLLM tokens (nan) and masked columns add no value and no gradient.
        sampler_valid = ~torch.isnan(sampler_logps)
        if sampler_kl_valid is not None:
            sampler_valid = sampler_valid & sampler_kl_valid
        if mask is not None:
            sampler_valid = sampler_valid & mask.to(torch.bool)
        sampler_logps = torch.where(sampler_valid, sampler_logps, new.detach())
        sampler_log_ratio = torch.clamp(new - sampler_logps, min = -20.0, max = 20.0)
        if sampler_kl_estimator == "k3":
            # r - 1 - log r with r = p / q: >= 0, gradient (r - 1) * grad log p.
            sampler_kl_i = torch.expm1(sampler_log_ratio) - sampler_log_ratio
        else:
            # k1 = log q - log p: gradient -grad log p on every sampled token.
            sampler_kl_i = -sampler_log_ratio
        loss_i = loss_i + sampler_kl_coef * torch.where(sampler_valid, sampler_kl_i, 0.0)
    if rs_keep is not None:
        # Select, so an inf or nan on a rejected token neither reaches the loss nor makes a nan gradient.
        loss_i = torch.where(rs_keep, loss_i, 0.0)

    mask = mask.to(torch.float32)
    n_mask_per_reward = mask.sum(1)
    # UNSLOTH_GRPO_ROLLOUT_RS_NORMALIZE=retained: grpo / sapo / bnpo divide by the kept tokens only.
    norm_mask = mask
    if kwargs.get("rollout_rs_retained", False) and rs_keep is not None:
        norm_mask = mask * rs_keep.to(mask.dtype)

    # https://github.com/huggingface/trl/blob/e8b8499f1f8d76838155b515e414ee98f757d6d5/trl/trainer/grpo_trainer.py#L1624
    if sample_weight is not None:
        # Same process / accumulation rescale as the dapo branch, whose weights are 1 / num_items_in_batch.
        normalizer = 1.0 / num_processes
        if steps_per_generation:
            normalizer = normalizer * current_gradient_accumulation_steps / steps_per_generation
        loss = (loss_i * mask * sample_weight.to(loss_i.dtype).unsqueeze(-1)).sum() / normalizer
    elif loss_type in ["grpo", "sapo"]:
        loss = (loss_i * mask).sum(-1) / norm_mask.sum(-1).clamp(min=1.0)
        loss = loss.mean() if full_batch_rows is None else loss.sum() / full_batch_rows
        loss = loss / current_gradient_accumulation_steps
    elif loss_type == "bnpo":
        # BNPO uses the local micro-batch token count even when TRL supplies a global count.
        n_tokens = norm_mask.sum() if full_batch_tokens is None else full_batch_tokens
        loss = (loss_i * mask).sum() / n_tokens.clamp(min=1.0)
        loss = loss / current_gradient_accumulation_steps
    elif loss_type == "dr_grpo":
        n_rows = loss_i.size(0) if full_batch_rows is None else full_batch_rows
        loss = (loss_i * mask).sum() / (n_rows * max_completion_length)
        loss = loss / current_gradient_accumulation_steps
    elif loss_type in ["cispo", "dapo", "vespo"]:
        # Floor at 1 like TRL: a fully masked batch (mask_truncated_completions) is 0/0 = nan otherwise.
        if torch.is_tensor(num_items_in_batch):
            normalizer = num_items_in_batch.clamp(min = 1.0) / num_processes
        else:
            normalizer = max(float(num_items_in_batch), 1.0) / num_processes
        # num_items_in_batch spans the whole generation batch; rescale to one accumulation window like TRL.
        if steps_per_generation:
            normalizer = normalizer * current_gradient_accumulation_steps / steps_per_generation
        loss = (loss_i * mask).sum() / normalizer
    elif loss_type == "reinforce":
        # verl seq-mean-token-sum: token sum per completion, mean over all rows of the micro-batch.
        n_rows = loss_i.size(0) if full_batch_rows is None else full_batch_rows
        loss = (loss_i * mask).sum() / n_rows
        loss = loss / current_gradient_accumulation_steps
    elif loss_type == "luspo":
        # loss_i is (B, T) unless sequence level with beta 0, so mask elementwise (TRL >= 1.10).
        loss = (loss_i * mask).sum(-1)
        loss = loss.mean() if full_batch_rows is None else loss.sum() / full_batch_rows
        normalizer = current_gradient_accumulation_steps
        loss = loss / normalizer
    else:
        raise ValueError(f"Unknown loss type: {loss_type}")

    # Token-mean as in TRL; rejected tokens add no KL but still count in the denominator.
    kl_metric = kl_i if rs_keep is None or beta == 0.0 else torch.where(rs_keep, kl_i, 0.0)
    with torch.inference_mode():
        completion_length = n_mask_per_reward.mean()
        mean_kl = (kl_metric * mask).sum() / n_mask_per_reward.sum().clamp(min = 1.0)
    return loss, completion_length, mean_kl, delta, flat_is_ratio, coef_1, mask

def grpo_update_SamplingParams(
    SamplingParams,
    generation_kwargs,
    vllm_sampling_params = None,
):
    good_sampling_params_keys = inspect.signature(SamplingParams).parameters.keys()

    new_generation_kwargs = {}
    for key in generation_kwargs.keys():
        if key in good_sampling_params_keys:
            new_generation_kwargs[key] = generation_kwargs[key]
    generation_kwargs = new_generation_kwargs

    if vllm_sampling_params is not None:
        overwrites = getattr(vllm_sampling_params, "_set_kwargs", None)
        if overwrites is None:
            default_sampling_params = SamplingParams()
            overwrites = {}
            for key in good_sampling_params_keys:
                if key.startswith("_") or not hasattr(vllm_sampling_params, key):
                    continue
                overwrited_key = getattr(vllm_sampling_params, key)
                if overwrited_key != getattr(default_sampling_params, key, None):
                    overwrites[key] = overwrited_key
        for key, overwrited_key in overwrites.items():
            if key in good_sampling_params_keys and key not in (
                "seed",
                "n",
                "temperature",
                "max_tokens",
                "logprobs",
            ):
                if key == "stop_token_ids" and generation_kwargs.get(key):
                    # Keep the trainer's EOS / end-of-turn stops next to the user's own.
                    stops = list(overwrited_key or [])
                    overwrited_key = stops + [t for t in generation_kwargs[key] if t not in stops]
                generation_kwargs[key] = overwrited_key
    elif (
        "detokenize" in good_sampling_params_keys
        and "detokenize" not in generation_kwargs
        and not generation_kwargs.get("stop")
    ):
        # Colocated consumers read only token ids and logprobs; stop strings need text, so they keep detokenize.
        generation_kwargs["detokenize"] = False
    return generation_kwargs

def _unsloth_chat_template_end_of_turn_id(processing_class):
    """The added token ending a final assistant turn, or None; same rule as TRL's get_chat_template_end_of_turn_token_id."""
    try:
        from transformers import ProcessorMixin
    except ImportError:
        ProcessorMixin = ()
    messages = [
        {"role": "user", "content": "dummy"},
        {"role": "assistant", "content": "dummy reply"},
    ]
    is_vlm = isinstance(processing_class, ProcessorMixin)
    if is_vlm:
        for message in messages:
            message["content"] = [{"type": "text", "text": message["content"]}]
    tokenizer = getattr(processing_class, "tokenizer", None) if is_vlm else processing_class
    if tokenizer is None:
        return None
    try:
        text = processing_class.apply_chat_template(messages, tokenize = False)
        if not isinstance(text, str):
            return None
        index = text.rfind("dummy reply")
        suffix = text[index + len("dummy reply") :] if index != -1 else ""
        suffix_ids = tokenizer(suffix, add_special_tokens = False)["input_ids"]
        token_id = next(
            (t for t in reversed(suffix_ids) if tokenizer.decode([t]).strip() != ""), None
        )
        added = set(tokenizer.get_added_vocab().values())
    except Exception:
        # No chat template, or a template that needs more than a plain user / assistant turn.
        return None
    return token_id if token_id in added else None

def _unsloth_rl_end_of_turn_stop(trainer_file, model, processing_class, train_dataset, args):
    """Add the chat template's end-of-turn id as a stop, since TRL <= 1.19 stops only on EOS ids."""
    import os
    import sys
    import inspect

    if os.environ.get("UNSLOTH_RL_END_OF_TURN_STOP", "1") == "0":
        return None
    if model is None or processing_class is None or train_dataset is None:
        return None
    class_name = {"grpo_trainer": "GRPOTrainer", "rloo_trainer": "RLOOTrainer"}.get(trainer_file)
    if class_name is None:
        return None
    try:
        # sys.modules, as import_module returns, rather than the package attribute.
        if trainer_file == "grpo_trainer":
            import trl.trainer.grpo_trainer
            trl_module = sys.modules["trl.trainer.grpo_trainer"]
        else:
            import trl.trainer.rloo_trainer
            trl_module = sys.modules["trl.trainer.rloo_trainer"]
        if hasattr(trl_module, "get_chat_template_end_of_turn_token_id"):
            return None
        # The module's own text: Unsloth rebinds trl_module.GRPOTrainer to its subclass.
        if "self.eos_token_ids = " not in inspect.getsource(trl_module):
            return None
        from trl.data_utils import is_conversational

        if not is_conversational(next(iter(train_dataset))):
            return None
    except Exception:
        return None
    # ignore_eos opts out of every EOS-like stop.
    user_generation_kwargs = (
        (getattr(args, "generation_kwargs", None) or {}) if args is not None else {}
    )
    vllm_sampling_params = getattr(args, "vllm_sampling_params", None) if args is not None else None
    if user_generation_kwargs.get("ignore_eos", False) or getattr(
        vllm_sampling_params, "ignore_eos", False
    ):
        return None
    generation_config = getattr(model, "generation_config", None)
    if generation_config is None:
        return None
    end_of_turn_id = _unsloth_chat_template_end_of_turn_id(processing_class)
    if end_of_turn_id is None:
        return None
    eos_token_ids = generation_config.eos_token_id
    if eos_token_ids is None:
        eos_token_ids = []
    elif isinstance(eos_token_ids, int):
        eos_token_ids = [eos_token_ids]
    else:
        eos_token_ids = list(eos_token_ids)
    tokenizer = getattr(processing_class, "tokenizer", processing_class)
    # TRL already stops (HF) and masks on the tokenizer EOS and the in-memory generation_config EOS ids.
    trl_stops = end_of_turn_id in eos_token_ids or end_of_turn_id == getattr(
        tokenizer, "eos_token_id", None
    )
    if not trl_stops:
        generation_config.eos_token_id = [*eos_token_ids, end_of_turn_id]
    vllm_stops = False
    if args is not None and (
        getattr(args, "use_vllm", False) or getattr(model, "vllm_engine", None) is not None
    ):
        # vLLM reads the checkpoint's generation_config.json, which can lack the id, so always pass it explicitly.
        generation_kwargs = dict(user_generation_kwargs)
        user_stops = list(generation_kwargs.get("stop_token_ids", None) or [])
        if end_of_turn_id not in user_stops:
            generation_kwargs["stop_token_ids"] = [*user_stops, end_of_turn_id]
            args.generation_kwargs = generation_kwargs
            vllm_stops = True
    if trl_stops and not vllm_stops:
        return None
    print(
        f"Unsloth: {class_name} also stops rollouts on the chat template's end-of-turn token "
        f"{tokenizer.decode([end_of_turn_id])!r} (id {end_of_turn_id})."
    )
    return end_of_turn_id

def _get_inference_mode_context_manager(model: torch.nn.Module):
    """Tensor subclasses such as torchao's break under inference mode (pytorch/pytorch#164872): use no_grad."""
    torchao_config = getattr(model, "torchao_config", None)
    if torchao_config is not None and torchao_config.qat_scheme is None:
        return torch.no_grad()
    # FSDP reuses gathered parameters, so a gather under inference mode breaks the next backward (unsloth#3551).
    import os, sys

    if os.environ.get("ACCELERATE_USE_FSDP", "").strip().lower() in ("1", "true", "yes", "on"):
        return torch.no_grad()
    if os.environ.get("FSDP_VERSION", "").strip() not in ("", "0"):
        return torch.no_grad()
    # Native FSDP2 sets neither variable above: read its launch flag and the mark shard_model leaves on the root.
    _fsdp2 = os.environ.get("UNSLOTH_FSDP2", "").strip().lower()
    if _fsdp2 in ("1", "true", "yes", "on", "native"):
        try:
            if int(os.environ.get("WORLD_SIZE", "1")) > 1:
                return torch.no_grad()
        except ValueError:
            pass
    for _m in (model, getattr(model, "module", None), getattr(model, "_orig_mod", None)):
        if _m is not None and getattr(_m, "_unsloth_fsdp2_native", False) is True:
            return torch.no_grad()
    accelerate_state = sys.modules.get("accelerate.state", None)
    shared_state = getattr(
        getattr(accelerate_state, "AcceleratorState", None), "_shared_state", None
    )
    if isinstance(shared_state, dict) and "FSDP" in str(shared_state.get("distributed_type", "")):
        return torch.no_grad()
    # ZeRO-3 reuses gathered persistent params (same poisoning); a known stage below 3 does not.
    deepspeed = os.environ.get("ACCELERATE_USE_DEEPSPEED", "").strip().lower() in (
        "1",
        "true",
        "yes",
        "on",
    ) or (
        isinstance(shared_state, dict)
        and "DEEPSPEED" in str(shared_state.get("distributed_type", ""))
    )
    if deepspeed:
        # Inline, not a helper: rl_replacements copies only this function into the GRPO trainer.
        stages = []
        hf_deepspeed = sys.modules.get("transformers.integrations.deepspeed", None)
        try:
            if hf_deepspeed is not None and hf_deepspeed.is_deepspeed_zero3_enabled():
                stages.append(3)
        except Exception:
            pass
        plugins = shared_state.get("deepspeed_plugins") if isinstance(shared_state, dict) else None
        if plugins is not None and not isinstance(plugins, dict):
            plugins = {"default": plugins}
        for plugin in (plugins or {}).values():
            if not getattr(plugin, "selected", True):
                continue
            # A config file's stage lives in hf_ds_config; zero_stage defaults to 2 regardless.
            stage = getattr(getattr(plugin, "hf_ds_config", None), "_stage", None)
            if not isinstance(stage, int) or stage < 0:
                stage = getattr(plugin, "zero_stage", None)
            stages.append(stage)
        env_stage = os.environ.get("ACCELERATE_DEEPSPEED_ZERO_STAGE", "").strip()
        if env_stage.isdigit():
            stages.append(int(env_stage))
        stages = [stage for stage in stages if isinstance(stage, int) and stage >= 0]
        if not stages or 3 in stages:
            return torch.no_grad()
    try:
        first = next(iter(model.parameters()), None)
    except Exception:
        first = None
    if first is not None and hasattr(first, "ds_id"):
        return torch.no_grad()
    return torch.inference_mode()

import os as _unsloth_os
UNSLOTH_ENABLE_LOGGING = _unsloth_os.environ.get('UNSLOTH_ENABLE_LOGGING', '0') in ('1', 'True', 'true')

UNSLOTH_GRPO_SEQ_PACKING_ON = _unsloth_os.environ.get('UNSLOTH_GRPO_SEQ_PACKING', '1').lower() not in ('0', 'false', 'no', 'off')

try:
    import inspect as _unsloth_inspect
    from unsloth_zoo.rl_replacements import RL_REPLACEMENTS as _unsloth_zoo_RL
    UNSLOTH_ZOO_HAS_MASKED_COL_GUARD = 'torch.where(_keep, new' in _unsloth_inspect.getsource(_unsloth_zoo_RL['grpo_compute_loss'])
except Exception:
    UNSLOTH_ZOO_HAS_MASKED_COL_GUARD = False

try:
    import inspect as _unsloth_inspect
    from unsloth_zoo.rl_replacements import chunked_hidden_states_selective_log_softmax as _unsloth_chunked_lsm
    UNSLOTH_ZOO_HAS_HEAD_BIAS = 'lm_head_bias' in _unsloth_inspect.signature(_unsloth_chunked_lsm).parameters
except Exception:
    UNSLOTH_ZOO_HAS_HEAD_BIAS = False

_pg_build_layout = _pg_enabled_fn = _pg_verify_on = _pg_tol_ok = _PG_TOL_KILL = None
UNSLOTH_GRPO_PREFIX_GROUPER_ON = _unsloth_os.environ.get('UNSLOTH_GRPO_PREFIX_GROUPER', '1').lower() not in ('0', 'false', 'no', 'off')
UNSLOTH_GRPO_PREFIX_GROUPER_VLLM_ON = _unsloth_os.environ.get('UNSLOTH_GRPO_PREFIX_GROUPER_VLLM', '1').lower() not in ('0', 'false', 'no', 'off')
if UNSLOTH_GRPO_PREFIX_GROUPER_ON:
    try:
        from unsloth.utils.prefix_grouper import build_group_layout as _pg_build_layout, prefix_grouper_enabled as _pg_enabled_fn, verify_on as _pg_verify_on, tol_ok as _pg_tol_ok, TOL_KILL as _PG_TOL_KILL
    except Exception:
        UNSLOTH_GRPO_PREFIX_GROUPER_ON = False

try:
    from unsloth_zoo.device_map_planner import detect_logit_transforms
except Exception:
    detect_logit_transforms = None

def _unsloth_follow_trainer_temperature(trainer):
    """Pass a later trainer.temperature on to the samplers, which keep __init__'s value (None: generation_kwargs set it)."""
    temperature = trainer.temperature
    if getattr(trainer, "_unsloth_rollout_temperature", None) in (None, temperature):
        return
    trainer._unsloth_rollout_temperature = temperature
    for name in ("generation_config", "vllm_generation"):
        sampler = getattr(trainer, name, None)
        if sampler is not None:
            sampler.temperature = temperature
    kwargs = getattr(trainer, "generation_kwargs", None)
    if isinstance(kwargs, dict) and "temperature" in kwargs:
        kwargs["temperature"] = temperature

def vLLMSamplingParams(**kwargs):
    from vllm import SamplingParams

    sampling_params = SamplingParams(**kwargs)
    sampling_params._set_kwargs = kwargs
    return sampling_params
@dataclass
class UnslothGRPOConfig(GRPOConfig):
    """
    
Configuration class for the [`GRPOTrainer`].

This class includes only the parameters that are specific to GRPO training. For a full list of training arguments,
please refer to the [`~transformers.TrainingArguments`] documentation. Note that default values in this class may
differ from those in [`~transformers.TrainingArguments`].

Using [`~transformers.HfArgumentParser`] we can turn this class into
[argparse](https://docs.python.org/3/library/argparse#module-argparse) arguments that can be specified on the
command line.

Parameters:
    > Parameters that control the model and reference model

    model_init_kwargs (`str`, `dict[str, Any]` or `None`, *optional*, defaults to `None`):
        Keyword arguments for [`~transformers.AutoModelForCausalLM.from_pretrained`], used when the `model`
        argument of the [`GRPOTrainer`] is provided as a string.
    disable_dropout (`bool`, *optional*, defaults to `False`):
        Whether to disable dropout in the model. This is useful for training with a reference model, as it prevents
        the model from generating different logprobs for the same input.

    > Parameters that control the data preprocessing

    remove_unused_columns (`bool`, *optional*, defaults to `False`):
        Whether to only keep the column `"prompt"` in the dataset. If you use a custom reward function that
        requires any column other than `"prompts"` and `"completions"`, you should keep this to `False`.
    max_prompt_length (`int` or `None`, *optional*, defaults to `512`):
        Maximum length of the prompt. If the prompt is longer than this value, it will be truncated left.
    num_generations (`int` or `None`, *optional*, defaults to `8`):
        Number of generations per prompt to sample. The effective batch size (num_processes * per_device_batch_size
        * gradient_accumulation_steps) must be evenly divisible by this value.
    max_completion_length (`int` or `None`, *optional*, defaults to `256`):
        Maximum length of the generated completion.
    ds3_gather_for_generation (`bool`, *optional*, defaults to `True`):
        This setting applies to DeepSpeed ZeRO-3. If enabled, the policy model weights are gathered for generation,
        improving generation speed. However, disabling this option allows training models that exceed the VRAM
        capacity of a single GPU, albeit at the cost of slower generation. Disabling this option is not compatible
        with vLLM generation.
    shuffle_dataset (`bool`, *optional*, defaults to `True`):
        Whether to shuffle the training dataset.

    > Parameters that control generation

    generation_batch_size: (`int` or `None`, *optional*, defaults to `None`):
        Batch size to use for generation. If `None`, it defaults to the effective training batch size:
        `per_device_train_batch_size * num_processes * steps_per_generation`. In other words, there is one
        generation batch processed per optimization step. Mutually exclusive with `steps_per_generation`.
    steps_per_generation: (`int` or `None`, *optional*, defaults to `None`):
        Number of steps per generation. If `None`, it defaults to `gradient_accumulation_steps`. Mutually exclusive
        with `generation_batch_size`.
    temperature (`float`, defaults to `1.0`):
        Temperature for sampling. The higher the temperature, the more random the completions.
    top_p (`float`, *optional*, defaults to `1.0`):
        Float that controls the cumulative probability of the top tokens to consider. Must be in (0, 1]. Set to
        `1.0` to consider all tokens.
    top_k (`int` or `None`, *optional*, defaults to `None`):
        Number of highest probability vocabulary tokens to keep for top-k-filtering. If `None`, top-k-filtering is
        disabled and all tokens are considered.
    min_p (`float` or `None`, *optional*, defaults to `None`):
        Minimum token probability, which will be scaled by the probability of the most likely token. It must be a
        value between `0.0` and `1.0`. Typical values are in the `0.01-0.2` range.
    repetition_penalty (`float`, *optional*, defaults to `1.0`):
        Float that penalizes new tokens based on whether they appear in the prompt and the generated text so far.
        Values > `1.0` encourage the model to use new tokens, while values < `1.0` encourage the model to repeat
        tokens.
    use_transformers_paged (`bool`, *optional*, defaults to `False`):
        Whether to use the `transformers` paged implementation for generation. If set to `True`, the `transformers`
        paged implementation will be used for generation instead of the default padded implementation. This
        parameter is only effective when `use_vllm` is set to `False`.
    cache_implementation (`str` or `None`, *optional*, defaults to `None`):
        Implementation of the cache method for faster generation when `use_vllm` is set to `False`.
    generation_kwargs (`dict[str, Any]` or `None`, *optional*, defaults to `None`):
        Additional keyword arguments to pass to `GenerationConfig` (if using transformers) or `SamplingParams` (if
        using vLLM) when sampling completions. This can be used to further customize the generation behavior, such
        as setting `suppress_tokens`, `num_beams`, etc. If it contains keys that conflict with the other generation
        parameters (like `min_p`, `top_p`, etc.), they will override them.

    > Parameters that control generation acceleration powered by vLLM

    use_vllm (`bool`, *optional*, defaults to `False`):
        Whether to use vLLM for generating completions. If set to `True`, the trainer will use vLLM for generation
        instead of the default model.generate(). Requires `vllm` to be installed.
    vllm_mode (`str`, *optional*, defaults to `"server"`):
        Mode to use for vLLM integration when `use_vllm` is set to `True`. Must be one of `"server"` or
        `"colocate"`.

        - `"server"`: The trainer will send generation requests to a separate vLLM server. Make sure a TRL vLLM
          server is running (start with `trl vllm-serve`).
        - `"colocate"`: vLLM will run in the same process and share the training GPUs. This avoids the need for a
          separate server but may cause resource contention with training.
    vllm_model_impl (`str`, *optional*, defaults to `"vllm"`):
        Model implementation to use for vLLM. Must be one of `"transformers"` or `"vllm"`. `"transformers"`: Use
        the `transformers` backend for model implementation. `"vllm"`: Use the `vllm` library for model
        implementation.
    vllm_guided_decoding_regex (`str` or `None`, *optional*, defaults to `None`):
        Regex for vLLM guided decoding. If `None` (default), guided decoding is disabled.

    > Parameters that control the vLLM server (only used when `vllm_mode` is `"server"`)

    vllm_server_base_url (`str` or `None`, *optional*, defaults to `None`):
        Base URL for the vLLM server (e.g., `"http://localhost:8000"`). If provided, `vllm_server_host` and
        `vllm_server_port` are ignored.
    vllm_server_host (`str`, *optional*, defaults to `"0.0.0.0"`):
        Host of the vLLM server to connect to. Ignored if `vllm_server_base_url` is provided.
    vllm_server_port (`int`, *optional*, defaults to `8000`):
        Port of the vLLM server to connect to. Ignored if `vllm_server_base_url` is provided.
    vllm_server_timeout (`float`, *optional*, defaults to `240.0`):
        Total timeout duration in seconds to wait for the vLLM server to be up. If the server is not up after the
        timeout, a `ConnectionError` is raised.

    > Parameters that control colocated vLLM execution (only used when `vllm_mode` is `"colocate"`)

    vllm_gpu_memory_utilization (`float`, *optional*, defaults to `0.3`):
        Control the GPU memory utilization for vLLM. This setting only applies when `vllm_mode` is set to
        `"colocate"`. If you are using `vllm_mode="server"`, this parameter must be passed separately when
        launching the vLLM server via the `--vllm_gpu_memory_utilization` flag.
    vllm_tensor_parallel_size (`int`, *optional*, defaults to `1`):
        Control the tensor parallel size for vLLM. This setting only applies when `vllm_mode` is set to
        `"colocate"`. If you are using `vllm_mode="server"`, this parameter must be passed separately when
        launching the vLLM server via the `--vllm_tensor_parallel_size` flag.
    vllm_enable_sleep_mode (`bool`, *optional*, defaults to `False`):
        Whether to enable sleep mode for vLLM. If `True`, vLLM will sleep during the optimization step and woken
        for weight sync and generation.

    > Parameters that control the training

    beta (`float`, *optional*, defaults to `0.0`):
        KL coefficient. If `0.0` (default), the reference model is not loaded, reducing memory usage and improving
        training speed.
    num_iterations (`int`, *optional*, defaults to `1`):
        Number of iterations per batch (denoted as μ in the algorithm).
    epsilon (`float`, *optional*, defaults to `0.2`):
        Epsilon value for clipping.
    delta (`float` or `None`, *optional*, defaults to `None`):
        Enables the upper clipping bound in two-sided GRPO loss when set to a float. If `None` (default), standard
        GRPO clipping is used. Recommended to be greater than `1 + ε` when enabled. This method is introduced in
        the [INTELLECT-2 tech report](https://huggingface.co/papers/2505.07291).
    epsilon_high (`float` or `None`, *optional*, defaults to `None`):
        Upper-bound epsilon value for clipping. If not specified, it defaults to the same value as the lower-bound
        specified in argument `epsilon`. Paper [DAPO](https://huggingface.co/papers/2503.14476) recommends `0.28`.
    importance_sampling_level (`str`, *optional*, defaults to `"token"`):
        Controls whether importance sampling ratios are computed at the `"token"` or `"sequence"` level. `"token"`
        keeps the raw per-token log-probability ratios (one weight per token). `"sequence"` averages the
        log-probability ratios across valid tokens to produce a single ratio per sequence. The [GSPO
        paper](https://huggingface.co/papers/2507.18071) shows that sequence-level sampling often yields more
        stable training and better alignment with sequence-level rewards.
    reward_weights (`list[float]` or `None`, *optional*, defaults to `None`):
        Weights for each reward function. Must match the number of reward functions. If `None`, all rewards are
        weighted equally with weight `1.0`.
    scale_rewards (`str` or `bool`, *optional*, defaults to `"group"`):
        Specifies the scaling strategy for rewards. Supported values are:

        - `True` or `"group"` (default): rewards are scaled by the standard deviation within each group, ensuring
          unit variance within a group.
        - `"batch"`: rewards are scaled by the standard deviation across the entire batch, as recommended in the
          [PPO Lite paper](https://huggingface.co/papers/2508.08221).
        - `False` or `"none"`: no scaling is applied. The [Dr. GRPO
          paper](https://huggingface.co/papers/2503.20783) recommends not scaling rewards, as scaling by the
          standard deviation introduces a question-level difficulty bias.
    loss_type (`str`, *optional*, defaults to `"dapo"`):
        Specifies the loss formulation to use. Supported values are:

        - `"grpo"`: Aggregates token-level losses by normalizing over sequence length. Not recommended due to
          length bias—this approach tends to prefer shorter completions with positive advantages and longer ones
          with negative advantages.
        - `"dr_grpo"`: Aggregates token-level losses by normalizing with a global constant. This method was
          introduced in the [Dr. GRPO paper](https://huggingface.co/papers/2503.20783) to eliminate length bias.
          The value of the constant corresponds to `max_completion_length`.
        - `"dapo"` (default): Aggregates token-level losses by normalizing with the number of active token in the
          global accumulated batch. This method was introduced in the [DAPO
          paper](https://huggingface.co/papers/2503.14476) to eliminate length bias.
        - `"bnpo"`: Aggregates token-level losses by normalizing with the number of active token in the local
          batch. Note that normalization is performed over the local batch only, so results may slightly vary
          depending on the local batch size, despite a constant effective batch size. When using
          `per_device_train_batch_size==1`, the loss is equivalent to the GRPO loss.
    mask_truncated_completions (`bool`, *optional*, defaults to `False`):
        When enabled, truncated completions are excluded from the loss calculation, preventing them from being
        incorrectly penalized and introducing noise during training. According to the
        [DAPO](https://huggingface.co/papers/2503.14476) paper, this is a good practice for training stability.
    sync_ref_model (`bool`, *optional*, defaults to `False`):
        Whether to synchronize the reference model with the active model every `ref_model_sync_steps` steps, using
        the `ref_model_mixup_alpha` parameter. This synchronization originates from the
        [TR-DPO](https://huggingface.co/papers/2404.09656) paper.
    ref_model_mixup_alpha (`float`, *optional*, defaults to `0.6`):
        α parameter from the [TR-DPO](https://huggingface.co/papers/2404.09656) paper, which controls the mix
        between the current policy and the previous reference policy during updates. The reference policy is
        updated according to the equation: `π_ref = α * π_θ + (1 - α) * π_ref_prev`. To use this parameter, you
        must set `sync_ref_model=True`.
    ref_model_sync_steps (`int`, *optional*, defaults to `512`):
        τ parameter from the [TR-DPO](https://huggingface.co/papers/2404.09656) paper, which determines how
        frequently the current policy is synchronized with the reference policy. To use this parameter, you must
        set `sync_ref_model=True`.
    top_entropy_quantile (`float`, *optional*, defaults to `1.0`):
        ρ parameter from [Beyond the 80/20 Rule](https://huggingface.co/papers/2506.01939). Keeps in the policy
        loss term only the top-ρ quantile of tokens by entropy of the probability distribution at each sequence
        position, improving results. Range: `[0.0-1.0]`. A value of `0.0` masks all but the highest entropy token;
        `1.0` keeps all tokens. The paper recommends a value of `0.2`. If used with
        `mask_truncated_completions=True`, only tokens from non-truncated completions are considered.
    use_liger_loss (`bool`, *optional*, defaults to `False`):
        Whether to use the Liger GRPO loss.
    vllm_importance_sampling_correction (`bool`, *optional*, defaults to `True`):
        Whether to apply Truncated Importance Sampling (TIS) between vLLM completion logprobs and recomputed
        logprobs. [Your Efficient RL Framework Secretly Brings You Off-Policy RL
        Training](https://fengyao.notion.site/off-policy-rl) highlights that using a separate generation framework
        (such as vLLM) can introduce off-policy effects due to subtle implementation differences between generation
        and training backends. TIS is proposed as a remedy for this issue.
    vllm_importance_sampling_cap (`float`, *optional*, defaults to `2.0`):
        Truncation parameter C for Truncated Importance Sampling (TIS). This sets an upper bound on the importance
        sampling ratio, improving training stability.

    > Parameters that control the logging

    log_completions (`bool`, *optional*, defaults to `False`):
        Whether to log a sample of (prompt, completion) pairs every `logging_steps` steps. If `rich` is installed,
        it prints the sample. If `wandb` logging is enabled, it logs it to `wandb`.
    num_completions_to_print (`int` or `None`, *optional*, defaults to `None`):
        Number of completions to print with `rich`. If `None`, all completions are logged.
    wandb_log_unique_prompts (`bool`, *optional*, defaults to `False`):
        Whether to log unique prompts in wandb. If `True`, only unique prompts are logged. If `False`, all prompts
        are logged.

    """
    _unsloth_accepts_adamw_flash = True
    _unsloth_accepts_muon = True
    vllm_sampling_params: Optional[Any] = field(
        default = None,
        metadata = {'help': 'vLLM SamplingParams'},
    )
    unsloth_num_chunks : Optional[int] = field(
        default = -1,
        metadata = {'help': 'Chunk size to reduce memory usage. -1 is most efficient.'},
    )
    unsloth_logit_chunk_multiplier : Optional[int] = field(
            default = None,
            metadata = {'help': 'Multiplier for chunked logit computations.'},
        )
    unsloth_grpo_mini_batch : Optional[int] = field(
        default = None,
        metadata = {'help': 'Number of splits of each GRPO batch for hidden state accumulation (each forward takes ceil(rows / splits) rows). Default None sizes it from free memory.'},
    )
    from unsloth.models._config_reuse import set_by_caller as __setattr__
    
    context_parallel_size : Optional[int] = field(
        default = 1,
        metadata = {'help': 'Ranks per context parallel group (training forwards only). 1 disables it.'},
    )
    context_parallel_backend : Optional[str] = field(
        default = 'auto',
        metadata = {'help': 'Context parallel attention backend: auto (= ulysses); preference and RL trainers support ulysses.'},
    )
    unsloth_distillation_coef : Optional[float] = field(
        default = 0.0,
        metadata = {'help': 'On-policy distillation: adds -coef * (log q - log p_teacher) per sampled token to the advantages (Tinker uses 1.0). 0 disables it.'},
    )
    unsloth_distillation_teacher : Optional[str] = field(
        default = 'base',
        metadata = {'help': "Teacher for unsloth_distillation_coef: 'base' is the LoRA student's base model with the adapter disabled. Pass any other teacher as GRPOTrainer(teacher_model = model)."},
    )
    unsloth_distillation_terminal_tokens : Optional[str] = field(
        default = None,
        metadata = {'help': "Opt-in for unsloth_distillation_coef: comma separated stop tokens (e.g. '<|im_end|>,<|endoftext|>') scored as one stop action, their summed probability, for both student and teacher. None scores every token as itself."},
    )
    unsloth_sampler_kl_coef : Optional[float] = field(
        default = 0.0,
        metadata = {'help': 'StableReinforce: adds coef * KL(sampler || policy) per sampled token (Tinker uses 0.01). 0 disables it.'},
    )
    unsloth_sampler_kl_estimator : Optional[str] = field(
        default = 'k1',
        metadata = {'help': "Estimator for unsloth_sampler_kl_coef: 'k1' (log q - log p) or 'k3' (r - 1 - log r, r = p / q)."},
    )
    # TrainingArguments.to_dict() and dataclasses.replace() keep only declared fields.
    loraplus_lr_ratio: Optional[float] = field(default = None, **_KW_ONLY)
    embedding_learning_rate: Optional[float] = field(default = None, **_KW_ONLY)
    def __init__(
        self,
        output_dir = None,
        per_device_train_batch_size = 4,
        num_train_epochs = 3.0,
        max_steps = -1,
        learning_rate = 5e-05,
        lr_scheduler_type = 'linear',
        lr_scheduler_kwargs = None,
        warmup_steps = 0.1,
        optim = 'adamw_8bit',
        optim_args = None,
        weight_decay = 0.001,
        adam_beta1 = 0.9,
        adam_beta2 = 0.999,
        adam_epsilon = 1e-08,
        optim_target_modules = None,
        gradient_accumulation_steps = 2,
        average_tokens_across_devices = True,
        max_grad_norm = 1.0,
        label_smoothing_factor = 0.0,
        bf16 = False,
        fp16 = False,
        bf16_full_eval = False,
        fp16_full_eval = False,
        tf32 = None,
        activation_checkpointing = None,
        activation_checkpointing_kwargs = None,
        gradient_checkpointing = None,
        gradient_checkpointing_kwargs = None,
        torch_compile = False,
        torch_compile_backend = None,
        torch_compile_mode = None,
        use_liger_kernel = False,
        liger_kernel_config = None,
        use_cache = False,
        neftune_noise_alpha = None,
        torch_empty_cache_steps = 250,
        auto_find_batch_size = False,
        logging_strategy = 'steps',
        logging_steps = 1,
        logging_first_step = False,
        log_on_each_node = True,
        logging_nan_inf_filter = False,
        include_num_input_tokens_seen = False,
        log_level = 'passive',
        log_level_replica = 'warning',
        disable_tqdm = None,
        report_to = 'none',
        run_name = None,
        project = 'huggingface',
        trackio_space_id = None,
        trackio_bucket_id = None,
        trackio_static_space_id = None,
        eval_strategy = 'no',
        eval_steps = None,
        eval_delay = 0,
        per_device_eval_batch_size = 4,
        prediction_loss_only = False,
        eval_on_start = False,
        eval_do_concat_batches = True,
        eval_use_gather_object = False,
        eval_accumulation_steps = 2,
        batch_eval_metrics = False,
        save_only_model = False,
        save_strategy = 'steps',
        save_steps = 500,
        save_on_each_node = False,
        save_total_limit = None,
        enable_jit_checkpoint = False,
        push_to_hub = False,
        hub_token = None,
        hub_private_repo = None,
        hub_model_id = None,
        hub_strategy = 'every_save',
        hub_always_push = False,
        hub_revision = None,
        load_best_model_at_end = False,
        metric_for_best_model = None,
        greater_is_better = None,
        ignore_data_skip = False,
        restore_callback_states_from_checkpoint = False,
        full_determinism = False,
        seed = 3407,
        data_seed = None,
        use_cpu = False,
        accelerator_config = None,
        parallelism_config = None,
        dataloader_drop_last = False,
        dataloader_num_workers = 0,
        dataloader_pin_memory = True,
        dataloader_persistent_workers = False,
        dataloader_prefetch_factor = None,
        dataloader_multiprocessing_context = None,
        dataloader_in_order = True,
        remove_unused_columns = False,
        label_names = None,
        train_sampling_strategy = 'random',
        length_column_name = 'length',
        ddp_find_unused_parameters = None,
        ddp_bucket_cap_mb = None,
        ddp_broadcast_buffers = None,
        ddp_static_graph = None,
        ddp_backend = None,
        ddp_timeout = 1800,
        fsdp = None,
        fsdp_config = None,
        deepspeed = None,
        debug = '',
        skip_memory_metrics = True,
        do_train = False,
        do_eval = False,
        do_predict = False,
        resume_from_checkpoint = None,
        local_rank = -1,
        model_init_kwargs = None,
        disable_dropout = False,
        max_prompt_length = 512,
        num_generations = 8,
        max_completion_length = 256,
        ds3_gather_for_generation = True,
        shuffle_dataset = True,
        generation_batch_size = None,
        steps_per_generation = None,
        temperature = 1.0,
        top_p = 1.0,
        top_k = None,
        min_p = None,
        generation_kwargs = None,
        repetition_penalty = 1.0,
        use_transformers_paged = False,
        cache_implementation = None,
        use_vllm = False,
        vllm_mode = 'colocate',
        vllm_model_impl = 'vllm',
        vllm_enable_sleep_mode = False,
        vllm_guided_decoding_regex = None,
        vllm_server_base_url = None,
        vllm_server_host = '0.0.0.0',
        vllm_server_port = 8000,
        vllm_server_timeout = 240.0,
        vllm_gpu_memory_utilization = 0.3,
        vllm_tensor_parallel_size = 1,
        beta = None,
        num_iterations = 1,
        epsilon = 0.2,
        delta = None,
        epsilon_high = None,
        importance_sampling_level = 'token',
        reward_weights = None,
        scale_rewards = 'group',
        loss_type = None,
        mask_truncated_completions = None,
        sync_ref_model = False,
        ref_model_mixup_alpha = 0.6,
        ref_model_sync_steps = 512,
        top_entropy_quantile = 1.0,
        use_liger_loss = False,
        vllm_importance_sampling_correction = True,
        vllm_importance_sampling_cap = 2.0,
        log_completions = False,
        num_completions_to_print = None,
        wandb_log_unique_prompts = False,
        vllm_sampling_params = None,
        unsloth_num_chunks = -1,
        unsloth_logit_chunk_multiplier = None,
        unsloth_grpo_mini_batch = None,
        context_parallel_size = 1,context_parallel_backend = 'auto',unsloth_distillation_coef = 0.0,unsloth_distillation_teacher = 'base',unsloth_distillation_terminal_tokens = None,unsloth_sampler_kl_coef = 0.0,unsloth_sampler_kl_estimator = 'k1',
        **kwargs,
    ):
        if gradient_checkpointing is None and activation_checkpointing is None:
            activation_checkpointing = True
        if generation_kwargs is None: generation_kwargs = {}
        if learning_rate < 1e-7: print(f'Unsloth: Your learning rate of `{learning_rate}` is too small and less than 1e-7! Consider increasing it, otherwise gradient updates will be close to 0!')
        if learning_rate > 1: print(f'Unsloth: Your learning rate of `{learning_rate}` is way too larger > 1! Consider decreasing it to 1e-1, otherwise gradient updates will explode!')
        _unsloth_flash_adamw = str(getattr(optim, 'value', optim)).strip().lower() == 'adamw_flash'
        if _unsloth_flash_adamw: optim = 'adamw_torch'
        _unsloth_adamw_4bit = str(getattr(optim, 'value', optim)).strip().lower() == 'adamw_4bit_unsloth'
        if _unsloth_adamw_4bit: optim = 'adamw_torch'
        _unsloth_muon_8bit = str(getattr(optim, 'value', optim)).strip().lower() == 'muon_8bit'
        _unsloth_muon = _unsloth_muon_8bit or str(getattr(optim, 'value', optim)).strip().lower() == 'muon'
        if _unsloth_muon: optim = 'adamw_torch'
        if num_train_epochs is None:
            num_train_epochs = 3.0  # Default to 3 epochs if None, max_steps will override
        if max_steps is None: max_steps = -1
        if output_dir is None and save_strategy == 'steps' and save_steps == 500:
            output_dir = 'unsloth_training_checkpoints'
            save_strategy = 'no'
        _unsloth_default_loss_type = loss_type is None
        if _unsloth_default_loss_type:
            loss_type = 'dapo'
            if beta is None:
                print("Unsloth: GRPO now defaults to TRL's loss_type = 'dapo' with beta = 0.0. Set loss_type = 'bnpo', beta = 0.001 for Unsloth's previous default.")
        if beta is None:
            beta = 0.0 if str(loss_type).lower() in ('dapo', 'dr_grpo') else 0.001
        
        if loss_type.lower() == 'dr_grpo':
            loss_type = 'dr_grpo'
        elif loss_type.lower() == 'dapo':
            loss_type = 'dapo'
        if loss_type.lower() == 'dr_grpo':
            if scale_rewards == None:
                scale_rewards = True
            elif scale_rewards == True or scale_rewards == 'group':
                print('Unsloth: The Dr GRPO paper recommends setting `scale_rewards` to False! Will override. Set it to `None` to keep scaling.')
                scale_rewards = False
        elif loss_type.lower() == 'dapo' and not _unsloth_default_loss_type:
            if mask_truncated_completions is None:
                print('Unsloth: The DAPO paper recommends `mask_truncated_completions = True` - we will set it.')
                mask_truncated_completions = True
            if epsilon_high is None:
                print('Unsloth: The DAPO paper recommends `epsilon_high = 0.28` - we will set it.')
                epsilon_high = 0.28
            if beta != 0.0:
                print(f'[WARNING] Unsloth: The DAPO paper recommends setting `beta = 0.0` to remove the KL term - You have set it to {beta}.')
        elif loss_type.lower() == 'cispo':
            loss_type = 'cispo'
            if epsilon_high is None:
                print('Unsloth: CISPO caps the importance sampling weight at `epsilon_high`; the ScaleRL paper recommends `epsilon_high = 5.0` - we will set it.')
                epsilon_high = 5.0
            elif epsilon_high < 1.0:
                print(f'[WARNING] Unsloth: CISPO caps the importance sampling weight at `epsilon_high` itself, not 1 + epsilon_high, so {epsilon_high} caps every weight below 1. The ScaleRL paper uses 4 to 8.')
        if mask_truncated_completions is None:
            mask_truncated_completions = False
        
        if steps_per_generation is None and generation_batch_size is None:
            ga = gradient_accumulation_steps
            world_size = int(os.environ.get('WORLD_SIZE', '1'))
            if (ga * world_size * per_device_train_batch_size) % num_generations != 0:
                print('Unsloth: We now expect `per_device_train_batch_size` * `gradient_accumulation_steps` * `world_size` to be a multiple of `num_generations`.\nWe will change the batch size of ' + str(per_device_train_batch_size) + ' to the `num_generations` of ' + str(num_generations))
                per_device_train_batch_size = num_generations
        
        _unsloth_eval_group = num_generations
        if (per_device_eval_batch_size * int(os.environ.get('WORLD_SIZE', '1'))) % _unsloth_eval_group != 0:
            _unsloth_eval_batch = -(-per_device_eval_batch_size // _unsloth_eval_group) * _unsloth_eval_group
            if str(getattr(eval_strategy, 'value', eval_strategy)) != 'no':
                print(f'Unsloth: Evaluation compares all {_unsloth_eval_group} answers of a prompt, so `per_device_eval_batch_size` changes from {per_device_eval_batch_size} to {_unsloth_eval_batch}.')
            per_device_eval_batch_size = _unsloth_eval_batch
        
        if eval_steps is not None and eval_strategy != 'steps':
            print(f'Unsloth: `eval_steps = {eval_steps}` is ignored because `eval_strategy` is {getattr(eval_strategy, "value", eval_strategy)!r}. Set `eval_strategy = "steps"` to evaluate every `eval_steps` steps.')
        
        if temperature <= 0:
            raise ValueError('Unsloth: Please set a positive non-zero temperature since your results will be wrong.')
        elif temperature >= 10:
            raise ValueError('Unsloth: Please set a positive non-zero temperature less than 10, since sampling will be quite erratic.')
        
        if use_vllm and (top_k is None or top_k == 0): top_k = -1
        
        # LoRA+ / embedding learning rates (UnslothTrainingArguments' options) on every TRL config: popped here,
        # since TRL's own __init__ would refuse them, then set below for the trainer's create_optimizer.
        _unsloth_lr_groups = {_k: kwargs.pop(_k, None) for _k in ("loraplus_lr_ratio", "embedding_learning_rate")}
        if _unsloth_lr_groups["loraplus_lr_ratio"] is not None and not _unsloth_lr_groups["loraplus_lr_ratio"] > 0:
            raise ValueError(
                f"Unsloth: loraplus_lr_ratio must be a positive number, got {_unsloth_lr_groups['loraplus_lr_ratio']!r}."
            )
        # One dict so the filter sees the mirrored parameters AND `**kwargs`:
        # filtering kwargs alone would double-bind any argument TRL renamed,
        # since the new name is itself a mirrored parameter.
        _unsloth_config_arguments = dict(
            output_dir = output_dir,
            per_device_train_batch_size = per_device_train_batch_size,
            num_train_epochs = num_train_epochs,
            max_steps = max_steps,
            learning_rate = learning_rate,
            lr_scheduler_type = lr_scheduler_type,
            lr_scheduler_kwargs = lr_scheduler_kwargs,
            warmup_steps = warmup_steps,
            optim = optim,
            optim_args = optim_args,
            weight_decay = weight_decay,
            adam_beta1 = adam_beta1,
            adam_beta2 = adam_beta2,
            adam_epsilon = adam_epsilon,
            optim_target_modules = optim_target_modules,
            gradient_accumulation_steps = gradient_accumulation_steps,
            average_tokens_across_devices = average_tokens_across_devices,
            max_grad_norm = max_grad_norm,
            label_smoothing_factor = label_smoothing_factor,
            bf16 = bf16,
            fp16 = fp16,
            bf16_full_eval = bf16_full_eval,
            fp16_full_eval = fp16_full_eval,
            tf32 = tf32,
            activation_checkpointing = activation_checkpointing,
            activation_checkpointing_kwargs = activation_checkpointing_kwargs,
            gradient_checkpointing = gradient_checkpointing,
            gradient_checkpointing_kwargs = gradient_checkpointing_kwargs,
            torch_compile = torch_compile,
            torch_compile_backend = torch_compile_backend,
            torch_compile_mode = torch_compile_mode,
            use_liger_kernel = use_liger_kernel,
            liger_kernel_config = liger_kernel_config,
            use_cache = use_cache,
            neftune_noise_alpha = neftune_noise_alpha,
            torch_empty_cache_steps = torch_empty_cache_steps,
            auto_find_batch_size = auto_find_batch_size,
            logging_strategy = logging_strategy,
            logging_steps = logging_steps,
            logging_first_step = logging_first_step,
            log_on_each_node = log_on_each_node,
            logging_nan_inf_filter = logging_nan_inf_filter,
            include_num_input_tokens_seen = include_num_input_tokens_seen,
            log_level = log_level,
            log_level_replica = log_level_replica,
            disable_tqdm = disable_tqdm,
            report_to = report_to,
            run_name = run_name,
            project = project,
            trackio_space_id = trackio_space_id,
            trackio_bucket_id = trackio_bucket_id,
            trackio_static_space_id = trackio_static_space_id,
            eval_strategy = eval_strategy,
            eval_steps = eval_steps,
            eval_delay = eval_delay,
            per_device_eval_batch_size = per_device_eval_batch_size,
            prediction_loss_only = prediction_loss_only,
            eval_on_start = eval_on_start,
            eval_do_concat_batches = eval_do_concat_batches,
            eval_use_gather_object = eval_use_gather_object,
            eval_accumulation_steps = eval_accumulation_steps,
            batch_eval_metrics = batch_eval_metrics,
            save_only_model = save_only_model,
            save_strategy = save_strategy,
            save_steps = save_steps,
            save_on_each_node = save_on_each_node,
            save_total_limit = save_total_limit,
            enable_jit_checkpoint = enable_jit_checkpoint,
            push_to_hub = push_to_hub,
            hub_token = hub_token,
            hub_private_repo = hub_private_repo,
            hub_model_id = hub_model_id,
            hub_strategy = hub_strategy,
            hub_always_push = hub_always_push,
            hub_revision = hub_revision,
            load_best_model_at_end = load_best_model_at_end,
            metric_for_best_model = metric_for_best_model,
            greater_is_better = greater_is_better,
            ignore_data_skip = ignore_data_skip,
            restore_callback_states_from_checkpoint = restore_callback_states_from_checkpoint,
            full_determinism = full_determinism,
            seed = seed,
            data_seed = data_seed,
            use_cpu = use_cpu,
            accelerator_config = accelerator_config,
            parallelism_config = parallelism_config,
            dataloader_drop_last = dataloader_drop_last,
            dataloader_num_workers = dataloader_num_workers,
            dataloader_pin_memory = dataloader_pin_memory,
            dataloader_persistent_workers = dataloader_persistent_workers,
            dataloader_prefetch_factor = dataloader_prefetch_factor,
            dataloader_multiprocessing_context = dataloader_multiprocessing_context,
            dataloader_in_order = dataloader_in_order,
            remove_unused_columns = remove_unused_columns,
            label_names = label_names,
            train_sampling_strategy = train_sampling_strategy,
            length_column_name = length_column_name,
            ddp_find_unused_parameters = ddp_find_unused_parameters,
            ddp_bucket_cap_mb = ddp_bucket_cap_mb,
            ddp_broadcast_buffers = ddp_broadcast_buffers,
            ddp_static_graph = ddp_static_graph,
            ddp_backend = ddp_backend,
            ddp_timeout = ddp_timeout,
            fsdp = fsdp,
            fsdp_config = fsdp_config,
            deepspeed = deepspeed,
            debug = debug,
            skip_memory_metrics = skip_memory_metrics,
            do_train = do_train,
            do_eval = do_eval,
            do_predict = do_predict,
            resume_from_checkpoint = resume_from_checkpoint,
            local_rank = local_rank,
            model_init_kwargs = model_init_kwargs,
            disable_dropout = disable_dropout,
            max_prompt_length = max_prompt_length,
            num_generations = num_generations,
            max_completion_length = max_completion_length,
            ds3_gather_for_generation = ds3_gather_for_generation,
            shuffle_dataset = shuffle_dataset,
            generation_batch_size = generation_batch_size,
            steps_per_generation = steps_per_generation,
            temperature = temperature,
            top_p = top_p,
            top_k = top_k,
            min_p = min_p,
            generation_kwargs = generation_kwargs,
            repetition_penalty = repetition_penalty,
            use_transformers_paged = use_transformers_paged,
            cache_implementation = cache_implementation,
            use_vllm = use_vllm,
            vllm_mode = vllm_mode,
            vllm_model_impl = vllm_model_impl,
            vllm_enable_sleep_mode = vllm_enable_sleep_mode,
            vllm_guided_decoding_regex = vllm_guided_decoding_regex,
            vllm_server_base_url = vllm_server_base_url,
            vllm_server_host = vllm_server_host,
            vllm_server_port = vllm_server_port,
            vllm_server_timeout = vllm_server_timeout,
            vllm_gpu_memory_utilization = vllm_gpu_memory_utilization,
            vllm_tensor_parallel_size = vllm_tensor_parallel_size,
            beta = beta,
            num_iterations = num_iterations,
            epsilon = epsilon,
            delta = delta,
            epsilon_high = epsilon_high,
            importance_sampling_level = importance_sampling_level,
            reward_weights = reward_weights,
            scale_rewards = scale_rewards,
            loss_type = loss_type,
            mask_truncated_completions = mask_truncated_completions,
            sync_ref_model = sync_ref_model,
            ref_model_mixup_alpha = ref_model_mixup_alpha,
            ref_model_sync_steps = ref_model_sync_steps,
            top_entropy_quantile = top_entropy_quantile,
            use_liger_loss = use_liger_loss,
            vllm_importance_sampling_correction = vllm_importance_sampling_correction,
            vllm_importance_sampling_cap = vllm_importance_sampling_cap,
            log_completions = log_completions,
            num_completions_to_print = num_completions_to_print,
            wandb_log_unique_prompts = wandb_log_unique_prompts,**kwargs)
        _tp_batch = None
        if (
            "GRPOConfig" in ("GRPOConfig", "RLOOConfig")
            and _unsloth_config_arguments.get("generation_batch_size") is not None
            and _unsloth_config_arguments.get("steps_per_generation") is None
            and not _unsloth_config_arguments.get("use_vllm")
            and os.environ.get("UNSLOTH_TP_SIZE", "1") != "1"
        ):
            from unsloth.models.tp_native import _tp_explicit_generation_batch
            _tp_batch = _tp_explicit_generation_batch(_unsloth_config_arguments)
        super().__init__(**_unsloth_filter_config_init_kwargs(GRPOConfig, _unsloth_config_arguments, mirrored_from = __class__))
        if _tp_batch is not None:
            self.generation_batch_size = _tp_batch
        self.vllm_sampling_params = vllm_sampling_params
        self.unsloth_num_chunks = unsloth_num_chunks
        if unsloth_grpo_mini_batch is not None:
            if 1 <= unsloth_grpo_mini_batch <= self.generation_batch_size:
                self.unsloth_grpo_mini_batch = unsloth_grpo_mini_batch
            else:
                raise ValueError(
                    f"Unsloth GRPO mini batch (the number of splits per batch) needs to be at least 1 and at most the effective generation batch size, "
                    f"which is self.per_device_train_batch_size * gradient_accumulation_steps."
                )
        self.unsloth_logit_chunk_multiplier = unsloth_logit_chunk_multiplier
        for _k, _v in _unsloth_lr_groups.items():
            # UnslothTrainingArguments sets its own before this runs: keep it unless a value came in here.
            if _v is not None or not hasattr(self, _k):
                setattr(self, _k, _v)
        
        self.context_parallel_size = context_parallel_size
        self.context_parallel_backend = context_parallel_backend
        self.unsloth_distillation_coef = unsloth_distillation_coef
        self.unsloth_distillation_teacher = unsloth_distillation_teacher
        self.unsloth_distillation_terminal_tokens = unsloth_distillation_terminal_tokens
        self.unsloth_sampler_kl_coef = unsloth_sampler_kl_coef
        self.unsloth_sampler_kl_estimator = unsloth_sampler_kl_estimator
        # Unsloth: keep the reentrant checkpoint path
        if getattr(self, 'gradient_checkpointing', False):
            _gc_kwargs = getattr(self, 'gradient_checkpointing_kwargs', None) or {}
            if _gc_kwargs.get('context_fn') is None and not _gc_kwargs.get('debug', False):
                # Remember a pin the user did not ask for: the MoE router aux loss needs it undone.
                self._unsloth_pinned_reentrant = _gc_kwargs.get('use_reentrant') is not True
                _gc_kwargs['use_reentrant'] = True
                self.gradient_checkpointing_kwargs = _gc_kwargs
                if hasattr(self, 'activation_checkpointing_kwargs'):
                    self.activation_checkpointing_kwargs = _gc_kwargs
        from unsloth.optimizers.flash_adamw import is_flash_adamw_marked, mark_flash_adamw, unmark_flash_adamw
        if _unsloth_flash_adamw or is_flash_adamw_marked(self):
            mark_flash_adamw(self)
        else:
            unmark_flash_adamw(self)
        from unsloth.optimizers.adamw_4bit import is_adamw_4bit_marked, mark_adamw_4bit, unmark_adamw_4bit
        if _unsloth_adamw_4bit or is_adamw_4bit_marked(self):
            mark_adamw_4bit(self)
        else:
            unmark_adamw_4bit(self)
        from unsloth.optimizers.muon import is_muon_marked, mark_muon, unmark_muon
        if _unsloth_muon or is_muon_marked(self):
            mark_muon(self, eight_bit = _unsloth_muon_8bit)
        else:
            unmark_muon(self)

pass

from unsloth.models.rl_replacements import rollout_stop_ids as _unsloth_rollout_stop_ids
class _UnslothGRPOTrainer(Trainer):
    """
    Trainer for the Group Relative Policy Optimization (GRPO) method. This algorithm was initially proposed in the
    paper [DeepSeekMath: Pushing the Limits of Mathematical Reasoning in Open Language
    Models](https://huggingface.co/papers/2402.03300).

    Example:

    ```python
    from datasets import load_dataset
    from trl import GRPOTrainer

    dataset = load_dataset("trl-lib/tldr", split="train")
    def reward_func(completions, **kwargs):
        # Dummy reward function that rewards completions with more unique letters.
        return [float(len(set(completion))) for completion in completions]
    trainer = GRPOTrainer(
        model="Qwen/Qwen2-0.5B-Instruct",
        reward_funcs=reward_func,
        train_dataset=dataset,
    )

    trainer.train()
    ```

    Args:
        model (`Union[str, PreTrainedModel]`):
            Model to be trained. Can be either:

            - A string, being the *model id* of a pretrained model hosted inside a model repo on huggingface.co, or a
              path to a *directory* containing model weights saved using
              [`~transformers.PreTrainedModel.save_pretrained`], e.g., `'./my_model_directory/'`. The model is loaded
              using [`~transformers.AutoModelForCausalLM.from_pretrained`] with the keyword arguments in
              `args.model_init_kwargs`.
            - A [`~transformers.PreTrainedModel`] object. Only causal language models are supported.
        reward_funcs (`Union[RewardFunc, list[RewardFunc]]`):
            Reward functions to be used for computing the rewards. To compute the rewards, we call all the reward
            functions with the prompts and completions and sum the rewards. Can be either:

            - A single reward function, such as:
                - A string: The *model ID* of a pretrained model hosted inside a model repo on huggingface.co, or a
                path to a *directory* containing model weights saved using
                [`~transformers.PreTrainedModel.save_pretrained`], e.g., `'./my_model_directory/'`. The model is loaded
                using [`~transformers.AutoModelForSequenceClassification.from_pretrained`] with `num_labels=1` and the
                keyword arguments in `args.model_init_kwargs`.
                - A [`~transformers.PreTrainedModel`] object: Only sequence classification models are supported.
                - A custom reward function: The function is provided with the prompts and the generated completions,
                  plus any additional columns in the dataset. It should return a list of rewards. Custom reward
                  functions can also return `None` when the reward is not applicable to those samples. This is useful
                  for multi-task training where different reward functions apply to different types of samples. When a
                  reward function returns `None` for a sample, that reward function is excluded from the reward
                  calculation for that sample. For more details, see [Using a custom reward
                  function](#using-a-custom-reward-function).

                  The trainer's state is also passed to the reward function. The trainer's state is an instance of
                  [`~transformers.TrainerState`] and can be accessed by accessing the `trainer_state` argument to the
                  reward function's signature.
            - A list of reward functions, where each item can independently be any of the above types. Mixing different
            types within the list (e.g., a string model ID and a custom reward function) is allowed.
        args ([`GRPOConfig`], *optional*, defaults to `None`):
            Configuration for this trainer. If `None`, a default configuration is used.
        train_dataset ([`~datasets.Dataset`] or [`~datasets.IterableDataset`]):
            Dataset to use for training. It must include a column `"prompt"`. Any additional columns in the dataset is
            ignored. The format of the samples can be either:

            - [Standard](dataset_formats#standard): Each sample contains plain text.
            - [Conversational](dataset_formats#conversational): Each sample contains structured messages (e.g., role
              and content).
        eval_dataset ([`~datasets.Dataset`], [`~datasets.IterableDataset`] or `dict[str, Union[Dataset, IterableDataset]]`):
            Dataset to use for evaluation. It must meet the same requirements as `train_dataset`.
        processing_class ([`~transformers.PreTrainedTokenizerBase`], [`~transformers.ProcessorMixin`] or `None`, *optional*, defaults to `None`):
            Processing class used to process the data. The padding side must be set to "left". If `None`, the
            processing class is loaded from the model's name with [`~transformers.AutoProcessor.from_pretrained`]. A
            padding token, `tokenizer.pad_token`, must be set. If the processing class has not set a padding token,
            `tokenizer.eos_token` will be used as the default.
        reward_processing_classes (`Union[PreTrainedTokenizerBase, list[PreTrainedTokenizerBase]]`, *optional*, defaults to `None`):
            Processing classes corresponding to the reward functions specified in `reward_funcs`. Can be either:

            - A single processing class: Used when `reward_funcs` contains only one reward function.
            - A list of processing classes: Must match the order and length of the reward functions in `reward_funcs`.
            If set to `None`, or if an element of the list corresponding to a [`~transformers.PreTrainedModel`] is
            `None`, the tokenizer for the model is automatically loaded using
            [`~transformers.AutoTokenizer.from_pretrained`]. For elements in `reward_funcs` that are custom reward
            functions (not [`~transformers.PreTrainedModel`]), the corresponding entries in `reward_processing_classes`
            are ignored.
        callbacks (list of [`~transformers.TrainerCallback`], *optional*, defaults to `None`):
            List of callbacks to customize the training loop. Will add those to the list of default callbacks detailed
            in [here](https://huggingface.co/docs/transformers/main_classes/callback).

            If you want to remove one of the default callbacks used, use the [`~transformers.Trainer.remove_callback`]
            method.
        optimizers (`tuple[torch.optim.Optimizer, torch.optim.lr_scheduler.LambdaLR]`, *optional*, defaults to `(None, None)`):
            A tuple containing the optimizer and the scheduler to use. Will default to an instance of [`AdamW`] on your
            model and a scheduler given by [`get_linear_schedule_with_warmup`] controlled by `args`.
        peft_config ([`~peft.PeftConfig`], *optional*, defaults to `None`):
            PEFT configuration used to wrap the model. If `None`, the model is not wrapped.
    """

    _tag_names = ["trl", "grpo"]

    def __init__(
        self,
        model: Union[str, PreTrainedModel],
        reward_funcs: Union[RewardFunc, list[RewardFunc]],
        args: Optional[GRPOConfig] = None,
        train_dataset: Optional[Union[Dataset, IterableDataset]] = None,
        eval_dataset: Optional[Union[Dataset, IterableDataset, dict[str, Union[Dataset, IterableDataset]]]] = None,
        processing_class: Optional[Union[PreTrainedTokenizerBase, ProcessorMixin]] = None,
        reward_processing_classes: Optional[Union[PreTrainedTokenizerBase, list[PreTrainedTokenizerBase]]] = None,
        callbacks: Optional[list[TrainerCallback]] = None,
        optimizers: tuple[Optional[torch.optim.Optimizer], Optional[torch.optim.lr_scheduler.LambdaLR]] = (None, None),
        peft_config: Optional["PeftConfig"] = None,
    ):

        _unsloth_dpo_model_is_instance = not isinstance(model, str)
        if hasattr(model, 'vllm_engine') and hasattr(args, 'use_vllm'):
            _unsloth_fsdp_cfg = getattr(args, 'fsdp_config', None)
            if getattr(args, 'fsdp', None) and isinstance(_unsloth_fsdp_cfg, dict) and str(_unsloth_fsdp_cfg.get('version', _unsloth_fsdp_cfg.get('fsdp_version', 2))) == '2':
                raise NotImplementedError('Unsloth: `fast_inference = True` (vLLM) is not supported with FSDP2.\nLoad the model with `fast_inference = False` to train with FSDP2, or launch without FSDP2 to use vLLM.')
            if (getattr(args, 'use_vllm', False) == False):
                args.use_vllm = True
            if getattr(args, 'top_k', -1) is None or getattr(args, 'top_k', -1) == 0:
                args.top_k = -1
            args.vllm_mode='colocate'
            _unsloth_esm = getattr(getattr(getattr(getattr(model.vllm_engine, 'llm_engine', None), 'vllm_config', None), 'model_config', None), 'enable_sleep_mode', None)
            if (_unsloth_esm if _unsloth_esm is not None else os.environ.get('UNSLOTH_VLLM_STANDBY', '0') != '0'):
                args.vllm_enable_sleep_mode=True
        from unsloth.models.rl import _refuse_unused_peft_config
        _refuse_unused_peft_config(model, peft_config, 'GRPOTrainer')
        # Args
        if args is None:
            model_name = model if isinstance(model, str) else model.config._name_or_path
            model_name = model_name.split("/")[-1]
            args = GRPOConfig(f"{model_name}-GRPO")

        # Models
        # Trained model
        model_init_kwargs = args.model_init_kwargs or {}
        if isinstance(model, str):
            model_id = model
            dtype = model_init_kwargs.get("dtype")
            if isinstance(dtype, torch.dtype) or dtype == "auto" or dtype is None:
                pass  # dtype is already a torch.dtype or "auto" or None
            elif isinstance(dtype, str):  # it's a str, but not "auto"
                dtype = getattr(torch, dtype)
                model_init_kwargs["dtype"] = dtype
            else:
                raise ValueError(
                    "Invalid `dtype` passed to `GRPOConfig`. Expected either 'auto' or a string representing "
                    f"a `torch.dtype` (e.g., 'float32'), but got {dtype}."
                )
            # Disable caching if gradient checkpointing is enabled [not supported]
            config = AutoConfig.from_pretrained(model_id)
            architecture = getattr(transformers, config.architectures[0])
            model = architecture.from_pretrained(model_id, **model_init_kwargs)
        else:
            model_id = model.config._name_or_path
            if args.model_init_kwargs is not None:
                logger.warning(
                    "You passed `model_init_kwargs` to the `GRPOConfig`, but your model is already instantiated. "
                    "The `model_init_kwargs` will be ignored."
                )

        # Some models [SmolVLM/Idefics3] don't support `logits_to_keep` argument and error out if we pass it
        # Inspect the forward method before we wrap the model with PEFT
        self.model_kwarg_keys = (
            inspect.signature(model.forward).parameters.keys()
            if not hasattr(model, "get_base_model")
            else inspect.signature(model.get_base_model().forward).parameters.keys()
        )

        if False:
            pass

        # Processing class
        if processing_class is None:
            processing_class = AutoProcessor.from_pretrained(model.config._name_or_path)

        # Handle pad token for processors or tokenizers
        if isinstance(processing_class, ProcessorMixin):
            tokenizer = processing_class.tokenizer
        elif isinstance(processing_class, PreTrainedTokenizerBase):
            tokenizer = processing_class
        else:
            raise TypeError("The `processing_class` must be either a `PreTrainedTokenizerBase` or a `ProcessorMixin`")

        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token

        self.pad_token = tokenizer.pad_token
        self.pad_token_id = tokenizer.pad_token_id
        self.eos_token_id = tokenizer.eos_token_id
        self.image_token = getattr(processing_class, "image_token", None)
        self.image_token_id = getattr(processing_class, "image_token_id", None)
        self.vision_start_token_id = getattr(model.config, "vision_start_token_id", None)
        self.vision_end_token_id = getattr(model.config, "vision_end_token_id", None)

        # Reward functions
        if not isinstance(reward_funcs, list):
            reward_funcs = [reward_funcs]
        self.reward_func_names = []
        for i, reward_func in enumerate(reward_funcs):
            if isinstance(reward_func, str):
                reward_funcs[i] = AutoModelForSequenceClassification.from_pretrained(
                    reward_func, num_labels=1, **model_init_kwargs
                )
            if isinstance(reward_funcs[i], nn.Module):  # Use Module over PretrainedModel for compat w/ compiled models
                self.reward_func_names.append(reward_funcs[i].config._name_or_path.split("/")[-1])
            else:
                self.reward_func_names.append(reward_funcs[i].__name__)
        self.reward_funcs = reward_funcs

        # Reward weights
        if args.reward_weights is not None:
            if len(args.reward_weights) != len(reward_funcs):
                raise ValueError(
                    f"Number of reward weights ({len(args.reward_weights)}) must match number of reward "
                    f"functions ({len(reward_funcs)})"
                )
            self.reward_weights = torch.tensor(args.reward_weights, dtype=torch.float32)
        else:
            self.reward_weights = torch.ones(len(reward_funcs), dtype=torch.float32)

        # Reward processing class
        if reward_processing_classes is None:
            reward_processing_classes = [None] * len(reward_funcs)
        elif not isinstance(reward_processing_classes, list):
            reward_processing_classes = [reward_processing_classes]
        if len(reward_processing_classes) != len(reward_funcs):
            raise ValueError(
                f"The number of reward processing classes ({len(reward_processing_classes)}) must match the number of "
                f"reward functions ({len(reward_funcs)})."
            )

        for i, (reward_processing_class, reward_func) in enumerate(zip(reward_processing_classes, reward_funcs)):
            if isinstance(reward_func, PreTrainedModel):
                if reward_processing_class is None:
                    reward_processing_class = AutoTokenizer.from_pretrained(reward_func.config._name_or_path)
                if reward_processing_class.pad_token_id is None:
                    reward_processing_class.pad_token = reward_processing_class.eos_token
                # The reward model computes the reward for the latest non-padded token in the input sequence.
                # So it's important to set the pad token ID to the padding token ID of the processing class.
                reward_func.config.pad_token_id = reward_processing_class.pad_token_id
                reward_processing_classes[i] = reward_processing_class

        self.reward_processing_classes = reward_processing_classes

        # Training arguments
        self.max_prompt_length = args.max_prompt_length
        self.max_completion_length = args.max_completion_length  # = |o_i| in the GRPO paper
        self.num_generations = args.num_generations  # = G in the GRPO paper
        self.temperature = args.temperature
        self.top_p = args.top_p
        self.top_k = args.top_k
        self.min_p = args.min_p
        self.repetition_penalty = args.repetition_penalty
        from unsloth.models.rl_replacements import _unsloth_paged_generation_supported
        self.use_transformers_paged = _unsloth_paged_generation_supported(model, args.use_transformers_paged)
        self.use_vllm = args.use_vllm
        self.vllm_mode = args.vllm_mode
        self.vllm_gpu_memory_utilization = args.vllm_gpu_memory_utilization  # only applies to colocation mode
        self.vllm_tensor_parallel_size = args.vllm_tensor_parallel_size  # only applies to colocation mode
        self.vllm_importance_sampling_correction = args.vllm_importance_sampling_correction
        self.vllm_importance_sampling_cap = args.vllm_importance_sampling_cap
        self.use_liger_loss = args.use_liger_loss
        self.loss_type = args.loss_type
        self.scale_rewards = args.scale_rewards
        self.importance_sampling_level = args.importance_sampling_level
        self.mask_truncated_completions = args.mask_truncated_completions
        self.top_entropy_quantile = args.top_entropy_quantile
        if self.use_liger_loss and self.top_entropy_quantile < 1.0:
            raise NotImplementedError(
                "Liger Kernels don't currently support masking token positions based on entropy."
            )
        if self.use_liger_loss and not self.importance_sampling_level == "token":
            raise NotImplementedError(
                "Liger Kernels currently only support token-level importance sampling. Please set"
                "`importance_sampling_level` to 'token'."
            )

        # Datasets
        self.shuffle_dataset = args.shuffle_dataset

        if (
            isinstance(train_dataset, IterableDataset)
            or isinstance(eval_dataset, IterableDataset)
            or (
                isinstance(eval_dataset, dict) and any(isinstance(ds, IterableDataset) for ds in eval_dataset.values())
            )
        ):
            # See https://github.com/huggingface/trl/issues/3213
            raise NotImplementedError(
                "Iterable datasets are not yet supported in GRPOTrainer. Please use a standard dataset instead."
            )

        # Multi-step
        self.num_iterations = args.num_iterations  # = 𝜇 in the GRPO paper
        self.epsilon_low = args.epsilon
        self.epsilon_high = args.epsilon_high if args.epsilon_high is not None else args.epsilon
        # Tracks the number of iterations [forward + backward passes], including those within a grad accum cycle
        self._step = 0
        # Buffer the batch to reuse generated outputs across multiple updates. For more details, see
        # `_get_train_sampler` and `_prepare_inputs`.
        self._buffered_inputs = None

        # The trainer estimates the number of FLOPs [floating-point operations] using the number of elements in the
        # input tensor associated with the key "input_ids". However, in GRPO, the sampled data does not include the
        # "input_ids" key. Instead, the available keys is "prompt". As a result, the trainer issues the warning:
        # "Could not estimate the number of tokens of the input, floating-point operations will not be computed." To
        # suppress this warning, we set the "estimate_tokens" key in the model's "warnings_issued" dictionary to True.
        # This acts as a flag to indicate that the warning has already been issued.
        model.warnings_issued["estimate_tokens"] = True

        super().__init__(
            model=model,
            args=args,
            data_collator=identity,  # No data collation is needed in GRPO
            train_dataset=train_dataset,
            eval_dataset=eval_dataset,
            processing_class=processing_class,
            callbacks=callbacks,
            optimizers=optimizers,
            # In Trainer, `training_step` scales the loss by `gradient_accumulation_steps` only if `compute_loss_func`
            # is None. For DAPO, loss scaling instead depends on the total number of completions tokens across the
            # global accumulated batch. To control scaling ourselves, we must disable Trainer’s built-in scaling. The
            # simplest [though a bit hacky] way is to set `compute_loss_func` to any non-None value, which bypasses
            # that behavior without rewriting `training_step`.
            compute_loss_func="non-None value to disable scaling",
        )

        # Reference model
        self.beta = args.beta
        if self.beta == 0.0:
            # If beta is 0.0, the reference model is not needed
            self.ref_model = None
        elif is_peft_model(model):
            # If PEFT is used, the reference model is not needed since the adapter can be disabled
            # to revert to the initial model.
            self.ref_model = None
        else:
            # For deepspeed, fsdp or non-distributed models, create a reference model from scratch
            config = AutoConfig.from_pretrained(model_id)
            architecture = getattr(transformers, config.architectures[0])
            self.ref_model = architecture.from_pretrained(model_id, **model_init_kwargs)
            from transformers.integrations.deepspeed import is_deepspeed_zero3_enabled
            if _unsloth_dpo_model_is_instance and not is_deepspeed_zero3_enabled():
                _unsloth_sync_reference_rope(self.model, self.ref_model)
                _unsloth_policy_sd = torch.nn.Module.state_dict(self.model)
                _unsloth_resize_reference_vocab(self.model, self.ref_model, _unsloth_policy_sd, torch.nn.Module.state_dict(self.ref_model))
                if _unsloth_dpo_reference_loadable(_unsloth_policy_sd, torch.nn.Module.state_dict(self.ref_model), self.model):
                    _unsloth_dpo_copy_policy_into_reference(self.ref_model, _unsloth_policy_sd, self.model)
                else:
                    import warnings as _unsloth_warnings
                    _unsloth_warnings.warn(
                        "Unsloth: the in-memory policy's parameters do not match its checkpoint (resized, untied or "
                        "sharded), so the reference uses the checkpoint weights."
                    )
                del _unsloth_policy_sd

        # Disable dropout in the models
        if args.disable_dropout:
            disable_dropout_in_model(model)
            if self.ref_model is not None:
                disable_dropout_in_model(self.ref_model)

        # Liger loss
        if self.use_liger_loss:
            if not is_liger_kernel_available():
                raise ImportError(
                    "Liger is required to use `liger_loss` as the GRPO loss. Run `pip install liger-kernel`."
                )
            # redirect the model.module forward to the model forward to ensure pre-forward hooks are called
            self._forward_redirection = _ForwardRedirection()

            self.liger_grpo_loss = LigerFusedLinearGRPOLoss(
                beta=self.beta,
                epsilon_low=self.epsilon_low,
                epsilon_high=self.epsilon_high,
                temperature=self.temperature,
                use_ref_model=self.beta != 0.0,
                loss_type=self.loss_type,
                max_completion_length=self.max_completion_length,
            )

        # Initialize the metrics
        self._metrics = {"train": defaultdict(list), "eval": defaultdict(list)}
        self._total_train_tokens = 0
        self.log_completions = args.log_completions
        self.wandb_log_unique_prompts = args.wandb_log_unique_prompts
        self.num_completions_to_print = args.num_completions_to_print
        # Keep logs sized to the generation batch to record only outputs from the latest model update.
        self._logs = {
            "image": deque(maxlen=args.generation_batch_size),
            "prompt": deque(maxlen=args.generation_batch_size),
            "completion": deque(maxlen=args.generation_batch_size),
            "rewards": defaultdict(lambda: deque(maxlen=args.generation_batch_size)),
            "advantages": deque(maxlen=args.generation_batch_size),
        }

        # Ensure each process receives a unique seed to prevent duplicate completions when generating with
        # transformers if num_generations exceeds per_device_train_batch_size. We could skip it if we use vLLM, but
        # it's safer to set it in all cases.
        set_seed(args.seed, device_specific=True)

        if self.use_vllm:
            if not is_vllm_available():
                raise ImportError(
                    "vLLM is not available and `use_vllm` is set to True. Please install vLLM with "
                    "`pip install vllm` to use it."
                )

            if self.vllm_mode == "server":
                if self.accelerator.is_main_process:
                    if args.vllm_server_base_url is not None:
                        base_url = args.vllm_server_base_url
                    else:
                        base_url = f"http://{args.vllm_server_host}:{args.vllm_server_port}"
                    self.vllm_client = VLLMClient(base_url=base_url, connection_timeout=args.vllm_server_timeout)
                    self.vllm_client.init_communicator(device=torch.cuda.current_device())

            elif self.vllm_mode == "colocate":
                if not self.accelerator.num_processes % self.vllm_tensor_parallel_size == 0:
                    raise ValueError(
                        f"vllm_tensor_parallel_size ({self.vllm_tensor_parallel_size}) must divide world size "
                        f"({self.accelerator.num_processes}) evenly."
                    )

                if self.vllm_tensor_parallel_size > 1:
                    self.tp_group, _ = torch.distributed.new_subgroups_by_enumeration(
                        [
                            list(range(i * self.vllm_tensor_parallel_size, (i + 1) * self.vllm_tensor_parallel_size))
                            for i in range(self.accelerator.num_processes // self.vllm_tensor_parallel_size)
                        ]
                    )
                os.environ["RANK"] = str(self.accelerator.process_index)
                os.environ["LOCAL_RANK"] = str(self.accelerator.local_process_index)
                os.environ["WORLD_SIZE"] = str(self.accelerator.num_processes)
                os.environ["MASTER_ADDR"] = os.environ.get("MASTER_ADDR", "localhost")
                os.environ["MASTER_PORT"] = os.environ.get("MASTER_PORT", "12345")

                if self.max_prompt_length is not None and self.max_completion_length is not None:
                    max_model_len = self.max_prompt_length + self.max_completion_length
                else:
                    max_model_len = None
                if getattr(getattr(model, 'vllm_engine', None), 'shared_weights', False):
                    self.llm = model.vllm_engine
                else:
                    self.llm = LLM(
                    model=model.name_or_path,
                    tensor_parallel_size=args.vllm_tensor_parallel_size,
                    gpu_memory_utilization=self.vllm_gpu_memory_utilization,
                    max_num_seqs=self.args.per_device_train_batch_size
                    * self.vllm_tensor_parallel_size
                    * self.args.steps_per_generation,
                    max_model_len=max_model_len,
                    distributed_executor_backend="external_launcher",
                    seed=self.accelerator.process_index // self.vllm_tensor_parallel_size,
                    max_num_batched_tokens=4096,
                    model_impl=self.args.vllm_model_impl,
                    enable_sleep_mode=self.args.vllm_enable_sleep_mode,
                )
                if self.args.vllm_enable_sleep_mode:
                    self.llm.sleep(level=1)
            else:
                raise ValueError(f"vllm_mode must be either 'server' or 'colocate', got '{self.vllm_mode}'.")
            self.guided_decoding_regex = args.vllm_guided_decoding_regex

            self._last_loaded_step = -1
            self.accelerator.wait_for_everyone()
        else:
            generation_kwargs = {
                "max_new_tokens": self.max_completion_length,
                "do_sample": True,
                "pad_token_id": tokenizer.pad_token_id,
                "bos_token_id": tokenizer.bos_token_id,
                "eos_token_id": _unsloth_rollout_stop_ids(self, tokenizer, model),
                "temperature": self.temperature,
                "top_p": self.top_p,
                "top_k": self.top_k,
                "min_p": self.min_p,
                "repetition_penalty": self.repetition_penalty,
                "cache_implementation": args.cache_implementation,
            }
            if args.use_transformers_paged:
                generation_kwargs["max_batch_tokens"] = 512
                generation_kwargs["num_blocks"] = 1024
                generation_kwargs["block_size"] = 128
            if args.generation_kwargs is not None:
                generation_kwargs.update(args.generation_kwargs)
            self.generation_config = GenerationConfig(**generation_kwargs)

        # Gradient accumulation requires scaled loss. Normally, loss scaling in the parent class depends on whether the
        # model accepts loss-related kwargs. Since we compute our own loss, this check is irrelevant. We set
        # self.model_accepts_loss_kwargs to False to enable scaling.
        self.model_accepts_loss_kwargs = False

        # Add tags to the model
        self.model.add_model_tags(self._tag_names)

        if self.ref_model is not None:
            if self.is_deepspeed_enabled:
                self.ref_model = prepare_deepspeed(self.ref_model, self.accelerator)
            elif self.is_fsdp_enabled:
                self.ref_model = prepare_fsdp(self.ref_model, self.accelerator)
            else:
                self.ref_model = self.accelerator.prepare_model(self.ref_model, evaluation_mode=True)

        if args.sync_ref_model:
            self.add_callback(SyncRefModelCallback(ref_model=self.ref_model, accelerator=self.accelerator))

        for i, reward_func in enumerate(self.reward_funcs):
            if isinstance(reward_func, PreTrainedModel):
                if self.is_deepspeed_enabled:
                    self.reward_funcs[i] = prepare_deepspeed(reward_func, self.accelerator)
                else:
                    # set device placement to True to make `prepare_model` move `reward_func` to device when using fsdp
                    self.reward_funcs[i] = self.accelerator.prepare_model(
                        reward_func, evaluation_mode=True, device_placement=True
                    )

    def _set_signature_columns_if_needed(self):
        # If `self.args.remove_unused_columns` is True, non-signature columns are removed.
        # By default, this method sets `self._signature_columns` to the model's expected inputs.
        # In GRPOTrainer, we preprocess data, so using the model's signature columns doesn't work.
        # Instead, we set them to the columns expected by the `training_step` method, hence the override.
        if self._signature_columns is None:
            self._signature_columns = ["prompt", "image"]

    # This method overrides `Trainer.get_train_dataloader` to support our custom batching strategy.
    # Instead of returning a standard per-step batch (i.e., `per_device_batch_size), our dataloader loads an
    # *generation* batch (i.e., `per_device_batch_size × steps_per_generation`). This allows us to generate completions
    # once every steps_per_generation step—rather than once per accumulation step—which is significantly more
    # efficient. The only change from the original implementation is multiplying the batch size by
    # `steps_per_generation`. Thus, `_prepare_inputs` is called with this *generation* batch, and it handles the
    # splitting internally.
    # Maintenance note: This method is a copy-paste of the original `Trainer.get_train_dataloader` with only one line
    # modification. As a result, some parts of the method aren't relevant to GRPO, but we keep them to stay one line
    # apart from the super method, ensuring easier maintenance in the future.
    def _unsloth_trl_get_train_dataloader(self):
        if self.train_dataset is None:
            raise ValueError("Trainer: training requires a train_dataset.")

        train_dataset = self.train_dataset
        data_collator = self.data_collator
        if is_datasets_available() and isinstance(train_dataset, datasets.Dataset):
            train_dataset = self._remove_unused_columns(train_dataset, description="training")
        else:
            data_collator = self._get_collator_with_removed_columns(data_collator, description="training")

        dataloader_params = {
            "batch_size": self._train_batch_size * self.args.steps_per_generation,  # < this is the change
            "collate_fn": data_collator,
            "num_workers": self.args.dataloader_num_workers,
            "pin_memory": self.args.dataloader_pin_memory,
            "persistent_workers": self.args.dataloader_persistent_workers,
        }

        if not isinstance(train_dataset, torch.utils.data.IterableDataset):
            dataloader_params["sampler"] = self._get_train_sampler()
            dataloader_params["drop_last"] = self.args.dataloader_drop_last
            dataloader_params["worker_init_fn"] = partial(
                seed_worker, num_workers=self.args.dataloader_num_workers, rank=self.args.process_index
            )

            dataloader_params["prefetch_factor"] = self.args.dataloader_prefetch_factor

        return self.accelerator.prepare(DataLoader(train_dataset, **dataloader_params))

    def get_train_dataloader(self, *args, **kwargs):
        return _unsloth_forward_repeat_sampler_set_epoch(
            self._unsloth_trl_get_train_dataloader(*args, **kwargs)
        )

    def _get_train_sampler(self, dataset: Optional[Dataset] = None) -> Sampler:
        # Returns a sampler that
        # 1. ensures each prompt is repeated across multiple processes. This guarantees that identical prompts are
        #    distributed to different GPUs, allowing rewards to be computed and normalized correctly within each prompt
        #    group. Using the same seed across processes ensures consistent prompt assignment, preventing discrepancies
        #    in group formation.
        # 2. repeats the batch multiple times to allow reusing generations across multiple updates. Refer to
        #    _prepare_inputs to see how the generations are stored and reused.

        # In the following figure, the values are the prompt indices. The first row shows the first sampled batch, the
        # second row shows the second sampled batch, and so on.
        #
        #                                      |   GPU 0  |   GPU 1  |
        #
        #                 global_step   step    <-───>  num_generations=2
        #                                       <-───────> per_device_train_batch_size=3
        #  grad_accum    ▲  ▲  0          0     0   0   1   1   2   2   <- Generate for the first `steps_per_generation` (prompts 0 to 11); store the completions; use the first slice to compute the loss
        #     =2         ▼  |  0          1     3   3   4   4   5   5   <- Take the stored generations and use the second slice to compute the loss
        #                   |
        #                   |  1          2     6   6   7   7   8   8   <- Take the stored generations and use the third slice to compute the loss
        #  steps_per_gen=4  ▼  1          3     9   9  10  10  11  11   <- Take the stored generations and use the fourth slice to compute the loss
        #
        #                      2          4    12  12  13  13  14  14   <- Generate for the second `steps_per_generation` (prompts 12 to 23); store the completions; use the first slice to compute the loss
        #                      2          5    15  15  16  16  17  17   <- Take the stored generations and use the second slice to compute the loss
        #                                          ...
        if dataset is None:
            dataset = self.train_dataset
        return _unsloth_grpo_npr_sampler(self, _unsloth_make_repeat_sampler_resumable(RepeatSampler(
            data_source=dataset,
            mini_repeat_count=self.num_generations,
            batch_size=self.args.generation_batch_size // self.num_generations,
            repeat_count=self.num_iterations * self.args.steps_per_generation,
            shuffle=self.shuffle_dataset,
            seed=self.args.seed,
        )))

    def _get_eval_sampler(self, eval_dataset) -> Sampler:
        # See _get_train_sampler for an explanation of the sampler.
        return RepeatSampler(
            data_source=eval_dataset,
            mini_repeat_count=self.num_generations,
            seed=self.args.seed,
        )

    @profiling_decorator
    def _get_last_hidden_state(
        self,
        unwrapped_model,
        input_ids,
        attention_mask,
        logits_to_keep,
        pixel_values=None,
        image_grid_thw=None,
        pixel_attention_mask=None,
        image_sizes=None,
    ):
        if is_peft_model(unwrapped_model):
            unwrapped_model = unwrapped_model.base_model.model

        # Build model inputs - check if the model supports logits_to_keep (some models and VLMs don't)
        model_inputs = {"input_ids": input_ids, "attention_mask": attention_mask}

        # For Qwen models:
        if image_grid_thw is not None and pixel_values is not None:
            model_inputs["image_grid_thw"] = image_grid_thw
        # For Gemma, SmolVLM2, LLaVa-Next etc.:
        if pixel_values is not None:
            model_inputs["pixel_values"] = pixel_values
        # For SmolVLM2
        if pixel_attention_mask is not None:
            model_inputs["pixel_attention_mask"] = pixel_attention_mask
        # For LLaVa-Next
        if image_sizes is not None:
            model_inputs["image_sizes"] = image_sizes

        # Only add logits_to_keep if the model supports it
        if "logits_to_keep" in self.model_kwarg_keys:
            # We add 1 to `logits_to_keep` because the last logits of the sequence is later excluded
            model_inputs["logits_to_keep"] = logits_to_keep + 1

        model_inputs["use_cache"] = False  # only used in generation; set False to suppress warnings

        last_hidden_state = unwrapped_model.model(**model_inputs).last_hidden_state
        # Exclude the last value: it corresponds to the next token pred
        last_hidden_state = last_hidden_state[:, :-1, :]  # (B, L-1, H)
        # Only keep the last logits_to_keep. For model that support logits_to_keep, this is a no-op.
        last_hidden_state = last_hidden_state[:, -logits_to_keep:, :]  # (B, logits_to_keep, H)
        return last_hidden_state

    def get_high_entropy_mask(self, entropies: torch.Tensor, mask: torch.Tensor, threshold: float) -> torch.Tensor:
        """
        Returns a binary mask identifying tokens whose entropy exceeds a given quantile threshold.

        Args:
            entropies (`torch.Tensor`):
                Tensor of shape (batch_size, seq_len) with per-token entropy values.
            mask (`torch.Tensor`):
                Binary mask of the same shape as `entropies`, where `1` indicates valid tokens and `0` padding.
            threshold (`float`):
                Quantile threshold between `0.0` and `1.0` to select high-entropy tokens.

        Returns:
            `torch.Tensor`:
                Boolean mask of shape (batch_size, seq_len), where `True` indicates tokens with entropy >= threshold
                and `False` otherwise.
        """
        local = entropies[mask.bool()].float()

        # Use a negative pad_value as a sentinel because entropy values are always >= 0.
        # This guarantees that the sentinel cannot collide with any real entropy value.
        pad_value = -1e9

        # Pad across processes so that every rank has the same tensor length
        padded = self.accelerator.pad_across_processes(local, dim=0, pad_index=pad_value)
        gathered = self.accelerator.gather(padded)

        # Drop sentinel values (safe because no entropy can be negative)
        gathered = gathered[gathered != pad_value]

        if gathered.numel() == 0:
            return torch.zeros_like(entropies, dtype=torch.bool)

        entropy_threshold = torch.quantile(gathered, threshold)
        masked_entropies = entropies * mask.float()
        entropy_mask = masked_entropies >= entropy_threshold
        return entropy_mask & mask.bool()  # ensure padding tokens are always masked out

    def _get_per_token_logps_and_entropies(
        self,
        model,
        input_ids,
        attention_mask,
        logits_to_keep,
        batch_size = None,
        compute_entropy = False,
        compute_efficient = False,
        *args,
        **kwargs,
    ):
        # All Unsloth code in this function is licensed under AGPL3.
        if compute_efficient:
            # No scoring forward may run (vLLM, beta = 0): latch precision here, not from the shared env.
            _unsloth_grpo_autocast_unscored(self)
            # The current policy is then scored only in the zoo loss: refuse the kept set there too.
            _unsloth_grpo_refuse_unscored_support(self)
            return None, None
        else:
            # Imports are body-local: this source is copied out without this module's imports.
            from unsloth.models._grpo_subclass_loss import grpo_subclass_compute_loss

            if grpo_subclass_compute_loss(self) is not None:
                from unsloth.models._grpo_subclass_loss import grpo_subclass_logps_and_entropies
                return grpo_subclass_logps_and_entropies(
                    self,
                    model,
                    input_ids,
                    attention_mask,
                    logits_to_keep,
                    batch_size,
                    compute_entropy,
                    *args,
                    **kwargs,
                )
            _policy_rows = _unsloth_grpo_policy_micro_batches(
                self, input_ids, args, kwargs, attention_mask, logits_to_keep
            )
            _batch_input_ids, _batch_attention_mask = input_ids, attention_mask
            _unsloth_grpo_autocast(self)

            compute_aux_loss = kwargs.get("compute_aux_loss", None)

            # Body-local: this source is copied out without this module's imports. #6960.
            _grpo_vision_chunks = None
            try:
                from unsloth_zoo.rl_replacements import grpo_vision_chunks as _grpo_vision_chunks
            except Exception:
                pass
            # Collected even without the zoo: an older one must cost only image slicing.
            vision_inputs = _unsloth_grpo_vision_inputs(kwargs)
            if _grpo_vision_chunks is None and vision_inputs.get("pixel_values", None) is not None:
                raise RuntimeError(
                    "Unsloth: vision GRPO needs an unsloth_zoo build that exports "
                    "grpo_vision_chunks, the shared multimodal key tuple and chunker "
                    "used by both GRPO logprob paths. Please upgrade unsloth_zoo to "
                    "2026.9.5 or newer: pip install -U unsloth_zoo"
                )
            pixel_values = vision_inputs.get("pixel_values", None)
            image_grid_thw = vision_inputs.get("image_grid_thw", None)
            video_grid_thw = vision_inputs.get("video_grid_thw", None)
            if pixel_values is None:
                # Only a sentinel: video rows need the vision path, since packing moves M-RoPE video positions.
                pixel_values = vision_inputs.get("pixel_values_videos", None)
            num_images = vision_inputs.get("num_images", None)
            # Transformers 5.x needs token_type_ids/mm_token_type_ids for some vision models.
            token_type_ids = vision_inputs.get("token_type_ids", None)
            mm_token_type_ids = vision_inputs.get("mm_token_type_ids", None)
            if (
                mm_token_type_ids is not None
                or image_grid_thw is not None
                or video_grid_thw is not None
            ):
                mm_token_type_ids = _unsloth_fix_mm_token_type_ids(
                    self.processing_class, input_ids, mm_token_type_ids
                )
                vision_inputs["mm_token_type_ids"] = mm_token_type_ids

            unwrapped_model = self.accelerator.unwrap_model(model, keep_fp32_wrapper = False)
            # A hooked output head must run as a module: score the real logits its own call returns.
            _unsloth_head_hooked = _unsloth_grpo_head_hooked(unwrapped_model)
            _unsloth_grpo_refuse_boundary_blind_packing(self, model)
            # Must stay after the leak probe: its eval forwards leave eager_on_recompile on.
            _unsloth_grpo_training_stance()
            _grpo_collective_forwards = _unsloth_grpo_refuse_rank_local_forwards(self, model)

            from unsloth_zoo.rl_replacements import (
                chunked_hidden_states_selective_log_softmax,
                chunked_selective_log_softmax,
            )

            # Old/ref logps need the policy pass's scorer (else biased KL) and no_grad: inference_mode isn't bit-equal.
            try:
                if os.environ.get("UNSLOTH_GRPO_LOGPROB_RECOMPUTE", "0") == "1":
                    from unsloth_zoo.rl_replacements import grpo_truncated_support_kwargs
                    if not grpo_truncated_support_kwargs(self):
                        from unsloth_zoo.rl_replacements import (
                            chunked_hidden_states_selective_log_softmax_recompute as chunked_hidden_states_selective_log_softmax,
                        )
                    else:
                        # Kept set: the zoo loss's own dispatcher, so the ratio starts at exactly 1.
                        from unsloth_zoo.rl_replacements import (
                            grpo_chunked_hidden_states_logprobs as chunked_hidden_states_selective_log_softmax,
                        )
                else:
                    from unsloth_zoo.rl_replacements import (
                        grpo_chunked_hidden_states_logprobs as chunked_hidden_states_selective_log_softmax,
                    )
            except ImportError:
                pass

            output_embeddings = unwrapped_model.get_output_embeddings()
            _head_weight = getattr(
                output_embeddings, "unsloth_scoring_weight", lambda: output_embeddings.weight
            )
            lm_head = _head_weight()
            lm_head_bias = getattr(output_embeddings, "bias", None)
            if lm_head_bias is not None and not UNSLOTH_ZOO_HAS_HEAD_BIAS:
                import warnings
                warnings.warn(
                    "Unsloth: this model's output head has a bias, which GRPO scoring needs "
                    "a newer unsloth_zoo to include. Please upgrade: pip install -U unsloth_zoo",
                    stacklevel = 2,
                )
                lm_head_bias = None
            _head_log_softmax = chunked_hidden_states_selective_log_softmax
            # ZeRO-3 released the head after the forward: score with one gathered read-only copy.
            _zero3_head = None
            try:
                from unsloth_zoo.fused_losses.cross_entropy_loss import (
                    unsloth_zero3_gathered,
                    unsloth_zero3_partitioned,
                )
            except (ImportError, NotImplementedError):
                # Older zoo, or zoo refusing to import without an accelerator (CPU gloo workers).
                pass
            else:
                if unsloth_zero3_partitioned(lm_head) or unsloth_zero3_partitioned(
                    getattr(output_embeddings, "bias", None)
                ):
                    _zero3_head = (
                        unsloth_zero3_gathered(lm_head),
                        unsloth_zero3_gathered(getattr(output_embeddings, "bias", None)),
                    )
                    lm_head = _zero3_head[0]
                    if lm_head_bias is not None:
                        lm_head_bias = _zero3_head[1]

            def chunked_hidden_states_selective_log_softmax(
                hidden_states, _lm_head, *args, **kwargs
            ):
                # FSDP2 replaces Parameters; read the head at projection, not a saved shard.
                if _zero3_head is not None:
                    head_weight, head_bias = _zero3_head
                else:
                    head_weight = _head_weight()
                    head_bias = getattr(output_embeddings, "bias", None)
                if UNSLOTH_ZOO_HAS_HEAD_BIAS:
                    kwargs["lm_head_bias"] = head_bias
                return _head_log_softmax(
                    hidden_states,
                    head_weight,
                    *args,
                    **kwargs,
                )

            # With UNSLOTH_GRPO_TRUNCATED_SUPPORT=1, zoo's auto mode or a sampling_mask, score over the sampler's kept set.
            _sampling_support = None
            if kwargs.get("sampling_mask", None) is not None:
                try:
                    from unsloth_zoo.rl_replacements import grpo_sampling_mask_support
                    _sampling_support = grpo_sampling_mask_support(self, kwargs["sampling_mask"])
                except ImportError:
                    pass
            if _sampling_support is not None:
                _head_log_softmax = _sampling_support.hidden_logps
                chunked_selective_log_softmax = _sampling_support.raw_logps
            try:
                from unsloth_zoo.rl_replacements import grpo_truncated_support_kwargs
                _support_kwargs = (
                    grpo_truncated_support_kwargs(self) if _sampling_support is None else {}
                )
            except Exception:
                _support_kwargs = {}
            _support_mismatch = _unsloth_grpo_support_mismatch(self) if _support_kwargs else []
            if _support_mismatch:
                # Left unmarked, the zoo loss drops the kept set for the current policy as well.
                if not getattr(self, "_unsloth_truncated_support_refused", False):
                    import warnings
                    warnings.warn(
                        "Unsloth: not scoring over the rollouts' top_k / top_p / min_p kept set "
                        "(UNSLOTH_GRPO_TRUNCATED_SUPPORT=1, or automatic when truncated vLLM rollouts feed the IS "
                        "correction) because "
                        f"{', '.join(_support_mismatch)}: those logprobs come from weights other "
                        "than the rollout's, whose top_k / top_p / min_p kept set differs from the "
                        "sampler's, so per-policy kept sets give unnormalised PPO ratios and KL. "
                        "Scoring over the full vocabulary instead.",
                        stacklevel = 2,
                    )
                    # Also silences the zoo's refusal, which would blame the unsloth version.
                    self._unsloth_truncated_support_refused = True
                _support_kwargs = {}
            if _support_kwargs:
                from functools import partial

                chunked_hidden_states_selective_log_softmax = partial(
                    chunked_hidden_states_selective_log_softmax,
                    **_support_kwargs,
                )
                chunked_selective_log_softmax = partial(
                    chunked_selective_log_softmax,
                    **_support_kwargs,
                )
                self._unsloth_truncated_support_scored = True

            # With autocast off, the forward runs in the model's own dtype.
            forward_dtype = (
                self._autocast_dtype if getattr(self, "_autocast_enabled", True) else lm_head.dtype
            )
            dtype_bytes = 16 if forward_dtype in [torch.float16, torch.bfloat16] else 32
            total_rows = input_ids.shape[0]
            seq_len = input_ids.shape[1]
            hidden_dim = lm_head.shape[1]
            vocab_dim = lm_head.shape[0]

            if self.args.unsloth_grpo_mini_batch is None:
                B, multiplier = autotune_batch_and_chunks(
                    total_rows,
                    seq_len,
                    hidden_dim,
                    vocab_dim,
                    dtype_bytes,
                    self.args.unsloth_logit_chunk_multiplier,
                )
                # Rows per forward -> split count; floor division would put more rows in one forward than fit.
                B = max(1, -(-total_rows // B))
                if _grpo_collective_forwards:
                    # Sized from this rank's sequence length: agree, or the forward counts differ.
                    from unsloth_zoo.rl_replacements import grpo_agree_mini_batch
                    B = grpo_agree_mini_batch(B, input_ids.device)
            else:
                B = self.args.unsloth_grpo_mini_batch

                if self.args.unsloth_logit_chunk_multiplier is None:
                    multiplier = max(4, seq_len // 4096)
                else:
                    multiplier = self.args.unsloth_logit_chunk_multiplier

            all_logprobs_list = []
            # pad == eos: rows whose completion EOS shares the pad id (None otherwise, or with an older zoo).
            _eos_rows = None
            _eos_cmask = create_completion_attention_mask
            # pad == eos and pad-id tokens TRL marks real (turn ends, EOS): the zoo loss's real-token mask.
            _real = None
            if pixel_values is None:
                left_pad_tokens_per_prompt = calculate_pad_tokens_in_prompt(
                    input_ids, logits_to_keep, self.processing_class.pad_token_id
                )
                # Body-local: this source is copied out without this module's imports.
                try:
                    from unsloth_zoo.rl_replacements import (
                        create_completion_attention_mask as _real_cmask,
                        grpo_real_token_mask as _grpo_real_token_mask,
                        grpo_trainer_eos_token_ids as _grpo_eos_token_ids,
                    )
                except ImportError:
                    _grpo_real_token_mask = None
                if _grpo_real_token_mask is not None and torch.is_tensor(attention_mask):
                    _real = _grpo_real_token_mask(
                        input_ids,
                        attention_mask,
                        logits_to_keep,
                        self.processing_class.pad_token_id,
                        eos_token_ids = _grpo_eos_token_ids(self),
                    )
                    # The zoo loss lays rows out by the same mask with these old / ref logps.
                    self._unsloth_grpo_logps_prompt_from_mask = True
                if _real is not None:
                    left_pad_tokens_per_prompt = (~_real[:, :-logits_to_keep]).sum(dim = 1)
                try:
                    from unsloth_zoo.rl_replacements import (
                        create_completion_attention_mask as _eos_cmask_live,
                        grpo_pad_is_eos_rows as _grpo_pad_is_eos_rows,
                    )
                    import inspect as _eos_inspect

                    # Padding after a stop without EOS has the pad id too: only TRL's completion_mask tells them apart.
                    if (
                        "completion_mask"
                        not in _eos_inspect.signature(_grpo_pad_is_eos_rows).parameters
                    ):
                        _grpo_pad_is_eos_rows = None
                except (ImportError, TypeError, ValueError):
                    _grpo_pad_is_eos_rows = None
                if _grpo_pad_is_eos_rows is not None and torch.is_tensor(attention_mask):
                    if _real is None:
                        _eos_rows = _grpo_pad_is_eos_rows(
                            self,
                            input_ids[:, -logits_to_keep:],
                            completion_mask = attention_mask[:, -logits_to_keep:],
                        )
                    # The zoo loss keeps the EOS slot with old / ref logps only once this path scores it.
                    self._unsloth_grpo_logps_cover_eos = True
                    # The installed zoo's mask helper: a cached trainer copy may predate eos_rows.
                    _eos_cmask = _eos_cmask_live
                if _eos_rows is not None:
                    # One host sync for both; no row ending on the pad id leaves PrefixGrouper on.
                    max_left_pad, _eos_any = torch.stack(
                        [
                            torch.max(left_pad_tokens_per_prompt),
                            _eos_rows.any().to(left_pad_tokens_per_prompt.dtype),
                        ]
                    ).tolist()
                    if not _eos_any:
                        _eos_rows = None
                else:
                    max_left_pad = torch.max(left_pad_tokens_per_prompt).item()
                _batch_left_pad = getattr(self, "_unsloth_grpo_micro_batch_left_pad", None)
                if _batch_left_pad is not None:
                    max_left_pad = max(int(max_left_pad), int(_batch_left_pad))
                if _sampling_support is not None:
                    _sampling_support.starts = max_left_pad - left_pad_tokens_per_prompt
                if _real is None:
                    input_ids = left_pack_padding(input_ids, self.processing_class.pad_token_id)
                    attention_mask = input_ids != self.processing_class.pad_token_id
                else:
                    # left_pack_padding keyed on the real-token mask, as the zoo loss packs.
                    _real_order = torch.argsort(_real, dim = 1, descending = True, stable = True)
                    input_ids = torch.gather(input_ids, 1, _real_order)
                    attention_mask = torch.gather(_real, 1, _real_order)
                if _eos_rows is not None:
                    # Same slot as the zoo loss mask: the first pad-id token after the completion start.
                    _eos_w = logits_to_keep + max_left_pad
                    attention_mask[:, -_eos_w:] |= _eos_cmask(
                        input_ids[:, -_eos_w:],
                        left_pad_tokens_per_prompt,
                        max_left_pad,
                        self.processing_class.pad_token_id,
                        eos_rows = _eos_rows,
                    )
                attention_mask = attention_mask.to(attention_mask.dtype)
            else:
                max_left_pad = 0

            if _policy_rows is not None and pixel_values is None and not _grpo_collective_forwards:
                # Same rows, order and window as each loss micro-batch, so both forwards round alike.
                return _unsloth_grpo_score_micro_batches(
                    self,
                    model,
                    _batch_input_ids,
                    _batch_attention_mask,
                    logits_to_keep,
                    batch_size,
                    compute_entropy,
                    _policy_rows,
                    kwargs,
                    max_left_pad,
                )

            import math

            total_samples = input_ids.shape[0]
            batch_size = math.ceil(total_samples / B)

            input_ids_chunks = []
            attention_mask_chunks = []
            for start in range(0, total_samples, batch_size):
                end = min(start + batch_size, total_samples)
                input_ids_chunks.append(input_ids[start:end])
                attention_mask_chunks.append(attention_mask[start:end])

            # One chunker shared with the gradient pass, so the two cannot disagree.
            if _grpo_vision_chunks is None:
                # Image-indexed keys already raised above, so only per-sample ones are left.
                vision_chunks = []
                for _start in range(0, total_samples, batch_size):
                    _end = min(_start + batch_size, total_samples)
                    vision_chunks.append(
                        {
                            _key: vision_inputs[_key][_start:_end]
                            for _key in ("token_type_ids", "mm_token_type_ids")
                            if vision_inputs.get(_key, None) is not None
                        }
                    )
            else:
                vision_chunks = _grpo_vision_chunks(vision_inputs, total_samples, batch_size)

            temperature = self.temperature
            model_config = _unsloth_get_model_config(model)
            if detect_logit_transforms is not None:
                # model_config, not model: a DDP/Accelerate wrapper does not forward .config, so the helper reports zeros.
                _transforms = detect_logit_transforms(model_config)
                logit_softcapping = _transforms["logit_softcapping"]
                logit_scale_multiply = _transforms["logit_scale_multiply"]
                logit_scale_divide = _transforms["logit_scale_divide"]
            else:
                logit_softcapping = _unsloth_get_final_logit_softcapping(model)
                logit_scale_multiply, logit_scale_divide = _unsloth_resolve_logit_scales(
                    model_config
                )

            zipped_inputs = zip(
                input_ids_chunks,
                attention_mask_chunks,
                vision_chunks,
            )
            _unsloth_prior_hidden_states = os.environ.get('UNSLOTH_RETURN_HIDDEN_STATES')
            os.environ["UNSLOTH_RETURN_HIDDEN_STATES"] = "0" if _unsloth_head_hooked else "1"
            try:

                # Sequence packing (UNSLOTH_GRPO_SEQ_PACKING=0 disables): one [1, sum L] forward, verified against per-row.
                logprobs = None

                # PrefixGrouper: G completions share one stored prompt, cutting the trunk from G*(P+R) to P+G*R tokens.
                _pg_result = None
                _pg_use = False
                _pg_skip_pk = False  # once a shape is PG-verified, skip the full-row forward
                _pg_forward_fn = None  # deferred PG forward (runs at the verify site below)
                _pg_num_gen = getattr(self, "num_generations", None)
                # vLLM still runs the old-policy logprob forward, so PrefixGrouper helps there too.
                _pg_engage = (
                    UNSLOTH_GRPO_PREFIX_GROUPER_ON
                    and (UNSLOTH_GRPO_PREFIX_GROUPER_VLLM_ON or not getattr(self, "use_vllm", False))
                    # Its extract_logps always projects with lm_head.weight.
                    and not _unsloth_head_hooked
                    and not getattr(unwrapped_model, "_unsloth_prefix_grouper_nograd_disabled", False)
                    # Its layout finds tokens by pad id, so it would drop a kept EOS that shares it.
                    and _eos_rows is None
                    and _real is None
                )
                if _pg_engage:
                    try:
                        # The flex kernel ignores attn_logit_softcapping, and SSM / MoE layers may leak suffixes across completions.
                        _pg_cfg = getattr(unwrapped_model, "config", None)
                        _pg_engage = (
                            # Given the model, also requires prefix_seg_info_applied(model).
                            _pg_enabled_fn(unwrapped_model)
                            and UNSLOTH_ZOO_HAS_MASKED_COL_GUARD
                            and pixel_values is None
                            and token_type_ids is None
                            and mm_token_type_ids is None
                            and _pg_num_gen is not None
                            and _pg_num_gen >= 2
                            and not getattr(_pg_cfg, "attn_logit_softcapping", None)
                            # The flex path is deterministic, so skip PrefixGrouper when attention_dropout is set.
                            and not getattr(_pg_cfg, "attention_dropout", 0)
                            and not any(
                                getattr(_pg_cfg, _pg_a, None) is not None
                                for _pg_a in ("mamba_d_ssm", "mamba_d_state", "mamba_expand")
                            )
                            # MoE only where prefix_grouper_hf verified every layer (opt-in, set by the check above).
                            and (
                                getattr(unwrapped_model, "_unsloth_prefix_grouper_moe_ok", False)
                                or not any(
                                    getattr(_pg_cfg, _pg_a, None) is not None
                                    for _pg_a in (
                                        "num_experts",
                                        "num_local_experts",
                                        "n_routed_experts",
                                        "moe_intermediate_size",
                                    )
                                )
                            )
                        )
                    except Exception:
                        _pg_engage = False
                if _pg_engage:
                    try:
                        _pg_pad = self.processing_class.pad_token_id
                        # Cap the PG span (P+max(R)) at the sliding window, like the packed _pk_sw guard.
                        _pg_sw = getattr(
                            getattr(unwrapped_model, "config", None), "sliding_window", None
                        )
                        if not (isinstance(_pg_sw, int) and _pg_sw > 0):
                            _pg_sw = None
                        _pg_layout = _pg_build_layout(
                            input_ids,
                            logits_to_keep,
                            _pg_pad,
                            _pg_num_gen,
                            left_pad_tokens_per_prompt,
                            max_segment_cap = _pg_sw,
                        )
                        _pg_unsafe = getattr(
                            unwrapped_model, "_unsloth_prefix_grouper_nograd_unsafe", None
                        )
                        if _pg_unsafe is None:
                            _pg_unsafe = set()
                        if (
                            _pg_layout is not None
                            and _pg_layout.flat_ids.shape[1] > batch_size * seq_len
                        ):
                            # Over one padded mini-batch's tokens: the chunked loop keeps the mini-batch cap.
                            _pg_layout = None
                        if _pg_layout is not None and _pg_layout.signature not in _pg_unsafe:
                            _pg_sig = _pg_layout.signature
                            _pg_verified = getattr(
                                unwrapped_model, "_unsloth_prefix_grouper_nograd_verified", None
                            )
                            if _pg_verified is None:
                                _pg_verified = set()
                            _pg_chunks = max(1, total_rows * multiplier)

                            def _pg_run_forward(_pg_layout = _pg_layout, _pg_chunks = _pg_chunks):
                                with torch.no_grad():
                                    with torch.amp.autocast(
                                        device_type = DEVICE_TYPE_TORCH,
                                        dtype = self._autocast_dtype,
                                        enabled = getattr(self, "_autocast_enabled", True),
                                    ):
                                        _pg_hidden = unwrapped_model(
                                            input_ids = _pg_layout.flat_ids,
                                            position_ids = _pg_layout.position_ids,
                                            prefix_seg_info = _pg_layout.prefix_seg_info,
                                            use_cache = False,
                                        ).logits
                                        if _sampling_support is not None:
                                            _sampling_support.at(
                                                _pg_layout.tgt_rows,
                                                _pg_layout.tgt_cols
                                                - (_pg_layout.L - logits_to_keep - max_left_pad),
                                            )
                                        _pg_r = _pg_layout.extract_logps(
                                            _pg_hidden,
                                            lm_head,
                                            chunked_hidden_states_selective_log_softmax,
                                            _pg_chunks,
                                            logit_scale_multiply,
                                            logit_scale_divide,
                                            logit_softcapping,
                                            temperature,
                                        )
                                        _pg_hidden = None  # release before any verify forward
                                device_synchronize()
                                # Clip to the loss window [B, logits_to_keep+max_left_pad].
                                _pg_w = logits_to_keep + max_left_pad
                                if _pg_r.shape[1] > _pg_w:
                                    _pg_r = _pg_r[:, -_pg_w:]
                                elif _pg_r.shape[1] < _pg_w:
                                    # Rows were sized from the micro-batch's own pad; the extra left columns are prompt slots.
                                    _pg_r = torch.nn.functional.pad(_pg_r, (_pg_w - _pg_r.shape[1], 0))
                                return _pg_r

                            # Trust only within the verified envelope: re-verify when T or the longest segment grows.
                            _pg_T = int(_pg_layout.flat_ids.shape[1])
                            _pg_maxseg = int(_pg_layout.position_ids.max()) + 1
                            _pg_env = (
                                _pg_verified.get(_pg_sig) if isinstance(_pg_verified, dict) else None
                            )
                            if (not _pg_verify_on()) or (
                                _pg_env is not None and _pg_T <= _pg_env[0] and _pg_maxseg <= _pg_env[1]
                            ):
                                _pg_result = _pg_run_forward()
                                _pg_use = True
                                _pg_skip_pk = True
                            else:
                                # Unverified shape: defer until the packed reference exists, so a declined packed path wastes no PG forward.
                                _pg_forward_fn = _pg_run_forward
                    except Exception as _pg_err:
                        from unsloth.out_of_memory import is_out_of_memory

                        _pg_result = None
                        _pg_use = False
                        _pg_skip_pk = False
                        _pg_forward_fn = None
                        # Compile failures recur every step, so disable PG persistently; an OOM is transient and skips one batch.
                        if is_out_of_memory(_pg_err) or is_out_of_memory(
                            getattr(_pg_err, "inner_exception", None)
                        ):
                            torch.cuda.empty_cache()
                        else:
                            unwrapped_model._unsloth_prefix_grouper_nograd_disabled = True
                        os.environ["UNSLOTH_RETURN_HIDDEN_STATES"] = (
                            "0" if _unsloth_head_hooked else "1"
                        )
                        if UNSLOTH_ENABLE_LOGGING:
                            print(
                                f"[Unsloth] GRPO PrefixGrouper (no-grad) disabled (fell back to packed): {_pg_err!r}",
                                flush = True,
                            )

                # Sequence packing: self-verified, since a backend may ignore packed_seq_lengths and mix samples.
                _pk_result = None
                _pk_use = False
                _pk_T = None
                # True only while the packed forward and scatter run, so an OOM elsewhere is not read as a length limit.
                _pk_in_packed = False
                _pk_enabled = UNSLOTH_GRPO_SEQ_PACKING_ON
                # Without zoo#840's masked-column guard, zeroed prompt/pad columns turn NaN in exp().
                _pk_enabled = _pk_enabled and UNSLOTH_ZOO_HAS_MASKED_COL_GUARD
                _pk_ok = getattr(unwrapped_model, "_unsloth_seq_packing_nograd_ok", None)
                if (
                    _pk_enabled
                    and not _pg_skip_pk
                    and pixel_values is None
                    and token_type_ids is None
                    and mm_token_type_ids is None
                    and _pk_ok is not False
                ):
                    try:
                        _pk_pad = self.processing_class.pad_token_id
                        _pk_keep = input_ids != _pk_pad
                        if _eos_rows is not None or _real is not None:
                            # Same tokens as attention_mask: keep the real tokens that share the pad id.
                            _pk_keep = attention_mask.to(torch.bool)
                        _pk_len = _pk_keep.sum(dim = 1)
                        _pk_len_cpu = _pk_len.tolist()
                        _pk_nz_cpu = [_n for _n in _pk_len_cpu if _n > 0]
                        _pk_T = sum(_pk_nz_cpu)
                        _pk_L = input_ids.shape[1]
                        _pk_W = logits_to_keep + max_left_pad
                        _pk_maxseg = max(_pk_nz_cpu) if _pk_nz_cpu else 0
                        # Rows longer than a sliding window pack only if the packed row keeps it or the model splits rows per document.
                        _pk_sw = getattr(
                            getattr(unwrapped_model, "config", None), "sliding_window", None
                        )
                        _pk_sw_ok = (
                            getattr(unwrapped_model, "_unsloth_packed_rows_per_document", False) is True
                            or getattr(unwrapped_model, "_unsloth_packed_rows_keep_window", False)
                            == getattr(
                                getattr(unwrapped_model, "config", None), "_attn_implementation", None
                            )
                            or not (isinstance(_pk_sw, int) and _pk_sw > 0 and _pk_maxseg > _pk_sw)
                        )
                        # Skip the packed forward entirely at known-unsafe lengths, avoiding a wasted pass or OOM.
                        _pk_unsafe = getattr(
                            unwrapped_model, "_unsloth_seq_packing_nograd_unsafe_T", None
                        )
                        _pk_cap = batch_size * seq_len
                        try:
                            from unsloth_zoo.rl_replacements import (
                                grpo_packing_bins as _pk_bin_plan,
                                grpo_packing_multirow_counts as _pk_multirow,
                            )
                        except Exception:
                            _pk_bin_plan = _pk_multirow = None
                        if _pk_bin_plan is not None:
                            _pk_bins = _pk_bin_plan(_pk_len_cpu, _pk_cap)
                        else:
                            _pk_bins = [(0, total_rows)] if _pk_T <= _pk_cap else None
                        if _pk_bins is not None and len(_pk_bins) > 1:
                            _pk_T = max(sum(_pk_len_cpu[_pk_lo:_pk_hi]) for _pk_lo, _pk_hi in _pk_bins)
                        _pk_fits = (
                            _pk_bins is not None
                            and _pk_T >= 2
                            and len(_pk_nz_cpu) > 0
                            and _pk_sw_ok
                            and not (_pk_unsafe is not None and _pk_T >= _pk_unsafe)
                        )
                        if _pk_fits:
                            # Must match the loss mask; prompt-only rows count as inactive.
                            if _real is not None:
                                _pk_cmask = _real_cmask(
                                    input_ids[:, -_pk_W:],
                                    left_pad_tokens_per_prompt,
                                    max_left_pad,
                                    _pk_pad,
                                    real_mask = _pk_keep[:, -_pk_W:],
                                )
                            else:
                                _pk_cmask = (
                                    create_completion_attention_mask
                                    if _eos_rows is None
                                    else _eos_cmask
                                )(
                                    input_ids[:, -_pk_W:],
                                    left_pad_tokens_per_prompt,
                                    max_left_pad,
                                    _pk_pad,
                                    **({} if _eos_rows is None else {"eos_rows": _eos_rows}),
                                )
                            # Per-row completion start after left-packing, matching create_completion_attention_mask.
                            _pk_cstart = (_pk_L - logits_to_keep) - left_pad_tokens_per_prompt  # [rows]
                            _pk_csum = _pk_keep.cumsum(dim = 1)
                            # Scored targets per row: real, in the completion, and not the row's first real token.
                            _pk_target = (_pk_keep & (_pk_csum > 1)) & (
                                torch.arange(_pk_L, device = input_ids.device) >= _pk_cstart.unsqueeze(1)
                            )
                            # One host read for both counts avoids extra GPU syncs.
                            _pk_ccount_cpu, _pk_ntgt_cpu = torch.stack(
                                (_pk_cmask.sum(dim = 1).long(), _pk_target.sum(dim = 1))
                            ).tolist()
                            _pk_target = None
                            # With several bins, re-verify picks rows only from multi-row bins: a one-row bin shares no forward.
                            _pk_vcount_cpu = (
                                _pk_ccount_cpu
                                if len(_pk_bins) == 1
                                else _pk_multirow(_pk_ccount_cpu, _pk_bins)
                            )
                            _pk_active = max(
                                sum(1 for _pk_c in _pk_ccount_cpu[_pk_lo:_pk_hi] if _pk_c > 0)
                                for _pk_lo, _pk_hi in _pk_bins
                            )
                        if _pk_fits and (_pk_ok is True or _pk_active >= 2):
                            try:
                                from unsloth_zoo.rl_replacements import (
                                    grpo_nonzero_static as _pk_nonzero,
                                )
                            except Exception:
                                _pk_nonzero = lambda _m, _n: _m.nonzero(as_tuple = False)
                            # [sum(lengths), 2] = (row, col), row-major.
                            _pk_nz_idx = _pk_nonzero(_pk_keep, sum(_pk_len_cpu))
                            _pk_flat = input_ids[_pk_nz_idx[:, 0], _pk_nz_idx[:, 1]].unsqueeze(0)
                            _pk_pos = (_pk_csum[_pk_nz_idx[:, 0], _pk_nz_idx[:, 1]] - 1).unsqueeze(0)
                            _pk_csum = None
                            _pk_within = _pk_nz_idx[1:, 0] == _pk_nz_idx[:-1, 0]  # [T-1]
                            _pk_ctgt = (_pk_nz_idx[1:, 1] >= _pk_cstart[_pk_nz_idx[1:, 0]]) & _pk_within
                            _pk_offs = [0]
                            for _pk_n in _pk_len_cpu:
                                _pk_offs.append(_pk_offs[-1] + _pk_n)
                            _pk_sels, _pk_tgts = [], []
                            _pk_in_packed = True
                            for _pk_lo, _pk_hi in _pk_bins:
                                _pk_s, _pk_e = _pk_offs[_pk_lo], _pk_offs[_pk_hi]
                                if _pk_e - _pk_s < 2:
                                    continue
                                # Bin-internal targets: the pair across a bin edge is excluded.
                                _pk_bctgt = _pk_nonzero(
                                    _pk_ctgt[_pk_s : _pk_e - 1], sum(_pk_ntgt_cpu[_pk_lo:_pk_hi])
                                ).squeeze(1)
                                _pk_bflat = _pk_flat[:, _pk_s:_pk_e]
                                with torch.no_grad():
                                    with torch.amp.autocast(
                                        device_type = DEVICE_TYPE_TORCH,
                                        dtype = self._autocast_dtype,
                                        enabled = getattr(self, "_autocast_enabled", True),
                                    ):
                                        # use_cache=False: a KV cache silently disables varlen packing.
                                        _pk_hidden = unwrapped_model(
                                            input_ids = _pk_bflat,
                                            position_ids = _pk_pos[:, _pk_s:_pk_e],
                                            packed_seq_lengths = torch.tensor(
                                                [
                                                    _pk_n
                                                    for _pk_n in _pk_len_cpu[_pk_lo:_pk_hi]
                                                    if _pk_n > 0
                                                ],
                                                dtype = torch.int32,
                                                device = input_ids.device,
                                            ),
                                            use_cache = False,
                                        ).logits
                                        _pk_out = _pk_hidden[0, :-1, :][_pk_bctgt].unsqueeze(0)
                                        _pk_ids = _pk_bflat[0, 1:][_pk_bctgt].unsqueeze(0)
                                        _pk_chunks = max(1, (_pk_hi - _pk_lo) * multiplier)
                                        if _sampling_support is not None:
                                            _sampling_support.at(
                                                _pk_nz_idx[_pk_s + 1 : _pk_e, 0][_pk_bctgt],
                                                _pk_nz_idx[_pk_s + 1 : _pk_e, 1][_pk_bctgt]
                                                - (_pk_L - _pk_W),
                                            )
                                        # Logits mean the model forward already applied scaling/softcapping.
                                        if _unsloth_grpo_returns_hidden_states(
                                            unwrapped_model, _pk_out, lm_head
                                        ):
                                            _pk_sel = chunked_hidden_states_selective_log_softmax(
                                                _pk_out,
                                                lm_head,
                                                _pk_ids,
                                                _pk_chunks,
                                                logit_scale_multiply,
                                                logit_scale_divide,
                                                logit_softcapping,
                                                temperature,
                                            )[0]
                                        else:
                                            _pk_sel = chunked_selective_log_softmax(
                                                _pk_out,
                                                _pk_ids,
                                                temperature,
                                                _pk_chunks,
                                            )[0]
                                # Guards against the GPT-OSS offload race.
                                device_synchronize()
                                _pk_tgts.append(
                                    (
                                        _pk_nz_idx[_pk_s + 1 : _pk_e, 0] * _pk_L
                                        + _pk_nz_idx[_pk_s + 1 : _pk_e, 1]
                                    )[_pk_bctgt]
                                )
                                _pk_sels.append(_pk_sel.to(torch.float32))
                                _pk_hidden = _pk_out = None
                            # Scatter each logprob back to its (row, col) so [:, -_pk_W:] matches the padded path.
                            _pk_result = (
                                torch.zeros(
                                    total_rows * _pk_L,
                                    dtype = torch.float32,
                                    device = input_ids.device,
                                )
                                .index_put(
                                    (torch.cat(_pk_tgts),),
                                    torch.cat(_pk_sels),
                                )
                                .view(total_rows, _pk_L)[:, -_pk_W:]
                            )
                            _pk_sels = _pk_tgts = None
                            _pk_in_packed = False
                            # Re-verify past the verified T or segment length: a LongRoPE cache switch can change the result.
                            _pk_vT = int(
                                getattr(unwrapped_model, "_unsloth_seq_packing_nograd_verified_T", 0)
                            )
                            _pk_vS = int(
                                getattr(unwrapped_model, "_unsloth_seq_packing_nograd_verified_seg", 0)
                            )
                            if _pk_ok is True and _pk_T <= _pk_vT and _pk_maxseg <= _pk_vS:
                                _pk_use = True
                            else:
                                # verify against the per-row forward (ground truth); a re-verify of trusted packing scores at most 3 rows
                                _pk_vrows = _unsloth_seq_packing_verify_rows(
                                    _pk_len_cpu,
                                    _pk_vcount_cpu,
                                    _pk_ok is True and _pk_vT > 0,
                                    model = unwrapped_model,
                                )
                                _pk_ref = torch.zeros_like(_pk_result)
                                from unsloth.utils.packing import (
                                    packing_reference_forward as _pk_reference,
                                )

                                with torch.no_grad():
                                    with torch.amp.autocast(
                                        device_type = DEVICE_TYPE_TORCH,
                                        dtype = self._autocast_dtype,
                                        enabled = getattr(self, "_autocast_enabled", True),
                                    ):
                                        for _pk_i in _pk_vrows:
                                            _pk_ni = _pk_len_cpu[_pk_i]
                                            if _pk_ni < 2:
                                                continue
                                            _pk_rmask = _pk_keep[_pk_i]
                                            _pk_real = input_ids[_pk_i][_pk_rmask].unsqueeze(0)
                                            _pk_rpos = torch.arange(
                                                _pk_ni, device = input_ids.device
                                            ).unsqueeze(0)
                                            _pk_rh = _pk_reference(
                                                unwrapped_model,
                                                input_ids = _pk_real,
                                                position_ids = _pk_rpos,
                                                use_cache = False,
                                            ).logits
                                            _pk_rout = _pk_rh[:, :-1, :]
                                            _pk_rcols = _pk_rmask.nonzero(as_tuple = False).squeeze(1)[
                                                1:
                                            ] - (_pk_L - _pk_W)
                                            if _sampling_support is not None:
                                                _sampling_support.at(_pk_i, _pk_rcols)
                                            # Logits mean the model forward already applied scaling/softcapping.
                                            if _unsloth_grpo_returns_hidden_states(
                                                unwrapped_model, _pk_rout, lm_head
                                            ):
                                                _pk_rsel = chunked_hidden_states_selective_log_softmax(
                                                    _pk_rout,
                                                    lm_head,
                                                    _pk_real[:, 1:],
                                                    1,
                                                    logit_scale_multiply,
                                                    logit_scale_divide,
                                                    logit_softcapping,
                                                    temperature,
                                                )[0]
                                            else:
                                                _pk_rsel = chunked_selective_log_softmax(
                                                    _pk_rout,
                                                    _pk_real[:, 1:],
                                                    temperature,
                                                    1,
                                                )[0]
                                            _pk_rkeep = _pk_rcols >= 0
                                            _pk_ref[_pk_i, _pk_rcols[_pk_rkeep]] = _pk_rsel[
                                                _pk_rkeep
                                            ].to(torch.float32)
                                device_synchronize()
                                _pk_cm = _pk_cmask.float()
                                if len(_pk_vrows) < total_rows:
                                    # Rows not scored alone have no reference: leave them out of the compare.
                                    _pk_vsel = torch.zeros(
                                        total_rows, 1, dtype = _pk_cm.dtype, device = _pk_cm.device
                                    )
                                    _pk_vsel[_pk_vrows] = 1
                                    _pk_cm = _pk_cm * _pk_vsel
                                _pk_diff = float(((_pk_result - _pk_ref).abs() * _pk_cm).max())
                                if UNSLOTH_ENABLE_LOGGING:
                                    print(
                                        f"[Unsloth] GRPO seq-packing (no-grad) verify: T={_pk_T} maxseg={_pk_maxseg} rows={len(_pk_vrows)}/{total_rows} packed-vs-perrow max|d|={_pk_diff:.4f}",
                                        flush = True,
                                    )
                                # bf16 kernel and shape noise reaches about 0.7; cross-sample contamination is >= 2.4.
                                if (
                                    _pk_diff < 7e-1
                                    or _unsloth_seq_packing_moe_noise(
                                        unwrapped_model, _pk_result, _pk_ref, _pk_cm
                                    )
                                    or _unsloth_seq_packing_shape_noise(
                                        unwrapped_model, _pk_result, _pk_ref, _pk_cm
                                    )
                                    or _unsloth_seq_packing_rounding(
                                        unwrapped_model,
                                        input_ids,
                                        _pk_keep,
                                        _pk_len_cpu,
                                        _pk_bins,
                                        _pk_result,
                                        _pk_ref,
                                        _pk_cm,
                                        torch.amp.autocast(
                                            device_type = DEVICE_TYPE_TORCH,
                                            dtype = self._autocast_dtype,
                                            enabled = getattr(self, "_autocast_enabled", True),
                                        ),
                                    )
                                ):
                                    unwrapped_model._unsloth_seq_packing_nograd_ok = True
                                    unwrapped_model._unsloth_seq_packing_nograd_strikes = 0
                                    # Widen the trusted shape only with at least 2 completion rows: a single row cannot show contamination.
                                    if _pk_active >= 2:
                                        unwrapped_model._unsloth_seq_packing_nograd_verified_T = max(
                                            _pk_vT,
                                            _unsloth_seq_packing_trusted_bound(unwrapped_model, _pk_T),
                                        )
                                        unwrapped_model._unsloth_seq_packing_nograd_verified_seg = max(
                                            _pk_vS,
                                            _unsloth_seq_packing_trusted_bound(
                                                unwrapped_model, _pk_maxseg
                                            ),
                                        )
                                    _pk_ok = True
                                    _pk_use = True
                                else:
                                    _pk_use = False
                                    # A verified layout survives one narrow bf16 outlier; this batch still falls back.
                                    _pk_vd = _unsloth_seq_packing_verify_verdict(
                                        unwrapped_model, "nograd", _pk_diff, _pk_result, _pk_ref, _pk_cm
                                    )
                                    if _pk_vd == "skip":
                                        pass
                                    elif _pk_vd == "kill":
                                        # Contamination (attention ignores the packed mask): disable packing.
                                        unwrapped_model._unsloth_seq_packing_nograd_ok = False
                                    else:
                                        # Likely a length boundary (LongRoPE): mark unsafe, keep smaller shapes.
                                        unwrapped_model._unsloth_seq_packing_nograd_unsafe_T = (
                                            _pk_T if _pk_unsafe is None else min(_pk_unsafe, _pk_T)
                                        )
                                    if UNSLOTH_ENABLE_LOGGING:
                                        print(
                                            f"[Unsloth] GRPO seq-packing (no-grad) fell back at T={_pk_T} (diff={_pk_diff:.3f})",
                                            flush = True,
                                        )
                    except Exception as _pk_err:
                        from unsloth.out_of_memory import is_out_of_memory

                        _pk_hidden = None
                        _pk_sel = None
                        _pk_result = None
                        _pk_use = False
                        if is_out_of_memory(_pk_err):
                            torch.cuda.empty_cache()
                        if is_out_of_memory(_pk_err) and _pk_in_packed and _pk_T is not None:
                            # An OOM here means this flattened length does not fit, not that packing is wrong: still pack smaller batches.
                            _pk_unsafe = getattr(
                                unwrapped_model, "_unsloth_seq_packing_nograd_unsafe_T", None
                            )
                            _pk_unsafe = _pk_T if _pk_unsafe is None else min(_pk_unsafe, _pk_T)
                            unwrapped_model._unsloth_seq_packing_nograd_unsafe_T = _pk_unsafe
                            if UNSLOTH_ENABLE_LOGGING:
                                print(
                                    f"[Unsloth] GRPO sequence-packing (no-grad) OOM at T={_pk_T}: packing capped below T={_pk_unsafe}, this batch uses the padded loop: {_pk_err!r}",
                                    flush = True,
                                )
                        else:
                            unwrapped_model._unsloth_seq_packing_nograd_ok = False
                            if UNSLOTH_ENABLE_LOGGING:
                                print(
                                    f"[Unsloth] GRPO sequence-packing (no-grad) disabled (fell back to padded): {_pk_err!r}",
                                    flush = True,
                                )
                # Verify the untrusted PG result against the packed result over the completion mask before trusting it.
                if _pg_forward_fn is not None and not _pg_use:
                    if _pk_use and _pk_result is not None:
                        try:
                            # Deferred PG forward, run only now that the packed reference exists.
                            _pg_result = _pg_forward_fn()
                            _pg_W2 = logits_to_keep + max_left_pad
                            _pg_cm = create_completion_attention_mask(
                                input_ids[:, -_pg_W2:],
                                left_pad_tokens_per_prompt,
                                max_left_pad,
                                self.processing_class.pad_token_id,
                            ).float()
                            _pg_a = _pg_result[:, -_pg_W2:].float()
                            _pg_b = _pk_result[:, -_pg_W2:].float()
                            _pg_diff = float(((_pg_a - _pg_b).abs() * _pg_cm).max())
                            if UNSLOTH_ENABLE_LOGGING:
                                print(
                                    f"[Unsloth] GRPO PrefixGrouper (no-grad) verify: sig={_pg_layout.signature} "
                                    f"shared-prefix vs full-row-packed max|d|={_pg_diff:.4f}",
                                    flush = True,
                                )
                            if _pg_diff < _pg_tol_ok() or _unsloth_seq_packing_moe_noise(
                                unwrapped_model, _pg_a, _pg_b, _pg_cm
                            ):
                                _pg_v = getattr(
                                    unwrapped_model, "_unsloth_prefix_grouper_nograd_verified", None
                                )
                                if not isinstance(_pg_v, dict):
                                    _pg_v = {}
                                # Power-of-two envelope: an exact max of sampled lengths would re-verify nearly every step.
                                _pg_vT = 1 << (int(_pg_layout.flat_ids.shape[1]) - 1).bit_length()
                                _pg_vS = 1 << int(_pg_layout.position_ids.max()).bit_length()
                                _pg_old = _pg_v.get(_pg_layout.signature, (0, 0))
                                _pg_v[_pg_layout.signature] = (
                                    max(_pg_vT, _pg_old[0]),
                                    max(_pg_vS, _pg_old[1]),
                                )
                                unwrapped_model._unsloth_prefix_grouper_nograd_verified = _pg_v
                                _pg_use = True
                            else:
                                _pg_u = getattr(
                                    unwrapped_model, "_unsloth_prefix_grouper_nograd_unsafe", None
                                )
                                if _pg_u is None:
                                    _pg_u = set()
                                # Kill only never-verified signatures; later mismatches are bf16 tail (1-4 nats at T ~ 20k), so fall back per batch.
                                _pg_v = getattr(
                                    unwrapped_model, "_unsloth_prefix_grouper_nograd_verified", None
                                )
                                if _pg_diff >= _PG_TOL_KILL and _pg_layout.signature not in (
                                    _pg_v if isinstance(_pg_v, dict) else {}
                                ):
                                    _pg_u.add(_pg_layout.signature)
                                    unwrapped_model._unsloth_prefix_grouper_nograd_unsafe = _pg_u
                                _pg_use = False
                        except Exception as _pg_err3:
                            from unsloth.out_of_memory import is_out_of_memory

                            _pg_result = None
                            _pg_use = False
                            if is_out_of_memory(_pg_err3):
                                torch.cuda.empty_cache()
                            os.environ["UNSLOTH_RETURN_HIDDEN_STATES"] = (
                                "0" if _unsloth_head_hooked else "1"
                            )
                            if UNSLOTH_ENABLE_LOGGING:
                                print(
                                    f"[Unsloth] GRPO PrefixGrouper (no-grad) verify failed (fell back to packed): {_pg_err3!r}",
                                    flush = True,
                                )
                    # Without a packed reference PrefixGrouper cannot be verified, so fall back.

                if _pg_use and _pg_result is not None:
                    logprobs = _pg_result
                    zipped_inputs = []
                elif _pk_use and _pk_result is not None:
                    logprobs = _pk_result
                    zipped_inputs = []
                else:
                    _pk_hidden = _pk_sel = _pk_result = _pk_ref = None
                    # Also frees the deferred forward bound to a declined PrefixGrouper layout.
                    _pg_layout = _pg_forward_fn = None
                    # Index buffers of a declined packed batch would otherwise live through the padded loop.
                    _pk_keep = _pk_len = _pk_flat = _pk_pos = _pk_cmask = None
                    _pk_csum = _pk_target = _pk_bctgt = None
                    _pk_nz_idx = _pk_within = _pk_cstart = _pk_ctgt = _pk_tgt = _pk_ids = _pk_cm = None

                with torch.no_grad():
                    for (
                        input_ids_chunk,
                        attention_mask_chunk,
                        vision_chunk,
                    ) in zipped_inputs:
                        with torch.amp.autocast(
                            device_type = DEVICE_TYPE_TORCH,
                            dtype = self._autocast_dtype,
                            enabled = getattr(self, "_autocast_enabled", True),
                        ):
                            if pixel_values is None:
                                outputs = unwrapped_model(
                                    input_ids = input_ids_chunk,
                                    attention_mask = attention_mask_chunk,
                                    **vision_chunk,
                                )

                                logits_chunk = outputs.logits
                                del outputs

                                completion_input_ids_chunk = input_ids_chunk[
                                    :, -(logits_to_keep + max_left_pad) :
                                ]
                                logits_chunk = logits_chunk[
                                    :, -(logits_to_keep + max_left_pad + 1) :, :
                                ]
                                logits_chunk = logits_chunk[:, :-1, :]
                                if _sampling_support is not None:
                                    _sampling_support.grid(
                                        sum(_x.shape[0] for _x in all_logprobs_list),
                                        completion_input_ids_chunk.shape,
                                    )
                                # Logits mean the model forward already applied scaling/softcapping.
                                if _unsloth_grpo_returns_hidden_states(
                                    unwrapped_model, logits_chunk, lm_head
                                ):
                                    logprobs_chunk = chunked_hidden_states_selective_log_softmax(
                                        logits_chunk,
                                        lm_head,
                                        completion_input_ids_chunk,
                                        chunks = input_ids_chunk.shape[0] * multiplier,
                                        logit_scale_multiply = logit_scale_multiply,
                                        logit_scale_divide = logit_scale_divide,
                                        logit_softcapping = logit_softcapping,
                                        temperature = temperature,
                                    )
                                else:
                                    logprobs_chunk = chunked_selective_log_softmax(
                                        logits_chunk,
                                        completion_input_ids_chunk,
                                        temperature,
                                        input_ids_chunk.shape[0] * multiplier,
                                    )
                            else:
                                # VLMs skip the optimized path in models/, so they never hit the Flash Attn left-padding issue.
                                outputs = unwrapped_model(
                                    input_ids = input_ids_chunk,
                                    attention_mask = attention_mask_chunk,
                                    logits_to_keep = logits_to_keep + 1,
                                    **vision_chunk,
                                )

                                logits_chunk = outputs.logits
                                del outputs

                                logits_chunk = logits_chunk[:, :-1, :]
                                completion_input_ids_chunk = input_ids_chunk[:, -logits_to_keep:]
                                if _sampling_support is not None:
                                    _sampling_support.grid(
                                        sum(_x.shape[0] for _x in all_logprobs_list),
                                        completion_input_ids_chunk.shape,
                                    )
                                # Logits mean the model forward already applied scaling/softcapping.
                                if _unsloth_grpo_returns_hidden_states(
                                    unwrapped_model, logits_chunk, lm_head
                                ):
                                    logprobs_chunk = chunked_hidden_states_selective_log_softmax(
                                        logits_chunk,
                                        lm_head,
                                        completion_input_ids_chunk,
                                        chunks = input_ids_chunk.shape[0] * multiplier,
                                        logit_scale_multiply = logit_scale_multiply,
                                        logit_scale_divide = logit_scale_divide,
                                        logit_softcapping = logit_softcapping,
                                        temperature = temperature,
                                    )
                                else:
                                    logprobs_chunk = chunked_selective_log_softmax(
                                        logits_chunk,
                                        completion_input_ids_chunk,
                                        temperature,
                                    )
                        # This chunk's logits or hidden states must not live through the next chunk's forward.
                        del logits_chunk, completion_input_ids_chunk
                        # Avoids a race with GPT OSS offload_embbed=True.
                        device_synchronize()
                        all_logprobs_list.append(logprobs_chunk)
                    if logprobs is None:
                        logprobs = torch.cat(all_logprobs_list, dim = 0)

                    entropies = None

            finally:
                if _unsloth_prior_hidden_states is None:
                    os.environ.pop('UNSLOTH_RETURN_HIDDEN_STATES', None)
                else:
                    os.environ['UNSLOTH_RETURN_HIDDEN_STATES'] = _unsloth_prior_hidden_states
            os.environ["UNSLOTH_RETURN_HIDDEN_STATES"] = "0"
            # Always None: router aux loss opt-in is rejected at trainer init. Kept for the 3-tuple of TRL >= 1.7.0.
            aux_loss = None
            return logprobs.detach(), entropies  # logps, entropies
            # transformers <= 4.48 does not support logits_to_keep; see huggingface/trl#2770.

    def _fix_param_name_to_vllm(self, name, extra_prefixes: Optional[list[str]] = None):
        extra_prefixes = extra_prefixes or []
        prefixes = ["_checkpoint_wrapped_module."] + extra_prefixes
        for prefix in prefixes:
            name = name.replace(prefix, "")
        return name

    def _sync_fsdp1_params_to_vllm(self, module: nn.Module, prefix: str = "", visited=None):
        """Memory-efficient post-order traversal of FSDP modules to extract full parameters and sync with vLLM."""
        # For FSDP1, we need to recurse into children and also use summon_full_params
        if visited is None:
            visited = set()
        for child_name, child_module in module.named_children():
            child_prefix = f"{prefix}.{child_name}" if prefix else child_name
            self._sync_fsdp1_params_to_vllm(
                child_module, prefix=child_prefix, visited=visited
            )  # recurse into the child

        if isinstance(module, FSDP):
            with FSDP.summon_full_params(module, recurse=False, writeback=False):
                for param_name, param in module.named_parameters():
                    full_name = f"{prefix}.{param_name}" if prefix else param_name
                    full_name = self._fix_param_name_to_vllm(full_name, extra_prefixes=["_fsdp_wrapped_module."])

                    if full_name in visited:
                        continue  # skip FSDP subtrees already traversed
                    visited.add(full_name)

                    if self.vllm_mode == "server" and self.accelerator.is_main_process:
                        self.vllm_client.update_named_param(full_name, param.data)
                    elif self.vllm_mode == "colocate":
                        llm_model = self.llm.llm_engine.model_executor.driver_worker.model_runner.model
                        llm_model.load_weights([(full_name, param.data)])

    def _sync_fsdp2_params_to_vllm(self, module: nn.Module):
        # For FSDP2, module.state_dict() already covers all parameters, so no need for recursion
        for name, param in module.state_dict().items():
            if param.is_cpu:
                param = param.to(torch.device("cuda"))
            param = param.full_tensor()

            if self.vllm_mode == "server" and self.accelerator.is_main_process:
                self.vllm_client.update_named_param(name, param)
            elif self.vllm_mode == "colocate":
                llm_model = self.llm.llm_engine.model_executor.driver_worker.model_runner.model
                llm_model.load_weights([(name, param)])

    @profiling_decorator
    def _move_model_to_vllm(self):
        if getattr(getattr(self, 'llm', None), 'shared_weights', False):
            return None
        from unsloth.models.rl_replacements import _unsloth_vllm_sync_kind_cached
        _unsloth_vllm_sync_kind_cached(self)
        if self._unsloth_vllm_sync_kind == 'skip':
            return None
        if self._unsloth_vllm_sync_kind == 'peft_merged':
            from unsloth.models.rl_replacements import _unsloth_vllm_sync_peft_merged
            return _unsloth_vllm_sync_peft_merged(self)
        # For DeepSpeed ZeRO-3 and FSDP, we need to gather all parameters before operations
        deepspeed_plugin = self.accelerator.state.deepspeed_plugin
        zero_stage_3 = deepspeed_plugin is not None and deepspeed_plugin.zero_stage == 3
        if zero_stage_3:
            import deepspeed

            gather_if_zero3 = deepspeed.zero.GatheredParameters
        else:
            gather_if_zero3 = nullcontext

        if is_peft_model(self.model):
            # With PEFT and FSDP/DeepSpeed ZeRO Stage 3, we must gather the full model at once before merging, as
            # merging adapters in a sharded manner is not supported.
            # TODO: does this work with FSDP?
            with gather_if_zero3(list(self.model.parameters())):
                self.model.merge_adapter()

                # Update vLLM weights while parameters are gathered
                if self.is_fsdp_enabled:  # note if using FSDP, gather_if_zero3 is nullcontext
                    # Update vLLM weights while parameters are gathered
                    # For PEFT with FSDP we need to use the memory efficient post-order traversal
                    fsdp_plugin = getattr(self.accelerator.state, "fsdp_plugin", None)
                    fsdp_version = getattr(fsdp_plugin, "fsdp_version", 1) if fsdp_plugin else 1
                    if fsdp_version == 1:
                        self._sync_fsdp1_params_to_vllm(
                            self.model
                        )  # use memory-efficient post-order traversal for FSDP
                    elif fsdp_version == 2:
                        self._sync_fsdp2_params_to_vllm(self.model)
                else:
                    # DeepSpeed ZeRO-3 with PEFT
                    for name, param in self.model.named_parameters():
                        # When using PEFT, we need to recover the original parameter name and discard some parameters
                        name = name.removeprefix("base_model.model.").replace(".base_layer", "")
                        if self.model.prefix in name:
                            continue
                        # When module to save, remove its prefix and discard the original module
                        if "original_module" in name:
                            continue
                        name = self._fix_param_name_to_vllm(name, extra_prefixes=["modules_to_save.default."])

                        if self.vllm_mode == "server" and self.accelerator.is_main_process:
                            self.vllm_client.update_named_param(name, param.data)
                        elif self.vllm_mode == "colocate":
                            llm_model = self.llm.llm_engine.model_executor.driver_worker.model_runner.model
                            llm_model.load_weights([(name, param.data)])
                # Unmerge adapters while parameters are still gathered
                self.model.unmerge_adapter()
                # Parameters will automatically be repartitioned when exiting the context
        else:
            # For non-PEFT models, simply gather (if needed) and update each parameter individually.
            if self.is_fsdp_enabled:
                fsdp_plugin = getattr(self.accelerator.state, "fsdp_plugin", None)
                fsdp_version = getattr(fsdp_plugin, "fsdp_version", 1) if fsdp_plugin else 1
                if fsdp_version == 1:
                    self._sync_fsdp1_params_to_vllm(self.model)  # use memory-efficient post-order traversal for FSDP
                elif fsdp_version == 2:
                    self._sync_fsdp2_params_to_vllm(self.model)
            else:
                for name, param in self.model.named_parameters():
                    name = self._fix_param_name_to_vllm(name)
                    with gather_if_zero3([param]):
                        if self.vllm_mode == "server" and self.accelerator.is_main_process:
                            self.vllm_client.update_named_param(name, param.data)
                        elif self.vllm_mode == "colocate":
                            llm_model = self.llm.llm_engine.model_executor.driver_worker.model_runner.model
                            llm_model.load_weights([(name, param.data)])

        # Reset cache on vLLM
        if self.vllm_mode == "server" and self.accelerator.is_main_process:
            self.vllm_client.reset_prefix_cache()
        elif self.vllm_mode == "colocate":
            self.llm.reset_prefix_cache()

    @profiling_decorator
    def _prepare_inputs(
        self, generation_batch: dict[str, Union[torch.Tensor, Any]]
    ) -> dict[str, Union[torch.Tensor, Any]]:
        # Prepares inputs for model training/evaluation by managing completion generation and batch handling.
        # During training:
        #   - Receives the local generation batch (Per-GPU batch size × steps per generation)
        #     from the modified training dataloader instead of the standard local batch
        #   - Generates completions once for the entire generation batch and splits it into batches of size
        #     `per_device_train_batch_size`
        #   - Buffers these completions and returns the appropriate slice for the current accumulation step
        #   - Optimizes by regenerating completions only periodically (every steps_per_generation * num_iterations)
        # During evaluation:
        #   - The input is treated as a standard local batch (no accumulation, no multiple iterations)
        #   - Completions are generated for each batch without buffering or reuse
        # Returns a single local batch in both cases.

        mode = "train" if self.model.training else "eval"
        if mode == "train":
            generate_every = self.args.steps_per_generation * self.num_iterations
            if self._buffered_inputs is None and not self.args.ignore_data_skip:
                self._step = self.state.global_step * self.args.gradient_accumulation_steps
            if self._step % generate_every == 0 or self._buffered_inputs is None:
                # self._buffered_inputs=None can occur when resuming from a checkpoint
                generation_batch = self._generate_and_score_completions(generation_batch)
                generation_batch = split_pixel_values_by_grid(generation_batch)
                generation_batch = _unsloth_grpo_split_vision_by_sample(generation_batch)
                _unsloth_own_rng = _unsloth_shuffle_like_peers(self)

                try: generation_batch = shuffle_sequence_dict(generation_batch)

                except: pass
                if _unsloth_own_rng is not None: torch.set_rng_state(_unsloth_own_rng)
                generation_batches = split_tensor_dict(generation_batch, self.args.steps_per_generation)
                self._buffered_inputs = [_unsloth_grpo_unsplit_vision(unsplit_pixel_values_by_grid(batch)) for batch in generation_batches]
            inputs = self._buffered_inputs[self._step % self.args.steps_per_generation]
            self._step += 1
        else:
            # In evaluation, there is neither batch grouping for generation, nor multiple iterations, hence
            # local generation batch == local eval batch
            inputs = self._generate_and_score_completions(generation_batch)
        return inputs

    @profiling_decorator
    def _calculate_rewards(self, inputs, prompts, completions, completion_ids_list):
        device = self.accelerator.device
        rewards_per_func = torch.zeros(len(prompts), len(self.reward_funcs), device=device)

        # Repeat all input columns (but "prompt", "completion", and "completion_ids") to match the num of generations
        keys = [key for key in inputs[0] if key not in ["prompt", "completion", "completion_ids"]]
        reward_kwargs = {key: [example[key] for example in inputs] for key in keys}

        # This allows for dynamic reward shaping based on training progress.
        reward_kwargs["trainer_state"] = self.state

        for i, (reward_func, reward_processing_class, reward_func_name) in enumerate(
            zip(self.reward_funcs, self.reward_processing_classes, self.reward_func_names)
        ):
            with profiling_context(self, reward_func_name):
                if isinstance(reward_func, nn.Module):  # Module (no PretrainedModel) for compat with compiled models
                    if is_conversational(inputs[0]):
                        messages = [{"messages": p + c} for p, c in zip(prompts, completions)]
                        texts = [apply_chat_template(x, reward_processing_class)["text"] for x in messages]
                    else:
                        texts = [p + c for p, c in zip(prompts, completions)]
                    reward_inputs = reward_processing_class(
                        text=texts, return_tensors="pt", padding=True, padding_side="right", add_special_tokens=False
                    )
                    reward_inputs = super()._prepare_inputs(reward_inputs)
                    with torch.inference_mode():
                        rewards_per_func[:, i] = reward_func(**reward_inputs).logits[:, 0]  # Shape (B*G,)
                else:
                    output_reward_func = reward_func(
                        prompts=prompts, completions=completions, completion_ids=completion_ids_list, **reward_kwargs
                    )
                    # Convert None values to NaN
                    output_reward_func = [reward if reward is not None else torch.nan for reward in output_reward_func]

                    rewards_per_func[:, i] = torch.tensor(output_reward_func, dtype=torch.float32, device=device)

        # If all reward functions return None for a given row, issue a detailed warning
        if torch.isnan(rewards_per_func).all(dim=1).any():
            nan_row_idx = torch.isnan(rewards_per_func).all(dim=1).nonzero(as_tuple=True)[0][0]
            row_reward_kwargs = {
                key: value[nan_row_idx] for key, value in reward_kwargs.items() if key != "trainer_state"
            }
            row_reward_kwargs["prompt"] = prompts[nan_row_idx]
            row_reward_kwargs["completion"] = completions[nan_row_idx]
            logger.warning(
                f"All reward functions returned None for the following kwargs:\n{row_reward_kwargs}\n"
                "Please ensure that at least one reward function returns a valid reward."
            )

        # Gather the reward per function: this part is crucial, because the rewards are normalized per group and the
        # completions may be distributed across processes
        rewards_per_func = _unsloth_rollout_share(self, gather(rewards_per_func))
        return rewards_per_func

    def _generate_and_score_completions(
        self, inputs: list[dict[str, Union[torch.Tensor, Any]]]
    ) -> dict[str, Union[torch.Tensor, Any]]:
        _unsloth_follow_trainer_temperature(self)
        _unsloth_npr_keys = _unsloth_grpo_npr_row_keys(inputs)
        try:
            from unsloth_zoo.vllm_utils import set_vllm_untruncated_logprobs as _unsloth_untruncated
            import unsloth_zoo.rl_replacements as _unsloth_zoo_rl
            _unsloth_needs_mask = getattr(_unsloth_zoo_rl, 'grpo_rollouts_need_sampling_mask', None)
            _unsloth_llm = getattr(self, 'llm', None) or getattr(getattr(self, 'vllm_generation', None), 'llm', None)
            self._unsloth_vllm_untruncated_logprobs = bool(_unsloth_untruncated(
                bool(getattr(self, 'use_vllm', False))
                and bool(getattr(self, 'vllm_importance_sampling_correction', False))
                and _unsloth_llm is not None
                and not (_unsloth_needs_mask is not None and _unsloth_needs_mask(self)),
                _unsloth_llm,
            ))
        except Exception:
            self._unsloth_vllm_untruncated_logprobs = False
        _unsloth_reject_grpo_image_list(inputs, self)
        device = self.accelerator.device
        mode = "train" if self.model.training else "eval"

        prompts = [x["prompt"] for x in inputs]
        # Unsloth: Extract per-sample chat_template_kwargs before metadata is lost
        _ct_ = getattr(self.processing_class, 'chat_template', None) or ''
        _sk_ = {'prompt', 'chosen', 'rejected', 'completion', 'messages', 'label',
                'images', 'image', 'videos', 'video', 'audios', 'audio'}
        self._unsloth_batch_chat_kwargs = []
        for _inp_ in inputs:
            _kw_ = {}
            if isinstance(_inp_, dict):
                for _k_ in _inp_.keys() - _sk_:
                    if _k_ in _ct_ and _k_ != 'tools' and isinstance(_inp_[_k_], str):
                        _kw_[_k_] = _inp_[_k_]
                if 'tools' in _ct_ and _unsloth_row_tools(_inp_.get('tools')):
                    _kw_['tools'] = _unsloth_row_tools(_inp_['tools'])
                _kw_.update(_unsloth_row_template_options(_inp_, _ct_))
            self._unsloth_batch_chat_kwargs.append(_kw_)
        prompts = _unsloth_grpo_clean_video_prompts(prompts, self)

        self._unsloth_batch_tools = _unsloth_grpo_batch_tools(inputs)

        # We don't yet support visual reward models/function, so we keep a copy of the original text-only prompts for
        # later use in the reward computation. If images are present, we insert {"type": "image"} as required by the
        # VLM chat template.
        original_prompts = copy.deepcopy(prompts)

        # If the prompts are conversational and the inputs contain images, we need to convert the prompts from
        # [{"role": "user", "content": "What color is the sky?"}] to
        # [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": "What color is the sky?"}]}]
        kwargs = {}
        has_images = "image" in inputs[0]
        if has_images:
            images = [example.get("image") for example in inputs]
            kwargs = {"images": [_unsloth_grpo_image_cell(img) or [] for img in images]}
            if kwargs.get("images") and all(
                _unsloth_cell == [] for _unsloth_cell in kwargs["images"]
            ):
                kwargs = {}
                has_images = False
            for prompt, _unsloth_cell in zip(prompts, kwargs.get("images", [])):
                if isinstance(prompt, list):  # i.e., when using conversational data
                    prepare_multimodal_messages(
                        prompt, num_images=len(_unsloth_cell) if _unsloth_cell else 0
                    )

        
        _chat_template_ = getattr(self.processing_class, "chat_template", None)
        if _chat_template_ is None: _chat_template_ = ""
        _supported_keys_ = set(("prompt", "chosen", "rejected", "completion", "messages", "label"))
        _batch_chat_kwargs_ = getattr(self, "_unsloth_batch_chat_kwargs", None)

        prompts_text = []
        for _idx_, _example_ in enumerate(inputs):
            _tokenizer_kwargs_ = {}
            if type(_example_) is not dict:
                _example_ = {"prompt": _example_}
            _left_keys_ = _example_.keys() - _supported_keys_
            for k in _left_keys_:
                if k in _chat_template_:
                    v = _unsloth_row_tools(_example_[k]) if k == "tools" else _example_[k]
                    if type(v) is str or (k == "tools" and v):
                        _tokenizer_kwargs_[k] = v
            if _batch_chat_kwargs_ is not None and _idx_ < len(_batch_chat_kwargs_):
                _tokenizer_kwargs_.update(_batch_chat_kwargs_[_idx_])
            # TRL before 0.26 refuses a prompt that ends on a tool result; later TRL answers it like a user turn.
            if is_conversational(_example_) and _example_["prompt"][-1]["role"] == "tool":
                _x_ = self.processing_class.apply_chat_template(
                    _example_["prompt"], tokenize=False, add_generation_prompt=True, **_tokenizer_kwargs_
                )
            else:
                _x_ = maybe_apply_chat_template(_example_, self.processing_class, **_tokenizer_kwargs_)["prompt"]
            prompts_text.append(_x_)
        prompt_inputs = self.processing_class(
            text=prompts_text,
            return_tensors="pt",
            padding=True,
            padding_side="left",
            add_special_tokens=False,
            **kwargs,
        )
        prompt_inputs = super()._prepare_inputs(prompt_inputs)
        prompt_ids, prompt_mask = prompt_inputs["input_ids"], prompt_inputs["attention_mask"]
        if self.max_prompt_length is not None:
            # If max_prompt_length is set, we trim the prompt to keep only the last `max_prompt_length` tokens.
            # Then we decode those tokens back into text. We manually remove leading pad tokens from the decoded text,
            # because we can't use `skip_special_tokens=True` (some special tokens are still needed for generation).
            protected = [
                getattr(self, "image_token_id", None),
                getattr(self, "vision_start_token_id", None),
                getattr(self, "vision_end_token_id", None),
            ]
            protected = [token for token in protected if token is not None]
            prompt_ids, prompt_mask = truncate_with_protected_tokens(
                prompt_ids, prompt_mask, self.max_prompt_length, protected
            )

            prompts_text = [re.sub(rf"^({re.escape(self.pad_token)})+", "", text) for text in prompts_text]

            # The chat template inserts a single image token into the prompt text. However, when this text is later
            # tokenized, the single image token string is expanded into multiple image token IDs, depending on the
            # image size. Since we're detokenizing here, we may see repeated image tokens in the decoded text. We
            # collapse them back into a single token string to match the original template.
            if self.image_token is not None:
                prompts_text = [
                    re.sub(rf"({re.escape(self.image_token)})+", self.image_token, text) for text in prompts_text
                ]
        # Generate completions using either vLLM or regular generation
        if self.use_vllm:
            if self.vllm_mode == "colocate" and self.args.vllm_enable_sleep_mode:
                # wake up colocated vLLM instances if needed
                torch.cuda.empty_cache()  # required to avoid OOM in some cases
                self.llm.wake_up()

            # First, update the vLLM weights if needed
            if self.state.global_step != self._last_loaded_step:
                self._move_model_to_vllm()
                self._last_loaded_step = self.state.global_step

            # Generate completions using vLLM: gather all prompts and use them in a single call in the main process
            if self.vllm_mode == "server":
                all_prompts_text = gather_object(prompts_text)
                if has_images:
                    all_images = gather_object(images)

                if self.accelerator.is_main_process:
                    # Since 'prompts' contains 'num_generations' duplicates, we first take unique prompts, and generate
                    # num_generations outputs for each one. This is faster than generating outputs for each duplicate
                    # prompt individually.
                    ordered_set_of_prompts = all_prompts_text[:: self.num_generations]

                    if has_images:
                        ordered_set_of_images = all_images[:: self.num_generations]
                    else:
                        ordered_set_of_images = None

                    with profiling_context(self, "vLLM.generate"):
                        output = self.vllm_client.generate(
                            prompts=ordered_set_of_prompts,
                            images=ordered_set_of_images,
                            n=self.num_generations,
                            repetition_penalty=self.repetition_penalty,
                            temperature=self.temperature,
                            top_p=self.top_p,
                            top_k=-1 if self.top_k is None else self.top_k,
                            min_p=0.0 if self.min_p is None else self.min_p,
                            max_tokens=self.max_completion_length,
                            guided_decoding_regex=self.guided_decoding_regex,
                            generation_kwargs=self.args.generation_kwargs,
                        )
                        payload = (output["completion_ids"], output["logprobs"])
                else:
                    payload = None

                # Broadcast the completions from the main process to all processes, ensuring each process receives its corresponding slice.
                obj_list = [payload]
                broadcast_object_list(obj_list, from_process=0)
                completion_ids, all_logprobs = obj_list[0]

                process_slice = slice(
                    self.accelerator.process_index * len(prompts),
                    (self.accelerator.process_index + 1) * len(prompts),
                )
                completion_ids = completion_ids[process_slice]
                all_logprobs = all_logprobs[process_slice]

            # Generate completions using colocated vLLM instances: each device holds vLLM copy and work on their own batch of prompts
            elif self.vllm_mode == "colocate":
                if self.guided_decoding_regex:
                    guided_decoding = GuidedDecodingParams(regex=self.guided_decoding_regex)
                else:
                    guided_decoding = None

                generation_kwargs = {
                    "n": 1,  # vLLM on each GPU generates only 1 in colocate mode
                    "repetition_penalty": self.repetition_penalty,
                    "temperature": self.temperature,
                    "top_p": self.top_p,
                    "top_k": -1 if self.top_k is None else self.top_k,
                    "min_p": 0.0 if self.min_p is None else self.min_p,
                    "max_tokens": self.max_completion_length,
                    "guided_decoding": guided_decoding,
                    "logprobs": 0,  # only return the logprob of the generated token
                }
                if self.args.generation_kwargs is not None:
                    generation_kwargs.update(self.args.generation_kwargs)
                sampling_params = SamplingParams(**grpo_update_SamplingParams(SamplingParams, generation_kwargs, getattr(self.args, 'vllm_sampling_params', None)))

                if self.vllm_tensor_parallel_size > 1:
                    # Gather prompts from all ranks in the TP group and flatten.
                    # Each rank starts with its own prompts; after gathering, all ranks see the full group set.
                    orig_size = len(prompts_text)
                    gathered_prompts = [None for _ in range(self.vllm_tensor_parallel_size)]
                    torch.distributed.all_gather_object(gathered_prompts, prompts_text, group=self.tp_group)
                    all_prompts_text = [p for sublist in gathered_prompts for p in sublist]

                    if has_images:
                        gathered_images = [None for _ in range(self.vllm_tensor_parallel_size)]
                        torch.distributed.all_gather_object(gathered_images, images, group=self.tp_group)
                        all_images = [img for sublist in gathered_images for img in sublist]
                    else:
                        all_images = None
                else:
                    all_prompts_text = prompts_text
                    all_images = images if has_images else None

                if has_images and all_images:
                    vllm_inputs = []
                    for prompt, image in zip(all_prompts_text, all_images):
                        if image is not None:
                            vllm_inputs.append({"prompt": prompt, "multi_modal_data": {"image": image}})
                        else:
                            vllm_inputs.append(prompt)
                else:
                    vllm_inputs = all_prompts_text

                with profiling_context(self, "vLLM.generate"):
                    all_outputs = self.llm.generate(vllm_inputs, sampling_params=sampling_params, use_tqdm=False, lora_request = self.model.load_lora('grpo_trainer_lora_model', load_tensors = True) if getattr(self.llm, 'shared_weights', False) else None)

                completion_ids = [output.token_ids for outputs in all_outputs for output in outputs.outputs]
                all_logprobs = [
                    [sanitize_logprob(next(iter(logprob.values()))) for logprob in output.logprobs]
                    for outputs in all_outputs
                    for output in outputs.outputs
                ]

                if self.vllm_tensor_parallel_size > 1:
                    # Slice completions for this rank within its TP group.
                    # Each rank generates all outputs — we keep only our share.
                    local_rank_in_group = torch.distributed.get_rank(group=self.tp_group)
                    tp_slice = slice(local_rank_in_group * orig_size, (local_rank_in_group + 1) * orig_size)
                    completion_ids = completion_ids[tp_slice]
                    all_logprobs = all_logprobs[tp_slice]

                if self.args.vllm_enable_sleep_mode:
                    self.llm.sleep(level=1)

            # Pad the completions, and concatenate them with the prompts
            completion_ids = [torch.tensor(ids, device=device) for ids in completion_ids]
            completion_ids = pad(completion_ids, padding_value=self.pad_token_id)
            prompt_completion_ids = torch.cat([prompt_ids, completion_ids], dim=1)
            sampling_per_token_logps = [
                torch.tensor(logprobs, device=device, dtype=torch.float32) for logprobs in all_logprobs
            ]
            sampling_per_token_logps = pad(sampling_per_token_logps, padding_value=0.0)

        elif self.use_transformers_paged:
            # Re-process inputs for paged generation if needed
            # Note: images are already validated and preprocessed above
            paged_prompt_inputs = self.processing_class(text=prompts_text, **kwargs)
            previous_attn = self.model_wrapped.config._attn_implementation

            if is_flash_attn_2_available():
                self.model_wrapped.config._attn_implementation = "paged_attention"
            else:
                self.model_wrapped.config._attn_implementation = "sdpa_paged"
            with (
                profiling_context(self, "transformers.generate_batch"),
                unwrap_model_for_generation(
                    self.model_wrapped, self.accelerator, gather_deepspeed3_params=self.args.ds3_gather_for_generation
                ) as unwrapped_model,
                torch.no_grad(),
                FSDP.summon_full_params(self.model_wrapped, recurse=False) if self.is_fsdp_enabled else nullcontext(),
            ):
                # Cast to the appropriate dtype based on training configuration
                if self.args.bf16:
                    unwrapped_model.to(torch.bfloat16)
                elif self.args.fp16:
                    unwrapped_model.to(torch.float16)
                with torch.inference_mode():
                    all_outputs = unwrapped_model.generate_batch(
                        paged_prompt_inputs.input_ids, generation_config=self.generation_config, progress_bar=False
                    )
            completion_ids = [output.generated_tokens for output in all_outputs.values()]
            completion_ids = [torch.tensor(ids, device=device) for ids in completion_ids]
            completion_ids = pad(completion_ids, padding_value=self.pad_token_id, padding_side="right")
            prompt_ids = [torch.tensor(ids, device=device) for ids in paged_prompt_inputs.input_ids]
            prompt_ids = pad(prompt_ids, padding_value=self.pad_token_id, padding_side="left")
            prompt_completion_ids = torch.cat([prompt_ids, completion_ids], dim=1)
            # Restore the original attention implementation, training mode
            self.model_wrapped.config._attn_implementation = previous_attn
        else:
            # Regular generation path
            with (
                profiling_context(self, "transformers.generate"),
                unwrap_model_for_generation(
                    self.model_wrapped, self.accelerator, gather_deepspeed3_params=self.args.ds3_gather_for_generation
                ) as unwrapped_model,
                torch.no_grad(),
                FSDP.summon_full_params(self.model_wrapped, recurse=False) if self.is_fsdp_enabled else nullcontext(),
            ):
                prompt_inputs["input_ids"], prompt_inputs["attention_mask"] = prompt_ids, prompt_mask
                prompt_completion_ids = unwrapped_model.generate(
                    **prompt_inputs, generation_config=self.generation_config, disable_compile=True
                )
            # Compute prompt length and extract completion ids
            prompt_length = prompt_ids.size(1)
            prompt_ids = prompt_completion_ids[:, :prompt_length]
            completion_ids = prompt_completion_ids[:, prompt_length:]

        # Mask everything after the first EOS token
        is_eos = torch.isin(completion_ids, completion_ids.new_tensor(_unsloth_rollout_stop_ids(self, self)))
        eos_idx = torch.full((is_eos.size(0),), is_eos.size(1), dtype=torch.long, device=device)
        eos_idx[is_eos.any(dim=1)] = is_eos.int().argmax(dim=1)[is_eos.any(dim=1)]
        sequence_indices = torch.arange(is_eos.size(1), device=device).expand(is_eos.size(0), -1)
        completion_mask = (sequence_indices <= eos_idx.unsqueeze(1)).int()

        # Convert tensor to a list of lists of token IDs. This will be passed to the reward function, avoiding the need
        # to re-tokenize completions if the reward is computed from tokens.
        completion_ids_list = [row[mask_row].tolist() for row, mask_row in zip(completion_ids, completion_mask.bool())]

        # Sum along sequence dimension (dim=1) to get completion length per sequence, used for logging
        completion_lengths = completion_mask.sum(1)
        agg_completion_lengths = self.accelerator.gather(completion_lengths)
        num_items_in_batch = agg_completion_lengths.sum()  # this is required for the DAPO loss

        # If mask_truncated_completions is enabled, zero out truncated completions in completion_mask
        if self.mask_truncated_completions:
            truncated_completions = ~is_eos.any(dim=1)
            completion_mask = completion_mask * (~truncated_completions).unsqueeze(1).int()

        # Concatenate prompt_mask with completion_mask for logit computation
        attention_mask = torch.cat([prompt_mask, completion_mask], dim=1)  # (B, P+C)

        logits_to_keep = completion_ids.size(1)  # we only need to compute the logits for the completion tokens
        
        max_left_pad = None
        batch_size = self.args.per_device_train_batch_size if mode == "train" else self.args.per_device_eval_batch_size
        # Which name carries "this batch has images" moved twice, and at the bottom of the
        # declared window neither name exists: 0.20.0 through 0.23.1 bind has_images, 0.24.0
        # and up bind images, and 0.18.2 / 0.19.1 have no vision path at all, so every batch
        # there is text only. Probing has_images and falling back to images without a third
        # branch made the floor raise NameError out of the except handler and killed training.
        try:
            _unsloth_text_only = not has_images
        except NameError:
            try:
                _unsloth_text_only = images is None
            except NameError:
                _unsloth_text_only = True
        try:
            _unsloth_video_images = images
        except NameError:
            _unsloth_video_images = None
        try:
            _unsloth_video_prompts = prompts
        except NameError:
            _unsloth_video_prompts = []
        _unsloth_video_kwargs = _unsloth_grpo_video_inputs(
            self, _unsloth_video_prompts, _unsloth_video_images
        )
        if _unsloth_video_kwargs is not None:
            raise NotImplementedError(
                'Unsloth: video GRPO needs TRL 1.0 or newer: pip install trl==1.20.0'
            )
        if _unsloth_text_only:
            # Left pad prompt before calculation old and ref hidden states
            left_pad_tokens_per_prompt = calculate_pad_tokens_in_prompt(prompt_completion_ids, logits_to_keep, self.processing_class.pad_token_id)
            max_left_pad = torch.max(left_pad_tokens_per_prompt).item()
        # A plain transformers / PEFT model (not loaded through FastLanguageModel) has no for_training.
        if hasattr(self.model, 'for_training'):
            _use_gc = self.model._unsloth_gradient_checkpointing if hasattr(self.model, '_unsloth_gradient_checkpointing') else getattr(self.args, 'gradient_checkpointing', True)
            # Set up without checkpointing: it is still True here only when the config asked for it by name.
            if _use_gc is False: _use_gc = getattr(self.args, 'gradient_checkpointing', False)
            self.model.for_training(use_gradient_checkpointing=_use_gc)
            # Score held-out completions in the same mode as the loss, without disabling checkpointing.
            if mode == "eval":
                self.model.eval()
        _unsloth_legacy_vision = {}
        try:
            # Gated the way TRL 0.24.0 gates forward_kwargs ("if images is not None"): a text only
            # batch must forward nothing. Gemma 3's processor returns token_type_ids even with no
            # images, and both PrefixGrouper and sequence packing are keyed on that name being
            # absent, so copying it across would quietly cost a text run both fast paths.
            if has_images and images is not None:
                _unsloth_legacy_vision = _unsloth_grpo_vision_inputs(prompt_inputs)
                _unsloth_legacy_vision["num_images"] = [
                    len(_unsloth_cell) if _unsloth_cell else 0
                    for _unsloth_cell in (
                        _unsloth_grpo_image_cell(_unsloth_image) for _unsloth_image in images
                    )
                ]
                _unsloth_legacy_vision = {
                    _unsloth_key: _unsloth_value
                    for _unsloth_key, _unsloth_value in _unsloth_legacy_vision.items()
                    if _unsloth_value is not None
                }
            if _unsloth_legacy_vision.get("pixel_values", None) is None:
                # An image column whose cells are all empty: a text batch wearing one.
                _unsloth_legacy_vision.pop("token_type_ids", None)
                _unsloth_legacy_vision.pop("mm_token_type_ids", None)
            # TRL 0.24.0 extends these with zeros over the completion before the very same call
            # (grpo_trainer.py, "If token_type_ids are used, extend them with zeros"); 0.22.x-0.23.x
            # never forwarded them at all, so the processor's prompt length tensor would not fit a
            # prompt+completion forward. Only the prompt width is widened; every other width is
            # dropped rather than sent, including one that happens to equal prompt+completion, which
            # on these versions can only be an untruncated prompt whose tokens sit at the wrong
            # offsets after max_prompt_length moved them.
            for _unsloth_key in ("token_type_ids", "mm_token_type_ids"):
                _unsloth_ids = _unsloth_legacy_vision.get(_unsloth_key, None)
                if _unsloth_ids is None:
                    continue
                if (
                    getattr(_unsloth_ids, "ndim", 0) == 2
                    and _unsloth_ids.shape[0] == prompt_completion_ids.shape[0]
                    and _unsloth_ids.shape[1] == prompt_ids.shape[1]
                ):
                    _unsloth_legacy_vision[_unsloth_key] = torch.cat(
                        [_unsloth_ids, _unsloth_ids.new_zeros(completion_ids.shape)], dim = 1
                    )
                else:
                    _unsloth_legacy_vision.pop(_unsloth_key, None)
        except NameError:
            _unsloth_legacy_vision = {}

        with torch.no_grad():
            # If the generation and optimization steps are misaligned—i.e., if generation does not occur at the end of
            # a full optimizer step (when gradient_accumulation_steps is not a multiple of generate_every)—then the
            # samples may come from an earlier version of the model. In that case, we need to track old_per_token_logps
            # for importance sampling. If the steps are aligned, importance sampling isn't necessary and we set
            # old_per_token_logps to None.
            # When using vLLM, we always compute old_per_token_logps for importance sampling, it was shown that the
            # distribution mismatch between vLLM and the training model can be large and harm the training.
            generate_every = self.args.steps_per_generation * self.num_iterations  # generation frequency
            _unsloth_rollout_logps = locals().get('sampling_per_token_logps')
            _unsloth_rollout_old = _unsloth_grpo_rollout_logps_as_old(
                self, _unsloth_rollout_logps, completion_mask, locals().get('tool_mask'),
            )
            _unsloth_old_from_new = (not _unsloth_rollout_old) and _unsloth_grpo_old_logps_from_new(self)
            _unsloth_old_store = (not _unsloth_rollout_old) and (not _unsloth_old_from_new) and _unsloth_grpo_old_logps_store(self)
            if _unsloth_rollout_old or _unsloth_old_from_new or _unsloth_old_store:
                old_per_token_logps = None
            elif self.args.gradient_accumulation_steps % generate_every != 0 or (
                self.use_vllm and self.vllm_importance_sampling_correction
            ):
                old_per_token_logps, _ = self._get_per_token_logps_and_entropies(
                    self.model,
                    prompt_completion_ids,
                    attention_mask,
                    logits_to_keep,
                    batch_size,
                    **_unsloth_legacy_vision,
                )
            else:
                old_per_token_logps = None

            # Compute the importance sampling ratio when using vLLM, to correct for potential distribution mismatch
            if _unsloth_grpo_subclass_owner(self) is not None and self.use_vllm and self.vllm_importance_sampling_correction:
                importance_sampling_ratio = torch.exp(old_per_token_logps - sampling_per_token_logps)
                importance_sampling_ratio = torch.clamp(
                    importance_sampling_ratio, max=self.vllm_importance_sampling_cap
                )

            # Compute the per-token log probabilities for the reference model
            if self.beta != 0.0:
                if self.ref_model is not None:
                    ref_per_token_logps, _ = self._get_per_token_logps_and_entropies(
                        self.ref_model,
                        prompt_completion_ids,
                        attention_mask,
                        logits_to_keep,
                        batch_size=batch_size,
                        **_unsloth_legacy_vision,
                    )
                else:
                    with self.accelerator.unwrap_model(self.model).disable_adapter():
                        ref_per_token_logps, _ = self._get_per_token_logps_and_entropies(
                            self.model,
                            prompt_completion_ids,
                            attention_mask,
                            logits_to_keep,
                            batch_size=batch_size,
                            **_unsloth_legacy_vision,
                        )
            else:
                ref_per_token_logps = None

        # Decode the generated completions
        completions_text = self.processing_class.batch_decode(completion_ids, skip_special_tokens=True)
        if is_conversational(inputs[0]):
            completions = []
            for prompt, completion in zip(prompts, completions_text):
                bootstrap = prompt.pop()["content"] if prompt[-1]["role"] == "assistant" else ""
                completions.append([{"role": "assistant", "content": bootstrap + completion}])
        else:
            completions = completions_text

        # Calculate rewards for each reward function. rewards_per_func aggregates rewards across all processes. This is
        # important because rewards will be normalized per group, and completions are distributed. We will later slice
        # rewards_per_func to extract each process's subset.
        _unsloth_keep_shared_rng(self)
        rewards_per_func = self._calculate_rewards(inputs, original_prompts, completions, completion_ids_list)

        # Apply weights to each reward function's output and sum
        rewards = (rewards_per_func * self.reward_weights.to(device).unsqueeze(0)).nansum(dim=1)

        # Compute grouped-wise rewards
        mean_grouped_rewards = rewards.view(-1, self.num_generations).mean(dim=1)

        # Normalize the rewards to compute the advantages
        mean_grouped_rewards = mean_grouped_rewards.repeat_interleave(self.num_generations, dim=0)
        advantages = rewards - mean_grouped_rewards

        if self.scale_rewards in ["group", "none"]:
            # If self.scale_rewards = "none", we'll still log group level std
            std_rewards = rewards.view(-1, self.num_generations).std(dim=1)
            std_rewards = std_rewards.repeat_interleave(self.num_generations, dim=0)
        elif self.scale_rewards == "batch":
            # Compute global std
            std_rewards = _unsloth_rollout_copy(self, rewards).std().expand_as(rewards)
        else:
            raise ValueError(
                f"Invalid value for scale_rewards: {self.scale_rewards}. Must be one of 'batch', 'group', or 'none'."
            )

        is_std_zero = torch.isclose(std_rewards, torch.zeros_like(std_rewards))
        if self.scale_rewards != "none":
            advantages = advantages / (std_rewards + 1e-4)

        # Slice to keep only the local part of the data
        process_slice = slice(
            self.accelerator.process_index * len(prompts),
            (self.accelerator.process_index + 1) * len(prompts),
        )
        all_process_advantages = advantages.clone()  # keep the aggregated advantages for logging
        advantages = advantages[process_slice]

        # Log the metrics
        if mode == "train":
            self.state.num_input_tokens_seen += self.accelerator.gather(attention_mask.sum()).sum().item() // _unsloth_rollout_copies(self)
        self._metrics[mode]["num_tokens"] = [self.state.num_input_tokens_seen]

        # Log completion lengths, mean, min, max
        self._metrics[mode]["completions/mean_length"].append(agg_completion_lengths.float().mean().item())
        self._metrics[mode]["completions/min_length"].append(agg_completion_lengths.float().min().item())
        self._metrics[mode]["completions/max_length"].append(agg_completion_lengths.float().max().item())

        # Identify sequences that terminated with EOS and log their lengths
        agg_terminated_with_eos = self.accelerator.gather(is_eos.any(dim=1))
        term_completion_lengths = agg_completion_lengths[agg_terminated_with_eos]
        clipped_completions_ratio = 1 - len(term_completion_lengths) / len(agg_completion_lengths)
        self._metrics[mode]["completions/clipped_ratio"].append(clipped_completions_ratio)
        _unsloth_grpo_truncation_warn(self, mode)
        if len(term_completion_lengths) == 0:  # edge case where no terminated sequences are found
            term_completion_lengths = torch.zeros(1, device=device)
        self._metrics[mode]["completions/mean_terminated_length"].append(term_completion_lengths.float().mean().item())
        self._metrics[mode]["completions/min_terminated_length"].append(term_completion_lengths.float().min().item())
        self._metrics[mode]["completions/max_terminated_length"].append(term_completion_lengths.float().max().item())

        # Calculate mean reward per function, but only for samples where the function was applied (non-NaN values)
        for i, reward_func_name in enumerate(self.reward_func_names):
            mean_rewards = torch.nanmean(rewards_per_func[:, i]).item()
            self._metrics[mode][f"rewards/{reward_func_name}/mean"].append(mean_rewards)
            std_func_rewards = nanstd(_unsloth_rollout_copy(self, rewards_per_func[:, i])).item()
            self._metrics[mode][f"rewards/{reward_func_name}/std"].append(std_func_rewards)
        self._metrics[mode]["reward"].append(mean_grouped_rewards.mean().item())
        self._metrics[mode]["reward_std"].append(std_rewards.mean().item())
        self._metrics[mode]["frac_reward_zero_std"].append(is_std_zero.float().mean().item())
        _unsloth_grpo_npr_record(self, mode, _unsloth_npr_keys, rewards_per_func)
        _unsloth_sample_weight = _unsloth_grpo_sample_weight(
            self, mode, rewards_per_func, completion_mask, locals().get('tool_mask'), process_slice,
        )

        # Log prompt and completion texts
        _unsloth_extend_rollout_log(self, self._logs, "prompt", gather_object(prompts_text))
        _unsloth_extend_rollout_log(self, self._logs, "completion", gather_object(completions_text))
        for i, name in enumerate(self.reward_func_names):
            _unsloth_extend_rollout_log(self, self._logs["rewards"], name, rewards_per_func[:, i].tolist())
        _unsloth_extend_rollout_log(self, self._logs, "advantages", all_process_advantages.tolist())

        if self.log_completions:
            _unsloth_logged_images = gather_object(
                images if has_images else [None for _ in range(len(prompts))]
            )
            if any(
                _x is not None and not (isinstance(_x, (list, tuple)) and len(_x) == 0)
                for _x in _unsloth_logged_images
            ):
                _unsloth_extend_rollout_log(self, self._logs, "image", _unsloth_logged_images)

        if _unsloth_grpo_subclass_owner(self) is not None and self.use_vllm and self.vllm_importance_sampling_correction:
            delta = torch.abs(old_per_token_logps - sampling_per_token_logps)
            delta = delta[completion_mask.bool()]
            mean_delta = torch.mean(delta) if delta.numel() > 0 else torch.tensor(0.0, device=device)
            max_delta = torch.max(delta) if delta.numel() > 0 else torch.tensor(0.0, device=device)
            self._metrics[mode]["sampling/sampling_logp_difference/mean"].append(
                self.accelerator.gather(mean_delta).mean().item()
            )
            self._metrics[mode]["sampling/sampling_logp_difference/max"].append(
                self.accelerator.gather(max_delta).max().item()
            )

            flat_is_ratio = importance_sampling_ratio[completion_mask.bool()]
            min_importance_sampling_ratio = (
                torch.min(flat_is_ratio) if flat_is_ratio.numel() > 0 else torch.tensor(0.0, device=device)
            )
            mean_importance_sampling_ratio = (
                torch.mean(flat_is_ratio) if flat_is_ratio.numel() > 0 else torch.tensor(0.0, device=device)
            )
            max_importance_sampling_ratio = (
                torch.max(flat_is_ratio) if flat_is_ratio.numel() > 0 else torch.tensor(0.0, device=device)
            )
            self._metrics[mode]["sampling/importance_sampling_ratio/min"].append(
                nanmin(self.accelerator.gather(min_importance_sampling_ratio)).item()
            )
            self._metrics[mode]["sampling/importance_sampling_ratio/mean"].append(
                self.accelerator.gather(mean_importance_sampling_ratio).nanmean().item()
            )
            self._metrics[mode]["sampling/importance_sampling_ratio/max"].append(
                nanmax(self.accelerator.gather(max_importance_sampling_ratio)).item()
            )

        output = {
            "prompt_ids": prompt_ids,
            "prompt_mask": prompt_mask,
            "completion_ids": completion_ids,
            "completion_mask": completion_mask,
            "advantages": advantages,
            "num_items_in_batch": num_items_in_batch,
        }
        if old_per_token_logps is not None:
            output["old_per_token_logps"] = old_per_token_logps
        if _unsloth_rollout_old:
            output["unsloth_rollout_logps_as_old"] = torch.ones(
                completion_ids.size(0), dtype = torch.bool, device = completion_ids.device
            )
            output["sampling_per_token_logps"] = _unsloth_rollout_logps
        if _unsloth_old_from_new:
            output["unsloth_old_logps_from_new"] = torch.ones(
                completion_ids.size(0), dtype = torch.bool, device = completion_ids.device
            )
        if _unsloth_old_store:
            output["unsloth_old_logps_store"] = torch.ones(
                completion_ids.size(0), dtype = torch.bool, device = completion_ids.device
            )
        if _unsloth_grpo_subclass_owner(self) is not None and self.use_vllm and self.vllm_importance_sampling_correction:
            output["importance_sampling_ratio"] = importance_sampling_ratio
        if ref_per_token_logps is not None:
            output["ref_per_token_logps"] = ref_per_token_logps
        if "pixel_values" in prompt_inputs:
            output["pixel_values"] = prompt_inputs["pixel_values"]
        if "image_grid_thw" in prompt_inputs:
            output["image_grid_thw"] = prompt_inputs["image_grid_thw"]
        if "pixel_attention_mask" in prompt_inputs:
            output["pixel_attention_mask"] = prompt_inputs["pixel_attention_mask"]
        if "image_sizes" in prompt_inputs:
            output["image_sizes"] = prompt_inputs["image_sizes"]
        try:
            for _vision_key, _vision_value in _unsloth_legacy_vision.items():
                if _vision_value is not None and _vision_key not in output:
                    output[_vision_key] = _vision_value
        except NameError:
            pass
        if max_left_pad is not None:
            output["max_left_pad"] = torch.tensor(prompt_ids.shape[0] * [max_left_pad]).unsqueeze(-1)
        try:
            if self.use_vllm and getattr(self, "vllm_importance_sampling_correction", False):
                output["sampling_per_token_logps"] = sampling_per_token_logps
        except NameError:
            output["sampling_per_token_logps"] = None
        if _unsloth_sample_weight is not None:
            output["unsloth_sample_weight"] = _unsloth_sample_weight
        return output

    def compute_liger_loss(self, unwrapped_model, inputs):
        # Compute the per-token log probabilities for the model
        prompt_ids, prompt_mask = inputs["prompt_ids"], inputs["prompt_mask"]
        completion_ids, completion_mask = inputs["completion_ids"], inputs["completion_mask"]
        input_ids = torch.cat([prompt_ids, completion_ids], dim=1)
        attention_mask = torch.cat([prompt_mask, completion_mask], dim=1)
        logits_to_keep = completion_ids.size(1)  # we only need to compute the logits for the completion tokens

        # Get the last hidden state of the model
        last_hidden_state = self._get_last_hidden_state(
            unwrapped_model,
            input_ids,
            attention_mask,
            logits_to_keep,
            inputs.get("pixel_values"),
            inputs.get("image_grid_thw"),
            inputs.get("pixel_attention_mask"),
            inputs.get("image_sizes"),
        )

        # compute loss and metrics using liger grpo loss
        loss, metrics = self.liger_grpo_loss(
            _input=last_hidden_state,
            lin_weight=unwrapped_model.lm_head.weight,
            selected_token_ids=completion_ids,
            attention_mask=completion_mask,
            advantages=inputs["advantages"],
            bias=unwrapped_model.lm_head.bias,
            old_per_token_logps=inputs.get("old_per_token_logps"),
            ref_per_token_logps=inputs.get("ref_per_token_logps"),
        )
        # Extract metrics from the liger_grpo_loss output
        # KL divergence is the first metric when beta is non-zero
        mean_kl = metrics[0] if self.beta != 0.0 else None
        clip_ratio = metrics[-1]

        mode = "train" if self.model.training else "eval"
        if self.beta != 0.0:
            self._metrics[mode]["kl"].append(self.accelerator.gather(mean_kl).mean().item())
        self._metrics[mode]["clip_ratio"].append(self.accelerator.gather(clip_ratio).mean().item())
        return loss / self.current_gradient_accumulation_steps

    def compute_loss(
        self,
        model,
        inputs,
        return_outputs = False,
        num_items_in_batch = None,
    ):
        if return_outputs:
            raise ValueError("The GRPOTrainer does not support returning outputs")
        # Body-local import: this source is copied out without this module's imports.
        from unsloth.models._grpo_subclass_loss import grpo_subclass_compute_loss

        if grpo_subclass_compute_loss(self) is not None:
            from unsloth.models._grpo_subclass_loss import grpo_run_subclass_compute_loss
            return grpo_run_subclass_compute_loss(self, model, inputs)

        prompt_ids, prompt_mask = inputs["prompt_ids"], inputs["prompt_mask"]
        completion_ids, completion_mask = (
            inputs["completion_ids"],
            inputs["completion_mask"],
        )
        _vision_inputs = _unsloth_grpo_vision_inputs(inputs)
        pixel_values = _vision_inputs.get("pixel_values", None)
        image_grid_thw = _vision_inputs.get("image_grid_thw", None)
        pixel_attention_mask = _vision_inputs.get("pixel_attention_mask", None)
        image_sizes = _vision_inputs.get("image_sizes", None)
        num_images = _vision_inputs.get("num_images", None)
        # Transformers 5.x needs token_type_ids/mm_token_type_ids for some vision models.
        token_type_ids = _vision_inputs.get("token_type_ids", None)
        mm_token_type_ids = _vision_inputs.get("mm_token_type_ids", None)
        video_grid_thw = _vision_inputs.get("video_grid_thw", None)
        num_items_in_batch = inputs.get("num_items_in_batch", None)
        sampling_per_token_logps = inputs.get("sampling_per_token_logps", None)
        tool_mask = inputs.get("tool_mask", None)
        _rollout_logps_as_old = inputs.get("unsloth_rollout_logps_as_old", None) is not None
        _old_logps_from_new = inputs.get("unsloth_old_logps_from_new", None) is not None
        _old_logps_store = inputs.get("unsloth_old_logps_store", None)
        _store_old_logps = False
        _stored_old_logps = None
        if _old_logps_store is not None and inputs.get("old_per_token_logps", None) is None:
            if not bool(_old_logps_store.any()):
                raise RuntimeError(
                    "Unsloth: GRPO lost the old-policy logprobs kept from the first pass over this "
                    "batch. Set UNSLOTH_GRPO_OLD_LOGPS_FROM_POLICY=0 to score them separately."
                )
            _store_old_logps = True
        # The logps pass is skipped under vLLM / beta = 0, but the zoo loss still packs.
        _unsloth_grpo_refuse_boundary_blind_packing(self, model)
        _unsloth_grpo_refuse_rank_local_forwards(self, model)
        _loss_delta = getattr(self.args, "delta", None)
        if _rollout_logps_as_old and _loss_delta is None:
            # verl's dual-clip default (clip_ratio_c = 3.0).
            _loss_delta = 3.0
        current_gradient_accumulation_steps = _unsloth_grpo_accumulation_steps(self)
        num_processes = self.accelerator.num_processes

        input_ids = torch.cat([prompt_ids, completion_ids], dim = 1)
        bsz, qlen = input_ids.shape
        attention_mask = torch.cat([prompt_mask, completion_mask], dim = 1)
        if (
            mm_token_type_ids is not None
            or image_grid_thw is not None
            or video_grid_thw is not None
        ):
            mm_token_type_ids = _unsloth_fix_mm_token_type_ids(
                self.processing_class,
                input_ids,
                mm_token_type_ids,
                completion_ids = completion_ids,
            )
            _vision_inputs["mm_token_type_ids"] = mm_token_type_ids
        # Only the keys the processor produced: an older zoo must not see unknown kwargs.
        _vision_inputs = {k: v for k, v in _vision_inputs.items() if v is not None}
        logits_to_keep = completion_ids.size(1)
        _input_ids = input_ids
        _logits_to_keep = logits_to_keep

        get_logps_func = (
            lambda model,
            input_ids,
            attention_mask,
            logits_to_keep,
            batch_size = None,
            compute_entropy = False,
            compute_efficient = False: (
                self._get_per_token_logps(
                    model,
                    input_ids,
                    attention_mask,
                    logits_to_keep,
                    compute_efficient = compute_efficient,
                )
                if hasattr(self, "_get_per_token_logps")
                else self._get_per_token_logps_and_entropies(
                    model,
                    input_ids,
                    attention_mask,
                    logits_to_keep,
                    batch_size,
                    compute_entropy,
                    compute_efficient,
                )[0]
            )
        )

        # Dropped when rollout logprobs are not normalised over the sets, or the zoo is too old to score them.
        _sampling_mask = inputs.get("sampling_mask", None)
        if _sampling_mask is not None:
            try:
                from unsloth_zoo.rl_replacements import grpo_sampling_mask_support
                if grpo_sampling_mask_support(self, _sampling_mask) is None:
                    _sampling_mask = None
            except ImportError:
                _sampling_mask = None
        self._unsloth_grpo_sampling_mask = _sampling_mask is not None
        per_token_logps = get_logps_func(
            model, input_ids, attention_mask, logits_to_keep, compute_efficient = True
        )
        ref_logps = inputs.get("ref_per_token_logps", None)
        advantages = inputs["advantages"]
        # On-policy distillation: the teacher's per-token advantages join the rewards'.
        _distill_advantages = inputs.get("unsloth_distillation_advantages", None)
        if _distill_advantages is not None:
            if advantages.dim() == 1:
                advantages = advantages.unsqueeze(1)
            advantages = advantages + _distill_advantages.to(
                device = advantages.device, dtype = advantages.dtype
            )
        old_logps = inputs.get("old_per_token_logps", None)

        input_ids = input_ids[:, -logits_to_keep:]

        model_config = _unsloth_get_model_config(model)
        # Must read the transforms as the old / reference logps pass does, or the ratio compares two different policies.
        if detect_logit_transforms is not None:
            _transforms = detect_logit_transforms(model_config)
            logit_softcapping = _transforms["logit_softcapping"]
            logit_scale_multiply = _transforms["logit_scale_multiply"]
            logit_scale_divide = _transforms["logit_scale_divide"]
        else:
            logit_softcapping = _unsloth_get_final_logit_softcapping(model)
            logit_scale_multiply, logit_scale_divide = _unsloth_resolve_logit_scales(model_config)

        max_left_pad = inputs.get("max_left_pad", 0)
        # Read the trainer's values: `args` can already hold the next trial's.
        temperature = getattr(self, "temperature", self.args.temperature)
        loss_type = getattr(self, "loss_type", getattr(self.args, "loss_type", None))
        max_completion_length = getattr(
            self, "max_completion_length", self.args.max_completion_length
        )
        # importance_sampling_level is absent before TRL 0.20.0 (token level).
        importance_sampling_level = getattr(
            self,
            "importance_sampling_level",
            getattr(self.args, "importance_sampling_level", "token"),
        )
        if per_token_logps is not None:
            loss_mask = completion_mask
            if tool_mask is not None:
                if tool_mask.shape != completion_mask.shape:
                    raise ValueError(
                        "tool_mask/env_mask must have the same shape as completion_mask"
                    )
                loss_mask = completion_mask * tool_mask.to(
                    device = completion_mask.device,
                    dtype = completion_mask.dtype,
                )
            if _rollout_logps_as_old:
                old_logps, sampling_per_token_logps = sampling_per_token_logps, None
            elif (_old_logps_from_new or _store_old_logps) and old_logps is None:
                old_logps = per_token_logps.detach()
                if _store_old_logps:
                    _stored_old_logps = old_logps
            (
                loss,
                completion_length,
                mean_kl,
                delta,
                flat_is_ratio,
                coef_1,
                completion_mask,
            ) = grpo_compute_loss_slow(
                ref_logps,
                per_token_logps,
                old_logps,
                sampling_per_token_logps,
                input_ids,
                loss_mask,
                self.beta,
                advantages,
                pixel_values = pixel_values,
                image_grid_thw = image_grid_thw,
                loss_type = loss_type,
                importance_sampling_level = importance_sampling_level,
                epsilon_low = self.epsilon_low,
                epsilon_high = self.epsilon_high,
                max_completion_length = max_completion_length,
                delta = _loss_delta,
                temperature = temperature,
                max_left_pad = max_left_pad,
                logit_softcapping = logit_softcapping,
                logit_scale_multiply = logit_scale_multiply,
                logit_scale_divide = logit_scale_divide,
                num_items_in_batch = num_items_in_batch,
                current_gradient_accumulation_steps = current_gradient_accumulation_steps,
                num_processes = num_processes,
                # Only when on: grpo_check_sampler_kl has then verified the zoo takes them.
                **(
                    {
                        "sampler_kl_coef": float(self.args.unsloth_sampler_kl_coef),
                        "sampler_kl_estimator": getattr(
                            self.args, "unsloth_sampler_kl_estimator", None
                        )
                        or "k1",
                    }
                    if float(getattr(self.args, "unsloth_sampler_kl_coef", 0.0) or 0.0) != 0.0
                    else {}
                ),
            )
        else:
            # An older grpo_accumulated_loss silently drops pixel_values, and the no-grad path's zoo gate may never run.
            if pixel_values is not None and not getattr(
                self, "_unsloth_grpo_vision_zoo_checked", False
            ):
                _grpo_vision_chunks = None
                try:
                    from unsloth_zoo.rl_replacements import (
                        grpo_vision_chunks as _grpo_vision_chunks,
                    )
                except Exception:
                    pass
                if _grpo_vision_chunks is None:
                    raise RuntimeError(
                        "Unsloth: vision GRPO needs an unsloth_zoo build that exports "
                        "grpo_vision_chunks, the shared multimodal key tuple and chunker "
                        "used by both GRPO logprob paths. Please upgrade unsloth_zoo to "
                        "2026.9.5 or newer: pip install -U unsloth_zoo"
                    )
                self._unsloth_grpo_vision_zoo_checked = True

            def _unsloth_requires_multi_image_zoo(value):
                if value is None:
                    return False
                if isinstance(value, torch.Tensor):
                    counts = value.detach().cpu().reshape(-1).tolist()
                else:
                    counts = list(value)
                return any(int(n) != 1 for n in counts)

            if _unsloth_requires_multi_image_zoo(num_images) and not getattr(
                self, "_unsloth_grpo_zoo_checked", False
            ):
                _supports_num_images = (
                    "num_images" in inspect.signature(grpo_accumulated_loss).parameters
                )
                if not _supports_num_images:
                    # Probe by import: the grep below cries "upgrade unsloth_zoo" falsely.
                    try:
                        from unsloth_zoo.rl_replacements import grpo_vision_chunks
                        _supports_num_images = grpo_vision_chunks is not None
                    except Exception:
                        pass
                if not _supports_num_images:
                    try:
                        _zoo_src = inspect.getsource(grpo_accumulated_loss)
                    except (TypeError, OSError):
                        _zoo_src = ""
                    _supports_num_images = "num_images" in _zoo_src
                if not _supports_num_images:
                    raise RuntimeError(
                        "Multi-image GRPO requires an unsloth_zoo build whose "
                        "grpo_accumulated_loss handles num_images. Please upgrade "
                        "unsloth_zoo (see https://github.com/unslothai/unsloth-zoo/pull/613)."
                    )
                self._unsloth_grpo_zoo_checked = True
            if tool_mask is not None and not getattr(
                self, "_unsloth_grpo_tool_mask_zoo_checked", False
            ):
                _supports_tool_mask = (
                    "tool_mask" in inspect.signature(grpo_accumulated_loss).parameters
                )
                if not _supports_tool_mask:
                    try:
                        _zoo_src = inspect.getsource(grpo_accumulated_loss)
                    except (TypeError, OSError):
                        _zoo_src = ""
                    _supports_tool_mask = "tool_mask" in _zoo_src
                if not _supports_tool_mask:
                    raise RuntimeError(
                        "env_mask/tool_mask GRPO requires an unsloth_zoo build whose "
                        "grpo_accumulated_loss handles tool_mask. Please upgrade "
                        "unsloth_zoo."
                    )
                self._unsloth_grpo_tool_mask_zoo_checked = True
            _grpo_accumulated_loss_kwargs = {}
            _sample_weight = inputs.get("unsloth_sample_weight", None)
            if _sample_weight is not None:
                if "sample_weight" not in inspect.getsource(grpo_compute_loss):
                    raise RuntimeError(
                        "UNSLOTH_GRPO_ZERO_VARIANCE_EXCLUDE / UNSLOTH_GRPO_LOSS_AGGREGATION need a "
                        "newer unsloth_zoo. Please upgrade unsloth_zoo."
                    )
                _grpo_accumulated_loss_kwargs["sample_weight"] = _sample_weight
            if tool_mask is not None:
                _grpo_accumulated_loss_kwargs["tool_mask"] = tool_mask
            if _sampling_mask is not None:
                _grpo_accumulated_loss_kwargs["sampling_mask"] = _sampling_mask
            if _rollout_logps_as_old:
                _grpo_accumulated_loss_kwargs["rollout_logps_as_old"] = True
            if _old_logps_from_new:
                _grpo_accumulated_loss_kwargs["old_logps_from_new"] = True
            if _store_old_logps:
                _grpo_accumulated_loss_kwargs["old_logps_from_new"] = True
                _grpo_accumulated_loss_kwargs["store_old_logps"] = True
                self.__dict__.pop("_unsloth_grpo_stored_old_logps", None)
            if hasattr(self.args, "loss_type"):
                (
                    loss,
                    completion_length,
                    mean_kl,
                    delta,
                    flat_is_ratio,
                    coef_1,
                    completion_mask,
                ) = grpo_accumulated_loss(
                    trainer = self,
                    input_ids = _input_ids,
                    logits_to_keep = logits_to_keep,
                    completion_mask = completion_mask,
                    advantages = advantages,
                    old_logps = old_logps,
                    ref_logps = ref_logps,
                    n_chunks = self.args.unsloth_num_chunks,
                    loss_type = loss_type,
                    importance_sampling_level = importance_sampling_level,
                    epsilon_low = self.epsilon_low,
                    epsilon_high = self.epsilon_high,
                    max_completion_length = max_completion_length,
                    delta = _loss_delta,
                    temperature = temperature,
                    max_left_pad = max_left_pad,
                    logit_softcapping = logit_softcapping,
                    logit_scale_multiply = logit_scale_multiply,
                    logit_scale_divide = logit_scale_divide,
                    attention_mask = attention_mask,
                    num_items_in_batch = num_items_in_batch,
                    current_gradient_accumulation_steps = current_gradient_accumulation_steps,
                    num_processes = num_processes,
                    sampling_per_token_logps = sampling_per_token_logps,
                    **_vision_inputs,
                    **_grpo_accumulated_loss_kwargs,
                )
            else:
                # For backwards compatibility with trl 0.15.2 and maybe 0.17.
                loss, completion_length, mean_kl, coef_1, completion_mask = grpo_accumulated_loss(
                    trainer = self,
                    input_ids = _input_ids,
                    logits_to_keep = logits_to_keep,
                    completion_mask = completion_mask,
                    advantages = advantages,
                    old_logps = old_logps,
                    ref_logps = ref_logps,
                    n_chunks = self.args.unsloth_num_chunks,
                    temperature = temperature,
                    logit_softcapping = logit_softcapping,
                    logit_scale_multiply = logit_scale_multiply,
                    logit_scale_divide = logit_scale_divide,
                    attention_mask = attention_mask,
                    **_vision_inputs,
                    **_grpo_accumulated_loss_kwargs,
                )
        if _store_old_logps:
            if _stored_old_logps is None:
                _stored_old_logps = self.__dict__.pop("_unsloth_grpo_stored_old_logps", None)
            if _stored_old_logps is None:
                raise RuntimeError(
                    "Unsloth: unsloth_zoo did not return the old-policy logprobs for the later GRPO "
                    "iterations. Set UNSLOTH_GRPO_OLD_LOGPS_FROM_POLICY=0 or upgrade unsloth_zoo."
                )
            inputs["old_per_token_logps"] = _stored_old_logps
            _old_logps_store.zero_()
            self._unsloth_old_logps_stored = getattr(self, "_unsloth_old_logps_stored", 0) + 1
        if "train" in self._metrics:
            # model.training like TRL; should_evaluate is False under eval_on_start and evaluate().
            mode = "train" if self.model.training else "eval"
            _unsloth_grpo_defer_metric(
                self, self._metrics[mode]["completion_length"], completion_length
            )
            if self.beta != 0.0:
                _unsloth_grpo_defer_metric(self, self._metrics[mode]["kl"], mean_kl)
        else:
            _unsloth_grpo_defer_metric(self, self._metrics["completion_length"], completion_length)
            if self.beta != 0.0:
                _unsloth_grpo_defer_metric(self, self._metrics["kl"], mean_kl)
        # Reuses the loss's entropy mean (set only if it scored entropies); no extra vocab pass.
        _entropy_mean = self.__dict__.pop("_unsloth_grpo_entropy_mean", None)
        if _entropy_mean is not None:
            _entropy_target = (
                self._metrics[mode]["entropy"]
                if "train" in self._metrics
                else self._metrics["entropy"]
            )
            _unsloth_grpo_defer_metric(self, _entropy_target, _entropy_mean)

        if delta is not None and (
            (self.use_vllm and getattr(self, "vllm_importance_sampling_correction", False))
            or _rollout_logps_as_old
        ):
            delta, flat_is_ratio = _unsloth_grpo_is_metric_values(
                delta,
                flat_is_ratio,
                completion_mask,
                (not _rollout_logps_as_old)
                and _unsloth_grpo_is_sequence_level(
                    getattr(self.args, "vllm_importance_sampling_mode", None)
                ),
            )
            mean_delta = (
                torch.mean(delta)
                if delta.numel() > 0
                else torch.tensor(0.0, device = self.model.device)
            )
            max_delta = (
                torch.max(delta)
                if delta.numel() > 0
                else torch.tensor(0.0, device = self.model.device)
            )
            _unsloth_grpo_defer_metric(
                self,
                self._metrics[mode]["sampling/sampling_logp_difference/mean"],
                self.accelerator.gather(mean_delta).mean(),
            )
            _unsloth_grpo_defer_metric(
                self,
                self._metrics[mode]["sampling/sampling_logp_difference/max"],
                self.accelerator.gather(max_delta).max(),
            )

            min_importance_sampling_ratio = (
                torch.min(flat_is_ratio)
                if flat_is_ratio.numel() > 0
                else torch.tensor(0.0, device = self.model.device)
            )
            mean_importance_sampling_ratio = (
                torch.mean(flat_is_ratio)
                if flat_is_ratio.numel() > 0
                else torch.tensor(0.0, device = self.model.device)
            )
            max_importance_sampling_ratio = (
                torch.max(flat_is_ratio)
                if flat_is_ratio.numel() > 0
                else torch.tensor(0.0, device = self.model.device)
            )
            _unsloth_grpo_defer_metric(
                self,
                self._metrics[mode]["sampling/importance_sampling_ratio/min"],
                self.accelerator.gather(min_importance_sampling_ratio)
                .nan_to_num(nan = float("inf"))
                .min(),
            )
            _unsloth_grpo_defer_metric(
                self,
                self._metrics[mode]["sampling/importance_sampling_ratio/mean"],
                self.accelerator.gather(mean_importance_sampling_ratio).nanmean(),
            )
            _unsloth_grpo_defer_metric(
                self,
                self._metrics[mode]["sampling/importance_sampling_ratio/max"],
                self.accelerator.gather(max_importance_sampling_ratio)
                .nan_to_num(nan = float("-inf"))
                .max(),
            )

        completion_token_count = completion_mask.sum().clamp(min = 1.0)

        def masked_batch_mean(x):
            # a width-1 tensor is sequence-level only when the completion mask spans multiple tokens
            if x.shape[1] == 1 and completion_mask.shape[1] != 1:
                return x.mean()
            else:
                return (x * completion_mask).sum() / completion_token_count

        if advantages.dim() == 1:
            advantages = advantages.unsqueeze(1)
        if (
            advantages.shape[1] != 1
            and coef_1.dim() == 2
            and advantages.shape[1] != coef_1.shape[1]
        ):
            # Distillation's per-token advantages use the completion layout, coef_1 the zoo's left-packed one.
            if completion_mask.shape == coef_1.shape:
                from unsloth_zoo.rl_replacements import (
                    align_logprobs_with_mask as _unsloth_align_logprobs_with_mask,
                )
                advantages = _unsloth_align_logprobs_with_mask(
                    advantages.to(completion_mask.device), completion_mask.to(torch.int32)
                )
            else:
                advantages = inputs["advantages"].reshape(-1, 1)

        if self.loss_type in ["grpo", "bnpo", "dr_grpo", "dapo", "luspo"]:
            is_low_clipped = (coef_1 < 1 - self.epsilon_low) & (advantages < 0)
            is_high_clipped = (coef_1 > 1 + self.epsilon_high) & (advantages > 0)
            is_region_clipped = is_low_clipped | is_high_clipped

            low_clip = masked_batch_mean(is_low_clipped.float())
            high_clip = masked_batch_mean(is_high_clipped.float())
            clip_ratio = masked_batch_mean(is_region_clipped.float())

            gathered_low_clip = self.accelerator.gather(low_clip)
            _unsloth_grpo_defer_metric(
                self, self._metrics[mode]["clip_ratio/low_mean"], gathered_low_clip.nanmean()
            )
            _unsloth_grpo_defer_metric(
                self,
                self._metrics[mode]["clip_ratio/low_min"],
                _unsloth_grpo_nanmin(gathered_low_clip),
            )
            gathered_high_clip = self.accelerator.gather(high_clip)
            _unsloth_grpo_defer_metric(
                self, self._metrics[mode]["clip_ratio/high_mean"], gathered_high_clip.nanmean()
            )
            _unsloth_grpo_defer_metric(
                self,
                self._metrics[mode]["clip_ratio/high_max"],
                _unsloth_grpo_nanmax(gathered_high_clip),
            )
            gathered_clip_ratio = self.accelerator.gather(clip_ratio)
            _unsloth_grpo_defer_metric(
                self, self._metrics[mode]["clip_ratio/region_mean"], gathered_clip_ratio.nanmean()
            )
        elif self.loss_type == "cispo":
            is_cispo_clipped = (coef_1 > self.epsilon_high) & (advantages > 0)
            cispo_clip_ratio = masked_batch_mean(is_cispo_clipped.float())
            gathered_cispo_clip_ratio = self.accelerator.gather(cispo_clip_ratio)
            _unsloth_grpo_defer_metric(
                self, self._metrics[mode]["cispo_clip_ratio"], gathered_cispo_clip_ratio.nanmean()
            )

        return loss

    def _compute_loss(self, model, inputs):
        # Compute the per-token log probabilities for the model
        prompt_ids, prompt_mask = inputs["prompt_ids"], inputs["prompt_mask"]
        completion_ids, completion_mask = inputs["completion_ids"], inputs["completion_mask"]
        input_ids = torch.cat([prompt_ids, completion_ids], dim=1)
        attention_mask = torch.cat([prompt_mask, completion_mask], dim=1)
        logits_to_keep = completion_ids.size(1)  # we only need to compute the logits for the completion tokens

        # Compute the per_token_logps and the entropy at each position in the completion
        per_token_logps, entropies = self._get_per_token_logps_and_entropies(
            model,
            input_ids,
            attention_mask,
            logits_to_keep,
            compute_entropy=True,
            pixel_values=inputs.get("pixel_values"),
            image_grid_thw=inputs.get("image_grid_thw"),
            pixel_attention_mask=inputs.get("pixel_attention_mask"),
            image_sizes=inputs.get("image_sizes"),
        )

        if self.top_entropy_quantile < 1.0:
            entropy_mask = self.get_high_entropy_mask(entropies, completion_mask, 1 - self.top_entropy_quantile)
        else:
            entropy_mask = None

        # Compute the KL divergence between the model and the reference model
        if self.beta != 0.0:
            ref_per_token_logps = inputs["ref_per_token_logps"]
            per_token_kl = (
                torch.exp(ref_per_token_logps - per_token_logps) - (ref_per_token_logps - per_token_logps) - 1
            )

        # Compute the loss
        advantages = inputs["advantages"]
        # When num_iterations == 1 and steps_per_generation <= gradient_accumulation_steps,
        # old_per_token_logps == per_token_logps. In this case we can skip its computation
        # (see _generate_and_score_completions) and instead use per_token_logps.detach().
        # The exception is when using vLLM, where we always compute old_per_token_logps
        # for importance sampling
        old_per_token_logps = inputs.get("old_per_token_logps")
        old_per_token_logps = per_token_logps.detach() if old_per_token_logps is None else old_per_token_logps

        log_ratio = per_token_logps - old_per_token_logps
        if self.importance_sampling_level == "token":
            log_importance_weights = log_ratio
        elif self.importance_sampling_level == "sequence":
            log_importance_weights = (log_ratio * completion_mask).sum(-1) / completion_mask.sum(-1).clamp(min=1.0)
            log_importance_weights = log_importance_weights.unsqueeze(-1)
        else:
            raise ValueError(
                f"Unknown importance sampling level: {self.importance_sampling_level}. Possible values are 'token' "
                "and 'sequence'."
            )
        # From here, log_importance_weights (and all subsequent tensors, coef_1, coef_2, etc.) shape depends on
        # importance_sampling_level: "token" level: (B, T); "sequence" level: (B, 1)

        coef_1 = torch.exp(log_importance_weights)
        coef_2 = torch.clamp(coef_1, 1 - self.epsilon_low, 1 + self.epsilon_high)

        # Two-sided clipping
        if self.args.delta is not None:
            coef_1 = torch.clamp(coef_1, max=self.args.delta)

        per_token_loss1 = coef_1 * advantages.unsqueeze(1)
        per_token_loss2 = coef_2 * advantages.unsqueeze(1)
        per_token_loss = -torch.min(per_token_loss1, per_token_loss2)
        if entropy_mask is not None:
            per_token_loss = per_token_loss * entropy_mask

        if self.use_vllm and self.vllm_importance_sampling_correction:
            per_token_loss = per_token_loss * inputs["importance_sampling_ratio"]

        if self.beta != 0.0:
            per_token_loss = per_token_loss + self.beta * per_token_kl

        if self.loss_type == "grpo":
            loss = ((per_token_loss * completion_mask).sum(-1) / completion_mask.sum(-1).clamp(min=1.0)).mean()
            loss = loss / self.current_gradient_accumulation_steps
        elif self.loss_type == "bnpo":
            loss = (per_token_loss * completion_mask).sum() / completion_mask.sum().clamp(min=1.0)
            loss = loss / self.current_gradient_accumulation_steps
        elif self.loss_type == "dr_grpo":
            loss = (per_token_loss * completion_mask).sum() / (per_token_loss.size(0) * self.max_completion_length)
            loss = loss / self.current_gradient_accumulation_steps
        elif self.loss_type == "dapo":
            normalizer = inputs["num_items_in_batch"] / self.accelerator.num_processes
            loss = (per_token_loss * completion_mask).sum() / normalizer
        else:
            raise ValueError(f"Unknown loss type: {self.loss_type}")

        # Log the metrics
        mode = "train" if self.model.training else "eval"

        completion_token_count = completion_mask.sum().clamp(min=1.0)

        def masked_batch_mean(x):
            if x.shape[1] == 1:  # when importance_sampling_level == "sequence"
                return x.mean()
            else:
                return (x * completion_mask).sum() / completion_token_count

        if self.beta != 0.0:
            mean_kl = masked_batch_mean(per_token_kl)
            self._metrics[mode]["kl"].append(self.accelerator.gather(mean_kl).nanmean().item())

        mean_entropy = masked_batch_mean(entropies)
        self._metrics[mode]["entropy"].append(self.accelerator.gather(mean_entropy).nanmean().item())

        # Compute the clipped probability ratios
        is_low_clipped = (coef_1 < 1 - self.epsilon_low) & (advantages.unsqueeze(1) < 0)
        is_high_clipped = (coef_1 > 1 + self.epsilon_high) & (advantages.unsqueeze(1) > 0)
        is_region_clipped = is_low_clipped | is_high_clipped

        low_clip = masked_batch_mean(is_low_clipped.float())
        high_clip = masked_batch_mean(is_high_clipped.float())
        clip_ratio = masked_batch_mean(is_region_clipped.float())

        gathered_low_clip = self.accelerator.gather(low_clip)
        self._metrics[mode]["clip_ratio/low_mean"].append(gathered_low_clip.nanmean().item())
        self._metrics[mode]["clip_ratio/low_min"].append(nanmin(gathered_low_clip).item())
        gathered_high_clip = self.accelerator.gather(high_clip)
        self._metrics[mode]["clip_ratio/high_mean"].append(gathered_high_clip.nanmean().item())
        self._metrics[mode]["clip_ratio/high_max"].append(nanmax(gathered_high_clip).item())
        gathered_clip_ratio = self.accelerator.gather(clip_ratio)
        self._metrics[mode]["clip_ratio/region_mean"].append(gathered_clip_ratio.nanmean().item())
        return loss

    def prediction_step(self, model, inputs, prediction_loss_only, ignore_keys: Optional[list[str]] = None):
        inputs = self._prepare_inputs(inputs)
        with torch.no_grad():
            with self.compute_loss_context_manager():
                loss = self.compute_loss(model, inputs)
            loss = loss.mean().detach()
        return loss, None, None

    def log(self, logs: dict[str, float], start_time: Optional[float] = None) -> None:
        mode = "train" if self.model.training else "eval"
        metrics = {key: sum(val) / len(val) for key, val in self._metrics[mode].items()}  # average the metrics

        # This method can be called both in training and evaluation. When called in evaluation, the keys in `logs`
        # start with "eval_". We need to add the prefix "eval_" to the keys in `metrics` to match the format.
        if mode == "eval":
            metrics = {f"eval_{key}": val for key, val in metrics.items()}

        logs = {**logs, **metrics}
        super().log(logs, start_time)
        self._metrics[mode].clear()

        if self.accelerator.is_main_process and self.log_completions:
            if is_rich_available():
                print_prompt_completions_sample(
                    self._logs["prompt"],
                    self._logs["completion"],
                    self._logs["rewards"],
                    self._logs["advantages"],
                    self.state.global_step,
                    self.num_completions_to_print,
                )

            if self.args.report_to and "wandb" in self.args.report_to and wandb.run is not None:
                import pandas as pd

                table = {
                    "step": [str(self.state.global_step)] * len(self._logs["prompt"]),
                    "prompt": self._logs["prompt"],
                    "completion": self._logs["completion"],
                    **self._logs["rewards"],
                    "advantage": self._logs["advantages"],
                }

                if self._logs["image"]:
                    table["image"] = []
                    for img in self._logs["image"]:
                        if img is not None:
                            # Convert images to wandb Image objects for proper visualization
                            table["image"].append(wandb.Image(img))
                        else:
                            table["image"].append(None)

                df = pd.DataFrame(table)
                if self.wandb_log_unique_prompts:
                    df = df.drop_duplicates(subset=["prompt"])
                wandb.log({"completions": wandb.Table(dataframe=df)})

    # Ensure the model card is saved along with the checkpoint
    def _save_checkpoint(self, model, trial):
        if self.args.hub_model_id is None:
            model_name = Path(self.args.output_dir).name
        else:
            model_name = self.args.hub_model_id.split("/")[-1]
        self.create_model_card(model_name=model_name)
        super()._save_checkpoint(model, trial)

    def create_model_card(
        self,
        model_name: Optional[str] = None,
        dataset_name: Optional[str] = None,
        tags: Union[str, list[str], None] = None,
    ):
        """
        Creates a draft of a model card using the information available to the `Trainer`.

        Args:
            model_name (`str` or `None`, *optional*, defaults to `None`):
                Name of the model.
            dataset_name (`str` or `None`, *optional*, defaults to `None`):
                Name of the dataset used for training.
            tags (`str`, `list[str]` or `None`, *optional*, defaults to `None`):
                Tags to be associated with the model card.
        """
        if not self.is_world_process_zero():
            return

        if hasattr(self.model.config, "_name_or_path") and not os.path.isdir(self.model.config._name_or_path):
            base_model = self.model.config._name_or_path
        else:
            base_model = None

        # normalize `tags` to a mutable set
        if tags is None:
            tags = set()
        elif isinstance(tags, str):
            tags = {tags}
        else:
            tags = set(tags)

        if hasattr(self.model.config, "unsloth_version"):
            tags.add("unsloth")

        if "JOB_ID" in os.environ:
            tags.add("hf_jobs")

        tags.update(self._tag_names)

        # docstyle-ignore
        citation = textwrap.dedent(
            """\
            @article{shao2024deepseekmath,
                title        = {{DeepSeekMath: Pushing the Limits of Mathematical Reasoning in Open Language Models}},
                author       = {Zhihong Shao and Peiyi Wang and Qihao Zhu and Runxin Xu and Junxiao Song and Mingchuan Zhang and Y. K. Li and Y. Wu and Daya Guo},
                year         = 2024,
                eprint       = {arXiv:2402.03300},
            }
            """
        )

        model_card = generate_model_card(
            base_model=base_model,
            model_name=model_name,
            hub_model_id=self.hub_model_id,
            dataset_name=dataset_name,
            tags=tags,
            wandb_url=wandb.run.url if is_wandb_available() and wandb.run is not None else None,
            comet_url=get_comet_experiment_url(),
            trainer_name="GRPO",
            trainer_citation=citation,
            paper_title="DeepSeekMath: Pushing the Limits of Mathematical Reasoning in Open Language Models",
            paper_id="2402.03300",
        )

        model_card.save(os.path.join(self.args.output_dir, "README.md"))
class UnslothGRPOTrainer(_UnslothGRPOTrainer):
    """
    
Trainer for the Group Relative Policy Optimization (GRPO) method. This algorithm was initially proposed in the
paper [DeepSeekMath: Pushing the Limits of Mathematical Reasoning in Open Language
Models](https://huggingface.co/papers/2402.03300).

Example:

```python
from datasets import load_dataset
from trl import GRPOTrainer

dataset = load_dataset("trl-lib/tldr", split="train")
def reward_func(completions, **kwargs):
    # Dummy reward function that rewards completions with more unique letters.
    return [float(len(set(completion))) for completion in completions]
trainer = GRPOTrainer(
    model="Qwen/Qwen2-0.5B-Instruct",
    reward_funcs=reward_func,
    train_dataset=dataset,
)

trainer.train()
```

Args:
    model (`Union[str, PreTrainedModel]`):
        Model to be trained. Can be either:

        - A string, being the *model id* of a pretrained model hosted inside a model repo on huggingface.co, or a
          path to a *directory* containing model weights saved using
          [`~transformers.PreTrainedModel.save_pretrained`], e.g., `'./my_model_directory/'`. The model is loaded
          using [`~transformers.AutoModelForCausalLM.from_pretrained`] with the keyword arguments in
          `args.model_init_kwargs`.
        - A [`~transformers.PreTrainedModel`] object. Only causal language models are supported.
    reward_funcs (`Union[RewardFunc, list[RewardFunc]]`):
        Reward functions to be used for computing the rewards. To compute the rewards, we call all the reward
        functions with the prompts and completions and sum the rewards. Can be either:

        - A single reward function, such as:
            - A string: The *model ID* of a pretrained model hosted inside a model repo on huggingface.co, or a
            path to a *directory* containing model weights saved using
            [`~transformers.PreTrainedModel.save_pretrained`], e.g., `'./my_model_directory/'`. The model is loaded
            using [`~transformers.AutoModelForSequenceClassification.from_pretrained`] with `num_labels=1` and the
            keyword arguments in `args.model_init_kwargs`.
            - A [`~transformers.PreTrainedModel`] object: Only sequence classification models are supported.
            - A custom reward function: The function is provided with the prompts and the generated completions,
              plus any additional columns in the dataset. It should return a list of rewards. Custom reward
              functions can also return `None` when the reward is not applicable to those samples. This is useful
              for multi-task training where different reward functions apply to different types of samples. When a
              reward function returns `None` for a sample, that reward function is excluded from the reward
              calculation for that sample. For more details, see [Using a custom reward
              function](#using-a-custom-reward-function).

              The trainer's state is also passed to the reward function. The trainer's state is an instance of
              [`~transformers.TrainerState`] and can be accessed by accessing the `trainer_state` argument to the
              reward function's signature.
        - A list of reward functions, where each item can independently be any of the above types. Mixing different
        types within the list (e.g., a string model ID and a custom reward function) is allowed.
    args ([`GRPOConfig`], *optional*, defaults to `None`):
        Configuration for this trainer. If `None`, a default configuration is used.
    train_dataset ([`~datasets.Dataset`] or [`~datasets.IterableDataset`]):
        Dataset to use for training. It must include a column `"prompt"`. Any additional columns in the dataset is
        ignored. The format of the samples can be either:

        - [Standard](dataset_formats#standard): Each sample contains plain text.
        - [Conversational](dataset_formats#conversational): Each sample contains structured messages (e.g., role
          and content).
    eval_dataset ([`~datasets.Dataset`], [`~datasets.IterableDataset`] or `dict[str, Union[Dataset, IterableDataset]]`):
        Dataset to use for evaluation. It must meet the same requirements as `train_dataset`.
    processing_class ([`~transformers.PreTrainedTokenizerBase`], [`~transformers.ProcessorMixin`] or `None`, *optional*, defaults to `None`):
        Processing class used to process the data. The padding side must be set to "left". If `None`, the
        processing class is loaded from the model's name with [`~transformers.AutoProcessor.from_pretrained`]. A
        padding token, `tokenizer.pad_token`, must be set. If the processing class has not set a padding token,
        `tokenizer.eos_token` will be used as the default.
    reward_processing_classes (`Union[PreTrainedTokenizerBase, list[PreTrainedTokenizerBase]]`, *optional*, defaults to `None`):
        Processing classes corresponding to the reward functions specified in `reward_funcs`. Can be either:

        - A single processing class: Used when `reward_funcs` contains only one reward function.
        - A list of processing classes: Must match the order and length of the reward functions in `reward_funcs`.
        If set to `None`, or if an element of the list corresponding to a [`~transformers.PreTrainedModel`] is
        `None`, the tokenizer for the model is automatically loaded using
        [`~transformers.AutoTokenizer.from_pretrained`]. For elements in `reward_funcs` that are custom reward
        functions (not [`~transformers.PreTrainedModel`]), the corresponding entries in `reward_processing_classes`
        are ignored.
    callbacks (list of [`~transformers.TrainerCallback`], *optional*, defaults to `None`):
        List of callbacks to customize the training loop. Will add those to the list of default callbacks detailed
        in [here](https://huggingface.co/docs/transformers/main_classes/callback).

        If you want to remove one of the default callbacks used, use the [`~transformers.Trainer.remove_callback`]
        method.
    optimizers (`tuple[torch.optim.Optimizer, torch.optim.lr_scheduler.LambdaLR]`, *optional*, defaults to `(None, None)`):
        A tuple containing the optimizer and the scheduler to use. Will default to an instance of [`AdamW`] on your
        model and a scheduler given by [`get_linear_schedule_with_warmup`] controlled by `args`.
    peft_config ([`~peft.PeftConfig`], *optional*, defaults to `None`):
        PEFT configuration used to wrap the model. If `None`, the model is not wrapped.

    """
    def __init__(
        self,
        model,
        reward_funcs,
        args = None,
        train_dataset = None,
        eval_dataset = None,
        processing_class = None,
        reward_processing_classes = None,
        callbacks = None,
        optimizers = (None, None),
        peft_config = None,
        **kwargs
    ):
        if args is None: args = UnslothGRPOConfig()
        from unsloth.models._config_reuse import config_for_trainer, config_values, noting_config_changes
        args = config_for_trainer(args, locals().get('model'))
        _unsloth_config_given = config_values(args)
        _unsloth_precision_requested = tuple(getattr(args, k, False) for k in ('fp16', 'bf16', 'fp16_full_eval', 'bf16_full_eval'))
        use_bf16 = getattr(args, 'bf16', False)
        if type(use_bf16) is not bool: use_bf16 = False
        use_fp16 = getattr(args, 'fp16', False)
        if type(use_fp16) is not bool: use_fp16 = False
        force_float32 = False
        try:
            from unsloth_zoo.device_type import device_is_bf16_supported as _bf16_supported
        except Exception:
            _bf16_supported = torch.cuda.is_bf16_supported
        try:
            from unsloth_zoo.device_type import DEVICE_TYPE as _unsloth_device_type
        except Exception:
            _unsloth_device_type = None
        full_finetuning = getattr(model, '_unsloth_full_finetuning', None)
        if full_finetuning is None: full_finetuning = os.environ.get('UNSLOTH_ENABLE_FULL_FINETUNING', '0') == '1'
        from unsloth.models._utils import _model_forced_float32
        model_forced_float32 = _model_forced_float32(model)
        if model_forced_float32 and not (full_finetuning and _bf16_supported()):
            print('Unsloth: Switching to float32 training since model cannot work with float16')
            force_float32 = True
        mixed_precision_dtype = os.environ.get('UNSLOTH_MIXED_PRECISION', 'float32')
        dtype = getattr(model.config, 'dtype', None) or getattr(model.config, 'torch_dtype', None)
        if dtype is None: dtype = model.get_input_embeddings().weight.dtype
        from unsloth_zoo.utils import _get_dtype
        dtype = _get_dtype(dtype)
        float16 = dtype == torch.float16
        bfloat16 = dtype == torch.bfloat16
        float32 = dtype == torch.float32
        user_float32 = bool(getattr(model, '_unsloth_user_float32', False))
        if user_float32 and not float32:
            _unsloth_embed = model.get_input_embeddings() if hasattr(model, 'get_input_embeddings') else None
            if getattr(getattr(_unsloth_embed, 'weight', None), 'dtype', None) == torch.float32:
                float32, float16, bfloat16 = True, False, False
        if full_finetuning:
            if bfloat16 and use_fp16: use_fp16 = False
            if float16 and use_bf16: use_bf16 = False
        if not force_float32 and bfloat16 and use_fp16 and _unsloth_device_type == 'xpu' and not _bf16_supported():
            print('Unsloth: The model was loaded in bfloat16 on purpose, so training uses bfloat16 mixed precision instead of float16.')
            use_fp16 = False
            use_bf16 = True
            args.fp16 = False
            args.bf16 = True
        if not force_float32 and (float16 and use_bf16): raise TypeError('Unsloth: Model is in float16 precision but you want to use bfloat16 precision. Set fp16 to `True` and bf16 to `False`')
        if not force_float32 and (bfloat16 and use_fp16): raise TypeError('Unsloth: Model is in bfloat16 precision but you want to use float16 precision. Set fp16 to `False` and bf16 to `True`')
        keep_float32 = os.environ.get('UNSLOTH_FLOAT32_TRAINING', '0') == '1' and float32 and user_float32 and mixed_precision_dtype == 'float32' and not force_float32
        if keep_float32 and (use_bf16 or use_fp16):
            _unsloth_picked = getattr(args, '_unsloth_picked_precision', None)
            if _unsloth_picked is not None and _unsloth_picked[0] == (args.fp16, args.bf16):
                args.fp16, args.bf16, args.fp16_full_eval, args.bf16_full_eval = _unsloth_picked[1]
                use_bf16 = use_fp16 = False
            else:
                print('Unsloth: UNSLOTH_FLOAT32_TRAINING has no effect, because the config has ' + ('bf16' if use_bf16 else 'fp16') + ' = True (TRL sets bf16 = True itself when its config is imported before Unsloth). To train in float32, set bf16 = False and fp16 = False.')
        if force_float32:
            # Forced float32 training
            args.fp16 = False
            args.bf16 = False
            os.environ['ACCELERATE_MIXED_PRECISION'] = 'no'
            if hasattr(args, 'mixed_precision'): args.mixed_precision = 'no'
            # args.mixed_precision is a new argument which needs to be set now
        elif (not use_bf16 and not use_fp16) and mixed_precision_dtype == 'float32' and float32 and user_float32 and (keep_float32 or not _bf16_supported()):
            if keep_float32: print('Unsloth: UNSLOTH_FLOAT32_TRAINING is 1, so training stays in float32.')
            else: print('Unsloth: Model is in float32 and this device has no bfloat16 support, so training stays in float32. Pass fp16 = True to force float16 mixed precision instead.')
            args.fp16 = False
            args.bf16 = False
            os.environ['ACCELERATE_MIXED_PRECISION'] = 'no'
            if hasattr(args, 'mixed_precision'): args.mixed_precision = 'no'
        elif (not use_bf16 and not use_fp16) and mixed_precision_dtype == 'float32':
            # Mixed precision training. bf16 only if the GPU supports it; V100/T4 use fp16.
            use_bf16_amp = (not float16) and (_bf16_supported() or (bfloat16 and _unsloth_device_type == 'xpu'))
            use_fp16_amp = not use_bf16_amp
            if _unsloth_device_type == 'cpu' and not float16:
                from unsloth_zoo.cpu.runtime import cpu_autocast_dtype
                use_bf16_amp = cpu_autocast_dtype() == torch.bfloat16
                use_fp16_amp = float32 and cpu_autocast_dtype() == torch.float16
            amp = 'bf16' if use_bf16_amp else 'fp16' if use_fp16_amp else 'no'
            args.fp16 = use_fp16_amp
            args.bf16 = use_bf16_amp
            args._unsloth_picked_precision = ((use_fp16_amp, use_bf16_amp), _unsloth_precision_requested)
            os.environ['ACCELERATE_MIXED_PRECISION'] = amp
            if hasattr(args, 'mixed_precision'): args.mixed_precision = amp
            # args.mixed_precision is a new argument which needs to be set now
            print('Unsloth: Neither bf16 nor fp16 is set, so training uses ' + amp + ' mixed precision.')
            if use_bf16_amp and float32 and user_float32:
                print('Unsloth: You loaded the model in float32: its weights stay in float32, but most of the math runs in bf16. To train fully in float32 (slower, more memory), set os.environ[\'UNSLOTH_FLOAT32_TRAINING\'] = \'1\' before you create the trainer.')
        elif mixed_precision_dtype == 'bfloat16':
            # Both False since bfloat16 full finetuning doesn't do any autocasting.
            args.fp16 = False
            args.bf16 = False
            os.environ['ACCELERATE_MIXED_PRECISION'] = 'no'
            if hasattr(args, 'mixed_precision'): args.mixed_precision = 'no'
            # args.mixed_precision is a new argument which needs to be set now
        elif use_bf16 or use_fp16:
            # transformers <5 exported this itself from fp16/bf16; 5.x dropped the write, so an
            # explicit flag left it unset and GRPO readers defaulted to 'fp16', wrapping a
            # bfloat16 model in a float16 autocast. See unslothai/unsloth#4891.
            os.environ['ACCELERATE_MIXED_PRECISION'] = 'bf16' if use_bf16 else 'fp16'
            if hasattr(args, 'mixed_precision'): args.mixed_precision = 'bf16' if use_bf16 else 'fp16'
        from accelerate.state import AcceleratorState as _unsloth_state
        amp = 'bf16' if args.bf16 else 'fp16' if args.fp16 else 'no'
        _unsloth_shared = _unsloth_state._shared_state
        if _unsloth_shared.get('_mixed_precision', amp) != amp and _unsloth_shared.get('distributed_type') != 'DEEPSPEED':
            _unsloth_state._reset_state()
        
        if getattr(args, 'eval_dataset', None) is not None and getattr(args, 'eval_strategy', 'no') == 'no':
            args.eval_strategy = 'steps'
            if getattr(args, 'eval_steps', None) is None: args.eval_steps = 0.1
        ga_steps = getattr(args, 'gradient_accumulation_steps', None)
        if ga_steps is not None and ga_steps > 1:
            from transformers import __version__ as transformers_version
            if Version(transformers_version) <= Version('4.45.2'):
                print('**** Unsloth: Please use our fixed gradient_accumulation_steps by updating transformers, TRL and Unsloth!\n'
                      '`pip install --upgrade --no-cache-dir --force-reinstall --no-deps unsloth transformers trl unsloth_zoo`')
        from unsloth.models.rl_config_compat import keeps_chosen_eval_batch
        if getattr(args, 'eval_strategy', 'no') != 'no':
            eval_bsz = getattr(args, 'per_device_eval_batch_size', 8)
            eval_generations = getattr(args, 'num_generations_eval', None) or getattr(args, 'num_generations', None) or 1
            if eval_bsz == 8 and args.per_device_train_batch_size < eval_bsz and (args.per_device_train_batch_size * args.world_size) % eval_generations == 0 and not keeps_chosen_eval_batch(args, model, eval_generations):
                self._unsloth_eval_batch_before_shrink = eval_bsz
                args.per_device_eval_batch_size = args.per_device_train_batch_size
            if getattr(args, 'eval_accumulation_steps', None) is None and ga_steps is not None: args.eval_accumulation_steps = ga_steps
        fp16_full_eval = getattr(args, 'fp16_full_eval', False)
        if type(fp16_full_eval) is not bool: fp16_full_eval = False
        bf16_full_eval = getattr(args, 'bf16_full_eval', False)
        if type(bf16_full_eval) is not bool: bf16_full_eval = False
        if args.fp16 and bf16_full_eval: args.bf16_full_eval = False; args.fp16_full_eval = True
        if args.bf16 and fp16_full_eval: args.bf16_full_eval = True; args.fp16_full_eval = False
        if force_float32:
            args.bf16_full_eval = False
            args.fp16_full_eval = False
        elif os.environ.get('UNSLOTH_MIXED_PRECISION', 'float32') == 'bfloat16':
            args.bf16_full_eval = True
            args.fp16_full_eval = False
        elif not bf16_full_eval and not fp16_full_eval:
            args.bf16_full_eval = args.bf16
            args.fp16_full_eval = args.fp16
        if tuple(getattr(args, k, False) for k in ('fp16', 'bf16', 'fp16_full_eval', 'bf16_full_eval')) != _unsloth_precision_requested:
            from unsloth.models.loader_utils import sync_deepspeed_mixed_precision
            sync_deepspeed_mixed_precision(args)
        if model is not None:
            from unsloth.models.loader_utils import apply_deepspeed_zero3_model_setup
            apply_deepspeed_zero3_model_setup(model)
        if model is not None:
            _warnings_issued = getattr(model, 'warnings_issued', None)
            if _warnings_issued is None:
                model.warnings_issued = {}
            elif not isinstance(_warnings_issued, dict):
                try:
                    model.warnings_issued = dict(_warnings_issued)
                except Exception:
                    model.warnings_issued = {}
        if 'max_seq_length' not in locals() and not hasattr(args, 'max_seq_length'):
            pass
        else:
            model_max_seq_length = getattr(model, 'max_seq_length', None)
            args_max_seq_length  = getattr(args,  'max_seq_length', None)
            if args_max_seq_length is None and model_max_seq_length is not None:
                max_seq_length = model.max_seq_length
                if hasattr(args, 'max_seq_length'): args.max_seq_length = max_seq_length
            elif args_max_seq_length is not None and model_max_seq_length is not None:
                if args_max_seq_length > model_max_seq_length:
                    print('Unsloth: You set `max_seq_length` as ' + str(args_max_seq_length) + ' but '
                           'the maximum the model supports is ' + str(model_max_seq_length) + '. We shall reduce it.')
                    args.max_seq_length = model_max_seq_length
        if model is not None and hasattr(model, 'for_training'):
            _use_gc = model._unsloth_gradient_checkpointing if hasattr(model, '_unsloth_gradient_checkpointing') else getattr(args, 'gradient_checkpointing', True)
            model.for_training(use_gradient_checkpointing=_use_gc)
        if 'tokenizer' in locals() and hasattr(tokenizer, 'padding_side'): tokenizer.padding_side = 'right'
        if 'processing_class' in locals():
            if hasattr(processing_class, 'padding_side'): processing_class.padding_side = 'right'
            if hasattr(processing_class, 'tokenizer') and hasattr(processing_class.tokenizer, 'padding_side'): processing_class.tokenizer.padding_side = 'right'
        try:
            from unsloth.models.gguf_packed_head import densify_packed_output_heads as _unsloth_densify_packed_heads
        except ImportError:
            _unsloth_densify_packed_heads = None
        if _unsloth_densify_packed_heads is not None:
            from unsloth.models.gguf_packed_head import share_packed_output_head as _unsloth_share_packed_head
            if _unsloth_share_packed_head(model, args):
                _unsloth_densify_packed_heads = None
        if _unsloth_densify_packed_heads is not None:
            _unsloth_densify_packed_heads(model, reason = 'the GRPOTrainer loss scores a dense lm_head')
        other_metrics = []
        if not isinstance(reward_funcs, list): _reward_funcs = [reward_funcs]
        else: _reward_funcs = reward_funcs
        for reward_func in _reward_funcs:
            try:
                reward_func_name = reward_func.__name__
                if True:
                    other_metrics.append(f'rewards/{reward_func_name}/mean')
                if True:
                    other_metrics.append(f'rewards/{reward_func_name}/std')
                if False:
                    other_metrics.append(f'rewards/{reward_func_name}')
            except: pass
        
        from unsloth_zoo.logging_utils import PatchRLStatistics
        PatchRLStatistics('grpo_trainer', other_metrics)
        _unsloth_grpo_teacher_model = kwargs.pop('teacher_model', None)
        _unsloth_drop_trainer_reference(model)
        _unsloth_eot_processing_class = locals().get('tokenizer', None)
        if _unsloth_eot_processing_class is None: _unsloth_eot_processing_class = processing_class
        _unsloth_rl_end_of_turn_stop('grpo_trainer', model, _unsloth_eot_processing_class, train_dataset, args)
        
        # [TODO] Fix up DataParallel multiplying batch sizes
        # [TODO] DDP works, but DP seems to not work? [TODO]
        if getattr(args, "parallel_mode", None) == ParallelMode.NOT_DISTRIBUTED and args.n_gpu > 1:
            if getattr(args, "_n_gpu", 1) != 1:
                args._n_gpu = 1
        if "model" in locals():
            try:
                from unsloth.models._gc_config_default import honour_gradient_checkpointing_off
                honour_gradient_checkpointing_off(args, model)
            except Exception:
                pass
        if "model" in locals():
            from unsloth.models._rl_scoring_length import allow_rows_rounded_up
            allow_rows_rounded_up(args, locals().get("data_collator"), model, locals().get("ref_model"), locals().get("teacher_model"))
        if "model" in locals() and hasattr(model, "for_training"):
            _use_gc = model._unsloth_gradient_checkpointing if hasattr(model, '_unsloth_gradient_checkpointing') else getattr(args, 'gradient_checkpointing', True)
            model.for_training(use_gradient_checkpointing=_use_gc)
        elif "model" in locals() and model is not None:
            # A plain transformers / PEFT model: TRL's prepare_peft_model was stripped above.
            from unsloth.models._plain_model_prep import prepare_plain_model_for_training
            prepare_plain_model_for_training(args, model)
        if "model" in locals():
            try:
                from unsloth.models._ddp_defaults import unsloth_default_ddp_find_unused_parameters
                unsloth_default_ddp_find_unused_parameters(args, model)
            except Exception:
                pass
        from unsloth.import_fixes import naming_an_empty_dataset
        from unsloth._template_drops import counting_dropped_text
        with naming_an_empty_dataset(locals().get("train_dataset")), counting_dropped_text(locals().get("model")), noting_config_changes(args, _unsloth_config_given, locals().get("model")): super().__init__(
            model = model,
            reward_funcs = reward_funcs,
            args = args,
            train_dataset = train_dataset,
            eval_dataset = eval_dataset,
            processing_class = processing_class,
            reward_processing_classes = reward_processing_classes,
            callbacks = callbacks,
            optimizers = optimizers,
            peft_config = peft_config,**kwargs)
        if __import__("os").environ.get("UNSLOTH_DEBUG_NONFINITE", "0") not in ("", "0"):
            try:
                from unsloth.utils.nonfinite_debug import install_nonfinite_debug
                install_nonfinite_debug(self)
            except Exception as _unsloth_exc:
                print(f"Unsloth: could not enable the non-finite module check ({_unsloth_exc}).")
        # A tensor parallel model (tp_native.tp_trainer_setup) stays on its training path: for_inference would
        # route the decoder layers onto decode paths outside the tensor parallel regions.
        if "model" in locals() and hasattr(model, "for_inference") and not getattr(self, "_unsloth_tensor_parallel", False):
            model.for_inference()
        # Opt-in UNSLOTH_NVTX=1 phase ranges; a no-op otherwise.
        from unsloth.utils.nvtx_ranges import maybe_install_nvtx_ranges
        maybe_install_nvtx_ranges(self)
        if hasattr(self, 'neftune_hook_handle'):
            self.neftune_hook_handle.remove()
            if hasattr(self, 'neftune_hook_handle'): del self.neftune_hook_handle
        if getattr(args, 'neftune_noise_alpha', None) is not None:
            model.get_input_embeddings().neftune_noise_alpha = self.neftune_noise_alpha
        pass
        if hasattr(self, 'accelerator'):
            from unsloth.models._utils import _unsloth_forced_float32_grad_scaler
            _unsloth_forced_float32_grad_scaler(self, model)
            from unsloth.models._utils import _unsloth_fp16_amp_init_scale
            _unsloth_fp16_amp_init_scale(self)
            from unsloth.models._utils import _unsloth_fp16_skip_watch
            _unsloth_fp16_skip_watch(self)
            scaler = self.accelerator.scaler
            current_model = model
            while hasattr(current_model, 'model'):
                current_model.accelerator_scaler = scaler
                current_model = current_model.model
            current_model.accelerator_scaler = scaler
        pass
        if hasattr(self, 'train'):
            self.train = MethodType(prepare_for_training_mode(_unsloth_train_to_wrap(self)), self)
        pass
        if hasattr(self, 'llm') and self.llm is not None and hasattr(self.llm, 'get_tokenizer'):
            _vllm_tok = self.llm.get_tokenizer()
            _pc = getattr(self, 'processing_class', None) or getattr(self, 'tokenizer', None)
            if _vllm_tok is not None and _pc is not None and getattr(_pc, 'chat_template', None) is not None and getattr(_vllm_tok, 'chat_template', None) is None:
                _vllm_tok.chat_template = _pc.chat_template
        pass
        if getattr(self, 'aux_loss_enabled', False) and hasattr(getattr(self, 'model', None), 'config'):
            _text_config = self.model.config
            if hasattr(_text_config, 'get_text_config'): _text_config = _text_config.get_text_config()
            _n_experts = [getattr(_text_config, _k) for _k in ('num_local_experts', 'num_experts', 'n_routed_experts', 'moe_num_experts') if isinstance(getattr(_text_config, _k, None), int)]
            if _n_experts and all(_n <= 1 for _n in _n_experts):
                self.aux_loss_enabled = False
                _text_config.output_router_logits = False
        pass
        def _unsloth_zero3_needs_reentrant(args):
            _ds_plugin = getattr(args, 'deepspeed_plugin', None)
            _zero3 = _ds_plugin is not None and getattr(_ds_plugin, 'zero_stage', None) == 3
            if not _zero3:
                try:
                    from transformers.integrations import is_deepspeed_zero3_enabled as _is_z3
                    _zero3 = bool(_is_z3())
                except Exception:
                    _zero3 = False
            if not _zero3:
                return False
            try:
                from importlib.metadata import version as _ds_version
                from packaging.version import Version as _V
                return _V(_ds_version('deepspeed')) < _V('0.19.3')
            except Exception:
                return True
        _unsloth_vision = __import__('sys').modules.get('unsloth.models.vision')
        if getattr(self, 'aux_loss_enabled', False) and hasattr(_unsloth_vision, 'ensure_router_aux_non_reentrant'):
            if _unsloth_zero3_needs_reentrant(getattr(self, 'args', None)):
                _unsloth_vision.keep_router_aux_reentrant(getattr(self, 'model', None))
            else:
                _unsloth_vision.ensure_router_aux_non_reentrant(getattr(self, 'model', None))
        if getattr(self, 'aux_loss_enabled', False) and getattr(getattr(self, 'args', None), 'gradient_checkpointing', False):
            _gc_kwargs = getattr(self.args, 'gradient_checkpointing_kwargs', None)
            _gc_type = str(getattr(getattr(getattr(self, 'model', None), 'config', None), 'model_type', '') or '').lower()
            if (
                isinstance(_gc_kwargs, dict) and _gc_kwargs.get('use_reentrant') is True
                and getattr(self.args, '_unsloth_pinned_reentrant', False)
                and not _gc_type.startswith(('gemma3n', 'gemma4'))
                and not _unsloth_zero3_needs_reentrant(self.args)
            ):
                _gc_kwargs['use_reentrant'] = False
                if isinstance(getattr(self.args, 'activation_checkpointing_kwargs', None), dict):
                    self.args.activation_checkpointing_kwargs['use_reentrant'] = False
        pass
        if getattr(self, 'vllm_generation', None) is not None:
            self.vllm_generation._unsloth_vllm_sampling_params = getattr(getattr(self, 'args', None), 'vllm_sampling_params', None)
        pass
        _unsloth_overrides = getattr(self.args, 'generation_kwargs', None) or {}
        self._unsloth_rollout_temperature = None if 'temperature' in _unsloth_overrides else getattr(self, 'temperature', None)
        try:
            from unsloth.models._vllm_batch_cap import grpo_check_max_num_seqs as _unsloth_check_max_num_seqs
            _unsloth_check_max_num_seqs(self)
        except ImportError:
            pass
        try:
            from unsloth.models._reward_model_batching import wrap_reward_models as _unsloth_wrap_reward_models
            _unsloth_wrap_reward_models(self)
        except ImportError:
            pass
        from unsloth.models._on_policy_distillation import grpo_setup_distillation as _unsloth_grpo_setup_distillation
        from unsloth.models._on_policy_distillation import grpo_check_sampler_kl as _unsloth_grpo_check_sampler_kl
        _unsloth_grpo_setup_distillation(self, locals().get('_unsloth_grpo_teacher_model', None))
        _unsloth_grpo_check_sampler_kl(self)
        try:
            from unsloth_zoo.vision_dedup import install_image_dedup as _unsloth_install_image_dedup
        except ImportError:
            _unsloth_install_image_dedup = None
        if _unsloth_install_image_dedup is not None:
            for _unsloth_dedup_model in (getattr(self, 'model', None),):
                _unsloth_install_image_dedup(_unsloth_dedup_model)
        pass
        # R3 replays vLLM's rollout routes (fast_inference); R2 (UNSLOTH_GRPO_ROUTING_REPLAY_R2=1) replays pi_old's, no vLLM needed.
        _unsloth_replay_on = os.environ.get('UNSLOTH_GRPO_ROUTING_REPLAY', '0') == '1' and hasattr(model, 'vllm_engine')
        if _unsloth_replay_on or os.environ.get('UNSLOTH_GRPO_ROUTING_REPLAY_R2', '0') == '1':
            try:
                from unsloth_zoo.routing_replay import install_routing_replay
            except ImportError:
                print('Unsloth: MoE routing replay needs a newer unsloth_zoo: pip install -U unsloth_zoo')
            else:
                from unsloth.models._routing_replay import routing_replay_hook_snapshot, prepare_routing_replay, isolate_eval_routes
                # TRL scores the PEFT reference through self.model.disable_adapter(), so prepare that object.
                _unsloth_replay_model = getattr(self, 'model', None)
                _unsloth_replay_model = model if _unsloth_replay_model is None else _unsloth_replay_model
                _unsloth_replay_hooks_before = routing_replay_hook_snapshot(_unsloth_replay_model)
                install_routing_replay(model, getattr(model, 'vllm_engine', None), getattr(self, 'processing_class', None))
                # Pick the router weight formulas outside compilation; PEFT reference scoring routes naturally.
                prepare_routing_replay(_unsloth_replay_model, _unsloth_replay_hooks_before)
                isolate_eval_routes(self)
        pass
        
pass


if hasattr(logger, "addFilter"):
    import logging
    class HideLoggingMessage(logging.Filter):
        def __init__(self, text): self.text = text
        def filter(self, x): return not (self.text in x.getMessage())
    pass
    logger.addFilter(HideLoggingMessage("`use_cache=True`"))


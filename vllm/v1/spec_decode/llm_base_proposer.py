# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import os
from contextlib import contextmanager
from importlib.util import find_spec
from typing import Any, cast

import numpy as np
import torch
import torch.nn as nn

import vllm.envs as envs
from vllm.config import (
    CUDAGraphMode,
    VllmConfig,
    get_layers_from_vllm_config,
    replace,
)
from vllm.distributed.parallel_state import get_pp_group
from vllm.forward_context import BatchDescriptor, set_forward_context
from vllm.logger import init_logger
from vllm.model_executor.layers.attention_layer_base import AttentionLayerBase
from vllm.model_executor.model_loader import get_model
from vllm.model_executor.models import supports_multimodal
from vllm.model_executor.models.deepseek_eagle3 import Eagle3DeepseekV2ForCausalLM
from vllm.model_executor.models.interfaces import SupportsMultiModal
from vllm.model_executor.models.llama_eagle3 import Eagle3LlamaForCausalLM
from vllm.model_executor.models.qwen3_dflash import DFlashQwen3ForCausalLM
from vllm.multimodal import MULTIMODAL_REGISTRY
from vllm.platforms import current_platform
from vllm.utils.platform_utils import is_pin_memory_available
from vllm.v1.attention.backend import CommonAttentionMetadata
from vllm.v1.attention.backends.registry import AttentionBackendEnum
from vllm.v1.attention.backends.triton_attn import TritonAttentionMetadata
from vllm.v1.attention.backends.utils import NULL_BLOCK_ID
from vllm.v1.cudagraph_dispatcher import CudagraphDispatcher
from vllm.v1.kv_cache_interface import KVCacheConfig, UniformTypeKVCacheSpecs
from vllm.v1.sample.metadata import SamplingMetadata
from vllm.v1.sample.sampler import _SAMPLING_EPS
from vllm.v1.spec_decode.metadata import SpecDecodeMetadata
from vllm.v1.spec_decode.timing import get_spec_timer
from vllm.v1.spec_decode.utils import (
    PADDING_SLOT_ID,
    compute_new_slot_mapping,
    copy_and_expand_eagle_inputs_kernel,
    eagle_prepare_inputs_padded_kernel,
    eagle_prepare_next_token_padded_kernel,
    eagle_step_update_slot_mapping_and_metadata,
    extend_all_queries_by_N,
    next_power_of_2,
)
from vllm.v1.utils import CpuGpuBuffer, record_function_or_nullcontext
from vllm.v1.worker.dp_utils import coordinate_batch_across_dp
from vllm.v1.worker.gpu_input_batch import CachedRequestState, InputBatch
from vllm.v1.worker.utils import AttentionGroup

logger = init_logger(__name__)


class SpecDecodeBaseProposer:
    def __init__(
        self,
        vllm_config: VllmConfig,
        device: torch.device,
        pass_hidden_states_to_model: bool,
        runner=None,
    ):
        self.vllm_config = vllm_config
        assert vllm_config.speculative_config is not None
        self.speculative_config = vllm_config.speculative_config
        self.draft_model_config = self.speculative_config.draft_model_config
        self.method = self.speculative_config.method
        self.pass_hidden_states_to_model = pass_hidden_states_to_model

        self.device = device
        self.dtype = vllm_config.model_config.dtype
        self.max_model_len = vllm_config.model_config.max_model_len
        self.dp_rank = vllm_config.parallel_config.data_parallel_rank
        self.num_speculative_tokens = self.speculative_config.num_speculative_tokens

        # We need to get the hidden size from the draft model config because
        # the draft model's hidden size can be different from the target model's
        # hidden size (e.g., Llama 3.3 70B).
        self.hidden_size = self.draft_model_config.get_hidden_size()
        self.inputs_embeds_size = self.draft_model_config.get_inputs_embeds_size()

        # DeepSeek V4 MTP consumes the target's pre-hc_head residual stream,
        # shape (T, hc_mult * hidden_size). Expand the hidden_states buffer
        # so target_hidden_states fits; detect DeepseekV4 via draft hf_config.
        draft_hf_config = self.draft_model_config.hf_config
        if hasattr(draft_hf_config, "compress_ratios") and hasattr(
            draft_hf_config, "hc_mult"
        ):
            self.hidden_size = self.hidden_size * draft_hf_config.hc_mult

        # Unifying eagle, draft model, and parallel drafting support.
        # DFlash always uses parallel drafting (all tokens in one pass),
        # but has an additional slot for the next_token_id (does not shift like EAGLE)
        self.parallel_drafting: bool = self.speculative_config.parallel_drafting
        self.extra_slots_per_request = (
            1 if not self.parallel_drafting else self.num_speculative_tokens
        )
        self.net_num_new_slots_per_request = self.extra_slots_per_request - (
            1 if (self.pass_hidden_states_to_model and self.method != "dflash") else 0
        )
        self.needs_extra_input_slots = self.net_num_new_slots_per_request > 0

        # When True, all draft steps reuse the same position as the
        # first step instead of advancing by one each iteration.
        # Used by draft models with Q-only attention that share KV
        # with the target and always predict from the same position.
        self.constant_draft_positions: bool = False

        self.parallel_drafting_token_id: int = 0
        self.parallel_drafting_hidden_state_tensor: torch.Tensor | None = None
        if self.parallel_drafting:
            self._init_parallel_drafting_params()
        self.use_local_argmax_reduction: bool = (
            self.speculative_config.use_local_argmax_reduction
        )

        self.max_batch_size = vllm_config.scheduler_config.max_num_seqs
        self.max_num_tokens = vllm_config.scheduler_config.max_num_batched_tokens
        self.token_arange_np = np.arange(self.max_num_tokens)

        # Can be specialized by methods like DFlash to reduce the limit
        self.max_query_tokens = self.max_num_tokens
        self.max_positions = self.max_num_tokens

        # Multi-modal data support
        self.mm_registry = MULTIMODAL_REGISTRY
        self.supports_mm_inputs = self.mm_registry.supports_multimodal_inputs(
            vllm_config.model_config
        )

        self.draft_attn_groups: list[AttentionGroup] = []
        self.kv_cache_gid: int = -1
        self.eagle3_use_aux_hidden_state: bool = (
            self._get_eagle3_use_aux_hidden_state_from_config()
        )

        self.compilation_config = self.vllm_config.compilation_config

        # When True, the draft decode loop (uniform query_len==1 decode) is
        # captured/replayed with FULL cudagraphs. Subclasses that support this
        # (e.g. DraftModelProposer) set it; EAGLE-style proposers leave it False
        # and keep PIECEWISE-only behavior. See initialize_cudagraph_keys.
        self.use_full_cudagraph_decode = False

        # Cudagraph dispatcher for PIECEWISE-only dispatching in eagle.
        # Keys are initialized later via initialize_cudagraph_keys() called from
        # gpu_model_runner._check_and_update_cudagraph_mode after
        # adjust_cudagraph_sizes_for_spec_decode is called.
        self.cudagraph_dispatcher = CudagraphDispatcher(self.vllm_config)

        # persistent buffers for cuda graph
        self.input_ids = torch.zeros(
            self.max_num_tokens, dtype=torch.int32, device=device
        )
        # Use draft model's M-RoPE setting, not target model's
        # Draft models may be text-only even if target is multimodal
        self.uses_mrope = self.draft_model_config.uses_mrope
        self.uses_xdrope_dim = self.vllm_config.model_config.uses_xdrope_dim
        self.draft_uses_xdrope_dim = self.draft_model_config.uses_xdrope_dim
        if self.uses_mrope:
            # NOTE: `mrope_positions` is implemented with one additional dummy
            # position on purpose to make it non-contiguous so that it can work
            # with torch compile.
            # See detailed explanation in https://github.com/vllm-project/vllm/pull/12128#discussion_r1926431923

            # NOTE: When M-RoPE is enabled, position ids are 3D regardless of
            # the modality of inputs. For text-only inputs, each dimension has
            # identical position IDs, making M-RoPE functionally equivalent to
            # 1D-RoPE.
            # See page 5 of https://arxiv.org/abs/2409.12191
            self.mrope_positions = torch.zeros(
                (3, self.max_positions + 1), dtype=torch.int64, device=device
            )
        elif self.uses_xdrope_dim > 0 and self.draft_uses_xdrope_dim > 0:
            self.xdrope_positions = torch.zeros(
                (self.uses_xdrope_dim, self.max_positions + 1),
                dtype=torch.int64,
                device=device,
            )
        else:
            # RoPE need (max_num_tokens,)
            self.positions = torch.zeros(
                self.max_positions,
                dtype=torch.int64,
                device=device,
            )
        self.hidden_states = torch.zeros(
            (self.max_num_tokens, self.hidden_size), dtype=self.dtype, device=device
        )

        # Drafter-owned persistent block_table / seq_lens buffers, used to give
        # the FULL-cudagraph draft decode loop stable addresses across propose
        # calls. Allocated lazily on first use (block_table width depends on the
        # runtime block table shape). See _bind_persistent_decode_buffers.
        self._cg_block_table: torch.Tensor | None = None
        self._cg_seq_lens: torch.Tensor | None = None
        # query_start_loc buffer for the first draft pass (stride q0, not 1).
        self._cg_f0_qsl: torch.Tensor | None = None

        # Debug/verification facility (off by default, zero cost when off):
        # VLLM_DRAFT_VERIFY_GRAPH=1 re-runs each FULL-cudagraph draft forward
        # EAGERLY on the identical input buffers and reports how far the graph
        # replay drifts from eager (max/mean abs hidden-state diff + how often
        # the greedy draft argmax flips). Trajectory-free: same inputs, graph vs
        # eager, so it isolates graph-vs-eager numerics from acceptance-level
        # trajectory divergence. Doubles the relevant draft compute while on.
        self._verify_graph: bool = (
            os.getenv("VLLM_DRAFT_VERIFY_GRAPH", "0") == "1"
        )
        self._verify_log_interval: int = int(
            os.getenv("VLLM_DRAFT_VERIFY_INTERVAL", "50")
        )
        self._verify_stats: dict[str, list[float]] = {}

        # Dynamic-SD "skip drafter forward_0 at K=0" state (see
        # envs.VLLM_DSD_SKIP_DRAFT_AT_K0). When enabled, forward_0 is skipped on
        # steps the schedule sets K=0, and the drafter KV is caught up by a
        # bounded resync. _dsd_steps_since_sync counts consecutive skipped
        # (K=0) steps since the drafter KV was last written; the drain-optimized
        # design assumes a uniform per-request gap (at K=0 every request advances
        # exactly one token/step), so a single global counter suffices. Zero
        # behavioral effect unless the skip path (added separately) reads these.
        self._dsd_skip_k0: bool = envs.VLLM_DSD_SKIP_DRAFT_AT_K0
        self._dsd_sync_interval: int = max(1, envs.VLLM_DSD_SYNC_INTERVAL)
        self._dsd_steps_since_sync: int = 0

        # Will be set when we initialize the attention backend
        self.block_size: int = -1

        # We need +1 here because the arange is used to set query_start_loc,
        # which has one more element than batch_size.
        max_num_slots_for_arange = max(self.max_batch_size + 1, self.max_num_tokens)
        self.arange = torch.arange(
            max_num_slots_for_arange, device=device, dtype=torch.int32
        )

        if self.needs_extra_input_slots:
            self._raise_if_padded_drafter_batch_disabled()
            self._warn_if_multimodal()
            self._raise_if_mrope()

        self.is_rejected_token_mask: torch.Tensor | None = None
        self.is_masked_token_mask: torch.Tensor | None = None
        if self.needs_extra_input_slots:
            # For draft models and parallel drafting, we need to keep track of
            # which tokens are rejected to update the slot mapping with padding slots.
            self.is_rejected_token_mask = torch.zeros(
                (self.max_num_tokens,), dtype=torch.bool, device=device
            )
            # For parallel drafting, we also need to keep track of which tokens
            # are parallel-padding tokens used to sample at later positions.
            # We populate this tensor even when using draft models for simplicity.
            self.is_masked_token_mask = torch.zeros(
                (self.max_num_tokens,), dtype=torch.bool, device=device
            )

        self.inputs_embeds = torch.zeros(
            (self.max_num_tokens, self.inputs_embeds_size),
            dtype=self.dtype,
            device=device,
        )

        self.backup_next_token_ids = CpuGpuBuffer(
            self.max_batch_size,
            dtype=torch.int32,
            pin_memory=is_pin_memory_available(),
            device=device,
            with_numpy=True,
        )

        self._slot_mapping_buffer = torch.zeros(
            self.max_positions,
            dtype=torch.int64,
            device=device,
        )

        # Determine allowed attention backends once during initialization.
        self.allowed_attn_types: tuple | None = None
        if current_platform.is_rocm():
            from vllm.v1.attention.backends.mla.indexer import (
                DeepseekV32IndexerMetadata,
            )
            from vllm.v1.attention.backends.mla.rocm_aiter_mla_sparse import (
                ROCMAiterMLASparseMetadata,
            )
            from vllm.v1.attention.backends.rocm_attn import RocmAttentionMetadata

            rocm_types = [
                TritonAttentionMetadata,
                RocmAttentionMetadata,
                ROCMAiterMLASparseMetadata,
                DeepseekV32IndexerMetadata,
            ]
            # ROCM_AITER_FA is an optional backend
            # We check is_enabled() here to avoid importing the backend module during
            # auto-discovery when VLLM_ROCM_USE_AITER=0, which would trigger aiter
            # import and JIT compilation warnings. Explicit backend selection via
            # attention_config still works because the backend module is loaded
            # directly when selected, not through this auto-discovery path.
            # Check if backend module exists to allow explicit selection
            if find_spec(
                AttentionBackendEnum.ROCM_AITER_FA.get_path(include_classname=False)
            ):
                from vllm.v1.attention.backends.rocm_aiter_fa import (
                    AiterFlashAttentionMetadata,
                )

                rocm_types.append(AiterFlashAttentionMetadata)

            # TRITON_MLA backend support for MLA models (e.g., DeepSeek)
            from vllm.model_executor.layers.attention.mla_attention import (
                MLACommonMetadata,
            )

            rocm_types.append(MLACommonMetadata)

            # FlexAttention backend support
            from vllm.v1.attention.backends.flex_attention import FlexAttentionMetadata

            rocm_types.append(FlexAttentionMetadata)

            self.allowed_attn_types = tuple(rocm_types)

    def _raise_if_padded_drafter_batch_disabled(self):
        if self.speculative_config.disable_padded_drafter_batch:
            raise NotImplementedError(
                "Speculative Decoding with draft models or parallel drafting only "
                "supports padded drafter batch. Please unset "
                "disable_padded_drafter_batch in the speculative_config."
            )

    def _warn_if_multimodal(self):
        if self.supports_mm_inputs:
            logger.warning(
                "Speculative Decoding with draft models or parallel drafting "
                "does not fully support multimodal models yet. "
                "Proceeding with text-only speculative decoding."
            )

    def _raise_if_mrope(self):
        if self.draft_model_config.uses_mrope:
            raise NotImplementedError(
                "Speculative Decoding with draft models or parallel drafting "
                "does not support M-RoPE yet"
            )

    def _init_parallel_drafting_params(self):
        # For parallel drafting, we need the token ID to use for masked slots
        # And for EAGLE + parallel drafting, we need the hidden state tensor to use
        # for those masked slots.

        model_hf_config = self.draft_model_config.hf_config
        # DFlash stores mask_token_id in dflash_config
        dflash_config = getattr(model_hf_config, "dflash_config", None)
        if dflash_config and "mask_token_id" in dflash_config:
            self.parallel_drafting_token_id = dflash_config["mask_token_id"]
        elif hasattr(model_hf_config, "pard_token"):
            self.parallel_drafting_token_id = model_hf_config.pard_token
        elif hasattr(model_hf_config, "ptd_token_id"):
            self.parallel_drafting_token_id = model_hf_config.ptd_token_id
        else:
            raise ValueError(
                "For parallel drafting, the draft model config must have "
                "`pard_token`, `ptd_token_id`, or "
                "`dflash_config.mask_token_id` specified in its config.json."
            )

        if self.pass_hidden_states_to_model:
            self.parallel_drafting_hidden_state_tensor = torch.empty(
                self.hidden_size, dtype=self.dtype, device=self.device
            )

    def _get_positions(self, num_tokens: int):
        if self.uses_mrope:
            return self.mrope_positions[:, :num_tokens]
        if self.uses_xdrope_dim > 0 and self.draft_uses_xdrope_dim > 0:
            return self.xdrope_positions[:, :num_tokens]
        return self.positions[:num_tokens]

    def _set_positions(self, num_tokens: int, positions: torch.Tensor):
        if self.uses_mrope:
            self.mrope_positions[:, :num_tokens] = positions
        elif self.uses_xdrope_dim > 0 and self.draft_uses_xdrope_dim > 0:
            self.xdrope_positions[:, :num_tokens] = positions
        else:
            # Convert M-RoPE positions if target model uses M-RoPE
            # but draft doesn't, For text inputs, all M-RoPE
            # dimensions are identical
            if self.vllm_config.model_config.uses_mrope:
                positions = positions[0]
            self.positions[:num_tokens] = positions

    def _get_slot_mapping(
        self,
        num_tokens: int,
        slot_mapping: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        """Return slot_mapping dict for EAGLE layers.

        If slot_mapping is provided, copies it into the buffer first.
        """
        if slot_mapping is not None:
            num_actual = slot_mapping.shape[0]
            self._slot_mapping_buffer[:num_actual].copy_(slot_mapping)
            if num_tokens > num_actual:
                self._slot_mapping_buffer[num_actual:num_tokens].fill_(PADDING_SLOT_ID)

        view = self._slot_mapping_buffer[:num_tokens]
        return {name: view for name in self._draft_attn_layer_names}

    def initialize_cudagraph_keys(self, cudagraph_mode: CUDAGraphMode) -> None:
        """Initialize cudagraph dispatcher keys for the drafter.

        Only supports PIECEWISE cudagraphs (via mixed_mode).
        This should be called after adjust_cudagraph_sizes_for_spec_decode.
        """
        if (
            not self.speculative_config.enforce_eager
            and cudagraph_mode.mixed_mode()
            in [CUDAGraphMode.PIECEWISE, CUDAGraphMode.FULL]
        ):
            eagle_cudagraph_mode = CUDAGraphMode.PIECEWISE
        else:
            eagle_cudagraph_mode = CUDAGraphMode.NONE

        self.cudagraph_dispatcher.initialize_cudagraph_keys(eagle_cudagraph_mode)

    def _greedy_sample(self, hidden_states: torch.Tensor) -> torch.Tensor:
        """Greedy-sample draft tokens from hidden states."""
        if self.use_local_argmax_reduction:
            return self.model.get_top_tokens(hidden_states)
        return self.model.compute_logits(hidden_states).argmax(dim=-1)

    def propose(
        self,
        num_speculative_tokens: int,
        # [num_tokens]
        target_token_ids: torch.Tensor,
        # [num_tokens] or [3, num_tokens] when M-RoPE is enabled
        target_positions: torch.Tensor,
        # [num_tokens, hidden_size]
        target_hidden_states: torch.Tensor,
        # [batch_size]
        next_token_ids: torch.Tensor,
        token_indices_to_sample: torch.Tensor | None,
        common_attn_metadata: CommonAttentionMetadata,
        sampling_metadata: SamplingMetadata,
        mm_embed_inputs: tuple[list[torch.Tensor], torch.Tensor] | None = None,
        num_rejected_tokens_gpu: torch.Tensor | None = None,
        slot_mappings: dict[str, torch.Tensor]
        | list[dict[str, torch.Tensor]]
        | None = None,
    ) -> torch.Tensor:
        # Dynamic speculative decoding may change K per step; the scheduler
        # passes the K to use for this step. For static configs this equals the
        # configured num_speculative_tokens.
        self.num_speculative_tokens = num_speculative_tokens
        batch_size = common_attn_metadata.batch_size()
        timer = get_spec_timer()

        if self.method in ("eagle3", "dflash"):
            assert isinstance(
                self.model,
                (
                    Eagle3LlamaForCausalLM,
                    Eagle3DeepseekV2ForCausalLM,
                    DFlashQwen3ForCausalLM,
                ),
            )
            target_hidden_states = self.model.combine_hidden_states(
                target_hidden_states
            )
            assert target_hidden_states.shape[-1] == self.hidden_size

        with (
            timer.time("draft: setup", cuda=False),
            record_function_or_nullcontext("draft: setup"),
        ):
            num_tokens, token_indices_to_sample, common_attn_metadata = (
                self.set_inputs_first_pass(
                    target_token_ids=target_token_ids,
                    next_token_ids=next_token_ids,
                    target_positions=target_positions,
                    target_hidden_states=target_hidden_states,
                    token_indices_to_sample=token_indices_to_sample,
                    cad=common_attn_metadata,
                    num_rejected_tokens_gpu=num_rejected_tokens_gpu,
                )
            )

            # The first draft pass (forward_0) scores the target's just-verified
            # tokens. In steady-state spec decode it is a fixed-shape uniform
            # MULTI-QUERY batch (num_reqs requests, each with q0 = max_query_len
            # query tokens), the same shape the TARGET model FULL-captures for
            # its spec-decode verify. It can be FULL-cudagraph captured (one
            # graph per num_reqs) IF built the way the target builds it: with
            # AOT scheduling (fast_build=False) so FA3's persistent
            # scheduler_metadata buffer -- which resets the tile-count semaphore
            # each replay -- is populated. Without it the multi-query tile
            # scheduler is not reset across replays and corrupts drafts, scaling
            # with num_reqs. Eligibility (see _first_pass_full_eligible) also
            # requires AOT to be available (not batch-invariant) and the token
            # count to keep max_num_splits fixed for cudagraph.
            first_pass_full = self._first_pass_full_eligible(
                common_attn_metadata, num_tokens
            )
            if first_pass_full:
                first_pass_num_reqs = common_attn_metadata.batch_size()
                self._bind_persistent_first_pass_buffers(
                    common_attn_metadata, first_pass_num_reqs, num_tokens
                )
                # Pin the baked max_seqlen_k to the model max so it covers
                # sequences as they grow, and so the AOT schedule is computed
                # against a constant bound every step (mirrors the target's
                # capture-time max_seq_len and the decode loop's pin).
                common_attn_metadata.max_seq_len = self.max_model_len

            per_group_attn_metadata, per_layer_attn_metadata = (
                self.build_per_group_and_layer_attn_metadata(
                    common_attn_metadata, for_full_capture=first_pass_full
                )
            )

            if first_pass_full:
                cudagraph_runtime_mode = CUDAGraphMode.FULL
                num_input_tokens = num_tokens
                num_tokens_across_dp = None
                batch_desc = BatchDescriptor(
                    num_tokens=num_tokens,
                    num_reqs=first_pass_num_reqs,
                    uniform=True,
                )
            else:
                (
                    cudagraph_runtime_mode,
                    num_input_tokens,
                    num_tokens_across_dp,
                    batch_desc,
                ) = self._determine_batch_execution_and_padding(num_tokens)

            model_kwargs, slot_mapping_size = self.build_model_inputs_first_pass(
                num_tokens, num_input_tokens, mm_embed_inputs
            )

        fp_slot_mapping = self._get_slot_mapping(
            slot_mapping_size, common_attn_metadata.slot_mapping
        )
        with (
            self._maybe_full_cudagraph_capture(cudagraph_runtime_mode, batch_desc),
            set_forward_context(
                per_layer_attn_metadata,
                self.vllm_config,
                num_tokens=num_input_tokens,
                num_tokens_across_dp=num_tokens_across_dp,
                cudagraph_runtime_mode=cudagraph_runtime_mode,
                batch_descriptor=batch_desc,
                slot_mapping=fp_slot_mapping,
            ),
        ):
            with (
                timer.time("draft: forward_0"),
                record_function_or_nullcontext("draft: forward_0"),
            ):
                ret_hidden_states = self.model(**model_kwargs)
            if not self.model_returns_tuple():
                last_hidden_states = ret_hidden_states
                hidden_states = last_hidden_states
            else:
                last_hidden_states, hidden_states = ret_hidden_states

        if self._verify_graph and cudagraph_runtime_mode == CUDAGraphMode.FULL:
            self._verify_graph_vs_eager(
                phase="forward_0",
                model_kwargs=model_kwargs,
                per_layer_attn_metadata=per_layer_attn_metadata,
                batch_desc=batch_desc,
                num_input_tokens=num_input_tokens,
                num_tokens_across_dp=num_tokens_across_dp,
                slot_mapping_dict=fp_slot_mapping,
                n_compare=num_tokens,
                graph_last_hidden=last_hidden_states,
            )

        sample_hidden_states = last_hidden_states[token_indices_to_sample]

        # No draft tokens requested (e.g. Dynamic SD decided K=0).
        # The forward_0 pass above already ran to keep the drafter KV cache in
        # sync, so just return an empty tensor.
        if self.num_speculative_tokens == 0:
            return torch.empty(
                batch_size,
                0,
                device=sample_hidden_states.device,
                dtype=torch.int64,
            )

        # Early exit if there is only one draft token to be generated.
        if self.num_speculative_tokens == 1 or self.parallel_drafting:
            with timer.time("draft: sample"):
                draft_token_ids = self._greedy_sample(sample_hidden_states)
            return draft_token_ids.view(-1, self.num_speculative_tokens)

        if self.uses_mrope:
            positions = self.mrope_positions[:, token_indices_to_sample]
        else:
            positions = self.positions[token_indices_to_sample]
        hidden_states = hidden_states[token_indices_to_sample]

        if self.constant_draft_positions:
            # Write the sampling positions into the front of the
            # positions buffer so that subsequent loop iterations
            # (which read via _get_positions) use the correct values.
            self.positions[:batch_size] = positions

        with timer.time("draft: sample"):
            draft_token_ids = self._greedy_sample(sample_hidden_states)

        if self.allowed_attn_types is not None:
            for group_md in per_group_attn_metadata:
                if not isinstance(group_md, self.allowed_attn_types):
                    raise ValueError(
                        f"Unsupported attention metadata type for speculative "
                        "decoding with num_speculative_tokens > 1: "
                        f"{type(group_md)}. Supported types are: "
                        f"{self.allowed_attn_types}"
                    )

        # Generate the remaining draft tokens.
        draft_token_ids_list = [draft_token_ids]

        cudagraph_runtime_mode, input_batch_size, batch_size_across_dp, loop_batch_desc = (
            self._determine_batch_execution_and_padding(
                batch_size, uniform_decode=self.use_full_cudagraph_decode
            )
        )
        # The padded-metadata path applies only when the loop is dispatched to a
        # FULL decode cudagraph. Registered FULL decode keys never exceed
        # max_num_seqs (their sizes are <= uniform_decode_query_len * max_num_seqs
        # == max_batch_size), so input_batch_size is guaranteed to fit the
        # drafter's persistent buffers. When the loop falls to PIECEWISE/eager
        # (e.g. cudagraph capture sizes that don't cover the query_len==1 decode),
        # there is no capture/replay, so we keep the real batch_size and avoid
        # padding past the buffer size.
        use_full_decode_graph = (
            self.use_full_cudagraph_decode
            and cudagraph_runtime_mode == CUDAGraphMode.FULL
        )
        # Size the loop's attention metadata at the padded graph bucket
        # (input_batch_size), not the real batch_size: the FULL decode graph
        # bakes its query-token / request count, so it must be built at the
        # constant padded count for every capture and replay. Rows beyond the
        # real batch are seq_len-0 padding (set in _bind_persistent_decode_buffers).
        md_size = input_batch_size if use_full_decode_graph else batch_size
        common_attn_metadata.num_actual_tokens = md_size
        common_attn_metadata.max_query_len = 1
        common_attn_metadata.query_start_loc = self.arange[: md_size + 1]
        common_attn_metadata.query_start_loc_cpu = torch.from_numpy(
            self.token_arange_np[: md_size + 1]
        ).clone()

        # For FULL cudagraph replay, the draft attention must read block_table
        # and seq_lens from stable (drafter-owned) addresses across propose
        # calls (the runner hands a fresh common_attn_metadata each step). All
        # other loop tensors (input_ids, positions, slot_mapping,
        # query_start_loc) already live in drafter-owned persistent buffers.
        if use_full_decode_graph:
            self._bind_persistent_decode_buffers(
                common_attn_metadata, batch_size, input_batch_size
            )
            # max_seq_len reaches FA3 as the baked max_seqlen_k scalar of the
            # captured graph. The graph is captured at the seq_lens of one
            # propose; as generation continues the real per-request lengths
            # (seqused_k, read live) grow past that baked value and FA3 would
            # truncate its KV loop -> degraded drafts. Pin it to the model max
            # (the target captures its decode graph the same way) so the baked
            # bound covers every sequence length.
            common_attn_metadata.max_seq_len = self.max_model_len
            # The (N,N) loop graph is captured once and replayed for every real
            # request count that pads up to N. FA3 bakes the active-row layout at
            # capture, so the graph MUST be captured with all N rows active
            # (nonzero seq_len) -- exactly how the target captures its decode
            # graph during warmup. We capture lazily during serving (real
            # addresses), so only capture when the real batch fills the bucket
            # (batch_size == input_batch_size); otherwise the capture would bake
            # empty padding rows and mis-attend on replay. Partial batches run
            # eager until a full batch captures the graph, after which they
            # replay it correctly (their padding rows are seq_len-0, which a
            # full-active capture handles).
            if (
                batch_size != input_batch_size
                and loop_batch_desc not in self.model.concrete_cudagraph_entries
            ):
                cudagraph_runtime_mode = CUDAGraphMode.NONE

        # In padded drafter batch, we need to adjust the sequence lengths
        # to remove the "padding" (i.e. rejected tokens).
        # Only apply this adjustment when we have rejected tokens
        # (i.e., not the first proposal). Only the real rows have rejected
        # tokens; the cudagraph padding rows stay at seq_len 0.
        if self.num_speculative_tokens > 1 and num_rejected_tokens_gpu is not None:
            common_attn_metadata.seq_lens[:batch_size] -= num_rejected_tokens_gpu
            # Invalidate the CPU-side shadows to avoid H<>D sync.
            common_attn_metadata._seq_lens_cpu = None
            common_attn_metadata._num_computed_tokens_cpu = None

        block_size = self.block_size
        assert block_size > 0, "block_size has not been initialized."
        for token_index in range(self.num_speculative_tokens - 1):
            # Update the inputs.
            # cast to int32 is crucial when eagle model is compiled.
            # tensor.argmax() returns int64 by default.
            input_ids = draft_token_ids_list[-1].int()

            if not self.constant_draft_positions:
                positions = self._update_positions_dependent_metadata(
                    positions,
                    common_attn_metadata,
                    batch_size,
                    input_batch_size,
                    block_size,
                )

            # Rebuild attention metadata. When draft positions are constant
            # (e.g. Gemma4 MTP), common_attn_metadata is invariant across
            # loop iterations so we build once and reuse.
            if not self.constant_draft_positions or token_index == 0:
                _, per_layer_attn_metadata = (
                    self.build_per_group_and_layer_attn_metadata(
                        common_attn_metadata, draft_index=token_index + 1
                    )
                )

            # copy inputs to buffer for cudagraph
            self.input_ids[:batch_size] = input_ids
            self.hidden_states[:batch_size] = hidden_states
            if self.supports_mm_inputs:
                self.inputs_embeds[:batch_size] = self.model.embed_input_ids(input_ids)

                input_ids = None
                inputs_embeds = self.inputs_embeds[:input_batch_size]
            else:
                input_ids = self.input_ids[:input_batch_size]
                inputs_embeds = None

            # Run the model.
            model_kwargs = {
                "input_ids": input_ids,
                "positions": self._get_positions(input_batch_size),
                "inputs_embeds": inputs_embeds,
            }
            if self.pass_hidden_states_to_model:
                model_kwargs["hidden_states"] = self.hidden_states[:input_batch_size]

            # Per-iteration breakdown is opt-in (VLLM_SPEC_DECODE_TIMING_DETAIL)
            # since draft decode steps are launch-bound; default to one bucket.
            loop_name = (
                f"draft: forward_loop[{token_index}]"
                if timer.detail
                else "draft: forward_loop"
            )
            with (
                self._maybe_full_cudagraph_capture(
                    cudagraph_runtime_mode, loop_batch_desc
                ),
                set_forward_context(
                    per_layer_attn_metadata,
                    self.vllm_config,
                    num_tokens=input_batch_size,
                    num_tokens_across_dp=batch_size_across_dp,
                    cudagraph_runtime_mode=cudagraph_runtime_mode,
                    batch_descriptor=loop_batch_desc,
                    slot_mapping=self._get_slot_mapping(input_batch_size),
                ),
            ):
                with (
                    timer.time(loop_name),
                    record_function_or_nullcontext(loop_name),
                ):
                    ret_hidden_states = self.model(**model_kwargs)
                if not self.model_returns_tuple():
                    last_hidden_states = ret_hidden_states
                    hidden_states = ret_hidden_states
                else:
                    last_hidden_states, hidden_states = ret_hidden_states

            if self._verify_graph and cudagraph_runtime_mode == CUDAGraphMode.FULL:
                self._verify_graph_vs_eager(
                    phase="decode",
                    model_kwargs=model_kwargs,
                    per_layer_attn_metadata=per_layer_attn_metadata,
                    batch_desc=loop_batch_desc,
                    num_input_tokens=input_batch_size,
                    num_tokens_across_dp=batch_size_across_dp,
                    slot_mapping_dict=self._get_slot_mapping(input_batch_size),
                    n_compare=batch_size,
                    graph_last_hidden=last_hidden_states,
                )

            hidden_states = hidden_states[:batch_size]
            with timer.time("draft: sample"):
                draft_token_ids = self._greedy_sample(last_hidden_states[:batch_size])
            draft_token_ids_list.append(draft_token_ids)

        # [batch_size, num_speculative_tokens]
        draft_token_ids = torch.stack(draft_token_ids_list, dim=1)
        return draft_token_ids

    def _update_positions_dependent_metadata(
        self,
        positions: torch.Tensor,
        common_attn_metadata,
        batch_size: int,
        input_batch_size: int,
        block_size: int,
    ) -> torch.Tensor:
        """Update positions, slot mappings, and sequence metadata for the
        next draft step. Returns the updated positions tensor."""
        positions_1d = positions[0] if self.uses_mrope else positions
        if self.uses_mrope:
            out_pos = self.mrope_positions[0, :batch_size]
        elif self.uses_xdrope_dim > 0 and self.draft_uses_xdrope_dim > 0:
            out_pos = self.xdrope_positions[0, :batch_size]
        else:
            out_pos = self.positions[:batch_size]
        eagle_step_update_slot_mapping_and_metadata(
            positions_1d=positions_1d,
            block_table_tensor=common_attn_metadata.block_table_tensor,
            seq_lens=common_attn_metadata.seq_lens,
            block_size=block_size,
            max_model_len=self.max_model_len,
            out_clamped_positions=out_pos,
            out_slot_mapping=self._slot_mapping_buffer[:input_batch_size],
            input_batch_size=input_batch_size,
        )
        common_attn_metadata.slot_mapping = self._slot_mapping_buffer[:batch_size]
        if self.uses_mrope:
            self.mrope_positions[1:, :batch_size] = self.mrope_positions[0, :batch_size]
            positions = self.mrope_positions[:, :batch_size]
        elif self.uses_xdrope_dim > 0 and self.draft_uses_xdrope_dim > 0:
            self.xdrope_positions[1:, :batch_size] = self.xdrope_positions[
                0, :batch_size
            ]
            positions = self.xdrope_positions[0, :batch_size]
        else:
            positions = self.positions[:batch_size]
        common_attn_metadata.max_seq_len = min(
            common_attn_metadata.max_seq_len + 1,
            self.max_model_len,
        )

        if common_attn_metadata._seq_lens_cpu is not None:
            common_attn_metadata._seq_lens_cpu += 1
        if common_attn_metadata._num_computed_tokens_cpu is not None:
            common_attn_metadata._num_computed_tokens_cpu += 1
        if common_attn_metadata.seq_lens_cpu_upper_bound is not None:
            common_attn_metadata.seq_lens_cpu_upper_bound += 1

        return positions

    def set_inputs_first_pass(
        self,
        target_token_ids: torch.Tensor,
        next_token_ids: torch.Tensor,
        target_positions: torch.Tensor,
        target_hidden_states: torch.Tensor,
        token_indices_to_sample: torch.Tensor | None,
        cad: CommonAttentionMetadata,
        num_rejected_tokens_gpu: torch.Tensor | None,
    ) -> tuple[int, torch.Tensor, CommonAttentionMetadata]:
        if not self.needs_extra_input_slots:
            # Default EAGLE pathway: no reshaping of input tensors needed.
            # Simply rotate the input ids and leave the positions unchanged,
            # Inserting the next token ids at the last slot in each request.
            if token_indices_to_sample is None:
                token_indices_to_sample = cad.query_start_loc[1:] - 1

            num_tokens = target_token_ids.shape[0]
            # Shift the input ids by one token.
            # E.g., [a1, b1, b2, c1, c2, c3] -> [b1, b2, c1, c2, c3, c3]
            self.input_ids[: num_tokens - 1] = target_token_ids[1:]
            # Replace the last token with the next token.
            # E.g., [b1, b2, c1, c2, c3, c3] -> [a2, b2, b3, c2, c3, c4]
            self.input_ids[token_indices_to_sample] = next_token_ids

            # copy inputs to buffer for cudagraph
            if self.uses_xdrope_dim > 0 and self.draft_uses_xdrope_dim == 0:
                target_positions = target_positions[0]
            self._set_positions(num_tokens, target_positions)

            self.hidden_states[:num_tokens] = target_hidden_states

            return num_tokens, token_indices_to_sample, cad
        else:
            assert self.is_rejected_token_mask is not None
            assert self.is_masked_token_mask is not None
            # 1.
            # Call a custom triton kernel to copy input_ids and positions
            # into the correct slots in the preallocated buffers self.input_ids,
            # self.positions.
            batch_size = cad.batch_size()
            # Since we might have to copy a lot of data for prefills, we select the
            # block size based on the max query length and limit to max 256 slots/block.
            max_num_tokens_per_request = (
                cad.max_query_len + self.net_num_new_slots_per_request
            )
            BLOCK_SIZE_TOKENS = min(256, next_power_of_2(max_num_tokens_per_request))
            num_blocks = (
                max_num_tokens_per_request + BLOCK_SIZE_TOKENS - 1
            ) // BLOCK_SIZE_TOKENS
            total_num_input_tokens = target_token_ids.shape[0]
            total_num_output_tokens = total_num_input_tokens + (
                self.net_num_new_slots_per_request * batch_size
            )

            token_indices_to_sample = torch.empty(
                batch_size * self.extra_slots_per_request,
                dtype=torch.int32,
                device=self.device,
            )

            # Destination indices to write target_hidden_states into drafting buffer.
            out_hidden_state_mapping = torch.empty(
                total_num_input_tokens, dtype=torch.int32, device=self.device
            )

            # Kernel grid: one program per request (row)
            grid = (batch_size, num_blocks)
            query_start_loc = cad.query_start_loc
            query_end_loc = cad.query_start_loc[1:] - 1
            if num_rejected_tokens_gpu is not None:
                query_end_loc = query_end_loc - num_rejected_tokens_gpu

            copy_and_expand_eagle_inputs_kernel[grid](
                # (Padded) Inputs from the target model
                target_token_ids_ptr=target_token_ids,
                target_positions_ptr=target_positions,
                next_token_ids_ptr=next_token_ids,  # sampled tokens, one per request
                # Outputs to the drafting buffers
                out_input_ids_ptr=self.input_ids,
                out_positions_ptr=self.positions,  # Doesn't support mrope for now
                out_is_rejected_token_mask_ptr=self.is_rejected_token_mask,
                out_is_masked_token_mask_ptr=self.is_masked_token_mask,
                out_new_token_indices_ptr=token_indices_to_sample,
                out_hidden_state_mapping_ptr=out_hidden_state_mapping,
                # Input metadata
                query_start_loc_ptr=query_start_loc,
                query_end_loc_ptr=query_end_loc,
                padding_token_id=0,
                parallel_drafting_token_id=self.parallel_drafting_token_id,
                # Sizing info
                # Note that we can deduce batch_size for free from the grid size
                total_input_tokens=total_num_input_tokens,
                num_padding_slots_per_request=self.extra_slots_per_request,
                shift_input_ids=self.pass_hidden_states_to_model,
                BLOCK_SIZE_TOKENS=BLOCK_SIZE_TOKENS,
            )
            if self.pass_hidden_states_to_model:
                assert self.parallel_drafting_hidden_state_tensor is not None
                self.hidden_states[out_hidden_state_mapping] = target_hidden_states
                # Use torch.where to avoid DtoH sync from boolean indexing
                mask = self.is_masked_token_mask[:total_num_output_tokens]
                torch.where(
                    mask.unsqueeze(1),
                    self.parallel_drafting_hidden_state_tensor,
                    self.hidden_states[:total_num_output_tokens],
                    out=self.hidden_states[:total_num_output_tokens],
                )

            # 2.
            # Recompute the slot mapping based on the new positions and
            # rejection mask.
            assert self.block_size > 0, "block_size has not been initialized."
            new_slot_mapping = compute_new_slot_mapping(
                cad=cad,
                new_positions=self.positions[:total_num_output_tokens],
                is_rejected_token_mask=self.is_rejected_token_mask[
                    :total_num_output_tokens
                ],
                block_size=self.block_size,
                num_new_tokens=self.net_num_new_slots_per_request,
                max_model_len=self.max_model_len,
            )

            # 3. Update the common attention metadata with the new (meta)data
            new_cad = extend_all_queries_by_N(
                cad,
                N=self.net_num_new_slots_per_request,
                arange=self.arange,
                new_slot_mapping=new_slot_mapping,
            )

            return total_num_output_tokens, token_indices_to_sample, new_cad

    def build_model_inputs_first_pass(
        self,
        num_tokens: int,
        num_input_tokens: int,
        mm_embed_inputs: tuple[list[torch.Tensor], torch.Tensor] | None,
    ) -> tuple[dict[str, Any], int]:
        if self.supports_mm_inputs:
            mm_embeds, is_mm_embed = mm_embed_inputs or (None, None)

            self.inputs_embeds[:num_tokens] = self.model.embed_input_ids(
                self.input_ids[:num_tokens],
                multimodal_embeddings=mm_embeds,
                is_multimodal=is_mm_embed,
            )

            input_ids = None
            inputs_embeds = self.inputs_embeds[:num_input_tokens]
        else:
            input_ids = self.input_ids[:num_input_tokens]
            inputs_embeds = None

        model_kwargs = {
            "input_ids": input_ids,
            "positions": self._get_positions(num_input_tokens),
            "inputs_embeds": inputs_embeds,
        }
        if self.pass_hidden_states_to_model:
            model_kwargs["hidden_states"] = self.hidden_states[:num_input_tokens]

        return model_kwargs, num_input_tokens

    def build_per_group_and_layer_attn_metadata(
        self,
        common_attn_metadata: CommonAttentionMetadata,
        draft_index: int = 0,
        for_full_capture: bool = False,
    ) -> tuple[list[object], dict[str, object]]:
        per_group_attn_metadata: list[object] = []
        per_layer_attn_metadata: dict[str, object] = {}
        for attn_group in self.draft_attn_groups:
            builder = attn_group.get_metadata_builder()
            if for_full_capture:
                # forward_0 FULL capture: build with fast_build=False so FA3
                # runs AOT scheduling and populates its persistent
                # scheduler_metadata buffer (tile-count semaphore reset each
                # replay) -- required for a correct multi-query FULL cudagraph.
                # Force a fixed num_splits=1 so the captured graph is valid even
                # when num_tokens exceeds max_cudagraph_capture_size (otherwise
                # FA3 leaves the dynamic, non-cudagraph-safe split count). This
                # is the same AOT path the target uses for its captured decode.
                builder._spec_decode_force_num_splits = 1
                try:
                    attn_metadata = builder.build(
                        common_prefix_len=0,
                        common_attn_metadata=common_attn_metadata,
                        fast_build=False,
                    )
                finally:
                    builder._spec_decode_force_num_splits = None
            else:
                attn_metadata = builder.build_for_drafting(
                    common_attn_metadata=common_attn_metadata, draft_index=draft_index
                )
            per_group_attn_metadata.append(attn_metadata)
            for layer_name in attn_group.layer_names:
                per_layer_attn_metadata[layer_name] = attn_metadata
        return per_group_attn_metadata, per_layer_attn_metadata

    def model_returns_tuple(self) -> bool:
        return self.method not in ("mtp", "draft_model", "dflash")

    def prepare_next_token_ids_cpu(
        self,
        sampled_token_ids: list[list[int]],
        requests: dict[str, CachedRequestState],
        gpu_input_batch: InputBatch,
        num_scheduled_tokens: dict[str, int],
    ) -> torch.Tensor:
        """
        This function is used to prepare the inputs for speculative decoding.
        It calculates the next token ids for each request based on the sampled
        token ids from the CPU. If a request has no sampled token ids (e.g.,
        during the initial decoding steps), it falls back to using the request
        state to get the next token id.
        """
        req_ids = gpu_input_batch.req_ids
        next_token_ids: list[int] = []
        for i, token_ids in enumerate(sampled_token_ids):
            if token_ids:
                # Common case.
                next_token_id = token_ids[-1]
            else:
                # Partial prefill (rare case).
                # Get the next token id from the request state.
                req_id = req_ids[i]
                req_state = requests[req_id]
                seq_len = req_state.num_computed_tokens + num_scheduled_tokens[req_id]
                next_token_id = req_state.get_token_id(seq_len)
            next_token_ids.append(next_token_id)
        next_token_ids = torch.tensor(
            next_token_ids, dtype=torch.int32, device=self.input_ids.device
        )
        return next_token_ids

    def prepare_next_token_ids_padded(
        self,
        sampled_token_ids: torch.Tensor,
        requests: dict[str, CachedRequestState],
        gpu_input_batch: InputBatch,
        discard_request_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        This function is used to prepare the inputs for speculative decoding.
        It calculates the next token ids and the number of valid sampled tokens
        for each request, considering the "discarded" requests whose next token
        is not sampled and comes from `request.get_token_id()` instead. This is denoted
        the "backup" token id. It also counts rejected tokens via `sampled_token_ids`.
        """
        # Precompute backup token IDs for discarded requests.
        num_reqs = gpu_input_batch.num_reqs
        for i in range(num_reqs):
            self.backup_next_token_ids.np[i] = requests[
                gpu_input_batch.req_ids[i]
            ].get_token_id(gpu_input_batch.num_tokens_no_spec[i] - 1)
        self.backup_next_token_ids.copy_to_gpu(num_reqs)
        backup_tokens_gpu = self.backup_next_token_ids.gpu

        batch_size, num_tokens = sampled_token_ids.shape
        device = sampled_token_ids.device

        assert discard_request_mask.dtype == torch.bool
        assert backup_tokens_gpu.dtype == torch.int32

        next_token_ids = torch.empty(batch_size, dtype=torch.int32, device=device)
        valid_sampled_tokens_count = next_token_ids.new_empty(batch_size)

        # Kernel grid: one program per request (row)
        grid = (batch_size,)

        # Find the next power of 2 for block sizes
        BLOCK_SIZE_TOKENS = next_power_of_2(num_tokens)
        eagle_prepare_next_token_padded_kernel[grid](
            sampled_token_ids,
            discard_request_mask,
            backup_tokens_gpu,
            next_token_ids,
            valid_sampled_tokens_count,
            gpu_input_batch.vocab_size,
            num_tokens,
            batch_size,
            sampled_token_ids.stride(0),
            BLOCK_SIZE_TOKENS=BLOCK_SIZE_TOKENS,
        )

        return next_token_ids, valid_sampled_tokens_count

    def prepare_inputs_padded(
        self,
        common_attn_metadata: CommonAttentionMetadata,
        spec_decode_metadata: SpecDecodeMetadata,
        valid_sampled_tokens_count: torch.Tensor,
    ) -> tuple[CommonAttentionMetadata, torch.Tensor, torch.Tensor]:
        """
        This function is used to prepare the inputs for speculative decoding
        It updates the common_attn_metadata for speculative decoding,
        but does not consider the rejected tokens. Instead, all tokens
        are included as inputs to the speculator, with the rejected tokens
        used as padding and filtered out later by `token_indices_to_sample`.
        No blocking CPU operations should be introduced in this function.
        """
        num_reqs = common_attn_metadata.num_reqs
        device = valid_sampled_tokens_count.device

        token_indices_to_sample = torch.empty(
            (num_reqs,), dtype=torch.int32, device=device
        )
        num_rejected_tokens_gpu = torch.empty(
            (num_reqs,), dtype=torch.int32, device=device
        )

        grid = (num_reqs,)
        eagle_prepare_inputs_padded_kernel[grid](
            spec_decode_metadata.cu_num_draft_tokens,
            valid_sampled_tokens_count,
            common_attn_metadata.query_start_loc,
            token_indices_to_sample,
            num_rejected_tokens_gpu,
            num_reqs,
        )

        query_start_loc_cpu = common_attn_metadata.query_start_loc_cpu
        new_query_len_per_req = query_start_loc_cpu[1:] - query_start_loc_cpu[:-1]

        total_num_tokens = query_start_loc_cpu[-1].item()

        spec_common_attn_metadata = CommonAttentionMetadata(
            query_start_loc=common_attn_metadata.query_start_loc,
            seq_lens=common_attn_metadata.seq_lens,
            query_start_loc_cpu=query_start_loc_cpu,
            _seq_lens_cpu=common_attn_metadata._seq_lens_cpu,
            _num_computed_tokens_cpu=common_attn_metadata._num_computed_tokens_cpu,
            seq_lens_cpu_upper_bound=common_attn_metadata.seq_lens_cpu_upper_bound,
            num_reqs=common_attn_metadata.num_reqs,
            num_actual_tokens=total_num_tokens,
            max_query_len=new_query_len_per_req.max().item(),
            max_seq_len=common_attn_metadata.max_seq_len,
            block_table_tensor=common_attn_metadata.block_table_tensor,
            slot_mapping=common_attn_metadata.slot_mapping[:total_num_tokens],
            causal=True,
            dcp_local_seq_lens=common_attn_metadata.dcp_local_seq_lens,
        )

        return (
            spec_common_attn_metadata,
            token_indices_to_sample,
            num_rejected_tokens_gpu,
        )

    def prepare_inputs(
        self,
        common_attn_metadata: CommonAttentionMetadata,
        sampled_token_ids: list[list[int]],
        num_draft_tokens: list[int],
    ) -> tuple[CommonAttentionMetadata, torch.Tensor]:
        """
        This function is used to prepare the inputs for speculative decoding.
        It updates to the common_attn_metadata to account for the rejected
        tokens (and newly sampled tokens). It also returns the token indices
        of the tokens that should be fed to the speculator.
        """
        # E.g.
        #  common_attn_metadata.query_start_loc{_cpu}:
        #       [0, q1, q1 + q2, q1 + q2 + q3]
        #  common_attn_metadata.seq_lens{_cpu}: [s1, s2, s3]
        #  num_rejected_tokens: [n1, n2, n3]
        # This function computes the intermediate values:
        #  num_tokens_per_req: [q1 - n1, q2 - n2, q3 - n3]
        # And returns:
        #  common_attn_metadata.query_start_loc{_cpu}:
        #       [0, q1 - n1, q1 + q2 - n1 - n2, q1 + q2 + q3 - n1 - n2 - n3]
        #  common_attn_metadata.seq_lens{_cpu}:
        #       [s1 - n1 + 1, s2 - n2 + 1, s3 - n3 + 1]
        #  token_indices: [0, 1, ..., q1 - n1 - 1,
        #                 q1, q1 + 1, ..., q1 + q2 - n2 - 1,
        #                 q1 + q2, q1 + q2 + 1, ..., q1 + q2 + q3 - n3 - 1]

        num_rejected_tokens = [
            n + 1 - len(sampled_token_ids[i]) if n > 0 else 0
            for i, n in enumerate(num_draft_tokens)
        ]
        num_rejected_tokens = torch.tensor(num_rejected_tokens, dtype=torch.int32)

        device = common_attn_metadata.query_start_loc.device
        query_start_loc_cpu = common_attn_metadata.query_start_loc_cpu
        # upper_bound - rejected = actual post-rejection seq_lens (no D2H sync).
        assert common_attn_metadata.seq_lens_cpu_upper_bound is not None
        new_seq_lens_cpu = (
            common_attn_metadata.seq_lens_cpu_upper_bound - num_rejected_tokens
        )

        # [0, q1, q1 + q2, q1 + q2 + q3] -> [q1, q2, q3]
        new_query_len_per_req = query_start_loc_cpu[1:] - query_start_loc_cpu[:-1]
        # [q1, q2, q3] -> [q1 - n1, q2 - n2, q3 - n3]
        new_num_tokens_per_req = new_query_len_per_req - num_rejected_tokens
        new_num_tokens_per_req_np = new_num_tokens_per_req.numpy()

        # [q1 - n1, q2 - n2, q3 - n3] ->
        # [0, q1 - n1, q1 + q2 - n1 - n2, q1 + q2 + q3 - n1 - n2 - n3]
        new_query_start_loc_cpu = torch.zeros(
            query_start_loc_cpu.shape,
            dtype=torch.int32,
            pin_memory=is_pin_memory_available(),
        )
        new_query_start_loc_np = new_query_start_loc_cpu.numpy()
        np.cumsum(new_num_tokens_per_req_np, out=new_query_start_loc_np[1:])

        total_num_tokens = new_query_start_loc_np[-1]
        # Example assuming num_tokens_per_req_np = [2, 4, 3]
        # this implies that `new_query_start_locs` is:
        # [0, 2, 6, 9] ->
        # [0, 0, 2, 2, 2, 2, 6, 6, 6]
        #  _r1_  ____r2____  ___r3__
        new_query_start_locs_expanded = np.repeat(
            new_query_start_loc_np[:-1], new_num_tokens_per_req_np
        )
        # [0, 1, 2, 3, 4, 5, 6, 7, 8] ->
        # [0, 1, 0, 1, 2, 3, 0, 1, 2]
        #  _r1_  ____r2____  ___r3__
        token_offsets = (
            self.token_arange_np[:total_num_tokens] - new_query_start_locs_expanded
        )

        # Expand starting positions to match token pattern
        # [0, q1, q1 + q2] ->
        # [0, 0, q1, q1, q1, q1, q1 + q2, q1 + q2, q1 + q2]
        #  _r1_  _____r2_______  ___________r3____________
        old_query_start_locs_expanded = np.repeat(
            query_start_loc_cpu[:-1].numpy(), new_num_tokens_per_req_np
        )
        # Final token indices are:
        # [0, 1,                                // req 1
        #  q1 + 0, q1 + 1, q1 + 2, q1 + 3,       // req 2
        #  q1 + q2 + 0, q1 + q2 + 1, q1 + q2 + 2] // req 3
        token_indices_np = token_offsets + old_query_start_locs_expanded
        token_indices = torch.from_numpy(token_indices_np).to(device, non_blocking=True)

        spec_common_attn_metadata = CommonAttentionMetadata(
            query_start_loc=new_query_start_loc_cpu.to(device, non_blocking=True),
            seq_lens=new_seq_lens_cpu.to(device, non_blocking=True),
            query_start_loc_cpu=new_query_start_loc_cpu,
            _seq_lens_cpu=new_seq_lens_cpu,
            _num_computed_tokens_cpu=common_attn_metadata._num_computed_tokens_cpu,
            seq_lens_cpu_upper_bound=new_seq_lens_cpu,
            num_reqs=common_attn_metadata.num_reqs,
            num_actual_tokens=total_num_tokens,
            max_query_len=new_query_len_per_req.max().item(),
            max_seq_len=new_seq_lens_cpu.max().item(),
            block_table_tensor=common_attn_metadata.block_table_tensor,
            slot_mapping=common_attn_metadata.slot_mapping[token_indices],
            causal=True,
            dcp_local_seq_lens=common_attn_metadata.dcp_local_seq_lens,
        )

        return spec_common_attn_metadata, token_indices

    def get_model_name(self, model: nn.Module) -> str:
        if hasattr(model, "module"):  # multi-GPU
            model = model.module
        return model.__class__.__name__

    def _create_draft_vllm_config(self) -> VllmConfig:
        """Return a VllmConfig with kernel-level overrides for the proposer.
        Subclasses may override to apply additional config changes.
        """
        spec_cfg = self.speculative_config
        base = self.vllm_config

        if spec_cfg.moe_backend is not None:
            base = replace(
                base,
                kernel_config=replace(
                    base.kernel_config,
                    moe_backend=spec_cfg.moe_backend,
                ),
            )

        # Note (matt): Never inherit the attention backend from base, because there are
        # many opportunities for incompatibility, so we always independently autoselect
        # unless explicitly specified in the speculative config.
        base = replace(
            base,
            attention_config=replace(
                base.attention_config,
                backend=spec_cfg.attention_backend,
            ),
        )

        return base

    def _get_model(self) -> nn.Module:
        """
        Default method to call get_model(). Can be overridden by subclasses which
        need to customize model loading.
        """
        from vllm.compilation.backends import set_model_tag

        draft_vllm_config = self._create_draft_vllm_config()
        with set_model_tag("eagle_head"):
            model = get_model(
                vllm_config=draft_vllm_config,
                model_config=self.speculative_config.draft_model_config,
                load_config=self.speculative_config.draft_load_config,
            )
        return model

    def load_model(self, target_model: nn.Module) -> None:
        target_attn_layer_names = set(
            get_layers_from_vllm_config(
                self.vllm_config,
                AttentionLayerBase,  # type: ignore[type-abstract]
            ).keys()
        )

        self.model = self._get_model()

        # Find draft layers (attention layers added by draft model)
        all_attn_layers = get_layers_from_vllm_config(
            self.vllm_config,
            AttentionLayerBase,  # type: ignore[type-abstract]
        )
        # Filter to only layers that have KV cache specs.
        self._draft_attn_layer_names = {
            name
            for name in (set(all_attn_layers.keys()) - target_attn_layer_names)
            if all_attn_layers[name].get_kv_cache_spec(self.vllm_config) is not None
        }

        if self.supports_mm_inputs:
            # Even if the target model is multimodal, we can also use
            # text-only draft models
            try:
                dummy_input_ids = torch.tensor([[1]], device=self.input_ids.device)
                self.model.embed_input_ids(dummy_input_ids, multimodal_embeddings=None)
            except (NotImplementedError, AttributeError, TypeError):
                logger.warning(
                    "Draft model does not support multimodal inputs, "
                    "falling back to text-only mode"
                )
                self.supports_mm_inputs = False

        if supports_multimodal(target_model):
            # handle multimodality
            assert hasattr(target_model, "config")
            if self.get_model_name(target_model) in [
                "Cohere2VisionForConditionalGeneration",
                "Exaone4_5_ForConditionalGeneration",
                "GlmOcrForConditionalGeneration",
                "HunYuanVLForConditionalGeneration",
                "MiMoV2OmniForCausalLM",
                "Qwen2_5_VLForConditionalGeneration",
                "Qwen3_5ForConditionalGeneration",
                "Qwen3_5MoeForConditionalGeneration",
                "Qwen3VLForConditionalGeneration",
                "Qwen3VLMoeForConditionalGeneration",
                "Gemma4ForConditionalGeneration",
            ]:
                self.model.config.image_token_index = target_model.config.image_token_id
            elif self.get_model_name(target_model) == "PixtralForConditionalGeneration":
                self.model.config.image_token_index = (
                    target_model.config.vision_config.image_token_id
                )
            elif self.get_model_name(target_model) == "KimiK25ForConditionalGeneration":
                self.model.config.image_token_index = (
                    target_model.config.media_placeholder_token_id
                )
            else:
                self.model.config.image_token_index = (
                    target_model.config.image_token_index
                )
            target_language_model = cast(
                SupportsMultiModal, target_model
            ).get_language_model()
        else:
            target_language_model = target_model

        self._maybe_share_embeddings(target_language_model)
        self._maybe_share_lm_head(target_language_model)

        if (
            self.parallel_drafting
            and self.pass_hidden_states_to_model
            and self.parallel_drafting_hidden_state_tensor is not None
        ):
            flat_mask = self.model.mask_hidden.view(-1)
            if self.eagle3_use_aux_hidden_state:
                # EAGLE3: mask_hidden stores all aux hidden states,
                # project through combine_hidden_states
                self.parallel_drafting_hidden_state_tensor.copy_(
                    self.model.combine_hidden_states(flat_mask)
                )
            else:
                self.parallel_drafting_hidden_state_tensor.copy_(flat_mask)

    def _maybe_share_embeddings(self, target_language_model: nn.Module) -> None:
        """
        Some draft models may not have their own embedding layers, and some may
        have a duplicate copy of the target model's embedding layers. In these cases,
        we share the target model's embedding layers with the draft model to save
        memory.
        """
        if get_pp_group().world_size == 1:
            inner_model = getattr(target_language_model, "model", None)
            if inner_model is None:
                raise AttributeError("Target model does not have 'model' attribute")
            if hasattr(inner_model, "embed_tokens"):
                target_embed_tokens = inner_model.embed_tokens
            elif hasattr(inner_model, "embedding"):
                target_embed_tokens = inner_model.embedding
            else:
                raise AttributeError(
                    "Target model does not have 'embed_tokens' or 'embedding' attribute"
                )

            share_embeddings = False
            if hasattr(self.model, "has_own_embed_tokens"):
                # EAGLE model
                if not self.model.has_own_embed_tokens:
                    share_embeddings = True
                    logger.info(
                        "Detected EAGLE model without its own embed_tokens in the"
                        " checkpoint. Sharing target model embedding weights with the"
                        " draft model."
                    )
                elif (
                    isinstance(target_embed_tokens.weight, torch.Tensor)
                    and isinstance(self.model.model.embed_tokens.weight, torch.Tensor)
                    # TODO: Offload to CPU for comparison to avoid extra GPU memory
                    # usage in CI testing environments with limited GPU memory
                    and torch.equal(
                        target_embed_tokens.weight.cpu(),
                        self.model.model.embed_tokens.weight.cpu(),
                    )
                ):
                    share_embeddings = True
                    logger.info(
                        "Detected EAGLE model with embed_tokens identical to the target"
                        " model. Sharing target model embedding weights with the draft"
                        " model."
                    )
                else:
                    logger.info(
                        "Detected EAGLE model with distinct embed_tokens weights. "
                        "Keeping separate embedding weights from the target model."
                    )
            else:
                # MTP model
                share_embeddings = True
                logger.info(
                    "Detected MTP model. "
                    "Sharing target model embedding weights with the draft model."
                )

            if share_embeddings:
                if hasattr(self.model.model, "embed_tokens"):
                    del self.model.model.embed_tokens
                self.model.model.embed_tokens = target_embed_tokens
        else:
            logger.info(
                "The draft model's vocab embedding will be loaded separately"
                " from the target model."
            )

    def _maybe_share_lm_head(self, target_language_model: nn.Module) -> None:
        """
        Some draft models may not have their own LM head, and some may have a
        duplicate copy of the target model's LM head. In these cases, we share
        the target model's LM head with the draft model to save memory.
        """
        share_lm_head = False
        if hasattr(self.model, "has_own_lm_head"):
            # EAGLE model
            if not self.model.has_own_lm_head:
                share_lm_head = True
                logger.info(
                    "Detected EAGLE model without its own lm_head in the checkpoint. "
                    "Sharing target model lm_head weights with the draft model."
                )
            elif (
                hasattr(target_language_model, "lm_head")
                and hasattr(target_language_model.lm_head, "weight")
                and hasattr(self.model.lm_head, "weight")
                and isinstance(target_language_model.lm_head.weight, torch.Tensor)
                and isinstance(self.model.lm_head.weight, torch.Tensor)
                # TODO: Offload to CPU for comparison to avoid extra GPU memory
                # usage in CI testing environments with limited GPU memory
                and torch.equal(
                    target_language_model.lm_head.weight.cpu(),
                    self.model.lm_head.weight.cpu(),
                )
            ):
                share_lm_head = True
                logger.info(
                    "Detected EAGLE model with lm_head identical to the target model. "
                    "Sharing target model lm_head weights with the draft model."
                )
            else:
                logger.info(
                    "Detected EAGLE model with distinct lm_head weights. "
                    "Keeping separate lm_head weights from the target model."
                )
        else:
            # MTP model
            share_lm_head = True
            logger.info(
                "Detected MTP model. "
                "Sharing target model lm_head weights with the draft model."
            )

        if share_lm_head and hasattr(target_language_model, "lm_head"):
            if hasattr(self.model, "lm_head"):
                del self.model.lm_head
            self.model.lm_head = target_language_model.lm_head

            # MTP models call compute_logits via shared_head.head (a
            # ParallelLMHead inside each MTP layer), not self.model.lm_head.
            # If the checkpoint omits a copy of the lm_head weights at the
            # MTP layer path, shared_head.head stays uninitialised and
            # produces NaN logits. Always share it explicitly.
            inner = getattr(self.model, "model", None)
            layers = getattr(inner, "layers", None) if inner else None
            if layers is not None:
                items = layers.values() if isinstance(layers, nn.ModuleDict) else layers
                for layer in items:
                    sh = getattr(layer, "shared_head", None)
                    if sh is not None and hasattr(sh, "head"):
                        del sh.head
                        sh.head = target_language_model.lm_head
                        logger.info(
                            "Shared target model lm_head with MTP shared_head.head."
                        )

        if hasattr(target_language_model.model, "topk_indices_buffer"):
            if hasattr(self.model.model, "topk_indices_buffer"):
                del self.model.model.topk_indices_buffer
            self.model.model.topk_indices_buffer = (
                target_language_model.model.topk_indices_buffer
            )
            logger.info(
                "Detected MTP model with topk_indices_buffer. "
                "Sharing target model topk_indices_buffer with the draft model."
            )

        if self.use_local_argmax_reduction:
            if not hasattr(self.model, "get_top_tokens"):
                raise ValueError(
                    "use_local_argmax_reduction is enabled but draft model "
                    f"{self.model.__class__.__name__} does not implement "
                    "get_top_tokens()."
                )
            # Warn if draft model has vocab remapping, which forces fallback
            # to the full-logits path (negating the optimization).
            if (
                hasattr(self.model, "draft_id_to_target_id")
                and self.model.draft_id_to_target_id is not None
            ):
                logger.warning(
                    "use_local_argmax_reduction is enabled but draft model "
                    "uses draft_id_to_target_id vocab remapping. The "
                    "optimization will be bypassed (falling back to full "
                    "logits gather + argmax)."
                )
            else:
                logger.info(
                    "Using local argmax reduction for draft token generation "
                    "(communication: O(2*tp_size) vs O(vocab_size))."
                )

    def _bind_persistent_decode_buffers(
        self, common_attn_metadata, batch_size: int, input_batch_size: int
    ) -> None:
        """Copy block_table and seq_lens into drafter-owned persistent buffers
        and rebind common_attn_metadata to them, so the FULL draft decode graph
        captures stable addresses that remain valid across propose calls.
        Allocated lazily because the block table width is only known at runtime.

        The metadata is bound at the *padded* ``input_batch_size`` (the graph's
        bucket size), not the real ``batch_size``. The FULL decode graph is one
        graph per bucket, replayed for any real request count that pads up to it
        (e.g. a real B=1, B=2 or B=3 all replay the (4,4) graph). The captured
        attention bakes its query-token / request count, so it MUST be captured
        and replayed at the constant padded count; building at the real count
        would bake whatever batch happened to capture the graph first (e.g. a
        single active row) and then mis-attend every other replay. Rows
        ``[batch_size:input_batch_size]`` are seq_len-0 / NULL_BLOCK_ID padding
        that contribute nothing, mirroring the target runner's padded decode.
        """
        block_table = common_attn_metadata.block_table_tensor
        seq_lens = common_attn_metadata.seq_lens
        if (
            self._cg_block_table is None
            or self._cg_block_table.shape[1] != block_table.shape[1]
        ):
            self._cg_block_table = torch.zeros(
                (self.max_batch_size, block_table.shape[1]),
                dtype=block_table.dtype,
                device=block_table.device,
            )
            self._cg_seq_lens = torch.zeros(
                self.max_batch_size, dtype=seq_lens.dtype, device=seq_lens.device
            )
        self._cg_block_table[:batch_size] = block_table[:batch_size]
        self._cg_seq_lens[:batch_size] = seq_lens[:batch_size]
        self._cg_seq_lens[batch_size:input_batch_size].fill_(0)
        self._cg_block_table[batch_size:input_batch_size].fill_(NULL_BLOCK_ID)
        common_attn_metadata.block_table_tensor = self._cg_block_table[:input_batch_size]
        common_attn_metadata.seq_lens = self._cg_seq_lens[:input_batch_size]
        common_attn_metadata.num_reqs = input_batch_size

    def _first_pass_full_eligible(self, common_attn_metadata, num_tokens: int) -> bool:
        """Whether the first draft pass (forward_0) can be FULL-cudagraph
        captured. It is a uniform MULTI-QUERY batch, so — unlike the query_len==1
        decode loop — it needs FA3's AOT scheduler_metadata to be cudagraph-safe
        (the tile-count semaphore must reset each replay). We therefore require:

        - use_full_cudagraph_decode (FULL cudagraphs enabled at all);
        - NOT data-parallel (the first pass would need cross-rank coordination);
        - NOT VLLM_BATCH_INVARIANT: batch-invariant mode force-disables AOT
          scheduling (flash_attn.py), so scheduler_metadata stays None and the
          multi-query FULL graph would corrupt. (Batch-invariant is a
          verification-only mode; production runs with it off.)
        - a steady-state uniform batch: num_reqs requests each of q0 =
          max_query_len (num_spec drafts + bonus + extra slot), num_tokens ==
          num_reqs * q0 <= max_num_tokens (buffer bound); prefill/mixed/ragged
          fall back to the dispatcher.

        num_splits is forced fixed at build time, so the captured graph is
        cudagraph-safe even when num_tokens exceeds max_cudagraph_capture_size
        (which is sized for the target's num_spec+1 decode, one short of
        forward_0's num_spec+2 -- this is why we do NOT gate on it).

        Dynamic SD note: self.num_speculative_tokens is overwritten at the top
        of propose() with the scheduler's per-step K, so by the time this runs
        it already reflects the current step's (dynamic) K, not the configured
        ceiling -- q0 <= self.num_speculative_tokens + 2 stays correct as K
        varies. What must stay in sync separately is warmup coverage: see
        capture_first_pass_cudagraphs / _first_pass_q0_by_num_reqs, which
        pre-capture a graph per num_reqs at THAT bucket's scheduled K.
        """
        if not self.use_full_cudagraph_decode:
            return False
        if self.vllm_config.parallel_config.data_parallel_size > 1:
            return False
        if envs.VLLM_BATCH_INVARIANT:
            return False
        num_reqs = common_attn_metadata.batch_size()
        q0 = common_attn_metadata.max_query_len
        # Steady-state uniform first pass: num_reqs requests each with the same
        # query length q0 (num_spec drafts + bonus + the extra slot from
        # extend_all_queries_by_N). Prefill/mixed/ragged batches (large or
        # non-uniform q0) fall back to the eager/dispatcher path. num_splits is
        # forced fixed at build time (see build_per_group_and_layer_attn_metadata)
        # so the graph is cudagraph-safe even when num_tokens exceeds
        # max_cudagraph_capture_size; only bound by the drafter buffers.
        return (
            num_reqs >= 1
            and q0 <= self.num_speculative_tokens + 2
            and num_tokens == num_reqs * q0
            and num_tokens <= self.max_num_tokens
        )

    def _bind_persistent_first_pass_buffers(
        self, common_attn_metadata, num_reqs: int, num_tokens: int
    ) -> None:
        """Rebind the first pass's attention tensors to drafter-owned persistent
        buffers so its FULL cudagraph captures stable addresses. Unlike the
        decode loop, extend_all_queries_by_N produces a fresh query_start_loc,
        seq_lens and slot_mapping (and block_table is the runner's), so all four
        must be copied. block_table / seq_lens reuse the loop's buffers; the
        first-pass query_start_loc has stride q0 (not 1) so it needs its own.
        """
        block_table = common_attn_metadata.block_table_tensor
        seq_lens = common_attn_metadata.seq_lens
        query_start_loc = common_attn_metadata.query_start_loc
        slot_mapping = common_attn_metadata.slot_mapping
        if (
            self._cg_block_table is None
            or self._cg_block_table.shape[1] != block_table.shape[1]
        ):
            self._cg_block_table = torch.zeros(
                (self.max_batch_size, block_table.shape[1]),
                dtype=block_table.dtype,
                device=block_table.device,
            )
            self._cg_seq_lens = torch.zeros(
                self.max_batch_size, dtype=seq_lens.dtype, device=seq_lens.device
            )
        if self._cg_f0_qsl is None:
            self._cg_f0_qsl = torch.zeros(
                self.max_batch_size + 1,
                dtype=query_start_loc.dtype,
                device=query_start_loc.device,
            )
        self._cg_block_table[:num_reqs] = block_table[:num_reqs]
        self._cg_seq_lens[:num_reqs] = seq_lens[:num_reqs]
        self._cg_f0_qsl[: num_reqs + 1] = query_start_loc[: num_reqs + 1]
        self._slot_mapping_buffer[:num_tokens] = slot_mapping[:num_tokens]
        common_attn_metadata.block_table_tensor = self._cg_block_table[:num_reqs]
        common_attn_metadata.seq_lens = self._cg_seq_lens[:num_reqs]
        common_attn_metadata.query_start_loc = self._cg_f0_qsl[: num_reqs + 1]
        common_attn_metadata.slot_mapping = self._slot_mapping_buffer[:num_tokens]

    @torch.inference_mode()
    def _verify_graph_vs_eager(
        self,
        phase: str,
        model_kwargs: dict[str, Any],
        per_layer_attn_metadata: dict[str, object],
        batch_desc: BatchDescriptor,
        num_input_tokens: int,
        num_tokens_across_dp: torch.Tensor | None,
        slot_mapping_dict: dict[str, torch.Tensor],
        n_compare: int,
        graph_last_hidden: torch.Tensor,
    ) -> None:
        """Re-run the just-executed FULL-graph draft forward EAGERLY on the
        identical input buffers and report how far the graph replay drifts from
        eager over the first ``n_compare`` rows: max/mean absolute hidden-state
        diff and how often the greedy draft argmax flips. Compares graph vs eager
        on the SAME inputs (trajectory-free), isolating graph-vs-eager numerics.
        Enabled via VLLM_DRAFT_VERIFY_GRAPH=1; the eager re-run's KV writes are
        idempotent (identical inputs -> identical K/V into the same slots)."""
        with set_forward_context(
            per_layer_attn_metadata,
            self.vllm_config,
            num_tokens=num_input_tokens,
            num_tokens_across_dp=num_tokens_across_dp,
            cudagraph_runtime_mode=CUDAGraphMode.NONE,
            batch_descriptor=batch_desc,
            slot_mapping=slot_mapping_dict,
        ):
            eager_ret = self.model(**model_kwargs)
        eager_last = eager_ret if not self.model_returns_tuple() else eager_ret[0]

        g = graph_last_hidden[:n_compare].float()
        e = eager_last[:n_compare].float()
        abs_diff = (g - e).abs()
        max_abs = abs_diff.max().item()
        mean_abs = abs_diff.mean().item()
        graph_tok = self._greedy_sample(graph_last_hidden[:n_compare])
        eager_tok = self._greedy_sample(eager_last[:n_compare])
        mismatch = int((graph_tok != eager_tok).sum().item())

        # stats[phase] = [calls, run_max_abs, cumulative_flips, cumulative_rows]
        st = self._verify_stats.setdefault(phase, [0.0, 0.0, 0.0, 0.0])
        st[0] += 1
        st[1] = max(st[1], max_abs)
        st[2] += mismatch
        st[3] += n_compare
        if int(st[0]) % self._verify_log_interval == 0:
            logger.info(
                "[DRAFT-VERIFY] %s graph-vs-eager: step_max_abs=%.3e "
                "step_mean_abs=%.3e run_max_abs=%.3e argmax_flips=%d/%d "
                "(%.4f%%) over %d compared steps",
                phase,
                max_abs,
                mean_abs,
                st[1],
                int(st[2]),
                int(st[3]),
                100.0 * st[2] / max(1.0, st[3]),
                int(st[0]),
            )

    def _wrap_model_for_full_cudagraph(self) -> None:
        """Wrap the draft model in a FULL cudagraph wrapper so the uniform
        query_len==1 draft decode loop can be captured/replayed as a single
        graph per batch-size bucket (mirrors the target model wrapping in
        gpu_model_runner). The wrapper is a no-op pass-through whenever the
        forward context's runtime mode is not FULL (e.g. the variable-length
        first pass, which stays PIECEWISE/eager). Called from
        initialize_cudagraph_keys, which runs after the cudagraph mode is
        resolved and before the warmup capture window.
        """
        from vllm.compilation.cuda_graph import CUDAGraphWrapper

        if not isinstance(self.model, CUDAGraphWrapper):
            self.model = CUDAGraphWrapper(
                self.model, self.vllm_config, runtime_mode=CUDAGraphMode.FULL
            )

    @contextmanager
    def _maybe_full_cudagraph_capture(
        self, cudagraph_runtime_mode: CUDAGraphMode, batch_desc: BatchDescriptor
    ):
        """Lazily capture the draft FULL cudagraph for ``batch_desc``.

        The target model captures all its graphs during the warmup window
        (cudagraph capturing is disabled afterwards). The standalone draft
        decode loop only has valid attention metadata during a real
        ``propose`` call, so we capture its FULL graph lazily on the first
        forward that needs it: temporarily re-enable capturing and enter a
        graph_capture() context (CUDA graph capture requires a non-default
        stream). Capturing and replaying inside ``propose`` guarantees the
        captured buffer addresses match those used at replay. Subsequent
        forwards (descriptor already captured) replay normally and skip this.
        """
        from vllm.compilation.cuda_graph import CUDAGraphWrapper

        need_capture = (
            cudagraph_runtime_mode == CUDAGraphMode.FULL
            and isinstance(self.model, CUDAGraphWrapper)
            and batch_desc not in self.model.concrete_cudagraph_entries
        )
        if not need_capture:
            yield
            return

        import vllm.compilation.monitor as cg_monitor
        from vllm.distributed.parallel_state import graph_capture

        logger.info(
            "[DRAFT-CG] lazily capturing draft FULL cudagraph for %s", batch_desc
        )
        prev_enabled = cg_monitor.cudagraph_capturing_enabled
        cg_monitor.set_cudagraph_capturing_enabled(True)
        try:
            with graph_capture(device=self.device):
                yield
        finally:
            cg_monitor.set_cudagraph_capturing_enabled(prev_enabled)

    @torch.inference_mode()
    def capture_first_pass_cudagraphs(self) -> None:
        """Warmup pre-capture the forward_0 (first-pass, uniform MULTI-QUERY)
        FULL cudagraphs with dummy metadata, so serving replays them instead of
        lazily capturing mid-generation.

        Lazily capturing a multi-query graph pollutes the capturing step's
        output (FA3's tile scheduler is wrong on the capture pass), causing an
        acceptance dip the first time each num_reqs is seen; steady-state replay
        is bit-exact. Capturing during warmup (dummy data, output discarded)
        moves that transient out of serving entirely. Mirrors the target model's
        warmup capture of its uniform multi-query verify decode.

        Called by the model runner during the warmup capture window (after the
        KV cache exists and the draft model is wrapped). No-op unless FULL decode
        is enabled, not batch-invariant (AOT scheduling is required for a correct
        multi-query FULL graph), and single data-parallel rank.
        """
        from vllm.compilation.cuda_graph import CUDAGraphWrapper

        if not self.use_full_cudagraph_decode or envs.VLLM_BATCH_INVARIANT:
            return
        if self.vllm_config.parallel_config.data_parallel_size > 1:
            return
        if not isinstance(self.model, CUDAGraphWrapper):
            return
        if self.block_size <= 0:
            return

        # Steady-state first-pass query length: num_spec drafts + bonus + the
        # one extra slot appended by extend_all_queries_by_N (matches serving;
        # see _first_pass_full_eligible, which bounds q0 <= num_spec + 2).
        #
        # Under Dynamic SD (speculative_config.num_speculative_tokens_per_batch_size)
        # the scheduler picks a batch-size-dependent K per step via a dense,
        # deterministic num_reqs -> K lookup, so q0 = K + 2 varies by num_reqs
        # instead of being a single constant. _first_pass_q0_by_num_reqs()
        # returns that per-bucket q0 (identical for every bucket in the static
        # case). Without per-bucket q0, any num_reqs whose scheduled K differs
        # from the configured max would never find its shape in
        # concrete_cudagraph_entries and would fall back to a lazy capture
        # mid-serving -- exactly the acceptance-dip transient this warmup pass
        # exists to avoid.
        num_reqs_to_q0 = self._first_pass_q0_by_num_reqs()
        # forward_0 captures one graph per EXACT (num_reqs, q0) (no
        # padding/bucketing), so to avoid a lazy-capture transient at any
        # request count the batch passes through (ramp-up, steady state, and
        # drain), warmup-capture every num_reqs in 1..max_num_seqs at its
        # bucket's q0 (num_splits is forced fixed at build time, so no
        # max_cudagraph_capture_size gate is needed -- see
        # _first_pass_full_eligible). Bounded only by the drafter buffers.
        buckets = [
            (n, q0)
            for n, q0 in num_reqs_to_q0.items()
            if n * q0 <= self.max_num_tokens
        ]
        if not buckets:
            return
        # Block-table width must match the runtime width so the serving-time
        # _bind_persistent_first_pass_buffers does not reallocate (which would
        # orphan the captured graph's baked buffer address). The runner sizes it
        # as cdiv(max_model_len, block_size); mirror that.
        block_table_width = (self.max_model_len + self.block_size - 1) // self.block_size

        import vllm.compilation.monitor as cg_monitor
        from vllm.distributed.parallel_state import graph_capture

        logger.info(
            "[DRAFT-CG] warmup-capturing draft forward_0 FULL cudagraphs for "
            "(num_reqs, q0)=%s",
            buckets,
        )
        prev_enabled = cg_monitor.cudagraph_capturing_enabled
        cg_monitor.set_cudagraph_capturing_enabled(True)
        try:
            with graph_capture(device=self.device):
                for num_reqs, q0 in buckets:
                    self._warmup_capture_one_first_pass(
                        num_reqs, q0, block_table_width
                    )
        finally:
            cg_monitor.set_cudagraph_capturing_enabled(prev_enabled)

    def _first_pass_q0_by_num_reqs(self) -> dict[int, int]:
        """Map each num_reqs bucket (1..max_batch_size) to the forward_0 q0
        (num_spec_for_that_bucket + 2) it actually runs with at serving time.

        Static configs use the same q0 (self.num_speculative_tokens + 2) for
        every bucket. Dynamic SD configs pick a batch-size-dependent K via the
        same dense num_reqs -> K lookup the scheduler builds
        (build_dynamic_sd_schedule_lookup), so each num_reqs bucket gets its
        own q0. self.num_speculative_tokens is still the configured static
        ceiling here: this runs during warmup, before any propose() call has
        overridden it with a per-step dynamic K.
        """
        if not self.speculative_config.uses_dynamic_speculative_decoding():
            q0 = self.num_speculative_tokens + 2
            return {n: q0 for n in range(1, self.max_batch_size + 1)}

        from vllm.v1.spec_decode.dynamic.utils import build_dynamic_sd_q0_lookup

        q0_lookup = build_dynamic_sd_q0_lookup(
            self.speculative_config.num_speculative_tokens_per_batch_size,
            vllm_max_batch_size=self.max_batch_size,
            vllm_num_speculative_tokens=self.num_speculative_tokens,
        )
        return {n: q0_lookup[n] for n in range(1, self.max_batch_size + 1)}

    def _warmup_capture_one_first_pass(
        self, num_reqs: int, q0: int, block_table_width: int
    ) -> None:
        """Capture one forward_0 FULL graph for a given num_reqs using dummy
        metadata that matches the serving-time shapes exactly (same persistent
        buffers, same BatchDescriptor), so propose() finds it in
        concrete_cudagraph_entries and replays instead of capturing."""
        num_tokens = num_reqs * q0
        batch_desc = BatchDescriptor(
            num_tokens=num_tokens, num_reqs=num_reqs, uniform=True
        )
        if batch_desc in self.model.concrete_cudagraph_entries:
            return

        device = self.device
        # query_start_loc with stride q0: [0, q0, 2q0, ..., num_reqs*q0].
        qsl = (self.arange[: num_reqs + 1] * q0).to(torch.int32)
        qsl_cpu = (
            torch.from_numpy(self.token_arange_np[: num_reqs + 1]).to(torch.int32) * q0
        )
        dummy_block_table = torch.zeros(
            (num_reqs, block_table_width), dtype=torch.int32, device=device
        )
        # Dummy context length; the AOT schedule is recomputed against real
        # seq_lens each serving step, so this only needs to be valid at capture.
        dummy_seq_lens = torch.full(
            (num_reqs,), q0, dtype=torch.int32, device=device
        )
        # PADDING_SLOT_ID (-1) so the dummy forward writes no KV.
        dummy_slot = torch.full(
            (num_tokens,),
            PADDING_SLOT_ID,
            dtype=self._slot_mapping_buffer.dtype,
            device=device,
        )
        cad = CommonAttentionMetadata(
            query_start_loc=qsl,
            query_start_loc_cpu=qsl_cpu,
            seq_lens=dummy_seq_lens,
            num_reqs=num_reqs,
            num_actual_tokens=num_tokens,
            max_query_len=q0,
            max_seq_len=self.max_model_len,
            block_table_tensor=dummy_block_table,
            slot_mapping=dummy_slot,
        )
        # Bind to the same persistent buffers serving uses, then build exactly
        # as the serving forward_0 does (fast_build=False -> AOT scheduler_metadata).
        self._bind_persistent_first_pass_buffers(cad, num_reqs, num_tokens)
        cad.max_seq_len = self.max_model_len
        _, per_layer_attn_metadata = self.build_per_group_and_layer_attn_metadata(
            cad, for_full_capture=True
        )
        model_kwargs, _ = self.build_model_inputs_first_pass(
            num_tokens, num_tokens, mm_embed_inputs=None
        )
        # One eager warmup pass, then the capturing FULL pass (mirrors the
        # target runner's _warmup_and_capture). Output is discarded either way.
        for mode in (CUDAGraphMode.NONE, CUDAGraphMode.FULL):
            with set_forward_context(
                per_layer_attn_metadata,
                self.vllm_config,
                num_tokens=num_tokens,
                num_tokens_across_dp=None,
                cudagraph_runtime_mode=mode,
                batch_descriptor=batch_desc,
                slot_mapping=self._get_slot_mapping(num_tokens),
            ):
                self.model(**model_kwargs)

    @torch.inference_mode()
    def dummy_run(
        self,
        num_tokens: int,
        use_cudagraphs: bool = True,
        is_graph_capturing: bool = False,
        slot_mappings: dict[str, torch.Tensor] | None = None,
    ) -> None:
        # FIXME: when using tree-based specdec, adjust number of forward-passes
        # according to the depth of the tree.
        only_one_forward_pass = is_graph_capturing or self.parallel_drafting
        for fwd_idx in range(
            1 if only_one_forward_pass else self.num_speculative_tokens
        ):
            if fwd_idx <= 1:
                (
                    cudagraph_runtime_mode,
                    num_input_tokens,
                    num_tokens_across_dp,
                    batch_desc,
                ) = self._determine_batch_execution_and_padding(
                    num_tokens, use_cudagraphs=use_cudagraphs
                )

            # Make sure to use EAGLE's own buffer during cudagraph capture.
            if (
                self._draft_attn_layer_names
                and slot_mappings is not None
                and next(iter(self._draft_attn_layer_names)) in slot_mappings
            ):
                slot_mapping_dict = self._get_slot_mapping(num_input_tokens)
            else:
                slot_mapping_dict = slot_mappings or {}

            with set_forward_context(
                None,
                self.vllm_config,
                num_tokens=num_input_tokens,
                num_tokens_across_dp=num_tokens_across_dp,
                cudagraph_runtime_mode=cudagraph_runtime_mode,
                batch_descriptor=batch_desc,
                slot_mapping=slot_mapping_dict,
            ):
                if self.supports_mm_inputs:
                    input_ids = None
                    inputs_embeds = self.inputs_embeds[:num_input_tokens]
                else:
                    input_ids = self.input_ids[:num_input_tokens]
                    inputs_embeds = None

                kwargs = dict(
                    input_ids=input_ids,
                    positions=self._get_positions(num_input_tokens),
                    inputs_embeds=inputs_embeds,
                )
                if self.pass_hidden_states_to_model:
                    kwargs["hidden_states"] = self.hidden_states[:num_input_tokens]
                self.model(**kwargs)

    def _get_eagle3_use_aux_hidden_state_from_config(self) -> bool:
        """
        Some eagle3 heads (e.g., nvidia/gpt-oss-120b-Eagle3-v2) do not use auxiliary
        hidden states and directly uses the last layer output just like eagle1.
        They might indicate this by setting "use_aux_hidden_state" to False
        inside the "eagle_config" dict of their hf_config.
        """
        if self.method != "eagle3":
            return False
        # Assume that eagle3 heads use aux hidden states by default
        use_aux_hidden_state = True
        eagle_config = getattr(self.draft_model_config.hf_config, "eagle_config", None)
        if eagle_config is not None:
            use_aux_hidden_state = eagle_config.get("use_aux_hidden_state", True)
        return use_aux_hidden_state

    def validate_same_kv_cache_group(self, kv_cache_config: KVCacheConfig) -> None:
        """
        Validate that all drafting layers belong to the same KVCacheGroup.
        Need this assumption to ensure all drafting layers can use the
        same AttentionMetadata.
        May extend to multiple AttentionMetadata in the future.
        """
        kv_cache_groups: dict[str, int] = {}
        for id, kv_cache_group in enumerate(kv_cache_config.kv_cache_groups):
            for layer_name in kv_cache_group.layer_names:
                kv_cache_groups[layer_name] = id
        assert (
            len(
                set(
                    [
                        kv_cache_groups[layer_name]
                        for layer_name in self._draft_attn_layer_names
                    ]
                )
            )
            == 1
        ), "All drafting layers should belong to the same kv cache group"

    def initialize_attn_backend(
        self,
        kv_cache_config: KVCacheConfig,
        kernel_block_sizes: list[int] | None = None,
    ) -> None:
        """
        Initialize AttentionGroups for draft layers using kv_cache_config.
        Called from the model runner's initialize_metadata_builders.
        """
        all_attn_layers = get_layers_from_vllm_config(
            self.vllm_config,
            AttentionLayerBase,  # type: ignore[type-abstract]
        )

        # Find which kv_cache_group the draft layers belong to
        self.validate_same_kv_cache_group(kv_cache_config)
        kv_cache_spec = None
        for gid, group in enumerate(kv_cache_config.kv_cache_groups):
            if self._draft_attn_layer_names & set(group.layer_names):
                self.kv_cache_gid = gid
                kv_cache_spec = group.kv_cache_spec
                break

        attention_groups: dict[tuple[str, str], AttentionGroup] = {}
        if kv_cache_spec is not None:
            for layer_name in self._draft_attn_layer_names:
                attn_backend = all_attn_layers[layer_name].get_attn_backend()
                backend_key = attn_backend.full_cls_name()
                if backend_key not in attention_groups:
                    layer_kv_cache_spec = kv_cache_spec
                    if isinstance(layer_kv_cache_spec, UniformTypeKVCacheSpecs):
                        layer_kv_cache_spec = layer_kv_cache_spec.kv_cache_specs[
                            layer_name
                        ]

                    kernel_block_size = (
                        kernel_block_sizes[self.kv_cache_gid]
                        if kernel_block_sizes is not None
                        and self.kv_cache_gid < len(kernel_block_sizes)
                        else None
                    )
                    attn_group = AttentionGroup(
                        backend=attn_backend,
                        layer_names=[layer_name],
                        kv_cache_spec=layer_kv_cache_spec,
                        kv_cache_group_id=self.kv_cache_gid,
                    )
                    attn_group.create_metadata_builders(
                        self.vllm_config,
                        self.device,
                        kernel_block_size=kernel_block_size,
                    )
                    attention_groups[backend_key] = attn_group
                else:
                    attention_groups[backend_key].layer_names.append(layer_name)

        self.draft_attn_groups = list(attention_groups.values())
        self.block_size = (
            self.draft_attn_groups[0].get_metadata_builder().kv_cache_spec.block_size
        )
        logger.debug("Using block size %d for drafting layers", self.block_size)

    def _determine_batch_execution_and_padding(
        self,
        num_tokens: int,
        use_cudagraphs: bool = True,
        uniform_decode: bool = False,
    ) -> tuple[CUDAGraphMode, int, torch.Tensor | None, BatchDescriptor]:
        cudagraph_mode, batch_desc = self.cudagraph_dispatcher.dispatch(
            num_tokens,
            uniform_decode=uniform_decode,
            valid_modes=({CUDAGraphMode.NONE} if not use_cudagraphs else None),
        )
        num_tokens_padded = batch_desc.num_tokens

        # Extra coordination when running data-parallel since we need to
        # coordinate across ranks
        # TODO(Flechman): support DBO ubatching
        should_ubatch, num_tokens_across_dp = False, None
        if self.vllm_config.parallel_config.data_parallel_size > 1:
            should_ubatch, num_tokens_across_dp, synced_cudagraph_mode = (
                coordinate_batch_across_dp(
                    num_tokens_unpadded=num_tokens,
                    parallel_config=self.vllm_config.parallel_config,
                    allow_microbatching=False,
                    num_tokens_padded=num_tokens_padded,
                    cudagraph_mode=cudagraph_mode.value,
                )
            )
            assert not should_ubatch, "DBO ubatching not implemented for EAGLE"

            # Extract DP-synced values
            if num_tokens_across_dp is not None:
                dp_rank = self.dp_rank
                num_tokens_padded = int(num_tokens_across_dp[dp_rank].item())
                # Re-dispatch with DP padding so we have the correct
                # batch_descriptor
                cudagraph_mode, batch_desc = self.cudagraph_dispatcher.dispatch(
                    num_tokens_padded,
                    valid_modes={CUDAGraphMode(synced_cudagraph_mode)},
                )
                # Assert to make sure the agreed upon token count is correct
                # otherwise num_tokens_across_dp will no-longer be valid
                assert batch_desc.num_tokens == num_tokens_padded
                num_tokens_across_dp[dp_rank] = num_tokens_padded

        return cudagraph_mode, num_tokens_padded, num_tokens_across_dp, batch_desc


# NOTE(woosuk): Currently, the below code is not used and we always use argmax
# to sample the draft tokens. We will use this after we find a way to manage
# the draft prob tensor.
# Refer to https://github.com/vllm-project/vllm/pull/16899 for the details.
# FIXME(woosuk): The logic here is duplicated with the main sampling code.
# We should refactor this to reuse the same sampling implementation.
def compute_probs_and_sample_next_token(
    logits: torch.Tensor,
    sampling_metadata: SamplingMetadata,
) -> tuple[torch.Tensor, torch.Tensor]:
    if sampling_metadata.all_greedy:
        # For greedy requests, draft_probs is not used in rejection sampling.
        # Therefore, we can just return the logits.
        probs = logits
        next_token_ids = logits.argmax(dim=-1)
        return next_token_ids, probs

    assert sampling_metadata.temperature is not None

    # Use epsilon comparison to detect greedy sampling (temperature ~ 0.0)
    # consistent with sampler.py's _SAMPLING_EPS threshold
    temperature = sampling_metadata.temperature
    # Avoid division by zero if there are greedy requests.
    if not sampling_metadata.all_random:
        is_greedy = temperature < _SAMPLING_EPS
        temperature = torch.where(is_greedy, 1.0, temperature)
    logits.div_(temperature.view(-1, 1))
    probs = logits.softmax(dim=-1, dtype=torch.float32)

    # NOTE(woosuk): Currently, we ignore most of the sampling parameters in
    # generating the draft tokens. We only use the temperature. While this
    # could degrade the acceptance rate, it does not affect the distribution
    # of the generated tokens after rejection sampling.

    # TODO(woosuk): Consider seeds.
    q = torch.empty_like(probs)
    q.exponential_()
    # NOTE(woosuk): We shouldn't use `probs.div_(q)` because the draft_probs
    # will be used later for rejection sampling.
    next_token_ids = probs.div(q).argmax(dim=-1).view(-1)
    if not sampling_metadata.all_random:
        greedy_token_ids = probs.argmax(dim=-1)
        next_token_ids = torch.where(is_greedy, greedy_token_ids, next_token_ids)
    return next_token_ids, probs

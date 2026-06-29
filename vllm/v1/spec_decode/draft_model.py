# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import torch
import torch.nn as nn
from typing_extensions import override

from vllm.config import CUDAGraphMode, VllmConfig
from vllm.config.utils import replace
from vllm.logger import init_logger
from vllm.model_executor.model_loader import get_model
from vllm.v1.spec_decode.llm_base_proposer import SpecDecodeBaseProposer

logger = init_logger(__name__)


class DraftModelProposer(SpecDecodeBaseProposer):
    def __init__(
        self,
        vllm_config: VllmConfig,
        device: torch.device,
        runner=None,
    ):
        super().__init__(
            vllm_config=vllm_config,
            device=device,
            pass_hidden_states_to_model=False,
            runner=runner,
        )
        self._raise_if_vocab_size_mismatch()
        self._raise_if_draft_tp_mismatch()

        # The standalone draft decode loop is a uniform query_len==1 decode and
        # can be captured with FULL cudagraphs (one graph per batch-size bucket,
        # reused across draft steps). Enable it when the resolved compilation
        # config uses full cudagraphs and we are not forced eager. This is the
        # intent flag, read at load time to wrap the model; it may be cleared in
        # initialize_cudagraph_keys if the resolved cudagraph mode lacks full
        # cudagraphs (e.g. the attention backend does not support them).
        self.use_full_cudagraph_decode = (
            self.compilation_config.cudagraph_mode is not None
            and self.compilation_config.cudagraph_mode.has_full_cudagraphs()
            and not self.speculative_config.enforce_eager
        )

    @override
    def initialize_cudagraph_keys(self, cudagraph_mode: CUDAGraphMode) -> None:
        """Register cudagraph keys for the draft model.

        When full cudagraphs are available we register the target's resolved
        mode on the drafter dispatcher (full uniform-decode keys for the draft
        decode loop, plus piecewise keys for the variable-length first pass),
        using the draft decode query length of 1 token per request. Otherwise we
        fall back to the base (PIECEWISE-only) behavior.
        """
        # cudagraph_mode is the resolved mode (load_model ran before resolution,
        # so this is the authoritative decision point for FULL drafting).
        self.use_full_cudagraph_decode = (
            not self.speculative_config.enforce_eager
            and cudagraph_mode.has_full_cudagraphs()
        )
        if self.use_full_cudagraph_decode:
            # The draft decode loop is a uniform query_len==1 decode (one token
            # per request), so the dispatcher's uniform_decode_query_len must be
            # 1. Using 1 + num_speculative_tokens here mis-buckets multi-request
            # decode batches: the dispatcher computes num_reqs as
            # num_tokens_padded // uniform_decode_query_len, so e.g. a 4-request
            # batch collapses onto a (num_tokens=6, num_reqs=1) graph, baking a
            # 1-sequence attention layout that is then replayed over 4 real
            # requests -> cross-request attention contamination -> draft garbage.
            # (FA3's scheduler_metadata depends on the exact num_reqs.)
            #
            # The shared cudagraph_capture_sizes are rounded up to multiples of
            # (1 + num_speculative_tokens) for the target's spec-decode shapes,
            # which is too coarse for a query_len==1 decode (it can leave no
            # bucket <= max_num_seqs). Supply our own fine batch-size buckets so
            # every decode batch dispatches to a correctly-sized (N, N) FULL
            # graph instead of falling back to PIECEWISE.
            self.cudagraph_dispatcher.initialize_cudagraph_keys(
                cudagraph_mode,
                uniform_decode_query_len=1,
                decode_capture_sizes=self._draft_decode_capture_sizes(),
            )
            self._wrap_model_for_full_cudagraph()
        else:
            super().initialize_cudagraph_keys(cudagraph_mode)
        logger.info(
            "Draft model cudagraph keys initialized: mode=%s full_decode=%s",
            self.cudagraph_dispatcher.cudagraph_mode,
            self.use_full_cudagraph_decode,
        )

    def _draft_decode_capture_sizes(self) -> list[int]:
        """Fine-grained batch-size buckets for the draft's query_len==1 decode
        FULL cudagraphs: [1, 2, 4] then steps of 8, always including
        max_num_seqs so the largest real batch fills its bucket exactly (the
        decode graph is captured only at a full fill). Bounded by max_num_seqs
        and the resolved max cudagraph capture size."""
        max_num_seqs = self.vllm_config.scheduler_config.max_num_seqs
        max_cg = self.compilation_config.max_cudagraph_capture_size or max_num_seqs
        cap = min(max_num_seqs, max_cg)
        sizes = {1, 2, 4, cap}
        sizes.update(range(8, cap + 1, 8))
        return sorted(s for s in sizes if 1 <= s <= cap)

    def _raise_if_vocab_size_mismatch(self):
        self.speculative_config.verify_equal_vocab_size_if_draft_model()

    def _raise_if_draft_tp_mismatch(self):
        # Note(Tomas Ruiz) If we run the target model with TP > 1 and
        # the draft model with TP = 1, then the different TP ranks collide.
        # Specifically when all ranks compile the draft model on rank 0
        # (because TP=1), then the torch compile cache is overwritten and corrupted.
        # We need a mechanism like this: https://github.com/vllm-project/vllm/pull/5414
        # To prevent this error, we assert that both TP sizes must be the same.
        spec_cfg = self.speculative_config
        tgt_tp = spec_cfg.target_parallel_config.tensor_parallel_size
        draft_tp = spec_cfg.draft_parallel_config.tensor_parallel_size
        if draft_tp != tgt_tp:
            raise ValueError(
                f"Currently, 'draft_tensor_parallel_size' and 'tensor_parallel_size' "
                f"must be the same. Got {draft_tp} and {tgt_tp}. "
                "Please pass 'draft_tensor_parallel_size' in the speculative_config."
            )

    @override
    def _create_draft_vllm_config(self) -> VllmConfig:
        base = super()._create_draft_vllm_config()
        spec = self.speculative_config

        return replace(
            base,
            quant_config=None,
            parallel_config=replace(
                spec.draft_parallel_config,
                rank=self.vllm_config.parallel_config.rank,
            ),
            model_config=spec.draft_model_config,
        )

    @override
    def _get_model(self) -> nn.Module:
        from vllm.compilation.backends import set_model_tag

        draft_vllm_config = self._create_draft_vllm_config()
        with set_model_tag("draft_model"):
            model = get_model(
                vllm_config=draft_vllm_config,
                prefix="draft_model",
            )
        return model

    @override
    def _maybe_share_embeddings(self, target_language_model: nn.Module) -> None:
        # Draft models don't share embeddings with the target model
        pass

    @override
    def _maybe_share_lm_head(self, target_language_model: nn.Module) -> None:
        # Draft models don't share lm_head with the target model
        pass

Here's the compacted state — everything needed to continue, nothing of the debugging path.

## Goal
Make speculative decoding with a **standalone draft model** (`method="draft_model"`, Qwen3-0.6B drafting Qwen3-1.7B, `num_speculative_tokens=5`) a net throughput win. Must stay standalone-draft (not EAGLE/MTP).

## Root cause (settled)
The draft model never gets a CUDA graph, so each draft forward runs fully eager (~14 ms at batch 1) vs the target's FULL-cudagraph forward (~2 ms). With 5 draft steps that's ~76 ms draft vs ~2 ms target per step → spec decode is a net loss at every batch size (0.12× at B=1 → 0.68× at B=500). Acceptance is healthy (~0.65–0.82), so speculation quality is not the issue. Config-only knobs (`compilation_config.cudagraph_mode`) **cannot** fix it — verified.

## What must be done — fix = MEDIUM, all in `~/ws/vllm` (editable, pure Python)
Three gates keep the drafter eager (NONE); fixing them to capture a FULL cudagraph per draft step:
1. `vllm/v1/worker/gpu_model_runner.py` — `_check_and_update_cudagraph_mode` (~L6511): add `uses_draft_model()` so `drafter.initialize_cudagraph_keys` is actually called.
2. `gpu_model_runner.py` (~L5658): allow FULL (not just PIECEWISE) in the `use_cudagraphs` capture gate.
3. `gpu_model_runner.py` (~L5022 pattern): wrap `drafter.model` in `CUDAGraphWrapper(..., FULL)` at load.
4. `vllm/v1/spec_decode/llm_base_proposer.py` (~L370): let `initialize_cudagraph_keys` pass FULL; make `dummy_run` capture **one graph per draft-step index** (the 5 serial `model()` calls in the Python loop can't be a single graph).
5. `vllm/v1/attention/backends/flash_attn.py`: drafter's metadata builder needs `use_full_cuda_graph=True` + per-step `scheduler_metadata` (today `build_for_drafting` uses `fast_build=True`, skipping AOT scheduling).

**Reusable (already exists):** CudagraphDispatcher, CUDAGraphWrapper, persistent input buffers, FA metadata builder with `scheduler_metadata`.
**Top risks:** per-step attn-metadata consistency (positions/slot_mapping/seq_lens into persistent buffers before each replay); extra per-step FA3 scheduler kernel possibly eating savings; drafter attention backend must report `AttentionCGSupport=FULL`.
**Note:** PIECEWISE-only (just gate #1) cuts ~14→~3–5 ms — still a net loss. FULL is required.

## Iteration loop (no verl needed)
Edit fork → rerun benchmark → check `draft: forward_*` drops toward ~2 ms:
```
cd /cb/home/akilp/experiments/draft_syncing/spec_decode_benchmark
source /cb/home/akilp/ws/verl_draft_syncing/verl/.venv/bin/activate
export CUDA_VISIBLE_DEVICES=0 HF_HOME=/cb/ml-eng/hf_cache VLLM_LOGGING_LEVEL=INFO
python3 bench_point.py --num-spec-tokens 5 --max-num-seqs 1 --num-prompts 2 --max-tokens 400 --spec-timing --spec-timing-interval 30
```
Editable install → no reinstall; pure Python → no CUDA rebuild. If stale: `VLLM_DISABLE_COMPILE_CACHE=1`. **Final step before declaring victory:** one end-to-end run under verl (it uses `external_launcher` + post_step patch; cudagraph code is identical but confirm once).

## Constraints / facts
- One H100; run GPU work sequentially from the main session (background subagents can't get Bash approval).
- Do not modify anything under `~/ws/verl_draft_syncing/verl/`.
- Benchmark tooling + this conclusion are saved in project memory (`specdecode-draft-no-cudagraph`, `spec-decode-benchmark`).

## Open decision (your call)
(a) Full patch plan for FULL-cudagraph drafter capture, or (b) prototype gate-#1 + PIECEWISE first for a quick measured signal.
# Standalone Draft-Model FULL CUDA Graph Capture — Work Summary

Branch: `akilp/draft_model_full_cuda_graph`
Scope: FULL CUDA graph capture for **standalone draft models** only (not EAGLE/MTP).
Goal: speed up spec-decode RL generation (stable small batches). Losslessness is
guaranteed by the spec-decode algorithm itself — the target verifies every draft
token, so draft-side graph numerics can only affect **acceptance/throughput**,
never output correctness.

## 0. Background: the two draft forward shapes

`DraftModelProposer.propose()` runs the draft model in two distinct shapes, and the
whole story below is about which of them can be safely FULL-cudagraphed:

1. **`forward_0` (first pass)** — scores the target's just-verified tokens. A uniform
   **multi-query** batch: `num_reqs` requests, each with `q0 = max_query_len` query
   tokens (`q0 = num_spec + 2`). Same shape the *target* model FULL-captures for its
   spec-decode verify. `num_tokens = num_reqs * q0`.
2. **`forward_loop` (decode loop)** — generates the remaining draft tokens, one token
   per request. A uniform **`query_len == 1` decode**, `num_tokens = num_reqs`. This is
   the target-proven-safe FULL-cudagraph pattern and the main throughput win.

Originally the draft model ran eager / at best piecewise. The work below added FULL
capture, first for the decode loop (kept), then for `forward_0` (added → removed →
re-added-and-fixed).

## 1. Final state (what is actually in the tree today)

Files touched vs the fork point (`5848f228e`):

| File | Role in the final design |
|---|---|
| `vllm/v1/spec_decode/draft_model.py` | `use_full_cudagraph_decode` intent flag; `initialize_cudagraph_keys` registers FULL keys with `uniform_decode_query_len=1` + fine-grained `_draft_decode_capture_sizes()`; wraps model in `CUDAGraphWrapper`. |
| `vllm/v1/spec_decode/llm_base_proposer.py` | The core: persistent buffers, forward_0 FULL path (`_first_pass_full_eligible`, `_bind_persistent_first_pass_buffers`, `capture_first_pass_cudagraphs`), decode-loop FULL path (`_bind_persistent_decode_buffers`), lazy capture (`_maybe_full_cudagraph_capture`), verify facility. |
| `vllm/v1/cudagraph_dispatcher.py` | Honors `uniform_decode_query_len`; dedicated fine-grained `_decode_bs_to_padded` map + `decode_capture_sizes` arg. |
| `vllm/v1/attention/backends/flash_attn.py` | `_spec_decode_force_num_splits` hook to pin FA3 `max_num_splits` for forward_0 capture. |
| `vllm/v1/worker/gpu_model_runner.py` | Initializes drafter cudagraph keys; calls `capture_first_pass_cudagraphs()` during the warmup window. |

Net result:
- **Decode loop → FULL cudagraph.** Lazily captured during serving (one `(N,N)` graph
  per batch-size bucket, captured only when a real batch fills the bucket). Kept
  throughout; the safe, proven win.
- **forward_0 → FULL cudagraph, re-added and fixed today (`407715d7d`).** Pre-captured
  at warmup for every `num_reqs` in `1..max_num_seqs`. Enabled **only when
  `VLLM_BATCH_INVARIANT` is OFF and not data-parallel**; otherwise it falls back to the
  piecewise/dispatcher path (still torch.compile-cudagraphed).

## 2. Commit-by-commit timeline (the add / remove / re-add arc)

| # | Commit | Date | What it did |
|---|---|---|---|
| 1 | `62ea406f0` | 06-22 | **Init drafter dispatcher.** Enables PIECEWISE for in-loop decode forwards (~14→6 ms). |
| 2 | `c2d425f3a` | 06-22 | **Decode-loop FULL capture.** query_len==1 decode captured/replayed as FULL, one graph per bucket. forward_loop ~6→1.4 ms at B=1; e2e ~99→174 tok/s. forward_0 still eager. |
| 3 | `e6a50aeda` | 06-22 | **forward_0 FULL capture — FIRST attempt.** Gated to steady-state uniform batches; added first-pass persistent buffers. Reported 174→363 tok/s at B=1. *(Later found buggy at large batch.)* |
| 4 | `451b22cda` | 06-23 | **Fix decode-loop mis-bucketing at B>1.** Dispatcher was keyed with `uniform_decode_query_len = 1+num_spec`, but the loop is truly `query_len==1`. `num_reqs = num_tokens_padded // query_len` collapsed a 4-req batch onto a `(6,1)` graph → cross-request attention contamination (B=4 acceptance 0.668→0.196). Fix: pass `uniform_decode_query_len=1`. |
| 5 | `340dc75e9` | 06-24 | **Dispatcher honors `uniform_decode_query_len`.** The arg was accepted but ignored (always used the `__init__` value). Companion to #4 — actually stores it. No-op for the target. |
| 6 | `dc8a97acd` | 06-24 | **Fix decode-loop FULL corruption at B>1.** FA bakes the active-row layout at capture. The loop built metadata at the real `batch_size` and captured lazily at whatever partial batch came first, so a `(4,4)` graph captured at a 1-active-row batch replayed as garbage/NaN. Fix: build metadata at the padded `input_batch_size`; clear padding rows to `seq_len 0`/`NULL_BLOCK_ID`; defer capture until a full bucket; pin `max_seq_len` to `max_model_len`. |
| 7 | `0142c0627` | 06-29 | **Fine-grained decode capture sizes.** Shared `cudagraph_capture_sizes` are rounded to multiples of `(1+num_spec)` — too coarse for a query_len==1 decode (often no bucket ≤ `max_num_seqs`), causing PIECEWISE fallback / `(N,1)` mis-buckets. Added dedicated `_decode_bs_to_padded` map + `decode_capture_sizes`. Noted a ~0.02 acceptance dip at B=64 / k5 B=4 = FA3 fixed-vs-dynamic-split numerics (throughput-only, not a correctness bug; reproduced identical to baseline under `--enforce-eager`). |
| 8 | `dc74787de` | 07-02 | **REMOVE forward_0 FULL (revert of #3).** Diagnosed: forward_0 is multi-query; FA3's FULL path needs the AOT `scheduler_metadata` buffer (tile-count semaphore reset each replay). The drafter built with `fast_build=True` (`scheduler_metadata=None`), and `VLLM_BATCH_INVARIANT` also force-disables AOT → replay corrupts, scaling with `num_reqs`. B=256 overall acceptance 0.454 vs eager 0.619. Removed the whole first-pass FULL machinery; forward_0 → piecewise. Decode-loop FULL kept. |
| 9 | `407715d7d` | 07-09 | **RE-ADD + FIX forward_0 FULL (today).** Root cause fully understood — the earlier corruption was two things: (a) no AOT `scheduler_metadata` (fast_build), and (b) **lazy mid-generation capture** of a multi-query graph pollutes the capturing step's own draft output (FA3's tile scheduler is wrong on the capture pass). Fixed correctly — see §3. |

Note the double-reversal the prompt referred to: forward_0 FULL was **added** (#3),
**removed** (#8), then **re-added with a correct fix** (#9). The decode-loop FULL path
(#2, #4–#7) was never reverted.

## 3. How forward_0 was finally fixed (`407715d7d`)

Four cooperating pieces, all gated behind `_first_pass_full_eligible`:

1. **AOT scheduler_metadata.** `build_per_group_and_layer_attn_metadata(for_full_capture=True)`
   builds with `fast_build=False`, so FA3 runs AOT scheduling and populates its
   persistent `scheduler_metadata` buffer (the tile-count semaphore that must reset each
   replay). This is exactly how the target builds its captured decode.
2. **Forced fixed `num_splits`.** New `_spec_decode_force_num_splits` hook in
   `flash_attn.py` pins `max_num_splits = 1` around forward_0 builds. Needed because
   `num_tokens = num_reqs*(num_spec+2)` can exceed `max_cudagraph_capture_size` (sized
   for the target's `num_spec+1` decode, one short of forward_0's `num_spec+2`);
   otherwise FA3 leaves the dynamic, non-cudagraph-safe split count `0`. This also lets
   eligibility *not* gate on `max_cudagraph_capture_size` (important at B=1, where the
   coarse gate otherwise forced forward_0 eager).
3. **Warmup pre-capture** (`capture_first_pass_cudagraphs`, called from
   `gpu_model_runner.capture_model` inside the warmup window). Captures a forward_0 graph
   for **every** `num_reqs` in `1..max_num_seqs` with dummy metadata matching serving
   shapes (same persistent buffers, same `BatchDescriptor`). This sidesteps failure (b):
   serving *replays* pre-captured graphs instead of lazily capturing mid-generation.
   forward_0 keys per **exact** `num_reqs` (no padding/bucketing).
4. **`max_seq_len` pinned** to `max_model_len` so the baked `max_seqlen_k` covers
   sequences as they grow and the AOT schedule is computed against a constant bound.

Eligibility gate (`_first_pass_full_eligible`) requires: `use_full_cudagraph_decode`;
**not** DP>1; **not** `VLLM_BATCH_INVARIANT` (BI force-disables AOT → would corrupt); and
a steady-state uniform batch (`q0 <= num_spec+2`, `num_tokens == num_reqs*q0 <=
max_num_tokens`). Prefill/mixed/ragged fall back to the dispatcher.

## 4. Decode-loop FULL path (the stable core)

- Registered with `uniform_decode_query_len=1` and fine-grained buckets
  (`[1,2,4]` then steps of 8, always including `max_num_seqs`).
- Metadata built at the **padded** `input_batch_size`; block_table/seq_lens copied into
  drafter-owned persistent buffers; padding rows zeroed (`seq_len 0` / `NULL_BLOCK_ID`).
- `max_seq_len` pinned to `max_model_len`.
- Lazy capture: a partial batch runs **eager** until a full-bucket batch captures the
  `(N,N)` graph with all N rows active; after that, partial batches replay it correctly
  (their padding rows are `seq_len 0`).

## 5. Known residuals, caveats, and TODOs

- **Decode-loop acceptance residual at large batch (~1–2% at B≥256, and k5 B=4).**
  Accepted, throughput-only. It is FA3 fixed-split-vs-dynamic-split numerics of the FULL
  cudagraph, **not** a correctness bug — reproduces baseline exactly under
  `--enforce-eager`, and outputs stay correct because the target verifies every draft
  token. (Accepted 2026-07-02.)
- **forward_0 FULL requires `VLLM_BATCH_INVARIANT` OFF.** Under batch-invariant (a
  verification-only mode) forward_0 silently falls back to piecewise — AOT scheduling is
  banned under BI, which is precisely what the multi-query FULL graph needs.
- **forward_0 FULL disabled under DP>1** (would need cross-rank coordination).
- **Asymmetry in capture strategy:** forward_0 is *warmup* pre-captured (multi-query,
  lazy capture pollutes output); the decode loop is still *lazily* captured during
  serving (query_len==1, safe to capture at replay). This is intentional, not a bug.
- **No new `TODO`/`FIXME` markers** were introduced by this work; the `TODO`/`FIXME`
  strings found in the touched files are all pre-existing (FA2 audit, sliding-window,
  tree-specdec forward-pass count, sampling-code duplication, etc.).
- **Debug facility:** `VLLM_DRAFT_VERIFY_GRAPH=1` re-runs each FULL-graph draft forward
  eagerly on identical buffers and reports graph-vs-eager drift (hidden-state diff +
  greedy-argmax flip rate); trajectory-free. `VLLM_DRAFT_VERIFY_INTERVAL` controls
  logging cadence. Zero cost when off. This was essential to diagnose the forward_0
  corruption independent of acceptance-level trajectory divergence.

## 6. Validation status (from commit messages / memory, batch-invariant OFF)

- Decode-loop FULL: acceptance matches baseline within fp noise at B≤16; 2.1–4.9×
  throughput; run-to-run deterministic on both graph and eager paths.
- forward_0 FULL (fixed): graph-vs-eager ~0.01% argmax flips (bf16 noise, ramp only);
  B=1 spec 167→294 tok/s (ratio 0.73→1.30, beats baseline); acceptance == eager at all
  batch sizes tested (no regression).
- Related but separate: the DSD (dynamic spec decode, PR #32374) port was kept on the
  FULL-cudagraph path deliberately (upstream forced piecewise); risk area there is
  `prev_num_spec_tokens` / dynamic-width draft buffers.

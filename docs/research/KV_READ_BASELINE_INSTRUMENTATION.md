# KV read baseline instrumentation RFC

**Status:** research design; no runtime behavior changed  
**Scope:** Strata engine only; independent of ASM-FlashKV and expert ColdStore work  
**Baseline branch:** `main` at the branch point for this RFC

## 1. Objective

Establish a trustworthy baseline for KV traffic during prefill and decode before evaluating GQA shared-read scheduling, KV INT8, prefetch, or residency policy.

The measurement must distinguish:
- logical K/V elements requested by attention;
- bytes actually consumed by the attention operator/kernel;
- bytes transferred between memory tiers or backend buffers;
- repeated consumption of the same logical KV block/head across query heads;
- time spent waiting for data versus executing attention.

A KV allocation size, a host/backend copy, or a cache-cell lookup is **not** evidence of attention read traffic.

## 2. Repository findings and instrumentation boundary

The current tree contains the llama.cpp-derived KV-cache implementation in:
- `engine/third_party/strata-llama/src/llama-kv-cache.cpp`
- `engine/third_party/strata-llama/src/llama-kv-cache.h`
- graph construction in `engine/third_party/strata-llama/src/llama-graph.cpp` and `.h`.

The KV-cache layer allocates K/V tensors, maintains cells/slots, prepares micro-batches, and reports allocation sizes. These are useful metadata sources, but they do not measure bytes consumed by attention.

The host-side `app/host/src/lib/chat-metrics.ts` reports token/context usage; it is not an engine KV traffic counter. The similarly named `app/host/src/lib/attention.ts` is notification/sound UI code and is unrelated to model attention.

**CPU hook located:** `engine/third_party/strata-llama/ggml/src/ggml-cpu/ops.cpp` contains `ggml_compute_forward_flash_attn_ext_f16_one_chunk` (around line 8614), `ggml_compute_forward_flash_attn_ext_tiled` (around line 8852), and dispatch in `ggml_compute_forward_flash_attn_ext` (around line 9348, at the inspected tree revision). These are kernel-side candidates; the KV allocator is not.

**Integration blocker:** `struct ggml_compute_params` in `ggml-cpu-impl.h` currently carries `ith/nth`, work-buffer fields, `threadpool`, and `use_ref`, but no caller-owned metrics context. `ggml-cpu.c` initializes it in the graph worker path (around line 3122). A global/static counter or heap allocation in the kernel would violate the ownership and concurrency rules. Before instrumenting `ops.cpp`, trace `ggml_cplan` creation and graph execution so an opt-in context can be carried into `ggml_compute_params`, with per-worker slots and an explicit reset/read lifecycle. The initial implementation should count logical K/V bytes for one CPU kernel variant only. Do not call them physical DRAM bytes.

GPU kernels remain separate measurement paths; host/backend copies are not substitutes for bytes consumed by a device attention kernel.

## 3. Counter contract

Counters are opt-in and scoped to one inference run (or one explicitly identified graph execution). No process-global cumulative state.

Required counters:
- `prefill_steps`, `decode_steps`;
- `logical_k_elements`, `logical_v_elements`;
- `logical_k_bytes`, `logical_v_bytes`;
- `attention_ops`, `attention_duration_ns`;
- `context_tokens`, `batch_tokens`, `ubatch_tokens`;
- `n_query_heads`, `n_kv_heads`, `head_dim`, K/V dtype and layout;
- `backend_id` and kernel/op identifier.

Additional counters only when the implementation can establish the identity and source reliably:
- unique logical KV blocks consumed;
- repeated block/head consumption;
- backend/tier transfer bytes and transfer count;
- wait/synchronization duration;
- cache hit/miss and prefetch hit/miss.

For GQA, report the theoretical query-to-KV head mapping separately from observed reuse. Do not claim shared physical reads merely because several query heads map to one KV head. A reuse factor must be based on a stable logical KV identity and an explicitly defined measurement boundary.

## 4. Low-overhead implementation rules

1. Disabled by default; disabled path must not add per-element branches or atomics.
2. Prefer per-execution/per-worker counters; aggregate after the operation.
3. No allocation in the attention inner loop.
4. Use checked/saturating counter updates and expose an overflow flag; never wrap silently.
5. Keep instrumentation out of model outputs and numerical decisions.
6. Preserve existing attention kernels, AVX2/AVX-VNNI paths, GPU paths, and fallback selection.
7. Do not add a scheduler, prefetch policy, quantization, or storage-tier changes in the instrumentation patch.

If a backend cannot expose exact physical memory traffic, the report must state that and avoid relabeling logical bytes as physical bytes.

## 5. Experimental protocol

Run baseline and instrumented builds with identical:
- commit, model/tokenizer hashes, quantization and KV dtype;
- backend, kernel selection, CPU/GPU topology and thread/affinity settings;
- context lengths, prompt tokens, generated tokens, batch/ubatch sizes;
- warmup, repetitions, and synchronization policy.

Separate prefill and decode. Include short and long contexts and at least one multi-sequence batch. Record raw per-run counters, elapsed time, throughput, TPOT P50/P95/P99, peak host/device memory, and confidence intervals.

Correctness gate: exact token/logit parity where deterministic; otherwise the project's established numerical tolerance and task-quality gate. Performance claims require repeated runs and uncertainty intervals.

## 6. Acceptance criteria

- Counters reconcile with the documented logical tensor geometry.
- No counter overflow or unreported dropped samples.
- Disabled instrumentation has no material regression under the same benchmark protocol.
- Instrumented results do not alter tokens/logits beyond the established tolerance.
- Every metric is labeled logical, estimated, or physically observed.
- Raw results and complete environment metadata are attached.

## 7. Explicit non-goals

This RFC does not implement GQA shared-read optimization, KV INT8, scheduling, prefetch, MFlashKV tiering, or expert ColdStore. It does not modify PR #7448/#7552. It does not claim that TileKV's AMX/vLLM results transfer to Strata's other backends.

## 8. Proposed implementation sequence

1. Trace graph attention op to concrete backend kernels and document exact hook points.
2. Add the opt-in counter contract and one CPU backend implementation.
3. Add deterministic counter tests and disabled-path regression coverage.
4. Add backend-specific implementations only where semantics are equivalent.
5. Capture a reproducible baseline.
6. Only then prototype GQA shared-read scheduling behind a separate flag and compare parity plus end-to-end TPOT.

No hardware-specific validation is required until the code-level CI and deterministic tests pass.

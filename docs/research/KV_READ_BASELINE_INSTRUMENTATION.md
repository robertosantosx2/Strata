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

**CPU hook located:** `engine/third_party/strata-ggml/ggml/src/ggml-cpu/ops.cpp` contains `ggml_compute_forward_flash_attn_ext_f16_one_chunk` (around line 8614), `ggml_compute_forward_flash_attn_ext_tiled` (around line 8852), and dispatch in `ggml_compute_forward_flash_attn_ext` (around line 9348, at the inspected tree revision). These are kernel-side candidates; the KV allocator is not.

**Integration design (no public ggml_cplan layout change):** add a separate opt-in API, ggml_graph_compute_with_metrics(cgraph, cplan, metrics), while preserving ggml_graph_compute() and ggml_graph_compute_with_ctx() unchanged. The new API validates a versioned caller-owned metrics header and a caller-owned per-worker slot array sized for the effective cplan->n_threads. It passes the metrics context through an internal graph-compute implementation into the internal threadpool; the graph worker then sets a per-worker pointer in ggml_compute_params. The internal threadpool pointer is installed only for the duration of that graph-compute call and cleared before return. No process-global state, hidden allocation, or public ggml_cplan ABI change is needed. The caller zeroes/reuses the slots only when no graph is executing and reads them only after graph completion.

Proposed v1 layout (all fields fixed-width, caller-owned, versioned):
- header: version, struct_size, worker_capacity, reserved-zero;
- workers: pointer to worker_capacity slots;
- each worker slot: logical_k_bytes, logical_v_bytes, overflow_flags, reserved-zero.

The first implementation should instrument only ggml_compute_forward_flash_attn_ext_f16_one_chunk. In that function, count one K row and one V row only after the mask check admits the KV position and immediately around the actual K/V consumption. Derive row bytes from the tensor type and row geometry (not the stride including padding); saturate local per-call totals, then merge once into that worker's slot using checked/saturating arithmetic. This avoids atomics and per-element instrumentation. A partials invocation counts the K/V rows it actually consumes; the later partial reduction does not count them again. Report these as logical bytes processed by this CPU kernel variant, not physical DRAM traffic. The tiled kernel and GPU backends remain uninstrumented until their own access semantics are independently defined.

The graph-compute call is synchronous: the metrics pointer lifetime spans the call; no worker may retain it after return. Concurrent graph executions must use distinct threadpools and metrics blocks. Reusing one threadpool concurrently remains unsupported, consistent with its existing mutable graph/cplan state.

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

1. Implement the versioned caller-owned metrics API without changing ggml_cplan layout.
2. Thread the scoped metrics pointer through the internal threadpool and ggml_compute_params.
3. Instrument only the F16 one-chunk CPU kernel with mask-aware logical row-byte accounting.
4. Add deterministic geometry, overflow, worker-isolation, disabled-path, and token/logit parity tests.
5. Capture a reproducible CPU baseline; add backend-specific paths only with separately defined semantics.
6. Only then prototype GQA shared-read scheduling behind a separate flag and compare parity plus end-to-end TPOT.

No hardware-specific validation is required until the code-level CI and deterministic tests pass.


## Source-trace findings (2026-12-10)

- There is exactly one graph-worker construction site for `ggml_compute_params` in the vendored CPU backend: `ggml_graph_compute_thread()` in `ggml-cpu.c`. It initializes `ith/nth`, work buffer, threadpool, and `use_ref`. The metrics slot can be attached there without touching individual operation dispatch call sites.
- The internal `ggml_threadpool` owns the graph/cplan pointers and worker array. `ggml_graph_compute()` either creates a disposable pool or updates a caller-supplied pool, kicks workers, waits for completion, and then returns synchronously. A scoped metrics pointer can therefore be installed on that pool before kickoff and cleared after the graph barrier/return path. It must not be stored in `ggml_cplan` or retained by a worker.
- The worker slot is selected by `state->ith`; the CPU attention kernel receives the same `ggml_compute_params` pointer on each dispatch. This provides a single-writer slot per worker and avoids atomics. The API must reject a metrics block whose worker capacity is below `cplan->n_threads` (conservative even if the existing pool later clamps the effective count).
- Public declarations belong in `ggml-cpu.h`; the existing public `ggml_cplan` struct in that header remains unchanged. Invalid metrics version/size/capacity should return `GGML_STATUS_FAILED` before workers are started. Existing `ggml_graph_compute()` and `ggml_graph_compute_with_ctx()` retain their current behavior by delegating to an internal implementation with a null metrics pointer.
- The chosen kernel has contiguous dimension-0 rows and already asserts row-contiguous K/V inputs. Use `ggml_row_size(type, ne0)` for the logical row size; do not use `nb[1]`, which can include padding. The loop's `mv == -INFINITY` check is the gate: only admitted KV positions reach the K dot and V accumulation. Local per-invocation totals can be merged once into the worker slot after the loop.
- **Test integration constraint:** the vendored ggml CMake explicitly forces `GGML_BUILD_TESTS=OFF`, and this checkout has no ggml-owned test directory. Strata's independent `engine/tests/core` CTest targets are the appropriate place for a CPU-only contract test, linked against the actual in-tree ggml CPU target. The test must exercise invalid version/size/capacity, disabled-path parity, deterministic small F16 attention byte counts, mask exclusion, worker-slot isolation, and saturation. A docs-only or header-layout test is not sufficient to claim the kernel counters work.

This source trace narrows the implementation to three production files (`ggml-cpu.h`, `ggml-cpu-impl.h`, `ggml-cpu.c`, plus `ops.cpp`) and one Strata CTest target. Runtime edits remain gated on adding that executable test in the same change; do not ship a metrics API without an executable consumer test.

**Build-tree correction:** the default build source is `engine/third_party/strata-ggml/ggml`, selected by `engine/cmake/strata_ggml.cmake`; `STRATA_GGML_DIR` can override it. The initial trace used the parallel `engine/third_party/strata-llama/ggml` copy. I re-fetched the default `strata-ggml` files at this PR head and verified that the critical source points match exactly: `ggml_threadpool` at line 481, `ggml_compute_state` at 508, `ggml_compute_params` construction at 3122, `ggml_graph_compute` at 3399, and the F16 one-chunk attention kernel at 8614 with the mask gate at 8740. All implementation work must target `strata-ggml`, not `strata-llama`. The CMake override remains an explicit build-configuration caveat.
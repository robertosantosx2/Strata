# Betelgeuse → STRATA Qwen4: learned expert Oracle and prefetch research

**Status:** remote code audit + RFC; no runtime code changed.  
**Date:** 2026-12-12  
**Target branch:** `docs/qwen4-omp-mtp-msi-experiment-2026-12-08` at `a763751573446fdccbdb33922fc8bed6ca00f166`.  
**Research branch base:** the target branch above.  
**MSI reference:** i7-12650H, 16 GiB RAM, RTX 3050 Laptop 4 GiB SM86, AVX2 + AVX-VNNI.

## 1. Research question

Can a small, model-specific CPU Routing Oracle anticipate Qwen4-35B-A3B's **future nonresident expert IDs** early enough to warm their host pages or bounded staging buffers before exact routing requests them, reducing exposed NVMe/page-fault/H2D latency without changing the model's exact route?

The exact Qwen4 router remains authoritative. The predictor is advisory and may only influence speculative data movement or, in a later experiment, cache admission priority. It must not change top-16 IDs, sigmoid probabilities, selection bias, routed weights, output values, sampling or tokens.

## 2. Exact target and model shape

The audited target is the Qwen4 implementation on branch `a7637515...`, not the older `main` branch at `c234774...`. Its key Qwen4 files have identical Git blob SHAs to `alesha-pro/Strata@6328e2f...`:

- `engine/include/strata/hy4flash_gguf/expert_heat.hpp`: `12b3c17b835fbafd54c129c56b002ec40e586d5b`
- `engine/include/strata/hy4flash_gguf/pcie_model.hpp`: `61590b9bae80d0474bedc596d812421ab2c9a2c2`
- `engine/src/hy4flash_gguf/own/router.cu`: `ded6c1c11c5d9b581d38f764481b3476109a82ff`
- `engine/src/hy4flash_gguf/forward.cu`: `300aec01fbfd65ceed44deea243eb8bad2ec2ebf`
- `engine/src/hy4flash_gguf/engine.cpp`: `72d519f4553601133b9352a4b50a88366792782e`

Qwen4-35B-A3B's documented trunk is 40 blocks (the file has 41 including the MTP block), with a 40 × 256 expert profile. The native router uses sigmoid probabilities plus selection bias and selects top-16. Geometry is read from GGUF metadata; instrumentation must use `Geometry` and per-block specs rather than hard-coded dimensions.

## 3. What STRATA already does (Qwen4 path)

### 3.1 Exact router

- `engine/src/hy4flash_gguf/own/router.cu`: CUDA sigmoid gate + selection bias, deterministic top-16 selection and normalized routed weights.
- Exact IDs and weights are produced on GPU; host-visible route callbacks are optional diagnostics.

### 3.2 Residency and current-layer miss pipeline

- `engine/src/hy4flash_gguf/forward.cu`: `ExpertSlices` owns per-block pools, resident slot maps, CLOCK/hot admission, pinned staging, mmap/pread sources, a separate CUDA copy stream and asynchronous producer/worker paths.
- `plan_slots()` receives the exact IDs for the current block, accounts hits/misses and assigns slots. `stage_async()` then reads the selected expert's gate/up/down planes and uploads them.
- The current pipeline is demand-driven: it stages experts after the exact route IDs for that block are available. No future-layer learned expert prefetch was found in the audited path.
- `ExpertSlices::kWays = 16`; staging has three planes per way. Do not consume these buffers speculatively without a separate bounded ownership protocol.

### 3.3 Existing cache policy and CPU/GPU placement

- `ExpertHeat` is an exact online frequency signal, not a predictor. It observes already-selected expert IDs, halves scores every 100 processed tokens, samples up to 32 candidate slots for victim choice, and admits only when the incoming expert's score beats the least-hot candidate.
- `PcieModel` is an adaptive cost fit for splitting current misses between CPU and GPU. It learns CPU and GPU service-time models from observed layers and chooses the number of GPU misses. It predicts placement cost, not future expert IDs.
- `DenseResidency` reports tier hits/misses, H2D/D2D bytes and CPU-computed misses/result bytes.

These are valuable owners and baselines. Do not introduce a second cache, a second residency map or another CPU/GPU split controller.

### 3.4 Existing route diagnostics

- `HY4_FLASH_ROUTING_DUMP` in `engine/src/hy4flash_gguf/engine.cpp` writes text rows: generation-loop step, block, then 16 expert IDs. It copies only 16 IDs, so when `n_tok > 1` it records only the first row. During prompt chunks `rd.step` can remain 0; the dump is therefore not a complete prompt trace.
- The callback copies IDs D2H synchronously. `forward.cu` synchronizes the CUDA stream before invoking `on_routing`; this diagnostic hook disables several optimized paths (for example async/window decode and graph-capture eligibility).
- Use it only to obtain small decode ground-truth traces (steady-state `n_tok == 1`), not for performance measurements, complete prompt traces or an always-on production collector.
- The separate `FNX_ROUTE_TRACE` / `FNX_PREFETCH_PROBE` mechanisms belong to the Flash-Next split engine (48×512 or 64×512), not this Qwen4 path. They are not a Qwen4 baseline.
- The generic `terminal/tools/collect_profile_traces.py --dump-routing` helper and its binary parser are a separate route format; compatibility with this Qwen4 executable has not been established. Do not merge formats by assumption.

## 4. What Betelgeuse contributes

Betelgeuse's CPU Routing Oracle is a small, model-specific INT8 predictor (AVX-VNNI path) that predicts future expert IDs from selected hidden-state taps. Its published Inkling weights/taps are model-specific and must not be reused for Qwen4.

Transferable idea: learn the relationship between an earlier hidden-state tap and a later block's exact top-16 expert set, then use the prediction to move data earlier. Measure useful bytes and lead time, not just expert-ID accuracy.

## 5. Proposed Qwen4 experiment

### Stage A — offline ground truth and tap capture

1. Use `HY4_FLASH_ROUTING_DUMP` only for exact target routes in a diagnostic run; record that it disables fast paths and adds synchronization.
2. Identify one or more stable source taps in `forward.cu`. The underlying `reduced.as<float>()` is the always-available normalized FP32 activation passed to `latent_moe`; `MatIn` also carries optional `f32`/`f16` and Q8 views, but `MatIn.f32` may be null off the GEMM path. Capture `reduced.as<float>()` as the initial feature tap and record the actual route IDs from `LatentMoeTrace`.
3. Capture selected tap vectors and future target block route IDs in an opt-in diagnostic mode. Keep the existing route dump unchanged.
4. Capture model/pack hashes, block geometry, token index, source tap/block, target block, exact top-16 IDs/weights, expert bytes, residency/miss state and monotonic timestamps.
5. Use bounded sampling and prompt/session-level train/validation/sealed-test splits. No raw prompt text.

The diagnostic route callback currently synchronizes; measure its impact and do not compare its throughput to the normal path. Prefer a new bounded ring + async writer for feature vectors, or use offline replay if a low-overhead tap cannot yet be guaranteed.

### Stage B — predictor baselines

Compare on the same held-out traces:

1. Exact route (ground truth).
2. Existing ExpertHeat / profile-frequency policy (residency baseline, not a predictor).
3. Simple cross-layer linear/low-rank predictor.
4. Betelgeuse-style INT8 MLP predictor, trained specifically for Qwen4 taps and 256 experts.

Metrics:
- top-16 recall and precision, per target block;
- byte-weighted precision/recall for experts that were nonresident at prediction time;
- useful predicted bytes and wasted bytes;
- lead time distribution and percentage ready before demand;
- predictor CPU latency, memory footprint and AVX-VNNI speed;
- performance separated by cold/warm page cache and by cache capacity.

A predictor that raises recall by predicting too many experts is not useful. Primary metric is useful nonresident bytes delivered before demand at a bounded byte budget.

### Stage C — safe host-page prefetch

First integration should warm the existing host file cache only, without reserving VRAM slots or changing cache ownership:

- bounded candidate queue keyed by (model generation, block, expert);
- priority by confidence × expert bytes × estimated deadline slack;
- deduplication and cancellation on stale generation;
- bounded bytes ahead and a hard CPU/IO budget;
- exact route still performs ordinary `plan_slots()` and `stage_async()`;
- if the predicted expert is not selected, it is simply an unused page-cache read; it must not alter residency.

Audit the GGUF mapping/reader API before choosing `madvise`, `posix_fadvise`, `readahead` or an explicit pread worker. Do not add a new file descriptor or page-cache manager until the existing `Gguf` ownership is understood.

### Stage D — optional pinned staging prefetch

Only if Stage C shows a measurable cold-read bottleneck:

- add a separate small staging pool; do not steal the existing 16 × 3 current-demand staging ways;
- prefetch into host staging without allocating a VRAM slot;
- at exact route time, late-bind a slot and promote a matching staging entry to the ordinary upload path;
- stale predictions, evictions, duplicate tickets and cancellation must be safe.

### Stage E — optional predictive cache admission

Only after A-D pass: compare existing ExpertHeat eviction/admission with a future-use score. Keep exact observed heat separate from predicted heat; do not train or mutate exact heat with speculative routes. Never let predictions evict an expert currently claimed by a reader or in-flight kernel.

## 6. Do not port these Betelgeuse ideas directly

- **BasinKV:** Betelgeuse's located experiment is QSA-specific prefill/state capacity work, not generic Qwen4 KV tiering. Its separate NVMe overflow experiment shows severe decode slowdown (4K: 24.79→4.51 tok/s; 16K: 20.03→1.94 tok/s). Keep as capacity research only.
- **DFlash2:** Qwen4 branch already has a DFlash2 integration and measurements; compare it to current behavior rather than porting Betelgeuse's implementation.
- **MTP:** separate Qwen4 compatibility work exists (upstream PR #8891); do not conflate with expert routing prediction.
- **MLA/CISA:** no initial integration; require independent correctness/retrieval evidence.

## 7. MSI constraints

- RTX 3050 4 GiB: do not reserve VRAM for speculative experts; Stage C is host-page-cache only.
- 16 GiB RAM: cap outstanding prefetch bytes and pinned memory tightly; avoid a large resident copy of the model.
- i7-12650H AVX-VNNI: candidate for CPU predictor inference, but benchmark against CPU contention from expert misses and data staging.
- NVMe: prefetch only if measured cold page reads contribute to exposed latency. If experts are already warm in page cache, predictor may not help.
- Use the exact Qwen4 GSQ-RCO IQ3_XXS checkpoint and pack for the eventual MSI comparison; preserve the model/pack hashes.

## 8. Acceptance and stop conditions

- No changes to exact route IDs/weights or output semantics.
- Trace completeness, sampling and diagnostic overhead are reported.
- Learned predictor must beat the best static/ExpertHeat baseline on a sealed set for useful nonresident bytes before demand.
- Stage C must reduce measured cold-read stall or end-to-end decode latency without unacceptable wasted I/O, RAM pressure or CPU contention.
- No improvement in warm-cache runs is acceptable if the cold-cache workload is the stated target, but the claim must be limited to that workload.
- If the page cache is already warm, the predictor has insufficient lead time, or prefetch bytes exceed useful bytes by the agreed budget, stop.
- Hardware speedup is not claimed until a controlled MSI A/B benchmark passes.

## 9. References

- Betelgeuse Oracle: https://github.com/Betelgeuse-AI/Betelgeuse/blob/main/docs/oracle.md
- Betelgeuse research handover: https://github.com/Betelgeuse-AI/Betelgeuse/blob/main/docs/research-handover.md
- STRATA Qwen4 branch: https://github.com/robertosantosx2/Strata/tree/docs/qwen4-omp-mtp-msi-experiment-2026-12-08
- Qwen4 model recipe/results: https://github.com/robertosantosx2/Strata/blob/docs/qwen4-omp-mtp-msi-experiment-2026-12-08/docs/QWEN4_35B.md
- ExpertHeat: https://github.com/robertosantosx2/Strata/blob/docs/qwen4-omp-mtp-msi-experiment-2026-12-08/engine/include/strata/hy4flash_gguf/expert_heat.hpp
- PCIe cost model: https://github.com/robertosantosx2/Strata/blob/docs/qwen4-omp-mtp-msi-experiment-2026-12-08/engine/include/strata/hy4flash_gguf/pcie_model.hpp
- Qwen4 expert staging and residency: https://github.com/robertosantosx2/Strata/blob/docs/qwen4-omp-mtp-msi-experiment-2026-12-08/engine/src/hy4flash_gguf/forward.cu
- Qwen4 router: https://github.com/robertosantosx2/Strata/blob/docs/qwen4-omp-mtp-msi-experiment-2026-12-08/engine/src/hy4flash_gguf/own/router.cu
- Qwen4 route dump: https://github.com/robertosantosx2/Strata/blob/docs/qwen4-omp-mtp-msi-experiment-2026-12-08/engine/src/hy4flash_gguf/engine.cpp

## 10. Gate A source audit (2026-12-12)

### Hidden-state tap is available

- `engine/include/strata/hy4flash_gguf/mat.hpp` defines `MatIn` with `q8`, optional `f16`, optional `f32`, `n` and a staging stamp. `MatIn.f32` is null off the GEMM path; it must not be assumed present.
- In `forward.cu`, `reduced.as<float>()` is the always-available normalized activation passed to `latent_moe`; `f_cur_in` is built from it plus the Q8 image via `mat_staged(...)` and is also passed to `latent_moe`. The initial Oracle feature tap should be `reduced.as<float>()`, not the optional `MatIn.f32` field.
- `latent_moe` can return `LatentMoeTrace tr` with exact IDs. `ForwardOptions::on_routing` currently runs after `cudaStreamSynchronize(stream)`, so a diagnostic callback can safely copy the activation and `tr.ids` for a small offline sample. It is not suitable for throughput benchmarking.
- The new opt-in `ForwardOptions::on_oracle_trace` callback carries block, absolute token position, feature width, expert count, top-k, `reduced.as<float>()` and exact route IDs. The first implementation intentionally accepts only `n_tok == 1`.
- For a later asynchronous collector, `reduced` scratch may be reused after the block. Copy the tap to a dedicated bounded device ring on the compute stream, then D2H from that ring on a copy stream; do not let an async D2H read race with scratch reuse.

### GGUF page-cache path

- `engine/include/strata/hy4flash_gguf/model_file.hpp` wraps `GgufModel`: `at()` returns mapped tensor bytes, `pread_at()` reads into an owning buffer, and `physical()` maps virtual offsets to shard path + physical file offset.
- The underlying `GgufFile` uses read-only `mmap(MAP_PRIVATE)` on POSIX and keeps its file descriptor private; the audited reader has no explicit page-prefetch API.
- `ExpertSlices::stage_async()` reads the three expert planes through the mapped pointer when available, otherwise `pread_at()`, then stages pinned and uploads on the separate CUDA copy stream.
- Candidate for Stage C: add a bounded `ModelFile::prefetch_at(offset, bytes)` backed by a page-aligned `madvise(MADV_WILLNEED)` on the existing mapping, or a reader-owned `posix_fadvise(POSIX_FADV_WILLNEED)`/`readahead` implementation using the existing shard fd. Do not open a file descriptor per ticket. Measure actual cold-read latency; the hint is advisory and may not help when the page cache is already warm.

### Gate A status

- [x] Identified the exact Qwen4 feature source (`reduced.as<float>()`, with optional MatIn views) and exact route output (`LatentMoeTrace` IDs).
- [x] Identified the current synchronization cost of the route callback.
- [x] Identified the mapped GGUF / `pread_at` ownership and absence of an explicit prefetch API.
- [x] Implement a bounded diagnostic trace callback with absolute position metadata and a versioned binary schema; keep it opt-in and separate from the existing route dump.
- [ ] Add a CPU-only page-prefetch range test and a cold/warm file-cache benchmark before any live prefetch integration.


## 11. Existing generic STRATA prefetch subsystem — reuse, do not duplicate

The same Qwen4 branch also contains a mature generic path in `engine/include/strata/core/expert_source.hpp` and `engine/src/core/expert_source.cpp`. It is not called by `hy4flash_gguf/forward.cu` or `hy4flash_gguf/engine.cpp` (no `RouterLookahead`, `warm_scored` or `ExpertSource` call sites were found in that Qwen4 path), but it provides a strong implementation reference:

- `RouterLookahead` runs on a worker thread. It applies the next layer's BF16 router matrix to the current layer's host activation using `bf16_rows_dot_multi` (AVX2, AVX1 fallback), predicts top-k and can look 1–4 layers ahead. It is deterministic router lookahead, not a learned Oracle.
- Its current confidence is rank-derived: `(k-rank)/k`, halved for each additional layer. `stats_score()` compares predictions with exact nonresident route IDs and can track top-k, top-k+4 and top-k+10.
- `ExpertSource::warm_scored()` carries per-expert confidence and `ahead`; `FileExpertSource::warm_scored()` applies queue-pressure confidence admission, a per-window speculative byte budget, deduplication and a layer-clock deadline.
- `FileExpertSource::warm()` uses OS page warming (`madvise(MADV_WILLNEED)` on Linux / PrefetchVirtualMemory on Windows). The scheduled I/O path also supports background reads, late drops and counters: `pf_bytes`, `pf_used_bytes`, `pf_late`, `pf_rej_conf`, `pf_rej_budget`, `pf_budget_bytes`, `crit_us`.
- The generic source can optionally stage predicted experts into `ForesightSwap`, but Qwen4's `ExpertSlices` has a separate owner and staging lifetime.

Compatibility boundary:
- The generic RouterLookahead currently ranks raw BF16 dot-product logits. Qwen4 uses sigmoid gate scores plus `exp_probs_b.bias` selection bias before top-16; applying the generic predictor unchanged would not reproduce Qwen4's exact selection.
- `FileExpertSource` is based on the generic CPU expert layout. Its direct compatibility with Qwen4's `ffn_routed_up/down` latent expert tensors is not established.
- Qwen4 `hy4flash_gguf` does not call this generic predictor/source. Reuse its queue policy, confidence/deadline/budget semantics and metrics, but add an adapter or narrow shared abstraction for `ExpertSlices`; do not create a second scheduler or cache.

Revised predictor baselines for Qwen4:
1. ExpertHeat/profile only (current admission baseline).
2. A Qwen4-correct deterministic L+1 router lookahead (raw router logits transformed with sigmoid + selection bias, top-16), if the required host router weights and activation are available.
3. Betelgeuse-style learned INT8 Oracle trained on Qwen4 taps.


## 12. Superseded Gate B0 implementation — wrong engine boundary (2026-12-13)

### Implementation (not valid for the target model)

Branch: `research/betelgeuse-qwen4-trace-collector-20261212`.

**This implementation does not instrument the Qwen4-35B-A3B GSQ-RCO execution path and must not be treated as Gate B0.** It adds the callback to `strata::hy4_flash::run()` / `hy4flash_gguf/forward.cu`, which is selected only for `ModelFamily::Hy4Flash` (`hy_v4_flash`). The target checkpoint is `qwen4exp`, which follows the generic native generation path in `engine/src/program/generate.cpp`. Enabling `STRATA_BUILD_HY4_FLASH=ON` only compiles and links the unrelated Hy4-Flash engine.

- Added `ForwardOptions::on_oracle_trace`, a separate hook from the legacy route dump. It receives the exact normalized FP32 feature tap (`reduced.as<float>()`), exact `LatentMoeTrace` IDs, block, absolute position, `n_embd`, `n_experts` and `top_k`.
- The hook runs only for `n_tok == 1` in the first version. This deliberately avoids ambiguity in the `[n_embd,n_tok]` / `[top_k,n_tok]` layouts while the dataset contract is established; prompt chunks are not recorded.
- `HY4_FLASH_ORACLE_TRACE=/path/to/trace.bin` enables the collector. Without this variable, the normal inference path has no Oracle trace callback and no new capture work.
- Capture is capped at 64 MiB per process. The collector stops cleanly at the cap and reports `HY4_ORACLE_TRACE records=... bytes=... stopped=...` on close.
- The binary format is `HY4ORCL1`, version 1, endian marker, `n_embd`, `n_experts`, `top_k`, followed by records: `block`, absolute `position`, `n_embd`, `top_k`, FP32 feature vector and int32 exact expert IDs. It stores no prompt text.
- Added `terminal/tools/inspect_hy4_oracle_trace.py` (stdlib only) to validate the file, check shapes/IDs/finite features and summarize positions, blocks and expert frequencies.

### Capture example

```bash
HY4_FLASH_ORACLE_TRACE="$HOME/logs/qwen4-oracle.bin" <the-existing-hy4_flash-command>
python3 terminal/tools/inspect_hy4_oracle_trace.py "$HOME/logs/qwen4-oracle.bin"
```

### Important limitations

- This is a correctness/data-collection hook, not a throughput path. It synchronizes the CUDA stream and performs D2H copies and file writes for every selected MoE block; enabling it disables async/window/graph fast paths. Never use these runs as performance benchmarks.
- The initial capture is decode-only (`n_tok == 1`), records each routed block for each token until the 64 MiB cap, and does not yet include model/pack hashes in the binary header. Store those hashes beside the trace in the experiment manifest.
- A CUDA build of the Hy4-Flash target succeeded, but that is not a Qwen4 build-path validation.
- The MSI Qwen4 inference completed with `--spec 2`, but no `qwen4-oracle.bin` was created and no `HY4_ORACLE_TRACE enabled` line appeared. This is consistent with the callback being in the wrong engine, not a filesystem failure.
- **Gate B0 failed / not reached.** Do not remove the `n_tok == 1` filter or repeat the MSI capture against this implementation.

### Next gate

1. Review the collector diff for compile/API correctness and run the Qwen4 CUDA build.
2. Run a short decode capture on the MSI with the exact GSQ-RCO IQ3_XXS model/pack, preserve SHA-256 values in a sidecar manifest, then run the stdlib validator.
3. Verify that disabling the collector leaves the original output and performance path unchanged; compare a short deterministic generation with and without the environment variable.
4. Only after a valid trace exists, implement training/held-out splits and the predictor baselines. Do not start host-page prefetch yet.


## 13. Correct Qwen4 engine boundary and replacement collector plan (2026-12-13)

### Runtime dispatch confirmed

The target checkpoint reports `general.architecture = qwen4exp`. In the collector branch, `engine/src/program/generate.cpp` dispatches `ModelFamily::Hy4Flash` to `strata::hy4_flash::run()` at the family dispatch block, but does not dispatch `qwen4exp` there. The ordinary Qwen4 native execution continues through the generic generation implementation in the same file. Therefore the prior collector's `HY4_FLASH_ORACLE_TRACE` environment variable is not read during this target run.

Relevant source locations on the collector branch:

- `engine/src/program/generate.cpp`: family dispatch around lines 4020–4035; only `Hy4Flash` calls `strata::hy4_flash::run()`.
- `engine/src/program/generate.cpp`: `Drive` and `drive_pool()` around lines 1675–1775. `drive_pool()` receives the host FP32 activation pointer (`x_f`), exact routed IDs and weights, embedding width and top-k, then calls the generic `expert_pool_dispatch()`.
- `drive_pool_multi_impl()` receives the verify-window activation, exact routed IDs, `n_tok`, `k` and layer. It is the relevant generic MoE dispatch hook for speculative decode; it emits one route row per token when the legacy `--dump-routing` stream is active.
- `Drive::routing` and `--dump-routing` are existing route-only diagnostics. They do not capture the feature vector and must remain backward-compatible.

### Capture contract still to prove

`x_f` is a promising generic feature tap because it is the FP32 activation actually passed to the expert pool, and `ids` are the exact IDs consumed by that pool. However, it is **not automatically equivalent** to the earlier `reduced.as<float>()` tap: its normalization point, stride/layout, and semantic position relative to Qwen4's router must be verified from the producer/call sites before assigning it the Oracle feature contract.

The replacement collector must:

1. Live in the generic Qwen4 native generation path, not `hy4flash_gguf`.
2. Capture only when an explicit `STRATA_QWEN4_ORACLE_TRACE` path is set; no environment variable means zero added capture work.
3. Reuse the exact activation and exact IDs at the same dispatch boundary, after confirming activation shape/layout and that the IDs correspond to the same token rows.
4. Record only verified one-token decode rows initially. For multi-token verify windows, do not serialize row zero and pretend it is a decode step.
5. Record an actual absolute token position. Do not label a local callback counter as an absolute position.
6. Use bounded storage, checked writes, a versioned schema and a validator. Preserve the existing `--dump-routing` format untouched.
7. Keep model/pack hashes in a sidecar manifest; never include prompt text.
8. Keep capture synchronization and I/O out of throughput measurements. The MSI run is a correctness gate only.

### Required source audit before coding

- Trace the producer of `x_f` into `drive_pool` and `drive_pool_multi_impl`; establish whether it is the router input or the post-router expert activation, whether it is normalized, and whether it is contiguous `[n_embd, n_tok]`.
- Trace `ids` layout and lifetime for both single-token and multi-token dispatch, including speculative verify windows.
- Find the exact absolute-position value at the call site and carry it into the collector without a global guess.
- Confirm `g.n_embd`, `g.n_expert`, and `g.n_expert_used` are the right geometry values for this family and target checkpoint.
- Ensure all normal and error exits close the trace and emit a final record/byte count.

### Revised status

- [x] Proved the prior collector is attached to the wrong engine for `qwen4exp`.
- [x] Identified the generic MoE dispatch boundary that receives activation and exact IDs.
- [x] Prove activation semantics, layout and absolute position at the generic verifier/CPU-pool boundary.
- [x] Implement the Qwen4-native collector and validator (source-level; compile/trace validation pending).
- [ ] Compile the actual generic Qwen4 target and produce a valid MSI trace.
- [ ] Pass Gate B0 only after the validator accepts a non-empty trace with expected blocks, positions and expert-ID bounds.


## 14. Generic Qwen4 source audit — feature and position contract (2026-12-13)

The producer/copy/consumer chain is now traced. This closes the source-audit prerequisite; the generic collector and validator are now implemented on the clean main-based branch, but have not yet been compiled or run. This does **not** pass Gate B0.

### Exact feature tap: the router input

The generic verifier's PoolMultiFn contract in engine/include/strata/core/verify.hpp defines x_f as a row-major (n_tok, n_embd) FP32 matrix and ids as (n_tok, k).

In engine/src/core/verify.cpp:

- fused_gr_read_multi(...) writes each row's hyper-connection-mixed activation to mixed_. The adjacent source comment explicitly describes this as the layer's hyper-connection mix plus per-stream normalization.
- The router projection later consumes that same mixed_ buffer as input to ffn_gate_inp.weight; the top-k operation writes the exact selected IDs to ids_.
- The CPU-pool handoff publishes xm = mixed_ + tb * N, ids_ + tb * K and weights through the doorbell. The verifier then invokes the callback with h_x_ + tb * n_embd and h_ids_ + tb * k.
- Therefore the generic callback's x_f is the FP32 router input / routed-expert input activation after the hyper-connection read and its normalization, not an output of the router and not an expert intermediate. It is the correct generic Qwen4 feature boundary to evaluate for Oracle training. It is **not** the Hy4-Flash reduced.as<float>() tensor; the two engine paths must not be conflated.

The callback receives a host copy in row-major [n_tok, n_embd] order, and the IDs in row-major [n_tok, k] order. The callback is called after the layer doorbell has rung, so these are the exact activation rows and exact route IDs used for the CPU expert dispatch. The existing dispatch wrapper passes the same pointers to expert_pool_dispatch_multi().

### Absolute position and capture eligibility

- The generic generation loop initializes p from spec_pos, which is the absolute position established by the preceding prompt/decode loop. The principal linear decode call passes this p as pos0 to ver.run(T, window.data(), p, ...); after commit, p advances by a + 1 accepted tokens. Thus p is the absolute position of row zero in that verifier window.
- The PoolMultiFn callback does not receive pos0. The collector must carry the current window's p through the per-request Drive state before calling ver.run. For an eligible one-row window, the record position is exactly p; do not derive it from a callback counter.
- Important: the callback's n_tok is the number of rows in the current verifier group (gte[grp] - gtb[grp]), not necessarily the complete window width T. A group can contain one row even when the full speculative window contains multiple rows. Therefore **checking only n_tok == 1 is insufficient**. Eligibility must also require the complete verifier window T == 1, and the ordinary linear ver.run path (not run_tree). This preserves the intended one-token decode dataset and avoids accidentally recording one row from a multi-token speculative window.
- For future multi-token support, the callback's first row corresponds to pos0 + tb; the current one-token-only collector should avoid this more general mapping and accept only T == 1.

### Implementation implications

1. Add request-local trace state to Drive: enabled writer, current absolute pos0, full verifier-window width, and an explicit linear-vs-tree eligibility flag. Set it immediately around the main decode ver.run call and clear it on every exit/round transition.
2. In drive_pool_multi_impl, capture only when the environment path is enabled, the full window width is exactly one, the round is linear, and the callback row count is exactly one. Record the layer, absolute position, geometry, feature vector and exact IDs.
3. Do not capture through the prompt read_windows path, warm-up graphs, server path, batch-slot APIs or tree verification by accident. The first implementation should be narrowly scoped to the main generate decode loop.
4. Keep capture bounded and opt-in. Because x_f is already host-side at this callback boundary, no extra CUDA synchronization or device-to-host activation copy is needed here; the file write still adds CPU/I/O overhead and remains diagnostic-only.
5. Keep --dump-routing unchanged. The new format must validate shape, finite FP32 features, expert-ID bounds, monotonic/valid positions, record count and truncation/cap status. Preserve model and pack SHA-256 values in a sidecar manifest.

### Gate A2 status

- [x] Proved the activation producer and its semantic relation to the Qwen4 router.
- [x] Proved the host-side row-major activation and exact-ID layout at the callback.
- [x] Proved the absolute window position is available as p at the main decode call site.
- [x] Identified the multi-token grouping trap: n_tok == 1 alone does not prove T == 1.
- [x] Implement the narrow main-generate-path collector and validator (source-level only).
- [ ] Compile the actual generic Qwen4 target and produce/validate a non-empty MSI trace.


## 15. Qwen4-native collector implementation (2026-12-13)

Implementation branch: `research/betelgeuse-qwen4-oracle-generic-20261213`, based directly on `main` to avoid carrying the superseded Hy4-Flash collector changes.

### Runtime contract

- Environment variable: `STRATA_QWEN4_ORACLE_TRACE=/path/to/qwen4-oracle.bin`.
- Instrumentation lives in the generic `generate.cpp` `Drive` / `drive_pool_multi_impl()` path and is armed only around the main linear `ver.run()` call.
- Capture requires full verifier window `T == 1`, callback `n_tok == 1`, a non-tree round, valid layer/position, and stable `k`. It therefore cannot accidentally take row zero from a multi-token speculative window.
- Each record stores layer, absolute 64-bit position, feature width, top-k width, the FP32 router-input row and exact expert IDs.
- The writer is opt-in, host-side, checked, and capped at 64 MiB. It does not alter `--dump-routing`.
- Format: `Q4ORCL01`, version 1, endian marker, `n_embd`, `n_experts`, `top_k`, `n_layers`, and capture flags; each record uses `uint32 layer, uint64 position, uint32 n_embd, uint32 top_k, float[n_embd], int32[top_k]`. A nonzero capture flag marks a cap/shape/write-stop partial file, which the validator rejects.
- Validator: `terminal/tools/inspect_qwen4_oracle_trace.py`; checks header/geometry and completion flags, record truncation and shapes, layer and expert bounds, finite features, monotonic positions, and duplicate layer-position pairs. Optional `--model`, `--pack`, and `--manifest` arguments produce a sidecar JSON with SHA-256 hashes for the trace, model, and pack.

### Current status

- [x] Generic Qwen4 hook and per-window absolute-position handoff implemented.
- [x] Bounded binary writer and versioned format implemented.
- [x] Independent stdlib validator added.
- [x] Binary header/record layout cross-checked against the validator's struct schema, including the incomplete-capture flag.
- [ ] Compile the generic CUDA target.
- [ ] Run a short capture on the MSI and validate a non-empty trace.
- [x] Add optional model/pack/trace SHA-256 provenance manifest generation to the validator.
- [ ] Compare capture-off/capture-on deterministic output.
- [ ] Gate B0 remains **NOT PASSED** until the MSI trace validates.

No prompt text is serialized. Example validation plus provenance: `python3 terminal/tools/inspect_qwen4_oracle_trace.py "$RUN/qwen4-oracle.bin" --model "$MODEL" --pack "$PACK/dense.bin" --manifest "$RUN/manifest.json"`. Do not rerun the previous `HY4_FLASH_ORACLE_TRACE` command: the new variable and new generic-path binary are required.

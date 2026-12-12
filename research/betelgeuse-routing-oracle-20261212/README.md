> **Superseded for Qwen4.** This initial RFC was created from the older `main` branch (`c234774...`), whose `engine/src/split`/FNX instrumentation is the Flash-Next path (48×512 / 64×512), not the Qwen4 `hy4flash_gguf` engine. Do not use this document as the Qwen4 integration plan. The correct Qwen4-specific RFC is on [`research/betelgeuse-qwen4-oracle-20261212`](https://github.com/robertosantosx2/Strata/tree/research/betelgeuse-qwen4-oracle-20261212), based on `docs/qwen4-omp-mtp-msi-experiment-2026-12-08` (`a763751...`).

# Research RFC: Betelgeuse-inspired learned routing oracle for STRATA

**Status:** design / feasibility gate; no runtime implementation in this branch yet.  
**Date:** 2026-12-12  
**Base:** `main` at `c234774038d1c9249cb33637d27b895d47b39786`  
**Related source:** https://github.com/Betelgeuse-AI/Betelgeuse/blob/main/docs/oracle.md  
**Related STRATA components:** `router_lookahead_v2.hpp`, `moe_wave_plan.hpp`, `expert_cache.hpp`, `ssd_stream_scheduler.hpp`.

## 1. Research question

Can a small, model-specific CPU predictor anticipate **nonresident expert bytes** earlier or more usefully than STRATA's current router-weight lookahead, and can those predictions be delivered to the existing scheduler early enough to hide demand I/O?

The predictor is advisory only. The model's exact router remains authoritative for expert selection, weights, logits, sampling and output tokens.

## 2. Existing STRATA baseline (do not duplicate)

- `terminal/tools/collect_profile_traces.py` already collects decode routing traces. Its `--mode routing` invokes `--dump-routing PATH`; the script documents that this collector records generated-text routing, not prompt routing.
- `terminal/tools/make_profile.py` parses the current binary route trace as repeated records: int32 layer, int32 k, k int32 expert IDs, then k float32 weights. `make_profile_mix.py` consumes the same format.
- `engine/include/strata/core/router_lookahead_v2.hpp` predicts top-k for L+1/L+2 from an approximate activation and the target layer's actual router weights; it includes shared-expert residual input, folded router weights and a latest-submission mailbox.
- `engine/include/strata/core/moe_wave_plan.hpp` plans prompt waves using prompt-end recency.
- `engine/include/strata/core/expert_cache.hpp` owns resident expert slots and the residency table.
- `engine/include/strata/core/ssd_stream_scheduler.hpp` already provides demand/prefetch priorities, 512 KiB chunked prefetch, late slot binding, stale-generation dropping, demand promotion and per-projection readiness.

The current route trace is **not sufficient to train a Betelgeuse-style predictor**: it records selected IDs and weights, but does not document hidden-state tap vectors, residency-at-decision, byte sizes or timing/deadline labels. Do not silently reinterpret the old trace format or break its consumers.

## 3. Model scope and portability

First target: Qwen4-35B-A3B GSQ-RCO IQ3_XXS, subject to confirming the exact runtime checkout and architecture metadata. Do not reuse Inkling-2-Mini predictor weights or hard-code its layer/tap geometry.

The trace and predictor must be keyed by model/checkpoint fingerprint, architecture geometry (layers, experts, hidden width, top-k), quantization/pack identity, runtime revision and tap schema. The Qwen4 40-layer / 256-expert geometry must not be forced into tools whose current defaults assume 48 layers / 512 experts.

## 4. Proposed trace schema v1 (new, opt-in)

Keep the existing `--dump-routing` binary format unchanged. Add a separate, versioned trace path only after the feasibility design is reviewed.

Each sampled decision record should include:

- model and pack fingerprints; runtime commit; schema version;
- opaque run ID and prompt/session split ID (no raw prompt text);
- generated-token index, source layer/tap ID and target layer(s);
- selected hidden-state feature vector at the tap (FP16 initially; optional calibrated INT8 later);
- exact target router expert IDs and weights when the target layer executes;
- residency/miss state at prediction time and at exact route time;
- expert byte sizes / transfer source tier (VRAM, pinned RAM, pageable RAM, NVMe);
- monotonic timestamps for tap, prediction, enqueue, transfer-ready and demand;
- sample/drop counters and trace completeness metadata.

Collection constraints:

- Disabled by default; zero hot-loop allocation and no file I/O in inference threads when disabled.
- When enabled, use a bounded queue and a background writer; report dropped samples and never claim complete traces if any were dropped.
- Sample selected layers/taps and a bounded number of generated tokens; avoid unbounded trace growth.
- Do not persist user prompt text, conversation content or other unnecessary sensitive data.
- Preserve exact route records as ground truth; predictor output never replaces them.

## 5. Baselines and evaluation

Compare all methods on identical held-out traces:

1. Exact route (ground truth; not a predictor).
2. Static profile / frequency and recency baselines.
3. Existing STRATA L+1/L+2 router lookahead.
4. Learned predictor (CPU scalar baseline, then AVX-VNNI INT8 only if useful).

Primary metrics:

- byte-weighted precision at fixed deadlines;
- useful prefetch bytes / total prefetch bytes;
- recall of nonresident expert bytes;
- lead time distribution and percentage ready before demand;
- exposed demand bytes and estimated/observed stall time;
- predictor CPU latency and memory footprint;
- false-positive bytes, duplicate tickets, stale drops and cache-slot pressure.

Top-k recall alone is insufficient: a predictor that names many experts but fetches too many bytes can make performance worse.

Split data by prompt/session, not by individual rows. Keep a sealed held-out test set untouched by training or threshold tuning. Report workload domains separately.

## 6. Integration contract (later gate; no I/O in shadow phase)

The future adapter may submit advisory prefetch tickets to the existing `TwoPriorityExpertScheduler`. It must not allocate another expert cache or scheduler.

Ticket fields should be sufficient to identify the expert, model generation, target layer, byte cost, confidence/priority and deadline. Existing late-binding, demand preemption, stale-drop, cancellation and residency ownership remain authoritative.

At exact route time:
- an already-resident expert is a no-op;
- an in-flight matching prefetch is promoted to demand without duplicate I/O;
- an incorrect or stale prediction is dropped;
- exact routing and normal demand loading always proceed if prefetch missed its deadline.

The first live integration remains opt-in and off by default. This RFC's first experiment is **shadow-only**: predictions are logged and scored; no prefetch tickets are submitted.

## 7. Gates and acceptance

### Gate A — schema / data audit (remote)

- [ ] Inspect `--dump-routing` writer and current parser implementation; document exact endianness, record boundaries, error handling and whether prompt/decode paths differ.
- [ ] Confirm Qwen4 route geometry and the actual runtime checkout/branch.
- [ ] Identify the minimal hidden-state tap(s) that can be observed without changing numerical execution.
- [ ] Estimate trace volume and bounded sampling policy.

Acceptance: a versioned schema and a concrete instrumentation point; existing trace consumers remain unchanged.

### Gate B — offline shadow feasibility

- [ ] Collect a small representative trace set with exact routes and selected taps.
- [ ] Build train/validation/sealed-test splits by prompt/session.
- [ ] Compare existing lookahead, static baselines and learned predictor.
- [ ] Report byte-weighted precision, lead time, useful bytes, CPU cost and dropped records.

Acceptance: measurable additional useful nonresident bytes before demand, at an acceptable predictor cost. If the learned predictor does not beat the existing lookahead on held-out data, stop or narrow the scope.

### Gate C — replay scheduler simulation

- [ ] Replay predictions against actual route/residency traces.
- [ ] Simulate current queue semantics: demand priority, chunk preemption, late binding, stale generations and promotion.
- [ ] Quantify stalls hidden, wasted bytes, queue delay, slot churn and demand starvation.

Acceptance: a consistent reduction in late-demand bytes/stalls without unacceptable wasted traffic or slot pressure.

### Gate D — optional runtime integration

Only after A-C pass: implement an opt-in predictor adapter and shadow/live switch, with tests for stale generations, duplicate requests, promotion, cancellation, eviction, concurrency and exact-route fallback.

Acceptance: output parity, all relevant tests and CI on the exact commit. Hardware speedup is not claimed until a controlled MSI benchmark passes.

## 8. Risks / stop conditions

- Inkling predictor weights and taps are model-specific.
- AVX-VNNI availability does not prove predictor inference is cheaper than current lookahead.
- MSI RTX 3050 has 4 GiB VRAM; prediction budgets must be bounded and must not evict demand-critical experts.
- PCIe/NVMe prefetch is useful only when lead time exceeds transfer and queue latency.
- Stop if trace overhead changes routing/timing materially, trace completeness is insufficient, the model geometry is ambiguous, or the predictor does not improve held-out byte-weighted utility.
- Do not integrate speculative decoding, BasinKV, KV quantization or WYN in this RFC.

## 9. References

- Betelgeuse CPU Oracle: https://github.com/Betelgeuse-AI/Betelgeuse/blob/main/docs/oracle.md
- Betelgeuse research handover: https://github.com/Betelgeuse-AI/Betelgeuse/blob/main/docs/research-handover.md
- STRATA route trace collector: https://github.com/robertosantosx2/Strata/blob/main/terminal/tools/collect_profile_traces.py
- STRATA trace parser/profile builder: https://github.com/robertosantosx2/Strata/blob/main/terminal/tools/make_profile.py
- STRATA router lookahead: https://github.com/robertosantosx2/Strata/blob/main/engine/include/strata/core/router_lookahead_v2.hpp
- STRATA scheduler: https://github.com/robertosantosx2/Strata/blob/main/engine/include/strata/core/ssd_stream_scheduler.hpp

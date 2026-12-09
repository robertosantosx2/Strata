# Design proposal: portable KV-block tiering for Strata

**Status:** Research proposal; not implementation-ready and not a performance claim.
**Date:** 2026-12-09
**Related work:** MiniMax-AI/MFlashKV; Strata #2734 (LMCache); #7448 and #7552 (expert ColdStore).

## 1. Executive summary

Evaluate a separate, portable KV-block storage subsystem that can manage a running inference session's attention KV blocks across VRAM, host RAM and local SSD. The initial implementation should use ordinary OS-managed files and asynchronous host I/O. Accelerator-initiated NVMe/RDMA transport is a later optional backend, not a prerequisite.

This proposal borrows MFlashKV's useful scheduling ideas—page-aligned blocks, batched submission/completion, per-request status, overlap and prefetch—but does not propose vendoring its hardware-specific transport or target module.

## 2. Problem and scope

Long-context inference can exceed the memory budget available for resident KV. A tiered design may allow cold KV blocks to live outside VRAM while retaining bounded hot caches. This is different from:
- shared-prefix caching / cross-instance restore (the topic of #2734);
- expert-weight offload and ColdStore (#7448 / #7552);
- ordinary KV quantization, which changes representation/bytes but does not by itself provide a storage lifecycle.

### Goals
- Define stable logical identities for KV blocks independent of physical storage tier.
- Bound VRAM and host-RAM usage explicitly.
- Support asynchronous, batched movement between tiers.
- Preserve correctness under concurrency, cancellation, eviction, failures and session teardown.
- Keep CPU-only and non-RDMA systems fully supported.
- Make prefetch policy observable and independently switchable.

### Non-goals for the first milestone
- Replacing LMCache or implementing cross-process prefix sharing.
- Reusing expert descriptors or expert eviction policy.
- Requiring CUDA, GPUDirect Storage, DOCA, RoCE, RDMA or a special kernel module.
- Claiming that dense SSD-backed attention is performant without workload-specific measurements.
- Changing model formats or quantization.

## 3. Lessons from MFlashKV

MFlashKV demonstrates a GPU-driven block-I/O design for specific accelerator/network/storage configurations. Concepts worth evaluating in Strata:
- page-aligned fixed-size blocks;
- grouping requests by I/O queue/link;
- distinct submit and completion phases;
- per-request completion and error status;
- overlap of independent compute and storage I/O;
- bounded HBM cache and explicit replacement;
- lookahead based on future attention demand.

Constraints that prevent treating it as a drop-in backend:
- its CUDA path is designed around Hopper-class GPUs and a compatible RoCEv2/GPUNetIO stack, not arbitrary CUDA devices;
- it is not a generic CUDA-to-local-NVMe implementation;
- its target module takes exclusive ownership of an NVMe controller and is unsuitable as a default path for a system or mounted data disk;
- attention-selection/model integration is essential; blindly reading dense KV blocks from SSD can be slower than recomputation or other fallback strategies.

Reference: https://github.com/MiniMax-AI/MFlashKV

## 4. Proposed architecture

Keep KV storage independent from InkColdStore. Share only generic, format-neutral I/O utilities if a later refactor demonstrates that the contracts truly match.

### 4.1 KVBlockDirectory

Logical metadata for each block:
- session/request identity and generation;
- model/layer identity;
- token range or sequence positions;
- KV component (K/V), head/group metadata and layout;
- dtype/quantization and layout version;
- logical byte length and required alignment;
- current tier and storage handle/offset;
- validity, checksum/version and lifecycle state.

Directory entries must not expose raw pointers as durable identity. A generation/version prevents stale completions from publishing into a reused slot.

### 4.2 KVBlockCache

Owns bounded VRAM and host-RAM staging pools plus references to cold storage. Required invariants:
- an in-flight attention read pins its source block until the consumer completion event;
- a block cannot be evicted, overwritten or reused while pinned or in flight;
- concurrent readers see one committed generation;
- writes become visible only after complete I/O and validation;
- eviction is explicit and observable; LRU is a baseline hypothesis, not a fixed requirement.

### 4.3 KVBlockScheduler

Backend-neutral request state machine with batched submission and completion. Each request should expose at least Pending, Success, Cancelled, I/O error, Corrupt/Invalid and NotCompleted states. Errors must propagate to the owning request; no silent partial success.

Responsibilities: queueing, batching, back-pressure, deadlines, cancellation, completion dispatch, retry policy where safe, and metrics. It must not own attention semantics.

### 4.4 AsyncLocalNVMe

First backend: ordinary files on a normal mounted filesystem, using OS-managed storage. Start with a simple correct implementation; evaluate io_uring or platform-specific asynchronous APIs only after the interface and tests exist. No raw controller ownership, unmounting, swap manipulation or special target kernel module.

Storage writes should use a crash-aware commit protocol: write data, validate completion, then publish directory metadata/generation. Define recovery behavior for orphaned blocks and incomplete writes.

### 4.5 KVPrefetchPlanner

Consumes runtime/attention hints and schedules bounded speculative reads. It must track useful-prefetch ratio and wasted bytes. Prefetch can be disabled independently. The initial correctness path must work without prefetch.

### 4.6 Optional accelerator transport

Only after the portable backend is correct and measured, consider a capability-gated backend for hardware that can genuinely support GPU-initiated storage I/O. Unsupported devices must fall back cleanly without changing model semantics. This backend must not become a build or runtime dependency for CPU inference.

## 5. Data path and lifecycle

1. Attention requests a logical KV block by directory identity.
2. Cache lookup returns a pinned resident block or a miss.
3. On a miss, scheduler enqueues a storage read into a bounded staging buffer.
4. Completion validates status, generation, length and optional checksum.
5. The block is promoted into the target tier and pinned for the consumer.
6. Attention consumes the block; a completion event releases the pin.
7. Eviction may select only unpinned, non-in-flight blocks.

Cancellation and session teardown must drain or invalidate outstanding operations safely. Late completions must not resurrect blocks belonging to a destroyed/reused session.

## 6. Integration boundary

KV storage should integrate at the attention/KV access layer, not inside expert loading. It must preserve the existing fully-resident path as the reference and fallback.

Relationship to current PRs:
- #7448: retain its native `.strata` physical-offset correctness boundary. No KV changes should be mixed into it.
- #7552: retain its GGUF adapter-backed expert streaming scope. Do not route KV blocks through its expert descriptors, three-projection spans or expert ring.
- A future generic async-I/O abstraction may be shared only after both domains' lifetime, pinning, error and cancellation contracts are independently specified.

## 7. Implementation phases and acceptance gates

### P0 — contract
- Define block identity, layout/versioning, ownership, lifecycle, pinning and synchronization.
- Specify crash consistency, cancellation, timeout and error propagation.
- Document memory budgets and back-pressure.

Acceptance: written invariants and state-transition tests; no engine integration yet.

### P1 — portable file-backed storage
- Implement directory + file-backed block store.
- Test alignment, offset bounds, truncation, corruption, partial writes, restart and cleanup.

Acceptance: deterministic tests pass; no special hardware or privileged setup.

### P2 — bounded cache and scheduler
- Add bounded staging pools, in-flight pinning, batched async requests and per-request status.
- Test concurrent reads, cancellation, timeouts, teardown and late completions.

Acceptance: hard memory ceilings respected under stress; no use-after-free, stale-generation publish or silent request loss.

### P3 — attention integration
- Add opt-in integration behind a runtime capability/config switch.
- Compare against fully resident KV using deterministic prompts and fixed sampling.

Acceptance: exact greedy token parity (and/or agreed logit tolerance where deterministic kernels differ); no missing, duplicated or stale KV blocks; resident fallback remains unchanged.

### P4 — prefetch and policy tuning
- Add optional attention-informed lookahead.
- Measure useful-prefetch ratio, cache hit rate, SSD bytes/token, queue depth, tail latency, stalls and RAM/VRAM ceilings.

Acceptance: demonstrate improvement on a declared workload without regressions outside that workload; otherwise keep prefetch disabled.

### P5 — optional hardware transport
- Evaluate GPU-initiated I/O only on explicitly supported hardware/software stacks.
- Keep CPU/local-file path available and testable.

Acceptance: capability gating, clean fallback, correctness parity and reproducible hardware-specific benchmarks.

## 8. Required observability

Expose counters/timers for resident hits, tier misses, bytes read/written per tier, queue depth, batch size, I/O latency distribution, promotion/eviction counts, pinned bytes, in-flight blocks, useful/wasted prefetch, cancellation and errors. Benchmarks must report model, KV format, context, batch/concurrency, hardware, storage device/filesystem, memory limits and warm/cold state.

## 9. Risks and open design questions

- Dense attention may demand most KV blocks; SSD traffic can dominate. Is there a supported sparse/selected attention path that gives a useful prefetch signal?
- KV layout and quantization may vary by model/backend. What is the narrowest stable block ABI?
- Multi-request sharing requires reference counting and tenant/session isolation; defer it unless required by the first use case.
- Crash recovery and session persistence are separate requirements; decide whether the first version is ephemeral per-process storage.
- Page size should be benchmarked against actual KV layout and I/O stack; do not hard-code MFlashKV's 4 KiB choice without measurement.
- Compression/quantization should remain orthogonal to tiering.

## 10. Maintainer questions

1. Should local KV tiering be tracked as a new Engine proposal, separate from #2734's LMCache/shared-prefix-cache scope?
2. Is there an existing KV streaming/block-store abstraction this should extend?
3. Is a CPU-first, OS-managed file backend the preferred first milestone, with accelerator-initiated I/O deferred?
4. Which attention/KV access layer is the intended integration point, and what parity criterion should gate it?

## 11. Recommendation

Do not open an implementation PR yet. First obtain maintainer agreement on the separation and integration point. Keep #7448 and #7552 independent. If accepted, implement P0/P1 as a small, testable proposal before introducing attention changes.

## References

- MFlashKV: https://github.com/MiniMax-AI/MFlashKV
- Strata LMCache discussion: https://github.com/Niko1221/Strata/issues/2734
- Strata native/adapter ColdStore boundary: https://github.com/Niko1221/Strata/pull/7448
- Strata GGUF expert ColdStore proposal: https://github.com/Niko1221/Strata/pull/7552
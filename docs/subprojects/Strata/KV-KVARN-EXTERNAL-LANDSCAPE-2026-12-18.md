# KVarN external implementation landscape — 2026-12-18

## Executive conclusion

KVarN is already being implemented in two public Strata-related code lines. Our work is not the first Strata KVarN attempt and should not be presented as a competing codec implementation.

1. **Anbeeld/Strata** has an extensive native Strata implementation. Its first two PRs (#9221 and #9421) were closed without merge; the current successor #10071 is open against `Niko1221/Strata:main`. It includes symmetric/asymmetric formats, QSA attention paths, streaming, slot concurrency, snapshots, rollback, CLI and tests.
2. **Nefon** has a merged CUDA Qwen4 implementation with KVarN K4V2/K4V4 integrated into its QSA path, prefix-ring persistence, and subsequent CUDA/HIP optimization work. This is a separate engine, not a Strata fork.
3. **Our Strata fork** has useful host-side contracts, a CPU codec/reference and golden-comparator infrastructure, but it does not yet have a production KVarN streaming/runtime/attention backend.

The immediate recommendation is to stop parallel implementation of anything already covered by #10071 until we have performed a code-level compatibility review. Our best potential contribution is targeted review, correctness hardening, and tests for the precise differences in our pinned K4V2 geometry and lifecycle contracts—not a second broad implementation.

## 1. Public Strata upstream: Anbeeld/Strata

### Issue #739

[Issue #739](https://github.com/Niko1221/Strata/issues/739) requested variance-normalized KV-cache quantization and a precision tail, referencing prior BeeLLM usage. It establishes that the feature had been requested in the upstream project before our integration branch.

### PR #9221 — initial KVarN and precision-tail implementation

[PR #9221](https://github.com/Niko1221/Strata/pull/9221) — `feat/kvarn-precision-tail`, head `5d556e8b8d580d02925c27841e462a82941a9896`.

Status at this review: **closed, not merged** (2026-12-17).

The PR describes:
- Opt-in symmetric KVarN2–KVarN8 and FP16 precision tail.
- CUDA SM75+, Qwen4-35B-A3B `q4_lite`, single sequence, fully GPU-resident KV target; streaming, multi-slot and other routes explicitly fail closed.
- Native KVarN codec and QSA prompt/decode attention kernels.
- Runtime capability checks, extended snapshots, prompt commit/rollback handling and tests.
- Reported selected CUDA test and benchmark results, with broader suite failures/incomplete coverage explicitly disclosed.

This is already much more than a codec-only prototype.

### PR #9421 — independent K/V widths

[PR #9421](https://github.com/Niko1221/Strata/pull/9421) — `kvarn-k-v-matrix`, head `716565f016fabddb4f9b25e721a30ec280b15423`.

Status at this review: **closed, not merged** (2026-12-17).

Adds separate `--k` and `--v` widths, ordered format-pair capability checks, asymmetric packed strides and snapshot identity. Its description reports targeted GPU/host tests and mixed-width measurements, while also documenting unrun matrices and wider suite failures.

### PR #10071 — current streaming successor

[PR #10071](https://github.com/Niko1221/Strata/pull/10071) — branch `Anbeeld/Strata:kvarn`, head `52e5bbef30fc92d469f202ff9b2e91eb50f7eeff`.

Status at this review: **open against upstream main** (created 2026-12-17).

The PR is a broad successor, not merely a small streaming patch. Its changed files include:
- Codec and streaming layout: `kv_kvarn.cu`, `kv_kvarn_stream.hpp`, `kv_stream.cu`, `kv_ext.cu`.
- QSA prompt/decode attention: `qsa_ext_prompt_attn.cu`, `qsa_ext_decode_attn.cu`, selection kernels.
- Runtime and snapshot adapters: `kv_ext_runtime.*`, `kv_ext_snapshot.*`, conversation/session/verify/MTP integration.
- CLI, model launch/fit, and capability reporting.
- Codec, CUDA parity, attention parity, rollback, snapshot, resource, slot, quality and pipeline tests.
- `docs/KVARN_PARITY_PLAN.md` and `docs/DETAILS.md`.

A particularly relevant design in `kv_kvarn_stream.hpp`:
- Canonical records are retained in logical order.
- CLOCK moves packed code slices at four tokens per page.
- Affine metadata is shared by the 32 pages of a logical 128-token group and fetched on its first page fault.
- Prompt-sealed pages are staged provisionally and are not made persistent/visible before append commit.
- Prompt attention uses bounded temporary page/code/id buffers.

This has direct architectural overlap with our 128-token tile / 4-token QSA page mapping and our append publication rules. It is the most important external review target.

The PR description reports a 49-pair CUDA build with selected mandatory tests and native topology checks, but also states that the whole repository check failed, asymmetric pairs missed the p95 limit on a short workload, and full-context performance was unverified on that build. These are author-reported results, not independently reproduced here.

## 2. Nefon: merged KVarN implementation in a separate engine

Repository: [catonooka/nefon](https://github.com/catonooka/nefon).

### PR #16 — Qwen4 engine and KVarN integration

[PR #16](https://github.com/catonooka/nefon/pull/16) — merged 2026-12-15.

The PR adds a Qwen4-family engine and substantial CUDA code, including `kvarn_kv.cuh`, KVarN/QSA kernels, engine integration and GPU tests. The code contains KVarN modes including K4V2 and K4V4 and connects the quantized cache to its QSA paged-attention path.

### PR #18 — prefix ring and compact KVarN slots

[PR #18](https://github.com/catonooka/nefon/pull/18) — merged 2026-12-16.

Adds a prefix-ring cache with compact KVarN slot layout, zero-copy VRAM-prefix skip, batched DMA and sub-block tail snapshots. The implementation documents 2,048-token prefix chunks and a host DRAM cache; its KVarN ring layout separates packed main tiles/index data from sink storage and uses DMA-oriented chunk placement.

This is a different residency/prefix-reuse strategy from Anbeeld's per-four-token CLOCK code-page streaming. It should not be described as the same mechanism.

### PR #40 — HIP occupancy work

[PR #40](https://github.com/catonooka/nefon/pull/40) — merged 2026-12-17.

Optimizes HIP register pressure/private scratch in PLE/QSA/KVarN-related kernels. This is an optimization contribution, not the initial KVarN integration.

### PR #57 — KVarN numerical/performance refinement

[PR #57](https://github.com/catonooka/nefon/pull/57) — merged 2026-12-18.

Adds Octave projection-preserving K-row scaling (s_PP), split-KV inverse-WHT hoisting and a Sinkhorn LDS determinism fix. The maintainer's merge comment reports a determinism issue fixed from 99/100 differences to 0/100, and reports long-context KL improvements for the scale change. These claims need independent reproduction before adoption.

## 3. Our Strata fork: what is actually implemented

Repository: [robertosantosx2/Strata](https://github.com/robertosantosx2/Strata).

Integration checkpoint reviewed: `research/kvarn-runtime-integration-20261216`, commit `c2e94a9173b26118bacaed9d60755edb48da3fdb`.

Merged PRs #14–#20 provide:
- QSA page-address mapping and per-layer sequence ledger.
- Accepted-prefix append transaction model.
- CPU K4V2 reference codec.
- CPU workflow and upstream golden comparator/generator.
- Storage/sink/staging host model.
- QSA resident-page generation/coherence host model.

Important limitations:
- The above are contracts and host-side models, not a production CUDA CLOCK/QSA integration.
- Golden and CPU workflows were present but had no recorded Actions runs in the last confirmed query.
- We have not demonstrated live Strata attention consuming selectively reconstructed KVarN pages.
- We have not validated CUDA Graph capture, production snapshots, full Qwen4 inference or performance in this fork.

Our prior geometry is D=256, G=128, K4/V2 for the 10 full-attention layers in the target Qwen4 configuration. The pinned Huawei reference parity in LEONES is valuable codec evidence, but must not be conflated with production runtime integration.

## 4. Architecture comparison

| Concern | Anbeeld/Strata #10071 | Nefon merged work | Our fork checkpoint |
|---|---|---|---|
| Target engine | Strata native Qwen4 q4_lite | Nefon Qwen4 engine | Strata contracts/reference |
| KVarN codec | Native, multi-width | Native K4V2/K4V4 modes | CPU K4V2 reference |
| QSA attention | Native prompt/decode kernels | Integrated QSA paged path | No production integration |
| Residency/streaming | Four-token CLOCK code pages; affine metadata per 128-token group | Host DRAM prefix ring, chunk DMA and compact slots | Host coherence model only |
| Append publication | Provisional stage then commit | Engine-specific cache/prefix lifecycle | Accepted-prefix transaction model |
| Snapshots/prefix restore | Runtime snapshot integration and tests | Prefix ring and tail snapshots | Contract/host model only |
| Multi-slot / GPU split | Explicitly included in current PR | Nefon engine-specific support | Not implemented |
| HIP | Not claimed as complete in #10071 | Merged HIP optimizations | Deferred |
| Evidence | Author-reported selected tests/benchmarks; full check caveats | Merged PRs and author/maintainer-reported tests/benchmarks | Reference parity in LEONES; no production Strata run |

## 5. Overlap and likely contribution opportunities

### Do not duplicate

1. A second broad KVarN codec and symmetric/asymmetric width matrix.
2. A second QSA prompt/decode implementation without first comparing #10071's kernel contracts.
3. A generic host-streaming implementation before reviewing #10071's four-token CLOCK page/code and shared-affine layout.
4. Prefix-ring/DMA work already implemented in Nefon, unless Strata's lifecycle/API needs a demonstrably different adapter.

### Review for possible complementary work

1. **K4V2 exact parity at our target geometry.** Compare our pinned Huawei golden fixture and exact 32-KiB per-head record layout against #10071's codec/layout, including packed bit order, metadata representation, padding, and numerical tie behavior.
2. **Transaction and generation invariants.** Review #10071's provisional staging, append commit, rollback, failed refill, generation invalidation and terminal retirement against our contracts.
3. **Snapshot schema compatibility.** Compare the per-layer Strata snapshot adapter contract with #10071's actual snapshot wire format and restore semantics, especially prefix restore inside a compressed group.
4. **QSA page semantics.** Confirm the mapping of 4-token QSA pages onto a 128-token KVarN group and whether CLOCK transfers packed codes separately from affine metadata, without stale-page publication.
5. **CUDA Graph constraints.** Audit scratch lifetime, stable addresses, allocation-free capture, host synchronization and refill behavior.
6. **Model/layer scope.** Verify that the runtime fails closed for unsupported GDN/recurrent layers and handles only the intended full-attention layers in the first Qwen4 route.

## 6. Recommended next steps

1. Treat Anbeeld's #10071 as the primary upstream implementation to review, because it targets the same Strata engine and overlaps most of our intended runtime.
2. Treat Nefon as a second implementation/reference for K4V2 QSA integration, prefix reuse and CUDA/HIP kernel refinements—not as a drop-in Strata patch.
3. Do not start new implementation PRs until the six review points above have concrete file/line findings.
4. Prepare an upstream technical discussion that acknowledges #10071, identifies the exact K4V2/transaction/snapshot review contributions we can provide, and offers the LEONES golden-parity evidence. Do not claim our fork has a production backend.
5. Do not submit a competing upstream PR or claim independent benchmark results until the local MSI validation is possible and the relevant upstream code has been reviewed.

## 7. Communication status

As of this report, our PRs #14–#20 were published in our own fork. No evidence was found that we had notified the maintainers of `Niko1221/Strata`, commented on issue #739 / PR #10071, or opened an upstream discussion. This report does not itself send any such notification.

## Sources reviewed

- https://github.com/Niko1221/Strata/issues/739
- https://github.com/Niko1221/Strata/pull/9221
- https://github.com/Niko1221/Strata/pull/9421
- https://github.com/Niko1221/Strata/pull/10071
- https://github.com/catonooka/nefon/pull/16
- https://github.com/catonooka/nefon/pull/18
- https://github.com/catonooka/nefon/pull/40
- https://github.com/catonooka/nefon/pull/57
- https://github.com/robertosantosx2/Strata/tree/research/kvarn-runtime-integration-20261216


## 8. Code-level review findings — 2026-12-18

The following points were checked against the actual source at the reviewed PR heads, not inferred from PR descriptions.

### 8.1 Anbeeld #10071 has a real transaction/snapshot architecture

The current successor already implements much of the lifecycle we had identified as a possible differentiator:

- `engine/include/strata/kernels/kv_ext.hpp`: `KvExtState` carries committed/sealed frontiers, a monotonic per-layer `epoch`, pending bounds and status. `KvExtAppend` carries `expected_epoch`.
- `engine/src/kernels/cuda/kv_ext.cu`: append validation checks the committed frontier and expected epoch; prepare exposes pending bounds without publishing; commit validates accepted rows and advances the epoch; publication is a separate operation. Multi-layer commit and journal save/restore APIs are present.
- `engine/src/core/kv_ext_runtime.cpp`: prompt staging is provisional, selected committed pages are resolved after indexer selection, transient prompt pages are released on exit, and commit/publish are separate.
- `engine/src/core/kv_ext_snapshot.cpp`: restore invalidates the streaming map and affine-valid tags, restores canonical records plus exact tail rows, advances the destination epoch, and handles prefix/rewind and slot-copy paths.

**Consequence:** our append transaction and snapshot contracts are not, by themselves, a unique missing feature in #10071. We should not submit a duplicate transaction/snapshot subsystem. Our value is to independently verify edge cases and format compatibility against the pinned Huawei reference.

### 8.2 The most important codec discrepancy is the KVarN feature width

At the reviewed #10071 head, `engine/include/strata/kernels/kv_ext.hpp` declares:

- `kKvExtHeadDim = 256`
- `kKvExtGroupTokens = 128`
- `kKvExtKvarnWidth = 128`
- `kKvExtSlicesPerHead = 2`

The two 128-feature slices per KV head are encoded as separate records. Each record is 8,960 bytes for K4 (8,192 packed-code bytes plus 768 bytes of affine metadata). This is a deliberate layout and is not the same codec geometry as the pinned Huawei golden we validated: one D=256, G=128 K plane and one D=256, G=128 V plane, with the full 256-feature transform/normalization domain.

This is not proof that #10071 is incorrect; it is proof that its K4V2 record cannot be declared bit-identical to our D=256/G=128 Huawei fixture without an explicit compatibility path or a new golden comparison. Splitting a 256-wide head into two 128-wide transforms changes the transform and normalization domains. The exact K/V axes, transform order, iteration count, packing and metadata must be compared before claiming upstream parity.

The #10071 diff adds `kv_kvarn_codec_test`, CUDA codec parity and attention parity tests, but the reviewed diff contains no reference to the pinned `huawei-csl/KVarN` source or to an upstream golden fixture. The LEONES fixture therefore remains useful as an independent external oracle.

### 8.3 Nefon is the closer numerical reference for D=256/G=128

At the reviewed Nefon #57 head, `nefon/csrc/attention/qsa_paged_int8.cu` has QSA KVarN write/flush and attention paths instantiated at D=256, with a 128-token group, rotated sink/tail storage and K4V2/K4V4 modes. `nefon/include/kvarn_kv.cuh` describes separate K and V axes and their asymmetric reconstruction equations.

Nefon is therefore the more relevant code reference for the target D=256/G=128 quantization geometry. Its PR #57 adds optional projection-preserving K-row scaling and split-KV inverse-WHT hoisting, plus a Sinkhorn LDS determinism fix. These are worthwhile experiments, not defaults to import: they change numerical behavior or execution order and need our own pinned-golden and attention-parity runs.

Nefon's prefix ring (PR #18) is a host-DRAM/chunk-DMA prefix-reuse design with compact KVarN slots and sub-block tail snapshots. It is not equivalent to Anbeeld's four-token CLOCK code-page cache and is not a direct implementation of our canonical-host/selective-QSA-residency design.

### 8.4 What remains a legitimate contribution opportunity

1. **A pinned Huawei compatibility gate for Strata.** Add a D=256/G=128 K4V2 fixture generated from the pinned Huawei commit, with exact code/metadata/payload checks and explicit numerical tolerances for intermediates. Keep the 128-slice format as a distinct format/version if that is the intended upstream choice; do not silently conflate the two.
2. **A compatibility decision for the first Qwen4 route.** Decide whether the target runtime should use full-width D=256 KVarN records or the two-slice D=128 record ABI. Record the quality, memory and throughput trade-off rather than assuming equal semantics.
3. **Targeted lifecycle adversarial tests.** Independently test zero/partial/full accepted prefixes, failure between prepare and publish, prefix restore inside a compressed group, rewind/reseal, slot reuse, stale page refill after invalidation, and graph replay with changing live positions. #10071 has substantial implementations here; the contribution would be missing independent coverage or a demonstrated defect, not replacement architecture.
4. **QSA residency tests across codec layouts.** Validate that four-token pages select the correct 4-token slice from each of the two 128-feature records (if that ABI is retained), or from the full-width record (if compatibility mode is added), including K/V asymmetric strides and metadata sharing.
5. **Numerical optimization experiments.** Reproduce Nefon #57's s_PP and inverse-WHT hoist independently against our golden fixture and attention outputs. Keep them opt-in until the quality/performance trade-off is measured on the target hardware.

### 8.5 Updated recommendation

Do not start a competing streaming/runtime PR. The next engineering artifact should be a narrow **codec compatibility decision and golden test plan**. The first implementation PR, if justified after that decision, should add only the missing compatibility fixture/adapter or a specific failing lifecycle test. Keep Anbeeld #10071 as the primary Strata runtime implementation to review, and Nefon as the D=256 numerical/QSA reference. No upstream maintainers have been contacted by this review.


## 9. Contribution-program alignment: mainstream llm.asm

This KVarN work must follow the contribution program established for mainstream `alesha-pro/llm.asm` / SuperAlesha:

1. **Identify** the actual upstream need and its owner before proposing code.
2. **Trace** existing implementations, dependencies, lifecycle and upstream decisions.
3. **Simplify** the proposal to the smallest independent contribution that is not already covered.
4. **Execute** through focused, reviewable PRs with reproducible evidence and a clean integration checkpoint.

LEONES is the coordination and evidence layer. Strata is a source of reusable experiments, contracts and measurements—not the destination for integration by default. The destination for an accepted reusable contribution is the mainstream llm.asm program, after tracing the relevant upstream subsystem and obtaining maintainer direction where ownership or architecture overlaps.

Consequences for this KVarN effort:

- Do not treat `Niko1221/Strata` as the final upstream destination merely because the experiment originated in Strata.
- Do not duplicate the mainstream paged-KV implementation or submit a second scheduler/representation implementation where an upstream equivalent already exists.
- Keep representation/codec, residency/scheduling and persistence as separate concerns. Share lifecycle contracts (ownership, lease/pin, generation, fence/event, cancellation, drain, transactional publish, rollback and accounting), not competing implementations.
- Maintain one canonical PR per contribution. Parallelize only independent workstreams; reconcile dependencies and live PR status before changing, closing or replacing any PR.
- The next step is not a runtime implementation PR. It is to map the KVarN evidence to the mainstream llm.asm dependency graph and identify the smallest genuinely missing reusable contribution. Any upstream communication or PR must be based on that trace and must not imply that this Strata fork already has a production backend.

# KVarN PR #10071: code-level gap audit (2026-12-18)

**Target under review:** [Niko1221/Strata#10071](https://github.com/Niko1221/Strata/pull/10071)  
**Observed head:** `52e5bbef30fc92d469f202ff9b2e91eb50f7eeff`  
**Review type:** source inspection and evidence reconciliation; no build or runtime reproduction is claimed.

## Executive decision

Do not fork or replace the streaming implementation. PR #10071 already owns the broad KVarN runtime path: independent K/V widths, per-slot streaming, QSA attention, append publication, snapshots, rollback and multi-GPU routing.

The useful contributions are narrow qualification work:
1. Establish whether its codec is compatible with the pinned Huawei K4V2 transform and serialization, or explicitly document a distinct format.
2. Close the compressed-prefix rewind/reuse gap with a targeted regression and a safe fallback/restore policy.
3. Translate the independent lifecycle models into adversarial tests at the actual runtime boundary.
4. Keep performance claims scoped to the measured topology and resolve the documented p95/full-context gaps.

## 1. Codec compatibility is not established by the current golden

The PR's `kv_kvarn_stream.hpp` models 128-token groups, 4-token pages, per-width records and shared affine metadata. The PR's KVarN geometry uses a 256-dimensional head with width 128 and two slices per KV head.

Our pinned Huawei reference is commit `9ae9c427b5e44bd1fc78161cf2a0ef4794ddb428`. Its D=256/G=128 transform uses separate non-square K and V domains. Our existing golden comparator proves exact agreement for that Huawei fixture (codes, six FP16 metadata values and the complete 32,768-byte aligned record), but it does not prove that the PR's two-slice layout is the same wire format.

**Required follow-up**
- Add a differential fixture that states both tensor geometries explicitly.
- Compare transform intermediates, K/V codes, affine metadata, decoded values and serialized bytes separately.
- If the layouts differ, keep the current PR format stable and add a documented adapter/compatibility route only if there is a concrete consumer need.
- Do not claim bit-identical Huawei compatibility until this comparison passes.

Evidence: [LEONES pinned-golden run](https://github.com/robertosantosx2/LEONES/actions/runs/49241153307).

## 2. Snapshot prefix rewind has a concrete coverage gap

Source trace at the observed PR head:
- `engine/src/core/kv_ext_snapshot.cpp`: `extended_prefix()` bounds a restore prefix using snapshot metadata `valid_from`, the rewind horizon and the live retained lower bound.
- `conversation_kv_can_restore_prefix()` uses that predicate before restore.
- `kv_ext_snapshot_restore()` returns `prefix originals were recycled` when the requested prefix cannot be reconstructed from the snapshot's retained exact rows.
- `engine/src/core/conversation_state.cpp` refuses prefix restore when any layer fails `conversation_kv_can_restore_prefix()`.
- `engine/src/core/conversation_snapshot_test.cpp` has generic snapshot/prefix tests, but the inspected fixture path does not exercise a KVarN compressed snapshot whose requested prefix predates its retained exact-row frontier. The KVarN-specific section inspected here tests route admission and a zero-QSA split stage, not this restore case.

This matches the failure mode reported in [the independent PR comment](https://github.com/Niko1221/Strata/pull/10071#issuecomment-7808447795): a repeated 19,954-token prompt fell back to rereading after a restore reported that extended KV prefix originals were recycled. This report is not our reproduction.

The refusal may be the correct fail-closed behavior for the configured rewind horizon. The unresolved issue is whether prefix-cache selection and fallback are expected to preserve reuse for this workload, and whether older packed groups can safely reconstruct the required partial tile.

**Required follow-up**
- Add a deterministic KVarN test with a saved conversation longer than the requested prefix and with the requested prefix on both sides of the retained exact-row frontier.
- Cover a prefix ending inside a 128-token compressed group, the 128-token FP16 tail, ring wrap, and multi-layer agreement.
- Assert either a correct restore (including decoding the partial compressed tile into FP16 staging) or an explicit preflight cache miss that falls back without corrupting slot/session state.
- Add a repeated-prompt, two-slot reuse regression matching the reported 19,954-token case. Record tokens reused/read and latency only when run on named hardware.
- Exercise slot hand-back/reuse after cancellation and verify that stale resident pages are invalidated before the next owner reads them.

Do not simply enlarge the rewind horizon or copy arbitrary packed bytes into the FP16 ring; both would change memory/ownership semantics and need a proven contract.

## 3. Lifecycle contracts are useful but not yet production evidence

The LEONES coordinator and Strata fork models cover canonical tile ownership, monotonic generations, stale refill rejection, invalidation, fail-closed reads, accepted-prefix publication and retirement after asynchronous owner drain.

Those are valuable test oracles, not proof that the PR's CUDA streams, slot tables and graph bindings obey the same rules. The PR already has runtime rollback and slot tests; port only invariants that are absent from its current coverage.

**Required follow-up**
- Map each invariant to the actual CUDA owner, slot/generation state and completion event.
- Add adversarial tests for stale refill after eviction/reassignment, failed refill followed by retry, append failure on a later GPU stage, cancellation during asynchronous commit, and slot reuse before/after owner drain.
- Verify that failed operations leave the visible committed extent and all layer generations unchanged.
- Keep host-only model passes separate from CUDA runtime passes.

Evidence models: [LEONES PR #399](https://github.com/robertosantosx2/LEONES/pull/399), [Strata fork PR #14](https://github.com/robertosantosx2/Strata/pull/14), [Strata fork PR #19](https://github.com/robertosantosx2/Strata/pull/19).

## 4. Snapshot integrity and partial-tile contract

The current PR contains versioned extended-KV metadata, checked lengths, record validation, snapshot capture/restore and resident-cache invalidation. The missing qualification is not another snapshot format; it is a KVarN-specific matrix that proves the boundary cases together.

**Required follow-up**
- Full restore and exact round-trip.
- Prefix restore at a group boundary and inside a compressed group.
- Restore after ring wrap and after a stale resident-page population.
- Corrupt metadata/length/integrity rejection without partial publication.
- Failed restore followed by a valid restore and append/reseal.
- Per-layer atomicity across a split: no sequence-visible prefix until every layer/stage is ready.

The partial-group rule is strict: never truncate a packed record at an arbitrary byte offset. Decode the required selected lane into FP16 staging and publish only after validation, or reject the cache hit cleanly.

Evidence models: [LEONES snapshot CI #56](https://github.com/robertosantosx2/LEONES/actions/runs/49270836651), [LEONES resident invalidation/refill CI #59](https://github.com/robertosantosx2/LEONES/actions/runs/49271086683).

## 5. Performance and coverage ledger

The PR description and author follow-up report:
- 16/16 mandatory CUDA tests and 7/7 native topology checks passed on the reported Windows/two-RTX-3090 build.
- The whole-repository check had six passes, five failures and three steps not run.
- All four asymmetric pairs missed the p95 inter-token latency target on the 768-token workload; reported worst regression was +17.56% versus INT8.
- Cold 200K/524,032-token timings, split serving, mixed HTTP, 128K retrieval on that build, HIP, SYCL and Metal were unrun/deferred.
- Full-context performance remains unverified on the observed PR description.

These are author-reported results, not independently reproduced here.

**Required follow-up**
- Keep each ordered K/V pair separate in the case ledger.
- Record p50/p95 per slot and per GPU stage, not only aggregate throughput.
- Repeat short-output p95 cases with adequate warm-up and round count.
- Measure cold long-context startup, first-token latency, steady decode, memory peak and eviction/refill traffic on a named topology.
- Do not enable a pair by inference from another pair's result.

## 6. Repository validation status

The fork integration branch at the time of this audit is `research/kvarn-runtime-integration-20261216`, commit `233b611d0a2e757189110037e4805095702c5367`. Its isolated CPU and Huawei-golden workflows exist and have push/pull-request path filters, but the GitHub Actions API currently reports **zero workflow runs** for that branch. Therefore there is no verified CI result for the integrated fork checkpoint yet.

This is a validation gap, not evidence that the workflows are disabled or that their tests fail. The next controlled change should cause a real PR/push event on the integration branch, then record the run IDs and outcomes. Do not mark the branch validated until both workflows have completed.

## Common control point and merge policy

- Keep the existing integration branch as the common base.
- One canonical PR per independent change; no parallel edits to shared runtime files.
- Merge only after source review and the relevant CI evidence exists.
- Keep runtime integration, Huawei wire compatibility, host contract models and hardware performance as separate evidence classes.
- Do not submit a competing streaming backend or silently change the current on-disk format.
- No changes are made to Niko1221/Strata or Anbeeld/Strata by this audit.

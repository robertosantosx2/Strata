# KVarN runtime lifecycle: existing coverage and missing integration cases (2026-12-18)

## Scope

This is an independent source-level coverage audit of upstream [Niko1221/Strata PR #10071](https://github.com/Niko1221/Strata/pull/10071), inspected at head `52e5bbef30fc92d469f202ff9b2e91eb50f7eeff`.

It maps existing test coverage to the runtime risks relevant to multi-slot KVarN. It does not claim that tests were run locally or that the PR's reported CI results were independently reproduced.

## Existing coverage found

| Area | Existing source coverage | What it establishes |
|---|---|---|
| Policy and layout | `engine/tests/kv_ext_options_test.cpp::kvarn_policy_and_layout` | Validates compiled K/V pairs, layout sizing, tail/rewind defaults, and stage/prompt byte bounds. |
| Rewind source classification | `engine/tests/kv_ext_options_test.cpp::kvarn_rewind_sources` | Checks a seal-boundary case where an exact ring row becomes a sealed record source, and that stale sealed data is rejected before preparation. |
| Tree/speculative bounds | `engine/tests/kv_ext_options_test.cpp::tree_bounds` | Checks tree windows remain inside seal intervals across legal tail settings. |
| Snapshot round trips | `engine/src/core/conversation_snapshot_test.cpp` | Exercises A/B restore, prefix restore, growth/rewind incremental capture, stage images, and invalid-image refusal. |
| Rewind and indexer rollback | `engine/src/core/conversation_snapshot_test.cpp` | Contains checkpoint restore, zero-QSA staging, Loop pass-count handling, and one-row indexer cancellation/rollback cases. |
| CUDA codec/stream behavior | `engine/tests/kv_ext_cuda_parity.cu` | Covers ring wrapping, append/rewind, journal restore, indexer snapshots and parity paths. |
| CLI slot transcripts | `engine/tests/qwen4/kv/test_kv_slots.py` and `kv_slots.py` | Checks offline orchestration transcripts, slot admission, cancellation and reuse behavior in the probe harness. |

## Important gaps in the inspected test source

The following cases were not found in the inspected test files. This is a source-search result, not proof that no equivalent coverage exists elsewhere in every build configuration.

1. **Shared-prefix age-out across a real slot reuse.** Two identical long prompts, one request advances far beyond the rewind horizon, then a different slot owner restores at the original shared-prefix boundary.
2. **Prefix pinning versus rolling-ring retention.** The same scenario with the prefix explicitly retained/pinned versus left only in the rolling exact-row ring.
3. **Snapshot metadata assertions at the failure boundary.** A test that records snapshot `end`, `valid_from`, requested prefix end, per-layer retained lower bound and slot epoch, then verifies the intended reuse/fallback result.
4. **Cross-layer partial failure.** One layer accepts a restore/rewind while another rejects due to an older retained frontier; the test should prove no layer publishes a new visible extent.
5. **Slot reassignment after failed restore.** Verify that a failed restore leaves destination epoch, committed extent, indexer state, and resident-cache validity unchanged before the slot is assigned to another request.
6. **Forced eviction plus prefix reuse.** Combine CLOCK eviction, slot reuse and a shared prefix, rather than testing eviction and reuse as independent paths.
7. **Serving-level cache-hit assertion.** Assert the prompt cache reports the expected reused-token count; a successful low-level restore alone does not prove that the serving path selected the prefix.

## Recommended test layering

### Layer A — cheap deterministic host tests
- Boundary matrix for `kv_ext_retained_lower_bound(end, tail, rewind, group)`.
- `extended_prefix(metadata, upto)` cases: inside retained range, exactly at lower bound, one token before lower bound, prefix after snapshot end, and `valid_from` later than the requested prefix's live exact-row boundary.
- Verify malformed metadata and per-layer disagreement fail closed.

These tests protect arithmetic and policy, but cannot reproduce a slot-lifecycle failure.

### Layer B — CUDA snapshot/slot integration test
- Use the existing conversation snapshot and KVarN CUDA test infrastructure.
- Run the shared-prefix / long-suffix / slot-reassignment sequence.
- Check every owned QSA layer and exact K/V plus index state against a reference.
- Inject restore failure between layer transfers and prove transactional visibility.
- Force resident-page invalidation and refill after successful restore.

### Layer C — serving transcript
- Use the actual multi-slot serving route and cache lookup path.
- Submit the same 19,954-token prompt twice, with a suffix long enough to age the first slot's exact rows.
- Record reused/read token counts, restore result, slot identity, and time-to-first-token as diagnostic data.
- Treat latency as a measurement only after repeated runs on a named build and device; correctness assertions must not depend on timing.

## Acceptance criteria for a fix

A change is acceptable only if it demonstrates all of the following:

- The intended shared prefix is reusable after the documented slot lifecycle, or the serving layer makes a documented cache miss/replay decision.
- No recycled exact row is read as if it were still valid.
- All owned QSA layers agree on the prefix boundary before visibility is published.
- Epoch/generation checks reject stale async work after slot reassignment.
- Resident cache entries are invalidated before restored data is exposed.
- Failure leaves the previous committed state intact.
- The ordinary no-prefix-hit path remains correct.

## Status and non-goals

This is a test-coverage audit and proposed matrix only. No production code was changed, no CUDA build or runtime reproduction was performed, no benchmark was run, and no upstream test or PR was submitted.

The separate fork-side host contract tests remain useful for mapping, append publication and snapshot-prefix planning. They do not replace the runtime tests above.

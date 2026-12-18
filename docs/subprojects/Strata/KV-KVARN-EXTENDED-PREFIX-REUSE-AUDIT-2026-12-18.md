# KVarN extended-prefix reuse: runtime trace and regression plan (2026-12-18)

## Scope and evidence boundary

This note traces the reported prompt-reuse failure in upstream [Niko1221/Strata PR #10071](https://github.com/Niko1221/Strata/pull/10071), against head `52e5bbef30fc92d469f202ff9b2e91eb50f7eeff`.

A PR discussion report describes a two-chat workload with a shared 19,954-token prompt. The second request did not reuse the prompt and instead read all 19,954 tokens after slot 0 restore failed with:

```
conversation snapshot: extended KV prefix originals were recycled
```

This is a collaborator's reported reproduction, not an independently reproduced result in this repository. No claim is made here about measured latency, CUDA behavior, or a confirmed root cause.

## Code path traced

The current upstream implementation contains these relevant guards and transitions:

1. `engine/src/core/kv_ext_snapshot.cpp::extended_prefix()` computes the earliest exact row that can be supplied for a requested prefix. It combines the snapshot's `metadata.valid_from` with the retention bound for the requested end.
2. `kv_ext_snapshot_restore()` rejects a prefix when `extended_prefix()` fails, with the exact `prefix originals were recycled` diagnostic.
3. `rewind_extended_layer()` rejects checkpoints whose exact rows have fallen outside the retained range.
4. The slot-prefix copy path rejects the same condition with `slot prefix requires recycled rows or a fresh epoch`.
5. `KvRewindBounds::collect()` reads per-layer rewind metadata; the caller must check all owned QSA layers before attempting a rewind.

The shared bound is defined in `engine/include/strata/kernels/kv_ext.hpp::kv_ext_retained_lower_bound()`. For grouped KVarN it rounds the retained start down to a sealed group boundary after accounting for the rewind horizon and FP16 tail.

Relevant upstream source at the inspected head:
- [kv_ext_snapshot.cpp](https://github.com/Niko1221/Strata/blob/52e5bbef30fc92d469f202ff9b2e91eb50f7eeff/engine/src/core/kv_ext_snapshot.cpp)
- [kv_ext.hpp](https://github.com/Niko1221/Strata/blob/52e5bbef30fc92d469f202ff9b2e91eb50f7eeff/engine/include/strata/kernels/kv_ext.hpp)
- [conversation_snapshot_test.cpp](https://github.com/Niko1221/Strata/blob/52e5bbef30fc92d469f202ff9b2e91eb50f7eeff/engine/src/core/conversation_snapshot_test.cpp)

## What is established vs. unresolved

**Established by source inspection**
- The failure is an intentional fail-closed guard, not a generic CUDA error.
- Snapshot metadata carries a `valid_from` frontier; a restore cannot claim exact prefix rows older than that frontier.
- Restore, checkpoint rewind, and slot-prefix copy all enforce retained-row availability.
- The existing tests cover snapshot restore, prefix restore, rewind, and slot-related lifecycle paths, but the inspected tests do not establish the reported long-shared-prefix-after-long-suffix scenario.

**Not established**
- Whether the reported workload is caused by capture occurring after the shared prefix has already aged out of the exact-row ring.
- Whether the prefix should have been pinned/retained separately by the conversation cache before the slot was reused.
- Whether slot 0 restore uses a snapshot whose `valid_from` is later than the shared prefix boundary.
- Whether a dedicated prefix snapshot, exact-row pin, or replay fallback is the intended product behavior.
- Whether the same failure occurs on Linux or on another GPU topology.

## Regression test required before changing behavior

Add a runtime test in the existing CUDA snapshot/slot test harness, not a host-only arithmetic model:

1. Create two requests with a byte-identical shared prompt of 19,954 tokens.
2. Run the first request far enough beyond that prefix to advance beyond the configured rewind horizon and recycle exact ring rows.
3. Save/park the conversation and release/reassign the physical slot using the same lifecycle as the multi-slot serving path.
4. Restore the second request at the shared prompt boundary.
5. Assert whether the product contract requires exact prefix reuse. If yes, verify the restored K/V and index state against a reference snapshot and assert that the prompt is not reread.
6. Repeat with the prefix explicitly pinned (if supported), with a shorter suffix inside the rewind horizon, and with an unpinned prefix outside it.
7. Repeat across every owned QSA layer and at least one forced slot eviction/reuse cycle.
8. Verify that a failed restore leaves the destination slot's epoch, committed extent, indexer and resident-page validity unchanged.

Record the requested prefix end, snapshot `end`, snapshot `valid_from`, computed retained lower bound, slot generation/epoch, and per-layer result. These values should make the failing precondition explicit.

## Safe implementation direction

Do not increase the global rewind horizon or bypass `extended_prefix()` as a first response. Either change the ownership/lifetime of shared-prefix exact rows (for example, pin a prefix snapshot independently of the rolling slot ring), or document that only prefixes inside the retained horizon are reusable and ensure the serving layer falls back predictably.

Any fix must preserve:
- fail-closed behavior for genuinely recycled rows;
- per-layer agreement before publishing a restored prefix;
- epoch/generation fencing across slot reuse;
- invalidation of resident cache entries before restored data becomes visible;
- transactional failure semantics.

## Status

Audit only. No production code change, runtime reproduction, CUDA build, benchmark, or upstream PR was performed for this note. The host-only snapshot-prefix planner in this fork remains a contract model; it is not evidence that the upstream runtime scenario passes.

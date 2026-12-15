# Adaptive DMA source lifetime and CUDA fence contract

## Scope

Independent workstream for the asynchronous lifetime contract shared by file-backed sources, segmented GGUF copies, CUDA fetch submission, and source teardown. It complements (but does not implement) the GGUF range-registration work in PR #12.

## Existing contract to preserve

- `ExpertSource::note_async_read(blob, stream)` exists because a host source must not recycle a buffer while CUDA still reads it.
- `FileExpertSource::begin_pcie_layer` keeps a CUDA event and refuses to replace registrations while the event is not complete.
- The current event tracking looks up one blob pointer in the registered ranges. It does not yet describe a three-part GGUF transfer whose H2D copies read gate/up/down pointers while the assembled `blob()` buffer is not the registered mapping.
- Stable mapped virtual addresses alone do not prove that the pages remain registered for an in-flight DMA.

## Work packages

1. **Submission tracking**
   - Define exactly which CUDA stream(s) may read each registered host range.
   - Current single-stream implementation may use the existing one-pointer notification after all part copies have been enqueued; a dedicated multi-span API is needed only if a future path cannot establish that ordering.
   - Record a completion fence after the final part copy referencing the ranges has been enqueued on the transfer stream, not merely after planning or host enqueue.
   - Support multiple streams by joining their completion dependencies or using one explicitly ordered transfer stream.
2. **Layer rotation**
   - A new layer may replace the active registration set only after every fence for the old set completes.
   - If a fence is pending or query fails, retain the old registrations, decline pin admission for the new layer, and preserve the existing safe CPU/staging fallback.
   - CUDA errors must not be interpreted as successful completion.
- Event creation or recording failure after DMA submission creates an **unknown-fence** state. A successful stream synchronization may clear it; if that synchronization also fails, layer rotation and teardown must require a later successful device-wide synchronization. Never query or reuse a stale event as proof for work whose event record failed. If quiescence cannot be established at teardown, retain the mappings until process exit.
3. **Shutdown**
   - Stop new submissions before teardown.
   - Wait for all source-owned DMA fences before unregistering memory or unmapping files.
   - If CUDA cannot establish completion, prefer retaining the mapping/registration until process exit over a use-after-unmap.
4. **Failure handling**
   - Registration rollback must track every successful register/unregister independently.
   - Failed unregister remains tracked; do not clear bookkeeping just because a cleanup attempt was made.
   - Distinguish query errors, synchronization errors, unregister errors, and forced fallback in diagnostics.

## Current segmented-copy integration shape

The implementation work in [PR #12](https://github.com/robertosantosx2/Strata/pull/12) submits every expert's 1–3 parts on the verifier's single ordered `copy_` stream. It records the existing source event only after the complete segmented submission has been enqueued. One event therefore fences all part copies in that batch; the first part pointer is used only to associate the source's registered range with that stream event.

The broader multi-stream contract below remains relevant if future dispatch paths submit parts on multiple streams. Do not add a per-part event when all copies share one stream; that would add overhead without strengthening ordering. If a future path spans streams, it must join those streams or maintain one fence per stream before unregistering any source range.

## Required tests

- Event pending: no unregistration and no new registration set.
- Event complete: old set can be released and next set admitted.
- CUDA event query error: conservative retention and fallback.
- CUDA event creation failure followed by successful stream sync: fence state returns to idle.
- CUDA event creation/record failure followed by failed stream sync: unknown-fence state blocks layer rotation; a later successful device sync permits release.
- Event-record failure must never be treated as completion based on a previously recorded event.
- Segmented three-part copy: the fence covers all parts, including parts in different mappings.
- Two transfer streams: no release until both complete.
- Shutdown with outstanding transfer: wait then unmap.
- Shutdown fence failure: retain backing mapping until process exit.
- Partial registration and partial rollback: all remaining ranges remain tracked.

## Acceptance

- Tests must run with a fake fence/registration backend without a GPU for state-machine coverage.
- CUDA-gated integration tests verify stream/event ordering on a Linux CUDA runner.
- No code path may claim DMA completion based only on `cudaMemcpyAsync` returning.
- No MSI runtime work until the CUDA CI path passes and local disk headroom is sufficient.

## Non-goals

- No changes to expert layout or model artifacts.
- No inference-performance claims.
- No merge authorization is implied.

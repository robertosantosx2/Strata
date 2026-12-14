# Adaptive DMA source lifetime and CUDA fence contract

## Scope

Independent workstream for the asynchronous lifetime contract shared by file-backed sources, CUDA fetch submission, and source teardown. It complements (but does not implement) the GGUF range-registration work in PR #8.

## Existing contract to preserve

- `ExpertSource::note_async_read(blob, stream)` exists because a host source must not recycle a buffer while CUDA still reads it.
- `FileExpertSource::begin_pcie_layer` keeps a CUDA event and refuses to replace registrations while the event is not complete.
- The GGUF path exposes stable mapped role pointers, but stable virtual addresses alone do not prove the backing pages remain registered or resident for an in-flight DMA.

## Work packages

1. **Submission tracking**
   - Define exactly which CUDA stream(s) may read each registered host range.
   - Record a completion fence after the final submission that references the range, not merely after planning or host enqueue.
   - Support multiple streams by joining their completion dependencies or using a single explicitly ordered transfer stream.
2. **Layer rotation**
   - A new layer may replace the active registration set only after every fence for the old set completes.
   - If a fence is pending or query fails, retain the old registrations and use the safe non-direct fallback for the new layer.
   - CUDA errors must not be interpreted as successful completion.
3. **Shutdown**
   - Stop new submissions before teardown.
   - Wait for all source-owned DMA fences before unregistering memory or unmapping files.
   - If CUDA cannot establish completion, prefer retaining the mapping/registration until process exit over a use-after-unmap.
4. **Failure handling**
   - Registration rollback must track every successful register/unregister independently.
   - Failed unregister remains tracked; do not clear bookkeeping just because a cleanup attempt was made.
   - Distinguish query errors, synchronization errors, unregister errors, and forced fallback in diagnostics.

## Required tests

- Event pending: no unregistration and no new registration set.
- Event complete: old set can be released and next set admitted.
- CUDA event query error: conservative retention and fallback.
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

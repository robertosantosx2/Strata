# Adaptive GGUF mmap file pinning — implementation plan

## Status

Research/design checkpoint on `research/adaptive-gguf-mmap-file-pin-20261214`. This branch is intentionally separate from PR #9675 and does not change it.

The current PR9539 implementation in `FileExpertSource::begin_pcie_layer` only registers ranges from the contiguous `experts.bin` mapping. Its gate explicitly excludes the GGUF-role mapping path (`role_ptr_` is non-empty), and the current range calculation uses `mapped_blob()`, which is not the representation of a GGUF expert.

The GGUF-backed source already exposes each expert as three stable mapped spans (gate/up/down) through `FileExpertSource::spans()`; `blob_parts()` is the public source-level zero-copy interface. The work must preserve those original mappings and register their actual page-aligned ranges, not assemble a temporary blob and pin that copy.

## Required implementation

1. **Backing-aware range enumeration**
   - Keep the existing contiguous `experts.bin` path unchanged.
   - For GGUF roles, enumerate the three mapped spans for each selected (layer, expert).
   - Validate each span against its owning mapping, round to OS page boundaries, sort and coalesce overlaps *per address space*, and account the coalesced bytes against one aggregate budget.
   - Do not assume that gate/up/down share one shard or one mapping.

2. **Bounded registration**
   - Keep `STRATA_ADAPT_FILE_PIN=1` opt-in and `STRATA_ADAPT_FILE_PIN_MB` as the aggregate cap (default 512 MiB, hard cap 4096 MiB).
   - Never exceed the configured budget after page rounding and coalescing.
   - On any registration failure, roll back successfully registered ranges; retain and track any range that cannot be unregistered.

3. **DMA lifetime**
   - A layer transition may unregister the previous set only after the CUDA event recorded after all relevant DMA submissions has completed.
   - If the event is not complete, retain the previous registration and decline the new layer's pin admission.
   - Source shutdown must wait for outstanding DMA before unregistering or unmapping. If safe cleanup cannot be confirmed, retain mappings/registrations until process exit, matching the existing conservative policy.

4. **Route correctness**
   - Expose pinned status and device aliases only for the exact source ranges that were registered successfully.
   - Do not claim direct-to-slot DMA unless the planner actually admits the expert and submits the copy to a nonzero `dst2` destination.
   - Preserve staged/copy fallback when a role range is not registered, when the budget is exceeded, or when CUDA registration fails.

5. **Diagnostics**
   - Extend diagnostics to distinguish `experts.bin` and `gguf_roles`: layers, registered bytes, registered ranges, DMA blobs, unpins, registration failures, budget rejections, and fallback counts.
   - Keep existing aggregate counters backward-compatible.
   - Counters describe host registration/submission, not GPU completion or performance.

## Acceptance criteria

- CPU-only unit tests for page-boundary rounding, mapping-bound checks, duplicate/overlapping spans, multi-shard coalescing, aggregate-budget enforcement, overflow, and partial-registration rollback.
- CUDA-gated tests for registration lifecycle, event-not-ready layer transitions, event completion, shutdown fencing, and failure fallback.
- Build/CI proves the feature macro is actually compiled on the Linux CUDA target.
- Runtime validation must show nonzero GGUF-role pin bytes/layers and nonzero `adaptive_dst2_blobs_submitted` before claiming the direct-to-slot path was exercised; end-to-end output parity is required.
- No MSI run is planned until CI passes and the machine has adequate free disk/RAM headroom.

## Explicit non-goals

- No conversion or copying of the Qwen4 GGUF shards into an `experts.bin` pack.
- No changes to PR #9675.
- No claim that pinning alone proves DMA completion, improved throughput, or correctness.
- No merge without explicit authorization.

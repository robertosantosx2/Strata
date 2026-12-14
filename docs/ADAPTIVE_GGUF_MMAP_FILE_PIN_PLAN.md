# Adaptive GGUF mmap file pinning — implementation plan

## Status

Research/design checkpoint on `research/adaptive-gguf-mmap-file-pin-20261214`. This branch is intentionally separate from PR #9675 and does not change it.

The current PR9539 implementation in `FileExpertSource::begin_pcie_layer` only registers ranges from the contiguous `experts.bin` mapping. Its gate explicitly excludes the GGUF-role mapping path (`role_ptr_` is non-empty), and the current range calculation uses `mapped_blob()`, which is not the representation of a GGUF expert.

The GGUF-backed source already exposes each expert as three stable mapped spans (gate/up/down) through `FileExpertSource::spans()`; `blob_parts()` is the public source-level zero-copy interface. However, the current non-Q4S dispatch path still calls `blob()`, which assembles a contiguous temporary buffer. The existing `note_async_read(blob, stream)` also tracks one pointer, and only records a fence when that pointer falls inside a registered range. Pinning the GGUF mappings without changing this transfer/lifetime seam would therefore register pages that the actual H2D copy does not read.

## Required implementation

1. **Backing-aware range enumeration**
   - Keep the existing contiguous `experts.bin` path unchanged.
   - For GGUF roles, enumerate the three mapped spans for each selected (layer, expert).
   - Validate each span against its owning mapping, round to OS page boundaries, sort and coalesce overlaps per mapping/address space, and account the coalesced bytes against one aggregate budget.
   - Do not assume that gate/up/down share one shard or one mapping.

2. **Bounded registration**
   - Keep `STRATA_ADAPT_FILE_PIN=1` opt-in and `STRATA_ADAPT_FILE_PIN_MB` as the aggregate cap (default 512 MiB, hard cap 4096 MiB; both verified in the current helper).
   - Never exceed the configured budget after page rounding and coalescing.
   - On any registration failure, roll back successfully registered ranges; retain and track any range that cannot be unregistered.

3. **Segmented transfer integration**
   - Add an explicit source capability for a pinned expert represented by multiple mapped parts; do not make `pinned(layer, expert)` imply that `blob()` is a mapped pointer.
   - Extend the H2D/fetch submission path to copy the three role spans into the intended destination slot, or explicitly fall back to the existing contiguous staging path.
   - Preserve role order and byte offsets exactly; support roles located in separate shard mappings.
   - Direct-to-slot mode 0 uses the copy engine to write the selected VRAM `dst2` slot. Mode 2 instead requires a valid device alias. Do not require a device alias for mode 0.

4. **DMA lifetime**
   - Extend async-read tracking to cover every source span used by a segmented copy.
   - Record the completion event after all part copies that reference the registered pages have been enqueued on the transfer stream.
   - A layer transition may unregister the previous set only after the relevant CUDA event(s) have completed.
   - If a fence is not complete or errors, retain the previous registration and decline new pin admission.
   - Source shutdown must wait for outstanding DMA before unregistering or unmapping. If safe cleanup cannot be confirmed, retain mappings/registrations until process exit.

5. **Route correctness**
   - Expose per-expert pinned capability only when all required parts are registered and their source pointers match those parts.
   - For mode 0, verify that the segmented H2D submission targets a nonzero `dst2` VRAM slot after planner admission.
   - For mode 2, require a valid device alias and the corresponding layer eligibility.
   - Preserve staged/copy fallback when any role range is not registered, the budget is exceeded, or CUDA registration/transfer setup fails.

6. **Diagnostics**
   - Extend diagnostics to distinguish `experts.bin` and `gguf_roles`: layers, registered bytes, registered ranges, DMA blobs, unpins, registration failures, budget rejections, segmented submissions, and fallbacks.
   - Keep existing aggregate counters backward-compatible.
   - Counters describe host registration/submission, not GPU completion or performance.

## Acceptance criteria

- CPU-only unit tests for page-boundary rounding, mapping-bound checks, duplicate/overlapping spans, multi-shard coalescing, aggregate-budget enforcement, overflow, and partial-registration rollback.
- CUDA-gated tests for multi-part copy correctness, registration lifecycle, event-not-ready layer transitions, event completion, shutdown fencing, and failure fallback.
- Build/CI proves the feature macro is actually compiled on the Linux CUDA target.
- Runtime validation must show nonzero GGUF-role pin bytes/layers, nonzero segmented DMA submissions, nonzero direct-to-slot `adaptive_dst2_blobs_submitted`, and end-to-end output parity.
- No MSI run is planned until CI passes and the machine has adequate free disk/RAM headroom.

## Explicit non-goals

- No conversion or copying of the Qwen4 GGUF shards into an `experts.bin` pack.
- No changes to PR #9675.
- No claim that pinning alone proves DMA completion, improved throughput, or correctness.
- No merge without explicit authorization.

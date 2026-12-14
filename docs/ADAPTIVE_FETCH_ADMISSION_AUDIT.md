# Adaptive Fetch admission and direct-to-slot audit

## Purpose

Audit the full decision chain from routed misses to PCIe DMA and direct-to-slot submissions. This is separate from implementing GGUF mmap registration: a correctly pinned range is useless if the planner never admits it, and an admitted fetch is not proof of a direct-to-slot copy.

## Verified gates in the current source

- `ExpertDispatch::fetch_can(layer)` requires: positive `fetch_admit`, mutable residency state, nonempty usage data, a plan, PCIe mode 0 or 2, a non-null `dst2`, no peer/remote/foresight route, positive `pcie_num`, and a source. In mode 2 it additionally requires `src->pcie_layer(layer)`.
- The candidate picker excludes tail-skipped experts, experts already resident, and experts for which `src->pinned(layer, expert)` is false.
- Before the segmented implementation, the fetch candidate used `src->blob(layer, expert)`, which assembled a temporary buffer for GGUF. PR #12 changes the ordinary adaptive-fetch path to carry the 1–3 `blob_parts()` spans through `GpuPlanSink` and `Verifier::fetch_dma`; contiguous sources use a one-part descriptor.
- `GpuPlanSink::dst2` starts at zero (staging). The planner changes it to a victim VRAM slot only when the routed expert's usage clears the victim-plus-margin test; it then updates the residency table and increments `adaptive_fetch_admissions`.
- In PCIe mode 0, the planner also changes `ptr2` to that destination slot. In mode 2, the plan uses the source's device alias and layer eligibility instead.
- `adaptive_fetch_admissions`, `dma_blobs_submitted`, and `adaptive_dst2_blobs_submitted` are distinct counters and must not be conflated.

## Audit questions to resolve in code

1. What exact runtime configuration populates `fetch_admit`, `res_mut`, `usage`, `pcie_num`, and `dst2`?
2. Which condition chooses resident-RAM complement mode, and is the fallback logged distinctly?
3. Does `complement_ready()` disable GGUF pinning intentionally, or can an eligible mapped-role subset coexist with the complement?
4. Which source modes (`role_ptr_`, `direct_`, staged, override, unmapped) are eligible for contiguous or segmented pinning?
5. Does mode 2 require a device alias for every selected expert, while mode 0 only requires a valid host source and a transfer into `dst2`?
6. Which exact `use[e]` vs `use[v] + fetch_margin` cases admit a destination slot, and what happens when there is no eligible victim?
7. Are rejected admissions and their reasons observable without enabling broad debug logging?

## Required output

Produce a decision table for each planner gate with:
- predicate and owning function;
- source mode affected;
- whether it rejects all PCIe fetches or only a per-expert candidate;
- fallback path;
- counter/log evidence;
- corresponding unit or integration test.

## Additional mode-0 gate found during implementation

The ordinary planner also computes `pcie_ok` using `src->pcie_layer(layer)` unconditionally. The default `FileExpertSource::pcie_layer` is based on `device_alias(layer, 0)`, which is appropriate for mapped-device modes but incorrectly suppresses copy-engine mode 0 for file-backed sources that expose only pinned host pointers.

The implementation in [PR #12](https://github.com/robertosantosx2/Strata/pull/12) changes this gate to require `pcie_layer` only when `pcie_mode != 0`. Mode 0 still requires each selected expert to pass `pinned(layer, expert)`; it does not gain admission merely because the layer is eligible.

Required regression cases:
- mode 0 + pinned host source + no device alias: PCIe share remains eligible;
- mode 0 + unpinned expert: candidate rejected and CPU fallback preserved;
- mode 2 + no device alias/layer eligibility: fetch rejected;
- mode 2 + valid alias: existing device-mapped route remains unchanged.

## Correctness invariants

- No admission without a valid source pointer and the required source capability for the selected PCIe mode.
- For GGUF roles, `pinned()` must cover all three mapped spans; the segmented transfer must consume those same spans. The assembled `blob()` pointer is not proof that the mapped roles are pinned.
- No direct-to-slot claim unless the actual segmented/contiguous transfer targets a nonzero `dst2` destination.
- A zero admission count is not evidence of a registration bug until planner rejection reasons are separated.
- Resident complement, staged file source, and mapped GGUF roles must be reported as different source modes.
- Preserve CPU/GPU output parity through every fallback.

## Validation

- CPU unit tests for the pure admission predicate using synthetic source capabilities.
- CUDA integration test that proves at least one admitted mapped-role expert reaches the intended destination slot.
- Runtime report records source mode, admission rejection reason, DMA submission count, destination class, and output parity.
- No MSI run before CI and adequate local free disk.

## Relationship

- PR #12: GGUF mapped-role registration and segmented transfer integration.
- PR #9: per-span DMA fencing and teardown safety.
- This workstream: planner/admission semantics and evidence that registered pages are actually consumed.

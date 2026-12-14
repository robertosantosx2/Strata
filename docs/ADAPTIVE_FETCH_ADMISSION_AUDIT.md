# Adaptive Fetch admission and direct-to-slot audit

## Purpose

Audit the full decision chain from routed misses to PCIe DMA and direct-to-slot submissions. This is separate from implementing GGUF mmap registration: a correctly pinned range is useless if the planner never admits it, and an admitted fetch is not proof of a direct-to-slot copy.

## Known gates visible in the current source contract

- `ExpertSource::begin_pcie_layer` is called only when the adaptive PCIe planner is active.
- `ExpertSource::pinned(layer, expert)` is the per-expert host-registration predicate.
- `ExpertSource::device_alias(layer, expert)` is the device-visible alias used by the direct mapped-read route.
- `ExpertSource::pcie_layer(layer)` is a layer-level eligibility gate.
- `GpuPlanSink::dst2` represents destination VRAM slots for adaptive direct-to-slot mode; zero means staging.
- `adaptive_fetch_admissions`, `dma_blobs_submitted`, and `adaptive_dst2_blobs_submitted` are distinct counters and must not be conflated.

## Audit questions to resolve in code

1. What exact conditions make `fetch_admit` non-null for a layer?
2. Which condition chooses resident-RAM complement mode, and is the fallback logged distinctly?
3. Does `complement_ready()` disable GGUF pinning intentionally, or can an eligible mapped-role subset coexist with the complement?
4. Which source modes (`role_ptr_`, `direct_`, staged, override, unmapped) are eligible for pinning?
5. Does every expert with a true `pinned()` also have a valid `device_alias()` for the active device/context?
6. Under what conditions does the planner populate `dst2` rather than staging slot zero?
7. Are rejected admissions and their reasons observable without enabling broad debug logging?

## Required output

Produce a decision table for each planner gate with:
- predicate and owning function;
- source mode affected;
- whether it rejects all PCIe fetches or only a per-expert candidate;
- fallback path;
- counter/log evidence;
- corresponding unit or integration test.

## Correctness invariants

- No admission without a valid source pointer and the required pin/device alias.
- No direct-to-slot claim unless the actual submission uses a nonzero `dst2` target.
- A zero admission count is not evidence of a registration bug until planner rejection reasons are separated.
- Resident complement, staged file source, and mapped GGUF roles must be reported as different source modes.
- Preserve CPU/GPU output parity through every fallback.

## Validation

- CPU unit tests for the pure admission predicate using synthetic source capabilities.
- CUDA integration test that proves at least one admitted mapped-role expert reaches the intended destination slot.
- Runtime report records source mode, admission rejection reason, DMA submission count, and output parity.
- No MSI run before CI and adequate local free disk.

## Relationship

- PR #8: GGUF mapped-role range registration.
- Lifecycle workstream: fence and teardown guarantees.
- This workstream: planner/admission semantics and evidence that registered pages are actually consumed.

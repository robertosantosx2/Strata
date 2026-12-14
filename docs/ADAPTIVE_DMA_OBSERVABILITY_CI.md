# Adaptive DMA diagnostics and CI acceptance gates

## Purpose

Make it possible to distinguish build configuration, host registration, planner admission, DMA submission, and GPU completion. This workstream is intentionally independent of the GGUF range-registration implementation.

## Existing diagnostics

The PR9539 diagnostics currently expose aggregate counters:
- `adaptive_fetch_admissions`
- `dma_blobs_submitted`
- `adaptive_dst2_blobs_submitted`
- `adaptive_file_pin_layers`
- `adaptive_file_pin_bytes`
- `adaptive_file_pin_dma_blobs`
- `adaptive_file_unpins`

These are useful but do not identify the backing source or explain rejected admissions. Submission counters also do not prove completion.

## Proposed diagnostic dimensions

Keep existing counters stable and add source-specific counters for:
- `experts.bin` mappings;
- GGUF role mappings (gate/up/down, including distinct shard/mapping count);
- registered ranges and registered bytes;
- registration failures and budget rejections;
- planner admissions and rejections by reason;
- DMA blobs submitted, including destination class (staging vs direct-to-slot);
- completed fences, pending fences at layer rotation, and shutdown waits;
- successful unpins and failed unpins retained for safety.

All counters must be opt-in and cheap when diagnostics are disabled. Avoid high-cardinality per-expert logging in the decode hot path.

## Build configuration gate

The prior MSI CMakeCache did not show `STRATA_PR9539_CUDA_FILE_PIN`. That is not proof the option is absent; it means the observed build did not establish that the compile-time feature was enabled.

CI must:
1. Show the exact CMake option/definition that enables the Linux CUDA file-pin block.
2. Build the target with that feature enabled and fail if the expected macro is absent.
3. Verify that a non-CUDA build excludes CUDA registration symbols cleanly.
4. Preserve sm_86 coverage for the reference RTX 3050 target where runner capacity permits.

## CI test matrix

| Job | Purpose | Required evidence |
|---|---|---|
| CPU contract | Range arithmetic, budget, planner predicates | Unit test report |
| Linux CUDA compile | Feature macro and CUDA API linkage | Compile log/config summary |
| CUDA lifecycle | Register, event, unregister, shutdown | Test report |
| Runtime smoke | Mapped-role pin + admitted DMA | Nonzero source-specific counters |
| Parity | Compare deterministic output to fallback | Exact or documented tolerance |

## Interpretation rules

- Host registration is not DMA submission.
- DMA submission is not DMA completion.
- A nonzero direct-to-slot counter is necessary but not sufficient for end-to-end correctness.
- A successful inference exit code does not establish that the adaptive path ran.
- A zero counter must be accompanied by the planner rejection/fallback reason.

## MSI policy

MSI is reserved for final hardware validation after CI passes. Before that, use GitHub-hosted CI and static review. Do not copy or convert large model artifacts for these tests.

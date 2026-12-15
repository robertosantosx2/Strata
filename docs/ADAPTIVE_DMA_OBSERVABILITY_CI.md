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

The current PR branch now adds the explicit CMake option `STRATA_PR9539_CUDA_FILE_PIN` (default OFF) in `engine/CMakeLists.txt`. When enabled, configuration is rejected unless the target is Linux with NVIDIA CUDA enabled and both HIP backends disabled; the option then defines `STRATA_PR9539_CUDA_FILE_PIN=1` for the engine build. This resolves the prior ambiguity where the MSI CMakeCache did not establish that the guarded code was compiled.

CI now has a dedicated `adaptive-dma-cuda` job in `.github/workflows/backends.yml`. It configures CUDA 13.0 for sm_86 with the feature enabled, asserts the configure status and compile definition, and compiles `dma_batch_parity` without requiring a physical GPU. It also asserts that CPU-only, HIP, and SYCL configurations reject the feature. The existing CUDA backend matrix continues to validate the default-OFF release build.

Still required: a hardware-backed run of `dma_batch_parity` on a Linux CUDA runner; Windows and HIP gfx906 rejection are currently static/configuration review items rather than exercised jobs.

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

# KVarN codec geometry: pinned Huawei reference vs Strata PR #10071

Date: 2026-12-18

## Decision

**Do not claim bit-identical Huawei K4V2 compatibility for PR #10071.** The current evidence proves that our CPU reference matches the pinned Huawei D=256/G=128 fixture, but PR #10071 uses a different per-record geometry: it seals square 128x128 slices and uses two slices per 256-dimensional head. That is a format/transform distinction, not proof of a defect.

Keep the PR's current format stable. If interoperability with Huawei-produced records is required, add an explicit conversion/compatibility path with its own golden fixture. Do not silently reinterpret existing records.

## Pinned Huawei reference

Pinned source commit: `huawei-csl/KVarN@9ae9c427b5e44bd1fc78161cf2a0ef4794ddb428`.

The LEONES/Strata CPU golden fixture covers D=256, G=128, K4/V2:
- K transform/Sinkhorn domain: [D,G] = [256,128].
- V transform/Sinkhorn domain: [G,D] = [128,256].
- K4 packed payload: 16,384 bytes.
- V2 packed payload: 8,192 bytes.
- Raw combined record: 26,880 bytes.
- Aligned record: 32,768 bytes.
- Exact comparator checks K/V codes, six FP16 metadata arrays and all 32,768 bytes including padding.

The comparator explicitly transposes Huawei's rotated K [G,D] tensor to the K [D,G] store domain while V remains [G,D]. This is not a square [128,128] transform.

Evidence: [LEONES pinned Huawei golden run](https://github.com/robertosantosx2/LEONES/actions/runs/49241153307). The same comparator is in this fork at `engine/src/core/kvarn_k4v2_golden_compare.cpp`.

## PR #10071 observed geometry

Observed PR head: `52e5bbef30fc92d469f202ff9b2e91eb50f7eeff`.

Source trace:
- [`kv_kvarn.hpp`](https://github.com/Niko1221/Strata/blob/52e5bbef30fc92d469f202ff9b2e91eb50f7eeff/engine/include/strata/kernels/kv_kvarn.hpp#L8-L17) defines `KvarnRecord<Bits>` with a `codes` plane for `kKvExtGroupTokens * kKvExtKvarnWidth`, followed by `scale[width]`, `zp[width]`, and `other[group_tokens]`. It statically requires `kKvExtGroupTokens == kKvExtKvarnWidth`.
- [`kv_kvarn.cu`](https://github.com/Niko1221/Strata/blob/52e5bbef30fc92d469f202ff9b2e91eb50f7eeff/engine/src/kernels/cuda/kv_kvarn.cu#L404-L420) computes `slices = dim / width`, uses a 128-wide tile, and selects a slice per head. For head_dim 256 and width 128, this is two square 128x128 slices per head.
- [`kv_kvarn.cu`](https://github.com/Niko1221/Strata/blob/52e5bbef30fc92d469f202ff9b2e91eb50f7eeff/engine/src/kernels/cuda/kv_kvarn.cu#L314-L369) packs each square tile and stores the per-axis affine metadata.
- [`kv_kvarn_codec_test.cpp`](https://github.com/Niko1221/Strata/blob/52e5bbef30fc92d469f202ff9b2e91eb50f7eeff/engine/tests/kv_kvarn_codec_test.cpp#L20-L43) tests rectangular record-layout arithmetic in isolation, but the record ABI above remains square and the 256-dimensional seal path is split into two slices.

For K4, the PR record size is `2048*4 + 768 = 8,960` bytes per 128x128 slice. For V2 it is `2048*2 + 768 = 4,864` bytes per slice. Two slices per head therefore account for 17,920 K bytes plus 9,728 V bytes = 27,648 bytes per head/group before any outer allocation alignment. With two KV heads, that is four K records and four V records per group.

These byte totals describe the PR's record ABI, not a measured allocator footprint.

## Why these are not automatically interchangeable

Huawei's pinned reference balances K and V over rectangular domains [256,128] and [128,256]. PR #10071's current head splits a 256-wide head into two independently sealed 128x128 records. A square slice-wise transform is not automatically equivalent to a single rectangular transform, even if the total feature width is 256 and the logical group is 128 tokens.

The metadata organization and serialization also differ:
- Huawei fixture: one combined K4V2 record, 26,880 raw / 32,768 aligned bytes.
- PR #10071: separate K and V records per square slice, with 768 bytes of affine metadata per record.

A numerical similarity or similar nominal bit-width does not establish wire-format compatibility. The existing golden comparator cannot be used to claim parity for the PR's two-slice layout without a new adapter/fixture that reproduces that exact layout.

## Recommended compatibility gate

If the goal is Huawei interoperability, implement this as a separate, opt-in adapter and require:
1. A fixture generated from the pinned Huawei commit, preserving raw input, rotated tensors, balanced intermediates, affine metadata, quantized codes and serialized record.
2. A documented mapping from Huawei [256,128]/[128,256] domains into the PR's two [128,128] slices, or a proof that no mapping is lossless.
3. Independent comparisons for transform intermediates, K/V codes, dequantized tensors and record bytes. Do not require byte identity if the adapter intentionally changes serialization; require numerical and semantic parity with explicit tolerances.
4. Round-trip and attention-output checks on the target model before enabling the adapter in serving.
5. A versioned format identifier so snapshots cannot be decoded under the wrong geometry.

If Huawei compatibility is not a product requirement, document the PR's two-slice KVarN variant as its own format and keep the pinned Huawei golden as a separate reference implementation test.

## Scope of this report

This is a source-level geometry and ABI comparison. It does not claim that PR #10071 is incorrect, does not reproduce an attention-quality difference, and does not report any new CUDA build, runtime, or performance measurement.

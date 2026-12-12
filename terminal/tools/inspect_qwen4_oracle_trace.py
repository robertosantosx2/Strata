#!/usr/bin/env python3
"""Validate and summarize a Q4ORCL01 generic-Qwen4 Oracle trace (stdlib only)."""
from __future__ import annotations

import argparse
import collections
import json
import math
import struct
import sys
from pathlib import Path

MAGIC = b"Q4ORCL01"
ENDIAN_MARKER = 0x01020304


def read_exact(stream, size: int) -> bytes:
    data = stream.read(size)
    if len(data) != size:
        raise ValueError(f"truncated trace: expected {size} bytes, got {len(data)}")
    return data


def inspect(path: Path) -> dict:
    by_layer: collections.Counter[int] = collections.Counter()
    by_expert: collections.Counter[int] = collections.Counter()
    positions: set[int] = set()
    seen_layer_positions: set[tuple[int, int]] = set()
    records = invalid_layers = invalid_ids = nonfinite = 0
    monotonic_positions = True
    previous_position = -1

    with path.open("rb") as stream:
        if read_exact(stream, 8) != MAGIC:
            raise ValueError("not a Q4ORCL01 generic Qwen4 trace")
        raw = read_exact(stream, 24)
        little = struct.unpack("<6I", raw)
        if little[1] == ENDIAN_MARKER:
            endian, fields = "<", little
        else:
            big = struct.unpack(">6I", raw)
            if big[1] != ENDIAN_MARKER:
                raise ValueError("invalid endian marker")
            endian, fields = ">", big
        version, _marker, n_embd, n_experts, top_k, n_layers = fields
        if version != 1:
            raise ValueError(f"unsupported trace version: {version}")
        if not (0 < n_embd <= 1_000_000 and 0 < n_experts <= 1_000_000 and
                0 < top_k <= n_experts and 0 < n_layers <= 100_000):
            raise ValueError("implausible tensor/model geometry in header")

        record_header = struct.Struct(endian + "IQII")
        float_fmt = struct.Struct(endian + f"{n_embd}f")
        ids_fmt = struct.Struct(endian + f"{top_k}i")
        while True:
            raw_header = stream.read(record_header.size)
            if not raw_header:
                break
            if len(raw_header) != record_header.size:
                raise ValueError("truncated record header")
            layer, position, feature_count, route_count = record_header.unpack(raw_header)
            if feature_count != n_embd or route_count != top_k:
                raise ValueError(f"record {records}: shape differs from file header")
            features = float_fmt.unpack(read_exact(stream, float_fmt.size))
            ids = ids_fmt.unpack(read_exact(stream, ids_fmt.size))
            nonfinite += sum(not math.isfinite(value) for value in features)
            invalid_ids += sum(expert < 0 or expert >= n_experts for expert in ids)
            invalid_layers += int(layer >= n_layers)
            if layer < n_layers:
                by_layer[layer] += 1
            by_expert.update(expert for expert in ids if 0 <= expert < n_experts)
            if position < previous_position:
                monotonic_positions = False
            previous_position = position
            positions.add(position)
            key = (layer, position)
            if key in seen_layer_positions:
                raise ValueError(f"duplicate layer/position record: layer={layer}, position={position}")
            seen_layer_positions.add(key)
            records += 1

    valid = (records > 0 and invalid_layers == 0 and invalid_ids == 0 and
             nonfinite == 0 and monotonic_positions)
    return {
        "format": MAGIC.decode("ascii"),
        "version": version,
        "endianness": "little" if endian == "<" else "big",
        "n_embd": n_embd,
        "n_experts": n_experts,
        "top_k": top_k,
        "n_layers": n_layers,
        "records": records,
        "unique_positions": len(positions),
        "position_min": min(positions) if positions else None,
        "position_max": max(positions) if positions else None,
        "records_by_layer": dict(sorted(by_layer.items())),
        "most_common_experts": [
            {"expert": expert, "selections": count}
            for expert, count in by_expert.most_common(20)
        ],
        "invalid_layers": invalid_layers,
        "invalid_expert_ids": invalid_ids,
        "nonfinite_feature_values": nonfinite,
        "monotonic_positions": monotonic_positions,
        "valid": valid,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace", type=Path, help="path written by STRATA_QWEN4_ORACLE_TRACE")
    args = parser.parse_args()
    try:
        result = inspect(args.trace)
    except (OSError, ValueError, struct.error) as exc:
        print(f"trace validation failed: {exc}", file=sys.stderr)
        return 2
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0 if result["valid"] else 1


if __name__ == "__main__":
    raise SystemExit(main())

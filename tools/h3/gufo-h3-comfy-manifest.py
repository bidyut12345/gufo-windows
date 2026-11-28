#!/usr/bin/env python3
"""Generate a Gufo H3 source manifest for a ComfyUI single-file transformer checkpoint."""

from __future__ import annotations

import argparse
import hashlib
import json
import struct
import sys
from pathlib import Path

DTYPE_SIZES = {
    "BF16": 2,
    "F16": 2,
    "F32": 4,
    "I32": 4,
    "I8": 1,
    "F8_E4M3": 1,
    "U8": 1,
}


def sha256_file(path: Path, chunk_size: int = 8 << 20) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while chunk := stream.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def parse_safetensors_header(path: Path) -> tuple[int, dict[str, dict]]:
    file_size = path.stat().st_size
    if file_size < 8:
        raise ValueError(f"invalid safetensors file (too small): {path}")
    with path.open("rb") as stream:
        header_len = struct.unpack("<Q", stream.read(8))[0]
        if header_len == 0 or 8 + header_len > file_size:
            raise ValueError(f"invalid safetensors header length in {path}")
        raw_header = stream.read(header_len).decode("utf-8")
    header = json.loads(raw_header)
    if not isinstance(header, dict):
        raise ValueError(f"invalid safetensors JSON header in {path}")
    header.pop("__metadata__", None)
    payload_limit = file_size - (8 + header_len)
    intervals: list[tuple[int, int, str]] = []
    for name, info in header.items():
        dtype = info["dtype"]
        if dtype not in DTYPE_SIZES:
            raise ValueError(f"unsupported dtype {dtype!r} on tensor {name!r}")
        shape = info["shape"]
        elements = 1
        for dim in shape:
            if not isinstance(dim, int) or dim < 0:
                raise ValueError(f"invalid shape {shape!r} on tensor {name!r}")
            elements *= dim
        offsets = info["data_offsets"]
        if len(offsets) != 2:
            raise ValueError(f"invalid data_offsets on tensor {name!r}")
        begin, end = int(offsets[0]), int(offsets[1])
        expected_bytes = elements * DTYPE_SIZES[dtype]
        if begin < 0 or end <= begin or end - begin != expected_bytes or end > payload_limit:
            raise ValueError(
                f"invalid payload bounds on tensor {name!r}: "
                f"[{begin}, {end}) expected {expected_bytes} bytes, payload limit {payload_limit}"
            )
        intervals.append((begin, end, name))
    intervals.sort()
    for idx in range(1, len(intervals)):
        if intervals[idx][0] < intervals[idx - 1][1]:
            raise ValueError(
                f"overlapping safetensors payloads: {intervals[idx - 1][2]} and {intervals[idx][2]}"
            )
    return file_size, header


def build_comfy_manifest(
    base_manifest_path: Path,
    model_root: Path,
    transformer_file: str,
    variant: str | None,
) -> tuple[dict, Path]:
    base = json.loads(base_manifest_path.read_text("utf-8"))
    if variant is None:
        variant = "ref2va" if "ref2va" in str(base.get("model_kind", "")).lower() else "fl2va"
    variant_dir = "Ref2VA" if variant == "ref2va" else "FL2VA"

    transformer_dir_rel = f"{variant_dir}/transformer"
    transformer_rel = f"{transformer_dir_rel}/{transformer_file}"
    transformer_path = model_root / transformer_rel
    if not transformer_path.is_file():
        raise FileNotFoundError(f"transformer file not found: {transformer_path}")

    transformer_size, header = parse_safetensors_header(transformer_path)

    index_filename = f"{transformer_file}.index.json"
    index_rel = f"{transformer_dir_rel}/{index_filename}"
    index_path = model_root / index_rel
    total_tensor_bytes = sum(int(v["data_offsets"][1]) - int(v["data_offsets"][0]) for v in header.values())
    index_payload = {
        "metadata": {"total_size": total_tensor_bytes},
        "weight_map": {name: transformer_file for name in sorted(header)},
    }
    index_bytes = (json.dumps(index_payload, indent=2, sort_keys=True) + "\n").encode("utf-8")
    index_path.write_bytes(index_bytes)
    index_sha256 = hashlib.sha256(index_bytes).hexdigest()

    dtype_counts: dict[str, int] = {}
    new_transformer_tensors: list[dict] = []
    for name in sorted(header):
        info = header[name]
        dtype = info["dtype"]
        offsets = [int(info["data_offsets"][0]), int(info["data_offsets"][1])]
        byte_count = offsets[1] - offsets[0]
        dtype_counts[dtype] = dtype_counts.get(dtype, 0) + 1
        new_transformer_tensors.append(
            {
                "component": "transformer",
                "name": name,
                "dtype": dtype,
                "shape": list(info["shape"]),
                "shard": transformer_rel,
                "data_offsets": offsets,
                "byte_count": byte_count,
            }
        )

    old_transformer_paths: set[str] = set()
    for comp in base.get("components", []):
        if comp.get("name") == "transformer":
            old_transformer_paths.update(comp.get("shards", []))
            if comp.get("index"):
                old_transformer_paths.add(f"{comp['directory']}/{comp['index']}")

    new_files = [
        entry
        for entry in base.get("files", [])
        if entry.get("path") not in old_transformer_paths
        and not (
            entry.get("path", "").startswith(f"{transformer_dir_rel}/")
            and (
                entry.get("path", "").endswith(".safetensors")
                or entry.get("path", "").endswith(".index.json")
            )
        )
    ]
    new_files.extend(
        [
            {
                "path": transformer_rel,
                "size": transformer_size,
                "sha256": None,
                "upstream_blob": "comfyui-single-file",
                "runtime_required": True,
            },
            {
                "path": index_rel,
                "size": len(index_bytes),
                "sha256": index_sha256,
                "upstream_blob": "generated",
                "runtime_required": True,
            },
        ]
    )
    new_files.sort(key=lambda item: item["path"])

    new_components = []
    for comp in base.get("components", []):
        if comp.get("name") == "transformer":
            new_components.append(
                {
                    "name": "transformer",
                    "directory": transformer_dir_rel,
                    "index": index_filename,
                    "tensor_count": len(new_transformer_tensors),
                    "encoded_tensor_bytes": total_tensor_bytes,
                    "dtype_counts": dict(sorted(dtype_counts.items())),
                    "shards": [transformer_rel],
                }
            )
        else:
            new_components.append(comp)

    non_transformer_tensors = [
        t for t in base.get("tensors", []) if t.get("component") != "transformer"
    ]
    all_tensors = non_transformer_tensors + new_transformer_tensors
    all_tensors.sort(key=lambda t: (t["component"], t["name"]))

    manifest = dict(base)
    manifest["model_kind"] = (
        "minimax-h3-ref2va-int8" if variant == "ref2va" else "minimax-h3-fl2va-int8"
    )
    manifest["source_storage"] = "mixed BF16/F16/F32/I8 safetensors"
    manifest["components"] = new_components
    manifest["files"] = new_files
    manifest["file_count"] = len(new_files)
    manifest["total_file_bytes"] = sum(int(item["size"]) for item in new_files)
    manifest["tensors"] = all_tensors
    manifest["tensor_count"] = len(all_tensors)
    return manifest, index_path


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Build a Gufo MiniMax H3 manifest for a single-file ComfyUI transformer checkpoint"
    )
    parser.add_argument("--base-manifest", required=True, type=Path)
    parser.add_argument("--model-root", required=True, type=Path)
    parser.add_argument("--transformer-file", required=True)
    parser.add_argument("--variant", choices=("fl2va", "ref2va"), default=None)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()

    manifest, index_path = build_comfy_manifest(
        args.base_manifest.resolve(),
        args.model_root.resolve(),
        args.transformer_file,
        args.variant,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    payload = (json.dumps(manifest, indent=2, sort_keys=True) + "\n").encode("utf-8")
    args.output.write_bytes(payload)
    print(f"Wrote index: {index_path}")
    print(
        f"Wrote manifest: {args.output} "
        f"({manifest['model_kind']}, {manifest['tensor_count']} tensors, "
        f"{manifest['total_file_bytes']} bytes)"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())

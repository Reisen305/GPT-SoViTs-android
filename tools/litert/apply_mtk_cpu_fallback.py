#!/usr/bin/env python3
"""Apply MediaTek CPU-fallback marker to selected VITS TFLite tensors.

The MediaTek compiler plugin keeps an op on CPU when any of its input tensor
names contains ``PReLU_prelu;5``. VITS exports do not contain that name
naturally, so we append the marker to tensor names matching a stable substring
(default: ``Encoder_encoder2``) after LiteRT export.

Usage:
    python apply_mtk_cpu_fallback.py INPUT.tflite OUTPUT.tflite
    python apply_mtk_cpu_fallback.py INPUT.tflite --inplace
"""

import argparse
from pathlib import Path

import flatbuffers
from tensorflow.lite.python import schema_py_generated as schema

DEFAULT_PATTERN = "Encoder_encoder2"
MARKER = "PReLU_prelu;5"


def apply_fallback(src: Path, dst: Path, pattern: str = DEFAULT_PATTERN) -> int:
    data = src.read_bytes()
    model = schema.Model.GetRootAsModel(data, 0)
    obj = schema.ModelT.InitFromObj(model)
    matched = 0
    marked = 0
    for subgraph in obj.subgraphs:
        for tensor in subgraph.tensors:
            name = tensor.name
            if isinstance(name, bytes):
                name = name.decode("utf-8", errors="replace")
            if pattern not in name:
                continue
            matched += 1
            if MARKER not in name:
                tensor.name = (name + ";" + MARKER).encode("utf-8")
                marked += 1
    if matched == 0:
        raise RuntimeError(f"no tensors matched {pattern!r} in {src}")
    if marked == 0:
        return 0
    builder = flatbuffers.Builder(len(data) + 256 * marked)
    builder.Finish(obj.Pack(builder), b"TFL3")
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_bytes(builder.Output())
    return marked


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path, nargs="?")
    parser.add_argument("--inplace", action="store_true")
    parser.add_argument("--pattern", default=DEFAULT_PATTERN)
    args = parser.parse_args()

    if args.inplace:
        dst = args.input
    elif args.output is not None:
        dst = args.output
    else:
        parser.error("provide OUTPUT or --inplace")

    marked = apply_fallback(args.input, dst, args.pattern)
    print(f"MTK CPU fallback: {args.input} -> {dst}, marked {marked} tensors")


if __name__ == "__main__":
    main()

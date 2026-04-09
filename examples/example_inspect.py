#!/usr/bin/env python3
"""Inspect an ONNX model: inputs, outputs, dynamic dims, and op summary.

Usage:
    python example_inspect.py model.onnx
    python example_inspect.py model.onnx --check-ops
"""
import argparse
import sys
from collections import Counter
from pathlib import Path

import onnx


def inspect_model(model_path: Path, *, check_ops: bool = False) -> None:
    model = onnx.load(model_path.as_posix())

    print(f"Model: {model_path.name}")
    print(f"IR version: {model.ir_version}")
    print(f"Opset: {', '.join(f'{o.domain or 'ai.onnx'}:{o.version}' for o in model.opset_import)}")
    print(f"Nodes: {len(model.graph.node)}")
    print(f"Initializers: {len(model.graph.initializer)}")
    print()

    # --- Inputs ---
    dynamic_dims: list[tuple[str, str]] = []
    print("=== Inputs ===")
    for inp in model.graph.input:
        tensor_type = inp.type.tensor_type
        dtype = onnx.TensorProto.DataType.Name(tensor_type.elem_type)
        dims = []
        for d in tensor_type.shape.dim:
            if d.HasField("dim_value"):
                dims.append(str(d.dim_value))
            else:
                name = d.dim_param or "?"
                dims.append(name)
                dynamic_dims.append((inp.name, name))
        print(f"  {inp.name}: [{', '.join(dims)}]  ({dtype})")

    # --- Outputs ---
    print("\n=== Outputs ===")
    for out in model.graph.output:
        tensor_type = out.type.tensor_type
        dtype = onnx.TensorProto.DataType.Name(tensor_type.elem_type)
        dims = []
        for d in tensor_type.shape.dim:
            if d.HasField("dim_value"):
                dims.append(str(d.dim_value))
            else:
                dims.append(d.dim_param or "?")
        print(f"  {out.name}: [{', '.join(dims)}]  ({dtype})")

    # --- Dynamic dimensions ---
    if dynamic_dims:
        unique = sorted(set(name for _, name in dynamic_dims))
        print(f"\n=== Dynamic Dimensions ({len(unique)} unique) ===")
        print("  These must be frozen to static values before AFE import.")
        for dim_name in unique:
            inputs_using = [inp for inp, d in dynamic_dims if d == dim_name]
            print(f"  '{dim_name}' -- used in: {', '.join(inputs_using)}")
    else:
        print("\n  All dimensions are static. Ready for AFE import.")

    # --- Op type summary ---
    if check_ops:
        op_counts = Counter(n.op_type for n in model.graph.node)
        print(f"\n=== Op Types ({len(op_counts)} unique) ===")
        for op, count in op_counts.most_common():
            print(f"  {op}: {count}")

        # Flag potentially problematic ops for AFE
        afe_risky = {"ScatterND", "OneHot", "NonZero", "Loop", "If",
                     "Scan", "Where", "GatherND", "SequenceConstruct"}
        found_risky = {op for op in op_counts if op in afe_risky}
        if found_risky:
            print(f"\n=== Potentially AFE-Unsupported Ops ===")
            for op in sorted(found_risky):
                nodes = [n.name for n in model.graph.node if n.op_type == op]
                print(f"  {op} ({len(nodes)}x): {', '.join(nodes[:5])}")
                if len(nodes) > 5:
                    print(f"    ... and {len(nodes) - 5} more")


def main() -> int:
    parser = argparse.ArgumentParser(description="Inspect an ONNX model.")
    parser.add_argument("model", type=Path, help="Path to ONNX model file")
    parser.add_argument("--check-ops", action="store_true",
                        help="Show full op-type breakdown and flag risky ops")
    args = parser.parse_args()

    if not args.model.exists():
        print(f"File not found: {args.model}", file=sys.stderr)
        return 1

    inspect_model(args.model, check_ops=args.check_ops)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

#!/usr/bin/env python3
"""Freeze dynamic dimensions in an ONNX model and simplify with onnxsim.

Adapt DIM_REPLACEMENTS and DEFAULT_INPUT/DEFAULT_OUTPUT for your model.

Usage:
    python example_make_static.py
    python example_make_static.py --input model.onnx --output model.static.sim.onnx
    python example_make_static.py --dims batch_size=1 seq_len=128
"""
import argparse
import shutil
import subprocess
import sys
from pathlib import Path

import onnx


# ============================================================
# EDIT THESE for your model
# ============================================================
DEFAULT_INPUT = "your_model.onnx"
DEFAULT_OUTPUT = "your_model.static.sim.onnx"

# Map symbolic dimension names to their fixed integer values.
# Run example_inspect.py first to find which dims are dynamic.
DIM_REPLACEMENTS = {
    # "batch_size": 1,
    # "sequence_length": 128,
    # "num_labels": 1,
    # "num_points": 2,
}
# ============================================================


def freeze_symbolic_dims(
    model: onnx.ModelProto,
    replacements: dict[str, int],
) -> list[str]:
    """Replace symbolic dims with static values. Returns list of dims frozen."""
    frozen = []
    value_infos = (
        list(model.graph.input)
        + list(model.graph.output)
        + list(model.graph.value_info)
    )
    for vi in value_infos:
        tensor_type = vi.type.tensor_type
        if not tensor_type.HasField("shape"):
            continue
        for dim in tensor_type.shape.dim:
            key = dim.dim_param
            if key in replacements:
                dim.ClearField("dim_param")
                dim.dim_value = replacements[key]
                if key not in frozen:
                    frozen.append(key)
    return frozen


def describe_shapes(model_path: Path) -> str:
    """Print input/output shapes of the model at the given path."""
    model = onnx.load(model_path.as_posix())
    lines = []
    for section, values in [("Inputs", model.graph.input), ("Outputs", model.graph.output)]:
        lines.append(f"{section}:")
        for v in values:
            dims = []
            for d in v.type.tensor_type.shape.dim:
                if d.HasField("dim_value"):
                    dims.append(str(d.dim_value))
                else:
                    dims.append(d.dim_param or "?")
            lines.append(f"  {v.name}: [{', '.join(dims)}]")
    return "\n".join(lines)


def run_onnxsim(input_path: Path, output_path: Path) -> None:
    """Run onnxsim to simplify the model (constant folding, dead code, etc.)."""
    onnxsim_bin = shutil.which("onnxsim")
    if not onnxsim_bin:
        raise RuntimeError(
            "onnxsim not found in PATH. Install with: pip install onnxsim"
        )
    subprocess.run(
        [onnxsim_bin, input_path.as_posix(), output_path.as_posix()],
        check=True,
    )


def parse_dim_overrides(raw: list[str] | None) -> dict[str, int]:
    """Parse 'name=value' pairs from --dims flag."""
    result = {}
    if not raw:
        return result
    for item in raw:
        if "=" not in item:
            raise ValueError(f"Invalid dim format '{item}', expected 'name=value'")
        name, val = item.split("=", 1)
        result[name.strip()] = int(val.strip())
    return result


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Freeze dynamic dims in an ONNX model, then simplify with onnxsim."
    )
    parser.add_argument(
        "--input", type=Path, default=Path(DEFAULT_INPUT),
        help=f"Input ONNX path (default: {DEFAULT_INPUT})",
    )
    parser.add_argument(
        "--output", type=Path, default=Path(DEFAULT_OUTPUT),
        help=f"Output ONNX path (default: {DEFAULT_OUTPUT})",
    )
    parser.add_argument(
        "--dims", nargs="*", metavar="NAME=VALUE",
        help="Override DIM_REPLACEMENTS from CLI, e.g. --dims batch_size=1 seq_len=128",
    )
    parser.add_argument(
        "--keep-intermediate", action="store_true",
        help="Keep the pre-simplification static ONNX file",
    )
    args = parser.parse_args()

    input_path = args.input.resolve()
    output_path = args.output.resolve()
    intermediate_path = output_path.with_suffix(".pre_sim.onnx")

    if not input_path.exists():
        print(f"Input model not found: {input_path}", file=sys.stderr)
        return 1

    # Merge hardcoded replacements with CLI overrides
    replacements = dict(DIM_REPLACEMENTS)
    replacements.update(parse_dim_overrides(args.dims))

    if not replacements:
        print("Warning: no dimension replacements specified.", file=sys.stderr)
        print("  Edit DIM_REPLACEMENTS in this script or use --dims name=value", file=sys.stderr)

    # Load and freeze
    model = onnx.load(input_path.as_posix())
    frozen = freeze_symbolic_dims(model, replacements)
    if frozen:
        print(f"Froze dims: {', '.join(f'{k}={replacements[k]}' for k in frozen)}")
    else:
        print("No symbolic dims matched the replacements.")

    onnx.save(model, intermediate_path.as_posix())

    # Simplify
    try:
        print("Running onnxsim...")
        run_onnxsim(intermediate_path, output_path)
    except Exception:
        if intermediate_path.exists() and not args.keep_intermediate:
            intermediate_path.unlink()
        raise

    if intermediate_path.exists() and not args.keep_intermediate:
        intermediate_path.unlink()

    print(f"\nWrote: {output_path}")
    print(describe_shapes(output_path))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

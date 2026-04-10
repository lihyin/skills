#!/usr/bin/env python3
import argparse
import shutil
import subprocess
import sys
from pathlib import Path

import onnx


DEFAULT_INPUT = "sam2_hiera_tiny.decoder.onnx"
DEFAULT_OUTPUT = "sam2_hiera_tiny.decoder.static.sim.onnx"
DIM_REPLACEMENTS = {
    "num_labels": 1,
    "num_points": 2,
}


def freeze_symbolic_dims(model: onnx.ModelProto) -> None:
    value_infos = list(model.graph.input) + list(model.graph.output) + list(model.graph.value_info)
    for value_info in value_infos:
        tensor_type = value_info.type.tensor_type
        if not tensor_type.HasField("shape"):
            continue
        for dim in tensor_type.shape.dim:
            key = dim.dim_param
            if key in DIM_REPLACEMENTS:
                dim.ClearField("dim_param")
                dim.dim_value = DIM_REPLACEMENTS[key]


def describe_shapes(model_path: Path) -> str:
    model = onnx.load(model_path.as_posix())
    lines = []
    for section_name, values in (("inputs", model.graph.input), ("outputs", model.graph.output)):
        lines.append(f"{section_name}:")
        for value in values:
            dims = []
            for dim in value.type.tensor_type.shape.dim:
                if dim.HasField("dim_value"):
                    dims.append(str(dim.dim_value))
                else:
                    dims.append(dim.dim_param or "?")
            lines.append(f"  {value.name}: {dims}")
    return "\n".join(lines)


def run_onnxsim(input_path: Path, output_path: Path) -> None:
    onnxsim_bin = shutil.which("onnxsim")
    if not onnxsim_bin:
        raise RuntimeError(
            "onnxsim was not found in PATH. Install it with `pip install onnxsim` "
            "or make the `onnxsim` CLI available."
        )

    subprocess.run(
        [onnxsim_bin, input_path.as_posix(), output_path.as_posix()],
        check=True,
    )


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Freeze num_labels=1 and num_points=2 in the SAM2 decoder ONNX, then simplify it."
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=Path(DEFAULT_INPUT),
        help=f"Input decoder ONNX path. Default: {DEFAULT_INPUT}",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path(DEFAULT_OUTPUT),
        help=f"Final simplified ONNX path. Default: {DEFAULT_OUTPUT}",
    )
    parser.add_argument(
        "--keep-intermediate",
        action="store_true",
        help="Keep the non-simplified static ONNX next to the final output.",
    )
    args = parser.parse_args()

    input_path = args.input.resolve()
    output_path = args.output.resolve()
    intermediate_path = output_path.with_suffix(".static.onnx")

    if not input_path.exists():
        print(f"Input model not found: {input_path}", file=sys.stderr)
        return 1

    model = onnx.load(input_path.as_posix())
    freeze_symbolic_dims(model)
    onnx.save(model, intermediate_path.as_posix())

    try:
        run_onnxsim(intermediate_path, output_path)
    except Exception:
        if intermediate_path.exists() and not args.keep_intermediate:
            intermediate_path.unlink()
        raise

    if intermediate_path.exists() and not args.keep_intermediate:
        intermediate_path.unlink()

    print(f"Wrote simplified static model to: {output_path}")
    print(describe_shapes(output_path))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

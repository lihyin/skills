#!/usr/bin/env python3
import argparse
from pathlib import Path

import numpy as np
import onnxruntime as ort


def parse_shape_arg(values: list[str]) -> dict[str, tuple[int, ...]]:
    shape_map: dict[str, tuple[int, ...]] = {}
    for value in values:
        name, dims_str = value.split("=", 1)
        dims = tuple(int(dim) for dim in dims_str.split(",") if dim)
        shape_map[name] = dims
    return shape_map


def ort_dtype_to_numpy(ort_type: str):
    mapping = {
        "tensor(float)": np.float32,
        "tensor(float16)": np.float16,
        "tensor(double)": np.float64,
        "tensor(int64)": np.int64,
        "tensor(int32)": np.int32,
        "tensor(int16)": np.int16,
        "tensor(int8)": np.int8,
        "tensor(uint64)": np.uint64,
        "tensor(uint32)": np.uint32,
        "tensor(uint16)": np.uint16,
        "tensor(uint8)": np.uint8,
        "tensor(bool)": np.bool_,
    }
    if ort_type not in mapping:
        raise ValueError(f"Unsupported ONNX Runtime input type: {ort_type}")
    return mapping[ort_type]


def resolve_shape(input_meta, explicit_shapes: dict[str, tuple[int, ...]]) -> tuple[int, ...]:
    if input_meta.name in explicit_shapes:
        return explicit_shapes[input_meta.name]

    resolved = []
    for dim in input_meta.shape:
        if isinstance(dim, int):
            resolved.append(dim)
        elif dim is None or isinstance(dim, str):
            raise ValueError(
                f"Input {input_meta.name} has dynamic shape {input_meta.shape}. "
                f"Pass --shape {input_meta.name}=... to fix it."
            )
        else:
            resolved.append(int(dim))
    return tuple(resolved)


def make_input(shape: tuple[int, ...], dtype) -> np.ndarray:
    if dtype == np.bool_:
        return np.zeros(shape, dtype=dtype)
    if np.issubdtype(dtype, np.integer):
        return np.zeros(shape, dtype=dtype)
    return np.random.default_rng(0).standard_normal(shape).astype(dtype)


def build_shared_inputs(
    original_session: ort.InferenceSession,
    generated_session: ort.InferenceSession,
    explicit_shapes: dict[str, tuple[int, ...]],
) -> dict[str, np.ndarray]:
    generated_inputs = {item.name: item for item in generated_session.get_inputs()}
    shared_inputs: dict[str, np.ndarray] = {}

    for original_input in original_session.get_inputs():
        generated_input = generated_inputs.get(original_input.name)
        if generated_input is None:
            raise ValueError(f"Generated model is missing input {original_input.name}")

        original_shape = resolve_shape(original_input, explicit_shapes)
        generated_shape = resolve_shape(generated_input, explicit_shapes)
        if original_shape != generated_shape:
            raise ValueError(
                f"Shape mismatch for input {original_input.name}: "
                f"{original_shape} vs {generated_shape}"
            )

        original_dtype = ort_dtype_to_numpy(original_input.type)
        generated_dtype = ort_dtype_to_numpy(generated_input.type)
        if original_dtype != generated_dtype:
            raise ValueError(
                f"Dtype mismatch for input {original_input.name}: "
                f"{original_input.type} vs {generated_input.type}"
            )

        shared_inputs[original_input.name] = make_input(original_shape, original_dtype)

    return shared_inputs


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Run the original and generated ONNX models with identical inputs and print the sum of absolute differences for each output."
    )
    parser.add_argument("--original", type=Path, required=True, help="Path to the original ONNX model")
    parser.add_argument("--generated", type=Path, required=True, help="Path to the generated ONNX model")
    parser.add_argument(
        "--shape",
        action="append",
        default=[],
        help="Explicit input shape override in the form name=1,2,3",
    )
    args = parser.parse_args()

    explicit_shapes = parse_shape_arg(args.shape)

    original_session = ort.InferenceSession(args.original.as_posix(), providers=["CPUExecutionProvider"])
    generated_session = ort.InferenceSession(args.generated.as_posix(), providers=["CPUExecutionProvider"])

    inputs = build_shared_inputs(original_session, generated_session, explicit_shapes)

    original_outputs = {
        output.name: value
        for output, value in zip(
            original_session.get_outputs(),
            original_session.run(None, inputs),
            strict=True,
        )
    }
    generated_outputs = {
        output.name: value
        for output, value in zip(
            generated_session.get_outputs(),
            generated_session.run(None, inputs),
            strict=True,
        )
    }

    for output_name, original_value in original_outputs.items():
        if output_name not in generated_outputs:
            raise ValueError(f"Generated model is missing output {output_name}")

        generated_value = generated_outputs[output_name]
        if original_value.shape != generated_value.shape:
            raise ValueError(
                f"Output shape mismatch for {output_name}: "
                f"{original_value.shape} vs {generated_value.shape}"
            )

        diff = np.abs(original_value.astype(np.float64) - generated_value.astype(np.float64))
        print(f"{output_name}: sum_abs_diff={diff.sum():.10f}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())

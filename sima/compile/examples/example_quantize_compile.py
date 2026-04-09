#!/usr/bin/env python3
"""Template for quantizing and compiling an ONNX model for SiMa Gen2 MLA.

Adapt input_shapes, input_types, and calibration_data for your model.
Must be run with the AFE Python environment.

Usage:
    /path/to/afe_env/bin/python example_quantize_compile.py
    /path/to/afe_env/bin/python example_quantize_compile.py \
        --model_path model.static.sim.onnx \
        --output_dir model_a16w8 \
        --quantize a_bf16_w_int8
"""
import argparse
import logging
import os
from pathlib import Path

import numpy as np

from afe.load.importers.general_importer import ImporterParams, onnx_source
from afe.ir.defines import InputName
from afe.apis.loaded_net import load_model
from afe.ir.tensor_type import ScalarType
from afe.apis.error_handling_variables import enable_verbose_error_messages
from afe.apis.defines import (
    bfloat16_scheme,
    gen2_target,
    default_quantization,
    quantization_scheme,
)

enable_verbose_error_messages()


# ============================================================
# EDIT THESE for your model
# ============================================================

# Input tensor shapes -- must match the static ONNX model exactly (NCHW).
# Run example_inspect.py to get these.
INPUT_SHAPES = {
    # "input_name": (batch, channels, height, width),
    # "image": (1, 3, 224, 224),
    # "mask": (1, 1, 256, 256),
    # "labels": (1, 5),
}

# Input tensor data types -- typically all float32.
INPUT_TYPES = {
    # "input_name": ScalarType.float32,
    # "image": ScalarType.float32,
    # "mask": ScalarType.float32,
    # "labels": ScalarType.float32,
}


def make_calibration_data() -> list[dict]:
    """Create calibration data for quantization.

    IMPORTANT: Spatial tensors use NHWC layout, not NCHW.
      ONNX shape (1, C, H, W) -> calibration shape (1, H, W, C)

    For production accuracy, replace np.random with real representative data.
    """
    sample = {
        # InputName("image"): np.random.rand(1, 224, 224, 3).astype(np.float32),
        # InputName("mask"): np.zeros((1, 256, 256, 1), dtype=np.float32),
        # InputName("labels"): np.array([[1.0, 0.0, 2.0, 3.0, -1.0]], dtype=np.float32),
    }
    return [sample]


# ============================================================
# END OF EDIT SECTION
# ============================================================


def build_quantization_config(scheme: str):
    """Build a quantization config from a scheme name."""
    if scheme == "a_bf16_w_int8":
        return (
            default_quantization
            .with_activation_quantization(bfloat16_scheme())
            .with_weight_quantization(
                quantization_scheme(asymmetric=False, per_channel=False, bits=8)
            )
        )
    elif scheme == "a_bf16_w_bf16":
        return (
            default_quantization
            .with_activation_quantization(bfloat16_scheme())
            .with_weight_quantization(bfloat16_scheme())
        )
    else:
        raise ValueError(
            f"Unsupported scheme: {scheme}. "
            f"Choose from: a_bf16_w_int8, a_bf16_w_bf16"
        )


def main() -> None:
    script_dir = Path(__file__).resolve().parent

    parser = argparse.ArgumentParser(
        description="Quantize and compile an ONNX model for SiMa Gen2 MLA."
    )
    parser.add_argument(
        "--model_path", type=str,
        default=str(script_dir / "your_model.static.sim.onnx"),
        help="Path to input ONNX model",
    )
    parser.add_argument(
        "--output_dir", type=str,
        default=str(script_dir / "your_model_a16w8"),
        help="Directory to save compiled output",
    )
    parser.add_argument(
        "--quantize", type=str, default="a_bf16_w_int8",
        choices=["a_bf16_w_int8", "a_bf16_w_bf16"],
        help="Quantization scheme (default: a_bf16_w_int8)",
    )
    args = parser.parse_args()

    # Validate that the user has filled in the template
    if not INPUT_SHAPES:
        raise RuntimeError(
            "INPUT_SHAPES is empty. Edit this script and fill in your model's "
            "input names and shapes. Run example_inspect.py to get them."
        )

    # Step 1: Import ONNX into AFE
    print(f"Importing: {args.model_path}")
    importer_params: ImporterParams = onnx_source(
        model_path=args.model_path,
        shape_dict=INPUT_SHAPES,
        dtype_dict=INPUT_TYPES,
    )

    # Step 2: Load model targeting Gen2
    print("Loading model for Gen2 target...")
    loaded_net = load_model(importer_params, target=gen2_target)

    # Step 3: Calibration data
    calibration_data = make_calibration_data()
    if not calibration_data or not calibration_data[0]:
        raise RuntimeError(
            "Calibration data is empty. Edit make_calibration_data() in this script."
        )

    # Step 4: Quantize
    model_name = os.path.splitext(os.path.basename(args.model_path))[0]
    quant_configs = build_quantization_config(args.quantize)

    print(f"Quantizing with scheme: {args.quantize}")
    model_sdk_net = loaded_net.quantize(
        calibration_data,
        quantization_config=quant_configs,
        model_name=model_name,
        arm_only=False,
        log_level=logging.INFO,
        any_shape_on_mla=True,
        automatic_layout_conversion=True,
    )

    # Step 5: Save
    sdk_dir = os.path.join(args.output_dir, "sdk")
    print(f"Saving quantized model to: {sdk_dir}")
    model_sdk_net.save(model_name=model_name, output_directory=sdk_dir)

    # Step 6: Compile
    print(f"Compiling to: {args.output_dir}")
    model_sdk_net.compile(
        output_path=args.output_dir,
        retained_temporary_directory_name=args.output_dir,
        batch_size=1,
        log_level=logging.DEBUG,
    )

    print("Done.")


if __name__ == "__main__":
    main()

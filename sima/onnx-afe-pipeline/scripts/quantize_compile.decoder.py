# imports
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


# Enable detailed error reporting in AFE API
enable_verbose_error_messages()


def main() -> None:
    """
    End-to-end workflow:
    1. Define model input shapes and data types
    2. Import ONNX model with AFE importer
    3. Load model into runtime
    4. Prepare calibration data
    5. Quantize model with default config
    6. Save quantized model
    7. Compile model for target
    """
    script_dir = Path(__file__).resolve().parent

    # Parse CLI arguments for model path and output directory
    parser = argparse.ArgumentParser(description="Quantize and compile ONNX model.")
    parser.add_argument(
        "--model_path",
        type=str,
        default=str(script_dir / "sam2_hiera_tiny.decoder.static.sim.onnx"),
        help="Path to input ONNX model",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default=str(script_dir / "sam2_hiera_tiny.decoder.static.sim_a16w8"),
        help="Directory to save outputs",
    )
    parser.add_argument(
        "--quantize", type=str, default="a_bf16_w_int8", help="Quantization scheme"
    )
    args = parser.parse_args()

    # Step 1: Define input tensor shapes and data types
    input_shapes = {
        "image_embed": (1, 256, 64, 64),
        "high_res_feats_0": (1, 32, 256, 256),
        "high_res_feats_1": (1, 64, 128, 128),
        "point_coords": (1, 2, 2),
        "point_labels": (1, 2),
        "mask_input": (1, 1, 256, 256),
        "has_mask_input": (1,),
    }
    input_types = {
        "image_embed": ScalarType.float32,
        "high_res_feats_0": ScalarType.float32,
        "high_res_feats_1": ScalarType.float32,
        "point_coords": ScalarType.float32,
        "point_labels": ScalarType.float32,
        "mask_input": ScalarType.float32,
        "has_mask_input": ScalarType.float32,
    }

    # Step 2: Import ONNX model into AFE intermediate representation
    importer_params: ImporterParams = onnx_source(
        model_path=args.model_path,
        shape_dict=input_shapes,
        dtype_dict=input_types,
    )

    # Step 3: Load model targeting Gen2 hardware backend
    loaded_net = load_model(importer_params, target=gen2_target)

    # Step 4: Generate calibration dataset
    calibration_sample = {
        InputName("image_embed"): np.random.rand(1, 64, 64, 256).astype(np.float32),
        InputName("high_res_feats_0"): np.random.rand(1, 256, 256, 32).astype(np.float32),
        InputName("high_res_feats_1"): np.random.rand(1, 128, 128, 64).astype(np.float32),
        InputName("point_coords"): np.random.rand(1, 2, 2).astype(np.float32),
        InputName("point_labels"): np.array([[2.0, 3.0]], dtype=np.float32),
        InputName("mask_input"): np.zeros((1, 256, 256, 1), dtype=np.float32),
        InputName("has_mask_input"): np.zeros((1,), dtype=np.float32),
    }
    calibration_data = [calibration_sample]

    # Extract model name from path
    model_name = os.path.splitext(os.path.basename(args.model_path))[0]

    # Step 5: Quantize the model using default quantization scheme
    if args.quantize == "a_bf16_w_bf16":
        quant_configs = default_quantization \
            .with_activation_quantization(bfloat16_scheme()) \
            .with_weight_quantization(bfloat16_scheme())
    elif args.quantize == "a_bf16_w_int8":
        quant_configs = default_quantization \
            .with_activation_quantization(bfloat16_scheme()) \
            .with_weight_quantization(
                quantization_scheme(asymmetric=False, per_channel=False, bits=8))
    else:
        raise ValueError(f"Unsupported quantization scheme: {args.quantize}")

    model_sdk_net = loaded_net.quantize(
        calibration_data,
        quantization_config=quant_configs,
        model_name=model_name,
        arm_only=False,
        log_level=logging.INFO,
        any_shape_on_mla=True,
        automatic_layout_conversion=True,
    )

    # Step 6: Save quantized model artifacts
    model_sdk_net.save(
        model_name=model_name, output_directory=os.path.join(args.output_dir, "sdk")
    )

    # Step 7: Compile quantized model for execution
    model_sdk_net.compile(
        output_path=args.output_dir,
        retained_temporary_directory_name=args.output_dir,
        batch_size=1,
        log_level=logging.DEBUG,
    )


if __name__ == "__main__":
    # Run workflow
    main()

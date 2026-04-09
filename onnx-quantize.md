---
name: onnx-quantize
description: "Quantize and compile an ONNX model for SiMa Gen2 MLA using the AFE toolchain. Use after the model is static and AFE-compatible."
---

# Quantize & Compile for SiMa Gen2 MLA

You are quantizing an ONNX model and compiling it for SiMa's Gen2 MLA accelerator using the AFE toolchain.

## Input

The user provides:
- Path to a static, simplified (and optionally rewritten) `.onnx` file
- (Optional) Quantization scheme preference (`a_bf16_w_int8` or `a_bf16_w_bf16`)
- (Optional) Output directory name

## Prerequisites

This step **must** be run with the AFE Python environment:
```
/home/lihang.ying/davinci_users/sima_src/afe_env3.12/bin/python
```

## Process

### 1. For SAM2 Decoder (existing script)

```bash
/home/lihang.ying/davinci_users/sima_src/afe_env3.12/bin/python quantize_compile.decoder.py \
    --model_path <model>.static.sim.onnx \
    --output_dir <model>_a16w8 \
    --quantize a_bf16_w_int8
```

### 2. For a New Model

Create a new quantize script by copying `quantize_compile.decoder.py` and modifying these sections:

**a) Input shapes (NCHW format, matching the ONNX model):**
```python
input_shapes = {
    "input_name": (batch, channels, height, width),
    # ... one entry per model input
}
input_types = {
    "input_name": ScalarType.float32,
    # ... matching entries
}
```

Get the exact input names and shapes by inspecting the model (use `/onnx-inspect`).

**b) Calibration data (NHWC layout for spatial tensors):**
```python
from afe.ir.defines import InputName
import numpy as np

calibration_sample = {
    # IMPORTANT: spatial tensors use NHWC, not NCHW
    # ONNX shape (1,C,H,W) -> calibration shape (1,H,W,C)
    InputName("input_name"): np.random.rand(1, H, W, C).astype(np.float32),
    # Non-spatial tensors keep their shape
    InputName("scalar_input"): np.zeros((1,), dtype=np.float32),
}
calibration_data = [calibration_sample]
```

**c) Quantization config:**
```python
from afe.apis.defines import default_quantization, bfloat16_scheme, quantization_scheme

# Option 1: a_bf16_w_int8 (default, best for inference speed)
quant_configs = default_quantization \
    .with_activation_quantization(bfloat16_scheme()) \
    .with_weight_quantization(quantization_scheme(asymmetric=False, per_channel=False, bits=8))

# Option 2: a_bf16_w_bf16 (higher accuracy, lower throughput)
quant_configs = default_quantization \
    .with_activation_quantization(bfloat16_scheme()) \
    .with_weight_quantization(bfloat16_scheme())
```

**d) Run the full quantize + compile:**
```python
from afe.load.importers.general_importer import onnx_source
from afe.apis.loaded_net import load_model
from afe.apis.defines import gen2_target

importer_params = onnx_source(model_path=path, shape_dict=input_shapes, dtype_dict=input_types)
loaded_net = load_model(importer_params, target=gen2_target)

model_sdk_net = loaded_net.quantize(
    calibration_data,
    quantization_config=quant_configs,
    model_name=model_name,
    arm_only=False,
    any_shape_on_mla=True,
    automatic_layout_conversion=True,
)

model_sdk_net.save(model_name=model_name, output_directory=f"{output_dir}/sdk")
model_sdk_net.compile(output_path=output_dir, batch_size=1)
```

### 3. Running in Background (for long jobs)

Edit `run_decoder_quant_pipeline.py` to point at the correct scripts, then:

```bash
bash run_decoder_quant_bg.sh
tail -f decoder_quantize_compile.bg.log
```

## Output

- `<model>_a16w8/` -- compiled model directory
- `<model>_a16w8/sdk/` -- quantized model artifacts

## Quantization Schemes

| Scheme | Activations | Weights | Use Case |
|--------|-------------|---------|----------|
| `a_bf16_w_int8` | bfloat16 | int8 symmetric | Default; best speed/accuracy tradeoff |
| `a_bf16_w_bf16` | bfloat16 | bfloat16 | Higher accuracy when int8 degrades quality |

## Important Notes

- Replace random calibration data with real representative data for production accuracy
- The `automatic_layout_conversion=True` flag handles NCHW->NHWC conversion internally
- This step can take a long time (minutes to hours) depending on model size
- If AFE import fails here, you may need to go back to `/onnx-rewrite`

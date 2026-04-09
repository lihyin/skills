---
name: onnx-pipeline
description: "Run the full ONNX-to-SiMa pipeline: download, inspect, make static, rewrite for AFE, quantize & compile. Use when given an ONNX model URL or file path."
---

# Full ONNX-to-SiMa Pipeline

You are running the full pipeline to onboard a new ONNX model for SiMa Gen2 MLA hardware. Follow each step in order, stopping to report results and ask for guidance when needed.

## Inputs

The user will provide one of:
- A URL to an ONNX model (e.g., HuggingFace link)
- A local path to an existing `.onnx` file
- A model name to download

## Step 0: Download (if URL provided)

```bash
wget "<URL>" -O <model_name>.onnx
```

Or use `huggingface_hub`:
```python
from huggingface_hub import hf_hub_download
hf_hub_download(repo_id='<org>/<repo>', filename='<file>.onnx', local_dir='.')
```

## Step 1: Inspect the Model

Run this Python snippet to understand inputs, outputs, and dynamic dimensions:

```python
import onnx
model = onnx.load("<model>.onnx")
for section, values in [("Inputs", model.graph.input), ("Outputs", model.graph.output)]:
    print(f"=== {section} ===")
    for v in values:
        dims = []
        for d in v.type.tensor_type.shape.dim:
            dims.append(str(d.dim_value) if d.HasField("dim_value") else d.dim_param or "?")
        print(f"  {v.name}: [{', '.join(dims)}]")
```

Report the results to the user. Identify any **symbolic (dynamic) dimension names** that need to be frozen.

## Step 2: Freeze Dynamic Dimensions & Simplify

If the model has dynamic dimensions, freeze them to static values.

**Option A** -- Use the existing `make_decoder_static.py` script (edit `DIM_REPLACEMENTS` dict if needed):
```bash
python make_decoder_static.py --input <model>.onnx --output <model>.static.sim.onnx
```

**Option B** -- Use `onnxsim` directly:
```bash
onnxsim <model>.onnx <model>.static.sim.onnx --overwrite-input-shape "input_name:dim1,dim2,..."
```

If the model already has all-static shapes, just run `onnxsim` to simplify:
```bash
onnxsim <model>.onnx <model>.static.sim.onnx
```

Re-inspect after this step to confirm no symbolic dims remain.

## Step 3: Rewrite ONNX Graph for AFE (if needed)

First, **try Step 4 directly**. If AFE import fails, identify which ops/patterns are unsupported.

For the SAM2 decoder, use the existing script:
```bash
python rewrite_decoder_for_afe.py --input <model>.static.sim.onnx --output <model>.static.sim.onnx
```

For a new model, write targeted rewrites using the `onnx` Python API. Common fixes:
- Replace `ScatterND` with simpler ops (e.g., `Div`)
- Insert `Reshape` nodes to fix implicit broadcast (1-D to N-D)
- Replace `OneHot`/`Gather` with arithmetic indicator functions

See `rewrite_decoder_for_afe.py` for reference patterns:
- `insert_reshape_before_input()` -- fixes broadcast shape mismatches
- `replace_scatternd_coordinate_normalization()` -- replaces ScatterND subgraphs
- `replace_prompt_label_logic()` -- replaces OneHot/Gather with Pow/Clip/Mul/Add

Always validate after rewriting:
```python
onnx.checker.check_model(model)
```

## Step 4: Quantize & Compile

Create or adapt a quantize script based on `quantize_compile.decoder.py`. Key things to set:

1. **input_shapes** -- must match the static ONNX model inputs exactly (NCHW format)
2. **input_types** -- typically all `ScalarType.float32`
3. **calibration_data** -- use **NHWC layout** for spatial tensors; use real data for production
4. **quantize scheme** -- default is `a_bf16_w_int8`

Run with the AFE Python environment:
```bash
/home/lihang.ying/davinci_users/sima_src/afe_env3.12/bin/python quantize_compile.<component>.py \
    --model_path <model>.static.sim.onnx \
    --output_dir <model>_a16w8
```

For long jobs, use the background runner:
```bash
bash run_decoder_quant_bg.sh
tail -f decoder_quantize_compile.bg.log
```

## File Naming Convention

```
<model_name>.onnx                    # Original
<model_name>.static.sim.onnx        # After freeze + simplify
<model_name>.static.sim_a16w8/      # Compiled output
```

## Important Notes

- Always report intermediate results to the user between steps
- Ask the user before making decisions about dimension values, quantization schemes, etc.
- Calibration data should ideally be real representative data, not random
- The AFE environment is at `/home/lihang.ying/davinci_users/sima_src/afe_env3.12/bin/python`

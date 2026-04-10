---
name: onnx-afe-pipeline
description: Use when bringing a new ONNX model onto the SiMa Gen2 AFE/MLA toolchain, especially when you need to download an ONNX URL, make it static, simplify it, quantize and compile it, inspect Unsupported nodes, rewrite ONNX subgraphs, and iterate until the compile succeeds.
---

# ONNX AFE Pipeline

Use this skill when a model needs to go from raw ONNX to a compiled SiMa Gen2 MLA artifact.

## What this skill does

Follow this loop:

1. Download the ONNX or use a local ONNX file.
2. Inspect inputs, outputs, and symbolic dimensions.
3. Freeze symbolic dimensions to static values.
4. Simplify with `onnxsim`.
5. Quantize and compile with AFE.
6. Read the log for blocking `Unsupported` nodes or layout/broadcast failures.
7. Rewrite the failing ONNX subgraphs.
8. Re-run compile.
9. Repeat until the model compiles successfully.

## Use the bundled helpers first

- Download from URL with [scripts/download_onnx.py](scripts/download_onnx.py).
- The skill now includes self-contained example scripts:
  - `scripts/make_decoder_static.py`
  - `scripts/rewrite_decoder_for_afe.py`
  - `scripts/quantize_compile.decoder.py`
  - `scripts/run_decoder_quant_pipeline.py`
  - `scripts/run_decoder_quant_bg.sh`

## Default workflow

Run these steps from the target model directory unless the user asks for a different location. The bundled scripts can be copied out or run in place after updating paths and shapes for the new model.

### 1. Download or locate the ONNX

If the user gives a URL, download it first:

```bash
python .claude/skills/onnx-afe-pipeline/scripts/download_onnx.py --url "$ONNX_URL"
```

If the user gives a Hugging Face repo/file pair:

```bash
python .claude/skills/onnx-afe-pipeline/scripts/download_onnx.py \
  --hf-repo <org>/<repo> \
  --hf-file <model>.onnx
```

### 2. Inspect the model

Use `onnx` or `onnxruntime` to list:

- input names
- output names
- dtypes
- symbolic dimensions

Do not assume the new model matches the decoder example.

### 3. Make it static and simplify

If the model has symbolic dimensions, either:

- adapt `scripts/make_decoder_static.py`, or
- clone it to a model-specific staticification script and update the dimension replacements.

Then run `onnxsim` as part of that script or directly.

### 4. Build a model-specific quantize/compile script

Clone the nearest example such as `scripts/quantize_compile.decoder.py` and update:

- `--model_path`
- `--output_dir`
- `input_shapes`
- `input_types`
- calibration sample keys
- calibration sample shapes

Important:

- AFE importer shapes should match the ONNX model.
- Calibration tensors with spatial dimensions should be provided in NHWC layout.
- Use a plain iterable of dict samples for calibration, not a wrapper that produces lists.

### 5. Compile and inspect failures

Run quantize/compile and read the log carefully.

Focus on:

- `Unsupported` MLA nodes
- broadcast/layout conversion failures
- reshape errors caused by rank mismatches
- data-dependent indexing patterns such as `ScatterND`, `Gather`, `OneHot`, `Where`, `Take`

### 6. Rewrite only the blocking subgraphs

Write a targeted ONNX rewrite script. Prefer small, local changes over broad graph rewrites.

Common successful rewrites:

- replace `ScatterND` normalization logic with `Div`
- insert explicit `Reshape` nodes before elementwise ops
- replace data-dependent embedding/index selection with arithmetic indicator functions

Always end with:

```python
onnx.checker.check_model(model)
```

### 7. Repeat until success

After each rewrite:

1. save the model
2. re-run quantize/compile
3. inspect new failures
4. patch only the next blockers

Stop when the compile succeeds and there are no remaining blocking unsupported patterns.

## SAM2 decoder example

The bundled decoder example is the reference implementation for this skill. Its bring-up path was:

- staticify `num_labels=1` and `num_points=2`
- simplify with `onnxsim`
- fix calibration input handling and NHWC sample layout
- rewrite `ScatterND`
- rewrite prompt-label logic
- insert explicit broadcast reshapes
- compile again until AFE succeeded

## Background execution

For long runs, use the example background launcher:

```bash
bash scripts/run_decoder_quant_bg.sh
tail -f decoder_quantize_compile.bg.log
```

If adapting to a new model, create an equivalent background wrapper for that model-specific pipeline.

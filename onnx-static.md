---
name: onnx-static
description: "Freeze dynamic dimensions in an ONNX model to static values and simplify with onnxsim. Use after inspecting a model that has symbolic dimensions."
---

# Freeze Dynamic Dimensions & Simplify

You are freezing symbolic (dynamic) dimensions in an ONNX model and simplifying the graph for AFE compatibility.

## Input

The user provides:
- Path to the `.onnx` file
- (Optional) Dimension name-to-value mappings. If not provided, ask.

## Process

### 1. Identify Dynamic Dimensions

If not already known, inspect the model first:

```python
import onnx
model = onnx.load("<input>.onnx")
for inp in model.graph.input:
    for d in inp.type.tensor_type.shape.dim:
        if not d.HasField("dim_value"):
            print(f"  Dynamic dim: '{d.dim_param}' in input '{inp.name}'")
```

Ask the user what integer value each dynamic dimension should be frozen to.

### 2. Freeze and Simplify

**Option A** -- Use `make_decoder_static.py` (preferred for SAM2 decoder or similar):

Edit `DIM_REPLACEMENTS` in the script to match the user's desired values, then:

```bash
python make_decoder_static.py --input <input>.onnx --output <output>.static.sim.onnx
```

**Option B** -- Use `onnxsim` directly (good for any model):

```bash
onnxsim <input>.onnx <output>.static.sim.onnx \
    --overwrite-input-shape "input_name:d1,d2,d3,..."
```

Repeat `--overwrite-input-shape` for each input that has dynamic dims.

### 3. Verify

Re-inspect the output to confirm all dimensions are now static integers:

```python
import onnx
model = onnx.load("<output>.static.sim.onnx")
for inp in model.graph.input:
    dims = []
    for d in inp.type.tensor_type.shape.dim:
        if d.HasField("dim_value"):
            dims.append(str(d.dim_value))
        else:
            dims.append(f"DYNAMIC:{d.dim_param}")  # Should not appear
    print(f"  {inp.name}: [{', '.join(dims)}]")
```

## Naming Convention

- Input: `<model>.onnx`
- Output: `<model>.static.sim.onnx`

## Next Step

Recommend the user runs `/onnx-rewrite` (if AFE import might fail) or `/onnx-quantize` (to attempt direct import).

---
name: onnx-inspect
description: "Inspect an ONNX model file: show inputs, outputs, shapes, dynamic dimensions, and op types. Use when the user wants to understand a model before processing."
---

# Inspect ONNX Model

You are inspecting an ONNX model to understand its structure before running it through the SiMa pipeline.

## Input

The user provides a path to an `.onnx` file.

## What to Report

Run the following Python code to gather model info:

```python
import onnx

model = onnx.load("<model_path>")

print(f"IR version: {model.ir_version}")
print(f"Opset: {[f'{o.domain or \"ai.onnx\"}:{o.version}' for o in model.opset_import]}")
print(f"Total nodes: {len(model.graph.node)}")
print()

# Inputs
print("=== Inputs ===")
dynamic_dims = []
for inp in model.graph.input:
    dims = []
    for d in inp.type.tensor_type.shape.dim:
        if d.HasField("dim_value"):
            dims.append(str(d.dim_value))
        else:
            name = d.dim_param or "?"
            dims.append(name)
            dynamic_dims.append(name)
    dtype = onnx.TensorProto.DataType.Name(inp.type.tensor_type.elem_type)
    print(f"  {inp.name}: [{', '.join(dims)}] ({dtype})")

# Outputs
print("\n=== Outputs ===")
for out in model.graph.output:
    dims = []
    for d in out.type.tensor_type.shape.dim:
        if d.HasField("dim_value"):
            dims.append(str(d.dim_value))
        else:
            dims.append(d.dim_param or "?")
    dtype = onnx.TensorProto.DataType.Name(out.type.tensor_type.elem_type)
    print(f"  {out.name}: [{', '.join(dims)}] ({dtype})")

# Dynamic dims summary
if dynamic_dims:
    print(f"\n=== Dynamic Dimensions (must freeze for AFE) ===")
    for name in sorted(set(dynamic_dims)):
        print(f"  - {name}")
else:
    print("\n  All dimensions are static.")

# Op type summary
from collections import Counter
op_counts = Counter(n.op_type for n in model.graph.node)
print("\n=== Op Types (top 15) ===")
for op, count in op_counts.most_common(15):
    print(f"  {op}: {count}")
```

## What to Highlight

After running the inspection, tell the user:

1. **Dynamic dimensions** -- list any symbolic dims that need to be frozen before AFE import
2. **Potentially unsupported ops** -- flag `ScatterND`, `OneHot`, `NonZero`, `Loop`, `If`, `Scan` as these often need AFE rewrites
3. **Input shapes** -- these are needed for the quantize step (calibration data must match)
4. **Next step** -- recommend running `/onnx-static` if dynamic dims exist, or `/onnx-quantize` if the model is already static

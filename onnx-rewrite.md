---
name: onnx-rewrite
description: "Rewrite ONNX graph patterns for AFE compatibility. Use when AFE import fails on unsupported ops like ScatterND, OneHot/Gather, or implicit broadcasts."
---

# Rewrite ONNX Graph for AFE Compatibility

You are rewriting ONNX graph patterns that the AFE importer cannot handle.

## Input

The user provides:
- Path to a static, simplified `.onnx` file (output of the freeze/simplify step)
- (Optional) Specific error messages from a failed AFE import

## When This Is Needed

AFE will fail to import models containing:
- `ScatterND` with data-dependent indices
- `OneHot` + `Gather` for embedding lookups
- Implicit broadcasting (1-D scalar used directly in N-D elementwise ops)
- `NonZero`, `Loop`, `If`, `Scan`, or other control-flow/dynamic ops

## Process

### 1. For SAM2 Decoder

Use the existing rewrite script:

```bash
python rewrite_decoder_for_afe.py \
    --input <model>.static.sim.onnx \
    --output <model>.static.sim.onnx
```

This handles three SAM2-specific patterns:
- **ScatterND coordinate normalization** -> replaced with `Div`
- **Broadcast reshape for `has_mask_input`** -> explicit `Reshape` nodes inserted
- **Prompt label embedding lookup** -> `OneHot`/`Gather` replaced with `Pow`/`Clip`/`Mul`/`Add` indicator functions

### 2. For a New Model

First, identify which nodes/ops are causing problems:

```python
import onnx
from collections import Counter

model = onnx.load("<model>.static.sim.onnx")

# List potentially problematic ops
problematic = ["ScatterND", "OneHot", "Gather", "NonZero", "Loop", "If", "Scan", "Where"]
for node in model.graph.node:
    if node.op_type in problematic:
        print(f"  {node.op_type}: name={node.name}")
        print(f"    inputs: {list(node.input)}")
        print(f"    outputs: {list(node.output)}")
```

Then write targeted rewrites. Reference patterns from `rewrite_decoder_for_afe.py`:

**Pattern: Insert Reshape to fix broadcast**
```python
from onnx import helper, TensorProto

# Add a shape constant initializer
shape_tensor = helper.make_tensor("new_shape_name", TensorProto.INT64, [4], [1, 1, 1, 1])
model.graph.initializer.append(shape_tensor)

# Insert Reshape node before the target node
reshape_node = helper.make_node(
    "Reshape",
    inputs=["original_input", "new_shape_name"],
    outputs=["reshaped_output"],
    name="Reshape_fix_broadcast",
)
# Insert at the correct position in model.graph.node
```

**Pattern: Replace data-dependent op with arithmetic**
- Replace `Gather` with indicator-function arithmetic: `Sub` -> `Pow` -> `Clip` -> `Mul` -> `Add`
- Each indicator tests `(label == k)` using `1 - clip((label - k)^2, 0, 1)`

### 3. Validate

Always run after rewriting:

```python
onnx.checker.check_model(model)
onnx.save(model, "<output>.onnx")
```

## Important Notes

- Rewrites are model-specific -- node names, tensor names, and graph topology vary per model
- Use [Netron](https://netron.app/) to visualize the graph and understand the subgraph you need to replace
- The rewrite script is idempotent -- it checks for existing replacement nodes before modifying

## Next Step

Recommend `/onnx-quantize` to quantize and compile the rewritten model.

# Claude Code Skills: ONNX-to-SiMa Pipeline

This folder contains Claude Code skill definitions for the ONNX model onboarding pipeline targeting SiMa Gen2 MLA hardware.

## What Are Skills?

Skills are markdown files that teach Claude Code how to perform domain-specific tasks. When you invoke a skill with `/skill-name`, Claude follows the instructions in the corresponding `.md` file to carry out the task with the right context, commands, and conventions for this project.

## Available Skills

| Skill | Command | Description |
|-------|---------|-------------|
| **Full Pipeline** | `/onnx-pipeline` | End-to-end: download, inspect, freeze, rewrite, quantize & compile |
| **Inspect** | `/onnx-inspect` | Examine an ONNX model's inputs, outputs, shapes, dynamic dims, and ops |
| **Make Static** | `/onnx-static` | Freeze dynamic dimensions to static values and simplify with onnxsim |
| **Rewrite** | `/onnx-rewrite` | Rewrite unsupported ONNX graph patterns for AFE compatibility |
| **Quantize** | `/onnx-quantize` | Quantize and compile a model for SiMa Gen2 MLA |

## Usage

### Full pipeline from a URL

```
/onnx-pipeline

> Here's the model: https://huggingface.co/org/repo/resolve/main/model.decoder.onnx
```

Claude will walk through every step: download, inspect, freeze dynamic dims, rewrite if needed, and quantize+compile.

### Individual steps

Use individual skills when you want to run just one stage:

```
/onnx-inspect
> Inspect sam2_hiera_tiny.decoder.onnx

/onnx-static
> Freeze num_labels=1 and num_points=2 in sam2_hiera_tiny.decoder.onnx

/onnx-rewrite
> AFE import failed with "unsupported ScatterND" on my_model.static.sim.onnx

/onnx-quantize
> Quantize my_model.static.sim.onnx with a_bf16_w_int8
```

### Typical workflow

```
1. /onnx-inspect         -- understand the model
2. /onnx-static          -- freeze dynamic dims + simplify
3. /onnx-quantize        -- try AFE import directly
4. /onnx-rewrite         -- fix any failures, then re-run quantize
```

Step 3 before Step 4 is intentional -- many models import without rewrites. Only add rewrites if AFE fails.

## File Structure

```
.claude/skills/
  README.md                            # This file
  onnx-pipeline.md                     # Full pipeline skill
  onnx-inspect.md                      # Model inspection skill
  onnx-static.md                       # Freeze dims + simplify skill
  onnx-rewrite.md                      # Graph rewrite skill
  onnx-quantize.md                     # Quantize + compile skill
  examples/
    example_inspect.py                 # Inspect model shapes, dims, and ops
    example_make_static.py             # Freeze dynamic dims + onnxsim
    example_rewrite_for_afe.py         # Template for AFE graph rewrites
    example_quantize_compile.py        # Quantize + compile for Gen2 MLA
    example_run_pipeline.sh            # Shell script running all steps end-to-end
```

## Example Scripts

The `examples/` directory contains ready-to-copy Python scripts for each pipeline step. These are **templates** -- copy them to your working directory and edit the marked sections.

### Quick start

```bash
# Copy examples to your working directory
cp .claude/skills/examples/example_*.py .
cp .claude/skills/examples/example_run_pipeline.sh .

# Edit the scripts (search for "EDIT THESE" sections)
# Then run the full pipeline:
bash example_run_pipeline.sh
```

### Script overview

| Script | Pipeline Step | What to Edit |
|--------|--------------|--------------|
| `example_inspect.py` | Step 1: Inspect | Nothing -- works on any ONNX file |
| `example_make_static.py` | Step 2: Freeze + Simplify | `DIM_REPLACEMENTS` dict (or use `--dims` CLI flag) |
| `example_rewrite_for_afe.py` | Step 3: Rewrite | Add your own rewrite functions (helpers provided) |
| `example_quantize_compile.py` | Step 4: Quantize + Compile | `INPUT_SHAPES`, `INPUT_TYPES`, `make_calibration_data()` |
| `example_run_pipeline.sh` | All steps | `MODEL_URL`, `MODEL_NAME`, paths |

### Using individual scripts

**Inspect** (no edits needed):
```bash
python example_inspect.py model.onnx --check-ops
```

**Freeze dynamic dims**:
```bash
# Option A: edit DIM_REPLACEMENTS in the script
python example_make_static.py --input model.onnx --output model.static.sim.onnx

# Option B: pass dims on CLI
python example_make_static.py --input model.onnx --output model.static.sim.onnx \
    --dims batch_size=1 seq_len=128
```

**Diagnose AFE issues** (before writing rewrites):
```bash
python example_rewrite_for_afe.py --input model.static.sim.onnx --diagnose
```

**Quantize + compile** (must use AFE Python):
```bash
/path/to/afe_env/bin/python example_quantize_compile.py \
    --model_path model.static.sim.onnx \
    --output_dir model_a16w8 \
    --quantize a_bf16_w_int8
```

### Rewrite template helpers

`example_rewrite_for_afe.py` includes reusable functions you can use in your custom rewrites:

| Function | Purpose |
|----------|---------|
| `insert_reshape_before_input()` | Fix implicit broadcast by inserting Reshape (e.g., 1-D to 4-D) |
| `replace_node_with_op()` | Replace a problematic node with a simpler op |
| `ensure_scalar_initializer()` | Add scalar constants needed by replacement nodes |
| `find_problematic_ops()` | List nodes with ops known to cause AFE issues |

## How Skills Work

Each `.md` file has two parts:

1. **Frontmatter** (YAML between `---` markers) -- metadata:
   - `name`: the slash-command name (e.g., `onnx-inspect`)
   - `description`: when/why to use this skill

2. **Body** (markdown below the frontmatter) -- instructions Claude follows when the skill is invoked. These include:
   - What inputs to expect from the user
   - What commands/scripts to run
   - What to report back
   - What to recommend as the next step

## Customizing

To adapt these skills for a different model or hardware target:

- **New model**: The skills are written generically. Just provide the new model path when invoking. Claude will adapt the pipeline steps.
- **Different quantization**: Pass the scheme when invoking `/onnx-quantize` (e.g., "use a_bf16_w_bf16").
- **Different AFE environment**: Update the Python path in `onnx-quantize.md` and `onnx-pipeline.md`.
- **New rewrite patterns**: Add examples to `onnx-rewrite.md` so Claude knows about project-specific graph surgery.

## Prerequisites

- Python 3.12 with SiMa ModelSDK (AFE toolchain)
- `onnx`, `onnxsim`, `onnxruntime`, `numpy` installed
- AFE environment at `/home/lihang.ying/davinci_users/sima_src/afe_env3.12/bin/python`

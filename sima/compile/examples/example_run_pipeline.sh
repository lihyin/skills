#!/usr/bin/env bash
# Full pipeline example: download, inspect, freeze, rewrite, quantize & compile.
#
# Usage:
#   1. Copy this file and the example_*.py scripts to your working directory
#   2. Edit the variables below
#   3. Edit the Python scripts (shapes, dims, rewrites)
#   4. Run: bash example_run_pipeline.sh
set -euo pipefail

# ============================================================
# EDIT THESE for your model
# ============================================================
MODEL_URL="https://huggingface.co/org/repo/resolve/main/model.onnx"
MODEL_NAME="your_model"
AFE_PYTHON="/home/lihang.ying/davinci_users/sima_src/afe_env3.12/bin/python"
PYTHON="python3"
QUANTIZE_SCHEME="a_bf16_w_int8"
# ============================================================

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "${SCRIPT_DIR}"

ORIG="${MODEL_NAME}.onnx"
STATIC="${MODEL_NAME}.static.sim.onnx"
OUTPUT_DIR="${MODEL_NAME}_a16w8"

echo "=== Step 0: Download ==="
if [ ! -f "${ORIG}" ]; then
    wget "${MODEL_URL}" -O "${ORIG}"
else
    echo "  Already downloaded: ${ORIG}"
fi

echo ""
echo "=== Step 1: Inspect ==="
${PYTHON} example_inspect.py "${ORIG}" --check-ops

echo ""
echo "=== Step 2: Freeze dynamic dims + simplify ==="
${PYTHON} example_make_static.py --input "${ORIG}" --output "${STATIC}"

echo ""
echo "=== Step 2b: Verify static shapes ==="
${PYTHON} example_inspect.py "${STATIC}"

echo ""
echo "=== Step 3: Rewrite for AFE (diagnose first) ==="
${PYTHON} example_rewrite_for_afe.py --input "${STATIC}" --diagnose
# Uncomment the next line after adding your rewrite functions:
# ${PYTHON} example_rewrite_for_afe.py --input "${STATIC}" --output "${STATIC}"

echo ""
echo "=== Step 4: Quantize & compile ==="
${AFE_PYTHON} example_quantize_compile.py \
    --model_path "${STATIC}" \
    --output_dir "${OUTPUT_DIR}" \
    --quantize "${QUANTIZE_SCHEME}"

echo ""
echo "=== Done ==="
echo "Compiled output: ${OUTPUT_DIR}/"

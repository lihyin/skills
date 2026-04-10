#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PYTHON_BIN="/home/lihang.ying/davinci_users/sima_src/afe_env3.12/bin/python"

cd "${SCRIPT_DIR}"

"${PYTHON_BIN}" "${SCRIPT_DIR}/make_decoder_static.py"
"${PYTHON_BIN}" "${SCRIPT_DIR}/rewrite_decoder_for_afe.py"
"${PYTHON_BIN}" "${SCRIPT_DIR}/quantize_compile.decoder.py"

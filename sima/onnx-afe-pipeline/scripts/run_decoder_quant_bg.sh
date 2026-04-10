#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PYTHON_BIN="/home/lihang.ying/davinci_users/sima_src/afe_env3.12/bin/python"
LOG_PATH="${SCRIPT_DIR}/decoder_quantize_compile.bg.log"
PID_PATH="${SCRIPT_DIR}/decoder_quantize_compile.bg.pid"

cd "${SCRIPT_DIR}"

setsid "${PYTHON_BIN}" "${SCRIPT_DIR}/run_decoder_quant_pipeline.py" >"${LOG_PATH}" 2>&1 < /dev/null &

echo $! > "${PID_PATH}"
echo "Started background job"
echo "PID: $(cat "${PID_PATH}")"
echo "Log: ${LOG_PATH}"

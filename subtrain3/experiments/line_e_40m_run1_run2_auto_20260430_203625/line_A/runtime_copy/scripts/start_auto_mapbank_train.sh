#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
MONITOR_DIR="${ROOT_DIR}/monitor"
PID_FILE="${MONITOR_DIR}/auto_mapbank_train.pid"
LOG_FILE="${MONITOR_DIR}/auto_mapbank_train.log"

mkdir -p "${MONITOR_DIR}"

is_auto_runner_pid() {
  local pid="$1"
  if [[ -z "${pid}" ]] || [[ ! -d "/proc/${pid}" ]]; then
    return 1
  fi
  local cmdline
  cmdline="$(tr '\0' ' ' < "/proc/${pid}/cmdline" 2>/dev/null || true)"
  [[ "${cmdline}" == *"auto_mapbank_train.py"* ]]
}

if [[ -f "${PID_FILE}" ]]; then
  OLD_PID="$(tr -d '[:space:]' < "${PID_FILE}" || true)"
  if [[ -n "${OLD_PID}" ]] && is_auto_runner_pid "${OLD_PID}"; then
    echo "auto_mapbank_train is already running: pid=${OLD_PID}"
    echo "log: ${LOG_FILE}"
    exit 0
  fi
fi

cd "${ROOT_DIR}"
nohup conda run --no-capture-output -n rl_shared python -u scripts/auto_mapbank_train.py > "${LOG_FILE}" 2>&1 &
NEW_PID=$!
echo "${NEW_PID}" > "${PID_FILE}"

echo "started auto_mapbank_train: pid=${NEW_PID}"
echo "log: ${LOG_FILE}"

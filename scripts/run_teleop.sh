#!/usr/bin/env bash
set -euo pipefail

SCRIPT_PATH=$(readlink -f $(dirname $0))
cd ${SCRIPT_PATH}/../

if [[ "${TELEOP_SKIP_CONDA:-0}" != "1" && -f /opt/miniconda3/etc/profile.d/conda.sh ]]; then
  source /opt/miniconda3/etc/profile.d/conda.sh
  conda activate "${TELEOP_CONDA_ENV:-isaaclab}"
fi

exec "${PYTHON_BIN:-python}" scripts/teleop.py "$@"

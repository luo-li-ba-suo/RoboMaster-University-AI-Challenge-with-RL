#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export PYTHONPATH="$PWD/robomaster2D:$PWD${PYTHONPATH:+:$PYTHONPATH}"
exec "${SIM_PYTHON:-python}" scripts/reproduce.py "$@"

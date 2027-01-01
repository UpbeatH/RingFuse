#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/.."
bash src/phase8/build_a.sh ucpu
bash src/phase8/build_a.sh uzone
python3 scripts/smoke_test_exact_parity.py

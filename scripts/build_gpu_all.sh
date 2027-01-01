#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/.."
source src/phase8/flags8.sh
"${cu[@]}" -c third_party/lc_speed/fpcompress_spspeed_gpu_v170.cu -o "$d/fpcompress_spspeed_gpu.o"
"${cu[@]}" -c third_party/lc/fpcompress_spratio_gpu_v178.cu -o "$d/fpcompress_spratio_gpu.o"
"${cu[@]}" -c third_party/lc/pfpl_f32_abs_gpu_v171.cu -o "$d/pfpl_f32_abs_gpu.o"
for target in cpu ucpu stream zone uzone tier drive; do
  bash src/phase8/build_a.sh "$target"
done
bash src/phase8/build_verified.sh

#!/bin/bash
set -euo pipefail
export LC_ALL=C
src=src/phase8
d=${RINGFUSE_BUILD_DIR:-$PWD/build/p8}
mkdir -p "$d"
inc=(-Isrc/phase8 -Isrc/phase4 -Isrc/phase3 -Ithird_party/lc -Ithird_party/lc_speed)
CXX_BIN=${CXX:-g++}
NVCC_BIN=${NVCC:-nvcc}
CUDA_ARCH=${CUDA_ARCH:-sm_70}
cpp=("$CXX_BIN" -std=c++17 -O3 -march=native -fopenmp -ffp-contract=off -fno-fast-math -pthread -include cstdint "${inc[@]}")
cu=("$NVCC_BIN" -arch="$CUDA_ARCH" -ccbin "$CXX_BIN" -std=c++17 -O3 --fmad=false --ftz=false -Xcompiler=-fopenmp,-ffp-contract=off,-fno-fast-math,-pthread "${inc[@]}")
device=("$d/fpcompress_spspeed_gpu.o" "$d/fpcompress_spratio_gpu.o" "$d/pfpl_f32_abs_gpu.o")

# RingFuse: Derivative Zone Maps for Exact Stencil Threshold Queries over Scientific Vector Archives

This repository provides the source code, equal-concurrency I/O benchmark harnesses, compiled upstream baseline drivers, measurement summaries, and figure reproduction scripts for **RingFuse**.

## Overview

RingFuse is a persisted 3D vector-field archive format and bounded-memory query engine that emits bitwise reference-exact IEEE-754 `binary64` stencil threshold bitmasks (`FP + FN = 0`) and coupled global integrals under container memory caps (`systemd` cgroup v2 `MemoryMax` with `MemorySwapMax=0`):

- **`RF-GradCert` (72 B Derivative Zone Maps over $18^3$ Halo Bricks)**: Stores outward-rounded (`FE_DOWNWARD` / `FE_UPWARD`) `binary32` ranges for all nine first-order central-difference partial derivatives $\partial_\beta u_\alpha$ per $16^3$ interior block alongside a lossless Zstd-3 $18^3$ halo brick (1-voxel ghost layer), enabling outward interval skipping for polynomial gradient operators unknown at archive build time (`Q`-criterion, $|
abla \times \mathbf{u}|^2$, directional curl projection $P_{\mathbf{d}}$, strain-rate norm $\|\mathbf{S}\|_F^2$, helicity $\mathbf{u}\cdot\boldsymbol{\omega}$).
- **`RF-ExprHalo` & `RF-MatRefine` (Known-Operator Extensions)**: Optional 8 B exact `binary32` expression range per brick with byte-routed full-scan fallback, or a Zstd-compressed `binary32` score column whose IEEE-754 rounding ties fall back selectively to `binary64` halo bricks.
- **`RF-TwoTier-CPU` / `RF-TwoTier-GPU` & Constant-Height Plane Rings**: Bounded-memory streaming plane rings (5--18 planes) and exact residual-repaired two-tier archives for coupled multi-integral reductions ($Y_\Omega, Y_L, Y_H$).

## Repository Layout

- `src/phase8/` — Unified 20-core, `depth=20` equal-concurrency cold evaluation engine (`cpu8.cpp` for `Raw-CPU-Direct` [`O_DIRECT`] and `Raw-CPU-Buf` [buffered `pread`], `zone8.cpp` / `zone8.hpp` for `CompRange`, `RF-GradCert`, `RF-ExprHalo`, and `RF-MatRefine`, `stream8.cu` for `Raw-GPU-Ring` and `FPcompress-GPU`, `tier8.cu` for `RF-TwoTier-GPU`, `drive.cpp` for storage bandwidth calibration, `scope8.py` for cgroup v2 cold `mincore() == 0` execution).
- `src/phase6/` — Certificate granularity and pruning retention study across $16^3$ blocks (`CompRange` 24 B, `Quad-8` 32 B, `Quad-8+` 34 B, `Quad-16` 64 B, `GradCert` 72 B).
- `src/phase4/` & `src/phase5/` — Multi-field (`5.86 GiB` 6-field MHD) streaming plane rings, coupled exact-mask + 3-integral audit harnesses, and drivers for compiled upstream repositories (`TileDB` v2.24.2, `C-Blosc2` v2.15.2, `HDF5-Zstd3`, `Eureka`, `QPET`, `HSZ`, `STZ` v0.2.0, `ProDM` / `QProR`).
- `src/phase1/` & `src/phase3/` — Pinned upstream commit fetcher/builder (`fetch_official.sh`, `build_official.sh`) and CUDA plane-ring primitives.
- `third_party/lc/` & `third_party/lc_speed/` — Official upstream BSD-3 lossless (`FPcompress` `SPratio` / `SPspeed`) and error-bounded (`PFPL`) GPU codecs by Martin Burtscher et al.
- `scripts/` — One-command CPU build & `128^3` 5-operator bitwise parity test (`build_cpu_and_smoke.sh`, `smoke_test_exact_parity.py`) and full CPU+CUDA build script (`build_gpu_all.sh`).
- `results/` & `figures/` — Aggregated cold measurement tables (`IOEQ_TABLES.json`, `fair3d_plotted_metrics.json`, `CAPABILITY_MATRIX.tsv`) and vector figure generator (`render_rp3_fair3d_figures.py`).

## Quick Start: 1-Minute Exact Bitmask Parity Smoke Test (CPU-Only)

Requirements: Linux x86-64, `g++` (C++17 + OpenMP), `libzstd-dev`, Python 3.9+ with `numpy`.

```bash
bash scripts/build_cpu_and_smoke.sh
```

This compiles `ucpu` and `uzone`, generates a deterministic `3 x 128^3` vector field, builds `CompRange`, `RF-GradCert`, `RF-ExprHalo`, and `RF-MatRefine` archives, executes all 5 operators ($Q$, $|
abla \times \mathbf{u}|^2$, $P_{\mathbf{d}}$, $\|\mathbf{S}\|_F^2$, $\mathbf{u}\cdot\boldsymbol{\omega}$) at `depth=1` and `depth=20`, and verifies `FP + FN = 0` against a pure `binary64` reference.

## Full CPU + CUDA Build & Figure Regeneration

Requirements: CUDA Toolkit (`nvcc`, set `CUDA_ARCH=sm_70` or target architecture), `g++`, `libzstd-dev`, Python 3 (`numpy`, `matplotlib`).

```bash
# Build all CPU and CUDA equal-I/O engines
CUDA_ARCH=sm_70 bash scripts/build_gpu_all.sh

# Regenerate all evaluation figures (PDF + PNG, zero Type-3 fonts)
python3 figures/render_rp3_fair3d_figures.py
```

## Datasets and Cold Equal-Concurrency Protocol

The evaluation runs on native 3D IEEE-754 `binary32` vector snapshots:
1. **Nyx $512^3$** cosmological baryonic velocity (`3 x 512^3`, `1.50 GiB` raw, LBNL AMReX/Nyx).
2. **Runko $640^3$** 3D radiative relativistic plasma turbulence (`3 x 640^3` magnetic field `2.93 GiB` raw; `6 x 640^3` coupled electromagnetic `(B, E)` snapshot `5.86 GiB` raw).

Every cold run executes inside a fresh `systemd` cgroup v2 scope (`MemoryMax=64M/128M/192M/256M`, `MemorySwapMax=0`), calls `fsync` + `posix_fadvise(POSIX_FADV_DONTNEED)`, verifies zero resident pages via `mincore()`, and pins workers to 20 physical cores with `depth=20` in-flight I/O concurrency (`O_DIRECT` on `Raw-CPU-Direct`; buffered `pread` on `Raw-CPU-Buf`, `FPcompress-GPU`, `CompRange`, and RingFuse halo bricks).

## License

Released under the MIT License (see `LICENSE`). Upstream LC GPU codec files under `third_party/` retain their original BSD 3-Clause license by Martin Burtscher et al.

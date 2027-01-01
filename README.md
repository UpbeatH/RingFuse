# RingFuse: Exact Stencil Queries on Scientific Vector Archives via Derivative Zone Maps and Fused Plane Rings

This repository provides the source code, equal-concurrency I/O benchmark harnesses, compiled upstream baseline drivers, measurement summaries, and vector figure reproduction scripts for **RingFuse**.

## Overview

RingFuse is a persisted 3D vector-field archive format and bounded-memory query engine that emits bitwise reference-exact IEEE-754 `binary64` stencil threshold bitmasks (`FP + FN = 0`) and coupled global integrals under Linux `systemd` cgroup v2 `MemoryMax` (`MemorySwapMax=0`) ceilings:

- **`RF-GradCert` (72 B Derivative Zone Maps over $18^3$ Halo Bricks)**: Built with zero operator or threshold input, `RF-GradCert` persists 24 B of file-global component extrema plus 72 B of outward-widened `binary32` ranges (`nextafterf` toward $\pm\infty$ under `-fno-fast-math -ffp-contract=off`, `FE_TONEAREST`) enclosing all nine first-order central-difference partial derivatives $\partial_\beta u_\alpha$ per $16^3$ interior block alongside a lossless byte-shuffled Zstd-3 $18^3$ halo brick (clamped 1-voxel ghost layer), enabling outward interval (`nextafter`) skipping for polynomial gradient operators defined after archive sealing.
- **`RF-ExprHalo` & `RF-MatRefine` (Predeclared-Operator Extensions)**: Optional 8 B exact outward `binary32` expression range per $16^3$ brick (with optional byte-gated sequential fallback in `RF-ExprHalo-Routed`), or a byte-shuffled Zstd-3 `binary32` score column whose IEEE-754 round-to-nearest ties (`c(s) == float32(tau)`) selectively decode the $18^3$ vector brick for exact `binary64` re-evaluation.
- **`RF-TwoTier-CPU` / `RF-TwoTier-GPU` & Constant-Height Plane Rings**: Bounded-memory circular plane rings (3--12 CPU planes; 18 GPU planes) and total-order modular-ZigZag residual-repaired two-tier archives using static AVX-512 EVEX directed-rounding intrinsics (`_mm512_*_round_pd`) and CUDA hardware-rounded intrinsics (`__dadd_rd/_ru`, `__dmul_rd/_ru`) for archival storage and coupled multi-integral reductions ($Y_\Omega, Y_L, Y_H$).

## Operator, Archive Mode, and Query Path Matrix

All operators evaluate interior centers $\Omega_{\mathrm{core}} = [1, N-1)^3$ over a fixed parenthesized `binary64` syntax tree (`src/phase4/p4.hpp::eval`) with FMA contraction and FTZ/DAZ disabled, emitting a dense little-endian padded bitmask of exact size $N^3 / 8$ bytes (zeroing all 6 boundary faces):

| Op ID | Diagnostic Expression | `ucpu` / `stream8` / `tier8` | `uzone` / `zone_verified` Archive Mode (`src/phase8/zone8.hpp`) |
|---:|---|---|---|
| `0` | $Q$-criterion $-\frac{1}{2}\sum_{\alpha,\beta} G_{\alpha\beta}G_{\beta\alpha}$ (row-major $k{=}0..8$) | Modes `0` (buffered), `1` (`O_DIRECT`), GPU `S2`/`S3`/`S7` | Predeclared modes `5` (`RF-ExprHalo`), `15` (`RF-ExprHalo-Routed`), `6` (`RF-MatRefine`); 9-partial pruning audited in `src/phase6/` |
| `1` | Squared curl / current $\|\nabla \times \mathbf{u}\|_2^2 = (\omega_x^2 + \omega_y^2) + \omega_z^2$ | Modes `0`, `1`, GPU `S2`/`S3`/`S7` | Predeclared modes `5`, `15`, `6`; 9-partial pruning audited in `src/phase6/` |
| `2` | Directional curl projection $P_{\mathbf{d}} = ((\omega_x d_x + \omega_y d_y) + \omega_z d_z)^2$ | Modes `0`, `1`, GPU `S2`/`S3`/`S7` | Post-seal unseen modes `9` (`RF-GradCert`, 72 B) and `10` (`CompRange`, 24 B) |
| `3` | Squared symmetric strain-rate norm $\|\mathbf{S}\|_F^2$ (row-major $k{=}0..8$) | Modes `0`, `1`, GPU `S2`/`S3`/`S7` | Post-seal unseen modes `9` (`RF-GradCert`, 72 B) and `10` (`CompRange`, 24 B) |
| `4` | Helicity density $\mathbf{u}\cdot\boldsymbol{\omega} = (\omega_x u_x + \omega_y u_y) + \omega_z u_z$ | Modes `0`, `1`, GPU `S2`/`S3`/`S7` | Post-seal unseen modes `9` (`RF-GradCert`, using 72 B local partials + 24 B file-global $\mathbf{u}$ bounds) and `10` (`CompRange`) |

### Accepted Input Domain and Rejection Contract

- **Supported grid dimensions & parameters**: Cubic grids $N \in \{128, 512, 640\}$ (`3 x N^3` little-endian `binary32` components, $12 N^3$ bytes), finite `binary64` cutoff `tau` parseable by `std::stod`, and direction components $|d_\alpha| \le 1$.
- **Finite `binary32` bound representation**: Brick archive builders require all input samples and interior block scores/partials to be finite and within `[-FLT_MAX, +FLT_MAX]` ($\approx \pm 3.4028235 \times 10^{38}$); out-of-range inputs or unparseable subnormal CLI strings deterministically abort with a non-zero exit code rather than emitting approximate masks.
- **Filesystem requirements**: `ucpu` mode `1` (`Raw-CPU-Direct`) opens input snapshots with `O_DIRECT` (4 KiB buffer, offset, and length alignment). On container filesystems that reject `O_DIRECT` (`tmpfs` / `overlayfs` returning `EINVAL`), use `ucpu` mode `0` or run `RINGFUSE_UNIT_DIR` on a local `ext4`/`xfs` volume.

## Repository Layout

- `src/phase8/` — Unified 20-core, `depth=20` equal-concurrency cold evaluation engine (`cpu8.cpp`, `zone8.cpp` / `zone8.hpp`, `fair_io.hpp`, `stream8.cu`, `tier8.cu`, `drive.cpp`, `scope8.py`, `common8.py`, `storage8.py`, `recipes8.py`, `stats8.py`).
- `src/phase6/` — $16^3$-block certificate granularity study (`CompRange` 24 B, `Quad-8` 32 B, `Quad-8+` 34 B, `Quad-16` 64 B, `GradCert` 72 B) across 120 operator--selectivity pairs per field.
- `src/phase4/` & `src/phase5/` — systemd D-Bus transient scope accounting (`common.py`, `billing2.py`, `admit5.py`), multi-field (`5.86 GiB` 6-field MHD) streaming plane rings, coupled exact-mask + 3-integral audit harnesses, and drivers for compiled upstream repositories (`TileDB` v2.24.2, `C-Blosc2` v2.15.2, `HDF5-Zstd3`, `Eureka`, `QPET`, `HSZ`, `STZ` v0.2.0, `QPro`, `PMGARD-HB`).
  The drivers for Eureka, QPro, and PMGARD-HB (`eureka.cpp`, `progressive.cpp`) include adapted upstream sources (`writer5.inc`, `reader5.inc`, `prodm-vtot.inc`, `qoi-vtot.inc`) that are not redistributed here, so these drivers do not build from this repository alone.
- `src/phase1/` & `src/phase3/` — Pinned upstream commit fetcher/builder (`fetch_official.sh`, `build_official.sh`), `mincore() == 0` cold page-cache verifier (`cold.py`), post-seal challenge generator (`challenge.py`), and CUDA plane-ring primitives.
- `third_party/lc/` & `third_party/lc_speed/` — Official upstream BSD-3 lossless (`FPcompress` `SPratio` / `SPspeed`) and error-bounded (`PFPL`) GPU codecs by Martin Burtscher et al.
- `scripts/` — One-command CPU build, 5-operator exact bitmask parity test, `RF-MatRefine` IEEE-754 `binary32` rounding-tie fallback unit test, and rejection-boundary check (`build_cpu_and_smoke.sh`, `smoke_test_exact_parity.py`), plus full CPU+CUDA build script (`build_gpu_all.sh`).
- `results/` & `figures/` — Aggregated and per-run cold measurement tables (`IOEQ_TABLES.json`, `runs_equal_io.csv`, `fair3d_plotted_metrics.json`, `CAPABILITY_MATRIX.tsv`, `results/README.md`) and vector figure generator (`render_rp3_fair3d_figures.py`).

## Quick Start: 1-Minute Exact Bitmask Parity & Tie-Fallback Smoke Test (CPU-Only)

Requirements: Linux x86-64 (any contiguous or non-contiguous CPU affinity set), `g++` (C++17 + OpenMP), `libzstd-dev`, Python 3.9+ with `numpy`.

```bash
bash scripts/build_cpu_and_smoke.sh
```

This compiles `ucpu` and `uzone` and runs three self-contained verification suites on `3 x 128^3` fields:
1. **5-operator exact bitmask parity** across `ucpu` (buffered & `O_DIRECT`) and `uzone` (`RF-ExprHalo`, `RF-MatRefine`, `RF-GradCert`, `CompRange`) at `depth=1` and `depth=20`, checking exact $N^3/8$ output length and `FP + FN = 0` against pure `binary64` evaluation;
2. **Deterministic `RF-MatRefine` `binary32` rounding-tie fallback** at $\tau \in \{1,\ \mathrm{nextafter}(1,-\infty),\ \mathrm{nextafter}(1,+\infty)\}$ triggering exact `ties = 3, 4, 3` halo-brick refinements with `0` bit flips;
3. **Rejection boundary checks** verifying non-zero exit on `> FLT_MAX` overflow and unsupported post-seal operator IDs.

## Running One Full-Scale Query by Hand

The full binaries (`build/p8/cpu`, `zone`, `stream`, `tier`) refuse to start unless the caller holds an exclusive lock on file descriptor 9 and uses the 20-way read budget. Without it they exit with `lease number`.

```bash
touch ringfuse.lock; exec 9<>ringfuse.lock; flock -x 9
export R01_LEASE_FD=9 RINGFUSE_LOCK_FILE=$PWD/ringfuse.lock
export IOEQ_DEPTH=20 IOEQ_CPUS=20 IOEQ_FIRST=0 IOEQ_CAP=192 OMP_NUM_THREADS=20 OMP_WAIT_POLICY=passive
# <input> <new output> <mode: 0 buffered, 1 O_DIRECT> <N> <op> <tau> <dx> <dy> <dz>
build/p8/cpu nyx_512.f32 q.mask 1 512 0 <tau> 0 0 0
```

`IOEQ_FIRST` is the first of 20 consecutive cores; use `IOEQ_CPU_LIST=<20 comma-separated ids>` otherwise. The memory cap is applied by the caller, for example with `systemd-run --scope -p MemoryMax=192M -p MemorySwapMax=0`.

## Full CPU + CUDA Build & Figure Regeneration

Requirements: CUDA Toolkit (`nvcc`, set `CUDA_ARCH=sm_70` or target architecture), `g++`, `libzstd-dev`, Python 3 (`numpy`, `matplotlib`, optional `pymupdf` for Type-3 font verification and PNG previews).

```bash
# Build all CPU and CUDA equal-I/O engines
CUDA_ARCH=sm_70 bash scripts/build_gpu_all.sh

# Regenerate all 7 evaluation vector figures from published summaries (or pass --mode raw with RP3_SEALED_DIR/RP3_PHASE8_DIR)
python3 figures/render_rp3_fair3d_figures.py --mode cache
```

## Datasets and Cold Equal-Concurrency Protocol

Full-scale benchmarks evaluate native 3D IEEE-754 `binary32` vector snapshots obtained from public scientific repositories:
1. **Nyx $512^3$** cosmological baryonic velocity (`3 x 512^3`, `1.50 GiB` raw, LBNL AMReX/Nyx cosmological benchmark suite via SDRBench `https://sdrbench.github.io/`; place `velocity_{x,y,z}.f32` under `$RINGFUSE_CORPUS_DIR/nyx/raw/`).
2. **Runko $640^3$** 3D radiative relativistic plasma turbulence (`3 x 640^3` magnetic field `/bx, /by, /bz` `2.93 GiB` raw; `6 x 640^3` coupled electromagnetic `(B, E)` `5.86 GiB` raw, from Zenodo record `10.5281/zenodo.12743684` `flds_2500.h5`; place under `$RINGFUSE_CORPUS_DIR/runko/flds_2500.h5`).

Every cold run executes inside a fresh `systemd` cgroup v2 scope (`MemoryMax=64M/128M/192M/256M`, `MemorySwapMax=0`), calls `fsync` + `posix_fadvise(POSIX_FADV_DONTNEED)`, and verifies zero resident OS page-cache pages via `PROT_NONE` `mmap` + `mincore()` (`src/phase3/cold.py` and `src/phase5/admit5.py`) before dispatching workers pinned to 20 physical cores with an identical ceiling of 20 in-flight read requests (`depth=20`). Note that `mincore()` proves a cold Linux kernel page cache (and cold NFSv4.2 client cache); NVMe internal controller DRAM/SLC caches and remote NFS server caches are not controlled.

## License

Released under the MIT License (see `LICENSE`). Upstream LC GPU codec files under `third_party/` retain their original BSD 3-Clause license by Martin Burtscher et al. The full license text is in `third_party/LICENSE-LC-BSD3.txt`.

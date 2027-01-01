#!/usr/bin/env python3
"""Self-contained 128^3 exact binary64 stencil bitmask parity test (FP + FN = 0) across all 5 3D operators."""
import hashlib, json, os, shutil, subprocess, sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
WORK = ROOT / "build" / "smoke_unit"
BIN = ROOT / "build" / "p8"

if WORK.exists():
    shutil.rmtree(WORK)
WORK.mkdir(parents=True, mode=0o700)

N = 128

def sha256(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()

AFF = sorted(os.sched_getaffinity(0))
assert len(AFF) >= 8, f"Need at least 8 logical CPUs for 8-way parity smoke test, got {len(AFF)}"
PIN8 = AFF[:8]
assert PIN8 == list(range(PIN8[0], PIN8[0] + 8)), f"First 8 available CPUs must be contiguous: {PIN8}"
os.sched_setaffinity(0, set(PIN8))

def run_cmd(cmd, depth=20):
    env = dict(
        os.environ,
        CUDA_VISIBLE_DEVICES="",
        RINGFUSE_UNIT_DIR=str(WORK.resolve()),
        IOEQ_FIRST=str(PIN8[0]),
        IOEQ_CPUS="8",
        IOEQ_DEPTH=str(depth),
        IOEQ_CAP="64",
        OMP_NUM_THREADS="8",
        OMP_WAIT_POLICY="passive",
        MALLOC_ARENA_MAX="2",
    )
    p = subprocess.run([str(x) for x in cmd], cwd=str(WORK), capture_output=True, text=True, env=env)
    if p.returncode != 0:
        sys.stderr.write(f"FAILED: {cmd}\nSTDOUT: {p.stdout}\nSTDERR: {p.stderr}\n")
        sys.exit(p.returncode)
    return p

def reference_mask(a: np.ndarray, k: int) -> bytes:
    mid = tuple(slice(1, -1) for _ in range(3))
    g = []
    for c in a:
        for ax in [2, 1, 0]:
            high, low = list(mid), list(mid)
            high[ax] = slice(2, None)
            low[ax] = slice(None, -2)
            g.append((c[tuple(high)].astype("d") - c[tuple(low)]) * 0.5)
    if k in (0, 3):
        s = 0
        for i, v in enumerate(g):
            d = g[3 * (i % 3) + i // 3]
            s = s + (v * d if k == 0 else ((v + d) * 0.5) ** 2)
        val = -0.5 * s if k == 0 else s
    else:
        x, y, z = g[7] - g[5], g[2] - g[6], g[3] - g[1]
        val = (
            (x * x + y * y) + z * z if k == 1
            else ((x * 0.25 + y * 0.5) + z * 0.75) ** 2 if k == 2
            else (x * a[0][mid] + y * a[1][mid]) + z * a[2][mid]
        )
    bits = np.zeros((N, N, N), dtype="?")
    bits[mid] = val > 0.375
    return np.packbits(bits, bitorder="little").tobytes()

def main():
    a = np.random.default_rng(173991).standard_normal((3, N, N, N)).astype("<f4")
    (WORK / "input").write_bytes(a.tobytes())
    for k in range(5):
        (WORK / f"ref{k}").write_bytes(reference_mask(a, k))

    # Build RF-ExprHalo (5), RF-MatRefine (6), CompRange (9), RF-GradCert (10)
    for m in (5, 6, 9, 10):
        for k in (range(2) if m < 9 else [0]):
            run_cmd([BIN / "uzone", "input", f"z{m}-{k}", m, N, k, "build", "only"])

    checked = 0
    for dep in (1, 20):
        for k in range(5):
            args = [N, k, 0.375, 0.25, 0.5, 0.75]
            for mode in (0, 1):
                out = f"cpu-{mode}-{dep}-{k}"
                run_cmd([BIN / "ucpu", "input", out, mode, *args], depth=dep)
                want = (WORK / f"ref{k}").read_bytes()
                got = (WORK / out).read_bytes()
                diff = sum(int(bin(x ^ y).count("1")) for x, y in zip(want, got))
                assert diff == 0, f"Mismatch on {out}: {diff} flipped voxels"
                checked += 1
            for mode in ([5, 6] if k < 2 else [9, 10]):
                out = f"block-{mode}-{dep}-{k}"
                arch = f"z{mode}-{k if k < 2 else 0}"
                run_cmd([BIN / "uzone", arch, out, mode, *args], depth=dep)
                want = (WORK / f"ref{k}").read_bytes()
                got = (WORK / out).read_bytes()
                diff = sum(int(bin(x ^ y).count("1")) for x, y in zip(want, got))
                assert diff == 0, f"Mismatch on {out}: {diff} flipped voxels"
                checked += 1
    print(json.dumps({"status": "PASS", "grid": f"3x{N}^3", "exact_bitmask_checks": checked, "fp_plus_fn_total": 0}))

if __name__ == "__main__":
    main()

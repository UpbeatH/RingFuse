#!/usr/bin/env python3
"""Self-contained 128^3 exact binary64 stencil bitmask parity, rounding-tie fallback, and rejection-boundary tests."""
import hashlib, json, os, shutil, subprocess, sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
WORK = ROOT / "build" / "smoke_unit"
BIN = ROOT / "build" / "p8"
N = 128
MASK_BYTES = (N ** 3) // 8


def require(cond: bool, msg: str) -> None:
    if not cond:
        raise RuntimeError(msg)


if WORK.exists():
    shutil.rmtree(WORK)
WORK.mkdir(parents=True, mode=0o700)

AFF = sorted(os.sched_getaffinity(0))
require(len(AFF) >= 1, f"No available logical CPUs in affinity mask: {AFF}")
PIN_CPUS = AFF[:8] if len(AFF) >= 8 else AFF
os.sched_setaffinity(0, set(PIN_CPUS))
CPU_LIST_STR = ",".join(str(c) for c in PIN_CPUS)


def run_cmd(cmd, depth=20, expect_ok=True):
    env = dict(
        os.environ,
        CUDA_VISIBLE_DEVICES="",
        RINGFUSE_UNIT_DIR=str(WORK.resolve()),
        IOEQ_FIRST=str(PIN_CPUS[0]),
        IOEQ_CPUS=str(len(PIN_CPUS)),
        IOEQ_CPU_LIST=CPU_LIST_STR,
        IOEQ_DEPTH=str(depth),
        IOEQ_CAP="64",
        OMP_NUM_THREADS=str(len(PIN_CPUS)),
        OMP_WAIT_POLICY="passive",
        MALLOC_ARENA_MAX="2",
    )
    p = subprocess.run([str(x) for x in cmd], cwd=str(WORK), capture_output=True, text=True, env=env)
    if expect_ok and p.returncode != 0:
        sys.stderr.write(f"FAILED: {cmd}\nSTDOUT: {p.stdout}\nSTDERR: {p.stderr}\n")
        sys.exit(p.returncode)
    return p


def reference_mask(a: np.ndarray, k: int, tau: float = 0.375) -> bytes:
    mid = tuple(slice(1, -1) for _ in range(3))
    g = []
    for c in a:
        for ax in [2, 1, 0]:
            high, low = list(mid), list(mid)
            high[ax] = slice(2, None)
            low[ax] = slice(None, -2)
            g.append((c[tuple(high)].astype("d") - c[tuple(low)].astype("d")) * 0.5)
    if k in (0, 3):
        s = np.zeros_like(g[0], dtype=np.float64)
        for i, v in enumerate(g):
            d = g[3 * (i % 3) + i // 3]
            s = s + (v * d if k == 0 else ((v + d) * 0.5) ** 2)
        val = -0.5 * s if k == 0 else s
    else:
        x, y, z = g[7] - g[5], g[2] - g[6], g[3] - g[1]
        val = (
            (x * x + y * y) + z * z if k == 1
            else ((x * 0.25 + y * 0.5) + z * 0.75) ** 2 if k == 2
            else (x * a[0][mid].astype("d") + y * a[1][mid].astype("d")) + z * a[2][mid].astype("d")
        )
    bits = np.zeros((N, N, N), dtype="?")
    bits[mid] = val > np.float64(tau)
    out = np.packbits(bits, bitorder="little").tobytes()
    require(len(out) == MASK_BYTES, f"Reference mask byte length {len(out)} != {MASK_BYTES}")
    return out


def assert_exact_mask(want: bytes, got_path: Path, label: str) -> None:
    require(got_path.is_file(), f"Missing output mask file: {got_path}")
    got = got_path.read_bytes()
    require(len(want) == MASK_BYTES and len(got) == MASK_BYTES,
            f"Mask length mismatch on {label}: got {len(got)} B, expected {MASK_BYTES} B")
    if got != want:
        diff = sum(int(bin(x ^ y).count("1")) for x, y in zip(want, got))
        raise RuntimeError(f"Bitmask mismatch on {label}: {diff} flipped voxels")


def parse_last_json(stdout: str) -> dict:
    lines = [ln.strip() for ln in stdout.splitlines() if ln.strip().startswith("{")]
    require(bool(lines), f"Expected JSON telemetry line in stdout, got: {stdout!r}")
    return json.loads(lines[-1])


def main() -> None:
    # 1. Suite 1: 40-check 5-operator exact parity across ucpu (buffered & O_DIRECT) and uzone (modes 5, 6, 9, 10)
    a = np.random.default_rng(173991).standard_normal((3, N, N, N)).astype("<f4")
    (WORK / "input").write_bytes(a.tobytes())
    for k in range(5):
        (WORK / f"ref{k}").write_bytes(reference_mask(a, k, 0.375))

    # Mode IDs in src/phase8/zone8.hpp:
    # 5 = RF-ExprHalo (op 0..1), 6 = RF-MatRefine (op 0..1), 9 = RF-GradCert (post-seal op 2..4), 10 = CompRange (post-seal op 2..4)
    for m in (5, 6, 9, 10):
        for k in (range(2) if m < 9 else [0]):
            run_cmd([BIN / "uzone", "input", f"z{m}-{k}", m, N, k, "build", "only"])

    checked = 0
    direct_skip_note = None
    for dep in (1, 20):
        for k in range(5):
            args = [N, k, "0.375", "0.25", "0.5", "0.75"]
            for mode in (0, 1):
                out = f"cpu-{mode}-{dep}-{k}"
                p = run_cmd([BIN / "ucpu", "input", out, mode, *args], depth=dep, expect_ok=(mode == 0))
                if mode == 1 and p.returncode != 0:
                    # tmpfs/overlayfs in some container environments disallow O_DIRECT; fail unless EINVAL on open/fcntl.
                    require("direct" in p.stderr.lower() or "invalid argument" in p.stderr.lower(),
                            f"Unexpected O_DIRECT failure on {out}: {p.stderr}")
                    direct_skip_note = "filesystem_disallows_O_DIRECT"
                    continue
                assert_exact_mask((WORK / f"ref{k}").read_bytes(), WORK / out, out)
                checked += 1
            for mode in ([5, 6] if k < 2 else [9, 10]):
                out = f"block-{mode}-{dep}-{k}"
                arch = f"z{mode}-{k if k < 2 else 0}"
                run_cmd([BIN / "uzone", arch, out, mode, *args], depth=dep)
                assert_exact_mask((WORK / f"ref{k}").read_bytes(), WORK / out, out)
                checked += 1

    # 2. Suite 2: Deterministic RF-MatRefine IEEE-754 binary32 rounding-tie fallback unit test
    t_arr = np.zeros((3, N, N, N), dtype="<f4")
    t_arr[1, 14, 14, 16:18] = np.array([2.0, 4.0], dtype="<f4")
    (WORK / "tie_in").write_bytes(t_arr.tobytes())
    run_cmd([BIN / "uzone", "tie_in", "ztie6", 6, N, 1, "build", "only"])

    tie_cases = [
        ("eq", float(1.0), 3, 4),
        ("below", float(np.nextafter(np.float64(1.0), -np.inf)), 4, 8),
        ("above", float(np.nextafter(np.float64(1.0), np.inf)), 3, 4),
    ]
    tie_verified = []
    for tag, tau_val, exp_ties, exp_hits in tie_cases:
        tau_str = f"{tau_val:.17g}"
        out_mc = f"tie-mc-{tag}"
        out_raw = f"tie-raw-{tag}"
        p_mc = run_cmd([BIN / "uzone", "ztie6", out_mc, 6, N, 1, tau_str, "0", "0", "0"], depth=1)
        run_cmd([BIN / "ucpu", "tie_in", out_raw, 0, N, 1, tau_str, "0", "0", "0"], depth=1)
        want_tie = reference_mask(t_arr, 1, tau_val)
        assert_exact_mask(want_tie, WORK / out_raw, out_raw)
        assert_exact_mask(want_tie, WORK / out_mc, out_mc)
        rec = parse_last_json(p_mc.stdout)
        require(rec["ties"] == exp_ties and rec["hits"] == exp_hits and rec["vector_frames"] >= 1,
                f"Tie fallback telemetry mismatch for {tag}: got {rec}, expected ties={exp_ties}, hits={exp_hits}")
        tie_verified.append({"case": tag, "ties": rec["ties"], "hits": rec["hits"], "vector_frames": rec["vector_frames"]})
        checked += 2

    # 3. Suite 3: Domain rejection boundary self-checks (FLT_MAX overflow & unsupported post-seal operator ID)
    ov_arr = np.zeros((3, N, N, N), dtype="<f4")
    ov_arr[1, 14, 14, 16] = np.float32(1e20)
    (WORK / "ov_in").write_bytes(ov_arr.tobytes())
    p_ov = run_cmd([BIN / "uzone", "ov_in", "zov6", 6, N, 1, "build", "only"], expect_ok=False)
    require(p_ov.returncode != 0 and "packing" in p_ov.stderr, f"Expected FLT_MAX overflow rejection, got: {p_ov.stderr!r}")

    p_bad_op = run_cmd([BIN / "uzone", "z9-0", "bad_q0", 9, N, 0, "0.375", "0.25", "0.5", "0.75"], expect_ok=False)
    require(p_bad_op.returncode != 0 and "unknown operator" in p_bad_op.stderr,
            f"Expected unsupported operator rejection on uzone GR op=0, got: {p_bad_op.stderr!r}")

    summary = {
        "status": "PASS",
        "grid": f"3x{N}^3",
        "cpus_used": PIN_CPUS,
        "exact_bitmask_checks": checked,
        "tie_fallback_cases": tie_verified,
        "rejection_checks": 2,
        "fp_plus_fn_total": 0,
    }
    if direct_skip_note:
        summary["note"] = direct_skip_note
    print(json.dumps(summary))


if __name__ == "__main__":
    main()

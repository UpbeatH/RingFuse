"""Workspace boundary, exclusive flock lease, and GPU idle preflight guards."""
import datetime, hashlib, json, os, re, stat, subprocess, sys, time
from pathlib import Path as P

ROOT = P(os.environ.get("RINGFUSE_ROOT", str(P(__file__).resolve().parents[2]))).resolve()
LOCK = P(os.environ.get("RINGFUSE_LOCK_FILE", str(ROOT / "ringfuse.lock")))


def check(ok, msg):
    if not ok:
        raise RuntimeError(msg)


def run(args):
    return subprocess.check_output(args, encoding="utf8", timeout=20).strip()


def verify(fd):
    a = os.fstat(fd)
    b = LOCK.lstat()
    check(fd >= 3 and stat.S_ISREG(b.st_mode) and (a.st_dev, a.st_ino) == (b.st_dev, b.st_ino), "lease inode")
    lines = P(f"/proc/self/fdinfo/{fd}").read_text().splitlines()
    check(any(x.startswith("lock:") and "FLOCK" in x and "WRITE" in x and x.endswith(" 0 EOF") for x in lines),
          "lease not exclusive")


def boundary():
    return dict(
        observed=datetime.datetime.now(datetime.timezone.utc).isoformat(),
        root=str(ROOT),
        lock_file=str(LOCK),
    )


def gpu():
    name = run(["nvidia-smi", "--query-gpu=name,uuid,pci.bus_id", "--format=csv,noheader"])
    clients = run(["nvidia-smi", "--query-compute-apps=pid,used_memory", "--format=csv,noheader"])
    return dict(name=name, clients=clients.splitlines(), idle=bool(name) and "\n" not in name and not clients)


def check_run(phase_reserve_bytes, workspace):
    verify(int(os.environ["R01_LEASE_FD"]))
    state = boundary()
    check(gpu()["idle"], "occupied GPU")
    check(P.cwd() == ROOT and os.environ.get("TMPDIR") == str(ROOT / "tmp"), "cwd")
    check(isinstance(phase_reserve_bytes, int) and phase_reserve_bytes > 0, "allocation missing")
    f = os.statvfs(ROOT)
    free = f.f_bavail * f.f_frsize
    floor_bytes = int(os.environ.get("RINGFUSE_DISK_FLOOR_GIB", "16")) << 30
    check(free >= floor_bytes + phase_reserve_bytes, "free space after reserve")
    return state

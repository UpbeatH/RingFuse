"""Helpers for the locked, single-call systemd cgroup v2 user-scope driver."""
import hashlib, json, os, random, re, resource, shutil, stat, subprocess, sys, time, traceback
from pathlib import Path as P

here = P(__file__).resolve().parent
sys.path.insert(0, str(here.parent / "phase3"))
from boundary import ROOT, verify, boundary, check, gpu, check_run
from challenge import save, bound, digest
from cold import arm, key
from sample import specs, fields

suite = ROOT / "scratch" / "p4cal"
build = ROOT / "build" / "p4"
records = ROOT / "out" / "p4"
CPU_FIRST = int(os.environ.get("RINGFUSE_CPU_FIRST", "26"))
NUMA_NODE = os.environ.get("RINGFUSE_NUMA_NODE", "1")


def identity():
    verify(9)
    check(P.cwd() == ROOT and os.environ.get("TMPDIR") == str(ROOT / "tmp"), "root")
    dev = gpu()
    check(dev["idle"], "gpu occupied")
    return dev


def append(f, r):
    f.write(json.dumps(r, separators=(",", ":"), allow_nan=False, sort_keys=True) + "\n")
    f.flush()
    os.fsync(f.fileno())


def call_id(domain, i, a):
    return f"{domain}{i}-{a}"


def cpuenv(threads, device):
    env = dict(
        os.environ,
        TMPDIR=str(ROOT / "tmp"),
        CUDA_CACHE_DISABLE="1",
        XDG_CACHE_HOME=str(ROOT / "tmp"),
        CUDA_CACHE_PATH=str(ROOT / "tmp"),
        CUDA_VISIBLE_DEVICES=device,
        OMP_NUM_THREADS=str(threads),
        OMP_PROC_BIND="true",
        OMP_PLACES="threads",
        OMP_DYNAMIC="false",
        OMP_STACKSIZE="1M",
        MALLOC_ARENA_MAX="2",
        OPENBLAS_NUM_THREADS="1",
        LC_ALL="C",
        R01_LEASE_FD="9",
    )
    for k in list(env):
        if k.startswith(("LD_PRELOAD", "LD_LIBRARY_PATH", "HDF5_PLUGIN", "CUDA_INJECTION", "PYTHONPATH")):
            del env[k]
    return env


def cgs():
    return P("/sys/fs/cgroup" + P("/proc/self/cgroup").read_text().strip().split("0::")[1])


def counters(cg):
    ans = {
        k: (cg / k).read_text().strip() if (cg / k).exists() else None
        for k in ["memory.current", "memory.events", "memory.peak", "cpu.stat", "io.stat", "memory.max", "memory.swap.max"]
    }
    ans["diskstats"] = [s for s in P("/proc/diskstats").read_text().splitlines() if "nvme" in s]
    ans["self_io"] = P("/proc/self/io").read_text().splitlines()
    return ans


def scope_args(unit, cap, threads):
    cpu_range = f"{CPU_FIRST}-{CPU_FIRST + threads - 1}" if threads > 1 else str(CPU_FIRST)
    return [
        "systemd-run", "--user", "--scope", f"--unit={unit}",
        "-p", f"MemoryMax={cap}M", "-p", "MemorySwapMax=0",
        "taskset", "-c", cpu_range,
        "numactl", f"--membind={NUMA_NODE}",
    ]


def invocation_log(units):
    data = subprocess.check_output(
        ["journalctl", "--user", "-o", "json", "--no-pager"] + sum([["-u", u + ".scope"] for u in units], [])
    )
    records_out = []
    for b in data.splitlines():
        r = json.loads(b)
        if r.get("USER_UNIT", "") in {u + ".scope" for u in units}:
            records_out.append({k: r.get(k) for k in ["USER_UNIT", "USER_INVOCATION_ID", "__REALTIME_TIMESTAMP", "CPU_USAGE_NSEC", "MESSAGE"]})
    return records_out


def match(cg, unit, cap, ncpu):
    check(cg.name == unit + ".scope" and int((cg / "memory.max").read_text()) == cap * (2 ** 20)
          and int((cg / "memory.swap.max").read_text()) == 0, "scope")
    expected_cpus = (
        {int(x) for x in os.environ["IOEQ_CPU_LIST"].split(",") if x}
        if os.environ.get("IOEQ_CPU_LIST")
        else set(range(CPU_FIRST, CPU_FIRST + ncpu))
    )
    check(os.sched_getaffinity(0) == expected_cpus, "affinity")


def floor(b):
    s = os.statvfs(ROOT)
    floor_bytes = int(os.environ.get("RINGFUSE_DISK_FLOOR_GIB", "16")) << 30
    check(s.f_frsize * s.f_bavail >= floor_bytes + b, "disk floor")


def pin(paths):
    return {str(p): digest(p)["sha256"] for p in paths}


def pinned(freeze):
    for name, h in freeze.items():
        check(digest(P(name))["sha256"] == h, name)

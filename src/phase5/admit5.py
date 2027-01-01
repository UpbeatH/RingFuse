"""Preflight cold-cache admission (calling phase3/cold.py mincore() == 0) before sending GO into a transient scope."""
import gzip, hashlib, os, resource, socket, stat, subprocess, sys, time
from pathlib import Path as P

base5 = P(__file__).resolve().parent
sys.path.insert(0, str(base5))
sys.path.insert(0, str(base5.parent / "phase4"))
from common import *
from audit_build import canon
from billing2 import Billing
from cache_drain import local_drain


def nonempty_cold(inputs):
    positive = {k: v for k, v in inputs.items() if v[2] > 0}
    empty = sorted(set(inputs) - set(positive))
    for path in empty:
        p = P(path)
        s = p.lstat()
        check(s.st_uid == os.getuid() and s.st_nlink == 1 and stat.S_ISREG(s.st_mode)
              and s.st_size == 0 and tuple(inputs[path]) == key(s) and p.resolve(strict=True) == p, "empty marker")
        fd = os.open(path, os.O_RDONLY | os.O_CLOEXEC | os.O_NOFOLLOW)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)
    soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
    need = len(positive) + 128
    check(hard == resource.RLIM_INFINITY or need <= hard, "file descriptor hard ceiling")
    increase = soft != resource.RLIM_INFINITY and soft < need
    if increase:
        resource.setrlimit(resource.RLIMIT_NOFILE, (need, hard))
    try:
        # Calls phase3/cold.py::arm -> fsync + POSIX_FADV_DONTNEED + PROT_NONE mmap + mincore() == 0
        report = arm(sorted(positive), positive)
    finally:
        if increase:
            resource.setrlimit(resource.RLIMIT_NOFILE, (soft, hard))
    report["fd_limit"] = dict(soft=soft, hard=hard, for_preflight=need if increase else soft)
    report["zero_extent_markers"] = empty if len(empty) < 33 else dict(count=len(empty), sha256=hashlib.sha256(canon(empty)).hexdigest())
    return report


class Admission(Billing):
    def run_checked(self, name, argv, env, pre):
        sock, child = socket.socketpair()
        sock.settimeout(45)
        scope = name + ".scope"
        proc = None
        held = False
        try:
            with child:
                proc = subprocess.Popen(
                    argv + ["--channel", str(child.fileno())],
                    pass_fds=(9, child.fileno()),
                    stdin=subprocess.DEVNULL,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    env=env,
                )
            check(sock.recv(8) == b"READY", "scope handshake")
            self.m.RefUnit(scope)
            held = True
            b = self.fetch(scope)
            check(b["unit"] == scope and b["state"] == "active" and b["accounting"], "accounting")
            admitted = pre(b)
            if admitted:
                sock.sendall(b"GO")
            else:
                sock.shutdown(socket.SHUT_WR)
            out, err = proc.communicate()
            a = self.fetch(scope)
            check(b["invocation"] == a["invocation"] and a["unit"] == scope, "terminal")
            return admitted, dict(before=b, after=a, exit=proc.returncode,
                                  stdout=out.decode(errors="replace"), stderr=err.decode(errors="replace"))
        finally:
            sock.close()
            if proc is not None and proc.returncode is None:
                proc.communicate()
            if held:
                self.m.UnrefUnit(scope)

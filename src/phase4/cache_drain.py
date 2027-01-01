"""Owned-input per-CPU page-cache drain and mincore() verification helper."""
import os, stat, sys
from pathlib import Path as P
sys.path.insert(0, str(P(__file__).resolve().parent))
from common import *
from cold import resident


def local_drain(files, inputs, cpus):
    verify(9)
    prior = os.sched_getaffinity(0)
    result = []
    try:
        for path in files:
            f = P(path)
            check(f == f.resolve(strict=True) and tuple(inputs[path]) == key(f.lstat()), "input mismatch")
            fd = os.open(f, os.O_RDONLY | os.O_NOFOLLOW | os.O_CLOEXEC)
            try:
                a = os.fstat(fd)
                check(key(a) == tuple(inputs[path]) and a.st_nlink == 1 and a.st_uid == os.getuid() and stat.S_ISREG(a.st_mode), "owned")
                size = a.st_size
                seen = resident(fd, size)[1]
                for cpu in cpus:
                    if not seen:
                        break
                    os.sched_setaffinity(0, {cpu})
                    os.fsync(fd)
                    os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
                    after = resident(fd, size)[1]
                    result.append(dict(path=path, cpu=cpu, before=seen, after=after))
                    seen = after
                check(key(os.fstat(fd)) == tuple(inputs[path]) == key(f.lstat()), "stability")
            finally:
                os.close(fd)
    finally:
        os.sched_setaffinity(0, prior)
    return result

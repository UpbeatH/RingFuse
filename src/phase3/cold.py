"""Cold page-cache proof via POSIX DONTNEED + PROT_NONE mmap + mincore() == 0."""
from pathlib import Path as P
import ctypes as c, os, stat, time
from boundary import verify, check

L = c.CDLL(None, use_errno=True)
L.mmap.argtypes = [c.c_void_p, c.c_size_t, c.c_int, c.c_int, c.c_int, c.c_longlong]
L.mmap.restype = c.c_void_p
L.mincore.argtypes = [c.c_void_p, c.c_size_t, c.POINTER(c.c_ubyte)]
L.munmap.argtypes = [c.c_void_p, c.c_size_t]
PAGESIZE = os.sysconf("SC_PAGESIZE") if hasattr(os, "sysconf") else 4096


def sysok(v):
    if v:
        e = c.get_errno()
        raise OSError(e, os.strerror(e))


def key(s):
    return (s.st_dev, s.st_ino, s.st_size, s.st_ctime_ns, s.st_mtime_ns)


def resident(fd, n):
    check(n > 0, "empty file")
    # PROT_NONE = 0, MAP_SHARED = 1: inspects kernel page cache residency without faulting pages in.
    count = (n + PAGESIZE - 1) // PAGESIZE
    vec = (c.c_ubyte * count)()
    ptr = L.mmap(None, n, 0, 1, fd, 0)
    sysok(ptr == c.c_void_p(-1).value)
    try:
        sysok(L.mincore(ptr, n, vec))
        return count, sum(x & 1 for x in vec)
    finally:
        sysok(L.munmap(ptr, n))


def arm(files, expected):
    """fsync + POSIX_FADV_DONTNEED + mincore() zero-resident-page check on every input file."""
    verify(int(os.environ["R01_LEASE_FD"]))
    check(files and len(files) == len(set(files)) and set(expected) == set(files), "set mismatch")
    handles = {}
    keys = set()
    receipt = dict(
        prot_none=True,
        page_bytes=PAGESIZE,
        begin_ns=time.time_ns(),
        cold_attempts=1,
        files=[],
        errors=[],
        total_resident_pages=0,
        status="REJECT",
    )
    try:
        for name in files:
            p = P(name)
            check(p == p.resolve(strict=True) and p.is_absolute(), "alias")
            f = os.open(p, os.O_RDONLY | os.O_NOFOLLOW | os.O_CLOEXEC)
            handles[name] = f
            s = os.fstat(f)
            check(stat.S_ISREG(s.st_mode) and s.st_uid == os.getuid() and s.st_nlink == 1, "not an owned file")
            check(tuple(expected[name]) == key(s) == key(p.lstat()) and key(s)[:2] not in keys, "changed")
            keys.add(key(s)[:2])
            os.fsync(f)
        for f in handles.values():
            os.posix_fadvise(f, 0, 0, os.POSIX_FADV_DONTNEED)
        for name, f in handles.items():
            pages, hits = resident(f, os.fstat(f).st_size)
            check(key(os.fstat(f)) == key(os.lstat(name)) == tuple(expected[name]), "unstable")
            receipt["files"].append(dict(path=name, pages=pages, resident=hits, stat=expected[name]))
            receipt["total_resident_pages"] += hits
        if not receipt["total_resident_pages"] and len(receipt["files"]) == len(files):
            receipt["status"] = "PASS_MINCORE_ZERO"
    except Exception as err:
        receipt["errors"].append(repr(err))
    finally:
        for f in handles.values():
            os.close(f)
        receipt["end_ns"] = time.time_ns()
    return receipt

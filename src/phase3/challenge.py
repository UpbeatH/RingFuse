"""Standalone post-seal task generation and SHA-256 archive inventory."""
from pathlib import Path as P
import hashlib, json, math, os, random, stat, time
from boundary import verify, check


def digest(p):
    before = p.lstat()
    check(stat.S_ISREG(before.st_mode) and before.st_nlink == 1, "non-regular or alias")
    h = hashlib.sha256()
    with os.fdopen(os.open(p, os.O_RDONLY | os.O_NOFOLLOW), "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    after = p.lstat()
    check(all(getattr(before, k) == getattr(after, k) for k in ["st_dev", "st_ino", "st_size", "st_mtime_ns", "st_ctime_ns"]),
          "unstable")
    return dict(bytes=before.st_size, blocks512=before.st_blocks, sha256=h.hexdigest())


def save(p, obj):
    with p.open("x") as f:
        json.dump(obj, f, allow_nan=False, separators=(",", ":"), sort_keys=True)
        f.write("\n")
        f.flush()
        os.fsync(f.fileno())
    fd = os.open(p.parent, os.O_DIRECTORY | os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)
    return digest(p)["sha256"]


def inventory(root):
    check(root == root.resolve(strict=True) and root.is_dir(), "canonical directory")
    files = {}

    def visit(parent):
        for p in sorted(parent.iterdir()):
            if stat.S_ISDIR(p.lstat().st_mode):
                visit(p)
            else:
                files[str(p)] = digest(p)

    visit(root)
    check(files and all(v["bytes"] for v in files.values()), "empty artifact")
    return dict(
        path=str(root),
        files=files,
        total_bytes=sum(x["bytes"] for x in files.values()),
        disk_bytes=sum(512 * x["blocks512"] for x in files.values()),
    )


def seal(out, roots):
    check(len(roots) > 0 and len(roots) == len(set(roots)), "duplicate")
    check(not any(p in out.resolve().parents for p in roots), "receipt inside archive")
    items = [inventory(p) for p in roots]
    check(len(set().union(*(set(x["files"]) for x in items))) == sum(len(x["files"]) for x in items), "overlapping archives")
    return save(out, dict(archives=items, sealed_ns=time.time_ns()))


def bound(p, expected):
    check(digest(p)["sha256"] == expected, "pin mismatch")
    raw = json.loads(p.read_bytes())
    check(digest(p)["sha256"] == expected, "changed pin")
    return raw

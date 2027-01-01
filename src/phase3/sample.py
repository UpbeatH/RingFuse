"""3D subcube calibration sampler over external Nyx (binary32) and Runko (HDF5 flds_2500.h5) snapshots."""
from pathlib import Path as P
import ctypes as c, itertools, os, random, stat, sys, time
sys.path.insert(0, str(P(__file__).resolve().parent))
from boundary import ROOT, check, verify, check_run
from challenge import digest, save
from cold import key

CORPUS = P(os.environ.get("RINGFUSE_CORPUS_DIR", str(ROOT / "datasets")))
stage = ROOT / "scratch" / "g1cal"


def fields(domain):
    if domain == "Nyx":
        paths = [CORPUS / "nyx" / "raw" / f"velocity_{v}.f32" for v in "xyz"]
        for p in paths:
            check(p.stat().st_size == (512 ** 3) * 4, "Nyx length")
        return [(p, 0) for p in paths]
    check(domain == "Runko", "domain")
    h = c.CDLL("libhdf5_serial.so")
    for s in ("H5Fopen", "H5Dopen2", "H5Dget_space", "H5Dget_type", "H5Dget_create_plist", "H5Dget_offset", "H5Dget_storage_size"):
        getattr(h, s).restype = c.c_longlong
    path = CORPUS / "runko" / "flds_2500.h5"
    check(path.resolve(strict=True) == path and path.is_file(), "Runko path")
    f = c.c_longlong(h.H5Fopen(os.fsencode(path), 0, 0))
    check(f.value >= 0, "h5")
    parts = []
    for field in [b"/bx", b"/by", b"/bz"]:
        d = c.c_longlong(h.H5Dopen2(f, field, 0))
        check(d.value >= 0, "missing")
        sp = c.c_longlong(h.H5Dget_space(d))
        ty = c.c_longlong(h.H5Dget_type(d))
        pl = c.c_longlong(h.H5Dget_create_plist(d))
        dims = (c.c_uint64 * 32)()
        check(h.H5Sget_simple_extent_dims(sp, dims, None) == 1 and dims[0] == 640 ** 3, "dimensions")
        check(h.H5Tequal(ty, c.c_longlong.in_dll(h, "H5T_IEEE_F32LE_g")) == 1, "float32 little endian")
        check(h.H5Pget_layout(pl) == 1 and h.H5Pget_nfilters(pl) == 0 and h.H5Pget_external_count(pl) == 0, "noncontiguous")
        size = h.H5Dget_storage_size(d)
        off = h.H5Dget_offset(d)
        check(size == 4 * (640 ** 3) and 0 < off <= path.stat().st_size - size, "extent")
        parts.append((path, off))
        check(all(x == 0 for x in [h.H5Pclose(pl), h.H5Tclose(ty), h.H5Sclose(sp), h.H5Dclose(d)]), "close")
    check(h.H5Fclose(f) == 0 and all(abs(x[1] - y[1]) >= size for x, y in itertools.combinations(parts, 2)), "overlap")
    return parts


def specs(domain):
    n = {"Nyx": 512, "Runko": 640}[domain]
    m = n // 128
    rng = random.Random(17)
    return [[128 * rng.randrange(t * m // 2, (t + 1) * m // 2) for t in bits] for bits in itertools.product([0, 1], repeat=3)]

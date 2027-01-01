"""Canonical JSON encoder and scope receipt audit helpers."""
from pathlib import Path as P
import hashlib, json

here = P(__file__).resolve().parent


def read(p):
    return json.loads((here / p).read_bytes())


def sha(p):
    return hashlib.sha256((here / p).read_bytes()).hexdigest()


def canon(x):
    return (json.dumps(x, separators=(",", ":"), sort_keys=True, allow_nan=False) + "\n").encode()

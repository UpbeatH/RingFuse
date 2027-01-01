"""Frozen Phase-8 equal-concurrency recipe builders and query configurations."""
from common8 import *

p5bin = ROOT / "build/p5"
qpet = ROOT / "build/vendor/qpet-b/test/hpez"
lap = src.parent / "phase5/laplace.ini"
modes = {"S5": 5, "S5r": 15, "S6": 6, "GR": 9, "RAW": 10}
accel = {"S2", "S3", "S7", "S5r"}
unitdir = ROOT / "out/p8/unit"


def onlykeys(files):
    return {k: v["key"] for k, v in files.items()}


def dims(plan, label):
    if label == "Unit":
        return 128, 0, 0.001
    d = label.split("-")[0]
    a = plan["inputs"][d]
    return a["n"], int(d == "Runko"), a["tier_eb"]

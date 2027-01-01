#!/usr/bin/env python3
# -*- coding: utf-8 -*-
r"""
Single-Column Vector Figure Generator for RingFuse (PVLDB).
Reads measurement summaries from figures/fair3d_plotted_metrics.json (or raw result directories
if RP3_SEALED_DIR and RP3_PHASE8_DIR are provided) and emits vector PDF + 300-DPI PNG figures
with TrueType Type-42 outlines (zero Type-3 fonts), bottom subcaptions, and unified color palette.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import statistics
import tempfile as _tempfile
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib as mpl
import matplotlib.patches as patches
import matplotlib.pyplot as plt
import matplotlib.ticker
from matplotlib import font_manager as _fm
import numpy as np
try:
    import pymupdf
except ImportError:
    pymupdf = None

FIG_DIR = Path(__file__).resolve().parent
SEALED_DIR = Path(os.environ.get("RP3_SEALED_DIR", str(FIG_DIR.parent / "results" / "raw_stage0")))
PHASE8_DIR = Path(os.environ.get("RP3_PHASE8_DIR", str(FIG_DIR.parent / "results" / "raw_equal_io")))
CACHE_JSON = FIG_DIR / "fair3d_plotted_metrics.json"

# ==== Globally Locked Semantic Palette ====
INK = "#0F172A"
INK_MID = "#334155"
INK_MUTED = "#64748B"
BORDER_NEUT = "#CBD5E1"
BORDER_PHYS = "#94A3B8"

# 1. RingFuse Family (Emerald / Teal)
C_RF = "#0F766E"
C_RF_DARK = "#115E59"
C_RF_MID = "#14B8A6"
C_RF_LIGHT = "#5EEAD4"
C_RF_TINT = "#CCFBF1"
C_RF_SOFT = "#F0FDFA"

# 2. Lossless & Raw Baselines (Steel Blue & Slate)
C_BLUE = "#2563EB"
C_BLUE_DARK = "#1D4ED8"
C_BLUE_BAR = "#93C5FD"
C_BLUE_TINT = "#DBEAFE"

C_SLATE = "#64748B"
C_SLATE_DARK = "#334155"
C_SLATE_BAR = "#CBD5E1"
C_SLATE_TINT = "#F1F5F9"

# 3. Lossy / QoI / Contract Violations (Amber & Coral)
C_AMBER = "#D97706"
C_AMBER_DARK = "#B45309"
C_AMBER_BAR = "#FCD34D"
C_AMBER_TINT = "#FEF3C7"

C_CORAL = "#E11D48"
C_CORAL_DARK = "#BE123C"
C_CORAL_BAR = "#FDA4AF"
C_CORAL_TINT = "#FFE4E6"

C_PURPLE = "#7C3AED"
C_PURPLE_DARK = "#5B21B6"


def _find_miktex_otf_dirs() -> Path:
    candidates = [
        Path.home() / "AppData" / "Local" / "Programs" / "MiKTeX" / "fonts" / "opentype" / "public",
        Path(r"C:\Program Files\MiKTeX\fonts\opentype\public"),
        Path("/usr/share/texlive/texmf-dist/fonts/opentype/public"),
        Path("/usr/share/fonts/opentype"),
    ]
    for c in candidates:
        if c.exists():
            return c
    return candidates[0]


_OTF_ROOT = _find_miktex_otf_dirs()
_LIB_DIR = _OTF_ROOT / "libertine"
_INC_DIR = _OTF_ROOT / "inconsolata"


def _ensure_clean_ttf(otf_path: Path, ttf_cache_dir: Path) -> Path:
    ttf_cache_dir.mkdir(parents=True, exist_ok=True)
    out_ttf = ttf_cache_dir / (otf_path.stem + ".ttf")
    if out_ttf.exists() and out_ttf.stat().st_size > 10000:
        return out_ttf
    from fontTools.ttLib import TTFont, newTable
    from fontTools.pens.cu2quPen import Cu2QuPen
    from fontTools.pens.ttGlyphPen import TTGlyphPen

    font = TTFont(str(otf_path))
    glyph_order = font.getGlyphOrder()
    glyph_set = font.getGlyphSet()
    glyf_glyphs = {}
    for gname in glyph_order:
        tt_pen = TTGlyphPen(glyph_set)
        cu2qu_pen = Cu2QuPen(tt_pen, max_err=1.0, reverse_direction=True)
        glyph_set[gname].draw(cu2qu_pen)
        glyf_glyphs[gname] = tt_pen.glyph()
    for drop in ("CFF ", "CFF2", "VORG", "TeX ", "FFTM", "MATH"):
        if drop in font:
            del font[drop]
    font.sfntVersion = "\x00\x01\x00\x00"
    glyf = newTable("glyf")
    glyf.glyphs = glyf_glyphs
    glyf.glyphOrder = glyph_order
    font["glyf"] = glyf
    font["loca"] = newTable("loca")
    maxp = newTable("maxp")
    maxp.tableVersion = 0x00010000
    maxp.numGlyphs = len(glyph_order)
    maxp.maxZones = 1
    maxp.maxTwilightPoints = 0
    maxp.maxStorage = 0
    maxp.maxFunctionDefs = 0
    maxp.maxInstructionDefs = 0
    maxp.maxStackElements = 0
    maxp.maxSizeOfInstructions = 0
    font["maxp"] = maxp
    font["post"].formatType = 2.0
    font["post"].extraNames = []
    font["post"].mapping = {}
    font.save(str(out_ttf))
    return out_ttf


_TTF_CACHE = Path(_tempfile.gettempdir()) / "ringfuse_clean_ttfs_v1"
for _fn in (
    "LinBiolinum_R.otf",
    "LinBiolinum_RB.otf",
    "LinBiolinum_RI.otf",
    "LinBiolinum_RBO.otf",
    "LinLibertine_R.otf",
    "LinLibertine_RB.otf",
    "LinLibertine_RI.otf",
    "LinLibertine_RBI.otf",
):
    _fp = _LIB_DIR / _fn
    if _fp.exists():
        _fm.fontManager.addfont(str(_ensure_clean_ttf(_fp, _TTF_CACHE)))
for _fn in ("Inconsolatazi4-Regular.otf", "Inconsolatazi4-Bold.otf"):
    _fp = _INC_DIR / _fn
    if _fp.exists():
        _fm.fontManager.addfont(str(_ensure_clean_ttf(_fp, _TTF_CACHE)))

mpl.rcParams.update({
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "svg.fonttype": "none",
    "font.family": "serif",
    "font.serif": ["Linux Libertine O", "DejaVu Serif"],
    "mathtext.fontset": "custom",
    "mathtext.rm": "Linux Libertine O",
    "mathtext.it": "Linux Libertine O:italic",
    "mathtext.bf": "Linux Libertine O:bold",
    "mathtext.cal": "Linux Libertine O:italic",
    "font.size": 7.6,
    "axes.labelsize": 7.4,
    "xtick.labelsize": 6.7,
    "ytick.labelsize": 6.7,
    "legend.fontsize": 6.1,
    "axes.linewidth": 0.70,
    "axes.spines.top": False,
    "axes.spines.right": False,
})


def _clean_verify_and_rasterize_pdf(pdf_path: Path, dpi: int = 300) -> None:
    doc = pymupdf.open(str(pdf_path))
    for page in doc:
        for f in page.get_fonts(full=True):
            if "Type3" in str(f[1]):
                doc.close()
                raise RuntimeError(f"Type-3 bitmap font detected in {pdf_path}: {f}")
    doc.set_metadata({"author": "", "title": "", "subject": "", "keywords": "", "creator": "", "producer": ""})
    png_path = pdf_path.with_suffix(".png")
    doc[0].get_pixmap(dpi=dpi).save(str(png_path))
    tmp = pdf_path.with_suffix(".clean.pdf")
    doc.save(str(tmp), garbage=4, deflate=True)
    doc.close()
    tmp.replace(pdf_path)
    print(f"[OK] {pdf_path.name}: {pdf_path.stat().st_size} B (PNG preview generated, 0 Type-3 fonts)")


def _med(x):
    if x is None:
        return None
    if isinstance(x, dict):
        return x.get("median")
    if isinstance(x, list):
        vals = [v for v in x if isinstance(v, (int, float))]
        return statistics.median(vals) if vals else None
    if isinstance(x, (int, float)):
        return x
    return None


def _sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def load_sealed_metrics(mode: str = "auto") -> dict:
    mt_path = SEALED_DIR / "RP3_FINAL_FAIR3D_PACKAGE" / "MASTER_TABLES.json"
    cal_path = SEALED_DIR / "phase3" / "CAL_ESTIMATES.tsv"
    sum_path = SEALED_DIR / "SUMMARY.json"
    p8_path = PHASE8_DIR / "IOEQ_TABLES.json"
    if mode == "cache":
        if not CACHE_JSON.exists():
            raise FileNotFoundError(f"Requested --mode cache, but {CACHE_JSON} does not exist")
        print(f"[INPUT] mode=cache file={CACHE_JSON.name} sha256={_sha256_file(CACHE_JSON)}")
        return json.loads(CACHE_JSON.read_text(encoding="utf-8"))
    if mode == "raw" and not (mt_path.exists() and p8_path.exists()):
        raise FileNotFoundError(f"Requested --mode raw, but raw tables not found under {SEALED_DIR} and {PHASE8_DIR}")
    if not (mt_path.exists() and p8_path.exists()) and CACHE_JSON.exists():
        print(f"[INPUT] mode=auto(cache) file={CACHE_JSON.name} sha256={_sha256_file(CACHE_JSON)}")
        return json.loads(CACHE_JSON.read_text(encoding="utf-8"))
    print(f"[INPUT] mode={mode}(raw) master_sha256={_sha256_file(mt_path)} ioeq_sha256={_sha256_file(p8_path)}")

    mt = json.loads(mt_path.read_text(encoding="utf-8"))
    sm = json.loads(sum_path.read_text(encoding="utf-8"))
    p8_raw = json.loads(p8_path.read_text(encoding="utf-8"))

    # 1. Phase 3 calibration curve at 5% selectivity
    cal5 = {"Nyx": [], "Runko": []}
    with open(cal_path, encoding="utf-8") as f:
        for row in csv.DictReader(f, delimiter="\t"):
            if int(row["rate_pct"]) == 5:
                fs = float(row["full_scan"])
                cal5[row["domain"]].append({
                    "slot": int(row["slot"]),
                    "eb": float(row["eb"]),
                    "base_frac": (float(row["base_read"]) + float(row["index_read"])) / fs,
                    "res_frac": float(row["residual_read"]) / fs,
                    "tot_frac": float(row["fraction"]),
                })
    for d in cal5:
        cal5[d].sort(key=lambda r: r["slot"])

    # 2. Phase 4 indexed lookup (retained for NFS, Six-Field 5.86 GiB, and E8 TwoTier-CPU)
    p4 = {}
    for r in mt["phase4"]["rows"]:
        v = r["values"]
        q = v["query_ns"]
        key = f"{r['domain']}|{r['series']}|{v['op']}|{v['pct']}|{v['arm']}"
        p4[key] = {
            "ms": q["median"] / 1e6,
            "lo_ms": q["lo"] / 1e6,
            "hi_ms": q["hi"] / 1e6,
            "arch_mib": v["deployment_bytes"] / (1024 ** 2),
            "req_mib": _med(v["requested_bytes"]) / (1024 ** 2),
            "fallbacks": v["fallbacks"],
        }

    # 3. Phase 5 indexed lookup
    p5 = {}
    for r in mt["phase5"]:
        key = f"{r['dataset']}|{r['batch']}|{r['contract']}|{r['arm']}|{r['pct']}|{r['cap_MiB']}|{r['threads']}"
        flips = 0
        if r.get("masks"):
            flips = int(statistics.median([m["FP"] + m["FN"] for m in r["masks"]]))
        int_max = {}
        for ik, iv in (r.get("integral_audit") or {}).items():
            int_max[ik] = iv.get("max_finite_rel", 0.0)
        p5[key] = {
            "ms": _med(r.get("cold_ms")),
            "arch_mib": (_med(r.get("archive_bytes")) or 0.0) / (1024 ** 2),
            "req_mib": (_med(r.get("requested_bytes")) or 0.0) / (1024 ** 2),
            "flips": flips,
            "outcome": r["outcome"],
            "int_rel": int_max,
        }

    # 4. Phase 6 DualZone M0 edge=16 (16^3 blocks used by RingFuse!)
    m0_16 = {"Nyx": {}, "Runko": {}}
    for s in sm["DualZone"]["m0"]["summaries"]:
        if s["edge"] == 16:
            m0_16[s["domain"]][str(s["bytes"])] = {
                "retained_pct": s["median_retained"] * 100.0,
                "geomean_ratio": s["geomean_ratio"],
            }

    # 5. Phase 8 (v183) Equal-Concurrency 20-core / depth=20 / 3-build lookup
    p8 = {}
    for tb in p8_raw["tables"]:
        for arm, av in tb["arms"].items():
            key = f"{tb['dataset']}|{tb['family']}|{tb['tag']}|{tb['pct']}|{tb['cap']}|{arm}"
            p8[key] = {
                "ms": av.get("ms"),
                "ms_ci95": av.get("ms_ci95"),
                "arch_mib": (_med(av.get("archive_bytes")) or 0.0) / (1024 ** 2),
                "req_mib": (_med(av.get("bytes_read")) or 0.0) / (1024 ** 2),
                "eff_mib_s": _med(av.get("effective_mib_s")),
                "paired_median": av.get("paired_median"),
                "paired_ci95": av.get("paired_median_ci95"),
                "status": av.get("status"),
            }

    # 6. Phase 8 3-tier EB sweep & Nyx QPET repair
    eb_sweep = {}
    qpet_nyx = {}
    qpet_1_ms, qpet_10_ms = [], []
    for row in p8_raw["accuracy"]:
        if row["group"] == "EB":
            eb_sweep[f"{row['arm']}|{row['ratio']}"] = {
                "flips": row["flips"],
                "flip_pct": row["flip_pct_of_true"],
                "arch_mib": row["archive_bytes"] / (1024 ** 2),
            }
        elif row["group"] == "QPET_FIX":
            if row["pct"] == 1:
                qpet_1_ms.append(row["parent_wall_ns"] / 1e6)
                qpet_nyx["1"] = {
                    "flips": row["flips"],
                    "flip_pct": row["flip_pct_of_true"],
                    "arch_mib": row["archive_bytes"] / (1024 ** 2),
                }
            elif row["pct"] == 10:
                qpet_10_ms.append(row["parent_wall_ns"] / 1e6)
                qpet_nyx["10"] = {
                    "flips": row["flips"],
                    "flip_pct": row["flip_pct_of_true"],
                    "arch_mib": row["archive_bytes"] / (1024 ** 2),
                }
    if qpet_1_ms:
        qpet_nyx["1"]["ms"] = statistics.median(qpet_1_ms)
    if qpet_10_ms:
        qpet_nyx["10"]["ms"] = statistics.median(qpet_10_ms)

    out = {"cal5": cal5, "p4": p4, "p5": p5, "m0_16": m0_16, "p8": p8, "eb_sweep": eb_sweep, "qpet_nyx": qpet_nyx}
    CACHE_JSON.write_text(json.dumps(out, indent=2), encoding="utf-8")
    return out


# ==============================================================================
# FIGURE 1: Empirical Motivation on True-3D Multi-GiB Fields (3.35 x 2.82 in)
# ==============================================================================
def build_fig1_motivation(data: dict) -> None:
    fig = plt.figure(figsize=(3.35, 3.00))
    ax_a = fig.add_axes([0.145, 0.605, 0.345, 0.310])
    ax_b = fig.add_axes([0.630, 0.605, 0.345, 0.310])
    ax_c = fig.add_axes([0.145, 0.160, 0.830, 0.268])

    # ---- (a) Same-Dataset (Nyx 512^3, 1% Sel.) 3-Tier Error-Bound Flip Sweep ----
    eb = data["eb_sweep"]
    methods = ["QPET", "HSZ", "SZ3"]
    p_1e2 = [eb[f"{m}|1e-2"]["flip_pct"] for m in methods]
    p_1e3 = [eb[f"{m}|1e-3"]["flip_pct"] for m in methods]
    p_1e4 = [eb[f"{m}|1e-4"]["flip_pct"] for m in methods]

    xa = np.arange(len(methods))
    bw = 0.25
    ax_a.bar(xa - bw, p_1e2, width=bw, color=C_CORAL_BAR, edgecolor=C_CORAL_DARK, linewidth=0.50, hatch="\\\\", label="$10^{-2}$")
    ax_a.bar(xa, p_1e3, width=bw, color=C_AMBER_BAR, edgecolor=INK, linewidth=0.50, hatch="//", label="$10^{-3}$")
    ax_a.bar(xa + bw, p_1e4, width=bw, color=C_BLUE_BAR, edgecolor=C_BLUE_DARK, linewidth=0.50, label="$10^{-4}$")
    ax_a.set_yscale("log")
    ax_a.set_ylim(0.3, 3800.0)
    ax_a.set_yticks([1, 10, 100, 1000])
    ax_a.get_yaxis().set_major_formatter(matplotlib.ticker.FuncFormatter(lambda y, _: f"{int(y)}%"))
    ax_a.set_ylabel("Flips / True Hits", labelpad=1.5, fontsize=7.2)
    ax_a.set_xticks(xa)
    ax_a.set_xticklabels(methods, fontsize=6.5)
    ax_a.grid(axis="y", linestyle=":", color=BORDER_NEUT, alpha=0.85)
    ax_a.set_axisbelow(True)
    ax_a.text(1.88, 1300.0, "RingFuse: 0%", ha="center", va="center", fontsize=5.8,
              color=C_RF_DARK, fontweight="bold",
              bbox=dict(boxstyle="round,pad=0.11", facecolor=C_RF_SOFT, edgecolor=C_RF, linewidth=0.45))
    ax_a.legend(loc="upper left", bbox_to_anchor=(-0.10, 1.27), ncol=3, frameon=True,
                facecolor="white", edgecolor=BORDER_NEUT, fontsize=5.8, handlelength=0.75,
                handletextpad=0.20, columnspacing=0.32, borderpad=0.10)
    ax_a.text(0.5, -0.28, "(a) Nyx 1% Flips vs. EB", transform=ax_a.transAxes,
              ha="center", va="top", fontsize=7.2, color=INK)

    # ---- (b) Two-Tier Read Volume Relative to Lossless FPcompress Scan (5% Sel.) ----
    cal_nyx = data["cal5"]["Nyx"]
    cal_rk = data["cal5"]["Runko"]
    slots = np.array([r["slot"] for r in cal_rk])
    rk_tot = np.array([r["tot_frac"] for r in cal_rk])
    rk_base = np.array([r["base_frac"] for r in cal_rk])
    nyx_tot = np.array([r["tot_frac"] for r in cal_nyx])

    ax_b.axhline(1.0, color=C_BLUE_DARK, linestyle="--", linewidth=0.80, zorder=2)
    ax_b.plot(slots, nyx_tot, marker="s", markersize=3.2, linewidth=1.05, color=C_CORAL_DARK, label="Nyx Tot.")
    ax_b.plot(slots, rk_tot, marker="o", markersize=3.2, linewidth=1.05, color=C_AMBER_DARK, label="Runko Tot.")
    ax_b.plot(slots, rk_base, marker="^", markersize=2.7, linewidth=0.85, linestyle=":", color=C_SLATE_DARK, label="Runko Base")
    ax_b.scatter([1, 3], [nyx_tot[0], rk_tot[2]], s=22, facecolors="none", edgecolors=C_RF_DARK, linewidths=0.95, zorder=5)
    ax_b.text(3.0, 0.56, "0.67x min", ha="center", va="top", fontsize=5.8, color=C_AMBER_DARK, fontweight="bold")
    ax_b.text(1.55, 1.03, "1.0x FPc scan", ha="left", va="bottom", fontsize=5.7, color=C_BLUE_DARK)
    ax_b.set_xlim(0.7, 5.3)
    ax_b.set_ylim(0.0, 1.34)
    ax_b.set_xticks([1, 2, 3, 4, 5])
    ax_b.set_xticklabels(["T1", "T2", "T3", "T4", "T5"], fontsize=6.5)
    ax_b.set_yticks([0.0, 0.5, 1.0])
    ax_b.get_yaxis().set_major_formatter(matplotlib.ticker.FuncFormatter(lambda y, _: f"{y:g}x"))
    ax_b.set_ylabel("Read / Full Scan", labelpad=1.5, fontsize=7.2)
    ax_b.grid(axis="y", linestyle=":", color=BORDER_NEUT, alpha=0.85)
    ax_b.set_axisbelow(True)
    ax_b.legend(loc="upper left", bbox_to_anchor=(-0.10, 1.27), ncol=2, frameon=True,
                facecolor="white", edgecolor=BORDER_NEUT, fontsize=5.7, handlelength=0.80,
                handletextpad=0.20, columnspacing=0.32, borderpad=0.10)
    ax_b.text(0.5, -0.28, "(b) Two-Tier Read Bytes (5%)", transform=ax_b.transAxes,
              ha="center", va="top", fontsize=7.2, color=INK)

    # ---- (c) Controlled Certificate Ablation (24 B CompRange vs 72 B GradCert, 20-Way Equal I/O) ----
    p8 = data["p8"]
    cats = ["Nyx Read\n(1.50 GiB)", "Runko Read\n(2.93 GiB)", "Nyx Time\n(20-Way I/O)", "Runko Time\n(20-Way I/O)"]
    raw_ref = [
        p8["Nyx|U|strain|1|192|RAW"]["req_mib"],
        p8["Runko|U|strain|1|256|RAW"]["req_mib"],
        p8["Nyx|U|strain|1|192|RAW"]["ms"],
        p8["Runko|U|strain|1|256|RAW"]["ms"],
    ]
    gr_vals = [
        p8["Nyx|U|strain|1|192|GR"]["req_mib"] / raw_ref[0],
        p8["Runko|U|strain|1|256|GR"]["req_mib"] / raw_ref[1],
        p8["Nyx|U|strain|1|192|GR"]["ms"] / raw_ref[2],
        p8["Runko|U|strain|1|256|GR"]["ms"] / raw_ref[3],
    ]
    xc = np.arange(4)
    bw_c = 0.30
    ax_c.axhline(1.0, color=INK_MUTED, linestyle="--", linewidth=0.70, zorder=1)
    ax_c.bar(xc - bw_c / 2, [1.0, 1.0, 1.0, 1.0], width=bw_c, color=C_SLATE_BAR, edgecolor=INK, linewidth=0.55, hatch="\\\\", label="24 B CompRange")
    ax_c.bar(xc + bw_c / 2, gr_vals, width=bw_c, color=C_RF, edgecolor=INK, linewidth=0.58, label="72 B RF-GradCert")
    ann_gr = ["320M", "844M", "225ms", "474ms"]
    for i, (gv, txt) in enumerate(zip(gr_vals, ann_gr)):
        ax_c.text(xc[i] + bw_c / 2, gv + 0.04, txt, ha="center", va="bottom", fontsize=5.9, color=C_RF_DARK, fontweight="bold")
    ax_c.set_ylim(0.0, 1.28)
    ax_c.set_yticks([0.0, 0.5, 1.0])
    ax_c.get_yaxis().set_major_formatter(matplotlib.ticker.FuncFormatter(lambda y, _: f"{y:g}x"))
    ax_c.set_ylabel("Ratio vs. 24 B", labelpad=2.0, fontsize=7.2)
    ax_c.set_xticks(xc)
    ax_c.set_xticklabels(cats, fontsize=6.3)
    ax_c.axvline(1.5, color=BORDER_PHYS, linestyle=":", linewidth=0.75)
    ax_c.grid(axis="y", linestyle=":", color=BORDER_NEUT, alpha=0.85)
    ax_c.set_axisbelow(True)
    ax_c.legend(loc="upper right", ncol=2, frameon=True, facecolor="white", edgecolor=BORDER_NEUT,
                fontsize=6.0, handlelength=0.85, handletextpad=0.22, columnspacing=0.45, borderpad=0.11)
    fig.text(0.50, 0.008, "(c) Certificate Ablation on Undeclared 1% Strain (Same 20-Core Reader)", ha="center", va="bottom", fontsize=6.6, color=INK)

    out_pdf = FIG_DIR / "mot_rp3_empirical_motivation.pdf"
    fig.savefig(out_pdf, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)
    _clean_verify_and_rasterize_pdf(out_pdf)


# ==============================================================================
# FIGURE 3: SignCert Outward Interval Mechanism Schematic (3.35 x 1.84 in)
# ==============================================================================
def build_fig3_signcert_mech() -> None:
    fig = plt.figure(figsize=(3.35, 1.94))
    ax1 = fig.add_axes([0.135, 0.195, 0.840, 0.585])

    x = np.linspace(0.0, 3.0, 450)
    q_ref = 0.88 * np.tanh(1.85 * (x - 1.5))
    q_hat = q_ref + 0.095 * np.sin(6.8 * x) * np.exp(-0.7 * (x - 1.5) ** 2)
    rad = 0.155 + 0.035 * np.abs(np.gradient(q_hat, x))
    q_lo = q_hat - rad
    q_hi = q_hat + rad

    block_bounds = [
        (0.0, 1.0, "Pruned\n(State 00)", C_SLATE_TINT, C_SLATE_DARK, 0.86),
        (1.0, 2.0, "Mixed (State 01)\n$[Q_{\\mathrm{lo}}, Q_{\\mathrm{hi}}]$", C_AMBER_TINT, C_AMBER_DARK, 1.08),
        (2.0, 3.0, "All-Hit\n(State 11)", C_RF_TINT, C_RF_DARK, 0.22),
    ]
    for x0, x1, lbl, fcol, tcol, ypos in block_bounds:
        ax1.add_patch(patches.Rectangle((x0, -1.18), x1 - x0, 2.80, linewidth=0.65,
                                        edgecolor=BORDER_NEUT, facecolor=fcol, zorder=0))
        ax1.text(0.5 * (x0 + x1), ypos, lbl, ha="center", va="center", fontsize=6.45, color=tcol, fontweight="bold")

    ax1.axhline(0.0, color=INK, linewidth=0.80, zorder=2)
    ax1.fill_between(x, q_lo, q_hi, color=C_CORAL, alpha=0.16, zorder=2, label="Outward $[Q_{\\mathrm{lo}}, Q_{\\mathrm{hi}}]$")
    amb_mask = (q_lo <= 0.0) & (0.0 <= q_hi)
    ax1.fill_between(x, -0.24, 0.24, where=amb_mask, color="none", edgecolor=C_CORAL_DARK,
                     hatch="//", linewidth=0.75, zorder=3, label="Exact Refine Band")
    ax1.plot(x, q_ref, color=C_RF_DARK, linewidth=1.25, zorder=4, label="Exact $\\mathrm{fl}_{64}(O) - \\tau$")
    ax1.plot(x, q_hat, color=C_BLUE_DARK, linestyle="--", linewidth=0.85, zorder=4, label="Approx. Base / FP32")

    ax1.set_xlim(0.0, 3.0)
    ax1.set_ylim(-1.18, 1.62)
    ax1.set_xticks([0.5, 1.5, 2.5])
    ax1.set_xticklabels(["Block $B_0$", "Block $B_1$", "Block $B_2$"], fontsize=6.7)
    ax1.set_yticks([-1.0, 0.0, 1.0])
    ax1.set_ylabel("Shifted Value $O(s) - \\tau$", labelpad=1.5, fontsize=7.3)
    ax1.legend(loc="lower center", bbox_to_anchor=(0.50, 1.03), ncol=2, frameon=True,
               facecolor="white", edgecolor=BORDER_NEUT, fontsize=6.1, handlelength=1.1,
               handletextpad=0.3, columnspacing=0.75, borderpad=0.16)

    out_pdf = FIG_DIR / "rp3_signcert_motivation_and_cliff.pdf"
    fig.savefig(out_pdf, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)
    _clean_verify_and_rasterize_pdf(out_pdf)


# ==============================================================================
# FIGURE 4: Known-Operator Selectivity Curves (v183 Equal-I/O, 0.1%..25%)
# ==============================================================================
def build_fig4_known_selectivity(data: dict) -> None:
    fig = plt.figure(figsize=(3.35, 2.66))
    ax_a = fig.add_axes([0.145, 0.220, 0.355, 0.585])
    ax_b = fig.add_axes([0.620, 0.220, 0.355, 0.585])

    p8 = data["p8"]
    rates = [0.1, 1, 5, 10, 25]
    x = np.arange(len(rates))

    series_spec = [
        ("S1", "Raw-CPU-Buf", C_SLATE, "s", ":", 0.90, -0.05),
        ("S3", "FPcompress-GPU", C_BLUE_DARK, "D", "-.", 1.05, 0.00),
        ("S1d", "Raw-CPU-Direct", C_PURPLE, "*", "--", 1.05, 0.00),
        ("S5", "RF-ExprHalo", C_RF_MID, "^", "-", 1.15, +0.05),
        ("S6", "RF-MatRefine", C_RF_DARK, "o", "-", 1.25, -0.05),
    ]

    for ax, dom, cap, cap_lbl in [
        (ax_a, "Nyx", 192, "(a) Nyx 512\u00b3 (192M Cap)"),
        (ax_b, "Runko", 256, "(b) Runko 640\u00b3 (256M Cap)"),
    ]:
        for arm, lbl, col, mk, ls, lw, dx in series_spec:
            ys = [p8[f"{dom}|K|known|{r}|{cap}|{arm}"]["ms"] for r in rates]
            ylo = [max(0.0, ys[i] - p8[f"{dom}|K|known|{r}|{cap}|{arm}"]["ms_ci95"][0]) for i, r in enumerate(rates)]
            yhi = [max(0.0, p8[f"{dom}|K|known|{r}|{cap}|{arm}"]["ms_ci95"][1] - ys[i]) for i, r in enumerate(rates)]
            eb = ax.errorbar(x + dx, ys, yerr=[ylo, yhi], label=lbl, color=col, marker=mk, markersize=2.7,
                             linestyle=ls, linewidth=lw, elinewidth=0.55, capsize=1.75, capthick=0.55)
            for bar_col in eb[2]:
                bar_col.set_alpha(0.72)
            for cap_line in eb[1]:
                cap_line.set_alpha(0.78)
        s7_rates = [1, 10]
        s7_x = np.array([1.06, 3.06])
        s7_y = [p8[f"{dom}|K|known|{r}|{cap}|S7"]["ms"] for r in s7_rates]
        s7_lo = [max(0.0, s7_y[i] - p8[f"{dom}|K|known|{r}|{cap}|S7"]["ms_ci95"][0]) for i, r in enumerate(s7_rates)]
        s7_hi = [max(0.0, p8[f"{dom}|K|known|{r}|{cap}|S7"]["ms_ci95"][1] - s7_y[i]) for i, r in enumerate(s7_rates)]
        ax.errorbar(s7_x, s7_y, yerr=[s7_lo, s7_hi], marker="P", markersize=3.4, linestyle="None",
                    color=C_AMBER_DARK, elinewidth=0.55, capsize=1.75, capthick=0.55, zorder=6, label="RF-TwoTier-GPU")
        if dom == "Runko":
            ax.annotate("7/9: 87\u201394 ms\n(2 fsync spikes)",
                        xy=(-0.05, 249.9), xytext=(-0.15, 390.0),
                        fontsize=5.15, color=C_RF_DARK, ha="left", va="center", linespacing=1.05,
                        arrowprops=dict(arrowstyle="-", color=C_RF_DARK, lw=0.45, alpha=0.75))

        ax.set_yscale("log")
        ax.set_ylim(45.0, 2200.0)
        ax.set_xlim(-0.28, 4.28)
        ax.set_yticks([50, 100, 200, 500, 1000, 2000])
        ax.get_yaxis().set_major_formatter(matplotlib.ticker.FuncFormatter(lambda y, _: f"{int(y)}"))
        ax.set_xticks(x)
        ax.set_xticklabels(["0.1", "1", "5", "10", "25"], fontsize=6.5)
        ax.set_xlabel("Nominal Selectivity (%)", labelpad=1.5, fontsize=6.9)
        ax.grid(axis="y", linestyle=":", color=BORDER_NEUT, alpha=0.85)
        ax.set_axisbelow(True)
        ax.text(0.5, -0.26, cap_lbl, transform=ax.transAxes, ha="center", va="top", fontsize=7.1, color=INK)

    ax_b.set_yticklabels([])
    ax_a.set_ylabel("Cold End-to-End Time (ms)", labelpad=1.5, fontsize=7.2)
    handles, labels = ax_a.get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.52, 0.995), ncol=3,
               frameon=True, facecolor="white", edgecolor=BORDER_NEUT, fontsize=5.85,
               handlelength=1.00, handletextpad=0.22, columnspacing=0.38, borderpad=0.13)

    out_pdf = FIG_DIR / "fig_rp3_known_selectivity.pdf"
    fig.savefig(out_pdf, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)
    _clean_verify_and_rasterize_pdf(out_pdf)


# ==============================================================================
# FIGURE 5: Post-Seal Unseen Operators (v183 Equal-I/O) & 16^3 Certificate Audit
# ==============================================================================
def build_fig5_unseen_and_m0(data: dict) -> None:
    fig = plt.figure(figsize=(3.35, 3.22))
    ax_a = fig.add_axes([0.140, 0.625, 0.835, 0.255])
    ax_b = fig.add_axes([0.140, 0.145, 0.835, 0.250])

    p8 = data["p8"]
    # ---- (a) Post-Seal Unseen Operators at 1% Selectivity (Equal 20-Way I/O) ----
    groups = [
        ("Nyx", 192, "projection", "Nyx\nProj."),
        ("Nyx", 192, "strain", "Nyx\nStrain"),
        ("Nyx", 192, "helicity", "Nyx\nHelic."),
        ("Runko", 256, "projection", "Runko\nProj."),
        ("Runko", 256, "strain", "Runko\nStrain"),
        ("Runko", 256, "helicity", "Runko\nHelic."),
    ]
    xg = np.arange(len(groups))
    bw = 0.165
    arms = [
        ("RAW", "24 B CompRange", C_SLATE_BAR, "\\\\"),
        ("S7", "RF-TwoTier-GPU", C_AMBER_BAR, "//"),
        ("S3", "FPcompress-GPU", C_BLUE_BAR, ".."),
        ("S1d", "Raw-CPU-Direct", C_PURPLE, ""),
        ("GR", "72 B RF-GradCert", C_RF, ""),
    ]
    for idx, (arm, lbl, col, ht) in enumerate(arms):
        ys = [p8[f"{dom}|U|{op}|1|{cap}|{arm}"]["ms"] / 1000.0 for dom, cap, op, _ in groups]
        offs = (idx - 2.0) * bw
        ax_a.bar(xg + offs, ys, width=bw, color=col, edgecolor=INK, linewidth=0.45, hatch=ht, label=lbl)

    ax_a.set_ylim(0.0, 1.38)
    ax_a.set_yticks([0.0, 0.4, 0.8, 1.2])
    ax_a.set_ylabel("Cold Time (s)", labelpad=1.5, fontsize=7.2)
    ax_a.set_xticks(xg)
    ax_a.set_xticklabels([g[3] for g in groups], fontsize=6.2)
    ax_a.axvline(2.5, color=BORDER_PHYS, linestyle=":", linewidth=0.75)
    ax_a.grid(axis="y", linestyle=":", color=BORDER_NEUT, alpha=0.85)
    ax_a.set_axisbelow(True)
    ax_a.legend(loc="upper center", bbox_to_anchor=(0.48, 1.38), ncol=3, frameon=True,
                facecolor="white", edgecolor=BORDER_NEUT, fontsize=5.6, handlelength=0.80,
                handletextpad=0.20, columnspacing=0.35, borderpad=0.11)
    ax_a.text(0.5, -0.37, "(a) Undeclared Derivatives at 1% Selectivity (Equal 20-Core I/O)", transform=ax_a.transAxes,
              ha="center", va="top", fontsize=7.0, color=INK)

    # ---- (b) Certificate Byte Budget on RingFuse's 16^3 Blocks (120 Pairs/Field) ----
    m0 = data["m0_16"]
    cert_bytes = ["24", "32", "34", "64", "72"]
    cert_lbls = ["24 B\nCompRange", "32 B\nQuad-8", "34 B\nQuad-8+", "64 B\nQuad-16", "72 B\nGradCert"]
    xb = np.arange(len(cert_bytes))
    bw_b = 0.32
    nyx_ret = [m0["Nyx"][b]["retained_pct"] for b in cert_bytes]
    rk_ret = [m0["Runko"][b]["retained_pct"] for b in cert_bytes]
    ax_b.bar(xb - bw_b / 2, nyx_ret, width=bw_b, color=C_RF, edgecolor=INK, linewidth=0.55, label="Nyx 16\u00b3 (120 pairs)")
    ax_b.bar(xb + bw_b / 2, rk_ret, width=bw_b, color=C_BLUE_BAR, edgecolor=C_BLUE_DARK, linewidth=0.55, hatch="//", label="Runko 16\u00b3 (120 pairs)")
    ax_b.text(0.0, 3.0, "0.0%", ha="center", va="bottom", fontsize=6.0, color=C_CORAL_DARK, fontweight="bold")
    ax_b.set_ylim(0.0, 95.0)
    ax_b.set_yticks([0, 25, 50, 75])
    ax_b.set_ylabel("Ideal Pruning (%)", labelpad=1.5, fontsize=7.2)
    ax_b.set_xticks(xb)
    ax_b.set_xticklabels(cert_lbls, fontsize=6.2)
    ax_b.grid(axis="y", linestyle=":", color=BORDER_NEUT, alpha=0.85)
    ax_b.set_axisbelow(True)
    ax_b.legend(loc="upper center", bbox_to_anchor=(0.48, 1.25), ncol=2, frameon=True,
                facecolor="white", edgecolor=BORDER_NEUT, fontsize=5.8, handlelength=0.85,
                handletextpad=0.22, columnspacing=0.50, borderpad=0.11)
    fig.text(0.51, 0.008, "(b) 16\u00b3-Block Certificate Granularity vs. Retained Ideal Pruning", ha="center", va="bottom", fontsize=6.8, color=INK)

    out_pdf = FIG_DIR / "fig_rp3_unseen_and_dualzone.pdf"
    fig.savefig(out_pdf, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)
    _clean_verify_and_rasterize_pdf(out_pdf)


# ==============================================================================
# FIGURE 6: 64 MiB Equal-I/O Out-of-Core Resilience & NFSv4.2 Crossover
# ==============================================================================
def build_fig6_extreme_ooc_nfs(data: dict) -> None:
    fig = plt.figure(figsize=(3.35, 2.72))
    ax_a = fig.add_axes([0.145, 0.240, 0.365, 0.565])
    ax_b = fig.add_axes([0.625, 0.240, 0.350, 0.565])

    p8 = data["p8"]
    p4 = data["p4"]
    # ---- (a) 64 MiB Cap (24x Nyx, 47x Runko) at 1% Selectivity (v183 Equal-I/O) ----
    regimes = ["Nyx 1.5G\n(64M, 24x)", "Runko 2.9G\n(64M, 47x)"]
    xr = np.arange(2)
    bw = 0.165
    arms_64 = [
        ("S1", "Raw-CPU-Buf", C_SLATE_BAR, "\\\\", [p8["Nyx|M|known|1|64|S1"]["ms"], p8["Runko|M|known|1|64|S1"]["ms"]]),
        ("S3", "FPc-GPU", C_BLUE_BAR, "..", [p8["Nyx|M|known|1|64|S3"]["ms"], p8["Runko|M|known|1|64|S3"]["ms"]]),
        ("GR", "RF-Grad (Str.)", C_RF_LIGHT, "", [p8["Nyx|Mp|strain|1|64|GR"]["ms"], p8["Runko|Mp|strain|1|64|GR"]["ms"]]),
        ("S5", "RF-ExprHalo", C_RF_MID, "", [p8["Nyx|M|known|1|64|S5"]["ms"], p8["Runko|M|known|1|64|S5"]["ms"]]),
        ("S6", "RF-MatRefine", C_RF_DARK, "", [p8["Nyx|M|known|1|64|S6"]["ms"], p8["Runko|M|known|1|64|S6"]["ms"]]),
    ]
    for idx, (arm, lbl, col, ht, vals) in enumerate(arms_64):
        offs = (idx - 2.0) * bw
        ax_a.bar(xr + offs, vals, width=bw, color=col, edgecolor=INK, linewidth=0.45, hatch=ht, label=lbl)
    ax_a.set_yscale("log")
    ax_a.set_ylim(85.0, 1800.0)
    ax_a.set_ylabel("Cold Time (ms)", labelpad=1.5, fontsize=7.2)
    ax_a.set_xticks(xr)
    ax_a.set_xticklabels(regimes, fontsize=6.0)
    ax_a.grid(axis="y", linestyle=":", color=BORDER_NEUT, alpha=0.85)
    ax_a.set_axisbelow(True)
    ax_a.text(0.5, -0.30, "(a) 64 MiB Cap (Equal I/O)", transform=ax_a.transAxes, ha="center", va="top", fontsize=7.0, color=INK)

    # ---- (b) Cold-Client 1 GbE NFSv4.2 Selectivity Crossover (Nyx & Runko, 1%..10%) ----
    nfs_rates = [1, 5, 10]
    xn = np.arange(len(nfs_rates))
    ax_b.plot(xn, [p4[f"Runko|nfs|known|{r}|E3"]["ms"] / 1000.0 for r in nfs_rates],
              marker="D", markersize=3.1, linestyle="-.", linewidth=1.05, color=C_BLUE_DARK, label="Runko FPc-GPU")
    ax_b.plot(xn, [p4[f"Runko|nfs|known|{r}|E5"]["ms"] / 1000.0 for r in nfs_rates],
              marker="^", markersize=3.2, linestyle="-", linewidth=1.15, color=C_RF_DARK, label="Runko RF-Expr")
    ax_b.plot(xn, [p4[f"Nyx|nfs|known|{r}|E3"]["ms"] / 1000.0 for r in nfs_rates],
              marker="s", markersize=2.8, linestyle=":", linewidth=0.95, color=C_SLATE_DARK, label="Nyx FPc-GPU")
    ax_b.plot(xn, [p4[f"Nyx|nfs|known|{r}|E5"]["ms"] / 1000.0 for r in nfs_rates],
              marker="o", markersize=2.9, linestyle="--", linewidth=1.00, color=C_RF_MID, label="Nyx RF-Expr")
    ax_b.set_ylim(0.0, 26.5)
    ax_b.set_xlim(-0.18, 2.18)
    ax_b.set_ylabel("1 GbE NFS Time (s)", labelpad=1.5, fontsize=7.2)
    ax_b.set_xticks(xn)
    ax_b.set_xticklabels(["1%", "5%", "10%"], fontsize=6.5)
    ax_b.set_xlabel("Target Selectivity", labelpad=1.5, fontsize=6.9)
    ax_b.grid(axis="y", linestyle=":", color=BORDER_NEUT, alpha=0.85)
    ax_b.set_axisbelow(True)
    ax_b.text(0.5, -0.30, "(b) 1 GbE NFSv4.2 Crossover", transform=ax_b.transAxes, ha="center", va="top", fontsize=7.0, color=INK)

    h1, l1 = ax_a.get_legend_handles_labels()
    fig.legend(h1, l1, loc="upper center", bbox_to_anchor=(0.52, 0.995),
               ncol=3, frameon=True, facecolor="white", edgecolor=BORDER_NEUT, fontsize=5.6,
               handlelength=0.88, handletextpad=0.22, columnspacing=0.36, borderpad=0.11)
    ax_b.legend(loc="lower right", bbox_to_anchor=(1.02, 0.01), frameon=True, facecolor="white",
                edgecolor=BORDER_NEUT, fontsize=5.2, handlelength=0.80, handletextpad=0.18, borderpad=0.10)

    out_pdf = FIG_DIR / "fig_rp3_extreme_ooc_nfs.pdf"
    fig.savefig(out_pdf, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)
    _clean_verify_and_rasterize_pdf(out_pdf)


# ==============================================================================
# FIGURE 7: Compiled Official Upstream Repositories Comparison (Archive vs Latency)
# ==============================================================================
def build_fig7_official_sota(data: dict) -> None:
    fig = plt.figure(figsize=(3.35, 2.74))
    ax_a = fig.add_axes([0.145, 0.225, 0.360, 0.590])
    ax_b = fig.add_axes([0.618, 0.225, 0.362, 0.590])

    p8 = data["p8"]
    p4 = data["p4"]
    p5 = data["p5"]
    qpet_nyx = data["qpet_nyx"]

    label_pos = {
        "Nyx": {
            "RF-Mat": (2.25, 118.0, "left"),
            "RF-Expr": (2.22, 185.0, "left"),
            "RF-Grad": (2.22, 275.0, "left"),
            "RawDirect": (2.18, 415.0, "left"),
            "FPc": (0.82, 610.0, "right"),
            "Eureka†": (1.36, 1280.0, "left"),
            "Blosc2": (1.42, 2550.0, "left"),
            "HSZ*": (0.34, 2250.0, "left"),
            "QPET*": (0.26, 4100.0, "left"),
            "RF-2Tier": (0.72, 11500.0, "center"),
            "TileDB": (1.56, 6800.0, "left"),
            "PMGARD-HB*": (2.60, 29500.0, "right"),
            "QPro*": (4.05, 28500.0, "right"),
        },
        "Runko": {
            "RF-Mat": (4.35, 138.0, "left"),
            "RF-Expr": (3.60, 235.0, "left"),
            "RF-Grad": (3.65, 420.0, "left"),
            "RawDirect": (3.55, 655.0, "left"),
            "FPc": (1.55, 880.0, "right"),
            "Eureka†": (2.55, 2150.0, "left"),
            "Blosc2": (2.48, 4550.0, "left"),
            "HSZ*": (0.62, 4150.0, "left"),
            "QPET*": (0.48, 7100.0, "left"),
            "RF-2Tier": (2.32, 8100.0, "left"),
            "TileDB": (2.68, 15200.0, "left"),
            "PMGARD-HB*": (5.25, 52000.0, "right"),
            "QPro*": (8.10, 55000.0, "right"),
        },
    }

    for ax, dom, cap, panel_lbl in [
        (ax_a, "Nyx", 192, "(a) Nyx 512\u00b3 (1% Sel.)"),
        (ax_b, "Runko", 256, "(b) Runko 640\u00b3 (1% Sel.)"),
    ]:
        pos = label_pos[dom]
        exact_pts = [
            (p8[f"{dom}|K|known|1|{cap}|S6"]["arch_mib"] / 1024.0, p8[f"{dom}|K|known|1|{cap}|S6"]["ms"], "RF-Mat", C_RF_DARK, "o"),
            (p8[f"{dom}|K|known|1|{cap}|S5"]["arch_mib"] / 1024.0, p8[f"{dom}|K|known|1|{cap}|S5"]["ms"], "RF-Expr", C_RF_MID, "^"),
            (p8[f"{dom}|U|strain|1|{cap}|GR"]["arch_mib"] / 1024.0, p8[f"{dom}|U|strain|1|{cap}|GR"]["ms"], "RF-Grad", C_RF, "s"),
            (p4[f"{dom}|known|known|1|E8"]["arch_mib"] / 1024.0, p4[f"{dom}|known|known|1|E8"]["ms"], "RF-2Tier", C_RF_DARK, "P"),
            (p8[f"{dom}|K|known|1|{cap}|S1d"]["arch_mib"] / 1024.0, p8[f"{dom}|K|known|1|{cap}|S1d"]["ms"], "RawDirect", C_PURPLE, "*"),
            (p8[f"{dom}|K|known|1|{cap}|S3"]["arch_mib"] / 1024.0, p8[f"{dom}|K|known|1|{cap}|S3"]["ms"], "FPc", C_BLUE_DARK, "D"),
            (p5[f"{dom}|query|native|Blosc2|1|{cap}|None"]["arch_mib"] / 1024.0, p5[f"{dom}|query|native|Blosc2|1|{cap}|None"]["ms"], "Blosc2", C_SLATE_DARK, "v"),
            (p5[f"{dom}|query|native|TileDB|1|{cap}|None"]["arch_mib"] / 1024.0, p5[f"{dom}|query|native|TileDB|1|{cap}|None"]["ms"], "TileDB", C_SLATE, "<"),
        ]
        for gx, gy, lbl, col, mk in exact_pts:
            tx, ty, ha = pos[lbl]
            ax.scatter([gx], [gy], color=col, marker=mk, s=21, edgecolors=INK, linewidths=0.45, zorder=5)
            ax.annotate(
                lbl,
                xy=(gx, gy),
                xytext=(tx, ty),
                fontsize=5.35,
                ha=ha,
                va="center",
                color=col,
                fontweight="bold" if lbl.startswith("RF") else "normal",
                arrowprops=dict(arrowstyle="-", lw=0.42, color=col, alpha=0.65, shrinkA=0.5, shrinkB=2.2),
            )

        # Eureka single-process wrapper: timing measured on declared FP64 Q + AVL index, unmodified MPI parity unverified
        eu_x = p5[f"{dom}|query|native|Eureka|1|{cap}|None"]["arch_mib"] / 1024.0
        eu_y = p5[f"{dom}|query|native|Eureka|1|{cap}|None"]["ms"]
        etx, ety, eha = pos["Eureka†"]
        ax.scatter([eu_x], [eu_y], facecolors="white", edgecolors=C_AMBER_DARK, marker="h", s=23, linewidths=0.85, zorder=5)
        ax.annotate(
            "Eureka†",
            xy=(eu_x, eu_y),
            xytext=(etx, ety),
            fontsize=5.35,
            ha=eha,
            va="center",
            color=C_AMBER_DARK,
            arrowprops=dict(arrowstyle="-", lw=0.42, color=C_AMBER_DARK, alpha=0.65, shrinkA=0.5, shrinkB=2.2),
        )

        qpet_pt = (
            (qpet_nyx["1"]["arch_mib"] / 1024.0, qpet_nyx["1"]["ms"], "QPET*")
            if dom == "Nyx"
            else (p5["Runko|query|native|QPET|1|256|None"]["arch_mib"] / 1024.0, p5["Runko|query|native|QPET|1|256|None"]["ms"], "QPET*")
        )
        approx_pts = [
            (p5[f"{dom}|query|native|HSZcurl|1|{cap}|None"]["arch_mib"] / 1024.0, p5[f"{dom}|query|native|HSZcurl|1|{cap}|None"]["ms"], "HSZ*"),
            qpet_pt,
            (p5[f"{dom}|progressive|native|QProR|1|{cap}|None"]["arch_mib"] / 1024.0, p5[f"{dom}|progressive|native|QProR|1|{cap}|None"]["ms"], "PMGARD-HB*"),
            (p5[f"{dom}|progressive|native|ProDM|1|{cap}|None"]["arch_mib"] / 1024.0, p5[f"{dom}|progressive|native|ProDM|1|{cap}|None"]["ms"], "QPro*"),
        ]
        for gx, gy, lbl in approx_pts:
            tx, ty, ha = pos[lbl]
            ax.scatter([gx], [gy], facecolors=C_CORAL_TINT, edgecolors=C_CORAL_DARK, marker="X", s=19, linewidths=0.65, zorder=4)
            ax.annotate(
                lbl,
                xy=(gx, gy),
                xytext=(tx, ty),
                fontsize=5.35,
                ha=ha,
                va="center",
                color=C_CORAL_DARK,
                arrowprops=dict(arrowstyle="-", lw=0.42, color=C_CORAL_DARK, alpha=0.60, shrinkA=0.5, shrinkB=2.2),
            )

        ax.set_yscale("log")
        ax.set_ylim(75.0, 140000.0)
        ax.set_xlim(-0.42, 4.90 if dom == "Nyx" else 9.25)
        ax.set_xlabel("Archive Footprint (GiB)", labelpad=1.5, fontsize=6.9)
        ax.grid(True, linestyle=":", color=BORDER_NEUT, alpha=0.80)
        ax.set_axisbelow(True)
        ax.text(0.5, -0.27, panel_lbl, transform=ax.transAxes, ha="center", va="top", fontsize=7.1, color=INK)

    ax_a.set_ylabel("Cold Query Time (ms)", labelpad=1.5, fontsize=7.2)
    h_rf = plt.Line2D([0], [0], marker="o", linestyle="None", markerfacecolor=C_RF_DARK, markeredgecolor=INK, markersize=4.4, label="RingFuse Exact")
    h_ex = plt.Line2D([0], [0], marker="D", linestyle="None", markerfacecolor=C_BLUE_DARK, markeredgecolor=INK, markersize=4.1, label="Baseline Exact")
    h_eu = plt.Line2D([0], [0], marker="h", linestyle="None", markerfacecolor="white", markeredgecolor=C_AMBER_DARK, markeredgewidth=0.85, markersize=4.4, label="†Unverified Wrapper")
    h_ap = plt.Line2D([0], [0], marker="X", linestyle="None", markerfacecolor=C_CORAL_TINT, markeredgecolor=C_CORAL_DARK, markersize=4.4, label="*Lossy / Prog.")
    fig.legend(handles=[h_rf, h_ex, h_eu, h_ap], loc="upper center", bbox_to_anchor=(0.50, 0.995), ncol=4,
               frameon=True, facecolor="white", edgecolor=BORDER_NEUT, fontsize=5.55,
               handletextpad=0.18, columnspacing=0.30, borderpad=0.12)

    out_pdf = FIG_DIR / "fig_rp3_official_sota.pdf"
    fig.savefig(out_pdf, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)
    _clean_verify_and_rasterize_pdf(out_pdf)


# ==============================================================================
# FIGURE 8: Coupled 3-Integral Drift & Ring/Thread Microbenchmarks
# ==============================================================================
def build_fig8_coupled_and_mech(data: dict) -> None:
    fig = plt.figure(figsize=(3.35, 2.38))
    ax_a = fig.add_axes([0.150, 0.245, 0.350, 0.590])
    ax_b = fig.add_axes([0.625, 0.245, 0.350, 0.590])

    p5 = data["p5"]
    cats = ["Nyx\nZFP-Col", "Nyx\nPFPL-Col", "Runko\nZFP-Col", "Runko\nPFPL-Col"]
    max_err_pct = [
        max(p5["Nyx|paired|declared|ZFPC|1|192|None"]["int_rel"].values()) * 100.0,
        max(p5["Nyx|paired|declared|PFPLC|1|192|None"]["int_rel"].values()) * 100.0,
        max(p5["Runko|paired|declared|ZFPC|1|256|None"]["int_rel"].values()) * 100.0,
        max(p5["Runko|paired|declared|PFPLC|1|256|None"]["int_rel"].values()) * 100.0,
    ]
    xa = np.arange(4)
    cols = [C_CORAL_BAR if v > 0.1 else C_BLUE_BAR for v in max_err_pct]
    ecols = [C_CORAL_DARK if v > 0.1 else C_BLUE_DARK for v in max_err_pct]
    ax_a.axhspan(0.1, 16.0, facecolor=C_CORAL_TINT, alpha=0.55, zorder=0)
    ax_a.axhline(0.1, color=C_CORAL_DARK, linestyle="--", linewidth=0.80, label="0.1% Contract")
    ax_a.bar(xa, max_err_pct, width=0.48, color=cols, edgecolor=ecols, linewidth=0.60, zorder=3)
    for i, v in enumerate(max_err_pct):
        if v > 0.1:
            ax_a.text(i, v * 1.22, f"{v:.2f}%", ha="center", va="bottom", fontsize=5.75, color=C_CORAL_DARK, fontweight="bold")
    ax_a.text(1.0, 2.0e-3, "RF-2Tier & FPc:\n0% exact drift", ha="center", va="center", fontsize=5.55,
              color=C_RF_DARK, fontweight="bold",
              bbox=dict(boxstyle="round,pad=0.12", facecolor=C_RF_SOFT, edgecolor=C_RF, linewidth=0.45))
    ax_a.set_yscale("log")
    ax_a.set_ylim(5e-7, 15.0)
    ax_a.set_yticks([1e-6, 1e-4, 1e-2, 1e0])
    ax_a.set_ylabel("Max Integral Error (%)", labelpad=1.5, fontsize=7.2)
    ax_a.set_xticks(xa)
    ax_a.set_xticklabels(cats, fontsize=5.9)
    ax_a.grid(axis="y", linestyle=":", color=BORDER_NEUT, alpha=0.85)
    ax_a.set_axisbelow(True)
    ax_a.legend(loc="lower center", bbox_to_anchor=(0.50, 1.03), ncol=1, frameon=True,
                facecolor="white", edgecolor=BORDER_NEUT, fontsize=5.75, handlelength=1.25,
                handletextpad=0.30, borderpad=0.14)
    ax_a.text(0.5, -0.30, "(a) Coupled Integral Drift", transform=ax_a.transAxes, ha="center", va="top", fontsize=7.0, color=INK)

    threads = [1, 2, 4, 8, 16, 32]
    xt = np.arange(len(threads))
    hier_s = [p5[f"Runko|paired|mask|Hier|1|256|{t}"]["ms"] / 1000.0 for t in threads]
    flat_s = [p5[f"Runko|paired|mask|Flat|1|256|{t}"]["ms"] / 1000.0 for t in threads]
    ax_b.plot(xt, flat_s, marker="s", markersize=3.2, linestyle="--", linewidth=0.95, color=C_SLATE_DARK, label="Flat")
    ax_b.plot(xt, hier_s, marker="o", markersize=3.3, linestyle="-", linewidth=1.15, color=C_RF_DARK, label="Hier 2-Bit")
    ax_b.text(3.45, 13.8, "1T\u219232T: 1.86x", ha="center", va="bottom", fontsize=5.7, color=INK_MID)
    ax_b.set_ylim(8.0, 20.0)
    ax_b.set_ylabel("Cold E2E Time (s)", labelpad=1.5, fontsize=7.2)
    ax_b.set_xticks(xt)
    ax_b.set_xticklabels(["1", "2", "4", "8", "16", "32"], fontsize=6.5)
    ax_b.set_xlabel("CPU Threads (Runko 1%)", labelpad=1.5, fontsize=6.9)
    ax_b.grid(axis="y", linestyle=":", color=BORDER_NEUT, alpha=0.85)
    ax_b.set_axisbelow(True)
    ax_b.legend(loc="lower center", bbox_to_anchor=(0.50, 1.03), ncol=2, frameon=True,
                facecolor="white", edgecolor=BORDER_NEUT, fontsize=5.65, handlelength=0.95,
                handletextpad=0.22, columnspacing=0.40, borderpad=0.14)
    ax_b.text(0.5, -0.30, "(b) EVEX SignCert Scaling", transform=ax_b.transAxes, ha="center", va="top", fontsize=7.0, color=INK)

    out_pdf = FIG_DIR / "fig_rp3_coupled_and_mechanisms.pdf"
    fig.savefig(out_pdf, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)
    _clean_verify_and_rasterize_pdf(out_pdf)


def main() -> None:
    parser = argparse.ArgumentParser(description="Regenerate RingFuse PVLDB vector figures.")
    parser.add_argument("--mode", choices=["auto", "cache", "raw"], default="auto",
                        help="Load metrics from published fair3d_plotted_metrics.json (cache) or raw phase directories (raw).")
    args = parser.parse_args()
    data = load_sealed_metrics(args.mode)
    build_fig1_motivation(data)
    build_fig3_signcert_mech()
    build_fig4_known_selectivity(data)
    build_fig5_unseen_and_m0(data)
    build_fig6_extreme_ooc_nfs(data)
    build_fig7_official_sota(data)
    build_fig8_coupled_and_mech(data)
    print("[ALL DONE] Generated 7 R03 equal-I/O fair-3D PVLDB single-column vector figures.")


if __name__ == "__main__":
    main()

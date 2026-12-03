"""Build the storage research note: figures, then PDF.

    python docs/build_note.py

Figures are drawn from the numbers produced by ``docs/steo_run.py`` (EIA STEO Henry Hub
path, public domain; results in ``docs/steo_results.json``). The PDF needs pandoc and a Chromium binary (env CHROME).
"""
from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

DOCS = Path(__file__).resolve().parent
FIG = DOCS / "figures"
INK, GRID, BLUE, ORANGE, GREY = "#1f2328", "#d8dce0", "#257de0", "#e76624", "#8a9099"

# --- results: EIA STEO path (Nov 2026 edition), valuation 2026-12-03, 61 inventory nodes ---------
MONTHS = ["Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
DELTA_INTRINSIC = [-0.249, -0.256, -0.247, -0.238, 0, 0, 0, 0.465, 0.496]
DELTA_LSMC = [-0.221, -0.212, -0.155, -0.042, -0.023, -0.033, 0.042, 0.323, 0.434]
HEDGES = ["None", "Static,\nintrinsic", "Static,\nLSMC t=0", "Dynamic,\nweekly", "Dynamic,\ndaily"]
STD_FUTURES = [0.362, 0.231, 0.232, 0.229, 0.228]
STD_BOM = [0.362, 0.196, 0.147, 0.122, 0.121]
KAPPAS = [5.0, 13.0, 30.0]
SIGMAS = [0.50, 0.78, 1.00, 2.06]
EXTRINSIC = [[0.059, 0.170, 0.282, 0.907],
             [0.067, 0.189, 0.312, 1.020],
             [0.056, 0.145, 0.238, 0.826]]


def _style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GREY)
    ax.tick_params(colors=INK, labelsize=9)
    ax.yaxis.grid(True, color=GRID, lw=0.6)
    ax.set_axisbelow(True)


def fig_deltas():
    fig, ax = plt.subplots(figsize=(7.2, 2.6))
    x = np.arange(len(MONTHS))
    w = 0.38
    ax.bar(x - w / 2, DELTA_INTRINSIC, w, color=GREY, label="Intrinsic (exact)")
    ax.bar(x + w / 2, DELTA_LSMC, w, color=BLUE, label="LSMC, κ = 13, σ = 0.78 (pathwise)")
    ax.axhline(0, color=INK, lw=0.8)
    ax.set_xticks(x, [f"{m}\n2027" for m in MONTHS])
    ax.set_ylabel("MMBtu / MMBtu cap.", fontsize=9, color=INK)
    _style(ax)
    ax.legend(frameon=False, fontsize=8.5, loc="upper left")
    fig.tight_layout()
    fig.savefig(FIG / "note_deltas.png", dpi=200)
    plt.close(fig)


def fig_hedge():
    fig, ax = plt.subplots(figsize=(6.6, 2.6))
    x = np.arange(len(HEDGES))
    w = 0.38
    b1 = ax.bar(x - w / 2, STD_FUTURES, w, color=GREY, label="Monthly futures only")
    b2 = ax.bar(x + w / 2, STD_BOM, w, color=ORANGE, label="Hedged to end of delivery month")
    for bars in (b1, b2):
        for b in bars:
            ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.008, f"{b.get_height():.3f}",
                    ha="center", va="bottom", fontsize=7.5, color=INK)
    ax.set_xticks(x, HEDGES)
    ax.set_ylabel("Std of P&L, $/MMBtu", fontsize=9, color=INK)
    ax.set_ylim(0, 0.42)
    _style(ax)
    ax.legend(frameon=False, fontsize=8.5, loc="upper right")
    fig.tight_layout()
    fig.savefig(FIG / "note_hedge.png", dpi=200)
    plt.close(fig)


def fig_sensitivity():
    z = np.array(EXTRINSIC)
    fig, ax = plt.subplots(figsize=(4.6, 2.5))
    ax.imshow(z, cmap="Blues", aspect="auto", vmin=0, vmax=1.15)
    for i in range(len(KAPPAS)):
        for j in range(len(SIGMAS)):
            ax.text(j, i, f"{z[i, j]:.3f}", ha="center", va="center", fontsize=9,
                    color="white" if z[i, j] > 0.6 else INK)
    ax.add_patch(plt.Rectangle((0.5, 0.5), 1, 1, fill=False, ec=ORANGE, lw=2))
    ax.set_xticks(range(len(SIGMAS)), [f"{s:.2f}" for s in SIGMAS])
    ax.set_yticks(range(len(KAPPAS)), [f"{k:g}" for k in KAPPAS])
    ax.set_xlabel("σ (annual)", fontsize=9)
    ax.set_ylabel("κ (per year)", fontsize=9)
    ax.tick_params(labelsize=9, length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    fig.tight_layout()
    fig.savefig(FIG / "note_sensitivity.png", dpi=200)
    plt.close(fig)


CSS = """
@page { size: A4; margin: 16mm 17mm 15mm 17mm; }
body { font-family: 'Inter', 'DejaVu Sans', sans-serif; font-size: 9.6pt; line-height: 1.42; color: #1f2328; }
header h1.title { font-size: 15.5pt; margin: 0 0 3px; line-height: 1.2; }
header p.subtitle { font-size: 10.5pt; color: #4b525a; margin: 0 0 6px; }
header p.author, header p.date { margin: 0; font-size: 9pt; color: #4b525a; }
header { border-bottom: 1.5px solid #1f2328; padding-bottom: 7px; margin-bottom: 10px; }
h2 { font-size: 11pt; margin: 13px 0 4px; break-after: avoid; }
p { margin: 4px 0 6px; text-align: justify; }
table { border-collapse: collapse; margin: 6px 0 8px; font-size: 8.8pt; break-inside: avoid; }
th, td { border-bottom: 1px solid #d8dce0; padding: 2px 8px; text-align: left; }
th { border-bottom: 1.2px solid #1f2328; }
figure { margin: 6px 0 8px; text-align: center; break-inside: avoid; }
figure img { max-width: 100%; }
figcaption { font-size: 8.3pt; color: #4b525a; margin-top: 2px; }
ul { margin: 4px 0; padding-left: 18px; } li { margin: 2px 0; }
a { color: #1b64be; text-decoration: none; }
math { font-size: 105%; }
"""


def build_pdf():
    css = DOCS / "_note.css"
    css.write_text(CSS)
    html = DOCS / "_note.html"
    subprocess.run(["pandoc", "storage_research_note.md", "-s", "--mathml", "--css", css.name,
                    "-o", html.name], cwd=DOCS, check=True)
    chrome = os.environ.get("CHROME", shutil.which("chromium") or shutil.which("google-chrome")
                            or "/opt/pw-browsers/chromium")
    subprocess.run([chrome, "--headless", "--no-sandbox", "--disable-gpu", "--no-pdf-header-footer",
                    f"--print-to-pdf={DOCS / 'storage_research_note.pdf'}", html.as_uri()],
                   check=True, capture_output=True)
    html.unlink()
    css.unlink()


if __name__ == "__main__":
    FIG.mkdir(exist_ok=True)
    fig_deltas()
    fig_hedge()
    fig_sensitivity()
    build_pdf()
    print("docs/storage_research_note.pdf")

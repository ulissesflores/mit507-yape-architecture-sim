# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Carlos Ulisses Flores (Codex Hash Ltda.)
"""Figure 1: schematic of the three ways of spending the same 12 servers.

Claim map (no picture without a claim): the figure supports the model section only. Panel
(a) one pool of 12 servers; panel (b) four cells of three servers with key affinity, where a
poison key takes down one cell and only its clients; panel (c) shuffle sharding, where each
client owns two cells and the poison key takes down its own pair while a client that shares
one of those cells moves to its other cell. No numbers are drawn.

Inputs: none. Outputs: ``output/figures/fig1-schematic-{en,pt}.{svg,pdf,png}``.
Run: ``python scripts/make_schematic.py [--out DIR]`` (default ``output/figures``).

Author: Carlos Ulisses Flores (ORCID 0000-0002-6034-7765).
Repository: https://github.com/ulissesflores/mit507-yape-architecture-sim
"""

import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "output" / "figures"
INK, MUTED, DOWN_C, OK_C, ACCENT = "#1f2328", "#6e7781", "#cf222e", "#2da44e", "#0969da"

TEXT = {
    "en": {
        "a": "(a) One pool:\n1 queue, 12 servers",
        "b": "(b) 4 cells,\nkey affinity",
        "c": "(c) Shuffle sharding,\n2 cells per key",
        "router": "router",
        "poison": "poison key",
        "down": "down",
        "fails": "its clients fail",
        "moves": "client moves to its other cell",
        "all": "every client fails",
    },
    "pt": {
        "a": "(a) Grupo único:\n1 fila, 12 servidores",
        "b": "(b) 4 células,\nafinidade por chave",
        "c": "(c) Shuffle sharding,\n2 células por chave",
        "router": "roteador",
        "poison": "chave venenosa",
        "down": "fora do ar",
        "fails": "seus clientes falham",
        "moves": "cliente passa à outra célula",
        "all": "todo cliente falha",
    },
}


# Font scale: the figure prints at the full text width (16 cm), about half its size.
FS = 1.6


def _box(ax, x, y, w, h, color, fill="white", lw=1.4):
    """Draw a rounded box.

    Parameters
    ----------
    ax : matplotlib.axes.Axes
        Target axes.
    x, y, w, h : float
        Lower-left corner, width and height.
    color : str
        Edge colour.
    fill : str
        Face colour.
    lw : float
        Line width.
    """
    ax.add_patch(
        FancyBboxPatch(
            (x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.06", ec=color, fc=fill, lw=lw
        )
    )


def _servers(ax, x, y, n, color):
    """Draw ``n`` server dots in a row.

    Parameters
    ----------
    ax : matplotlib.axes.Axes
        Target axes.
    x, y : float
        Position of the first dot.
    n : int
        Number of servers.
    color : str
        Dot colour.
    """
    for i in range(n):
        ax.plot(x + i * 0.22, y, "o", ms=7, color=color)


def _arrow(ax, a, b, color=MUTED, style="-|>", ls="-"):
    """Draw an arrow from ``a`` to ``b``.

    Parameters
    ----------
    ax : matplotlib.axes.Axes
        Target axes.
    a, b : tuple of float
        Start and end points.
    color : str
        Arrow colour.
    style : str
        Arrow style.
    ls : str
        Line style.
    """
    ax.add_patch(
        FancyArrowPatch(a, b, arrowstyle=style, mutation_scale=11, color=color, lw=1.2, ls=ls)
    )


def draw(lang, out=OUT):
    """Draw and save the schematic in one language.

    Parameters
    ----------
    lang : {"en", "pt"}
        Language of the labels.
    out : pathlib.Path
        Output folder.
    """
    t = TEXT[lang]
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.8))
    for ax in axes:
        ax.set_xlim(0, 4.4)
        ax.set_ylim(0, 4.4)
        ax.axis("off")
    # (a) pool
    ax = axes[0]
    ax.set_title(t["a"], fontsize=11.5 * FS, color=INK, loc="left")
    _box(ax, 1.6, 3.3, 1.1, 0.6, ACCENT)
    ax.text(2.15, 3.6, t["router"], ha="center", va="center", fontsize=10 * FS)
    ax.text(2.15, 4.15, t["poison"], ha="center", fontsize=9.5 * FS, color=DOWN_C)
    _box(ax, 0.4, 1.2, 3.6, 1.1, DOWN_C, "#ffebe9")
    _servers(ax, 2.2 - 11 * 0.22 / 2, 1.75, 12, DOWN_C)
    _arrow(ax, (2.15, 3.3), (2.15, 2.35), DOWN_C)
    ax.text(2.2, 0.9, t["down"], ha="center", fontsize=9.5 * FS, color=DOWN_C)
    ax.text(2.2, 0.5, t["all"], ha="center", fontsize=9.5 * FS, color=DOWN_C)
    # (b) cells with key affinity
    ax = axes[1]
    ax.set_title(t["b"], fontsize=11.5 * FS, color=INK, loc="left")
    _box(ax, 1.6, 3.3, 1.1, 0.6, ACCENT)
    ax.text(2.15, 3.6, t["router"], ha="center", va="center", fontsize=10 * FS)
    for i in range(4):
        x = 0.15 + i * 1.07
        down = i == 1
        _box(ax, x, 1.2, 0.92, 1.1, DOWN_C if down else INK, "#ffebe9" if down else "white")
        _servers(ax, x + 0.24, 1.75, 3, DOWN_C if down else INK)
        _arrow(ax, (2.15, 3.3), (x + 0.46, 2.35), DOWN_C if down else MUTED)
    ax.text(0.15 + 1.07 + 0.46, 0.9, t["down"], ha="center", fontsize=9.5 * FS, color=DOWN_C)
    ax.text(0.15 + 1.07 + 0.46, 0.5, t["fails"], ha="center", fontsize=9.5 * FS, color=DOWN_C)
    ax.text(2.15, 4.15, t["poison"], ha="center", fontsize=9.5 * FS, color=DOWN_C)
    # (c) shuffle sharding
    ax = axes[2]
    ax.set_title(t["c"], fontsize=11.5 * FS, color=INK, loc="left")
    _box(ax, 1.6, 3.3, 1.1, 0.6, ACCENT)
    ax.text(2.15, 3.6, t["router"], ha="center", va="center", fontsize=10 * FS)
    for i in range(4):
        x = 0.15 + i * 1.07
        down = i in (0, 1)
        _box(ax, x, 1.2, 0.92, 1.1, DOWN_C if down else INK, "#ffebe9" if down else "white")
        _servers(ax, x + 0.24, 1.75, 3, DOWN_C if down else INK)
    _arrow(ax, (1.9, 3.3), (0.61, 2.35), DOWN_C)
    _arrow(ax, (2.0, 3.3), (1.68, 2.35), DOWN_C)
    _arrow(ax, (2.3, 3.3), (1.68, 2.35), MUTED, ls="--")
    _arrow(ax, (2.4, 3.3), (2.75, 2.35), OK_C)
    ax.text(2.15, 4.15, t["poison"], ha="center", fontsize=9.5 * FS, color=DOWN_C)
    ax.text(1.15, 0.9, t["down"], ha="center", fontsize=9.5 * FS, color=DOWN_C)
    ax.text(2.75, 0.5, t["moves"], ha="center", fontsize=9.5 * FS, color=OK_C)
    fig.tight_layout()
    out.mkdir(parents=True, exist_ok=True)
    for ext in ("svg", "pdf", "png"):
        kw = {"dpi": 200} if ext == "png" else {}
        if ext != "png":  # no creation date: rebuilds are byte-identical
            kw["metadata"] = {"svg": {"Date": None}, "pdf": {"CreationDate": None}}[ext]
        fig.savefig(out / f"fig1-schematic-{lang}.{ext}", transparent=True, **kw)
    plt.close(fig)


def main(argv=None):
    """Draw both languages.

    Parameters
    ----------
    argv : list of str, optional
        ``[--out DIR]``.

    Returns
    -------
    int
        Exit status.
    """
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(OUT))
    out = Path(ap.parse_args(argv).out)
    plt.rcParams["svg.hashsalt"] = "price-of-isolation"
    for lang in TEXT:
        draw(lang, out)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))

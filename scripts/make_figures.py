# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Carlos Ulisses Flores (Codex Hash Ltda.)
"""Figures 2-6 of the paper, drawn from ``output/kat.json`` and ``output/results.json``.

No figure without a claim:

* Figure 2 (validation, H1): every known-answer row, simulated mean against closed form.
* Figure 3 (cost, H2 and H5b): q99 sojourn against the number of cells, per router.
* Figure 4 (scope, H3): share of clients over budget, Bernoulli split against key affinity,
  observed (95% interval) and predicted by Equation (11).
* Figure 5 (shuffle sharding, H5a and H5d): share of clients over budget against ``N``.
* Figure 6 (health-aware routing, H6): share of bad requests against the live-capacity
  utilisation of Equation (10), with the throughput bound ``1 - 1/U``.

Equation numbers here follow the pre-registration (``data/PREREGISTRATION.md``); the paper
renumbers them, Equation (11) there being Equation (9) in the paper and Equation (10) being
Equation (7) (paper, Section 4.1).

Every figure is written in English and Portuguese, as SVG, PDF and PNG with a transparent
background. Labels sit in legends or away from reference lines, never on them.

With ``--readme``, only Figure 3 is drawn, as SVG and PNG in ``assets/figures/``, for the
Results section of the READMEs: light in Spanish, Italian and Hebrew, and dark (light ink, for
the dark theme) in all five languages. The paper
figures in ``output/figures/`` are not touched.

Run: ``python scripts/make_figures.py [--out DIR]`` (default ``output/figures``), or
``python scripts/make_figures.py --readme`` (default ``assets/figures``).

Author: Carlos Ulisses Flores (ORCID 0000-0002-6034-7765).
Repository: https://github.com/ulissesflores/mit507-yape-architecture-sim
"""

import argparse
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from isolation import closed_form as cf  # noqa: E402

INK, MUTED = "#191919", "#666666"
SERIES = {
    "event": "#257de0",
    "key": "#f47230",
    "shuffle_choice": "#00b894",
    "round_robin": "#6a4ce2",
    "event_health": "#257de0",
}
MARK = {"event": "o", "key": "s", "shuffle_choice": "^", "round_robin": "D"}
TEXT = {
    "en": {
        "event": "Bernoulli splitting",
        "key": "key affinity",
        "shuffle_choice": "shuffle sharding, choice of two",
        "round_robin": "round robin",
        "pool": "single pool (N = 1)",
        "cells": "number of cells N",
        "q99": "q99 sojourn time (mean service = 1)",
        "budget": "error budget b",
        "G": "share of clients over budget",
        "pred": "Equation (9)",
        "obs": "simulated (95% interval)",
        "formula": "closed form",
        "sim": "simulated mean",
        "U": "live-capacity utilization U",
        "bad": "share of failed or slow requests",
        "bound": "bound 1 − 1/U",
        "rho": "load",
        "metric": {
            "p_wait": "probability of waiting",
            "mean_wait": "mean wait",
            "q_sojourn": "q99 sojourn",
            "F": "failed fraction",
            "G": "clients over budget",
        },
        "safe": "U = 1",
    },
    "pt": {
        "event": "divisão de Bernoulli",
        "key": "afinidade por chave",
        "shuffle_choice": "shuffle sharding, escolha de duas",
        "round_robin": "rodízio",
        "pool": "grupo único (N = 1)",
        "cells": "número de células N",
        "q99": "q99 da permanência (serviço médio = 1)",
        "budget": "orçamento de erro b",
        "G": "fração de clientes acima do orçamento",
        "pred": "Equação (9)",
        "obs": "simulado (intervalo de 95%)",
        "formula": "fórmula fechada",
        "sim": "média simulada",
        "U": "utilização da capacidade viva U",
        "bad": "fração de requisições com falha ou lentas",
        "bound": "limite 1 − 1/U",
        "rho": "carga",
        "metric": {
            "p_wait": "probabilidade de espera",
            "mean_wait": "espera média",
            "q_sojourn": "q99 da permanência",
            "F": "fração com falha",
            "G": "clientes acima do orçamento",
        },
        "safe": "U = 1",
    },
    # README-only editions of Figure 3 (``--readme``); they carry just the strings it uses.
    "es": {
        "event": "reparto por solicitud",
        "key": "afinidad por clave",
        "shuffle_choice": "shuffle sharding, elección de dos",
        "round_robin": "round robin",
        "pool": "grupo único (N = 1)",
        "cells": "número de células N",
        "q99": "q99 del tiempo en el sistema (servicio medio = 1)",
        "rho": "carga",
    },
    "it": {
        "event": "suddivisione per richiesta",
        "key": "affinità per chiave",
        "shuffle_choice": "shuffle sharding, scelta tra due",
        "round_robin": "round robin",
        "pool": "gruppo unico (N = 1)",
        "cells": "numero di celle N",
        "q99": "q99 del tempo nel sistema (servizio medio = 1)",
        "rho": "carico",
    },
    "he": {
        "event": "פיצול לפי בקשה",
        "key": "זיקה לפי מפתח",
        "shuffle_choice": "shuffle sharding, בחירה מבין שניים",
        "round_robin": "round robin",
        "pool": "מאגר אחד (N = 1)",
        "cells": "מספר התאים N",
        "q99": "אחוזון 99 של זמן השהייה (שירות ממוצע = 1)",  # starts in Hebrew: RTL base
        "rho": "עומס",
    },
}
COMMA = {"pt", "es", "it"}  # editions with a decimal comma


# Drop the creation date so a rebuild writes byte-identical vector files
# (the PDF backend names the key CreationDate, the SVG backend names it Date).
NO_DATE = {"svg": {"Date": None}, "pdf": {"CreationDate": None}}


def _style(dark=False):
    """Apply the shared matplotlib style.

    Parameters
    ----------
    dark : bool
        Light ink for a dark page (README dark theme only; the paper figures are light).
    """
    ink, muted, grid = ("#e6edf3", "#9198a1", "#30363d") if dark else (INK, MUTED, "#e6e6e6")
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9,
            "text.color": ink if dark else "black",
            "axes.edgecolor": muted,
            "axes.labelcolor": ink,
            "xtick.color": ink,
            "ytick.color": ink,
            "axes.grid": True,
            "grid.color": grid,
            "grid.linewidth": 0.6,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "legend.frameon": False,
            "lines.linewidth": 2,
            "svg.hashsalt": "isolation",
            "savefig.transparent": True,
        }
    )


def _save(fig, out, name, lang, exts=("svg", "pdf", "png")):
    """Write a figure as SVG, PDF and PNG (or the formats in ``exts``).

    Parameters
    ----------
    fig : matplotlib.figure.Figure
        Figure.
    out : pathlib.Path
        Output folder.
    name : str
        Base name.
    lang : str
        ``en`` or ``pt``.
    exts : tuple of str
        Formats to write.
    """
    for ext in exts:
        kw = {"dpi": 200} if ext == "png" else {}
        fig.savefig(
            out / f"{name}-{lang}.{ext}",
            bbox_inches="tight",
            metadata=NO_DATE.get(ext),
            **kw,
        )
    plt.close(fig)


def _decimal(ax, lang, axis="y"):
    """Use the edition's decimal mark on a linear axis.

    Parameters
    ----------
    ax : matplotlib.axes.Axes
        Axes.
    lang : str
        ``en`` or ``pt``.
    axis : str
        ``x`` or ``y``.
    """
    if lang not in COMMA:
        return
    fmt = matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}".replace(".", ","))
    (ax.yaxis if axis == "y" else ax.xaxis).set_major_formatter(fmt)


def _find(rows, **kv):
    """Select summary rows matching every field.

    Parameters
    ----------
    rows : list of dict
        Summary rows.
    **kv
        Field values.

    Returns
    -------
    list of dict
        Matching rows sorted by ``N``.
    """
    sel = [r for r in rows if all(r[k] == v for k, v in kv.items())]
    return sorted(sel, key=lambda r: r["N"])


def fig_validation(kat, out, lang):
    """Figure 2: simulated mean against closed form for every KAT metric.

    Parameters
    ----------
    kat : dict
        ``output/kat.json``.
    out : pathlib.Path
        Output folder.
    lang : str
        Language.
    """
    t = TEXT[lang]
    fig, ax = plt.subplots(figsize=(4.6, 4.2))
    marks = {"p_wait": "o", "mean_wait": "s", "q_sojourn": "^", "F": "D", "G": "v"}
    colors = {
        "p_wait": "#257de0",
        "mean_wait": "#f47230",
        "q_sojourn": "#00b894",
        "F": "#6a4ce2",
        "G": "#b8860b",
    }
    lo, hi = 1e9, 0
    for metric in marks:
        pts = [
            (v["formula"], v["sim"][0])
            for r in kat["rows"]
            for k, v in r["metrics"].items()
            if k == metric or (metric == "G" and k.startswith("G_"))
        ]
        if not pts:
            continue
        x, y = np.array(pts).T
        lo, hi = min(lo, x.min(), y.min()), max(hi, x.max(), y.max())
        ax.scatter(
            x,
            y,
            s=34,
            marker=marks[metric],
            color=colors[metric],
            zorder=3,
            label=t["metric"][metric],
            edgecolor="white",
            linewidth=0.6,
        )
    ax.plot([lo / 1.5, hi * 1.5], [lo / 1.5, hi * 1.5], ls="--", color=MUTED, lw=1, zorder=1)
    ax.set(xscale="log", yscale="log", xlabel=t["formula"], ylabel=t["sim"])
    ax.legend(loc="lower right", framealpha=1)  # opaque: no line under a label
    _save(fig, out, "fig2-validation", lang)


def fig_cost(res, out, lang, exts=("svg", "pdf", "png"), suffix=""):
    """Figure 3: q99 sojourn against ``N`` per router (no skew, exponential service).

    Parameters
    ----------
    res : dict
        ``output/results.json``.
    out : pathlib.Path
        Output folder.
    lang : str
        Language.
    exts : tuple of str
        Formats to write.
    suffix : str
        Appended to the language in the file name (``-dark`` for the README dark theme).
    """
    t = TEXT[lang]
    rows = res["summaries"]["cost"]
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.3), sharey=False)
    for ax, rho in zip(axes, (0.8, 0.9), strict=True):
        pool = _find(rows, rho=rho, skew=0.0, service="exp", router="event", N=1)[0]["q99"][0]
        ax.axhline(pool, ls=":", color=plt.rcParams["axes.edgecolor"], lw=1.2, label=t["pool"])
        for router in ("event", "key", "round_robin", "shuffle_choice"):
            sel = [
                r
                for r in _find(rows, rho=rho, skew=0.0, service="exp", router=router)
                if r["N"] > 1
            ]
            n = [r["N"] for r in sel]
            m = np.array([r["q99"][:3] for r in sel])
            ax.errorbar(
                n,
                m[:, 0],
                yerr=[m[:, 0] - m[:, 1], m[:, 2] - m[:, 0]],
                marker=MARK[router],
                ms=5,
                color=SERIES[router],
                label=t[router],
                capsize=2,
            )
        ax.set(
            xscale="log",
            yscale="log",
            xlabel=t["cells"],
            title=f"{t['rho']} {rho:g}".replace(".", "," if lang in COMMA else "."),
        )
        ax.set_xticks([2, 4, 6, 12, 30, 60], ["2", "4", "6", "12", "30", "60"])
        ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    axes[0].set_ylabel(t["q99"])
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=3, bbox_to_anchor=(0.5, 0.0), fontsize=8)
    _save(fig, out, "fig3-cost", lang + suffix, exts)


def fig_scope(res, out, lang, rho=0.8, skew=0.0, level=0.5):
    """Figure 4: share of clients over budget, observed and Equation (11).

    Parameters
    ----------
    res : dict
        ``output/results.json``.
    out : pathlib.Path
        Output folder.
    lang : str
        Language.
    rho, skew, level : float
        Setting shown.
    """
    t = TEXT[lang]
    rows = res["summaries"]["failure"]
    budgets = ("0.001", "0.01", "0.05", "0.1")
    bx = [float(b) for b in budgets]
    fig, axes = plt.subplots(1, 3, figsize=(8.4, 3.0), sharey=True)
    for ax, n in zip(axes, (6, 12, 30), strict=True):
        for router in ("event", "key"):
            r = _find(rows, rho=rho, skew=skew, scenario="C", level=level, router=router, N=n)[0]
            m = np.array([r[f"G_{b}"][:3] for b in budgets])
            ax.errorbar(
                bx,
                m[:, 0],
                yerr=[m[:, 0] - m[:, 1], m[:, 2] - m[:, 0]],
                marker=MARK[router],
                ms=5,
                color=SERIES[router],
                capsize=2,
                label=f"{t[router]}, {t['obs']}",
            )
            ax.plot(
                bx,
                [r[f"pred_G_{b}"] for b in budgets],
                ls="--",
                lw=1.2,
                color=SERIES[router],
                marker=MARK[router],
                mfc="none",
                ms=7,
                label=f"{t[router]}, {t['pred']}",
            )
        ax.set(xscale="log", xlabel=t["budget"], title=f"N = {n}", ylim=(-0.04, 1.04))
        _decimal(ax, lang)
    axes[0].set_ylabel(t["G"])
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=2, bbox_to_anchor=(0.5, 0.0), fontsize=8)
    _save(fig, out, "fig4-scope", lang)


def fig_shuffle(res, out, lang, rho=0.8, skew=0.0):
    """Figure 5: shuffle sharding with choice against key affinity and the Bernoulli split.

    Parameters
    ----------
    res : dict
        ``output/results.json``.
    out : pathlib.Path
        Output folder.
    lang : str
        Language.
    rho, skew : float
        Setting shown.
    """
    t = TEXT[lang]
    rows = res["summaries"]["failure"]
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.2), sharey=True)
    for ax, (level, b) in zip(axes, ((0.5, "0.05"), (5.0, "0.01")), strict=True):
        for router in ("event", "key", "shuffle_choice"):
            sel = [
                r
                for r in _find(rows, rho=rho, skew=skew, scenario="C", level=level, router=router)
                if r["N"] > 1
            ]
            m = np.array([r[f"G_{b}"][:3] for r in sel])
            ax.errorbar(
                [r["N"] for r in sel],
                m[:, 0],
                yerr=[m[:, 0] - m[:, 1], m[:, 2] - m[:, 0]],
                marker=MARK[router],
                ms=5,
                color=SERIES[router],
                capsize=2,
                label=t[router],
            )
        dec = "," if lang in COMMA else "."
        ax.set(
            xscale="log",
            xlabel=t["cells"],
            ylim=(-0.04, 1.04),
            title=f"θD = {level:g}, b = {b.lstrip('0')}".replace(".", dec),
        )
        ax.set_xticks([2, 4, 6, 12, 30, 60], ["2", "4", "6", "12", "30", "60"])
        ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    axes[0].set_ylabel(t["G"])
    for ax in axes:
        _decimal(ax, lang)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=3, bbox_to_anchor=(0.5, 0.0), fontsize=8)
    _save(fig, out, "fig5-shuffle", lang)


def fig_health(res, out, lang):
    """Figure 6: bad share against the utilisation of Equation (10).

    Parameters
    ----------
    res : dict
        ``output/results.json``.
    out : pathlib.Path
        Output folder.
    lang : str
        Language.
    """
    t = TEXT[lang]
    rows = [
        r
        for r in res["summaries"]["failure"]
        if r["router"] == "event_health" and r["scenario"] == "C" and r["N"] >= 2
    ]
    fig, ax = plt.subplots(figsize=(4.8, 3.6))
    u = np.array([cf.health_aware_utilisation(r["rho"], r["N"], r["level"]) for r in rows])
    m = np.array([r["bad_share"][:3] for r in rows])
    grid = np.linspace(min(u.min(), 0.75), u.max() * 1.05, 300)
    ax.plot(grid, np.clip(1 - 1 / grid, 0, None), ls="--", color=MUTED, lw=1.2, label=t["bound"])
    ax.axvline(1.0, ls=":", color=MUTED, lw=1, label=t["safe"])
    ax.errorbar(
        u,
        m[:, 0],
        yerr=[m[:, 0] - m[:, 1], m[:, 2] - m[:, 0]],
        fmt="o",
        ms=5,
        color=SERIES["event_health"],
        capsize=2,
        zorder=3,
    )
    ax.set(xscale="log", xlabel=t["U"], ylabel=t["bad"], ylim=(-0.03, 1.03))
    ticks = [0.8, 1, 1.5, 2, 3, 4]
    ax.set_xticks(ticks, [f"{v:g}".replace(".", "," if lang in COMMA else ".") for v in ticks])
    ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    _decimal(ax, lang)
    ax.legend(loc="lower right", framealpha=1)  # empty corner, away from U = 1
    _save(fig, out, "fig6-health", lang)


def main(argv=None):
    """Draw every figure in both languages.

    Parameters
    ----------
    argv : list of str, optional
        Command-line arguments.

    Returns
    -------
    int
        Exit status.
    """
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=None)
    ap.add_argument("--readme", action="store_true", help="Figure 3 in es, it and he only")
    a = ap.parse_args(argv)
    out = Path(a.out or ROOT / ("assets/figures" if a.readme else "output/figures"))
    out.mkdir(parents=True, exist_ok=True)
    kat = json.loads((ROOT / "output" / "kat.json").read_text())
    res = json.loads((ROOT / "output" / "results.json").read_text())
    _style()
    if a.readme:
        for lang in ("es", "it", "he"):
            fig_cost(res, out, lang, exts=("svg", "png"))
        _style(dark=True)
        for lang in ("en", "pt", "es", "it", "he"):
            fig_cost(res, out, lang, exts=("svg", "png"), suffix="-dark")
    for lang in () if a.readme else ("en", "pt"):
        fig_validation(kat, out, lang)
        fig_cost(res, out, lang)
        fig_scope(res, out, lang)
        fig_shuffle(res, out, lang)
        fig_health(res, out, lang)
    shown = out.resolve().relative_to(ROOT) if out.resolve().is_relative_to(ROOT) else out
    print(f"figures -> {shown}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))

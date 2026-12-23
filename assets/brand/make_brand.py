# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Carlos Ulisses Flores (Codex Hash Ltda.)
"""Draw the README artwork as code: banner and finding cards in five languages.

Purpose
-------
Draws, with matplotlib, two SVG pieces for each README language (en, pt-BR, es, it, he; Hebrew
mirrored right to left) in a light and a dark theme, and derives the dark laboratory lockup PNG
from the light one. Every result on the cards is read from ``paper_numbers.json`` in the form
the paper prints it (``en`` for English and Hebrew, ``pt`` for the languages with a decimal
comma). The strings drawn are written to ``findings-numbers.json`` and checked by
``tests/test_brand_numbers.py``. No result is typed in this file.

Inputs
------
- ``paper_numbers.json`` (keys listed in ``KEYS``)
- ``assets/brand/lab-lockup-light.png`` (the laboratory mark, unchanged)

Outputs
-------
- ``assets/brand/banner-<language>-<light|dark>.svg``
- ``assets/brand/findings-<language>-<light|dark>.svg``
- ``assets/brand/findings-numbers.json``
- ``assets/brand/lab-lockup-dark.png``

Claim map (no picture without a claim)
--------------------------------------
- ``banner``: the title of the study and its question; the icon is one queue split into cells.
  The thesis line restates the headline of the README (the router and how evenly clients use
  the service set the cost, at equal capacity and one metric); the last line says the study is
  a pre-registered simulation with SHA-256 seals (``data/PREREGISTRATION.md``, ``SHA256SUMS``).
- ``findings``, card 1: 99th percentile of sojourn time at 60 cells, load 0.8 and uniform keys
  for one pool (``q99_pool_8``), per-request splitting (``q99_event_60_8``), shuffle sharding
  with a choice of two (``q99_shuffle_choice_60_8``) and key affinity (``q99_key_60_8``), on a
  log scale.
- ``findings``, card 2: the sign rule held in ``h3_agree`` of ``h3_clear`` clear
  configurations.
- ``findings``, card 3: shuffle sharding left fewer clients over budget than key affinity in
  ``h5a_expected`` of ``h5a_cells`` configurations, and recovers ``h5b_minrec`` to
  ``h5b_maxrec`` of the tail lost to per-request splitting, with uniform keys (H5b was
  registered for uniform keys only).
- The condition labels of card 1 (60 cells, load 0.8, 99th percentile) name the measurement
  behind the ``q99_*_60_8`` keys; they are labels, not results.
- ``lab-lockup-{light,dark}.png``: the mark of the laboratory. A mark, not a figure.

Dependencies
------------
matplotlib and Pillow as pinned in ``requirements.lock``; matplotlib 3.11 or newer brings the
libraqm layout that Hebrew needs. Text is drawn as outlines and ``svg.hashsalt`` is fixed, so
the SVG files do not depend on an installed font and do not change between runs.

Usage
-----
``python -B assets/brand/make_brand.py`` from the repository root.

Status
------
Artwork derived from the numbers of the paper; not part of the sealed runs.

Author
------
Carlos Ulisses Flores (Codex Hash Ltda.), ORCID https://orcid.org/0000-0002-6034-7765.
Repository: https://github.com/ulissesflores/mit507-yape-architecture-sim
"""

import json
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.ft2font  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Circle, FancyBboxPatch  # noqa: E402
from PIL import Image  # noqa: E402

plt.rcParams.update(
    {"font.family": "DejaVu Sans", "svg.fonttype": "path", "svg.hashsalt": "price-of-isolation"}
)

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[1]
THEMES = {
    "light": {
        "bg": "#F6F8FA",
        "ink": "#0B1B2B",
        "muted": "#57606A",
        "line": "#D0D7DE",
        "card": "#FFFFFF",
        "accent": "#0550AE",
        "good": "#0F766E",
        "warn": "#B35900",
    },
    "dark": {
        "bg": "#0D1117",
        "ink": "#E6EDF3",
        "muted": "#9BA7B4",
        "line": "#30363D",
        "card": "#161B22",
        "accent": "#79C0FF",
        "good": "#2DD4BF",
        "warn": "#F0883E",
    },
}
BARS = ("q99_pool_8", "q99_event_60_8", "q99_shuffle_choice_60_8", "q99_key_60_8")
KEYS = (*BARS, "h3_agree", "h3_clear", "h5a_expected", "h5a_cells", "h5b_minrec", "h5b_maxrec")

_RLM = chr(0x200F)
_LRM = chr(0x200E)  # keeps a number and its percent sign together in right-to-left text

TEXTS = {
    "en": {
        "form": "en",
        "rtl": False,
        "title": "The price of isolation",
        "sub": "when splitting a service into cells pays off",
        "thesis": "Same capacity, one metric: the router and the clients set the price.",
        "seal": "Pre-registered simulation · SHA-256 seals",
        "c1_label": "60 CELLS · LOAD 0.8 · UNIFORM KEYS",
        "c1_title": ("The tail: 99th percentile", "of sojourn time"),
        "c1_rows": (
            "One pool",
            "Per-request splitting",
            "Shuffle sharding, choice of two",
            "Key affinity",
        ),
        "c1_note": ("In mean service times.", "Bars on a logarithmic scale."),
        "c2_label": "PRIMARY HYPOTHESIS",
        "c2_title": ("Sign rule",),
        "of": "{a} of {b}",
        "c2_what": "clear configurations, all with uniform keys",
        "c2_note": (
            "A formula fixed before the runs said whether",
            "diluting or concentrating leaves fewer",
            "clients over their error budget.",
        ),
        "c3_label": "PRIMARY HYPOTHESIS",
        "c3_title": ("Shuffle sharding,", "choice of two"),
        "c3_what": ("configurations with fewer clients", "over budget than key affinity"),
        "range": "{a} to {b}",
        "c3_tail": "of the lost tail recovered, uniform keys only",
    },
    "pt-BR": {
        "form": "pt",
        "rtl": False,
        "title": "O preço do isolamento",
        "sub": "quando dividir um serviço em células compensa",
        "thesis": "Mesma capacidade, uma métrica: o roteador e os clientes definem o preço.",
        "seal": "Simulação pré-registrada · selos SHA-256",
        "c1_label": "60 CÉLULAS · CARGA 0,8 · CHAVES UNIFORMES",
        "c1_title": ("A cauda: percentil 99", "do tempo no sistema"),
        "c1_rows": (
            "Grupo único",
            "Divisão por requisição",
            "Shuffle sharding, escolha de duas",
            "Afinidade por chave",
        ),
        "c1_note": ("Em tempos médios de serviço.", "Barras em escala logarítmica."),
        "c2_label": "HIPÓTESE PRIMÁRIA",
        "c2_title": ("Regra de sinal",),
        "of": "{a} de {b}",
        "c2_what": "configurações claras, todas com chaves uniformes",
        "c2_note": (
            "Uma fórmula fixada antes das execuções disse",
            "se diluir ou concentrar deixa menos clientes",
            "acima do orçamento de erro.",
        ),
        "c3_label": "HIPÓTESE PRIMÁRIA",
        "c3_title": ("Shuffle sharding,", "escolha de duas"),
        "c3_what": (
            "configurações com menos clientes",
            "acima do orçamento que na afinidade",
        ),
        "range": "{a} a {b}",
        "c3_tail": "da cauda perdida recuperada, só com chaves uniformes",
    },
    "es": {
        "form": "pt",
        "rtl": False,
        "title": "El precio del aislamiento",
        "sub": "cuándo compensa dividir un servicio en células",
        "thesis": ("Misma capacidad, una métrica: el enrutador y los clientes fijan el precio."),
        "seal": "Simulación prerregistrada · sellos SHA-256",
        "c1_label": "60 CÉLULAS · CARGA 0,8 · CLAVES UNIFORMES",
        "c1_title": ("La cola: percentil 99", "del tiempo en el sistema"),
        "c1_rows": (
            "Grupo único",
            "Reparto por solicitud",
            "Shuffle sharding, elección de dos",
            "Afinidad por clave",
        ),
        "c1_note": ("En tiempos medios de servicio.", "Barras en escala logarítmica."),
        "c2_label": "HIPÓTESIS PRIMARIA",
        "c2_title": ("Regla de signo",),
        "of": "{a} de {b}",
        "c2_what": "configuraciones claras, todas con claves uniformes",
        "c2_note": (
            "Una fórmula fijada antes de las ejecuciones dijo",
            "si diluir o concentrar deja menos clientes",
            "por encima de su presupuesto de error.",
        ),
        "c3_label": "HIPÓTESIS PRIMARIA",
        "c3_title": ("Shuffle sharding,", "elección de dos"),
        "c3_what": (
            "configuraciones con menos clientes",
            "sobre el presupuesto que con afinidad",
        ),
        "range": "{a} a {b}",
        "c3_tail": "de la cola perdida recuperada, solo con claves uniformes",
    },
    "it": {
        "form": "pt",
        "rtl": False,
        "title": "Il prezzo dell'isolamento",
        "sub": "quando conviene dividere un servizio in celle",
        "thesis": "Stessa capacità, una metrica: il router e i clienti fissano il prezzo.",
        "seal": "Simulazione preregistrata · sigilli SHA-256",
        "c1_label": "60 CELLE · CARICO 0,8 · CHIAVI UNIFORMI",
        "c1_title": ("La coda: 99° percentile", "del tempo nel sistema"),
        "c1_rows": (
            "Gruppo unico",
            "Suddivisione per richiesta",
            "Shuffle sharding, scelta tra due",
            "Affinità per chiave",
        ),
        "c1_note": ("In tempi medi di servizio.", "Barre in scala logaritmica."),
        "c2_label": "IPOTESI PRIMARIA",
        "c2_title": ("Regola del segno",),
        "of": "{a} su {b}",
        "c2_what": "configurazioni chiare, tutte con chiavi uniformi",
        "c2_note": (
            "Una formula fissata prima delle esecuzioni ha",
            "detto se diluire o concentrare lascia meno",
            "clienti oltre il loro budget di errore.",
        ),
        "c3_label": "IPOTESI PRIMARIA",
        "c3_title": ("Shuffle sharding,", "scelta tra due"),
        "c3_what": (
            "configurazioni con meno clienti",
            "oltre il budget rispetto all'affinità",
        ),
        "range": "dal {a} al {b}",
        "c3_tail": "della coda persa recuperata, solo con chiavi uniformi",
    },
    "he": {
        "form": "en",
        "rtl": True,
        "title": "מחיר הבידוד",
        "sub": "מתי משתלם לפצל שירות לתאים",
        "thesis": "אותה קיבולת, מדד אחד: הנתב והלקוחות קובעים את המחיר.",
        "seal": "סימולציה ברישום מוקדם · חותמות SHA-256",
        "c1_label": "60 תאים · עומס 0.8 · מפתחות אחידים",
        "c1_title": ("הזנב: אחוזון 99", "של זמן השהייה במערכת"),
        "c1_rows": (
            "מאגר אחד",
            "פיצול לפי בקשה",
            "shuffle sharding, בחירה מבין שניים",
            "זיקה לפי מפתח",
        ),
        "c1_note": ("ביחידות של זמן שירות ממוצע.", "העמודות בסולם לוגריתמי."),
        "c2_label": "השערה ראשית",
        "c2_title": ("כלל הסימן",),
        "of": "{a} מתוך {b}",
        "c2_what": "תצורות ברורות, כולן עם מפתחות אחידים",
        "c2_note": (
            "נוסחה שנקבעה לפני ההרצות אמרה אם דילול",
            "או ריכוז משאירים פחות לקוחות",
            "מעל תקציב השגיאות שלהם.",
        ),
        "c3_label": "השערה ראשית",
        "c3_title": ("shuffle sharding,", "בחירה מבין שניים"),
        "c3_what": ("תצורות עם פחות לקוחות", "מעל התקציב לעומת זיקה"),
        # matplotlib lays the line out left to right, so the RTL reading "a to b" needs b first.
        "range": "{b} עד {a}",
        "c3_tail": "מהזנב שאבד משוחזרים, רק עם מפתחות אחידים",
    },
}


def load_numbers():
    """Read the entries of ``KEYS`` from ``paper_numbers.json``.

    Returns
    -------
    dict
        Maps each key to its entry (``value``, ``en``, ``pt`` and others).
    """
    numbers = json.loads((ROOT / "paper_numbers.json").read_text(encoding="utf-8"))["numbers"]
    return {key: numbers[key] for key in KEYS}


class Canvas:
    """A sheet measured in points, drawn left to right or mirrored for Hebrew.

    Parameters
    ----------
    width, height : int
        Size in points.
    color : str
        Background colour.
    rtl : bool
        Mirror every x coordinate and flip the horizontal alignment.
    """

    def __init__(self, width, height, color, rtl):
        """Create the figure and its full-sheet axes (parameters: see the class docstring)."""
        self.fig = plt.figure(figsize=(width / 72, height / 72), facecolor=color)
        self.ax = self.fig.add_axes((0, 0, 1, 1))
        self.ax.set_xlim(0, width)
        self.ax.set_ylim(0, height)
        self.ax.axis("off")
        self.width, self.rtl = width, rtl

    def box(self, x, y, w, h, fc, ec="none", lw=0.0, r=6):
        """Draw a rounded rectangle given in left-to-right layout coordinates."""
        if self.rtl:
            x = self.width - x - w
        style = f"round,pad=0,rounding_size={r}"
        self.ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=style, fc=fc, ec=ec, lw=lw))

    def line(self, x1, y1, x2, y2, color, lw):
        """Draw a straight segment given in left-to-right layout coordinates."""
        if self.rtl:
            x1, x2 = self.width - x1, self.width - x2
        self.ax.plot([x1, x2], [y1, y2], color=color, lw=lw, solid_capstyle="round")

    def dot(self, x, y, r, color):
        """Draw a filled circle given in left-to-right layout coordinates."""
        if self.rtl:
            x = self.width - x
        self.ax.add_patch(Circle((x, y), r, fc=color, ec="none"))

    def text(self, x, y, s, maxw, **kw):
        """Write ``s`` starting at (x, y), shrinking the font when it is wider than ``maxw``.

        Parameters
        ----------
        x, y : float
            Anchor in the left-to-right layout; the text ends there when mirrored.
        s : str
            Text.
        maxw : float
            Maximum width in points.
        **kw
            Passed to ``Axes.text``.
        """
        ha = "left"
        if self.rtl:
            s, x, ha = _RLM + s, self.width - x, "right"
        t = self.ax.text(x, y, s, ha=ha, **kw)
        renderer = self.fig.canvas.get_renderer()
        width = t.get_window_extent(renderer).width * 72 / self.fig.dpi
        if width > maxw:
            t.set_fontsize(t.get_fontsize() * maxw / width * 0.98)
            print(f"  font x{maxw / width * 0.98:.2f}: {s}")

    def save(self, name, color):
        """Write the SVG next to this script, without date or creator, and close the figure."""
        self.fig.savefig(OUT / name, facecolor=color, metadata={"Date": None, "Creator": None})
        plt.close(self.fig)


def icon(c, x, y, s, t, faded=False):
    """Draw the project mark: one queue on the left split into cells on the right.

    Parameters
    ----------
    c : Canvas
        Target canvas (the mark mirrors with it, so the flow follows the reading order).
    x, y : float
        Lower left corner.
    s : float
        Side of the square.
    t : dict
        Theme colours.
    faded : bool
        Draw the large background decoration in the line colour.
    """
    if not faded:
        c.box(x, y, s, s, t["card"], t["line"], 1.5, r=s * 0.18)
    queue = t["line"] if faded else t["accent"]
    cell = t["line"] if faded else t["good"]
    mid = y + s / 2
    for k in range(3):
        c.dot(x + s * (0.14 + 0.12 * k), mid, s * 0.045, queue)
    for k in (-1, 0, 1):
        cy = mid + k * s * 0.27
        c.line(x + s * 0.45, mid, x + s * 0.6, cy, queue, s * 0.022)
        c.box(x + s * 0.63, cy - s * 0.095, s * 0.23, s * 0.19, cell, r=s * 0.04)


def banner(lang, theme, t):
    """Draw the banner of one language and theme.

    Parameters
    ----------
    lang : str
        A key of ``TEXTS``.
    theme : str
        Theme name, used in the file name.
    t : dict
        Theme colours.
    """
    s = TEXTS[lang]
    c = Canvas(1280, 300, t["bg"], s["rtl"])
    icon(c, 990, 20, 260, t, faded=True)
    icon(c, 64, 86, 128, t)
    c.text(232, 202, s["title"], 780, color=t["ink"], fontsize=44, fontweight="bold")
    c.text(232, 158, s["sub"], 780, color=t["ink"], fontsize=22)
    c.text(232, 100, s["thesis"], 780, color=t["accent"], fontsize=17)
    c.text(232, 54, s["seal"], 780, color=t["muted"], fontsize=13)
    c.save(f"banner-{lang}-{theme}.svg", t["bg"])


def card(c, x, t, label, titles):
    """Draw the frame of one finding card with its condition label and title.

    Parameters
    ----------
    c : Canvas
        Target canvas.
    x : float
        Left edge of the card.
    t : dict
        Theme colours.
    label : str
        Condition or role of the finding.
    titles : tuple of str
        One or two title lines.
    """
    c.box(x, 20, 393, 410, t["card"], t["line"], 1.4, r=14)
    c.text(x + 24, 392, label, 345, color=t["accent"], fontsize=12, fontweight="bold")
    for k, line in enumerate(titles):
        c.text(x + 24, 360 - 26 * k, line, 345, color=t["ink"], fontsize=19, fontweight="bold")


def findings(lang, theme, t, numbers):
    """Draw the three finding cards of one language and theme.

    Parameters
    ----------
    lang : str
        A key of ``TEXTS``.
    theme : str
        Theme name, used in the file name.
    t : dict
        Theme colours.
    numbers : dict
        Result of ``load_numbers``.

    Returns
    -------
    dict
        The number strings drawn, by key.
    """
    s = TEXTS[lang]
    shown = {key: numbers[key][s["form"]] for key in KEYS}
    mark = _LRM if s["rtl"] else ""
    n = {key: mark + value + mark for key, value in shown.items()}
    c = Canvas(1280, 450, t["bg"], s["rtl"])

    card(c, 30, t, s["c1_label"], s["c1_title"])
    colors = (t["muted"], t["muted"], t["good"], t["warn"])
    for i, (key, label, color) in enumerate(zip(BARS, s["c1_rows"], colors, strict=True)):
        y = 258 - 52 * i
        width = 270 * math.log10(numbers[key]["value"]) / 3  # log scale, 1 to 1000
        c.text(54, y + 24, label, 345, color=t["ink"], fontsize=13)
        c.box(54, y, width, 17, color, r=4)
        c.text(54 + width + 9, y + 2, n[key], 62, color=t["ink"], fontsize=15, fontweight="bold")
    for i, line in enumerate(s["c1_note"]):
        c.text(54, 58 - 19 * i, line, 345, color=t["muted"], fontsize=12)

    card(c, 443, t, s["c2_label"], s["c2_title"])
    big = s["of"].format(a=n["h3_agree"], b=n["h3_clear"])
    c.text(467, 270, big, 345, color=t["good"], fontsize=56, fontweight="bold")
    c.text(467, 238, s["c2_what"], 345, color=t["ink"], fontsize=15)
    clear, agree = int(numbers["h3_clear"]["value"]), int(numbers["h3_agree"]["value"])
    for i in range(clear):  # one dot per clear configuration, filled when the sign was right
        row, col = divmod(i, 7)
        c.dot(480 + 34 * col, 200 - 34 * row, 11, t["good"] if i < agree else t["line"])
    for i, line in enumerate(s["c2_note"]):
        c.text(467, 85 - 19 * i, line, 345, color=t["muted"], fontsize=12)

    card(c, 856, t, s["c3_label"], s["c3_title"])
    big = s["of"].format(a=n["h5a_expected"], b=n["h5a_cells"])
    c.text(880, 252, big, 345, color=t["good"], fontsize=56, fontweight="bold")
    for i, line in enumerate(s["c3_what"]):
        c.text(880, 218 - 21 * i, line, 345, color=t["ink"], fontsize=14)
    span = s["range"].format(a=n["h5b_minrec"], b=n["h5b_maxrec"])
    c.text(880, 122, span, 345, color=t["accent"], fontsize=34, fontweight="bold")
    c.text(880, 94, s["c3_tail"], 345, color=t["ink"], fontsize=14)
    lo, hi = numbers["h5b_minrec"]["value"], numbers["h5b_maxrec"]["value"]
    c.box(880, 52, 345, 18, t["line"], r=4)
    c.box(880, 52, 345 * lo, 18, t["accent"], r=4)
    c.box(880 + 345 * lo, 52, 345 * (hi - lo), 18, t["good"], r=1)
    c.save(f"findings-{lang}-{theme}.svg", t["bg"])
    return shown


def dark_mark():
    """Derive ``lab-lockup-dark.png`` from the light mark: black becomes white, alpha is kept."""
    light = Image.open(OUT / "lab-lockup-light.png").convert("RGBA")
    dark = Image.new("RGBA", light.size, (255, 255, 255, 0))
    dark.putalpha(light.getchannel("A"))
    dark.save(OUT / "lab-lockup-dark.png", optimize=True)


def main():
    """Draw every piece in every language and theme, the sidecar and the dark mark."""
    if not hasattr(matplotlib.ft2font, "__libraqm_version__"):
        raise SystemExit("Hebrew needs matplotlib >= 3.11 (libraqm) for the text order")
    numbers = load_numbers()
    drawn = {}
    for lang in TEXTS:
        for theme, t in THEMES.items():
            banner(lang, theme, t)
            drawn[lang] = findings(lang, theme, t, numbers)
    sidecar = json.dumps(drawn, indent=2, sort_keys=True, ensure_ascii=False)
    (OUT / "findings-numbers.json").write_text(sidecar + "\n", encoding="utf-8")
    dark_mark()
    print(f"{4 * len(TEXTS)} SVG files written")


if __name__ == "__main__":
    main()

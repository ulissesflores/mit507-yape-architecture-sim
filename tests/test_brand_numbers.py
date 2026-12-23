# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Carlos Ulisses Flores (Codex Hash Ltda.)
"""Every number drawn on the finding cards equals the entry of ``paper_numbers.json``.

Purpose
-------
The cards are drawn by ``assets/brand/make_brand.py`` with text as outlines. Matplotlib keeps
each drawn string as an XML comment next to its outlines, and the script writes the number
strings it used to ``findings-numbers.json``. The tests check the sidecar against
``paper_numbers.json`` and the comments of every SVG against the sidecar.

How to run
----------
``python -m pytest tests/test_brand_numbers.py -q``

Author
------
Carlos Ulisses Flores (Codex Hash Ltda.), ORCID 0000-0002-6034-7765.
Repository: https://github.com/ulissesflores/mit507-yape-architecture-sim
"""

import html
import json
import re
from collections import Counter
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
BRAND = ROOT / "assets" / "brand"
NUMBERS = json.loads((ROOT / "paper_numbers.json").read_text(encoding="utf-8"))["numbers"]
DRAWN = json.loads((BRAND / "findings-numbers.json").read_text(encoding="utf-8"))
FORMS = {"en": "en", "pt-BR": "pt", "es": "pt", "it": "pt", "he": "en"}
KEYS = (
    "q99_pool_8",
    "q99_event_60_8",
    "q99_shuffle_choice_60_8",
    "q99_key_60_8",
    "h3_agree",
    "h3_clear",
    "h5a_expected",
    "h5a_cells",
    "h5b_minrec",
    "h5b_maxrec",
)
# Condition labels: 60 cells, load 0.8 (first and second cards), 99th percentile and the error
# budgets of the third card.
LABELS = {
    "en": ("60", "0.8", "0.8", "99", "5%", "10%"),
    "pt": ("60", "0,8", "0,8", "99", "5%", "10%"),
}
NUMBER = re.compile(r"\d+(?:[.,]\d+)?%?")


@pytest.mark.parametrize("lang", sorted(FORMS))
def test_sidecar_equals_paper_numbers(lang):
    """The strings the script drew are the renderings of ``paper_numbers.json``.

    Parameters
    ----------
    lang : str
        README language.
    """
    assert DRAWN[lang] == {key: NUMBERS[key][FORMS[lang]] for key in KEYS}


@pytest.mark.parametrize("theme", ("light", "dark"))
@pytest.mark.parametrize("lang", sorted(FORMS))
def test_svg_numbers(lang, theme):
    """The numbers in the SVG are exactly the sidecar numbers plus the condition labels.

    Parameters
    ----------
    lang : str
        README language.
    theme : str
        Colour theme.
    """
    svg = (BRAND / f"findings-{lang}-{theme}.svg").read_text(encoding="utf-8")
    texts = [
        html.unescape(t).replace("\u200e", "").replace("\u200f", "")
        for t in re.findall(r"<!-- (.*?) -->", svg, flags=re.S)
    ]
    found = Counter(n for t in texts for n in NUMBER.findall(t))
    expected = Counter([*DRAWN[lang].values(), *LABELS[FORMS[lang]]])
    assert found == expected

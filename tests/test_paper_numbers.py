# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Carlos Ulisses Flores (Codex Hash Ltda.)
"""Every computed number the paper prints equals a fresh derivation from the committed outputs.

Purpose
-------
``paper_numbers.json`` lists the computed numbers of the paper with their English and
Brazilian Portuguese renderings. The tests assert that (a) the committed file equals what
``scripts/paper_numbers.py`` derives now from the outputs, (b) the source hashes it records
match the files, and (c) each rendering appears, as a standalone number, in the text of each
published edition (``docs/paper/*.docx``, or the folder named by ``PAPER_DIR``), so a number
edited in the text without its output fails.

Inputs
------
``paper_numbers.json``, the outputs it names and the two editions, ``paper-final.docx`` (pt-BR)
and ``paper-final-en.docx`` (en).

Outputs
-------
Pass/fail per number and edition; the edition checks are skipped when an edition is absent.

How to run
----------
``python -m pytest tests/test_paper_numbers.py -q`` (``PAPER_DIR=<folder>`` to point at the
paper editions).

Status
------
Descriptive layer over the registered analysis.

Author
------
Carlos Ulisses Flores (Codex Hash Ltda.), ORCID 0000-0002-6034-7765.
Repository: https://github.com/ulissesflores/mit507-yape-architecture-sim
"""

import hashlib
import html
import json
import os
import re
import sys
import zipfile
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import paper_numbers  # noqa: E402

COMMITTED = json.loads((ROOT / "paper_numbers.json").read_text())
PAPER_DIR = Path(os.environ.get("PAPER_DIR", ROOT / "docs" / "paper"))
EDITIONS = {"pt": PAPER_DIR / "paper-final.docx", "en": PAPER_DIR / "paper-final-en.docx"}


def docx_text(path):
    """Return the visible text of a DOCX, one line per paragraph.

    Parameters
    ----------
    path : pathlib.Path
        The DOCX file.

    Returns
    -------
    str
        Runs joined inside each paragraph, so a number split across formatting runs is whole.
    """
    xml = zipfile.ZipFile(path).read("word/document.xml").decode("utf-8")
    paragraphs = re.findall(r"<w:p[ >].*?</w:p>", xml, flags=re.S)
    runs = [re.findall(r"<w:t(?: [^>]*)?>([^<]*)</w:t>", par) for par in paragraphs]
    return "\n".join(html.unescape("".join(r)) for r in runs)


def test_committed_equals_fresh_derivation():
    """The committed table is exactly what the script derives from the outputs."""
    assert COMMITTED == paper_numbers.derive()


@pytest.mark.parametrize("name", sorted(COMMITTED["sources"]))
def test_source_hash(name):
    """Each source file still has the recorded SHA-256.

    Parameters
    ----------
    name : str
        Source path relative to the repository root.
    """
    digest = hashlib.sha256((ROOT / name).read_bytes()).hexdigest()
    assert digest == COMMITTED["sources"][name]


@pytest.mark.parametrize("lang", sorted(EDITIONS))
@pytest.mark.parametrize("name", sorted(COMMITTED["numbers"]))
def test_rendering_in_edition(name, lang):
    """The rendering of a number appears as a standalone number in the edition.

    Parameters
    ----------
    name : str
        Number name.
    lang : str
        ``pt`` or ``en``.
    """
    src = EDITIONS[lang]
    if not src.exists():
        pytest.skip(f"{src.name} not present")
    text = docx_text(src)
    printed = COMMITTED["numbers"][name][lang]
    pattern = r"(?<![\d.,])" + re.escape(printed).replace("−", "[−-]") + r"(?![\d]|[.,]\d)"
    assert re.search(pattern, text), f"{name}: {printed!r} not in {src.name}"

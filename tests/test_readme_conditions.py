# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Carlos Ulisses Flores (Codex Hash Ltda.)
"""The two condition tables of every README equal ``output/results.json``.

Purpose
-------
The advantage of shuffle sharding depends on how evenly the keys are used. The READMEs print the
measurements with even and uneven keys side by side; this test reads every cell of those tables
in the five languages and compares it with the results.

How to run
----------
``python -m pytest tests/test_readme_conditions.py -q``

Author
------
Carlos Ulisses Flores (Codex Hash Ltda.), ORCID 0000-0002-6034-7765.
Repository: https://github.com/ulissesflores/mit507-yape-architecture-sim
"""

import json
import re
from pathlib import Path
from statistics import mean

import pytest

ROOT = Path(__file__).resolve().parents[1]
RESULTS = json.loads((ROOT / "output" / "results.json").read_text(encoding="utf-8"))["summaries"]
READMES = sorted(p.name for p in ROOT.glob("README*.md"))


def expected():
    """Return the numbers of the two tables, row by row, as printed in English."""
    tail = {
        (r["skew"], r["N"], r["router"]): r["q99"]
        for r in RESULTS["cost"]
        if r["service"] == "exp" and r["rho"] == 0.8
    }
    over = {
        (r["N"], r["router"]): r
        for r in RESULTS["failure"]
        if (r["scenario"], r["level"], r["rho"], r["skew"]) == ("C", 0.5, 0.8, 0.0)
    }
    timed_out = {}
    for line in (ROOT / "output" / "runs" / "cost.jsonl").read_text(encoding="utf-8").splitlines():
        run = json.loads(line)
        if run["service"] == "exp" and run["rho"] == 0.8:
            timed_out.setdefault((run["skew"], run["N"], run["router"]), []).append(run["F"])
    rows = []
    for skew in (0.0, 0.8, 1.1):
        for n in (30, 60):
            cells = [*tail[skew, n, "shuffle_choice"][:3], *tail[skew, n, "key"][:3]]
            head = [str(skew)] if skew else []
            shares = [mean(timed_out[skew, n, r]) for r in ("shuffle_choice", "key")]
            rows.append(
                [*head, str(n), f"{tail[skew, 1, 'key'][0]:.1f}"]
                + [f"{x:.1f}" for x in cells]
                + [f"{100 * x:.1f}" for x in shares]
            )
    for n in (12, 60):
        for budget, label in (("0.01", "1"), ("0.1", "10")):
            shares = [over[n, r][f"G_{budget}"][0] for r in ("event", "shuffle_choice", "key")]
            rows.append([str(n), label] + [f"{100 * x:.1f}" for x in shares])
    return rows


@pytest.mark.parametrize("name", READMES)
def test_condition_tables(name):
    """Every row of the two tables is printed, in order, with the numbers of the results.

    Parameters
    ----------
    name : str
        README file name.
    """
    text = (ROOT / name).read_text(encoding="utf-8")
    if name not in ("README.md", "README.he.md"):
        text = re.sub(r"(?<=\d),(?=\d)", ".", text)
    lines = [re.findall(r"\d+(?:\.\d+)?", x) for x in text.splitlines() if x.startswith("| ")]
    rows = expected()
    start = lines.index(rows[0])
    second = lines.index(rows[6])
    assert lines[start : start + 6] == rows[:6]
    assert lines[second : second + 4] == rows[6:]
    opening = re.search(r"> \[!IMPORTANT\]\n((?:> .*\n)+)", text)[1]
    assert {rows[3][3], rows[3][-2] + "%", rows[1][2], rows[1][1]} <= set(
        re.findall(r"\d+(?:\.\d+)?%?", opening)
    )

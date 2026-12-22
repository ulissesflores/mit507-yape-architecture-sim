# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Carlos Ulisses Flores (Codex Hash Ltda.)
"""Validation gate (H1): the simulator matches every closed form, and wrong formulas fail.

Run: ``pytest tests/test_kat.py``. Each mutant prints the rows that killed it, so the
failure is seen on the intended assertion and not on an unrelated one.

Author: Carlos Ulisses Flores (ORCID 0000-0002-6034-7765).
Repository: https://github.com/ulissesflores/mit507-yape-architecture-sim
"""

import pytest

from isolation import closed_form as cf
from isolation.kat import EXPECTED_ROWS, MUTANTS, run_kat


def _failed(rows):
    """Labels of failed rows.

    Parameters
    ----------
    rows : list of dict
        KAT rows.

    Returns
    -------
    list of str
        Rows whose verdict is fail.
    """
    return [r["row"] for r in rows if not r["pass"]]


def test_kat_all_rows_pass():
    """Every KAT row passes with the correct formulas and routers."""
    rows = run_kat()
    assert [r["row"] for r in rows] == EXPECTED_ROWS
    assert _failed(rows) == []


@pytest.mark.parametrize("label, kwargs, section, expected_prefix", MUTANTS)
def test_mutant_is_killed(label, kwargs, section, expected_prefix):
    """Each mutant fails at least one row of the section it targets."""
    rows = run_kat(only={section}, **kwargs)
    killed = _failed(rows)
    print(f"mutant '{label}' killed by: {killed}")
    assert any(k.startswith(expected_prefix) for k in killed)


def test_erlang_formulas_known_values():
    """Erlang C and Erlang B against textbook values."""
    assert cf.erlang_c(2, 1.0) == pytest.approx(1 / 3)
    assert cf.erlang_b(2, 1.0) == pytest.approx(0.2)

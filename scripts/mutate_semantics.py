# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Carlos Ulisses Flores (Codex Hash Ltda.)
"""Mutation check of the transition tests: each planted defect in the simulator must fail them.

Copies ``isolation/`` and ``tests/`` to a temporary folder, applies one textual mutation
to ``isolation/sim.py`` at a time, runs ``tests/test_semantics.py`` there and records
which tests failed. A mutant is killed when at least one test fails. Writes
``output/semantic_mutants.json``, which is part of the frozen pre-registration.

Run: ``python scripts/mutate_semantics.py`` (needs pytest).

Author: Carlos Ulisses Flores (ORCID 0000-0002-6034-7765).
Repository: https://github.com/ulissesflores/mit507-yape-architecture-sim
"""

import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MUTANTS = {
    "crash does not reset the request count": [
        ("                present[c] = 0\n", ""),
        ("                present[cell] = 0\n", ""),
    ],
    "departures do not decrement the count": [
        ("                present[hcell[0]] -= 1\n", "                pass\n")
    ],
    "a crash on a down cell restarts its downtime": [
        (
            "            if down_until[c] <= t:\n                _crash(c",
            "            if True:\n                _crash(c",
        )
    ],
    "health-aware routing counts down cells as live": [
        (
            "                if down_until[c] <= t:\n                    live += 1",
            "                live += 1",
        )
    ],
    "a crash does not kill present requests": [
        ("if status[j] == SERVED and comp[j] > t:", "if status[j] == SERVED and comp[j] > t + 1e9:")
    ],
}


def run_mutant(subs, tmp):
    """Apply one mutation in a copy of the code and run the transition tests.

    Parameters
    ----------
    subs : list of tuple
        ``(old, new)`` text replacements in ``isolation/sim.py``.
    tmp : str
        Scratch folder.

    Returns
    -------
    list of str
        Lines ``FAILED ...`` reported by pytest (empty when the mutant survived).
    """
    dst = Path(tmp) / "copy"
    if dst.exists():
        shutil.rmtree(dst)
    shutil.copytree(ROOT / "isolation", dst / "isolation")
    shutil.copytree(ROOT / "tests", dst / "tests")
    sim = dst / "isolation" / "sim.py"
    text = sim.read_text()
    for old, new in subs:
        if old not in text:
            raise SystemExit(f"mutation target not found: {old!r}")
        text = text.replace(old, new, 1)
    sim.write_text(text)
    env = {**os.environ, "PYTHONPATH": ".", "NUMBA_CACHE_DIR": tmp}
    out = subprocess.run(
        [
            sys.executable,
            "-B",
            "-m",
            "pytest",
            "-q",
            "-rf",
            "-p",
            "no:cacheprovider",
            "tests/test_semantics.py",
        ],
        cwd=dst,
        capture_output=True,
        text=True,
        env=env,
    )
    return [ln for ln in out.stdout.splitlines() if ln.startswith("FAILED")]


def main():
    """Run every mutant and write the record.

    Returns
    -------
    int
        0 when every mutant is killed, 1 otherwise.
    """
    record = {}
    with tempfile.TemporaryDirectory() as tmp:
        for name, subs in MUTANTS.items():
            failed = run_mutant(subs, tmp)
            record[name] = {"killed": bool(failed), "failed_tests": failed}
            print(f"{name}: {'killed' if failed else 'SURVIVED'} {failed}")
    (ROOT / "output").mkdir(exist_ok=True)
    (ROOT / "output" / "semantic_mutants.json").write_text(json.dumps(record, indent=1))
    return 0 if all(v["killed"] for v in record.values()) else 1


if __name__ == "__main__":
    sys.exit(main())

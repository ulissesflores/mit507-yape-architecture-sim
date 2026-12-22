# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Carlos Ulisses Flores (Codex Hash Ltda.)
"""Single entry point: verify the seal, re-run the checks and rebuild every result.

Track 1 (default, a few minutes on a laptop):

1. the pre-registration freeze and both timestamps verify (``scripts/freeze_prereg.py``);
2. every file listed in ``SHA256SUMS`` has the published hash;
3. the test suite passes, with no test skipped (validation against the closed forms, the
   planted defects and every number printed in the two editions of the paper);
4. the analysis is re-run from the published runs into ``output/replicated/`` and must give
   the published ``output/results.json``, verdict by verdict and number by number;
5. every figure is redrawn into ``output/replicated/figures/`` and must be byte-identical to
   ``output/figures/`` (vector files; PNG raster output depends on the font stack and is
   not compared).

Track 2 (``--full``, about 20 minutes on 14 cores): the two confirmatory grids are run again
from the registered seeds into ``output/replicated/runs/`` and their files must hash to the
published manifests; the analysis is then run on those replicated runs.

Nothing here writes to a sealed path: replication goes to ``output/replicated/`` only
(ignored by git). ``--seal`` is the maintainer step that writes ``SHA256SUMS`` and the run
manifest ``runs/confirmatory/manifest.json``; a reader never needs it.

Run: ``python run_all.py [--full]``. Exit status 0 means every check passed.

Author: Carlos Ulisses Flores (ORCID 0000-0002-6034-7765).
Repository: https://github.com/ulissesflores/mit507-yape-architecture-sim
"""

import argparse
import hashlib
import json
import math
import os
import platform
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
REP = ROOT / "output" / "replicated"
SUMS = ROOT / "SHA256SUMS"
MANIFEST = ROOT / "runs" / "confirmatory" / "manifest.json"
# Published artefacts sealed by SHA256SUMS: the frozen record, the runs, every derived output
# and the paper.
SEALED = (
    ["data/PREREGISTRATION.md", "data/preregistration.sha256", "data/prereg-code.sha256"]
    # The OpenTimestamps proof (.ots) is left out: upgrading it to the Bitcoin attestation
    # rewrites the file without changing what it proves; the freeze check verifies it.
    + [f"data/timestamps/preregistration.sha256.{e}" for e in ("tsq", "tsr")]
    + [f"output/runs/{g}.{e}" for g in ("cost", "failure") for e in ("jsonl", "manifest.json")]
    + [
        "output/kat.json",
        "output/semantic_mutants.json",
        "output/design_census.json",
        "output/results.json",
        "output/posthoc/h3_coverage.json",
        "paper_numbers.json",
    ]
    # The two editions of the paper, as published (PDF and the DOCX the number test reads).
    + [f"docs/paper/paper-final{s}.{e}" for s in ("", "-en") for e in ("pdf", "docx")]
)


def sha256(path):
    """Return the SHA-256 hex digest of a file.

    Parameters
    ----------
    path : pathlib.Path
        File to hash.

    Returns
    -------
    str
        Hex digest.
    """
    return hashlib.sha256(path.read_bytes()).hexdigest()


def step(title, cmd):
    """Run one command from the repository root and stop the run if it fails.

    Parameters
    ----------
    title : str
        Label printed before the command.
    cmd : list of str
        Command; ``python`` is replaced by the current interpreter.
    """
    print(f"\n== {title}", flush=True)
    cmd = [sys.executable if c == "python" else c for c in cmd]
    env = dict(os.environ, PYTHONPATH=str(ROOT))
    if subprocess.run(cmd, cwd=ROOT, env=env).returncode != 0:
        sys.exit(f"FAILED: {title}")


def same_results(published, replicated, rel_tol=1e-9):
    """Compare two analysis outputs, ignoring only the dry-run flag.

    Every key, length, verdict, count, string and boolean must be equal. Floats must agree to a
    relative tolerance of ``rel_tol``: the published file was computed on macOS arm64, and
    NumPy's vectorised summation on x86-64 Linux differs in the last binary digits (measured
    maximum relative difference 3e-13 over 2,319 floats, every verdict identical).

    Parameters
    ----------
    published, replicated : pathlib.Path
        ``results.json`` files.
    rel_tol : float
        Relative tolerance for floats.

    Returns
    -------
    list of str
        Top-level keys that differ (empty when equal).
    """

    def same(x, y):
        """Return True when ``x`` and ``y`` agree under the rule above, recursively."""
        if isinstance(x, dict):
            return isinstance(y, dict) and x.keys() == y.keys() and all(same(x[k], y[k]) for k in x)
        if isinstance(x, list):
            return isinstance(y, list) and len(x) == len(y) and all(map(same, x, y))
        if isinstance(x, float) and isinstance(y, float):
            return math.isclose(x, y, rel_tol=rel_tol, abs_tol=0.0) or (x != x and y != y)
        return type(x) is type(y) and x == y

    a = json.loads(published.read_text())
    b = json.loads(replicated.read_text())
    a.pop("dry_run", None)
    b.pop("dry_run", None)
    return sorted(
        k for k in a.keys() | b.keys() if k not in a or k not in b or not same(a[k], b[k])
    )


def check_sums():
    """Verify every line of ``SHA256SUMS`` (``sha256sum -c`` format)."""
    print("\n== published hashes (SHA256SUMS)", flush=True)
    bad = []
    for line in SUMS.read_text().splitlines():
        digest, name = line.split(maxsplit=1)
        if sha256(ROOT / name.lstrip("*")) != digest:
            bad.append(name)
    if bad:
        sys.exit(f"FAILED: hash differs for {bad}")
    print(f"{len(SUMS.read_text().splitlines())} files OK")


def check_figures():
    """Redraw every figure into the replication folder and compare the vector files."""
    out = REP / "figures"
    step("figures", ["python", "-B", "scripts/make_figures.py", "--out", str(out)])
    step("schematic", ["python", "-B", "scripts/make_schematic.py", "--out", str(out)])
    pub = sorted(p for p in (ROOT / "output" / "figures").iterdir() if p.suffix in (".svg", ".pdf"))
    diff = [p.name for p in pub if sha256(p) != sha256(out / p.name)]
    if diff:
        sys.exit(f"FAILED: redrawn figures differ: {diff}")
    print(f"{len(pub)} vector figures byte-identical")


def seal():
    """Write ``SHA256SUMS`` and the run manifest (maintainer step)."""
    SUMS.write_text("".join(f"{sha256(ROOT / n)}  {n}\n" for n in SEALED))
    lock = [
        ln
        for ln in (ROOT / "requirements.lock").read_text().splitlines()
        if ln and not ln.startswith("#")
    ]
    runs = {
        g: json.loads((ROOT / f"output/runs/{g}.manifest.json").read_text())
        for g in ("cost", "failure")
    }
    MANIFEST.parent.mkdir(parents=True, exist_ok=True)
    MANIFEST.write_text(
        json.dumps(
            {
                "run": "confirmatory",
                "date": "2026-12-22",
                "grids": runs,
                "executions": sum(m["runs"] for m in runs.values()),
                "preregistration_sha256": (ROOT / "data/preregistration.sha256")
                .read_text()
                .split()[0],
                "sha256sums_sha256": sha256(SUMS),
                "python": "3.13.9",
                "pip_freeze": lock,
                "rerun": "python run_all.py --full",
            },
            indent=1,
        )
        + "\n"
    )
    print(f"wrote {SUMS.name} ({len(SEALED)} files) and {MANIFEST.relative_to(ROOT)}")


def main(argv=None):
    """Run the replication tracks.

    Parameters
    ----------
    argv : list of str, optional
        ``[--full]`` or ``[--seal]``.

    Returns
    -------
    int
        0 when every check passed (a failing check exits with a message).
    """
    ap = argparse.ArgumentParser()
    ap.add_argument("--full", action="store_true", help="also re-run both grids (Track 2)")
    ap.add_argument("--seal", action="store_true", help="maintainer: write SHA256SUMS")
    a = ap.parse_args(argv)
    if a.seal:
        seal()
        return 0
    print(f"Python {platform.python_version()} on {platform.system()} {platform.machine()}")
    step(
        "pre-registration freeze and timestamps",
        ["python", "-B", "scripts/freeze_prereg.py", "--check-stamped"],
    )
    check_sums()
    REP.mkdir(parents=True, exist_ok=True)
    step(
        "tests (none may be skipped)",
        [
            "python",
            "-B",
            "-m",
            "pytest",
            "-q",
            "-rs",
            "tests",
            "-o",
            "addopts=-p no:cacheprovider",
            "--junitxml",
            str(REP / "pytest.xml"),
        ],
    )
    skipped = (REP / "pytest.xml").read_text().count("<skipped")
    if skipped:
        sys.exit(f"FAILED: {skipped} tests skipped (is docs/paper missing?)")
    runs = ROOT / "output" / "runs"
    if a.full:
        for g in ("cost", "failure"):
            step(
                f"grid {g} (Track 2)",
                ["python", "-B", "scripts/run_grid.py", g, "--out-dir", str(REP / "runs")],
            )
            new = json.loads((REP / "runs" / f"{g}.manifest.json").read_text())["sha256"]
            old = json.loads((runs / f"{g}.manifest.json").read_text())["sha256"]
            print(f"{g}: {'identical to the published runs' if new == old else 'DIFFERENT'}")
            if new != old:
                sys.exit(f"FAILED: replicated {g} runs differ from the published ones")
        runs = REP / "runs"
    step(
        "analysis",
        ["python", "-B", "scripts/analyze.py", "--dry-run", str(runs), str(REP / "results.json")],
    )
    diff = same_results(ROOT / "output" / "results.json", REP / "results.json")
    if diff:
        sys.exit(f"FAILED: re-analysis differs from output/results.json in {diff}")
    print("re-analysis equals output/results.json (floats to 1e-9 relative)")
    check_figures()
    print("\nALL CHECKS PASSED")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))

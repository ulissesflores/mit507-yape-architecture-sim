# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Carlos Ulisses Flores (Codex Hash Ltda.)
"""Derive every computed number the paper prints from the committed outputs.

Purpose
-------
The paper prints no number that is not produced here. Each entry has a name, the exact value,
the number of decimals it is printed with, its rendering in the English and the Brazilian
Portuguese editions, and the output file it comes from. ``tests/test_paper_numbers.py`` checks
that the committed ``paper_numbers.json`` equals a fresh derivation, that the hashes of the
source files match, and that every rendering appears in each edition of the paper present in
``docs/paper``. Constants of the design (``c = 120``, ``D = 20``, budgets, grid values) and
figures quoted from the literature are not derived and are not listed.

Inputs
------
``output/results.json``, ``output/kat.json``, ``output/posthoc/h3_coverage.json`` and the
run files in ``output/runs``.

Outputs
-------
``paper_numbers.json`` at the repository root (``--write``); with ``--check``, exit status 1
when the committed file differs from a fresh derivation.

How to run
----------
``python scripts/paper_numbers.py --write`` or ``python scripts/paper_numbers.py --check``.

Status
------
Descriptive layer over the registered analysis; the H3 coverage and the H4 breakdown by
number of cells are post hoc and labelled so in the paper.

Author
------
Carlos Ulisses Flores (Codex Hash Ltda.), ORCID 0000-0002-6034-7765.
Repository: https://github.com/ulissesflores/mit507-yape-architecture-sim
"""

import argparse
import hashlib
import json
import statistics
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEST = ROOT / "paper_numbers.json"
SOURCES = (
    "output/results.json",
    "output/kat.json",
    "output/posthoc/h3_coverage.json",
    "output/runs/cost.jsonl",
    "output/runs/failure.jsonl",
)


def render(value, decimals, lang, percent=False, sign=False, prop=False):
    """Render a value as printed in one edition.

    Parameters
    ----------
    value : float
        Value (a share when ``percent`` is true).
    decimals : int
        Decimals printed.
    lang : str
        ``en`` (point, comma thousands) or ``pt`` (comma, point thousands).
    percent : bool
        Print ``100 value`` followed by ``%``.
    sign : bool
        Print an explicit sign; a minus is the Unicode minus.
    prop : bool
        A value that cannot exceed 1 (a share or a difference of shares): no zero before
        the decimal mark (APA 7, section 6.36).

    Returns
    -------
    str
        Printed text.
    """
    v = value * 100 if percent else value
    text = f"{abs(v):,.{decimals}f}"
    if prop and text.startswith("0."):
        text = text[1:]
    if lang == "pt":
        text = text.replace(",", "\0").replace(".", ",").replace("\0", ".")
    if v < 0:
        text = "\u2212" + text
    elif sign and v > 0:
        text = "+" + text
    return text + ("%" if percent else "")


def _load(name):
    """Read a committed JSON output.

    Parameters
    ----------
    name : str
        Path relative to the repository root.

    Returns
    -------
    object
        Parsed JSON.
    """
    return json.loads((ROOT / name).read_text())


def _lines(name):
    """Count the rows of a JSON-lines run file.

    Parameters
    ----------
    name : str
        Path relative to the repository root.

    Returns
    -------
    int
        Number of rows.
    """
    with open(ROOT / name) as fh:
        return sum(1 for _ in fh)


def derive():
    """Compute every printed number.

    Returns
    -------
    dict
        ``{"sources": {path: sha256}, "numbers": {name: entry}}``.
    """
    res = _load("output/results.json")
    kat = _load("output/kat.json")
    cover = _load("output/posthoc/h3_coverage.json")
    out = {}

    def put(name, value, decimals, source, percent=False, sign=False, prop=False):
        """Record one number with its renderings (arguments as in ``render``)."""
        out[name] = {
            "value": value,
            "decimals": decimals,
            "percent": percent,
            "en": render(value, decimals, "en", percent, sign, prop),
            "pt": render(value, decimals, "pt", percent, sign, prop),
            "source": source,
        }

    # Grid size.
    put("runs_cost", _lines("output/runs/cost.jsonl"), 0, "output/runs/cost.jsonl")
    put("runs_failure", _lines("output/runs/failure.jsonl"), 0, "output/runs/failure.jsonl")
    put("runs_total", out["runs_cost"]["value"] + out["runs_failure"]["value"], 0, "runs")

    # H1: validation.
    h1 = res["H1"]
    put("kat_rows", h1["rows"], 0, "output/results.json:H1")
    put("kat_mutants", h1["mutants"], 0, "output/results.json:H1")
    put("kat_transitions", h1["transition_tests"], 0, "output/results.json:H1")
    rel, paired, checks = {}, [], 0
    for row in kat["rows"]:
        for metric, m in row["metrics"].items():
            checks += 1
            if metric.startswith("G_"):
                rel.setdefault("G", []).append(abs(m["sim"][0] - m["formula"]))
            elif row.get("paired"):
                # Key-affinity rows compare each replication with its own formula.
                paired.append(abs(m["rel_dev"]))
            else:
                rel.setdefault(metric, []).append(abs(m["rel_dev"]))
    put("kat_metric_checks", checks, 0, "output/kat.json")
    for metric in ("p_wait", "mean_wait", "q_sojourn", "F"):
        put(f"kat_maxdev_{metric}", max(rel[metric]), 1, "output/kat.json", percent=True)
    put("kat_maxdev_G", max(rel["G"]), 3, "output/kat.json", prop=True)
    put("kat_paired_maxdev", max(paired), 1, "output/kat.json", percent=True)

    # H2: cost of splitting, round robin against the Bernoulli split.
    h2 = res["H2"]
    put("h2_cells", len(h2["cells"]), 0, "output/results.json:H2")
    put("h2_lower", sum(v["lower"] for v in h2["per_N"].values()), 0, "output/results.json:H2")
    cost = res["summaries"]["cost"]

    def q99(rho, router, n, service="exp", skew=0.0):
        """Mean p99 sojourn of one cost-grid arm (exponential service, no skew by default)."""
        row = [
            r
            for r in cost
            if r["rho"] == rho
            and r["router"] == router
            and r["N"] == n
            and r["service"] == service
            and r["skew"] == skew
        ]
        return row[0]["q99"][0]

    for rho in (0.8, 0.9):
        tag = f"{round(rho * 10)}"
        put(f"q99_pool_{tag}", q99(rho, "event", 1), 1, "output/results.json:summaries")
        for router in ("event", "round_robin", "shuffle_choice", "key"):
            put(f"q99_{router}_60_{tag}", q99(rho, router, 60), 1, "summaries")
    put("q99_key_12_8", q99(0.8, "key", 12), 1, "output/results.json:summaries")

    # H3: concentrate or dilute.
    h3 = res["H3"]
    clear = h3["clear_cells"]
    put("h3_clear", len(clear), 0, "output/results.json:H3")
    put("h3_agree", sum(c["obs_sign"] == c["pred_sign"] for c in clear), 0, "H3")
    put("h3_opposite", h3["n_opposite"], 0, "output/results.json:H3")
    put("h3_classc_cells", len(cover), 0, "output/posthoc/h3_coverage.json")
    reasons = Counter(c["reason"] for c in cover)
    put(
        "h3_undefined",
        reasons["prediction undefined in some replication (poison cell unstable)"],
        0,
        "posthoc",
    )
    put("h3_small", reasons["predicted difference below max(0.02, half the larger)"], 0, "posthoc")
    put("h3_signflip", reasons["predicted sign changes with crash intensity"], 0, "posthoc")
    inv = {c["b"]: c for c in clear if c["N"] == 12 and c["level"] == 0.5}
    put(
        "h3_inv_pos_obs",
        inv["0.01"]["diff_G"][0],
        3,
        "output/results.json:H3",
        sign=True,
        prop=True,
    )
    put(
        "h3_inv_pos_pred",
        inv["0.01"]["pred_diff"],
        3,
        "output/results.json:H3",
        sign=True,
        prop=True,
    )
    put(
        "h3_inv_neg_obs", inv["0.1"]["diff_G"][0], 3, "output/results.json:H3", sign=True, prop=True
    )
    put(
        "h3_inv_neg_pred",
        inv["0.1"]["pred_diff"],
        3,
        "output/results.json:H3",
        sign=True,
        prop=True,
    )
    calib = h3["calibration"]
    put("h3c_cells", len(calib), 0, "output/results.json:H3")
    err = [abs(c[f"obs_{a}"] - c[f"pred_{a}"]) for c in calib for a in ("event", "key")]
    put("h3c_maxerr", max(err), 3, "output/results.json:H3", prop=True)

    # H4: Equation (8) under independent crashes.
    h4 = res["H4"]["cells"]
    put("h4_cells", len(h4), 0, "output/results.json:H4")
    put("h4_pass", sum(c["pass"] for c in h4), 0, "output/results.json:H4")
    put("h4_share", res["H4"]["share_pass"], 1, "output/results.json:H4", percent=True)
    small = [c for c in h4 if c["N"] <= 4]
    put("h4_small_cells", len(small), 0, "output/results.json:H4")
    put("h4_small_pass", sum(c["pass"] for c in small), 0, "output/results.json:H4")
    large = [c for c in h4 if c["N"] >= 6]
    put("h4_large_cells", len(large), 0, "output/results.json:H4")
    put("h4_large_pass", sum(c["pass"] for c in large), 0, "output/results.json:H4")
    dev = [abs(c["F"][0] / c["pred"] - 1) for c in h4]
    put("h4_maxdev", max(dev), 1, "output/results.json:H4", percent=True)
    put("h4_meddev", statistics.median(dev), 1, "output/results.json:H4", percent=True)
    hw = [(c["F"][2] - c["F"][1]) / 2 / c["pred"] for c in h4 if c["N"] == 1]
    put("h4_n1_halfwidth", statistics.median(hw), 0, "output/results.json:H4", percent=True)

    # H5: shuffle sharding with a choice of two.
    a = res["H5"]["a_rare_poison"]
    put("h5a_cells", len(a["cells"]), 0, "output/results.json:H5")
    put("h5a_expected", a["expected"], 0, "output/results.json:H5")
    da = [c["diff_G"][0] for c in a["cells"]]
    put("h5a_min", min(da), 2, "output/results.json:H5", sign=True, prop=True)
    put("h5a_max", max(da), 2, "output/results.json:H5", sign=True, prop=True)
    b = res["H5"]["b_recovery"]
    put("h5b_cells", len(b), 0, "output/results.json:H5")
    # Observed share of the split's tail cost over the pool that shuffle sharding recovers.
    rec = []
    for c in b:
        pool = q99(c["rho"], "event", 1, c["service"])
        split = q99(c["rho"], "event", c["N"], c["service"])
        shuf = q99(c["rho"], "shuffle_choice", c["N"], c["service"])
        rec.append((split - shuf) / (split - pool))
    put("h5b_minrec", min(rec), 0, "output/results.json:summaries", percent=True)
    put("h5b_maxrec", max(rec), 0, "output/results.json:summaries", percent=True)
    c5 = res["H5"]["c_stability"]
    put("h5c_cells", len(c5), 0, "output/results.json:H5")
    put("h5c_minshare", min(c["share_stable"] for c in c5), 0, "H5", percent=True)
    d = res["H5"]["d_frequent_poison"]
    put("h5d_cells", len(d["cells"]), 0, "output/results.json:H5")
    put("h5d_expected", d["expected"], 0, "output/results.json:H5")
    put("h5d_opposite", d["opposite"], 0, "output/results.json:H5")
    dd = [c["diff_G"][0] for c in d["cells"] if c["N"] >= 30 and c["diff_G"][2] < 0]
    put("h5d_opp_min", min(dd), 2, "output/results.json:H5", sign=True, prop=True)
    put("h5d_opp_max", max(dd), 2, "output/results.json:H5", sign=True, prop=True)

    # H6: health-aware dilution as a capacity loss.
    h6 = res["H6"]["cells"]
    put("h6_cells", len(h6), 0, "output/results.json:H6")
    put("h6_collapse", sum(c["kind"] == "collapse" for c in h6), 0, "output/results.json:H6")
    put("h6_safe", sum(c["kind"] == "safe" for c in h6), 0, "output/results.json:H6")
    us = sorted({round(c["U"], 4) for c in h6 if c["kind"] == "collapse"})
    put("h6_umax", us[-1], 2, "output/results.json:H6")
    put("h6_umin", us[0], 2, "output/results.json:H6")

    sources = {s: hashlib.sha256((ROOT / s).read_bytes()).hexdigest() for s in SOURCES}
    return {"schema": "paper_numbers/1", "sources": sources, "numbers": out}


def main(argv=None):
    """Write or check ``paper_numbers.json``.

    Parameters
    ----------
    argv : list of str, optional
        Command-line arguments.

    Returns
    -------
    int
        Exit status.
    """
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--write", action="store_true")
    g.add_argument("--check", action="store_true")
    args = ap.parse_args(argv)
    fresh = derive()
    if args.write:
        DEST.write_text(json.dumps(fresh, indent=1, ensure_ascii=False) + "\n")
        print(f"{len(fresh['numbers'])} numbers -> {DEST.name}")
        return 0
    if json.loads(DEST.read_text()) != fresh:
        print("paper_numbers.json differs from a fresh derivation", file=sys.stderr)
        return 1
    print(f"paper_numbers.json: {len(fresh['numbers'])} numbers match")
    return 0


if __name__ == "__main__":
    sys.exit(main())

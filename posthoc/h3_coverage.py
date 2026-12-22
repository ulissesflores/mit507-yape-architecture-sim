# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Carlos Ulisses Flores (Codex Hash Ltda.)
"""Coverage of hypothesis H3: which registered class-C cells entered its test, and why not.

Post hoc and descriptive (not part of the registered analysis): for every class-C cell
(load, skew, poison level, N >= 2, budget) it reports how many of the 30 replications have a
finite Equation (11) prediction under each of the two routers (a prediction is undefined when
the poison key's cell is not stable, utilisation >= 0.95), and the registered reason the cell
was or was not a clear cell of H3. Reads ``output/runs/failure.jsonl``; writes
``output/posthoc/h3_coverage.json``.

Run: ``python posthoc/h3_coverage.py``.

Author: Carlos Ulisses Flores (ORCID 0000-0002-6034-7765).
Repository: https://github.com/ulissesflores/mit507-yape-architecture-sim
"""

import json
import math
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BUDGETS = ("0.001", "0.01", "0.05", "0.1")
FACTORS = ("0.7", "1", "1.3")


def load():
    """Group the class-C rows of the event and key routers.

    Returns
    -------
    dict
        (rho, skew, level, N, router) -> list of rows.
    """
    arms = defaultdict(list)
    with open(ROOT / "output" / "runs" / "failure.jsonl") as fh:
        for line in fh:
            r = json.loads(line)
            if r["scenario"] == "C" and r["router"] in ("event", "key") and r["N"] >= 2:
                arms[(r["rho"], r["skew"], r["level"], r["N"], r["router"])].append(r)
    return arms


def coverage():
    """Classify every class-C cell by the registered clear-cell rule.

    Returns
    -------
    list of dict
        One entry per cell with finite-prediction counts and the reason.
    """
    arms = load()
    out = []
    for (rho, skew, level, n, router), dil in sorted(arms.items()):
        if router != "event":
            continue
        key = arms[(rho, skew, level, n, "key")]
        for b in BUDGETS:
            finite = {
                arm: sum(math.isfinite(r[f"pred_G_{b}_1"]) for r in rows)
                for arm, rows in (("event", dil), ("key", key))
            }
            entry = {
                "rho": rho,
                "skew": skew,
                "level": level,
                "N": n,
                "b": b,
                "finite_event": finite["event"],
                "finite_key": finite["key"],
            }
            if min(finite.values()) < len(dil):
                entry["reason"] = "prediction undefined in some replication (poison cell unstable)"
            else:
                m = {
                    (arm, f): sum(r[f"pred_G_{b}_{f}"] for r in rows) / len(rows)
                    for arm, rows in (("event", dil), ("key", key))
                    for f in FACTORS
                }
                diffs = [m[("event", f)] - m[("key", f)] for f in FACTORS]
                big = max(abs(m[("event", "1")]), abs(m[("key", "1")]))
                entry["pred_diff"] = diffs[1]
                if len({math.copysign(1, d) if d else 0 for d in diffs}) != 1:
                    entry["reason"] = "predicted sign changes with crash intensity"
                elif abs(diffs[1]) < max(0.02, big / 2):
                    entry["reason"] = "predicted difference below max(0.02, half the larger)"
                else:
                    entry["reason"] = "clear"
            out.append(entry)
    return out


def main():
    """Write the coverage table and print a tally by reason and setting."""
    cells = coverage()
    dest = ROOT / "output" / "posthoc"
    dest.mkdir(parents=True, exist_ok=True)
    (dest / "h3_coverage.json").write_text(json.dumps(cells, indent=1))
    tally = defaultdict(lambda: defaultdict(int))
    for c in cells:
        tally[(c["rho"], c["skew"])][c["reason"]] += 1
    for k, v in sorted(tally.items()):
        print(k, dict(v))


if __name__ == "__main__":
    main()

# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Carlos Ulisses Flores (Codex Hash Ltda.)
"""Census of the decision families from parameters and key hashes only, before the grid.

For the registered seeds, counts the cells each hypothesis will test, using exactly the
selection rules of ``scripts/analyze.py`` but no simulated outcome (the stored design
quantities are recomputed from the seeds by ``run_grid.cost_design`` and
``run_grid.failure_design``). A family with no cell would make its hypothesis fail by
construction; the census shows that before any confirmatory number exists.

Writes ``output/design_census.json`` (frozen with the pre-registration).

Run: ``python scripts/design_census.py``.

Author: Carlos Ulisses Flores (ORCID 0000-0002-6034-7765).
Repository: https://github.com/ulissesflores/mit507-yape-architecture-sim
"""

import importlib.util
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from isolation import closed_form as cf  # noqa: E402

_spec = importlib.util.spec_from_file_location("run_grid", ROOT / "scripts" / "run_grid.py")
grid = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(grid)


def census():
    """Count the cells of every decision family.

    Returns
    -------
    dict
        Family name -> count (and the H5(c) eligible cells).
    """
    out = {}
    lam = {rho: rho * grid.SERVERS for rho in set(grid.COST_RHOS) | set(grid.FAIL_RHOS)}
    out["H2_cells"] = sum(
        cf.erlang_c(grid.SERVERS // n, lam[rho] / n) >= 0.05
        for rho in grid.COST_RHOS
        for _svc in grid.COST_SERVICES
        for n in grid.CELLS
        if n >= 2
    )
    stab = defaultdict(int)
    for rho in grid.COST_RHOS:
        for skew in (0.8, 1.1):
            for svc, _ in grid.COST_SERVICES:
                for rep in range(grid.REPS):
                    _, d = grid.cost_design(rho, skew, svc, rep)
                    for n, f in d.items():
                        if f["key_load_max"] >= 1 and f["shuffle_feasible"]:
                            stab[(rho, skew, svc, n)] += 1
    out["H5c_eligible_cells"] = sorted([list(k) + [v] for k, v in stab.items() if v >= 10])
    preds = defaultdict(list)
    for rho in grid.FAIL_RHOS:
        for skew in grid.FAIL_SKEWS:
            for level in (0.5, 5.0):
                for rep in range(grid.REPS):
                    _, d = grid.failure_design(rho, skew, "C", level, rep)
                    for (n, router), f in d.items():
                        if router in ("event", "key") and n >= 2:
                            preds[(rho, skew, level, n, router)].append(f)
    clear, calib, signs = 0, 0, defaultdict(set)
    for (rho, skew, level, n, router), rows in preds.items():
        if router != "event":
            continue
        key = preds[(rho, skew, level, n, "key")]
        for b in grid.BUDGETS:
            m = {
                (r, fac): float(np.mean([x[f"pred_G_{b:g}_{fac:g}"] for x in arm]))
                for r, arm in (("event", rows), ("key", key))
                for fac in grid.FACTORS
            }
            diffs = [m[("event", f)] - m[("key", f)] for f in grid.FACTORS]
            if np.isfinite(m[("event", 1.0)]) and np.isfinite(m[("key", 1.0)]):
                calib += 1
            if not np.all(np.isfinite(diffs)):
                continue
            big = max(abs(m[("event", 1.0)]), abs(m[("key", 1.0)]))
            if len({np.sign(x) for x in diffs}) == 1 and abs(diffs[1]) >= max(0.02, big / 2):
                clear += 1
                if n in (6, 12, 30):
                    signs[(rho, skew, level, n)].add(int(np.sign(diffs[1])))
    out["H3_clear_cells"] = clear
    out["H3_settings_with_both_predicted_signs"] = sum(v == {1, -1} for v in signs.values())
    out["H3c_cells"] = calib
    h4 = 0
    for rho in grid.FAIL_RHOS:
        for skew in grid.FAIL_SKEWS:
            cells = defaultdict(list)
            for rep in range(grid.REPS):
                _, d = grid.failure_design(rho, skew, "B", 0.01, rep)
                for (n, router), f in d.items():
                    if router in grid.STATIC:
                        cells[(n, router)].append(f["pred_F"])
            h4 += sum(bool(np.isfinite(np.mean(v))) for v in cells.values())
    out["H4_cells"] = h4
    out["H5a_cells"] = len(grid.FAIL_RHOS) * len(grid.FAIL_SKEWS) * 3 * 2
    out["H5d_cells"] = len(grid.FAIL_RHOS) * len(grid.FAIL_SKEWS) * 3
    h5b = 0
    for rho in (0.8, 0.9):
        q_pool = cf.mmm_mixture([lam[rho]], grid.SERVERS)["q_sojourn"]
        for n in (12, 30, 60):
            gap = cf.mmm_mixture([lam[rho] / n] * n, grid.SERVERS // n)["q_sojourn"] - q_pool
            h5b += 2 * (gap >= 0.5)
    out["H5b_cells"] = h5b
    h6 = {"collapse": 0, "safe": 0}
    for rho in grid.FAIL_RHOS:
        for level in (0.5, 5.0):
            for n in grid.CELLS:
                if n < 6:
                    continue
                u = cf.health_aware_utilisation(rho, n, level)
                if u >= 1.05:
                    h6["collapse"] += len(grid.FAIL_SKEWS)
                elif u <= 0.85:
                    h6["safe"] += len(grid.FAIL_SKEWS)
    out["H6_cells"] = h6
    return out


def main():
    """Write the census.

    Returns
    -------
    int
        0.
    """
    res = census()
    (ROOT / "output").mkdir(exist_ok=True)
    (ROOT / "output" / "design_census.json").write_text(json.dumps(res, indent=1))
    print(json.dumps({k: v for k, v in res.items() if k != "H5c_eligible_cells"}))
    print("H5c eligible cells:", len(res["H5c_eligible_cells"]))
    return 0


if __name__ == "__main__":
    sys.exit(main())

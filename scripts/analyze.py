# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Carlos Ulisses Flores (Codex Hash Ltda.)
"""Pre-registered analysis: inventory check, validation gate, verdict of every hypothesis.

Reads ``output/runs/{cost,failure}.jsonl`` and their manifests (``run_grid.py``) and
``output/kat.json`` (``python -m isolation.kat``); writes ``output/results.json``.
Decision rules are copied from ``data/PREREGISTRATION.md`` section 6 and must not change
after the grid is run.

Order of checks, each fatal (exit 3, nothing written):

1. the freeze: the code, the environment lock and the validation records match the
   frozen pre-registration and both timestamps verify (skipped in a dry run);
2. the validation gate (H1): ``kat.json`` was produced by the current code, lists the
   registered rows and mutants, every row passes, every mutant is killed and every
   transition test passes; ``semantic_mutants.json`` reports every planted defect killed;
3. the inventory: every registered cell has exactly the replications ``0..29``, no row
   is missing, duplicated or extra, every row carries the registered seed base and no
   row is a dry run, the file hashes match the manifests, every row's seed and stored
   predictions equal the values recomputed here from the parameters, and two workloads per
   grid, chosen by the file hash, re-run to identical rows.

Inference: comparisons between routers are paired by replication (common random
numbers). Each lettered hypothesis is its own family (H2, H3a+b, H4, H5a, H5b, H5d);
within a family a comparison is significant when its ``1 - 0.05 / K`` Student-t
interval over the 30 replications excludes zero, ``K`` being the number of comparisons
in that family (H4: equivalence with simultaneous ``1 - 0.10 / K`` intervals). Every
value used to select or sign a cell comes from the closed forms and the key hashes,
never from a simulated outcome.

Run: ``python scripts/analyze.py`` (``--dry-run RUNS_DIR OUT`` for a pipeline test).

Author: Carlos Ulisses Flores (ORCID 0000-0002-6034-7765).
Repository: https://github.com/ulissesflores/mit507-yape-architecture-sim
"""

import ast
import hashlib
import importlib.util
import json
import math
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import t as student_t

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from isolation import closed_form as cf  # noqa: E402
from isolation import kat as kat_mod  # noqa: E402

_spec = importlib.util.spec_from_file_location("run_grid", ROOT / "scripts" / "run_grid.py")
grid = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(grid)
_spec = importlib.util.spec_from_file_location(
    "mutate_semantics", ROOT / "scripts" / "mutate_semantics.py"
)
mutate = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(mutate)

BUDGETS = ("0.001", "0.01", "0.05", "0.1")
DOWN = grid.DOWN
DRIFT_MAX = 1.5  # H5(c) outcome threshold (a measured result, never a selector)
COST_KEY = ("rho", "skew", "service", "router", "N")
FAIL_KEY = ("rho", "skew", "scenario", "level", "router", "N")


class Refused(Exception):
    """A fatal check failed; the analysis writes nothing."""


def interval(x, alpha=0.05):
    """Mean and two-sided ``1 - alpha`` Student-t interval.

    Parameters
    ----------
    x : sequence of float
        One value per replication.
    alpha : float
        Error level of the interval.

    Returns
    -------
    list of float
        ``[mean, low, high, n]``; non-finite values make the whole interval NaN.
    """
    x = np.asarray(x, float)
    if x.size < 2 or not np.all(np.isfinite(x)):
        return [float("nan")] * 3 + [int(x.size)]
    h = student_t.ppf(1 - alpha / 2, x.size - 1) * x.std(ddof=1) / math.sqrt(x.size)
    return [float(x.mean()), float(x.mean() - h), float(x.mean() + h), int(x.size)]


def sign_of(ci):
    """Sign of an interval: +1 above zero, -1 below zero, 0 otherwise.

    Parameters
    ----------
    ci : list of float
        ``[mean, low, high, n]``.

    Returns
    -------
    int
        Significant sign.
    """
    if ci[1] > 0:
        return 1
    if ci[2] < 0:
        return -1
    return 0


def expected_cells(name):
    """Return the registered cells of one grid, from the constants of ``run_grid.py``.

    Parameters
    ----------
    name : str
        ``cost`` or ``failure``.

    Returns
    -------
    set of tuple
        Cell keys (``COST_KEY`` or ``FAIL_KEY`` order).
    """
    if name == "cost":
        return {
            (rho, s, svc, r, n)
            for rho in grid.COST_RHOS
            for s in grid.COST_ROUTERS
            for svc, _ in grid.COST_SERVICES
            for r in grid.COST_ROUTERS[s]
            for n in grid.CELLS
        }
    return {
        (rho, s, sc, lv, r, n)
        for rho in grid.FAIL_RHOS
        for s in grid.FAIL_SKEWS
        for sc, lv in grid.FAIL_SCENARIOS
        for r in grid.FAIL_ROUTERS
        for n in grid.CELLS
    }


def load(name, runs_dir, dry_run=False):
    """Load one grid and check its inventory against the registered design.

    Parameters
    ----------
    name : str
        ``cost`` or ``failure``.
    runs_dir : pathlib.Path
        Folder of the run files.
    dry_run : bool
        Accept rows marked as a dry run (pipeline test only).

    Returns
    -------
    dict
        Cell key -> {rep: row}.

    Raises
    ------
    Refused
        When the inventory differs from the registered grid.
    """
    path = runs_dir / f"{name}.jsonl"
    manifest = json.loads((runs_dir / f"{name}.manifest.json").read_text())
    if hashlib.sha256(path.read_bytes()).hexdigest() != manifest["sha256"]:
        raise Refused(f"{name}: file hash differs from its manifest")
    if not dry_run and (
        manifest["seed_base"] != grid.REGISTERED_SEED_BASE
        or manifest["reps"] != grid.REPS
        or manifest["dry_run"]
    ):
        raise Refused(f"{name}: manifest is not the registered run")
    keys = COST_KEY if name == "cost" else FAIL_KEY
    reps = manifest["reps"] if dry_run else grid.REPS
    cells = defaultdict(dict)
    for line in path.read_text().splitlines():
        r = json.loads(line)
        if not dry_run and (r["dry_run"] or r["seed_base"] != grid.REGISTERED_SEED_BASE):
            raise Refused(f"{name}: row from a dry run or another seed base")
        k = tuple(r[f] for f in keys)
        if r["rep"] in cells[k]:
            raise Refused(f"{name}: duplicated row {k} rep {r['rep']}")
        cells[k][r["rep"]] = r
    if set(cells) != expected_cells(name):
        raise Refused(f"{name}: cells differ from the registered grid")
    bad = [k for k, arm in cells.items() if set(arm) != set(range(reps))]
    if bad:
        raise Refused(f"{name}: {len(bad)} cells without replications 0..{reps - 1}")
    check_design(name, cells, manifest["seed_base"])
    spot_replicate(name, cells, manifest["sha256"])
    return cells


def spot_replicate(name, cells, digest, k=2):
    """Re-run ``k`` workloads chosen by the file hash and require identical rows.

    The workloads are picked from the digest of the run file, so the choice is fixed by
    the data and not by the analyst; every metric of every router and ``N`` of those
    workloads must equal the stored value (the simulator is deterministic given the seed).

    Parameters
    ----------
    name : str
        ``cost`` or ``failure``.
    cells : dict
        Cell key -> {rep: row}.
    digest : str
        SHA-256 of the run file.
    k : int
        Number of workloads re-run.

    Raises
    ------
    Refused
        When a re-run row differs from the stored one.
    """
    if name == "cost":
        sigma = dict(grid.COST_SERVICES)
        works = sorted(
            {
                (rho, s, svc, sigma[svc], rep)
                for (rho, s, svc, _, _), arm in cells.items()
                for rep in arm
            }
        )
        fn, keys = grid.cost_task, COST_KEY
    else:
        works = sorted(
            {(rho, s, sc, lv, rep) for (rho, s, sc, lv, _, _), arm in cells.items() for rep in arm}
        )
        fn, keys = grid.failure_task, FAIL_KEY
    start = int(digest[:12], 16)
    for i in range(k):
        task = works[(start + i * 7919) % len(works)]
        for row in fn(task):
            stored = cells[tuple(row[f] for f in keys)][row["rep"]]
            for f, v in row.items():
                if isinstance(v, (int, float)) and not _same(stored[f], v):
                    raise Refused(f"{name}: re-run of {task} gives a different {f}")


def _same(a, b):
    """Equality of stored and recomputed values (NaN equals NaN; floats to 1e-12).

    Parameters
    ----------
    a, b : object
        Values.

    Returns
    -------
    bool
        True when equal.
    """
    if isinstance(a, bool) or isinstance(b, bool):
        return a == b
    a, b = float(a), float(b)
    return (math.isnan(a) and math.isnan(b)) or math.isclose(a, b, rel_tol=1e-12, abs_tol=1e-15)


def check_design(name, cells, seed_base):
    """Recompute every row's seed and stored design fields from the parameters.

    Parameters
    ----------
    name : str
        ``cost`` or ``failure``.
    cells : dict
        Cell key -> {rep: row}.
    seed_base : int
        Seed base the grid was run with (the registered one outside a dry run).

    Raises
    ------
    Refused
        When a stored seed or prediction differs from its recomputation.
    """
    grid._set_seed_base(seed_base)
    designs = {}
    for k, arm in cells.items():
        for rep, row in arm.items():
            if name == "cost":
                rho, skew, svc, _, n = k
                wk = (rho, skew, svc, rep)
                if wk not in designs:
                    designs[wk] = grid.cost_design(rho, skew, svc, rep)
                seed, fields = designs[wk][0], designs[wk][1][n]
            else:
                rho, skew, sc, level, router, n = k
                wk = (rho, skew, sc, level, rep)
                if wk not in designs:
                    designs[wk] = grid.failure_design(rho, skew, sc, level, rep)
                seed, fields = designs[wk][0], designs[wk][1][(n, router)]
            if row["seed"] != seed:
                raise Refused(f"{name}: seed of {k} rep {rep} differs from the registered one")
            for f, v in fields.items():
                if f not in row or not _same(row[f], v):
                    raise Refused(
                        f"{name}: stored {f} of {k} rep {rep} differs from its recomputation"
                    )


def kat_gate(path, mutants_path):
    """H1, the validation gate.

    Parameters
    ----------
    path : pathlib.Path
        ``output/kat.json``.
    mutants_path : pathlib.Path
        ``output/semantic_mutants.json``.

    Returns
    -------
    dict
        Gate summary.

    Raises
    ------
    Refused
        When the gate did not pass or the record does not belong to the current code.
    """
    kat = json.loads(path.read_text())
    sem_mut = json.loads(mutants_path.read_text())
    rows_ok = sum(r["pass"] for r in kat["rows"])
    killed = sum(m["killed"] for m in kat["mutants"])
    summary = {
        "rows_pass": rows_ok,
        "rows": len(kat["rows"]),
        "mutants_killed": killed,
        "mutants": len(kat["mutants"]),
        "transition_tests": len(kat["semantics"]),
        "semantic_mutants_killed": sum(v["killed"] for v in sem_mut.values()),
        "semantic_mutants": len(sem_mut),
        "pass": bool(kat["gate_pass"]),
    }
    tests = sorted(
        n.name
        for n in ast.parse((ROOT / "tests" / "test_semantics.py").read_text()).body
        if isinstance(n, ast.FunctionDef) and n.name.startswith("test_")
    )
    checks = {
        "code": kat["code_sha256"] == kat_mod.code_fingerprint(),
        "rows": [r["row"] for r in kat["rows"]] == kat_mod.EXPECTED_ROWS
        and rows_ok == len(kat_mod.EXPECTED_ROWS),
        "mutants": [m["mutant"] for m in kat["mutants"]] == [m[0] for m in kat_mod.MUTANTS]
        and killed == len(kat_mod.MUTANTS),
        "transitions": sorted(kat["semantics"]) == tests
        and len(tests) == 10
        and all(kat["semantics"].values()),
        "semantic_mutants": list(sem_mut) == list(mutate.MUTANTS)
        and all(v["killed"] for v in sem_mut.values()),
        "gate": bool(kat["gate_pass"]),
    }
    if not all(checks.values()):
        raise Refused(f"validation gate failed: {checks} {summary}")
    return summary


def paired_values(a, b, metric):
    """Per-replication differences ``a - b`` of a metric.

    Parameters
    ----------
    a, b : dict
        {rep: row} of two arms.
    metric : str
        Metric name.

    Returns
    -------
    list of float
        Differences.
    """
    return [a[r][metric] - b[r][metric] for r in sorted(a)]


def median_drift(arm):
    """Median drift of an arm.

    Parameters
    ----------
    arm : dict
        {rep: row}.

    Returns
    -------
    float
        Median of the per-replication drift.
    """
    return float(np.median([r["drift"] for r in arm.values()]))


def h2_round_robin_vs_event(cost):
    """H2: where the split queues, round robin lowers p99 relative to the Bernoulli split.

    Cells, selected from parameters only (Erlang C, Equation 1): ``N >= 2``, no key skew,
    and a waiting probability of at least 5% for the Bernoulli split. Pass when, for every
    ``N`` with at least one such cell, at least 90% of its cells are significantly lower
    under round robin and none is significantly higher. The drift of each arm is reported,
    not used to select.

    Parameters
    ----------
    cost : dict
        Cost-grid cells.

    Returns
    -------
    dict
        Cells, per-N tallies and verdict.
    """
    cand = []
    for rho, skew, svc, router, n in cost:
        if router != "round_robin" or skew != 0.0 or n < 2:
            continue
        if cf.erlang_c(grid.SERVERS // n, rho * grid.SERVERS / n) >= 0.05:
            cand.append((rho, svc, n))
    alpha = 0.05 / max(len(cand), 1)
    cells = []
    for rho, svc, n in sorted(cand):
        rr, ev = cost[(rho, 0.0, svc, "round_robin", n)], cost[(rho, 0.0, svc, "event", n)]
        d = interval(paired_values(rr, ev, "q_sojourn"), alpha)
        cells.append(
            {
                "rho": rho,
                "service": svc,
                "N": n,
                "diff_q99": d,
                "sign": sign_of(d),
                "drift_median_rr": median_drift(rr),
                "drift_median_event": median_drift(ev),
            }
        )
    per_n = {}
    for n in sorted({c[2] for c in cand}):
        sub = [c for c in cells if c["N"] == n]
        per_n[n] = {
            "cells": len(sub),
            "lower": sum(c["sign"] == -1 for c in sub),
            "higher": sum(c["sign"] == 1 for c in sub),
        }
    ok = bool(cells) and all(
        v["lower"] >= 0.9 * v["cells"] and v["higher"] == 0 for v in per_n.values()
    )
    return {"cells": cells, "per_N": per_n, "pass": bool(ok)}


def _pred(arm, b, f):
    """Mean over replications of a stored Equation (11) prediction.

    Parameters
    ----------
    arm : dict
        {rep: row}.
    b : str
        Budget label.
    f : float
        Intensity factor.

    Returns
    -------
    float
        Mean prediction (NaN if any replication's poison cell is unstable).
    """
    return float(np.mean([r[f"pred_G_{b}_{f:g}"] for r in arm.values()]))


def h3_concentrate_vs_dilute(fail):
    """H3: the sign of ``G_b(Bernoulli split) - G_b(key affinity)`` follows Equation (11).

    Class C, ``N >= 2``. A cell (load, skew, poison level, N, budget) is clear when the
    predicted difference keeps its sign with the crash intensity scaled by 0.7, 1 and 1.3
    and its magnitude is at least 0.02 (and at least half of the larger prediction).
    (a) sign: at least 90% of clear cells significant in the predicted direction and none
    in the opposite one; (b) inversion: for some (load, skew, poison level, N) with
    ``N`` in {6, 12, 30}, two budgets give significant results of opposite predicted
    sign. (c) calibration, reported separately (H3c): the mean observed ``G_b`` of both
    routers lies within 0.10 of Equation (11) in at least 80% of class-C cells (a cell
    counts only when both routers are within 0.10).

    Parameters
    ----------
    fail : dict
        Failure-grid cells.

    Returns
    -------
    dict
        Cells, calibration and verdicts.
    """
    clear, calib = [], []
    for (rho, skew, sc, level, router, n), dil in fail.items():
        if sc != "C" or router != "event" or n < 2:
            continue
        key = fail[(rho, skew, sc, level, "key", n)]
        for b in BUDGETS:
            diffs = [_pred(dil, b, f) - _pred(key, b, f) for f in grid.FACTORS]
            pair = {}
            for arm, label in ((dil, "event"), (key, "key")):
                pair[label] = (
                    float(np.mean([r[f"G_{b}"] for r in arm.values()])),
                    _pred(arm, b, 1.0),
                )
            if all(np.isfinite(p) for _, p in pair.values()):
                calib.append(
                    {
                        "rho": rho,
                        "skew": skew,
                        "level": level,
                        "N": n,
                        "b": b,
                        **{f"obs_{k}": o for k, (o, _) in pair.items()},
                        **{f"pred_{k}": p for k, (_, p) in pair.items()},
                        "ok": all(abs(o - p) <= 0.10 for o, p in pair.values()),
                    }
                )
            if not np.all(np.isfinite(diffs)):
                continue
            mid = diffs[1]
            big = max(abs(_pred(dil, b, 1.0)), abs(_pred(key, b, 1.0)))
            if len({np.sign(d) for d in diffs}) == 1 and abs(mid) >= max(0.02, big / 2):
                clear.append(
                    {
                        "rho": rho,
                        "skew": skew,
                        "level": level,
                        "N": n,
                        "b": b,
                        "pred_diff": mid,
                        "pred_sign": int(np.sign(mid)),
                        "values": paired_values(dil, key, f"G_{b}"),
                    }
                )
    alpha = 0.05 / max(len(clear), 1)
    for c in clear:
        c["diff_G"] = interval(c.pop("values"), alpha)
        c["obs_sign"] = sign_of(c["diff_G"])
    agree = sum(c["obs_sign"] == c["pred_sign"] for c in clear)
    opposite = sum(c["obs_sign"] == -c["pred_sign"] for c in clear)
    groups = defaultdict(set)
    for c in clear:
        if c["N"] in (6, 12, 30) and c["obs_sign"] == c["pred_sign"]:
            groups[(c["rho"], c["skew"], c["level"], c["N"])].add(c["pred_sign"])
    inversion = [list(k) for k, v in groups.items() if v == {1, -1}]
    share = agree / len(clear) if clear else 0.0
    calib_share = float(np.mean([c["ok"] for c in calib])) if calib else 0.0
    return {
        "clear_cells": clear,
        "agreement": share,
        "n_opposite": opposite,
        "inversions": inversion,
        "calibration": calib,
        "calibration_share": calib_share,
        "pass": bool(clear and share >= 0.9 and opposite == 0 and inversion),
        "pass_H3c": bool(calib_share >= 0.8),
    }


def h4_class_b(fail):
    """H4: under independent crashes, static routers follow Equation (8).

    Cells: class B, every static router (Bernoulli split, round robin, key affinity,
    random shuffle), every N, cells where the closed form is defined (every cell below
    utilisation 0.95). Equivalence: the ``1 - 0.10 / K`` interval of the mean ``F`` lies
    within 15% of the prediction (two one-sided tests, Bonferroni over the ``K`` cells).
    Pass if at least 90% of cells are equivalent. The
    downtime component ``u`` does not depend on ``N``; the kill component does, through
    the sojourn time of the cell.

    Parameters
    ----------
    fail : dict
        Failure-grid cells.

    Returns
    -------
    dict
        Cells and verdict.
    """
    sel = []
    for (rho, skew, sc, _level, router, n), arm in fail.items():
        if sc != "B" or router not in grid.STATIC:
            continue
        pred = float(np.mean([r["pred_F"] for r in arm.values()]))
        if np.isfinite(pred):
            sel.append((rho, skew, router, n, arm, pred))
    cells = []
    for rho, skew, router, n, arm, pred in sel:
        f = interval([r["F"] for r in arm.values()], 0.10 / max(len(sel), 1))
        ok = 0.85 * pred <= f[1] and f[2] <= 1.15 * pred
        cells.append(
            {
                "rho": rho,
                "skew": skew,
                "router": router,
                "N": n,
                "F": f,
                "pred": pred,
                "pass": bool(ok),
            }
        )
    share = sum(c["pass"] for c in cells) / len(cells) if cells else 0.0
    return {"cells": cells, "share_pass": share, "pass": bool(cells and share >= 0.9)}


def h5_shuffle_choice(fail, cost):
    """H5: shuffle sharding with choice of two against key affinity.

    (a) rare poison (``theta D = 0.5``), budgets 0.05 and 0.1, ``N`` in {12, 30, 60}:
    ``G_b`` lower than under key affinity in at least 90% of cells, none higher.
    (b) cost recovery, no skew, loads 0.8 and 0.9, both service laws, ``N`` in
    {12, 30, 60}, cells where Equation (4) gives the split a p99 cost of at least 0.5
    over the pool (exponential service; the same cells for both laws): the contrast
    ``(q_event - q_shuffle) - 0.5 (q_event - q_pool)`` has a positive mean in every cell
    and is significant in at least 90%.
    (c) stability under skew: replications where key affinity is unstable but a stable
    split over the two shuffle cells exists; in every cell with at least 10 of them,
    shuffle-choice drift is at most 1.5 in at least 90%; no eligible cell = fail.
    (d) frequent poison (``theta D = 5``), budget 0.01, ``N`` in {12, 30, 60}: ``G_b``
    higher than under key affinity (rerouting spreads kills to clients that share one
    cell with the poison key) in at least 90% of cells, none lower.

    Parameters
    ----------
    fail : dict
        Failure-grid cells.
    cost : dict
        Cost-grid cells.

    Returns
    -------
    dict
        The four parts and the verdict (pass = a and b and c; d reported separately).
    """

    def contrast(level, budgets, want):
        """Paired shuffle-minus-key ``G_b`` cells of one poison level, Bonferroni within."""
        rows = []
        for (rho, skew, sc, lv, router, n), arm in fail.items():
            if sc == "C" and lv == level and router == "shuffle_choice" and n in (12, 30, 60):
                for b in budgets:
                    rows.append(
                        {
                            "rho": rho,
                            "skew": skew,
                            "N": n,
                            "b": b,
                            "values": paired_values(
                                arm, fail[(rho, skew, sc, lv, "key", n)], f"G_{b}"
                            ),
                        }
                    )
        alpha = 0.05 / max(len(rows), 1)
        for r in rows:
            r["diff_G"] = interval(r.pop("values"), alpha)
            r["sign"] = sign_of(r["diff_G"])
        hit = sum(r["sign"] == want for r in rows)
        miss = sum(r["sign"] == -want for r in rows)
        ok = bool(rows) and hit >= 0.9 * len(rows) and miss == 0
        return {"cells": rows, "expected": hit, "opposite": miss, "pass": bool(ok)}

    part_a = contrast(0.5, ("0.05", "0.1"), -1)
    part_d = contrast(5.0, ("0.01",), 1)
    rec = []
    for rho in (0.8, 0.9):
        for svc, _ in grid.COST_SERVICES:
            pool = cost[(rho, 0.0, svc, "event", 1)]
            lam = rho * grid.SERVERS
            q_pool = cf.mmm_mixture([lam], grid.SERVERS)["q_sojourn"]
            for n in (12, 30, 60):
                ev = cost[(rho, 0.0, svc, "event", n)]
                sc_ = cost[(rho, 0.0, svc, "shuffle_choice", n)]
                gap = cf.mmm_mixture([lam / n] * n, grid.SERVERS // n)["q_sojourn"] - q_pool
                if gap < 0.5:
                    continue
                vals = [
                    (ev[r]["q_sojourn"] - sc_[r]["q_sojourn"])
                    - 0.5 * (ev[r]["q_sojourn"] - pool[r]["q_sojourn"])
                    for r in sorted(ev)
                ]
                rec.append(
                    {"rho": rho, "service": svc, "N": n, "predicted_gap": gap, "values": vals}
                )
    alpha = 0.05 / max(len(rec), 1)
    for r in rec:
        r["contrast"] = interval(r.pop("values"), alpha)
    pass_b = bool(
        rec
        and all(r["contrast"][0] > 0 for r in rec)
        and sum(r["contrast"][1] > 0 for r in rec) >= 0.9 * len(rec)
    )
    stab = []
    for (rho, skew, svc, router, n), arm in cost.items():
        if router != "shuffle_choice" or skew == 0.0:
            continue
        key = cost[(rho, skew, svc, "key", n)]
        elig = [
            r for r in sorted(arm) if key[r]["key_load_max"] >= 1 and arm[r]["shuffle_feasible"]
        ]
        if len(elig) < 10:
            continue
        ok = float(
            np.mean([np.isfinite(arm[r]["drift"]) and arm[r]["drift"] <= DRIFT_MAX for r in elig])
        )
        stab.append(
            {
                "rho": rho,
                "skew": skew,
                "service": svc,
                "N": n,
                "eligible": len(elig),
                "share_stable": ok,
            }
        )
    pass_c = bool(stab and all(s["share_stable"] >= 0.9 for s in stab))
    return {
        "a_rare_poison": part_a,
        "b_recovery": rec,
        "c_stability": stab,
        "d_frequent_poison": part_d,
        "pass_a": part_a["pass"],
        "pass_b": pass_b,
        "pass_c": pass_c,
        "pass_d": part_d["pass"],
        "pass": bool(part_a["pass"] and pass_b and pass_c),
    }


def h6_health_aware(fail):
    """H6: health-aware dilution of a poison key is a capacity loss (Equation 10).

    Class C, Bernoulli split among live cells, ``N >= 6``. With ``U`` from Equation (10),
    clear collapse cells have ``U >= 1.05`` and clear safe cells ``U <= 0.85``. Per
    replication, ``bad_share`` is the share of measured requests that failed or took
    longer than 10. Prediction: in collapse cells ``bad_share >= 0.8 (1 - 1 / U)`` in at
    least 80% of replications (served throughput cannot exceed the mean live capacity, so
    this side is a consistency check of Equation 10); in safe cells ``bad_share <= 0.05``
    in at least 80% of replications.

    Parameters
    ----------
    fail : dict
        Failure-grid cells.

    Returns
    -------
    dict
        Clear cells and verdict.
    """
    cells = []
    for (rho, skew, sc, level, router, n), arm in fail.items():
        if sc != "C" or router != "event_health" or n < 6:
            continue
        u = cf.health_aware_utilisation(rho, n, level)
        bad = np.array([r["bad_share"] for r in arm.values()])
        if u >= 1.05:
            share = float(np.mean(bad >= 0.8 * (1 - 1 / u)))
            kind = "collapse"
        elif u <= 0.85:
            share = float(np.mean(bad <= 0.05))
            kind = "safe"
        else:
            continue
        cells.append(
            {
                "rho": rho,
                "skew": skew,
                "level": level,
                "N": n,
                "U": u,
                "kind": kind,
                "share_as_predicted": share,
                "pass": share >= 0.8,
            }
        )
    kinds = {c["kind"] for c in cells}
    return {
        "cells": cells,
        "pass": bool(kinds == {"collapse", "safe"} and all(c["pass"] for c in cells)),
    }


def summaries(cost, fail):
    """Descriptive tables for figures (not hypothesis tests; ``Glat`` is exploratory).

    Parameters
    ----------
    cost : dict
        Cost-grid cells.
    fail : dict
        Failure-grid cells.

    Returns
    -------
    dict
        Mean and 95% interval per cell for the main metrics.
    """
    out = {"cost": [], "failure": []}
    for k, arm in sorted(cost.items()):
        rows = list(arm.values())
        out["cost"].append(
            {
                **dict(zip(COST_KEY, k, strict=True)),
                "q99": interval([r["q_sojourn"] for r in rows]),
                "p_wait": interval([r["p_wait"] for r in rows]),
                "p_key_unstable": float(np.mean([r["key_load_max"] >= 1 for r in rows])),
                "drift_median": median_drift(arm),
            }
        )
    for k, arm in sorted(fail.items()):
        rows = list(arm.values())
        item = {
            **dict(zip(FAIL_KEY, k, strict=True)),
            "F": interval([r["F"] for r in rows]),
            "bad_share": interval([r["bad_share"] for r in rows]),
        }
        for b in BUDGETS:
            item[f"G_{b}"] = interval([r[f"G_{b}"] for r in rows])
            item[f"Glat_{b}_exploratory"] = interval([r[f"Glat_{b}"] for r in rows])
            if f"pred_G_{b}_1" in rows[0]:
                item[f"pred_G_{b}"] = float(np.mean([r[f"pred_G_{b}_1"] for r in rows]))
        if "pred_F" in rows[0]:
            item["pred_F"] = float(np.mean([r["pred_F"] for r in rows]))
        out["failure"].append(item)
    return out


def main(argv=None):
    """Run the checks, compute every verdict and write ``output/results.json``.

    Parameters
    ----------
    argv : list of str, optional
        ``["--dry-run", runs_dir, out_path]`` for a pipeline test.

    Returns
    -------
    int
        0 when the results were written (a failed hypothesis is a result), 3 when a fatal
        check refused the analysis.
    """
    argv = argv or []
    dry = bool(argv) and argv[0] == "--dry-run"
    runs_dir = Path(argv[1]) if dry else ROOT / "output" / "runs"
    out = Path(argv[2]) if dry else ROOT / "output" / "results.json"
    try:
        if not dry:
            import subprocess

            frozen = subprocess.run(
                [sys.executable, str(ROOT / "scripts" / "freeze_prereg.py"), "--check-stamped"],
                cwd=ROOT,
            )
            if frozen.returncode != 0:
                raise Refused("code or records differ from the frozen pre-registration")
        gate = kat_gate(ROOT / "output" / "kat.json", ROOT / "output" / "semantic_mutants.json")
        cost = load("cost", runs_dir, dry)
        fail = load("failure", runs_dir, dry)
    except Refused as exc:
        print(f"refused: {exc}")
        return 3
    res = {
        "dry_run": dry,
        "H1": gate,
        "H2": h2_round_robin_vs_event(cost),
        "H3": h3_concentrate_vs_dilute(fail),
        "H4": h4_class_b(fail),
        "H5": h5_shuffle_choice(fail, cost),
        "H6": h6_health_aware(fail),
        "summaries": summaries(cost, fail),
    }
    out.write_text(json.dumps(res, indent=1, sort_keys=True, default=float))
    for h in ("H1", "H2", "H3", "H4", "H5", "H6"):
        print(h, "PASS" if res[h]["pass"] else "FAIL")
    print(
        "H3c",
        "PASS" if res["H3"]["pass_H3c"] else "FAIL",
        "| H5d",
        "PASS" if res["H5"]["pass_d"] else "FAIL",
    )
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))

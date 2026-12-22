# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Carlos Ulisses Flores (Codex Hash Ltda.)
"""Run the pre-registered confirmatory grid and write one JSON line per run.

Two grids (``data/PREREGISTRATION.md``, section 5):

* ``cost``: no failures; queueing cost of splitting ``c = 120`` servers into ``N`` cells
  under each router, load, key skew and service distribution;
* ``failure``: coupled queueing and crashes; class C poison key at two rates and class B
  independent crashes, under six routers.

Seeds are derived by ``numpy.random.SeedSequence([SEED_BASE, grid, load, skew, ...,
replication])`` with ``SEED_BASE = 41,000,000`` and so never coincide with the pilot
(1000+, 5000+, 7000), the known-answer tests (31,000,000+) or the smoke test (999,000+).
Every router and cell count of a replication shares the same workload (common random
numbers).

Every row also carries design predictions computed from the parameters and the key
hashes only, never from simulated outcomes: the closed-form share of clients over each
error budget (Equation 11) for key affinity and the Bernoulli split under class C, the
closed-form failed fraction (Equation 8) for static routers under class B, and, in the
cost grid, whether a stable split of every key over its two shuffle cells exists
(a linear feasibility problem).

Confirmatory mode is the default: it refuses to run unless the code matches the frozen
pre-registration hashes (``scripts/freeze_prereg.py --check``), uses the registered seed
base and replication count, and writes to ``output/runs``. Any override (``--reps``,
``--seed-base``) is a dry run: rows are marked ``dry_run`` and must go to another folder.

Run: ``python scripts/run_grid.py cost|failure [--workers K]``.
Outputs: ``output/runs/{cost,failure}.jsonl`` and ``output/runs/{cost,failure}.manifest.json``.

Author: Carlos Ulisses Flores (ORCID 0000-0002-6034-7765).
Repository: https://github.com/ulissesflores/mit507-yape-architecture-sim
"""

import argparse
import functools
import hashlib
import json
import math
import os
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scipy.optimize import linprog  # noqa: E402

from isolation import closed_form as cf  # noqa: E402
from isolation.experiment import (  # noqa: E402
    BUDGETS,
    END_GUARD,
    N_KEYS,
    POISON_KEY,
    key_load_max,
    key_maps,
    make_workload,
    run_metrics,
    run_once,
    workload_design,
    zipf_probs,
)

REGISTERED_SEED_BASE = 41_000_000
SEED_BASE = REGISTERED_SEED_BASE
FACTORS = (0.7, 1.0, 1.3)
SERVERS = 120
CELLS = (1, 2, 4, 6, 12, 30, 60)
REPS = 30
DOWN = 20.0
COST_RHOS = (0.5, 0.7, 0.8, 0.9, 0.95)
COST_SERVICES = (("exp", 1.0), ("lognormal", 1.0))
COST_ROUTERS = {
    0.0: ("event", "round_robin", "key", "shuffle_choice"),
    0.8: ("key", "shuffle_choice", "shuffle_random"),
    1.1: ("key", "shuffle_choice"),
}
FAIL_RHOS = (0.8, 0.9)
FAIL_SKEWS = (0.0, 0.8)
FAIL_SCENARIOS = (("C", 0.5), ("C", 5.0), ("B", 0.01))
FAIL_ROUTERS = ("event", "event_health", "round_robin", "key", "shuffle_choice", "shuffle_random")
FAIL_HORIZON = 14_000.0
FAIL_WARMUP = 4_000.0
WINDOW = FAIL_HORIZON - FAIL_WARMUP - END_GUARD
STATIC = ("event", "round_robin", "key", "shuffle_random")


def seed_of(*parts):
    """Integer seed derived from a tuple of identifiers (no collisions across the grid).

    Parameters
    ----------
    *parts : int
        Identifiers (grid, load, skew, service, replication).

    Returns
    -------
    int
        64-bit seed.
    """
    return int(np.random.SeedSequence([SEED_BASE, *parts]).generate_state(1, np.uint64)[0])


def relaxation(m, rho):
    """Relaxation time ``1 / (m (1 - sqrt(rho))^2)`` of an M/M/m queue (service rate 1).

    Parameters
    ----------
    m : int
        Servers.
    rho : float
        Utilisation.

    Returns
    -------
    float
        Relaxation time.
    """
    return 1.0 / (m * (1 - math.sqrt(rho)) ** 2)


def cost_horizon(rho, service="exp", sigma=1.0):
    """Horizon and warm-up of the cost grid, scaled by the slowest cell (m = 2).

    The relaxation time is multiplied by ``(1 + cs^2) / 2``, the heavy-traffic factor of
    the service squared coefficient of variation (1 for exponential, ``e^{sigma^2} - 1``
    for lognormal).

    Parameters
    ----------
    rho : float
        Utilisation.
    service : str
        Service distribution.
    sigma : float
        Lognormal shape.

    Returns
    -------
    tuple of float
        ``(horizon, warmup)`` with ``horizon = max(10000, 60 t_r)`` and
        ``warmup = max(1000, 20 t_r)``.
    """
    scv = 1.0 if service == "exp" else math.expm1(sigma**2)
    tr = relaxation(2, rho) * (1 + scv) / 2
    return max(10_000.0, 60 * tr), max(1_000.0, 20 * tr)


def shuffle_feasible(wl, n_cells, slack=0.95):
    """Whether every key's load can be split over its two shuffle cells below ``slack m``.

    Parameters
    ----------
    wl : dict
        Workload (parameters and hashes only are used).
    n_cells : int
        Number of cells.
    slack : float
        Utilisation cap per cell.

    Returns
    -------
    bool
        True when the linear feasibility problem has a solution.
    """
    if n_cells == 1:
        return wl["lam"] < slack * SERVERS
    _, shard = key_maps(wl, n_cells)
    load = wl["lam"] * zipf_probs(wl["zipf_s"])
    a, b = shard[:, 0], shard[:, 1]
    cells = np.arange(n_cells)[:, None]
    base = ((b[None, :] == cells) * load).sum(axis=1)
    coef = ((a[None, :] == cells).astype(float) - (b[None, :] == cells)) * load
    cap = slack * SERVERS / n_cells
    res = linprog(np.zeros(load.size), A_ub=coef, b_ub=cap - base, bounds=(0, 1), method="highs")
    return bool(res.status == 0)


@functools.cache
def _diluted_g(lam, skew, theta, n, budget, factor):
    """Equation (11) under the Bernoulli split: mean violation probability over clients.

    Parameters
    ----------
    lam : float
        Total arrival rate.
    skew : float
        Key skew.
    theta : float
        Poison rate.
    n : int
        Number of cells.
    budget : float
        Error budget.
    factor : float
        Multiplier of the crash intensity (robustness of the predicted sign).

    Returns
    -------
    float
        Predicted ``G_b``.
    """
    p = np.delete(zipf_probs(skew), POISON_KEY)
    n_req = lam * p * WINDOW
    m = SERVERS // n
    vals = [
        cf.client_violation_prob(
            k, factor * theta / n, DOWN, lam / n, m, WINDOW, budget, share=1.0 / n, cells=n
        )
        for k in np.unique(n_req)
    ]
    lookup = dict(zip(np.unique(n_req), vals, strict=True))
    return float(np.mean([lookup[k] for k in n_req]))


def _concentrated_g(wl, n, theta, budget, factor):
    """Equation (11) under key affinity: only the poison key's cell fails.

    Parameters
    ----------
    wl : dict
        Workload (parameters and hashes only).
    n : int
        Number of cells.
    theta : float
        Poison rate.
    budget : float
        Error budget.
    factor : float
        Multiplier of the crash intensity.

    Returns
    -------
    float
        Predicted ``G_b``, or NaN when the poison cell is not stable.
    """
    keycell, _ = key_maps(wl, n)
    p = zipf_probs(wl["zipf_s"])
    in_cell = keycell == keycell[POISON_KEY]
    m = SERVERS // n
    lam_c = wl["lam"] * p[in_cell].sum()
    if lam_c >= 0.95 * m:
        return float("nan")
    keys = np.flatnonzero(in_cell & (np.arange(N_KEYS) != POISON_KEY))
    vals = [
        cf.client_violation_prob(
            wl["lam"] * p[k] * WINDOW, factor * theta, DOWN, lam_c, m, WINDOW, budget
        )
        for k in keys
    ]
    return float(np.sum(vals) / (N_KEYS - 1))


def _static_cell_rates(wl, n, router, measured_only=False):
    """Arrival rate of each cell under a static router (parameters and hashes only).

    Parameters
    ----------
    wl : dict
        Workload.
    n : int
        Number of cells.
    router : str
        One of ``STATIC``.
    measured_only : bool
        Count only the measured keys (the poison key's ordinary requests are excluded
        from every metric, so they load the cell but carry no weight in ``F``).

    Returns
    -------
    numpy.ndarray
        Rate per cell.
    """
    p = zipf_probs(wl["zipf_s"]) * wl["lam"]
    if measured_only:
        p = p.copy()
        p[POISON_KEY] = 0.0
    keycell, shard = key_maps(wl, n)
    if router in ("event", "round_robin"):
        return np.full(n, p.sum() / n)
    if router == "key":
        return np.bincount(keycell, weights=p, minlength=n)
    return np.bincount(shard[:, 0], weights=p / 2, minlength=n) + np.bincount(
        shard[:, 1], weights=p / 2, minlength=n
    )


def _class_b_prediction(wl, n, router, gamma):
    """Equation (8) for a static router: failed fraction over the measured requests.

    Each cell's failed fraction uses its full arrival rate; cells are weighted by the
    rate of measured requests they receive (poison key excluded, as in ``run_metrics``).

    Parameters
    ----------
    wl : dict
        Workload.
    n : int
        Number of cells.
    router : str
        One of ``STATIC``.
    gamma : float
        Crash rate per cell.

    Returns
    -------
    float
        Predicted ``F``, or NaN when some cell is not stable.
    """
    rates = _static_cell_rates(wl, n, router)
    weights = _static_cell_rates(wl, n, router, measured_only=True)
    m = SERVERS // n
    if rates.max() >= 0.95 * m:
        return float("nan")
    f = [cf.failed_fraction_cell(gamma, DOWN, r, m) for r in rates]
    return float(np.dot(weights, f) / weights.sum())


def _poison_share(wl, n_cells, keys):
    """Share of clients sharing the poison key's cell, and sharing both of its shuffle cells.

    Parameters
    ----------
    wl : dict
        Workload.
    n_cells : int
        Number of cells.
    keys : numpy.ndarray
        Eligible client keys.

    Returns
    -------
    tuple of float
        ``(share in the key-affinity cell, share holding both shuffle cells)``.
    """
    keycell, shard = key_maps(wl, n_cells)
    in_cell = float(np.mean(keycell[keys] == keycell[POISON_KEY]))
    a, b = shard[POISON_KEY]
    s = shard[keys]
    both = ((s[:, 0] == a) | (s[:, 0] == b)) & ((s[:, 1] == a) | (s[:, 1] == b))
    return in_cell, float(both.mean())


def _eligible(wl, warmup, n_min=150):
    """Keys with at least ``n_min`` requests in the measurement window (poison key excluded).

    Parameters
    ----------
    wl : dict
        Workload.
    warmup : float
        Warm-up time.
    n_min : int
        Minimum request count.

    Returns
    -------
    numpy.ndarray
        Eligible keys.
    """
    t = wl["t"]
    k = wl["keys"][(t >= warmup) & (t < wl["horizon"] - END_GUARD)]
    k = k[k != POISON_KEY]
    counts = np.bincount(k, minlength=N_KEYS)
    return np.flatnonzero(counts >= n_min)


def cost_design(rho, skew, service, rep):
    """Seed and design fields of one cost-grid replication (parameters and hashes only).

    Parameters
    ----------
    rho, skew : float
        Load and key skew.
    service : str
        Service law.
    rep : int
        Replication.

    Returns
    -------
    tuple
        ``(seed, {N: fields})``.
    """
    seed = seed_of(1, round(100 * rho), round(10 * skew), 0 if service == "exp" else 1, rep)
    d = workload_design(seed, rho * SERVERS, skew)
    return seed, {
        n: {
            "key_load_max": key_load_max(d, n, SERVERS),
            "shuffle_feasible": shuffle_feasible(d, n) if skew > 0 else True,
        }
        for n in CELLS
    }


def failure_design(rho, skew, scenario, level, rep):
    """Seed and predictions of one failure-grid replication (parameters and hashes only).

    Parameters
    ----------
    rho, skew : float
        Load and key skew.
    scenario : str
        ``C`` (poison key) or ``B`` (independent crashes).
    level : float
        ``theta D`` (class C) or ``gamma D`` (class B).
    rep : int
        Replication.

    Returns
    -------
    tuple
        ``(seed, {(N, router): fields})`` with ``key_load_max`` and the stored
        predictions (``pred_G_<b>_<factor>``, ``pred_F``).
    """
    seed = seed_of(
        2, round(100 * rho), round(10 * skew), 0 if scenario == "C" else 1, round(10 * level), rep
    )
    d = workload_design(seed, rho * SERVERS, skew)
    rate = level / DOWN
    out = {}
    for n in CELLS:
        klm = key_load_max(d, n, SERVERS)
        for router in FAIL_ROUTERS:
            f = {"key_load_max": klm}
            if scenario == "C" and router in ("key", "event"):
                for b in BUDGETS:
                    for fac in FACTORS:
                        f[f"pred_G_{b:g}_{fac:g}"] = (
                            _concentrated_g(d, n, rate, b, fac)
                            if router == "key"
                            else _diluted_g(d["lam"], skew, rate, n, b, fac)
                        )
            if scenario == "B" and router in STATIC:
                f["pred_F"] = _class_b_prediction(d, n, router, rate)
            out[(n, router)] = f
    return seed, out


def cost_task(args):
    """One workload of the cost grid, all routers and cell counts.

    Parameters
    ----------
    args : tuple
        ``(rho, skew, service, sigma, rep)``.

    Returns
    -------
    list of dict
        One row per (router, N).
    """
    rho, skew, service, sigma, rep = args
    horizon, warmup = cost_horizon(rho, service, sigma)
    seed, design = cost_design(rho, skew, service, rep)
    wl = make_workload(seed, rho * SERVERS, horizon, skew, service, sigma)
    rows = []
    for n in CELLS:
        for router in COST_ROUTERS[skew]:
            met = run_metrics(run_once(wl, router, n, SERVERS), warmup, horizon)
            met.update(
                {
                    "grid": "cost",
                    "rho": rho,
                    "skew": skew,
                    "service": service,
                    "router": router,
                    "N": n,
                    "rep": rep,
                    "seed": seed,
                    "seed_base": SEED_BASE,
                    **design[n],
                }
            )
            rows.append(met)
    return rows


def failure_task(args):
    """One workload of the failure grid, all routers and cell counts.

    Parameters
    ----------
    args : tuple
        ``(rho, skew, scenario, level, rep)``.

    Returns
    -------
    list of dict
        One row per (router, N).
    """
    rho, skew, scenario, level, rep = args
    seed, design = failure_design(rho, skew, scenario, level, rep)
    poison_rate = level / DOWN if scenario == "C" else 0.0
    crash_b = level / DOWN if scenario == "B" else 0.0
    wl = make_workload(seed, rho * SERVERS, FAIL_HORIZON, skew, poison_rate=poison_rate)
    elig = _eligible(wl, FAIL_WARMUP)
    rows = []
    for n in CELLS:
        share_cell, share_both = _poison_share(wl, n, elig)
        for router in FAIL_ROUTERS:
            met = run_metrics(
                run_once(wl, router, n, SERVERS, DOWN, crash_b, seed), FAIL_WARMUP, FAIL_HORIZON
            )
            met.update(
                {
                    "grid": "failure",
                    "rho": rho,
                    "skew": skew,
                    "scenario": scenario,
                    "level": level,
                    "router": router,
                    "N": n,
                    "rep": rep,
                    "seed": seed,
                    "seed_base": SEED_BASE,
                    "poison_cell_share": share_cell,
                    "poison_pair_share": share_both,
                    **design[(n, router)],
                }
            )
            rows.append(met)
    return rows


def _set_seed_base(value):
    """Propagate the seed base to worker processes.

    Parameters
    ----------
    value : int
        Seed base.
    """
    global SEED_BASE
    SEED_BASE = value


def main(argv=None):
    """Run one grid and write its JSON lines.

    Parameters
    ----------
    argv : list of str, optional
        Command-line arguments.

    Returns
    -------
    int
        Exit status.
    """
    ap = argparse.ArgumentParser()
    ap.add_argument("grid", choices=("cost", "failure"))
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    ap.add_argument("--reps", type=int, default=REPS)
    ap.add_argument("--seed-base", type=int, default=REGISTERED_SEED_BASE)
    ap.add_argument("--out-dir", default=str(ROOT / "output" / "runs"))
    a = ap.parse_args(argv)
    canonical = Path(a.out_dir).resolve() == (ROOT / "output" / "runs").resolve()
    dry = a.reps != REPS or a.seed_base != REGISTERED_SEED_BASE
    if dry and canonical:
        print("refused: a dry run (--reps/--seed-base override) cannot write to output/runs")
        return 2
    if not dry:
        check = subprocess.run(
            [sys.executable, str(ROOT / "scripts" / "freeze_prereg.py"), "--check-stamped"],
            cwd=ROOT,
        )
        if check.returncode != 0:
            print(
                "refused: code differs from the frozen pre-registration, or its "
                "timestamps are missing or do not verify"
            )
            return 2
    _set_seed_base(a.seed_base)
    if a.grid == "cost":
        tasks = [
            (rho, s, svc, sig, r)
            for rho in COST_RHOS
            for s in COST_ROUTERS
            for svc, sig in COST_SERVICES
            for r in range(a.reps)
        ]
        fn = cost_task
    else:
        tasks = [
            (rho, s, sc, lv, r)
            for rho in FAIL_RHOS
            for s in FAIL_SKEWS
            for sc, lv in FAIL_SCENARIOS
            for r in range(a.reps)
        ]
        fn = failure_task
    out = Path(a.out_dir) / f"{a.grid}.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    lines = []
    with ProcessPoolExecutor(a.workers, initializer=_set_seed_base, initargs=(a.seed_base,)) as ex:
        for rows in ex.map(fn, tasks, chunksize=1):
            for row in rows:
                row["dry_run"] = dry
                lines.append(json.dumps(row, sort_keys=True))
    out.write_text("\n".join(sorted(lines)) + "\n")
    manifest = {
        "grid": a.grid,
        "workloads": len(tasks),
        "runs": len(lines),
        "reps": a.reps,
        "seed_base": a.seed_base,
        "dry_run": dry,
        "sha256": hashlib.sha256(out.read_bytes()).hexdigest(),
    }
    (Path(a.out_dir) / f"{a.grid}.manifest.json").write_text(json.dumps(manifest, indent=1))
    print(f"{a.grid}: {len(tasks)} workloads, {len(lines)} runs, {time.time() - t0:.0f} s -> {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))

# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Carlos Ulisses Flores (Codex Hash Ltda.)
"""Known-answer tests (KAT): simulator against closed forms, with mutants that must fail.

Pass rule (fixed in the pre-registration): a metric passes when the relative deviation
of the replication mean from the closed form is within the row's tolerance, or when the
closed-form value lies inside the 99% confidence interval of the replication mean AND
that interval is narrow (half-width at most 10% of the mean), so that a noisy row cannot
pass by width alone. Key-affinity rows have one hash map, hence one closed form, per
replication, and are compared pairwise (replication against its own formula); they use
only replications whose hottest cell has utilisation below 0.95 and need at least
``MIN_VALID`` such replications. Every closed
form is evaluated from the model parameters only, never from simulated quantities.

Per-client rows (share of clients over budget, Equation 11) use an absolute tolerance of
0.05 instead of a relative one, since the quantity is a proportion.

The validation gate (H1) passes when the registered rows are present and pass, every
mutant fails at least one row of the section it targets, and the hand-built transition
tests pass. ``python -m isolation.kat`` writes ``output/kat.json`` with the rows, the
mutants, the transition tests, the gate verdict and the fingerprint of the code it
validated; ``scripts/analyze.py`` refuses to report any hypothesis unless that file says
the gate passed for the current code, and the file is part of the frozen
pre-registration.

Author: Carlos Ulisses Flores (ORCID 0000-0002-6034-7765).
Repository: https://github.com/ulissesflores/mit507-yape-architecture-sim
"""

import json
import math
import sys
from pathlib import Path

import numpy as np
from scipy.stats import t as student_t

from isolation import closed_form as cf
from isolation.experiment import (
    END_GUARD,
    N_KEYS,
    POISON_KEY,
    key_maps,
    make_workload,
    run_metrics,
    run_once,
    zipf_probs,
)

SEED_BASE = 31_000_000
REPS = 20
MIN_VALID = 10
HORIZON = 10_000.0
WARMUP = 1_000.0
DOWN = 20.0
TOL = {"p_wait": 0.03, "mean_wait": 0.05, "q_sojourn": 0.03, "F": 0.10}
G_TOL = 0.05  # absolute, for the share of clients over budget (a proportion)
G_REPS = 40
G_ROWS = ((12, (0.03, 0.05)), (30, (0.01, 0.02)))  # N and budgets with 0.1 < G < 0.99
EXPECTED_ROWS = (
    [f"event rho={r} N={n}" for r in (0.8, 0.9) for n in (1, 4, 12, 60)]
    + [f"round_robin m=1 rho={r} N=12" for r in (0.8, 0.9)]
    + [f"key zipf=0.8 rho=0.7 N={n}" for n in (2, 4)]
    + ["lognormal sigma=1 m=1 rho=0.7"]
    + [f"class B rho=0.8 N={n}" for n in (1, 12)]
    + [f"class C {r} rho=0.8 N=12" for r in ("key", "event")]
    + [f"class C event G rho=0.8 N={n}" for n, _ in G_ROWS]
)
N_ROWS = len(EXPECTED_ROWS)


def ci99(x):
    """Mean and 99% Student-t interval of replication values.

    Parameters
    ----------
    x : sequence of float
        One value per replication.

    Returns
    -------
    list of float
        ``[mean, low, high]``.
    """
    x = np.asarray(x, float)
    h = student_t.ppf(0.995, x.size - 1) * x.std(ddof=1) / math.sqrt(x.size)
    return [float(x.mean()), float(x.mean() - h), float(x.mean() + h)]


def _paired_row(name, sims, refs):
    """Compare each replication with its own closed form (key affinity: one hash map each).

    The deviation is the mean paired difference over the mean reference; the interval is
    the 99% Student-t interval of the paired differences, which must contain zero and be
    narrow (half-width at most 10% of the mean reference) for the interval route.

    Parameters
    ----------
    name : str
        Row label.
    sims, refs : dict
        Metric name -> list of replication values / closed-form values (same order).

    Returns
    -------
    dict
        Row with interval, deviation and verdict per metric.
    """
    n_valid = len(next(iter(sims.values())))
    row = {
        "row": name,
        "metrics": {},
        "pass": n_valid >= MIN_VALID,
        "n_valid": n_valid,
        "paired": True,
    }
    if not row["pass"]:
        return row
    for k in sims:
        d = np.asarray(sims[k]) - np.asarray(refs[k])
        mean_ref = float(np.mean(refs[k]))
        mean, lo, hi = ci99(d)
        dev = mean / mean_ref
        narrow = (hi - lo) / 2 <= 0.10 * abs(mean_ref)
        ok = bool(abs(dev) <= TOL[k] or (narrow and lo <= 0 <= hi))
        row["metrics"][k] = {
            "sim": [float(np.mean(sims[k])), mean_ref + lo, mean_ref + hi],
            "formula": mean_ref,
            "paired_diff": [mean, lo, hi],
            "rel_dev": dev,
            "pass": ok,
        }
        row["pass"] = row["pass"] and ok
    return row


def _row(name, sims, formula, n_valid=None):
    """Compare replication values with closed-form values metric by metric.

    Parameters
    ----------
    name : str
        Row label.
    sims : dict
        Metric name -> list of replication values.
    formula : dict
        Metric name -> closed-form value.
    n_valid : int, optional
        Number of replications used (rows with a validity filter).

    Returns
    -------
    dict
        Row with interval, deviation and verdict per metric.
    """
    row = {
        "row": name,
        "metrics": {},
        "pass": True,
        "n_valid": n_valid if n_valid is not None else len(next(iter(sims.values()))),
    }
    if row["n_valid"] < MIN_VALID:
        row["pass"] = False
        return row
    for k, ref in formula.items():
        mean, lo, hi = ci99(sims[k])
        if k.startswith("G_"):
            dev = mean - ref
            ok = bool(abs(dev) <= G_TOL or ((hi - lo) / 2 <= G_TOL and lo <= ref <= hi))
        else:
            dev = (mean - ref) / ref if ref else float("nan")
            narrow = (hi - lo) / 2 <= 0.10 * abs(mean)
            ok = bool(abs(dev) <= TOL[k] or (narrow and lo <= ref <= hi))
        row["metrics"][k] = {"sim": [mean, lo, hi], "formula": ref, "rel_dev": dev, "pass": ok}
        row["pass"] = row["pass"] and ok
    return row


def run_kat(
    erlang_c=cf.erlang_c,
    rr_router="round_robin",
    down_fraction=cf.down_fraction,
    servers=120,
    key_router="key",
    only=None,
    violation=cf.client_violation_prob,
):
    """Run the KAT rows; arguments allow mutants to be injected.

    Parameters
    ----------
    erlang_c : callable
        Erlang C implementation used by the closed forms.
    rr_router : str
        Router simulated for the round-robin rows.
    down_fraction : callable
        Down-fraction formula used by the failure rows.
    servers : int
        Total servers of the multi-server rows.
    key_router : str
        Router simulated for the concentrated-poison row.
    only : set of str, optional
        Sections to run (``event``, ``round_robin``, ``key``, ``lognormal``, ``B``,
        ``C``, ``G``); all when None.
    violation : callable
        Equation (11) implementation used by the per-client rows.

    Returns
    -------
    list of dict
        KAT rows.
    """
    orig = cf.erlang_c, cf.down_fraction, cf.client_violation_prob
    cf.erlang_c, cf.down_fraction, cf.client_violation_prob = erlang_c, down_fraction, violation
    try:
        return _rows(rr_router, servers, key_router, only)
    finally:
        cf.erlang_c, cf.down_fraction, cf.client_violation_prob = orig


def _rows(rr_router, servers, key_router, only):
    """Build the KAT rows (see ``run_kat``).

    Parameters
    ----------
    rr_router : str
        Router simulated for the round-robin rows.
    servers : int
        Total servers of the multi-server rows.
    key_router : str
        Router simulated for the concentrated-poison row.
    only : set of str or None
        Sections to run.

    Returns
    -------
    list of dict
        KAT rows.
    """
    rows = []

    def want(section):
        """Whether a section is requested."""
        return only is None or section in only

    keys3 = ("p_wait", "mean_wait", "q_sojourn")
    # 1. Bernoulli split (Equations 1-4)
    for rho in (0.8, 0.9) if want("event") else ():
        lam = rho * servers
        wls = [make_workload(SEED_BASE + r, lam, HORIZON, 0.0) for r in range(REPS)]
        for n in (1, 4, 12, 60):
            sims = {k: [] for k in keys3}
            for wl in wls:
                met = run_metrics(run_once(wl, "event", n, servers), WARMUP, HORIZON)
                for k in keys3:
                    sims[k].append(met[k])
            f = cf.mmm_mixture([lam / n] * n, servers // n)
            rows.append(_row(f"event rho={rho} N={n}", sims, {k: f[k] for k in keys3}))
    # 2. Round robin, one server per cell (Equation 6)
    for rho in (0.8, 0.9) if want("round_robin") else ():
        lam = rho * 12
        sims = {k: [] for k in keys3}
        for r in range(REPS):
            wl = make_workload(SEED_BASE + 100 + r, lam, HORIZON, 0.0)
            met = run_metrics(run_once(wl, rr_router, 12, 12), WARMUP, HORIZON)
            for k in keys3:
                sims[k].append(met[k])
        f = cf.gi_m_1_erlang(lam, 12)
        rows.append(_row(f"round_robin m=1 rho={rho} N=12", sims, {k: f[k] for k in keys3}))
    # 3. Key affinity under Zipf 0.8 at load 0.7 (Equation 7), replications with the
    #    hottest cell < 0.95 (at load 0.8 most hash maps of 1,000 keys put a cell above it)
    for n in (2, 4) if want("key") else ():
        lam = 0.7 * servers
        sims = {k: [] for k in keys3}
        refs = {k: [] for k in keys3}
        p = zipf_probs(0.8)
        for r in range(REPS):
            wl = make_workload(SEED_BASE + 200 + r, lam, HORIZON, 0.8)
            keycell, _ = key_maps(wl, n)
            rates = lam * np.bincount(keycell, weights=p, minlength=n)
            if rates.max() / (servers // n) >= 0.95:
                continue
            f = cf.mmm_mixture(rates, servers // n)
            met = run_metrics(run_once(wl, "key", n, servers), WARMUP, HORIZON)
            for k in keys3:
                sims[k].append(met[k])
                refs[k].append(f[k])
        rows.append(_paired_row(f"key zipf=0.8 rho=0.7 N={n}", sims, refs))
    # 4. Lognormal service, one server (Pollaczek-Khinchine)
    if want("lognormal"):
        sims = {"mean_wait": []}
        for r in range(REPS):
            wl = make_workload(SEED_BASE + 300 + r, 0.7 * 12, 4 * HORIZON, 0.0, "lognormal", 1.0)
            met = run_metrics(run_once(wl, "event", 12, 12), WARMUP, 4 * HORIZON)
            sims["mean_wait"].append(met["mean_wait"])
        rows.append(
            _row(
                "lognormal sigma=1 m=1 rho=0.7",
                sims,
                {"mean_wait": cf.pk_mean_wait(0.7, 1.0, math.e)},
            )
        )
    # 5. Class B, independent crashes (Equation 8)
    gamma = 0.01 / DOWN
    for n in (1, 12) if want("B") else ():
        lam = 0.8 * servers
        fs = []
        for r in range(REPS):
            wl = make_workload(SEED_BASE + 400 + r, lam, 5 * HORIZON, 0.0)
            met = run_metrics(
                run_once(wl, "event", n, servers, DOWN, gamma, SEED_BASE + 400 + r),
                WARMUP,
                5 * HORIZON,
            )
            fs.append(met["F"])
        ref = cf.failed_fraction_cell(gamma, DOWN, lam / n, servers // n)
        rows.append(_row(f"class B rho=0.8 N={n}", {"F": fs}, {"F": ref}))
    # 6. Class C, poison concentrated (key) and diluted (event) (Equation 9)
    theta = 0.5 / DOWN
    for router in ("key", "event") if want("C") else ():
        n = 12
        lam = 0.8 * servers
        fs, refs = [], []
        for r in range(REPS):
            wl = make_workload(SEED_BASE + 500 + r, lam, HORIZON, 0.0, poison_rate=theta)
            sim_router = key_router if router == "key" else router
            met = run_metrics(run_once(wl, sim_router, n, servers, DOWN), WARMUP, HORIZON)
            fs.append(met["F"])
            if router == "key":
                keycell, _ = key_maps(wl, n)
                share = zipf_probs(0.0)[keycell == keycell[POISON_KEY]].sum()
                refs.append(share * cf.failed_fraction_cell(theta, DOWN, lam * share, servers // n))
            else:
                refs.append(cf.failed_fraction_cell(theta / n, DOWN, lam / n, servers // n))
        rows.append(_row(f"class C {router} rho=0.8 N={n}", {"F": fs}, {"F": float(np.mean(refs))}))
    # 7. Class C diluted, share of clients over budget (Equation 11), budgets where the
    #    prediction is intermediate, so that the distribution (not only the mean) is tested
    for n, budgets in G_ROWS if want("G") else ():
        lam = 0.8 * servers
        window = HORIZON - WARMUP - END_GUARD
        sims = {f"G_{b:g}": [] for b in budgets}
        for r in range(G_REPS):
            wl = make_workload(SEED_BASE + 600 + 100 * n + r, lam, HORIZON, 0.0, poison_rate=theta)
            met = run_metrics(
                run_once(wl, "event", n, servers, DOWN), WARMUP, HORIZON, budgets=budgets
            )
            for b in budgets:
                sims[f"G_{b:g}"].append(met[f"G_{b:g}"])
        n_req = lam / N_KEYS * window
        refs = {
            f"G_{b:g}": cf.client_violation_prob(
                n_req, theta / n, DOWN, lam / n, servers // n, window, b, 1.0 / n, n
            )
            for b in budgets
        }
        rows.append(_row(f"class C event G rho=0.8 N={n}", sims, refs))
    return rows


def _erlang_b_for_c(c, a):
    """Mutant: Erlang B where Erlang C is required.

    Parameters
    ----------
    c : int
        Servers.
    a : float
        Offered load.

    Returns
    -------
    float
        Blocking probability (wrong quantity).
    """
    return cf.erlang_b(c, a)


def _down_no_renewal(rate, down_time):
    """Mutant: down fraction ``x D`` without the renewal correction ``/(1 + x D)``.

    Parameters
    ----------
    rate : float
        Crash attempts per unit time.
    down_time : float
        Downtime.

    Returns
    -------
    float
        Wrong down fraction.
    """
    return rate * down_time


def _violation_by_mean(
    n_req, crash_rate, down_time, lam_cell, m, window, budget, share=1.0, cells=1
):
    """Mutant: client over budget when its EXPECTED failures exceed it (no distribution).

    Parameters
    ----------
    n_req, crash_rate, down_time, lam_cell, m, window, budget, share, cells
        As in ``closed_form.client_violation_prob``.

    Returns
    -------
    float
        0 or 1.
    """
    u = cf.down_fraction(crash_rate, down_time)
    episodes = cells * crash_rate * window * (1 - u)
    mean = episodes * share * n_req / window * (down_time + cf.mean_sojourn(lam_cell, m))
    return float(mean > budget * n_req)


MUTANTS = (
    ("erlang B for C", {"erlang_c": _erlang_b_for_c}, "event", "event"),
    (
        "hash routing where round robin is modelled",
        {"rr_router": "event"},
        "round_robin",
        "round_robin",
    ),
    ("down fraction without renewal", {"down_fraction": _down_no_renewal}, "C", "class C key"),
    ("diluting router where key affinity is modelled", {"key_router": "event"}, "C", "class C key"),
    (
        "expected failures instead of their distribution",
        {"violation": _violation_by_mean},
        "G",
        "class C event G",
    ),
)


def run_mutants():
    """Run every mutant on its section and record which rows killed it.

    Returns
    -------
    list of dict
        One record per mutant with the killing rows and the verdict.
    """
    out = []
    for label, kwargs, section, prefix in MUTANTS:
        rows = run_kat(only={section}, **kwargs)
        killed = [r["row"] for r in rows if not r["pass"]]
        out.append(
            {
                "mutant": label,
                "killed_by": killed,
                "killed": any(k.startswith(prefix) for k in killed),
            }
        )
    return out


CODE_FILES = (
    "isolation/__init__.py",
    "isolation/sim.py",
    "isolation/experiment.py",
    "isolation/closed_form.py",
    "isolation/kat.py",
    "tests/test_semantics.py",
)


def code_fingerprint():
    """SHA-256 of the code the KAT validates (one ``sha256sum`` line per file, hashed).

    Returns
    -------
    str
        Hex digest; ``scripts/analyze.py`` recomputes it and refuses a stale ``kat.json``.
    """
    import hashlib

    root = Path(__file__).resolve().parents[1]
    lines = "".join(
        f"{hashlib.sha256((root / f).read_bytes()).hexdigest()}  {f}\n" for f in CODE_FILES
    )
    return hashlib.sha256(lines.encode()).hexdigest()


def run_semantics():
    """Run the hand-built transition tests (``tests/test_semantics.py``).

    Returns
    -------
    dict
        Test name -> passed.
    """
    import importlib.util

    root = Path(__file__).resolve().parents[1]
    spec = importlib.util.spec_from_file_location(
        "test_semantics", root / "tests" / "test_semantics.py"
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    out = {}
    for name in sorted(dir(mod)):
        if name.startswith("test_"):
            try:
                getattr(mod, name)()
                out[name] = True
            except AssertionError:
                out[name] = False
    return out


def main(argv=None):
    """Run the KAT, the mutants and the transition tests; write ``output/kat.json``.

    Parameters
    ----------
    argv : list of str, optional
        Unused; kept for a uniform command-line entry point.

    Returns
    -------
    int
        0 when the validation gate passes, 1 otherwise.
    """
    semantics = run_semantics()
    rows = run_kat()
    mutants = run_mutants()
    gate = (
        [r["row"] for r in rows] == EXPECTED_ROWS
        and all(r["pass"] for r in rows)
        and [m["mutant"] for m in mutants] == [m[0] for m in MUTANTS]
        and all(m["killed"] for m in mutants)
        and len(semantics) >= 10
        and all(semantics.values())
    )
    out = Path(__file__).resolve().parents[1] / "output" / "kat.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(
        json.dumps(
            {
                "code_sha256": code_fingerprint(),
                "rows": rows,
                "mutants": mutants,
                "semantics": semantics,
                "gate_pass": gate,
            },
            indent=1,
        )
    )
    bad = [r["row"] for r in rows if not r["pass"]]
    alive = [m["mutant"] for m in mutants if not m["killed"]]
    sem_bad = [k for k, v in semantics.items() if not v]
    print(
        f"KAT rows: {len(rows)} failed: {bad}; mutants alive: {alive}; "
        f"semantics failed: {sem_bad}; gate: {gate}"
    )
    return 0 if gate else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))

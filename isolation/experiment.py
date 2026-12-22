# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Carlos Ulisses Flores (Codex Hash Ltda.)
"""Workload generation, one simulated run, and per-run metrics.

Common random numbers: every router and every cell count of one replication sees the
same arrival times, keys, service requirements, uniform draws, key hashes and poison
times (``make_workload``). Class-B crashes are coupled across cell counts too: one
replication draws ``MAX_CELLS`` independent Poisson crash processes and a run with ``N``
cells uses the first ``N`` of them (``crash_times_b``).

Metrics (``run_metrics``), computed on requests that arrive inside the measurement window
``[warm-up, horizon - END_GUARD]`` and whose key is not the poison key. Crashes and poison
requests keep arriving until the horizon, so a request measured near the end of the window
can still be killed. A request whose sojourn would exceed ``END_GUARD`` (500 mean service
times) counts as failed (client timeout): whether that happens is known by the horizon for
every measured request, and every request below the timeout completes before the horizon,
after every crash that could kill it was simulated, so no metric is censored:

* cost: 99th percentile of the sojourn time ``T`` of served requests, mean wait,
  probability of waiting;
* scope: failed fraction ``F`` (rejected, killed or timed out);
* per client: ``G_b`` = share of clients (keys with at least ``n_min`` requests) whose
  failed fraction exceeds the error budget ``b``; ``Glat_b`` (exploratory) counts a served
  request slower than ``tau`` as bad as well;
* ``bad_share``: share of measured requests that failed or took longer than ``tau``
  (collapse outcome of H6; never undefined);
* drift: ``(w4 + 0.01) / (w1 + 0.01)``, where ``w1`` and ``w4`` are the mean waits of the
  served requests that arrived in the first and last quarter of the window (quarters cut
  by arrival time); the 0.01 floor (1% of the mean service time) keeps negligible waits
  from producing noisy ratios. Used in the cost grid, which has no crashes: a queue
  whose wait grows linearly gives about 2 or more, a stationary one about 1.

The poison key also sends ordinary requests: it models a client whose rare malformed
request crashes the process, so its poison stream is a separate Poisson process.

Author: Carlos Ulisses Flores (ORCID 0000-0002-6034-7765).
Repository: https://github.com/ulissesflores/mit507-yape-architecture-sim
"""

import numpy as np

from isolation.sim import CRASH_B, POISON, REQUEST, ROUTER_NAMES, SERVED, simulate

N_KEYS = 1_000
POISON_KEY = 499  # rank 500 in popularity
BUDGETS = (0.001, 0.01, 0.05, 0.1)
N_MIN = 150
MAX_CELLS = 60
TAU = 10.0
END_GUARD = 500.0


def zipf_probs(s, n_keys=N_KEYS):
    """Zipf popularity ``p_k ~ k^-s`` over ``n_keys`` keys.

    Parameters
    ----------
    s : float
        Skew exponent (0 is uniform).
    n_keys : int
        Number of keys.

    Returns
    -------
    numpy.ndarray
        Probabilities summing to one.
    """
    p = np.arange(1, n_keys + 1, dtype=float) ** (-s)
    return p / p.sum()


def workload_design(seed, lam, zipf_s):
    """Parameters and key hashes of a replication, without its arrivals.

    The hashes come from their own random stream (``[seed, 11]``), so the routing maps,
    the hottest-cell load and every closed-form prediction of a replication can be
    recomputed from the seed alone, without drawing its requests.

    Parameters
    ----------
    seed : int
        Replication seed.
    lam : float
        Total arrival rate.
    zipf_s : float
        Key skew.

    Returns
    -------
    dict
        ``lam``, ``zipf_s``, ``keyhash`` (K,) and ``shardhash`` (K, 2).
    """
    rng = np.random.default_rng([seed, 11])
    return {
        "lam": lam,
        "zipf_s": zipf_s,
        "keyhash": rng.integers(0, 2**62, N_KEYS),
        "shardhash": rng.integers(0, 2**62, (N_KEYS, 2)),
    }


def make_workload(seed, lam, horizon, zipf_s, service="exp", sigma=1.0, poison_rate=0.0):
    """Draw one replication's common random numbers.

    Parameters
    ----------
    seed : int
        Replication seed.
    lam : float
        Total arrival rate.
    horizon : float
        Simulated time.
    zipf_s : float
        Key skew.
    service : {"exp", "lognormal"}
        Service distribution, mean 1.
    sigma : float
        Lognormal shape parameter.
    poison_rate : float
        Rate of poison requests.

    Returns
    -------
    dict
        Arrays of the replication.
    """
    rng = np.random.default_rng(seed)
    n = rng.poisson(lam * horizon)
    t = np.sort(rng.uniform(0.0, horizon, n))
    keys = rng.choice(N_KEYS, n, p=zipf_probs(zipf_s))
    if service == "exp":
        svc = rng.exponential(1.0, n)
    else:
        svc = rng.lognormal(-(sigma**2) / 2, sigma, n)
    u = rng.random(n)
    design = workload_design(seed, lam, zipf_s)
    n_poison = rng.poisson(poison_rate * horizon)
    t_poison = np.sort(rng.uniform(0.0, horizon, n_poison))
    u_poison = rng.random(n_poison)
    return {
        **design,
        "t": t,
        "keys": keys,
        "svc": svc,
        "u": u,
        "t_poison": t_poison,
        "u_poison": u_poison,
        "horizon": horizon,
    }


def crash_times_b(seed, n_cells, rate, horizon):
    """Independent Poisson crash attempts per cell (class B).

    Parameters
    ----------
    seed : int
        Replication seed.
    n_cells : int
        Number of cells.
    rate : float
        Crash attempts per cell per unit time.
    horizon : float
        Simulated time.

    Returns
    -------
    tuple of numpy.ndarray
        Crash times and their target cells.
    """
    if rate <= 0:
        return np.zeros(0), np.zeros(0, np.int64)
    assert n_cells <= MAX_CELLS
    rng = np.random.default_rng([seed, 7])
    counts = rng.poisson(rate * horizon, MAX_CELLS)
    times = rng.uniform(0.0, horizon, counts.sum())
    cells = np.repeat(np.arange(MAX_CELLS), counts)
    keep = cells < n_cells
    times, cells = times[keep], cells[keep]
    return times, cells


def key_maps(wl, n_cells):
    """Key-affinity cell and the two shuffle-sharding cells of every key.

    Parameters
    ----------
    wl : dict
        Workload from ``make_workload``.
    n_cells : int
        Number of cells.

    Returns
    -------
    tuple of numpy.ndarray
        ``keycell`` of shape ``(K,)`` and ``shard`` of shape ``(K, 2)``.
    """
    keycell = (wl["keyhash"] % n_cells).astype(np.int64)
    a = wl["shardhash"][:, 0] % n_cells
    if n_cells > 1:
        b = (a + 1 + wl["shardhash"][:, 1] % (n_cells - 1)) % n_cells
    else:
        b = a
    return keycell, np.stack([a, b], axis=1).astype(np.int64)


def run_once(wl, router, n_cells, servers, down_time=20.0, crash_rate_b=0.0, seed=0):
    """Simulate one replication for one router and one cell count.

    Parameters
    ----------
    wl : dict
        Workload from ``make_workload``.
    router : str
        Router name (``isolation.sim.ROUTER_NAMES``).
    n_cells : int
        Number of cells.
    servers : int
        Total servers ``c``; must be divisible by ``n_cells``.
    down_time : float
        Downtime after a crash.
    crash_rate_b : float
        Class-B crash rate per cell.
    seed : int
        Replication seed (drives the class-B crash times).

    Returns
    -------
    dict
        Raw per-event arrays restricted to requests.
    """
    assert servers % n_cells == 0, "c must be divisible by N"
    m = servers // n_cells
    tb, cb = crash_times_b(seed, n_cells, crash_rate_b, wl["horizon"])
    n_req, n_poi, n_b = wl["t"].size, wl["t_poison"].size, tb.size
    t_ev = np.concatenate([wl["t"], wl["t_poison"], tb])
    kind = np.concatenate(
        [
            np.full(n_req, REQUEST, np.int8),
            np.full(n_poi, POISON, np.int8),
            np.full(n_b, CRASH_B, np.int8),
        ]
    )
    key = np.concatenate([wl["keys"], np.full(n_poi, POISON_KEY), np.zeros(n_b, np.int64)])
    svc = np.concatenate([wl["svc"], np.zeros(n_poi + n_b)])
    u = np.concatenate([wl["u"], wl["u_poison"], np.zeros(n_b)])
    cell = np.concatenate([np.full(n_req + n_poi, -1, np.int64), cb])
    order = np.argsort(t_ev, kind="stable")
    keycell, shard = key_maps(wl, n_cells)
    status, wait, comp = simulate(
        t_ev[order],
        kind[order],
        key[order].astype(np.int64),
        svc[order],
        u[order],
        cell[order],
        ROUTER_NAMES[router],
        n_cells,
        m,
        keycell,
        shard,
        float(down_time),
    )
    req = kind[order] == REQUEST
    return {
        "t": t_ev[order][req],
        "key": key[order][req],
        "svc": svc[order][req],
        "status": status[req],
        "wait": wait[req],
        "comp": comp[req],
    }


def run_metrics(raw, warmup, horizon, budgets=BUDGETS, n_min=N_MIN, tau=TAU, q=0.99):
    """Per-run metrics (see module docstring).

    Parameters
    ----------
    raw : dict
        Output of ``run_once``.
    warmup : float
        Start of the measurement window.
    horizon : float
        Simulated time; the window ends at ``horizon - END_GUARD``.
    budgets : sequence of float
        Error budgets ``b``.
    n_min : int
        Minimum requests for a client to be counted in ``G_b``.
    tau : float
        Latency threshold of ``Glat_b`` and ``bad_share``.
    q : float
        Sojourn quantile.

    Returns
    -------
    dict
        Scalar metrics of the run.
    """
    end = horizon - END_GUARD
    keep = (raw["t"] >= warmup) & (raw["t"] < end) & (raw["key"] != POISON_KEY)
    status = raw["status"][keep]
    t_arr = raw["t"][keep]
    wait_all = raw["wait"][keep]
    soj_all = wait_all + raw["svc"][keep]
    served = (status == SERVED) & (soj_all <= END_GUARD)
    wait = wait_all[served]
    soj = soj_all[served]
    failed = ~served
    keys = raw["key"][keep]
    n_k = np.bincount(keys, minlength=N_KEYS)
    f_k = np.bincount(keys, weights=failed, minlength=N_KEYS)
    late = served & (soj_all > tau)
    l_k = np.bincount(keys, weights=late, minlength=N_KEYS)
    elig = n_k >= n_min
    frac_f = f_k[elig] / n_k[elig]
    frac_bad = (f_k[elig] + l_k[elig]) / n_k[elig]
    span = (end - warmup) / 4
    q1 = served & (t_arr < warmup + span)
    q4 = served & (t_arr >= warmup + 3 * span)
    w1 = wait_all[q1].mean() if q1.any() else float("nan")
    w4 = wait_all[q4].mean() if q4.any() else float("nan")
    out = {
        "n_requests": int(status.size),
        "F": float(failed.mean()),
        "bad_share": float((failed | late).mean()),
        "q_sojourn": float(np.quantile(soj, q)) if soj.size else float("nan"),
        "mean_wait": float(wait.mean()) if wait.size else float("nan"),
        "mean_sojourn": float(soj.mean()) if soj.size else float("nan"),
        "p_wait": float((wait > 0).mean()) if wait.size else float("nan"),
        "drift": float((w4 + 0.01) / (w1 + 0.01)),
        "n_clients": int(elig.sum()),
    }
    for b in budgets:
        out[f"G_{b:g}"] = float((frac_f > b).mean()) if frac_f.size else float("nan")
        out[f"Glat_{b:g}"] = float((frac_bad > b).mean()) if frac_bad.size else float("nan")
    return out


def key_load_max(wl, n_cells, servers):
    """Exact utilisation of the hottest cell under key affinity.

    Parameters
    ----------
    wl : dict
        Workload from ``make_workload``.
    n_cells : int
        Number of cells.
    servers : int
        Total servers ``c``.

    Returns
    -------
    float
        ``max_i lambda_i / m`` (service rate 1); 1 or more means the cell is unstable.
    """
    keycell, _ = key_maps(wl, n_cells)
    p = zipf_probs(wl["zipf_s"])
    share = np.bincount(keycell, weights=p, minlength=n_cells)
    return float(share.max() * wl["lam"] / (servers // n_cells))

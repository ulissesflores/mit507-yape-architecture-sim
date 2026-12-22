# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Carlos Ulisses Flores (Codex Hash Ltda.)
"""Closed-form references used to validate the simulator (known-answer tests).

Every formula here is textbook queueing theory or a direct consequence of the crash
semantics in ``isolation.sim``; none of them is a contribution. They exist so that the
simulator is checked against an independent answer before any effect is measured.

* Equation (1): Erlang C, probability of waiting in M/M/c.
* Equation (2)-(3): tail of the waiting and sojourn time in M/M/c.
* Equation (4): cells under a Bernoulli split are independent M/M/m queues.
* Equation (6): round robin with one server per cell is GI/M/1 with Erlang-N arrivals.
* Equation (7): key affinity is a mixture of M/M/m queues with per-cell rates.
* Pollaczek-Khinchine: mean wait of M/G/1 (lognormal service).
* Equation (8): failed fraction of the requests sent to a cell that crashes (Laplace
  transform of the sojourn time); used for class B and for a poison key diluted over
  ``N`` cells or concentrated in one.
* Equation (10): utilisation of the live capacity under health-aware routing.
* Equation (11): probability that one client's failed fraction exceeds a budget, from the
  count of crash episodes (alternating renewal) and Poisson losses per episode.

Author: Carlos Ulisses Flores (ORCID 0000-0002-6034-7765).
Repository: https://github.com/ulissesflores/mit507-yape-architecture-sim
"""

import functools
import math

import numpy as np
from scipy.optimize import brentq
from scipy.special import roots_legendre
from scipy.stats import gamma, poisson


def erlang_c(c, a):
    """Equation (1): Erlang C via the stable Erlang B recursion.

    Parameters
    ----------
    c : int
        Number of servers.
    a : float
        Offered load in erlangs (``lambda / mu``), ``a < c``.

    Returns
    -------
    float
        Probability that an arrival waits.
    """
    b = 1.0
    for k in range(1, c + 1):
        b = a * b / (k + a * b)
    rho = a / c
    return b / (1 - rho * (1 - b))


def sojourn_tail(p_wait, theta, mu, t):
    """Equation (3): ``P(T > t)`` when ``W`` is 0 w.p. ``1 - p_wait`` else Exp(theta).

    Parameters
    ----------
    p_wait : float
        Probability of waiting.
    theta : float
        Decay rate of the conditional wait.
    mu : float
        Service rate (exponential service).
    t : float
        Threshold.

    Returns
    -------
    float
        Tail probability of the sojourn time.
    """
    if abs(theta - mu) < 1e-9:
        return (1 - p_wait) * math.exp(-mu * t) + p_wait * math.exp(-mu * t) * (1 + mu * t)
    return (1 - p_wait) * math.exp(-mu * t) + p_wait * (
        theta * math.exp(-mu * t) - mu * math.exp(-theta * t)
    ) / (theta - mu)


def mmm_mixture(rates, m, mu=1.0, q=0.99):
    """Equations (4) and (7): independent M/M/m cells with the given arrival rates.

    Parameters
    ----------
    rates : sequence of float
        Arrival rate of each cell.
    m : int
        Servers per cell.
    mu : float
        Service rate.
    q : float
        Quantile of the sojourn time to return.

    Returns
    -------
    dict
        ``unstable`` flag and, when stable, ``p_wait``, ``mean_wait`` and ``q_sojourn``.
    """
    lam = float(sum(rates))
    comp = []
    for li in rates:
        if li <= 0:
            continue
        if li >= m * mu:
            return {"unstable": True}
        comp.append((li / lam, erlang_c(m, li / mu), m * mu - li))
    p_wait = sum(w * p for w, p, _ in comp)
    mean_wait = sum(w * p / th for w, p, th in comp)

    def excess(t):
        """Mixture sojourn tail at ``t`` minus the target tail mass ``1 - q``."""
        return sum(w * sojourn_tail(p, th, mu, t) for w, p, th in comp) - (1 - q)

    return {
        "unstable": False,
        "p_wait": p_wait,
        "mean_wait": mean_wait,
        "q_sojourn": brentq(excess, 0, 1e6),
    }


def gi_m_1_erlang(lam_total, n_cells, mu=1.0, q=0.99):
    """Equation (6): round robin over ``n_cells`` single-server cells.

    Each cell sees Erlang-``n_cells`` interarrivals of rate ``lam_total / n_cells``;
    ``sigma`` solves ``sigma = (lam / (lam + mu (1 - sigma)))**N``.

    Parameters
    ----------
    lam_total : float
        Total arrival rate.
    n_cells : int
        Number of single-server cells.
    mu : float
        Service rate.
    q : float
        Quantile of the sojourn time to return.

    Returns
    -------
    dict
        ``p_wait``, ``mean_wait`` and ``q_sojourn``.
    """

    def g(s):
        """Fixed-point equation of GI/M/1: Laplace transform of the gap at ``mu (1 - s)``."""
        return (lam_total / (lam_total + mu * (1 - s))) ** n_cells - s

    sigma = brentq(g, 1e-12, 1 - 1e-12)
    theta = mu * (1 - sigma)

    def excess(t):
        """Sojourn tail at ``t`` minus the target tail mass ``1 - q``."""
        return sojourn_tail(sigma, theta, mu, t) - (1 - q)

    return {"p_wait": sigma, "mean_wait": sigma / theta, "q_sojourn": brentq(excess, 0, 1e6)}


def pk_mean_wait(lam, mean_s, second_moment_s):
    """Pollaczek-Khinchine mean wait of M/G/1.

    Parameters
    ----------
    lam : float
        Arrival rate.
    mean_s : float
        Mean service time.
    second_moment_s : float
        Second moment of the service time.

    Returns
    -------
    float
        ``E[W] = lam E[S^2] / (2 (1 - rho))``.
    """
    rho = lam * mean_s
    return lam * second_moment_s / (2 * (1 - rho))


def down_fraction(crash_rate, down_time):
    """Long-run fraction of time a cell is down (alternating Exp(rate) up and D down).

    Parameters
    ----------
    crash_rate : float
        Rate of crash attempts on the cell (attempts while down are ignored).
    down_time : float
        Downtime ``D``.

    Returns
    -------
    float
        ``x D / (1 + x D)`` with ``x = crash_rate``.
    """
    x = crash_rate * down_time
    return x / (1 + x)


def sojourn_lst(lam, m, x, mu=1.0):
    """Laplace transform ``E[exp(-x T)]`` of the sojourn time of an M/M/m cell.

    In FCFS M/M/m the wait and the own service are independent: ``W`` is 0 with
    probability ``1 - C`` and Exp(``m mu - lam``) otherwise, ``S`` is Exp(``mu``).

    Parameters
    ----------
    lam : float
        Arrival rate of the cell.
    m : int
        Servers of the cell.
    x : float
        Transform argument (here, the crash rate).
    mu : float
        Service rate.

    Returns
    -------
    float
        ``[(1 - C) + C theta / (theta + x)] mu / (mu + x)``.
    """
    c = erlang_c(m, lam / mu)
    theta = m * mu - lam
    return ((1 - c) + c * theta / (theta + x)) * mu / (mu + x)


def failed_fraction_cell(crash_rate, down_time, lam, m, mu=1.0):
    """Equation (8), exact form: failed fraction of requests sent to a statically routed cell.

    Rejected: arrivals while the cell is down, ``u`` (PASTA). Killed: an accepted request
    dies if a crash (Poisson at ``crash_rate`` while up) falls inside its sojourn, with
    probability ``1 - E[exp(-crash_rate T)]``. The restart transient is ignored.

    Parameters
    ----------
    crash_rate : float
        Crash attempts per unit time on the cell.
    down_time : float
        Downtime ``D``.
    lam : float
        Arrival rate of the cell.
    m : int
        Servers of the cell.
    mu : float
        Service rate.

    Returns
    -------
    float
        ``u + (1 - u) (1 - E[exp(-x T)])``.
    """
    u = down_fraction(crash_rate, down_time)
    return u + (1 - u) * (1 - sojourn_lst(lam, m, crash_rate, mu))


def erlang_b(n, a):
    """Erlang B blocking probability with ``n`` servers and offered load ``a``.

    Parameters
    ----------
    n : int
        Servers.
    a : float
        Offered load.

    Returns
    -------
    float
        Blocking probability.
    """
    b = 1.0
    for k in range(1, n + 1):
        b = a * b / (k + a * b)
    return b


def health_aware_utilisation(rho, n_cells, theta_d):
    """Equation (10): utilisation left when a health-aware router feeds a poison key.

    Each poison request crashes one live cell; with every cell down the poison has no
    effect. Down cells form an Erlang loss system with offered load ``theta D`` and
    ``N`` servers, so the mean number down is ``theta D (1 - B(N, theta D))``.

    Parameters
    ----------
    rho : float
        Utilisation with all cells up.
    n_cells : int
        Number of cells.
    theta_d : float
        Poison rate times downtime.

    Returns
    -------
    float
        ``rho / (1 - E[down] / N)``; 1 or more predicts a collapse.
    """
    down = theta_d * (1 - erlang_b(n_cells, theta_d))
    left = 1 - down / n_cells
    return rho / left if left > 0 else float("inf")


def mean_sojourn(lam, m, mu=1.0):
    """Mean sojourn time of an M/M/m cell: ``1/mu + C / (m mu - lam)``.

    Parameters
    ----------
    lam : float
        Arrival rate of the cell.
    m : int
        Servers.
    mu : float
        Service rate.

    Returns
    -------
    float
        Mean sojourn time.
    """
    return 1.0 / mu + erlang_c(m, lam / mu) / (m * mu - lam)


@functools.lru_cache(maxsize=4096)
def episode_count_pmf(crash_rate, down_time, window, cells=1, nodes=48):
    """Distribution of the number of crash episodes in a window (alternating renewal).

    A cell is up for an exponential time with rate ``crash_rate`` (a crash attempt that
    finds it up starts an episode), then down for exactly ``down_time``; attempts while
    it is down are lost. Episodes are therefore a renewal process with inter-episode time
    ``down_time + Exp(crash_rate)``, not a Poisson process (its count variance is
    ``1 / (1 + x D)^2`` of a Poisson count with the same mean, asymptotically). The cell
    starts in its stationary state: up with probability ``1 - u`` (then the first episode
    comes after ``Exp(crash_rate)``), or down with a residual downtime uniform on
    ``[0, D]``. With ``S_k`` the time of the ``k``-th episode,

    ``P(K >= k) = (1 - u) G_k(W - (k - 1) D) + u E_R[G_k(W - R - (k - 1) D)]``,

    ``G_k`` the gamma(``k``, ``crash_rate``) distribution function; the expectation over
    ``R`` uses Gauss-Legendre quadrature. ``cells`` independent cells add their counts
    (convolution).

    Parameters
    ----------
    crash_rate : float
        Crash attempts per unit time on one cell.
    down_time : float
        Downtime ``D``.
    window : float
        Window length ``W``.
    cells : int
        Number of independent cells whose episodes add up.
    nodes : int
        Quadrature nodes for the residual downtime.

    Returns
    -------
    numpy.ndarray
        ``pmf[k] = P(K = k)``, trimmed where the tail is below ``1e-16``.
    """
    u = down_fraction(crash_rate, down_time)
    kmax = int(window / down_time) + 2
    k = np.arange(1, kmax + 1)
    scale = 1.0 / crash_rate
    up = gamma.cdf(window - (k - 1) * down_time, k, scale=scale)
    x, w = roots_legendre(nodes)
    r = (x + 1) * down_time / 2
    down = (w / 2) @ gamma.cdf(
        window - r[:, None] - (k[None, :] - 1) * down_time, k[None, :], scale=scale
    )
    surv = np.concatenate([[1.0], (1 - u) * up + u * down, [0.0]])
    one = np.clip(surv[:-1] - surv[1:], 0.0, None)
    one = one[: max(2, int(np.flatnonzero(one > 1e-16).max()) + 1)]
    pmf = one
    for _ in range(cells - 1):
        pmf = np.convolve(pmf, one)
        pmf = pmf[: max(2, int(np.flatnonzero(pmf > 1e-16).max()) + 1)]
    return pmf / pmf.sum()


def client_violation_prob(
    n_req, crash_rate, down_time, lam_cell, m, window, budget, share=1.0, cells=1
):
    """Equation (11): probability that a client's failed fraction exceeds the budget ``b``.

    A client with ``n_req`` requests in a window of length ``window`` sends a share
    ``share`` of them to each of ``cells`` cells that crash independently. Each crash
    episode of a cell costs the client the requests that arrive during the downtime ``D``
    and those present in the cell at the crash: a Poisson number with mean
    ``mu = r (D + E[T])``, ``r = share n_req / window`` the client's rate into that cell
    (the client is a thin share of the traffic, so its requests are close to a thinned
    Poisson stream). Given ``K`` episodes in the window (``episode_count_pmf``), the
    failure count is Poisson with mean ``K mu``, so

    ``P(Y > b n) = sum_k P(K = k) P(Poisson(k mu) > b n)``.

    Parameters
    ----------
    n_req : float
        Requests of the client in the window.
    crash_rate : float
        Crash attempts per unit time on each cell.
    down_time : float
        Downtime ``D``.
    lam_cell : float
        Total arrival rate of the cell.
    m : int
        Servers of the cell.
    window : float
        Measurement window length.
    budget : float
        Error budget ``b``.
    share : float
        Share of the client's requests routed to each cell.
    cells : int
        Number of such cells (``N`` under a diluting router, with ``share = 1/N``).

    Returns
    -------
    float
        ``P(failures > b n_req)``.
    """
    if crash_rate <= 0 or share <= 0:
        return 0.0
    pmf = episode_count_pmf(float(crash_rate), float(down_time), float(window), int(cells))
    mu_ep = share * n_req / window * (down_time + mean_sojourn(lam_cell, m))
    ks = np.arange(pmf.size)
    tail = np.where(ks == 0, 0.0, poisson.sf(math.floor(budget * n_req), np.maximum(ks, 1) * mu_ep))
    return float(np.dot(pmf, tail))

# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Carlos Ulisses Flores (Codex Hash Ltda.)
"""Coupled queueing and failure simulator for a service split into cells.

Purpose
-------
A service has ``c`` identical servers split into ``N`` cells of ``m = c / N`` servers.
Each cell is a first-come-first-served (FCFS) multi-server queue, simulated exactly by
the server-release-time recursion. Requests carry a client key; a router maps each
request to a cell. Cells crash and restart:

* class B (per-instance): each cell crashes as an independent Poisson process;
* class C (load-triggered): requests of one "poison" key crash the cell they are
  dispatched to.

Crash semantics (fixed in the pre-registration, ``data/PREREGISTRATION.md``):

1. at a crash, every request present in the cell (queued or in service) is killed;
2. the cell is down for ``D`` time units and restarts empty;
3. a crash that hits a cell that is already down has no effect;
4. a request dispatched to a down cell is rejected (static routers) -- the
   health-aware routers (``EVENT_HEALTH``, ``SHUFFLE_CHOICE``) only pick live cells
   and reject only when none of their candidate cells is live;
5. a poison request crashes its cell at dispatch and is excluded from all metrics.

Routers
-------
``EVENT``            uniform random cell per request (Bernoulli split).
``EVENT_HEALTH``     uniform random cell among the live cells.
``ROUND_ROBIN``      global counter modulo ``N`` (poison requests advance the counter).
``KEY``              cell = hash(key) mod N (key affinity).
``SHUFFLE_CHOICE``   each key owns two distinct cells; the request joins the live one
                     with fewer requests present (queued or in service), as a
                     least-outstanding-requests balancer would see it; ties at random.
                     With N = 1 both cells are the same cell (degenerate case).
``SHUFFLE_RANDOM``   same two cells, one picked at random, no health check.

Inputs and outputs
------------------
``simulate`` takes time-sorted event arrays and returns, per event, the status
(0 served, 1 rejected, 2 killed, 3 poison, -1 crash event), the waiting time and the
completion time. Run it through ``isolation.experiment``; it is not meant to be called
by hand.

Author: Carlos Ulisses Flores (ORCID 0000-0002-6034-7765).
Repository: https://github.com/ulissesflores/mit507-yape-architecture-sim
"""

import numpy as np
from numba import njit

EVENT, EVENT_HEALTH, ROUND_ROBIN, KEY, SHUFFLE_CHOICE, SHUFFLE_RANDOM = range(6)
ROUTER_NAMES = {
    "event": EVENT,
    "event_health": EVENT_HEALTH,
    "round_robin": ROUND_ROBIN,
    "key": KEY,
    "shuffle_choice": SHUFFLE_CHOICE,
    "shuffle_random": SHUFFLE_RANDOM,
}

REQUEST, POISON, CRASH_B = 0, 1, 2
SERVED, REJECTED, KILLED, POISON_STATUS = 0, 1, 2, 3


@njit(cache=True)
def _replace_min(heap, base, m, value):
    """Replace the minimum of the min-heap ``heap[base:base+m]`` and restore order.

    Parameters
    ----------
    heap : numpy.ndarray
        Flat array holding one min-heap of ``m`` release times per cell.
    base : int
        Offset of the cell's heap.
    m : int
        Heap size (servers per cell).
    value : float
        New release time of the server that took the request.
    """
    heap[base] = value
    i = 0
    while True:
        left = 2 * i + 1
        if left >= m:
            break
        child = left
        right = left + 1
        if right < m and heap[base + right] < heap[base + left]:
            child = right
        if heap[base + child] < heap[base + i]:
            tmp = heap[base + i]
            heap[base + i] = heap[base + child]
            heap[base + child] = tmp
            i = child
        else:
            break


@njit(cache=True)
def _push(hc, hcell, hep, size, t, cell, ep):
    """Push a (completion time, cell, epoch) entry on the global departure heap.

    Parameters
    ----------
    hc, hcell, hep : numpy.ndarray
        Heap arrays (time, cell, epoch).
    size : int
        Current heap size.
    t : float
        Completion time.
    cell : int
        Cell of the request.
    ep : int
        Epoch of the cell when the request entered.

    Returns
    -------
    int
        New heap size.
    """
    i = size
    hc[i] = t
    hcell[i] = cell
    hep[i] = ep
    while i > 0:
        parent = (i - 1) // 2
        if hc[parent] <= hc[i]:
            break
        hc[parent], hc[i] = hc[i], hc[parent]
        hcell[parent], hcell[i] = hcell[i], hcell[parent]
        hep[parent], hep[i] = hep[i], hep[parent]
        i = parent
    return size + 1


@njit(cache=True)
def _pop(hc, hcell, hep, size):
    """Remove the root of the departure heap.

    Parameters
    ----------
    hc, hcell, hep : numpy.ndarray
        Heap arrays.
    size : int
        Current heap size (> 0).

    Returns
    -------
    int
        New heap size.
    """
    size -= 1
    hc[0] = hc[size]
    hcell[0] = hcell[size]
    hep[0] = hep[size]
    i = 0
    while True:
        left = 2 * i + 1
        if left >= size:
            break
        child = left
        if left + 1 < size and hc[left + 1] < hc[left]:
            child = left + 1
        if hc[child] < hc[i]:
            hc[child], hc[i] = hc[i], hc[child]
            hcell[child], hcell[i] = hcell[i], hcell[child]
            hep[child], hep[i] = hep[i], hep[child]
            i = child
        else:
            break
    return size


@njit(cache=True)
def _crash(cell, t, down_time, m, heap, down_until, head, nxt, comp, status):
    """Crash ``cell`` at time ``t``: kill present requests, restart empty after ``down_time``.

    Parameters
    ----------
    cell : int
        Cell index.
    t : float
        Crash time.
    down_time : float
        Downtime ``D``.
    m : int
        Servers per cell.
    heap, down_until, head, nxt, comp, status : numpy.ndarray
        Simulator state, modified in place.
    """
    j = head[cell]
    while j != -1:
        if status[j] == SERVED and comp[j] > t:
            status[j] = KILLED
        j = nxt[j]
    head[cell] = -1
    base = cell * m
    for s in range(m):
        heap[base + s] = t + down_time
    down_until[cell] = t + down_time


@njit(cache=True)
def simulate(
    t_ev, kind_ev, key_ev, svc_ev, u_ev, crash_cell, router, n_cells, m, keycell, shard, down_time
):
    """Run one replication.

    Parameters
    ----------
    t_ev : numpy.ndarray
        Event times, sorted ascending.
    kind_ev : numpy.ndarray
        ``REQUEST``, ``POISON`` or ``CRASH_B`` per event.
    key_ev : numpy.ndarray
        Client key of each request (ignored for crash events).
    svc_ev : numpy.ndarray
        Service requirement of each request.
    u_ev : numpy.ndarray
        Uniform(0, 1) draw per event, used by the random routers.
    crash_cell : numpy.ndarray
        Target cell of each ``CRASH_B`` event (-1 otherwise).
    router : int
        Router code (see module docstring).
    n_cells : int
        Number of cells ``N``.
    m : int
        Servers per cell.
    keycell : numpy.ndarray
        Cell of each key under key affinity.
    shard : numpy.ndarray
        ``(K, 2)`` array with the two distinct cells of each key (shuffle sharding).
    down_time : float
        Downtime ``D`` after a crash.

    Returns
    -------
    status : numpy.ndarray
        Per-event status code.
    wait : numpy.ndarray
        Waiting time of served requests.
    comp : numpy.ndarray
        Completion time of served requests.
    """
    n = t_ev.size
    heap = np.zeros(n_cells * m)
    down_until = np.full(n_cells, -1.0)
    head = np.full(n_cells, -1, np.int64)
    tail = np.full(n_cells, -1, np.int64)
    nxt = np.full(n, -1, np.int64)
    status = np.full(n, -1, np.int8)
    wait = np.zeros(n)
    comp = np.zeros(n)
    rr = 0
    present = np.zeros(n_cells, np.int64)
    epoch = np.zeros(n_cells, np.int64)
    hc = np.zeros(n)
    hcell = np.zeros(n, np.int64)
    hep = np.zeros(n, np.int64)
    hsize = 0
    for j in range(n):
        t = t_ev[j]
        kind = kind_ev[j]
        while hsize > 0 and hc[0] <= t:
            if hep[0] == epoch[hcell[0]]:
                present[hcell[0]] -= 1
            hsize = _pop(hc, hcell, hep, hsize)
        if kind == CRASH_B:
            c = crash_cell[j]
            if down_until[c] <= t:
                _crash(c, t, down_time, m, heap, down_until, head, nxt, comp, status)
                tail[c] = -1
                present[c] = 0
                epoch[c] += 1
            continue
        k = key_ev[j]
        u = u_ev[j]
        cell = -1
        if router == EVENT:
            cell = min(int(u * n_cells), n_cells - 1)
        elif router == ROUND_ROBIN:
            cell = rr % n_cells
            rr += 1
        elif router == KEY:
            cell = keycell[k]
        elif router == SHUFFLE_RANDOM:
            cell = shard[k, 0] if u < 0.5 else shard[k, 1]
        elif router == EVENT_HEALTH:
            live = 0
            for c in range(n_cells):
                if down_until[c] <= t:
                    live += 1
            if live > 0:
                pick = min(int(u * live), live - 1)
                for c in range(n_cells):
                    if down_until[c] <= t:
                        if pick == 0:
                            cell = c
                            break
                        pick -= 1
        elif router == SHUFFLE_CHOICE:
            a = shard[k, 0]
            b = shard[k, 1]
            la = down_until[a] <= t
            lb = down_until[b] <= t
            if la and lb:
                if present[a] < present[b]:
                    cell = a
                elif present[b] < present[a]:
                    cell = b
                else:
                    cell = a if u < 0.5 else b
            elif la:
                cell = a
            elif lb:
                cell = b
        if kind == POISON:
            status[j] = POISON_STATUS
            if cell >= 0 and down_until[cell] <= t:
                _crash(cell, t, down_time, m, heap, down_until, head, nxt, comp, status)
                tail[cell] = -1
                present[cell] = 0
                epoch[cell] += 1
            continue
        if cell < 0 or down_until[cell] > t:
            status[j] = REJECTED
            continue
        base = cell * m
        start = heap[base]
        if start < t:
            start = t
        done = start + svc_ev[j]
        _replace_min(heap, base, m, done)
        wait[j] = start - t
        comp[j] = done
        status[j] = SERVED
        present[cell] += 1
        hsize = _push(hc, hcell, hep, hsize, done, cell, epoch[cell])
        if tail[cell] == -1:
            head[cell] = j
        else:
            nxt[tail[cell]] = j
        tail[cell] = j
    return status, wait, comp

# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Carlos Ulisses Flores (Codex Hash Ltda.)
"""Deterministic transition tests of the crash semantics and of the health-aware routers.

Each test builds a handful of events by hand and checks the status and waiting time the
simulator returns, so that a bug the closed-form tests cannot see (work kept after a
restart, a crash honoured during downtime, a health-aware router picking a down cell,
the choice of two reading the wrong queue) fails here.

Run: ``python -m pytest tests/test_semantics.py``.

Author: Carlos Ulisses Flores (ORCID 0000-0002-6034-7765).
Repository: https://github.com/ulissesflores/mit507-yape-architecture-sim
"""

import numpy as np

from isolation.sim import (
    CRASH_B,
    KILLED,
    POISON,
    POISON_STATUS,
    REJECTED,
    REQUEST,
    ROUTER_NAMES,
    SERVED,
    simulate,
)

D = 20.0


def run(events, router, n_cells, m=1, shard=None):
    """Simulate hand-built events.

    Parameters
    ----------
    events : list of tuple
        ``(time, kind, service, u, crash_cell)``, already sorted by time; key is 0.
    router : str
        Router name.
    n_cells : int
        Number of cells.
    m : int
        Servers per cell.
    shard : tuple of int, optional
        The two cells of key 0 (shuffle routers).

    Returns
    -------
    tuple of numpy.ndarray
        Status and waiting time per event.
    """
    t, kind, svc, u, cell = (np.array(c) for c in zip(*events, strict=True))
    shard_arr = np.array([shard or (0, min(1, n_cells - 1))], np.int64)
    status, wait, _ = simulate(
        t.astype(float),
        kind.astype(np.int8),
        np.zeros(t.size, np.int64),
        svc.astype(float),
        u.astype(float),
        cell.astype(np.int64),
        ROUTER_NAMES[router],
        n_cells,
        m,
        np.zeros(1, np.int64),
        shard_arr,
        D,
    )
    return status, wait


def test_crash_kills_queued_and_in_service_and_restarts_empty():
    """A crash kills both present requests; the cell rejects while down, restarts empty."""
    ev = [
        (0.0, REQUEST, 10.0, 0.0, -1),  # in service until 10
        (1.0, REQUEST, 1.0, 0.0, -1),  # queued behind it
        (2.0, CRASH_B, 0.0, 0.0, 0),  # kills both, down until 22
        (3.0, REQUEST, 1.0, 0.0, -1),  # rejected
        (5.0, CRASH_B, 0.0, 0.0, 0),  # cell already down: no effect
        (23.0, REQUEST, 1.0, 0.0, -1),
    ]  # served at once: restart is empty
    status, wait = run(ev, "event", 1)
    assert list(status[[0, 1, 3, 5]]) == [KILLED, KILLED, REJECTED, SERVED]
    assert wait[5] == 0.0


def test_completed_request_survives_a_later_crash():
    """A request that finished before the crash is not killed."""
    ev = [(0.0, REQUEST, 1.0, 0.0, -1), (2.0, CRASH_B, 0.0, 0.0, 0)]
    status, _ = run(ev, "event", 1)
    assert status[0] == SERVED


def test_crash_during_downtime_does_not_extend_it():
    """The downtime ends at the first crash plus D, not at the second crash plus D."""
    ev = [(0.0, CRASH_B, 0.0, 0.0, 0), (10.0, CRASH_B, 0.0, 0.0, 0), (21.0, REQUEST, 1.0, 0.0, -1)]
    status, _ = run(ev, "event", 1)
    assert status[2] == SERVED


def test_static_split_rejects_but_health_aware_reroutes():
    """With cell 0 down, u = 0 maps to cell 0: rejected by the split, served by health.

    The health-aware split draws among the live cells only, so any u is served.
    """
    ev = [(0.0, CRASH_B, 0.0, 0.0, 0), (1.0, REQUEST, 1.0, 0.0, -1), (2.0, REQUEST, 1.0, 0.9, -1)]
    assert run(ev, "event", 2)[0][1] == REJECTED
    assert list(run(ev, "event_health", 2)[0][1:]) == [SERVED, SERVED]


def test_health_aware_rejects_only_when_every_cell_is_down():
    """With both cells down the health-aware split has nowhere to go."""
    ev = [(0.0, CRASH_B, 0.0, 0.0, 0), (0.5, CRASH_B, 0.0, 0.0, 1), (1.0, REQUEST, 1.0, 0.7, -1)]
    assert run(ev, "event_health", 2)[0][2] == REJECTED


def test_poison_crashes_the_cell_it_is_dispatched_to():
    """A poison request is excluded and kills the request present in its cell."""
    ev = [(0.0, REQUEST, 10.0, 0.0, -1), (1.0, POISON, 0.0, 0.0, -1), (2.0, REQUEST, 1.0, 0.0, -1)]
    status, _ = run(ev, "event", 1)
    assert list(status) == [KILLED, POISON_STATUS, REJECTED]


def test_choice_of_two_joins_the_cell_with_fewer_requests():
    """Cell 0 holds a long request; the next one goes to the empty cell 1 and never waits."""
    ev = [
        (0.0, REQUEST, 100.0, 0.0, -1),  # tie, u < 0.5 -> cell 0
        (1.0, REQUEST, 1.0, 0.0, -1),
    ]  # fewer present in cell 1
    status, wait = run(ev, "shuffle_choice", 2, shard=(0, 1))
    assert list(status) == [SERVED, SERVED] and wait[1] == 0.0


def test_choice_of_two_counts_departures():
    """After cell 0's request leaves, the tie rule decides again (u >= 0.5 -> cell 1)."""
    ev = [
        (0.0, REQUEST, 1.0, 0.0, -1),
        (0.5, REQUEST, 100.0, 0.9, -1),
        (5.0, REQUEST, 1.0, 0.9, -1),
    ]
    # t = 0.5: cell 0 has one request, so cell 1 takes the long one; t = 5: cell 0 is
    # empty again (departure counted) and has fewer requests than cell 1; without the
    # departure the counts would tie and u >= 0.5 would send it behind the long request.
    _, wait = run(ev, "shuffle_choice", 2, shard=(0, 1))
    assert wait[2] == 0.0


def test_choice_of_two_skips_a_down_shard():
    """The emptier shard is down, so the request joins the busy live one."""
    ev = [
        (0.0, REQUEST, 100.0, 0.0, -1),  # cell 0
        (1.0, CRASH_B, 0.0, 0.0, 1),  # cell 1 down until 21
        (2.0, REQUEST, 1.0, 0.9, -1),
    ]  # cell 1 has fewer requests but is down
    status, wait = run(ev, "shuffle_choice", 2, shard=(0, 1))
    assert status[2] == SERVED and wait[2] == 98.0


def test_choice_of_two_forgets_killed_work():
    """Requests killed by a crash leave the count of their cell."""
    ev = [
        (0.0, REQUEST, 100.0, 0.0, -1),  # cell 0
        (1.0, REQUEST, 100.0, 0.0, -1),  # cell 1 (fewer present)
        (2.0, CRASH_B, 0.0, 0.0, 1),  # kills cell 1's request, down until 22
        (30.0, REQUEST, 1.0, 0.0, -1),
    ]  # counts 1 vs 0 -> cell 1; a stale count
    # of 1 would tie and u < 0.5 would send it behind cell 0's request.
    status, wait = run(ev, "shuffle_choice", 2, shard=(0, 1))
    assert status[1] == KILLED and status[3] == SERVED and wait[3] == 0.0

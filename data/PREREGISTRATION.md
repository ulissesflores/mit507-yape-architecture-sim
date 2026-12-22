# Pre-registration: The price of isolation — when splitting a service into cells pays off

Author: Carlos Ulisses Flores (ORCID 0000-0002-6034-7765), Codex Hash Research Laboratory.
Written: 2026-12-22. Status: **frozen before the confirmatory grid**. The SHA-256 of this file
and of every file listed in `data/prereg-code.sha256` (code, locked environment
`requirements.lock`, validation records `output/kat.json` and `output/semantic_mutants.json`) is
in `data/preregistration.sha256`, timestamped with OpenTimestamps and RFC 3161
(`data/timestamps/`). The grid script refuses to run, and the analysis refuses to report, unless
the freeze matches and both timestamps verify (`scripts/freeze_prereg.py --check-stamped`). Amendments go below the
last section, dated, with a new hash and timestamp; nothing above them is edited.

## 1. Question

With the **same total capacity** `c` and the **same metric** (time from arrival to durable
completion, or failure), splitting a service into `N` cells of `m = c/N` servers costs tail
latency (loss of queue pooling) and buys a smaller failure scope. Which failure scope, and for
whom, depends on the router. The study asks where each router pays off, as a function of the
poison rate, the client's error budget, key skew and load, and what shuffle sharding with a
choice of two cells and a health-aware router change.

## 2. What was already known or seen before this registration (disclosure)

1. **Literature.** Pooling efficiency (Smith & Whitt, 1981; Halfin & Whitt, 1981), pooling under
   failures with independent and shared failures for single-server pools (Andradóttir, Ayhan &
   Down, 2016, text read, tables not read), key-skew load imbalance and two choices per key on the
   load side (Nasir et al., 2015, read in full; Saino et al., 2019; Agrawal et al., 2024, abstract).
   Fang et al. (2019) could not be read beyond the abstract (closed access, no open copy found on
   2026-12-22).
2. **Exploratory pilot** (2026-12-21; `c = 60`, 10 replications, queue and failure simulated
   separately, seeds 1000+, 5000+, 7000). Five pre-written predictions: P1 simulator matches
   Erlang C (20/20 rows inside the CI; a mutant using Erlang B failed 8/8); P2 round robin with
   one server per cell matches GI/M/1 (pass); P3 key affinity matches the M/M/m mixture (pass
   with three named exceptions, one near-critical); P4 tail latency grows with `N`, round robin
   below the Bernoulli split, key skew worse (pass); P5 "the mean failed fraction under a poison
   key falls with `N` only under key affinity" was **partly falsified**: with rare poison the mean
   falls as `1/N` under every router. Post-hoc sensitivity (also exploratory) showed the pattern
   that motivates H3: key affinity hits about `1/N` of the clients fully, per-request routing hits
   every client a little; which is better depends on the error budget (at `N = 12`, budget 10%:
   round robin 0.01 of clients above budget, key affinity 0.086), and with frequent poison key
   affinity wins at every budget up to `N = 30`. Under Zipf 0.8 the hottest key-affinity cell
   exceeds capacity with probability 0.94 at `N = 12`, `rho = 0.8` (500 hash draws).
   **H3 is therefore informed by the pilot**; its confirmatory value is new seeds, `c = 120`,
   coupled queueing and crashes (requests in a crashing cell are killed), 30 replications, and a
   sign rule derived from a closed form for the per-client tail (Equation 11) before the run.
3. **Independent review of the design** (2026-12-22, before any confirmatory number), in three
   rounds by a model of another family, reading the code: the first reported 8 blocking, 15 major
   and 7 minor issues; the second, on the revised code, found 26 of them resolved, 4 partly
   resolved, and 11 new issues (3 blocking: the count of crash episodes in Equation (11) was
   modelled as Poisson; the validation record was not tied to the code; the grid could start
   before the timestamps); the third found 12 of the remaining 15 resolved and 3 tamper-resistance
   gaps (results rewritable with a recomputed manifest hash, unverified identities of the
   transition tests and planted defects, timestamp files checked only by their header), closed
   by the spot re-runs, exact identities, pinned TSA certificates and the attestation check.
   Everything was addressed before this freeze (section 9). None of it
   used a confirmatory number.
4. **Before this freeze and outside the grid**: the known-answer tests (section 7) were run with
   the final code (results in `output/kat.json`), including the failed fraction `F` of key
   affinity and of the Bernoulli split under one poison setting (`N = 12`, `rho = 0.8`,
   `theta D = 0.5`) and the share of clients over budget `G_b` of the Bernoulli split at the same
   setting with `N = 12` and `N = 30` (Equation 11). Two of those per-client metrics coincide
   with confirmatory H3/H3c cells of the Bernoulli split (`rho = 0.8`, `s = 0`, `theta D = 0.5`),
   seen with other seeds and a window of 8,500 instead of 9,500: `N = 12`, `b = 0.05`, observed
   0.140 against 0.174 predicted; `N = 30`, `b = 0.01`, observed 0.960 against 0.947. They are
   disclosed here and are not evidence for H3, whose sign is an event-versus-key contrast; deterministic transition tests of the crash
   semantics and of both health-aware routers (`tests/test_semantics.py`, 10 tests; five planted
   defects in the simulator, each failing at least one of them, `output/semantic_mutants.json`);
   a Monte Carlo check of the episode-count distribution of Equation (11) against a direct
   simulation of the renewal process (means, variances and three quantiles agree); a mechanics
   smoke test (seeds 999,100) checked invariants of all six routers without printing any metric;
   dry runs of the whole pipeline (2 replications, seed bases 999,500, 999,700 and 999,900)
   checked that the code runs, and their outputs were deleted unread; a census of the decision
   families from parameters and key hashes only, before any confirmatory run
   (`scripts/design_census.py` -> `output/design_census.json`): H2 48 cells, H3 21 clear cells
   of which exactly **one** (`rho`, `s`, `theta`, `N`) setting carries both predicted signs (so
   H3(b) rests on a single candidate setting), H3c 28 cells, H4 72, H5(a) 24, H5(b) 10, H5(c) 60
   eligible cost cells, H5d 12, H6 10 collapse and 6 safe cells. No family is empty. **Shuffle sharding (H5) and the health-aware router (H6) have never been run with any
   metric visible.**

## 3. Model

- Poisson arrivals at rate `lambda = rho c`, service with mean 1 (exponential; lognormal with
  `sigma = 1` in the cost grid), `c = 120` servers split into `N in {1, 2, 4, 6, 12, 30, 60}`
  cells of `m = c/N` servers. Each cell is FCFS, simulated exactly by the server release-time
  recursion (`isolation/sim.py`).
- Clients: `K = 1,000` keys with Zipf popularity `p_k ~ k^-s`. The poison key is the key of
  popularity rank 500. It sends ordinary requests as any client and, separately, a Poisson stream
  of poison requests (a client whose rare malformed request crashes the process); all its
  requests are excluded from every metric.
- Routers: `event` (uniform random cell), `event_health` (uniform among live cells),
  `round_robin` (global counter, poison requests advance it), `key` (`hash(key) mod N`),
  `shuffle_choice` (each key owns two distinct random cells; the request joins the live one with
  fewer requests present, queued or in service, as a least-outstanding-requests balancer sees it;
  ties at random), `shuffle_random` (one of the two at random, no health check). Hashes are
  redrawn per replication from their own random stream (`[seed, 11]`), so the routing maps and
  every prediction of a replication can be recomputed from its seed without its arrivals. At `N = 1` both shuffle cells are the single cell (degenerate case,
  excluded from every hypothesis).
- Crash semantics: a crash kills every request present in the cell (queued or in service); the
  cell is down for `D = 20` mean service times and restarts empty; a crash on a down cell has no
  effect; a request dispatched to a down cell is rejected, except that `event_health` and
  `shuffle_choice` only dispatch to live cells and reject when none of their candidates is live.
  A poison request crashes its cell at dispatch. Class B: each cell crashes as an independent
  Poisson process with `gamma D = 0.01`. Class C: poison requests arrive as Poisson with
  `theta D in {0.5, 5}`. Crashes and poison requests continue until the horizon.
- Measurement window: requests arriving in `[warm-up, horizon - 500]`, poison key excluded. A
  request whose sojourn would exceed 500 mean service times counts as failed (client timeout).
  Whether that happens is known by the horizon for every measured request, and every request
  below the timeout completes before the horizon, after every crash that could kill it was
  simulated, so no outcome is censored. The timeout binds only in overloaded cells.
- Metrics per run (`isolation/experiment.py`): `q99` of the sojourn time of served requests;
  failed fraction `F` (rejected, killed or timed out); per-client `G_b`, the share of clients with at least
  150 requests in the window (every client but the poison key, by construction of the grid)
  whose failed fraction exceeds the budget `b in {0.001, 0.01, 0.05, 0.1}`; `bad_share`, the share
  of measured requests that failed or took longer than `tau = 10`; `drift = (w4 + 0.01) /
  (w1 + 0.01)`, with `w1`, `w4` the mean waits of the served requests that arrived in the first and
  last quarter of the window (a stationary queue gives about 1, a queue whose wait grows linearly
  about 2 or more). `Glat_b` (failed or slower than `tau`) is recorded as **exploratory**: it
  enters no decision.

### Closed forms (validation, cell selection and sign predictions)

Every predicted value used by a decision rule is computed from the parameters and the key
hashes of the replication, never from a simulated outcome.

- (1)-(4) Erlang C, waiting and sojourn tails, independent M/M/m cells under the Bernoulli split.
- (6) Round robin with `m = 1`: GI/M/1 with Erlang-`N` arrivals.
- (7) Key affinity: mixture of M/M/m cells with rates `lambda sum_{h(k)=i} p_k`.
- (8) Failed fraction of a statically routed M/M/m cell crashed at rate `x` while up:
  `F(x) = u + (1 - u) (1 - E[exp(-x T)])`, `u = x D / (1 + x D)`, where `T` is the sojourn time
  of an accepted request and `E[exp(-x T)] = [(1 - C) + C (m - lambda_i) / (m - lambda_i + x)] /
  (1 + x)` (FCFS M/M/m, service rate 1, `C` the Erlang C of the cell). Rejected by PASTA; killed
  when a crash falls inside the sojourn. The restart transient is ignored. For round robin the
  cell arrivals are not Poisson; Equation (8) is then an approximation whose kill term is below
  6% of `F` in the class-B grid.
- (10) Health-aware split under a poison key: each poison request crashes one live cell for `D`;
  with every cell down it has no effect. Down cells are therefore an Erlang loss system with
  offered load `theta D` on `N` servers, `E[down] = theta D (1 - B(N, theta D))`, and the
  utilisation of the live capacity is `U = rho / (1 - E[down] / N)`.
- (11) Per-client tail. A client with `n` requests in a window `W` loses, in each crash episode
  of a cell it uses, the requests that arrive during the downtime and those present at the
  crash: a Poisson number with mean `mu = r (D + E[T])`, `r` its request rate into that cell (the
  client is a thin share of the traffic). The episodes of a cell form an alternating renewal
  process (up for `Exp(x)`, down for exactly `D`; attempts while down are lost), started in its
  stationary state, so `P(K >= k) = (1 - u) G_k(W - (k - 1) D) + u E_R[G_k(W - R - (k - 1) D)]`,
  `G_k` the gamma(`k`, `x`) distribution function and `R` uniform on `[0, D]`; cells add their
  counts by convolution. Given `K` episodes the failure count is Poisson with mean `K mu`, so
  `P(failures > b n) = sum_k P(K = k) P(Poisson(k mu) > b n)`. Under key affinity only the clients of the poison key's cell are
  exposed (`x = theta`, one cell); under the Bernoulli split every client is exposed to `N`
  cells with `x = theta / N` and `r = lambda p_k / N` each. `G_b` is predicted as the mean of
  this probability over clients.

Illustration, `s = 0`, `rho = 0.8`, `theta D = 0.5` (predicted `G_b`, Bernoulli split / key
affinity with a poison-cell share of `1/N`; the analysis uses each replication's hash map):

| N | b = 0.001 | b = 0.01 | b = 0.05 | b = 0.1 |
|---|---|---|---|---|
| 6 | 1.000 / 0.167 | 1.000 / 0.167 | 0.999 / 0.167 | 0.040 / 0.167 |
| 12 | 1.000 / 0.083 | 1.000 / 0.083 | 0.154 / 0.083 | 0.000 / 0.083 |
| 30 | 1.000 / 0.033 | 0.957 / 0.033 | 0.000 / 0.033 | 0.000 / 0.033 |
| 60 | 1.000 / 0.017 | 0.359 / 0.017 | 0.000 / 0.017 | 0.000 / 0.017 |

At `theta D = 5` the Bernoulli split puts every client over every budget up to `N = 30`.

## 4. Deviations from the genesis plan, decided before any confirmatory number

Only `c = 120`. Failure class A (per-server) is not run: Andradóttir et al. (2016) already show
that pooling dominates it. Class D (common cause) is equal for every `N` by construction and is
not run. The square-root staffing check is dropped (textbook). Lognormal service enters only the
cost grid. Failure duration `D` is fixed at 20. `K = 1,000` keys instead of 10,000 so that every
client has enough requests (at least about 230 expected) for a per-client failed fraction.

## 5. Confirmatory grid (`scripts/run_grid.py`)

- **Cost grid** (no failures): `rho in {0.5, 0.7, 0.8, 0.9, 0.95}`; exponential and lognormal
  service; routers `event`, `round_robin`, `key`, `shuffle_choice` at `s = 0`; `key`,
  `shuffle_choice`, `shuffle_random` at `s = 0.8`; `key`, `shuffle_choice` at `s = 1.1`. Horizon
  `max(10000, 60 t_r)` and warm-up `max(1000, 20 t_r)`, with `t_r = (1 + cs^2) / (2 (2 (1 -
  sqrt(rho))^2))` (relaxation time of the slowest cell, `m = 2`, times the heavy-traffic factor of
  the service variability, `cs^2 = e - 1` for the lognormal). Arms whose median drift exceeds 1.5
  are reported as not stationary.
- **Failure grid**: `rho in {0.8, 0.9}`, `s in {0, 0.8}`, scenarios C (`theta D = 0.5`), C
  (`theta D = 5`), B (`gamma D = 0.01`), all six routers, horizon 14,000, warm-up 4,000 (window
  9,500).
- `R = 30` replications per cell; common random numbers across routers and `N` (arrivals, keys,
  service, uniform draws, hashes, poison times; class B uses 60 independent crash processes and
  a run with `N` cells takes the first `N`); seeds from `numpy.random.SeedSequence([41000000,
  grid, load, skew, ..., replication])`.
- Design quantities stored with each run (parameters and hashes only): Equation (11) predictions
  at crash intensity factors 0.7, 1 and 1.3 for key affinity and the Bernoulli split (class C);
  Equation (8) for every static router (class B); and, in the cost grid with skew, whether a split
  of every key's load over its two shuffle cells keeping each cell below 0.95 of its servers
  exists (linear feasibility).
- `run_grid.py` refuses to write the confirmatory files unless the frozen hashes match and both
  timestamps verify, and the registered seed base and replication count are used; overrides are
  dry runs, marked as such and written elsewhere. `analyze.py` refuses (and writes nothing)
  unless the freeze and timestamps verify, the validation record belongs to the current code
  and passed, and the inventory is exactly the registered grid (every cell, replications 0 to
  29, no duplicates, no dry-run row, hashes matching the run manifests, every row's seed and
  stored predictions equal to their recomputation from the parameters, and two workloads per
  grid, chosen by the hash of the run file, re-run to identical rows). The TSA certificates are
  pinned by hash and the OpenTimestamps proof must carry an attestation; its Bitcoin anchor is
  checked with `ots verify` after the upgrade. These checks are tripwires against mistakes in
  the order of work; tamper evidence for the results comes from their hash chain and public
  timestamps, and the full grid can be re-run from the seeds.
- "Stable" in the selection rules of H3 and H4 means utilisation below 0.95 of the cell's
  servers (headroom so that a 30-replication mean is stationary), computed from the parameters
  and the key hashes.
- Every run is kept. Unstable or near-critical cells are reported with their probability and
  drift, never dropped.

## 6. Hypotheses and decision rules (`scripts/analyze.py`)

Router comparisons are paired by replication. The families are H2, H3 (parts a and b share
the clear cells), H4, H5(a), H5(b) and H5d, each Bonferroni-controlled over its own `K`
comparisons: a comparison is significant when its `1 - 0.05/K` Student-t interval over the 30
replications excludes zero, so the chance of any false significant result in a family is at
most 5%; H4 is an equivalence test with simultaneous `1 - 0.10/K` intervals. Cells are selected
and signed from the parameters and the closed forms only; no simulated outcome selects a cell.

| Id | Role | Statement | Passes if |
|---|---|---|---|
| H1 | gate | The simulator matches the closed forms | all 19 KAT rows pass, each of the 5 mutants fails a row of its section, the 10 transition tests pass and the 5 planted defects of `output/semantic_mutants.json` are killed (section 7); otherwise nothing else is reported |
| H2 | secondary (pilot-informed, textbook direction) | Where the Bernoulli split queues, round robin has lower `q99` | cost grid, `s = 0`, `N >= 2`, cells with Erlang C waiting probability `>= 0.05` under the split (parameters only): for every such `N`, the paired difference is significantly negative in `>= 90%` of its cells and significantly positive in none; drift is reported per arm, not used to select |
| H3 | **primary** (pilot-informed) | Concentrate or dilute: the sign of `G_b(event) - G_b(key)` follows Equation (11) | clear cells (class C, all `rho`, `s`, `theta`, `N >= 2`, `b`): predicted difference with the same sign at intensity factors 0.7, 1 and 1.3 and magnitude `>= max(0.02, half the larger prediction)`, poison cell stable; (a) the significant sign equals the predicted one in `>= 90%` of clear cells and is opposite in none; (b) inversion: some (`rho`, `s`, `theta`, `N in {6, 12, 30}`) has significant results of both predicted signs at two budgets |
| H3c | secondary | Equation (11) is calibrated | in `>= 80%` of class-C cells (`rho`, `s`, `theta`, `N >= 2`, `b`, poison cell stable), the mean observed `G_b` of **both** routers is within 0.10 of the prediction |
| H4 | secondary (replication) | Class B, static routers (`event`, `round_robin`, `key`, `shuffle_random`): `F` follows Equation (8); its downtime part does not depend on `N` | equivalence: the simultaneous `1 - 0.10/K` interval of mean `F` lies within 15% of Equation (8) in `>= 90%` of the `K` cells where every cell is stable |
| H5 | **primary** (never run) | Shuffle sharding with choice of two against key affinity | (a) `theta D = 0.5`, `b in {0.05, 0.1}`, `N in {12, 30, 60}`: `G_b(shuffle_choice)` significantly below `G_b(key)` in `>= 90%` of cells, above in none; (b) `s = 0`, `rho in {0.8, 0.9}`, both service laws, `N in {12, 30, 60}`, cells where Equation (4) gives the split a `q99` cost `>= 0.5` over the pool (exponential service; same cells for both laws): the contrast `(q_event - q_shuffle) - 0.5 (q_event - q_pool)` has a positive mean in every cell and is significant in `>= 90%`; (c) replications where key affinity is unstable (hottest cell `>= 1`) but a stable shuffle split exists: in every cost cell with `>= 10` of them, `shuffle_choice` drift `<= 1.5` in `>= 90%`; no eligible cell = fail. H5 passes if (a), (b) and (c) hold |
| H5d | secondary (never run) | With frequent poison, choice of two spreads kills | `theta D = 5`, `b = 0.01`, `N in {12, 30, 60}`: `G_b(shuffle_choice)` significantly above `G_b(key)` in `>= 90%` of cells, below in none |
| H6 | **primary** (never run) | Health-aware dilution of a poison key is a capacity loss (Equation 10) | class C, `event_health`, `N >= 6`: in collapse cells (`U >= 1.05`) `bad_share >= 0.8 (1 - 1/U)` in `>= 80%` of replications, and in safe cells (`U <= 0.85`) `bad_share <= 0.05` in `>= 80%`; both kinds must exist |

Reasoning behind H5 and H5d, written before any run. Clients whose two cells are both cells of
the poison key are fully exposed (share about `2 / (N (N - 1))`: 0.015, 0.0023, 0.0006 at
`N = 12, 30, 60`); about `4/N` of the clients share one cell with it and lose the requests present
in that cell when it crashes, which at `theta D = 0.5` is about 0.6% of their requests (below a
budget of 0.05) and at `theta D = 5` about 6% (above a budget of 0.01). Hence the predicted split
between H5(a) and H5d. Budgets 0.001 and 0.01 at `theta D = 0.5` are not predicted and are
reported descriptively, as is the comparison with round robin.

The collapse side of H6 is close to a consistency check: served throughput cannot exceed the
mean live capacity, so at least `1 - 1/U` of the requests must fail or wait. Its content is the
Erlang loss accounting of Equation (10) and the safe side. Predicted clear cells: collapse at
(`theta D = 5`; `rho = 0.8`; `N = 6, 12`; `U = 2.45, 1.37`) and (`theta D = 5`; `rho = 0.9`;
`N = 6, 12, 30`; `U = 2.76, 1.54, 1.08`); safe at (`theta D = 0.5`; `rho = 0.8`; `N = 12, 30, 60`;
`U = 0.835, 0.814, 0.807`); both skews.

**The thesis fails** if H3 fails (routing does not decide concentration versus dilution as
Equation 11 says). H5, H5d, H6 and the secondary hypotheses can fail without sinking the thesis;
their failure is reported as a result. A failed hypothesis is never rewritten after the data.

## 7. Validation gate (H1, `isolation/kat.py`, `tests/test_kat.py`)

Nineteen rows: Bernoulli split at `rho in {0.8, 0.9}`, `N in {1, 4, 12, 60}` (Equations 1-4);
round robin with `m = 1` at `rho in {0.8, 0.9}` (Equation 6); key affinity at Zipf 0.8,
`rho = 0.7`, `N in {2, 4}` (Equation 7, replications with the hottest cell below 0.95 only, at
least 10 of 20 required; each replication has its own hash map and therefore its own formula,
so these rows compare each replication with its own formula and test the paired differences); lognormal `m = 1` (Pollaczek-Khinchine); class B at `N in {1, 12}`
(Equation 8); class C under key affinity and under the Bernoulli split (Equation 8 with the poison
rate); and two per-client rows, Bernoulli split under the poison key at `rho = 0.8`,
`theta D = 0.5`, `N = 12` (budgets 0.03 and 0.05) and `N = 30` (budgets 0.01 and 0.02), 40
replications each, budgets chosen from the formula alone where the predicted `G_b` lies between
0.1 and 0.99 so that the distribution of Equation (11), not only its mean, is tested. Every
formula takes parameters only. A metric passes when the relative deviation is within tolerance
(3% for probability of waiting and `q99`, 5% for mean wait, 10% for `F`; for `G_b`, a
proportion, an absolute 0.05), or when the formula lies in a 99% interval whose half-width is
at most 10% of the mean (0.05 absolute for `G_b`). Mutants: Erlang B for Erlang C; hash routing
simulated where round robin is modelled; down fraction `x D` without the renewal correction; a
diluting router simulated where key affinity is modelled; a client counted over budget when its
expected failures exceed it (the mean of Equation 11 instead of its distribution). `python -m
isolation.kat` runs the transition tests too and writes the rows, the mutants, the tests, the
gate verdict and a fingerprint of the code it validated to `output/kat.json`;
`scripts/mutate_semantics.py` writes `output/semantic_mutants.json`. Both files are frozen with
this document, and `analyze.py` checks the fingerprint against the code it runs with.

## 8. Limits declared in advance

A model, not telemetry; no retries, no retry storms, no metastable states, no cost model; a
crash kills in-flight work (restart semantics); the poison request crashes its cell at dispatch;
the per-client metric counts clients equally; Equation (11) treats each client's request count
as fixed at its expectation, its losses per episode as Poisson and independent of the other
clients', and ignores the restart transient and edge effects at the window ends; round robin is outside the exact
reach of Equations (8) and (11).

## 9. Changes made after the independent review (before the freeze)

End-of-horizon censoring removed (measurement window ends 500 before the horizon); validation
gate enforced in the analysis and mutants run by the gate itself; inventory, seed base and dry
runs checked; Equation (8) rewritten with the sojourn transform from parameters (it used the
mean sojourn of survivors); drift cut by arrival time with a floor; collapse measured by
`bad_share`, never undefined; inversion required within one setting; Bonferroni control per
hypothesis; H2 per `N`, on cells selected by Erlang C; H3 signed and selected by Equation (11)
from parameters, with a robustness band, instead of the `2b` / `b/2` rule on measured sojourns;
the tautological concentration check of H3 removed; H4 with an equivalence margin and every
static router; H5 restated as directional predictions per budget and poison rate with the
reasoning above, and its stability part restricted to replications where a stable split exists;
the choice of two reads the number of requests present instead of the exact time at which a
server frees (no oracle); H6 accounts for the all-cells-down state (Erlang loss); class-B crash
processes coupled across `N`; heavier warm-up for lognormal service; deterministic transition
tests added; `N = 1` shuffle runs declared degenerate.

After the second round: the episode count of Equation (11) modelled as the alternating renewal
it is (the Poisson count overstated its variance by up to `(1 + x D)^2`; recomputed over the
grid's first three replications, the predicted `G_b` moved by at most 0.009 and no predicted
sign changed among the 426 event-versus-key differences of at least 0.02); per-client KAT rows
and a mutant for Equation (11); the validation record tied to the code by a fingerprint and
frozen with the transition tests and the planted-defect record; the grid and the analysis
require verified timestamps; the analysis recomputes every seed and stored prediction; the
client timeout closes the last censoring case; H2 and H5(b) select cells from parameters only
(drift and the measured `q99` gap no longer select); H3c counts a cell only when both routers
are calibrated; H4 uses simultaneous intervals; Bonferroni families and the meaning of "stable"
stated; the class-B prediction weights cells by measured traffic only; the key-affinity KAT
rows made paired (disclosed: with the hashes moved to their own stream, the first KAT run with
the unpaired rule failed one metric, mean wait at `N = 4`, deviation -5.7% against a 5%
tolerance with the formula inside a wide interval; paired, the difference is -0.0026 with 99%
interval [-0.0069, 0.0016], narrow and containing zero, and the row passes); the superseded
linear failed-fraction helpers removed; environment locked in `requirements.lock`.

## Amendments

(none)

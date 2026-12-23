<div align="center">

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/brand/banner-en-dark.svg">
  <img src="assets/brand/banner-en-light.svg" width="100%" alt="The price of isolation: when splitting a service into cells pays off">
</picture>

<h3>Splitting a service into cells can contain a faulty client. What that costs depends on the router and on how evenly clients use the service.</h3>

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.18641335.svg)](https://doi.org/10.5281/zenodo.18641335)
[![Code: Apache-2.0](https://img.shields.io/badge/code-Apache--2.0-blue.svg)](LICENSE)
[![Content: CC BY 4.0](https://img.shields.io/badge/content-CC%20BY%204.0-lightgrey.svg)](LICENSES/CC-BY-4.0.txt)
[![Python 3.13](https://img.shields.io/badge/python-3.13-blue.svg)](pyproject.toml)
[![Tests](https://img.shields.io/badge/tests-179%20passing-brightgreen.svg)](tests/)
[![Pre-registered](https://img.shields.io/badge/pre--registered-RFC%203161%20%2B%20OpenTimestamps-informational.svg)](data/PREREGISTRATION.md)
[![Seals](https://img.shields.io/badge/reproducible-SHA--256%20seals-informational.svg)](REPRODUCIBILITY.md)
[![CI](https://github.com/ulissesflores/mit507-yape-architecture-sim/actions/workflows/ci.yml/badge.svg)](https://github.com/ulissesflores/mit507-yape-architecture-sim/actions/workflows/ci.yml)
[![REUSE status](https://api.reuse.software/badge/github.com/ulissesflores/mit507-yape-architecture-sim)](https://api.reuse.software/info/github.com/ulissesflores/mit507-yape-architecture-sim)
[![OpenSSF Scorecard](https://api.securityscorecards.dev/projects/github.com/ulissesflores/mit507-yape-architecture-sim/badge)](https://securityscorecards.dev/viewer/?uri=github.com/ulissesflores/mit507-yape-architecture-sim)
[![OpenSSF Best Practices](https://www.bestpractices.dev/projects/18550/badge)](https://www.bestpractices.dev/projects/18550)
[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/ulissesflores/mit507-yape-architecture-sim/blob/main/colab/replication.ipynb)

**English** · [Português (Brasil)](README.pt-BR.md) · [Español](README.es.md) · [Italiano](README.it.md) · [עברית](README.he.md)

</div>

> [!IMPORTANT]
> **Finding.** In a simulation with exponential service, 60 cells and 80% load, shuffle sharding with
> a choice of two kept the 99th percentile of time in the system near that of one pool when clients
> were equally active: 5.3 against 4.6 mean service times. When client activity was uneven
> (popularity exponent 0.8) it reached 178.0, and 7.9% of the requests timed out and are not in that
> figure. Two secondary hypotheses failed and are reported below.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/brand/findings-en-dark.svg">
  <img src="assets/brand/findings-en-light.svg" width="100%" alt="Three findings. Tail, at 60 cells, load 0.8 and uniform keys: the 99th percentile of sojourn time is 4.6 for one pool, 12.0 for per-request splitting, 5.3 for shuffle sharding with a choice of two and 439.7 for key affinity. Sign rule: a formula fixed before the runs predicted which router leaves fewer clients over budget in 21 of 21 clear configurations, all at load 0.8 with uniform keys. Shuffle sharding: fewer clients over budget than key affinity in 24 of 24 configurations with rare poison, 12 to 60 cells and error budgets of 5% and 10%; with uniform keys, it recovers 91% to 98% of the tail lost to per-request splitting.">
</picture>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/demo/verify-dark.gif">
  <img src="assets/demo/verify-light.gif" width="100%" alt="Terminal recording: the pre-registration freeze and both timestamps verify, the published files pass their SHA-256 checks, and every number printed in both editions of the paper matches the outputs">
</picture>

## Paper

**The price of isolation: when splitting a service into cells pays off** (Codex Hash Research
Report 2026-13, version 3.0.0).

| Edition | PDF | DOCX |
|---|---|---|
| **English** | [**paper-final-en.pdf**](docs/paper/paper-final-en.pdf) | [docx](docs/paper/paper-final-en.docx) |
| Português (Brasil) | [paper-final.pdf](docs/paper/paper-final.pdf) | [docx](docs/paper/paper-final.docx) |

Same model, same runs and the same numbers in both editions; the Spanish, Italian and Hebrew
READMEs point to the English edition.

## What this contributes

1. **One ruler for both sides of the trade-off.** Engineering guides describe what cells buy
   (a bounded blast radius) and queueing theory prices what they cost (lost pooling); here both
   are measured at the same total capacity, with the same metric, router by router.
2. **Closed forms that decide before the data.** Equations for the tail cost of the static routers (Bernoulli splitting, key affinity, round robin) and for
   the share of clients over their error budget under a poison client (Equations 1 to 9 of the
   paper), used to pick the configurations of the sign test and predict the sign of each from parameters alone; the sign rule
   held in 21 of 21 clear configurations, all at load 0.8 with uniform keys, including an inversion as the budget
   changes.
3. **An exact, validated, pre-registered simulator.** 19 known-answer rows against the closed
   forms, mutants and planted defects that must be caught, a frozen and timestamped analysis
   plan, and every printed number asserted by a test against the outputs.

## At a glance

| Item | Value |
|---|---|
| Service | 120 identical servers split into *N* ∈ {1, 2, 4, 6, 12, 30, 60} cells; Poisson arrivals; exponential and lognormal service |
| Clients | 1,000 keys with Zipf popularity, exponent 0, 0.8 or 1.1 |
| Routers | per-request random (Bernoulli) splitting, the same over live cells (health checking), round robin, key affinity, shuffle sharding with a choice of two, shuffle sharding without health checking |
| Crashes | a cell dies with everything in it, stays down for 20 mean service times and restarts empty; independent crashes or a poison client whose faulty requests crash the cell they land in |
| Metrics | 99th percentile of sojourn time; failed fraction; share of clients whose failed fraction exceeds an error budget *b* ∈ {.001, .01, .05, .1} |
| Grid | 18,900 runs without crashes and 15,120 with crashes; 30 replications per configuration, common random numbers |
| Inference | paired by replication; Bonferroni within each hypothesis family |
| Pre-registration | frozen and timestamped (RFC 3161 and OpenTimestamps) on 2026-12-22 before the first confirmatory run |

## Quick start

```bash
python3.13 -m venv .venv && source .venv/bin/activate
pip install -r requirements.lock
sha256sum -c SHA256SUMS        # macOS: shasum -a 256 -c SHA256SUMS
python run_all.py              # Track 1: a few minutes
```

Expected output (last lines):

```text
== analysis
H1 PASS
H2 PASS
H3 PASS
H4 FAIL
H5 PASS
H6 PASS
H3c PASS | H5d FAIL
re-analysis equals output/results.json (floats to 1e-9 relative)
...
24 vector figures byte-identical

ALL CHECKS PASSED
```

`H4 FAIL` and `H5d FAIL` are results, not errors: two secondary hypotheses that failed and are
reported in the paper. `python run_all.py --full` also re-runs both grids from the registered
seeds (about 20 minutes on 14 cores) and requires the same files. Zero-setup alternative: the
[Colab notebook](https://colab.research.google.com/github/ulissesflores/mit507-yape-architecture-sim/blob/main/colab/replication.ipynb).
What each seal proves and to what precision: [`REPRODUCIBILITY.md`](REPRODUCIBILITY.md).

## Results

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/figures/fig3-cost-en-dark.png">
  <img src="output/figures/fig3-cost-en.png" width="100%" alt="99th percentile of sojourn time against the number of cells, at loads 0.8 and 0.9, with uniform keys. One pool stays at 4.6. At 30 and 60 cells key affinity is at 324.8 and 439.7 at load 0.8, and at 432.6 and 455.2 at load 0.9. Per-request splitting reaches 12.0 and 23.3 at 60 cells, round robin 7.1 and 12.5, and shuffle sharding with a choice of two 5.3 and 5.9.">
</picture>

| Hypothesis | Role | Result |
|---|---|---|
| H1 the simulator reproduces the closed forms | gate | **pass**: 19 rows, 5 mutants, 10 transitions, 5 planted defects |
| H2 round robin has a lower tail than per-request splitting where it queues | secondary | **pass**: 48 of 48 |
| H3 Equation (9) predicts whether diluting or concentrating leaves fewer clients over budget | **primary** | **pass**: 21 of 21 clear configurations out of 192 (in 164 the formula is undefined), with an inversion (+.912 at *b* = .01, −.088 at *b* = .1) |
| H3c Equation (9) is calibrated | secondary | **pass**: 28 of 28, maximum error .007 |
| H4 failed fraction under independent crashes follows Equation (6) | secondary | **fail**: only 32 of 72 cells within the margin (90% required); a precision failure at small *N*, not a bias |
| H5 shuffle sharding with a choice of two beats key affinity | **primary** | **pass**: (a) 24 of 24 with rare poison, 12 to 60 cells and budgets of 5% and 10%, (b) with uniform keys, 91% to 98% of the tail lost to per-request splitting, (c) a stationary queue in at least 96% of the runs where key affinity was unstable and a stable split existed |
| H5d with frequent poison, the choice of two loses to affinity | secondary | **fail**: 7 of 12 configurations went the opposite way |
| H6 health checking turns a poison client into lost capacity (Equation 7) | **primary** | **pass**: 16 of 16 |

**Where the choice of two holds.** 99th percentile of time in the system, in mean service times, at
load 0.8 with exponential service; 95% interval of the mean over 30 runs in parentheses. Percentiles cover served requests only: a request
that would take more than 500 mean service times counts as timed out.

| Key popularity | Cells | One pool | Shuffle sharding, choice of two | Key affinity | Timed out: choice of two / affinity |
|---|---|---|---|---|---|
| uniform | 30 | 4.6 | 4.7 (4.7–4.7) | 324.8 (282.1–367.5) | 0.0% / 2.4% |
| uniform | 60 | 4.6 | 5.3 (5.3–5.3) | 439.7 (430.5–448.9) | 0.0% / 9.0% |
| exponent 0.8 | 30 | 4.6 | 5.0 (4.9–5.1) | 400.8 (362.8–438.7) | 0.0% / 30.2% |
| exponent 0.8 | 60 | 4.6 | 178.0 (109.3–246.7) | 436.4 (424.9–448.0) | 7.9% / 36.3% |
| exponent 1.1 | 30 | 4.6 | 364.1 (308.3–419.9) | 311.3 (237.3–385.3) | 25.6% / 49.9% |
| exponent 1.1 | 60 | 4.6 | 229.2 (162.6–295.8) | 387.0 (347.7–426.3) | 35.9% / 56.6% |

**What a rare poison client reaches.** Share of clients over their error budget, at load 0.8 with
uniform keys.

| Cells | Error budget | Per-request splitting | Shuffle sharding, choice of two | Key affinity |
|---|---|---|---|---|
| 12 | 1% | 100.0% | 2.9% | 8.8% |
| 12 | 10% | 0.0% | 0.5% | 8.8% |
| 60 | 1% | 40.4% | 0.7% | 17.0% |
| 60 | 10% | 0.0% | 0.0% | 16.7% |

With one pool, every client is over either budget. At 12 cells, per-request splitting leaves
everyone over the strict budget and no one over the loose one: that is the inversion of H3. Key affinity reaches about
1/*N* of the clients at 12 cells and far more at 60.
With a budget of 0.1%, the order reverses at 12 cells: 31.4% of the clients over it with the choice of two, 8.8% with key affinity.

Full verdicts: [`output/results.json`](output/results.json); figures (SVG, PDF, PNG, English and
Portuguese): [`output/figures/`](output/figures/).

## What is and isn't claimed

**Claimed.** In this model, at equal capacity and with one metric, the router decides whether
cells buy isolation and what they cost in tail; Equation (9) predicts the sign of "concentrate or
dilute" from parameters alone where it is defined; shuffle sharding with a choice of two stayed
close to one pool in tail with uniform keys; with rare poison, at loads 0.8 and 0.9, key
exponent 0 or 0.8, 12 to 60 cells and error budgets of 5% and 10%, it left fewer clients over budget than key affinity; sending only to live cells turns a frequent poison client into lost capacity, at the
utilization Equation (7) predicts.

**Not claimed.** This is a model, not telemetry: no retries, retry storms or metastable states,
crashes kill work in progress and cells restart empty. Only 120 servers, a 20-unit outage and two
crash classes were run. The confirmation of H3 holds at load 0.8 with uniform keys: in 164 of 192
configurations the affinity formula was undefined because the poisoned cell is unstable in some
replication. Tail numbers are in units of mean service time, not milliseconds of a real system.

**Frozen.** The pre-registration, the code it hashes, the locked environment, the validation
records and the confirmatory runs. A change to the analysis is a new version with a new
pre-registration.

## Integrity

```bash
python scripts/freeze_prereg.py --check-stamped   # frozen code and record; RFC 3161 and OpenTimestamps proofs
sha256sum -c SHA256SUMS                           # runs, analysis, post hoc table, printed numbers
```

The timestamped file is `data/preregistration.sha256`: it holds the SHA-256 of
`data/PREREGISTRATION.md` (`0fd84c3f…6ccb98`, the value printed in the paper) and of
`data/prereg-code.sha256`, the list of frozen code and records. FreeTSA stamped it on 2026-12-22
at 05:58:15 UTC (RFC 3161) and OpenTimestamps anchors it in Bitcoin. CI repeats Track 1 on every
push.

## Layout

```text
README*.md            this file in 5 languages
docs/paper/           the paper in PDF and DOCX, English and Portuguese
docs/adr/             architecture decision records
docs/community/       code of conduct in the other four languages
isolation/            simulator, closed forms, known-answer validation (frozen)
scripts/              grids, analysis, freeze check, figures, schematic, printed numbers
posthoc/              coverage table of H3, made after the data and labelled as such
data/                 pre-registration, frozen hashes, RFC 3161 and OpenTimestamps proofs
output/runs/          the two confirmatory grids and their manifests
output/               results.json, validation records, figures
runs/confirmatory/    run manifest with the exact environment
paper_numbers.json    every printed number, its source file and both printed forms
tests/                validation, planted defects, printed numbers
run_all.py            single entry point (Track 1; --full for Track 2)
colab/                zero-setup replication notebook
assets/               banner, finding cards, terminal recording, README copies of Figure 3
legacy/               version 2.0.0, unchanged
LICENSES/             full licence texts
```

## Author

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/brand/lab-lockup-dark.png">
  <img src="assets/brand/lab-lockup-light.png" width="300" alt="Codex Hash Research Laboratory">
</picture>

**Carlos Ulisses Flores** — CTO and chief researcher, Codex Hash Research Laboratory.

[![ORCID](https://img.shields.io/badge/ORCID-0000--0002--6034--7765-a6ce39.svg)](https://orcid.org/0000-0002-6034-7765)
[![Website](https://img.shields.io/badge/web-ulissesflores.com-blue.svg)](https://ulissesflores.com)
[![Lattes](https://img.shields.io/badge/Lattes-6905246706890561-green.svg)](https://lattes.cnpq.br/6905246706890561)

[Project page](https://ulissesflores.com/en/repositorios/mit507-yape-architecture-sim) · [ulissesflores.com](https://ulissesflores.com)

## Citation

Cite the article by its own DOI,
[`10.5281/zenodo.25533200`](https://doi.org/10.5281/zenodo.25533200) (English edition; the
Portuguese edition is [`10.5281/zenodo.25533204`](https://doi.org/10.5281/zenodo.25533204)), and the
replication package by the concept DOI
[`10.5281/zenodo.18641335`](https://doi.org/10.5281/zenodo.18641335): it covers all versions of the
package and always resolves to the latest release. Each release also has its own version DOI, listed
on the Zenodo record.

```bibtex
@techreport{flores2026isolation,
  author      = {Flores, Carlos Ulisses},
  title       = {The price of isolation: when splitting a service into cells pays off},
  institution = {Codex Hash Research Laboratory},
  number      = {Codex Hash Research Report 2026-13},
  year        = {2026},
  doi         = {10.5281/zenodo.25533200},
}

@software{flores2026isolationpackage,
  author    = {Flores, Carlos Ulisses},
  title     = {The price of isolation: when splitting a service into cells pays off — replication package},
  version   = {3.0.0},
  publisher = {Zenodo},
  year      = {2026},
  doi       = {10.5281/zenodo.18641335},
  url       = {https://github.com/ulissesflores/mit507-yape-architecture-sim},
}
```

Machine-readable metadata: [`CITATION.cff`](CITATION.cff) · [`codemeta.json`](codemeta.json) ·
[`.zenodo.json`](.zenodo.json).

## License

- **Code** (`isolation/`, `scripts/`, `posthoc/`, `tests/`, `run_all.py`, `legacy/`): [Apache-2.0](LICENSE)
- **Content** (paper, figures, documentation, artwork): [CC BY 4.0](LICENSES/CC-BY-4.0.txt)
- **Laboratory mark** (`assets/brand/lab-lockup-*.png`): not licensed for reuse; see [`NOTICE`](NOTICE)

Per-file licensing follows [REUSE](https://reuse.software/) ([`REUSE.toml`](REUSE.toml)).

## Anchor references

Exact entries from the paper's reference list (APA 7).

- Amazon Web Services. (2023). *Reducing the scope of impact with cell-based architecture* [White paper]. https://docs.aws.amazon.com/wellarchitected/latest/reducing-scope-of-impact-with-cell-based-architecture/reducing-scope-of-impact-with-cell-based-architecture.html
- Halfin, S., & Whitt, W. (1981). Heavy-traffic limits for queues with many exponential servers. *Operations Research, 29*(3), 567–588. https://doi.org/10.1287/opre.29.3.567
- MacCárthaigh, C. (2019). *Workload isolation using shuffle-sharding*. Amazon Builders' Library. https://aws.amazon.com/builders-library/workload-isolation-using-shuffle-sharding/
- Mitzenmacher, M. (2001). The power of two choices in randomized load balancing. *IEEE Transactions on Parallel and Distributed Systems, 12*(10), 1094–1104. https://doi.org/10.1109/71.963420
- Tsitsiklis, J. N., & Xu, K. (2012). On the power of (even a little) resource pooling. *Stochastic Systems, 2*(1), 1–66. https://doi.org/10.1287/11-SSY033

## Provenance and correction

The `mit507` in the repository name is a course code of American Global Tech University, not a link to
the Massachusetts Institute of Technology. Versions 1.0.0 and 2.0.0 (February 2026) were coursework and
compared unequal metrics and capacities; version 3.0.0 replaces them. The old code stays in
[`legacy/`](legacy/) ([DOI](https://doi.org/10.5281/zenodo.18645894)); none of its numbers is reused.

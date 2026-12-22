# Reproducibility

The commands are in [`README.md`](README.md) (*Quick start*). This file states what each
seal proves, what is reproducible and to what precision, and what cannot change inside this
package.

## Two seals, and why they are not the same guarantee

| Seal | What it covers | What it proves |
|---|---|---|
| **Pre-registration** | `data/PREREGISTRATION.md`, the SHA-256 of every code file that runs the study, the locked environment (`requirements.lock`) and the validation records (`output/kat.json`, `output/semantic_mutants.json`, `output/design_census.json`), all listed in `data/prereg-code.sha256` and hashed into `data/preregistration.sha256` | **Priority.** That hash was timestamped before the first confirmatory run, by a time-stamp authority under RFC 3161 (FreeTSA, 2026-12-22 05:58:15 UTC, `data/timestamps/*.tsr`) and by OpenTimestamps on Bitcoin (`data/timestamps/*.ots`). The hypotheses, decision rules, grid and code could not have been rewritten after the results were seen. |
| **Results** | the two grids (`output/runs/`, 34,020 runs), the analysis (`output/results.json`), the post hoc coverage table and every printed number (`paper_numbers.json`), listed in `SHA256SUMS` | **Integrity and derivation.** `sha256sum -c SHA256SUMS` proves the files are the published ones; `run_all.py` proves they follow from the frozen code and the registered seeds. |

The grid script refuses to write the canonical runs, and the analysis refuses to report, if the
code differs from the frozen record or either timestamp fails to verify
(`scripts/freeze_prereg.py --check-stamped`).

## Track 1: verify the published artefact (a few minutes)

```bash
sha256sum -c SHA256SUMS          # macOS: shasum -a 256 -c SHA256SUMS
python run_all.py
```

`run_all.py` checks the freeze and both timestamps, the hashes above, runs the test suite with
no test skipped (closed-form validation, planted defects, and every number of both editions
of the paper against the outputs), re-runs the analysis from the published runs and requires
the same `results.json` verdict by verdict and number by number, and redraws every figure,
requiring the vector files (SVG and PDF) to be byte-identical. PNG files are raster output of
the local font stack and are not compared.

Every analysis also re-runs two workloads per grid, chosen by the hash of the runs file, and
requires identical rows, so a doctored row with a recomputed manifest hash is refused.

## Track 2: re-run the confirmatory grids (about 20 minutes on 14 cores)

```bash
python run_all.py --full
```

Both grids are run again from the registered seed base into `output/replicated/runs/`; their
files must hash to the published manifests, and the analysis is then repeated on them.

## Precision

The simulator is an exact event recursion on random numbers drawn from seeds derived from a
registered base (NumPy `default_rng`), with no wall-clock input. On the same platform and
locked environment the outputs are bit-identical. Across platforms, the analysis compares
results with exact equality; if a different CPU or library build ever moves a last decimal,
`run_all.py` fails loudly rather than tolerating it, and the verdicts in `results.json` remain
the reference.

## What cannot change inside this package

- The pre-registration, the frozen code and the validation records. A change to the analysis
  is a new version with a new pre-registration, new hashes and new timestamps; an amendment
  goes below "Amendments" in `data/PREREGISTRATION.md`, never above it.
- The confirmatory runs and their manifests.

Replication writes only to `output/replicated/` (ignored by git); no replication step writes to
a sealed path.

## The earlier version

Version 2.0.0 of this repository (DOI 10.5281/zenodo.18645894) compared a monolith's time to
database completion with the cells' time to acknowledgement, gave the monolith 50 slots against
100 for the cells, and used one seed. It is kept unchanged in `legacy/` and in the git history;
this version replaces it and does not reuse its numbers.

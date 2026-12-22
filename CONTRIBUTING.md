# Contributing

This repository is the replication package of a study. Issues are welcome: a number that does not match, a reading
the data do not support, a script that fails on your machine. Give the file or the paper section, what you expected
and the command you ran. Report vulnerabilities privately, as described in [`SECURITY.md`](SECURITY.md).

## Run the checks

Python 3.13 and the `openssl` command line tool are required.

```bash
pip install -r requirements.txt   # exact versions: requirements.lock
python run_all.py                 # Track 1, about 6 minutes
python run_all.py --full          # re-runs both grids, about 20 minutes on 14 cores
python -m pytest -q               # the tests alone
```

## Frozen files

The following files are fixed by hashes (pre-registration or `SHA256SUMS`) and are not edited, not even reformatted:
`isolation/`, `scripts/run_grid.py`, `scripts/analyze.py`, `scripts/freeze_prereg.py`,
`scripts/mutate_semantics.py`, `scripts/design_census.py`, `tests/test_kat.py`, `tests/test_semantics.py`,
`requirements.lock`, `data/` and `output/`.

A change of analysis is a new version with a new pre-registration, never an edit of the frozen one.

## Pull requests

New functionality (a script, a check, a figure) comes with a test in `tests/`, added in the same pull request;
the CI runs `python run_all.py`, which runs the tests, on every pull request.

Other changes (documentation, additional tests, infrastructure) are welcome. Keep `python run_all.py`,
`ruff format --check .`, `ruff check .`, `interrogate -f 100 .` and `reuse lint` passing.

Contributions are licensed under the terms in [`NOTICE`](NOTICE): Apache-2.0 for code, CC-BY-4.0 for text and
figures.

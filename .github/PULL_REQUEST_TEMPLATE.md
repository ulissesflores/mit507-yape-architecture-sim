## What changes, and why

<!-- Two or three lines. Link the issue if there is one. -->

## Checks

- [ ] `python run_all.py` ends with `ALL CHECKS PASSED`
- [ ] `ruff format --check .`
- [ ] `ruff check .` and `reuse lint`
- [ ] I did not edit a file frozen by the pre-registration (listed in `data/prereg-code.sha256`, plus `data/` and `requirements.lock`), or this is a new version with an amendment
- [ ] A number, a claim or a behaviour changed: the test that locks it changed too
- [ ] New functionality has a test in `tests/`, added in this pull request
- [ ] No secret, token, personal path or e-mail address in the diff

By contributing you agree that your contribution is licensed under the terms in `NOTICE`.

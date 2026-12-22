# 3. Printed numbers are tested against the published DOCX

- Status: accepted
- Date: 2026-12-22

## Context

Every number the paper prints must come from an output file, and a number edited in the text without its output
must fail a test. The Markdown sources of the paper are working files and are not distributed.

## Decision

`paper_numbers.json` records each computed number with its English and Portuguese renderings, derived by
`scripts/paper_numbers.py` from the outputs. `tests/test_paper_numbers.py` reads the visible text of
`docs/paper/paper-final.docx` and `docs/paper/paper-final-en.docx` and requires each rendering as a standalone
number. The figures of the README are checked the same way (`tests/test_brand_numbers.py`).

## Consequences

The test runs on the object readers receive. A planted change of one number in either DOCX fails the test for
that edition. The PDF is produced from the same DOCX.

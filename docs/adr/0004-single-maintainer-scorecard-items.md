# 4. Scorecard items that a single-maintainer repository cannot meet

- Status: accepted
- Date: 2026-12-22

## Context

OpenSSF Scorecard rewards practices that need more than one person or more time than this repository has.

## Decision

Everything that one maintainer can do is in place: actions pinned by full SHA, `pip install --require-hashes`,
read-only token permissions, CodeQL, Dependabot, a security policy with a private reporting link, REUSE
compliance, and a protected default branch that accepts changes only through pull requests that pass CI.

## Consequences

Code-Review and Contributors stay low because there is one maintainer and no second reviewer; Maintained stays
low while the repository's activity is recent; Fuzzing does not detect property tests in Python;
Vulnerabilities reports the locked `pillow` advisory described in ADR 2. These are stated, not worked around.

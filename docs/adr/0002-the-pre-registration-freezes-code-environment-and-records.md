# 2. The pre-registration freezes code, environment and validation records

- Status: accepted
- Date: 2026-12-22

## Context

The primary hypotheses compare routers on configurations chosen and signed from closed forms. If the analysis
could change after the data, the confirmation would mean nothing.

## Decision

Before the first confirmatory run, `scripts/freeze_prereg.py` hashed `data/PREREGISTRATION.md`, every file that
runs the study, `requirements.lock` and the validation records into `data/preregistration.sha256`, which was
timestamped by RFC 3161 (FreeTSA) and OpenTimestamps. The grid refuses to write canonical runs, and the analysis
refuses to report, if any frozen file differs or a timestamp fails to verify. Amendments go only below
"Amendments", with a new hash and new timestamps.

## Consequences

- Frozen files are never reformatted or edited, even for lint; formatting was applied before the freeze.
- The locked environment cannot take a dependency update inside this version. `pillow==13.0.0` has an advisory
  published the day of the freeze, with no fixed release; `SECURITY.md` states why it does not reach this code.
  Dependency updates go to the next version, with a new pre-registration.
- Descriptive work done after the data (`posthoc/`) is labelled as such and never feeds a verdict.

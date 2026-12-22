# Security policy

This repository is a replication package: simulation code, run records, a paper and tests. It runs no service and
holds no credentials.

## What to report

- **Integrity.** A distributed file that does not match its published hash (`SHA256SUMS`, the pre-registration
  hashes or the timestamps), or a check in `run_all.py` that passes when it should fail.
- **Code.** A script that writes outside the repository, runs code from the data it reads, or leaks a secret.
- **Data.** Anything in the distributed files that exposes a person or private working material.

## How to report a vulnerability

Open a private report at
<https://github.com/ulissesflores/mit507-yape-architecture-sim/security/advisories/new>. Do not open a public issue
for a vulnerability. Say which file and line, what it exposes or breaks, and how you found it.

## Disclosure

A report is acknowledged within 14 days. A confirmed vulnerability is fixed in a new version, and coordinated
disclosure happens within 90 days of the report. Only the latest version is corrected.

## Signatures

The signature holds from version 3.0.0 on: the maintainer's commits and the release tag are signed with an SSH key,
and merges made on GitHub carry GitHub's own signature. Commits up to version 2.0.0 are not signed and stay as they
were, because the history is not rewritten. Each release also attaches `SHA256SUMS.txt` and its signature, with the
command to verify both in the release notes.

## Known advisory in the locked environment

`requirements.lock` is part of the frozen pre-registration and cannot change inside this version. It pins
`pillow==13.0.0`, affected by GHSA-rr9w-vmjp-9cg9 (CVE-2026-137940, published 2026-12-22: integer division
and modulo in `ImageMath` can trigger a hardware exception). No fixed release existed on that date. Pillow is
used here only to write the PNG copies of the figures (through matplotlib) and to derive the dark logo from
the light one (`assets/brand/make_brand.py`); no code calls `ImageMath` or opens an image from outside the
repository. A new version moves to a fixed release.

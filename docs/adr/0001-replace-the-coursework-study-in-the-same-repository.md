# 1. Replace the coursework study in the same repository, keeping its history

- Status: accepted
- Date: 2026-12-22

## Context

Versions 1.0.0 and 2.0.0 of this repository (DOI 10.5281/zenodo.18645894 for 2.0.0) compared a monolith with a
cell-based design using different metrics (database completion against acknowledgement), different capacities
(50 against 100 slots), a penalty applied to one arm only and a single seed. Its conclusion did not follow from
its numbers. The DOI of 2.0.0 is permanent and the coursework PDF is in the git history.

## Decision

Version 3.0.0 replaces the study in this repository instead of starting a new one. The earlier code moves,
unchanged, to `legacy/`; the coursework PDF leaves the working tree; nothing is removed from the history. The
README and the release notes state in a few sentences what was wrong and what changed. The new version is
deposited under the same Zenodo concept DOI (10.5281/zenodo.18641335), so the record of the old version and its
correction stay side by side.

## Alternatives

- A new repository: leaves the old DOI and repository without the correction next to them.
- Rewriting the history or making the repository private: hides what was published and cannot reach copies
  already archived.

## Consequences

Anyone who cites or opens the old version finds the correction in the same place. The repository name keeps the
original course code; it is not renamed, so existing links keep working.

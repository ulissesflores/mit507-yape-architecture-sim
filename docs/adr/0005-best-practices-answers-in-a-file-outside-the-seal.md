# 5. The Best Practices answers live in a file in the repository, outside the seal

- Status: accepted
- Date: 2026-12-22

## Context

The OpenSSF Best Practices service (https://www.bestpractices.dev) reads a `.bestpractices.json` file at the root of a
repository and proposes its answers from it. Keeping the answers in the repository puts each justification under review
like any other change and lets a reader compare it with the code it cites. The project page is 18550.

## Decision

1. `.bestpractices.json` is added at the root. It records only criteria that are true on `main` (Met or N/A); criteria
   that are unmet or not measured are left out, so the file does not go stale when something changes.
2. The five READMEs show the project badge, which reads the real state of the project.
3. The seal (`SHA256SUMS`, the pre-registration hashes and the run manifests) lists specific files and not the root metadata, the READMEs or CONTRIBUTING, so neither the file nor the badge changes it.

## Alternatives considered

- Put the file inside the seal: rejected, it is packaging, and a reseal would buy nothing.
- Fill the form by hand on the site only: rejected, nothing would let a reader compare an answer with the code.

## Consequences

- A change to an answer is a pull request that passes the CI.

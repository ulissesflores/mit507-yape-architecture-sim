# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Carlos Ulisses Flores (Codex Hash Ltda.)
"""Freeze the pre-registration: hash the plan and every file of code it depends on.

Writes ``data/prereg-code.sha256`` (one ``sha256sum`` line per frozen file: code, the
locked environment and the validation records) and ``data/preregistration.sha256``
(hashes of ``data/PREREGISTRATION.md`` and of that list). The latter is the file
timestamped with OpenTimestamps and RFC 3161 (``data/timestamps/``).

``--check`` recomputes both and exits 1 on any mismatch. ``--check-stamped`` also
requires the two timestamps: the RFC 3161 response must verify (``openssl ts -verify``)
against the exact bytes of ``data/preregistration.sha256`` and the TSA certificates, and
the OpenTimestamps proof must commit to the SHA-256 of the same bytes. The confirmatory
grid refuses to start without ``--check-stamped``.

Run: ``python scripts/freeze_prereg.py [--check | --check-stamped]``.

Author: Carlos Ulisses Flores (ORCID 0000-0002-6034-7765).
Repository: https://github.com/ulissesflores/mit507-yape-architecture-sim
"""

import hashlib
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CODE = [
    "isolation/__init__.py",
    "isolation/sim.py",
    "isolation/experiment.py",
    "isolation/closed_form.py",
    "isolation/kat.py",
    "scripts/run_grid.py",
    "scripts/analyze.py",
    "scripts/freeze_prereg.py",
    "scripts/mutate_semantics.py",
    "scripts/design_census.py",
    "tests/test_kat.py",
    "tests/test_semantics.py",
    "requirements.lock",
    "output/kat.json",
    "output/semantic_mutants.json",
    "output/design_census.json",
]
TS = ROOT / "data" / "timestamps"
TSA_SHA256 = {  # FreeTSA certificates, pinned (same bytes as an independent earlier download)
    "freetsa-cacert.pem": "2151b61137ffa86bf664691ba67e7da0b19f98c758e3d228d5d8ebf27e044438",
    "freetsa-tsa.crt": "8bfb0305bb64e2571ca507552ef3245cb1c2fee8728e0ff8689225081ea13467",
}
OTS_PENDING = bytes.fromhex("83dfe30d2ef90c8e")  # calendar attestation, upgraded later
OTS_BITCOIN = bytes.fromhex("0588960d73d71901")  # Bitcoin block-header attestation
OTS_MAGIC = b"\x00OpenTimestamps\x00\x00Proof\x00\xbf\x89\xe2\xe8\x84\xe8\x92\x94"


def sha256(path):
    """SHA-256 of a file's bytes.

    Parameters
    ----------
    path : pathlib.Path
        File.

    Returns
    -------
    str
        Hex digest.
    """
    return hashlib.sha256(path.read_bytes()).hexdigest()


def render():
    """Text of the two hash files.

    Returns
    -------
    tuple of str
        Contents of ``prereg-code.sha256`` and ``preregistration.sha256``.
    """
    code = "".join(f"{sha256(ROOT / f)}  {f}\n" for f in CODE)
    code_hash = hashlib.sha256(code.encode()).hexdigest()
    plan = (
        f"{sha256(ROOT / 'data/PREREGISTRATION.md')}  data/PREREGISTRATION.md\n"
        f"{code_hash}  data/prereg-code.sha256\n"
    )
    return code, plan


def stamps_ok():
    """Verify both timestamps of ``data/preregistration.sha256``.

    Returns
    -------
    bool
        True when the TSA certificates are the pinned ones, the RFC 3161 response verifies
        against them, and the OpenTimestamps proof commits to the file's SHA-256 and carries
        at least one attestation (calendar or Bitcoin). The Bitcoin anchor itself is checked
        with ``ots verify`` once the proof is upgraded (hours after stamping).
    """
    target = ROOT / "data" / "preregistration.sha256"
    tsr, ots = TS / "preregistration.sha256.tsr", TS / "preregistration.sha256.ots"
    if not (tsr.exists() and ots.exists()):
        print("timestamps: missing")
        return False
    pinned = all(sha256(TS / "tsa" / f) == h for f, h in TSA_SHA256.items())
    res = subprocess.run(
        [
            "openssl",
            "ts",
            "-verify",
            "-data",
            str(target),
            "-in",
            str(tsr),
            "-CAfile",
            str(TS / "tsa" / "freetsa-cacert.pem"),
            "-untrusted",
            str(TS / "tsa" / "freetsa-tsa.crt"),
        ],
        capture_output=True,
        text=True,
    )
    rfc = pinned and res.returncode == 0 and "Verification: OK" in res.stdout
    raw = ots.read_bytes()
    head = len(OTS_MAGIC)
    # magic, version 1, hash op 0x08 (SHA-256), then the 32-byte digest of the stamped file
    ots_ok = (
        raw[:head] == OTS_MAGIC
        and raw[head] == 1
        and raw[head + 1] == 0x08
        and raw[head + 2 : head + 34] == hashlib.sha256(target.read_bytes()).digest()
        and (OTS_PENDING in raw[head + 34 :] or OTS_BITCOIN in raw[head + 34 :])
    )
    print(
        f"timestamps: RFC 3161 {'OK' if rfc else 'FAIL'}, OpenTimestamps "
        f"{'OK' if ots_ok else 'FAIL'}"
    )
    return rfc and ots_ok


def main(argv=None):
    """Write or check the freeze files.

    Parameters
    ----------
    argv : list of str, optional
        ``["--check"]`` to verify instead of writing; ``["--check-stamped"]`` to verify
        the freeze and both timestamps.

    Returns
    -------
    int
        0 when written or verified, 1 on mismatch.
    """
    code, plan = render()
    a, b = ROOT / "data/prereg-code.sha256", ROOT / "data/preregistration.sha256"
    if argv and argv[0] in ("--check", "--check-stamped"):
        ok = a.exists() and b.exists() and a.read_text() == code and b.read_text() == plan
        print("pre-registration freeze:", "OK" if ok else "MISMATCH")
        if ok and argv[0] == "--check-stamped":
            ok = stamps_ok()
        return 0 if ok else 1
    a.write_text(code)
    b.write_text(plan)
    print(plan, end="")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))

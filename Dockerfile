# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Carlos Ulisses Flores (Codex Hash Ltda.)
# Base image pinned by digest (multi-arch index of python:3.13-slim, read from the registry on 2026-12-22).
FROM python:3.13-slim@sha256:608ead88b4be5e5f73e861b3fc7cc07076c9565a907051140a252e4d7be36534
WORKDIR /work
# ci.txt is requirements.lock with the file hashes added.
COPY .github/requirements/ci.txt .
RUN pip install --no-cache-dir --require-hashes -r ci.txt
COPY . .
CMD ["python", "run_all.py"]

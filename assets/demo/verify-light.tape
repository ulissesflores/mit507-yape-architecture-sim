# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Carlos Ulisses Flores (Codex Hash Ltda.)
# Checks the frozen pre-registration and its two timestamps, the published hashes and every printed number.
# Recorded with charmbracelet/vhs from the repository root: vhs assets/demo/verify-light.tape
Output assets/demo/verify-light.gif
Set Shell "bash"
Set FontSize 16
Set Width 1300
Set Height 420
Set Padding 24
Set Theme "Builtin Light"
Set TypingSpeed 35ms
Env PS1 "$ "
Env PYTHONDONTWRITEBYTECODE "1"
Hide
Type "clear" Enter
Show
Type "# The analysis plan was frozen and timestamped before the first confirmatory run" Enter
Sleep 600ms
Type "python scripts/freeze_prereg.py --check-stamped" Enter
Sleep 4s
Type `sha256sum --quiet -c SHA256SUMS && echo "SHA256SUMS: $(grep -c . SHA256SUMS) files OK"` Enter
Sleep 3s
Type "python -m pytest -q tests/test_paper_numbers.py tests/test_brand_numbers.py" Enter
Sleep 6s

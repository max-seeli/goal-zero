# Contributing to Goal-Zero

Install the environment as described in [README.md](README.md). Run commands
from the repository root using `uv`.

## Pull requests

1. Create a branch from `main` and keep changes focused.
2. Add representative tests for substantive logic or scientific invariants.
3. Update documentation when behavior, configuration, or APIs change.
4. Run `uv run pytest -q` and `make check-style`. Use `make fix-style` to apply
   formatting fixes.

Use concise, direct research code. Type hints document interfaces; there is no
mandatory static type check. Let unexpected errors propagate rather than adding
silent recovery or speculative compatibility code.

## Contribution licensing

By submitting a contribution, you agree to license your original contributions
under [CC BY-NC 4.0](LICENSE), unless a different license is explicitly agreed
and documented. Submitting a contribution does not transfer copyright. Submit only work
you have the right to contribute, including any required employer or
institutional authorization.

Preserve existing copyright and license notices. When adapting third-party
code, include its required notices and update
[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) with its source, revision,
affected files, and modifications. Third-party material retains its applicable
license; contributing it does not replace those terms.

This project does not require the Facebook Contributor License Agreement.

## Issues

Use repository issues for bugs and feature requests. Include a minimal
reproduction, configuration, relevant logs, and environment details for bugs.

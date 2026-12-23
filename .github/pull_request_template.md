## Summary

<!-- Briefly describe what changed and why. Link the relevant issue if applicable. -->

## Checklist

- [ ] Tests and checks pass (`uv run pytest tests/ -v`, `uv run ruff check`, `python scripts/mypy_gate.py`, `python scripts/gen_reference.py --check` and `python scripts/changelog.py check`)
- [ ] Changelog fragment added under `changelog.d/`
- [ ] No real infrastructure identifiers (no tailnet/LAN addresses, private hostnames, chat IDs, tokens, device IDs, or private local paths in code, docs, commits, or PR text)
- [ ] Touches a two-review area: pairing, credentials, approvals, pause/resume, links, networking, or privacy settings (what may be sent to hosted models)? List affected areas/files below, or write `None`:
  - Affected areas: `None`

# Contributing to Prometheus

Thanks for your interest in contributing! Here's how to get started.

## Setup

```bash
git clone https://github.com/OAraLabs/Prometheus.git
cd Prometheus
pip install -e ".[dev]"
git config core.hooksPath .githooks   # enable pre-commit secret scanning
uv run pytest tests/ -v               # make sure everything passes
```

> **Note:** Git does not auto-enable hooks from cloned repos (security policy).
> The `git config core.hooksPath .githooks` step activates the pre-commit hook
> that blocks accidental commits of secrets, private IPs, and infrastructure data.

Beyond pattern checks, the pre-commit hook scans every **staged blob** for
provider API keys (OpenAI/Anthropic/Google/xAI-style prefixes and friends) and
for this project's own 64-character opaque tokens — the kind a generic scanner
misses because they have no recognizable prefix. Enable it once per clone with
`git config core.hooksPath .githooks`; it is the only line of defense on this
repo, so do not skip it.

## Running Tests

```bash
# All tests
uv run pytest tests/ -v

# Specific module
uv run pytest tests/test_adapter.py -v

# With coverage
uv run pytest tests/ --cov=prometheus
```

All tests must pass before submitting a PR.

### Web / WebSocket tests need the web stack — `uv` has it since 0.9.2

`fastapi`, `uvicorn` and `websockets` are **base dependencies** since 0.9.2, so
a plain `uv run pytest` runs the `tests/test_api_*.py` web suite, the WebSocket
auth tests and the endpoint half of `tests/test_boot_sha_staleness.py`. Until
then they were the `web` extra, the `uv` environment had none of them, and
those tests were skipped there. They still call `pytest.importorskip(...)`, so
in an environment that lacks the web stack they skip rather than abort the run
— check the skip count before trusting a green result:

```bash
# should report no skips for these on a synced uv environment
uv run pytest tests/test_api_cron.py tests/test_boot_sha_staleness.py -v
```

> **This is enforced, because for eleven modules it was not true.** Until
> 2026-09-10 those files imported `fastapi` at module scope with no
> `importorskip`, so they did not skip — they raised `ModuleNotFoundError`
> during **collection**, and pytest aborts the entire run on a collection
> error. `uv run pytest tests/` therefore executed **zero tests** and exited 2,
> while this section described it as skipping cleanly. Measured on `main` at
> `7a48060`: `66 skipped, 11 errors`, `Interrupted: 11 errors during
> collection` — no test ran at all.
>
> The `importorskip` calls were added so the code matches the design this
> section describes, and
> `tests/test_suite_collects_without_the_web_extra.py` now fails if a test
> module imports `fastapi` (or anything under `prometheus.web`) without one.
>
> Note what that means for coverage: a suite that "passes" with these skipped
> has not exercised any of this. The paragraph below is the important half.

So a run that skipped them has not exercised a change under `web/` (FastAPI
routes) or `gateway/` WS auth — make sure the web stack is installed first.

## Code Style

- Python 3.11+ with type hints
- Pydantic for data validation where appropriate
- Every file extracted from a donor project must include a provenance header:

```python
# Source: OpenHarness (HKUDS/OpenHarness)
# Original: src/openharness/tools/base.py
# License: MIT
# Modified: renamed imports from openharness → prometheus
```

- New code doesn't need provenance headers, just standard docstrings

## Project Structure

- `src/prometheus/` — all production code
- `tests/` — all test files (mirror the source structure)
- `config/` — configuration files
- `scripts/` — daemon, health check, systemd service
- `benchmarks/` — benchmark test suite

## What to Work On

Check the GitHub issues. Good first contributions:

- Adding a new gateway adapter (follow the pattern in `gateway/telegram.py`)
- Adding a new builtin tool (follow the pattern in `tools/builtin/`)
- Improving test coverage (especially integration tests)
- Documentation improvements

## Pull Request Process

1. Fork the repo
2. Create a feature branch (`git checkout -b feature/my-feature`)
3. Make your changes
4. Add a changelog fragment: a new file `changelog.d/<PR number>.md` (see below)
5. Run tests (`uv run pytest tests/ -v`)
6. Commit with a clear message
7. Push and open a PR

### Changelog: one fragment per pull request

Don't edit `CHANGELOG.md`. Add a file to `changelog.d/` instead, so two open pull
requests never edit the same lines and never conflict over the changelog.

- Name it after the pull request: `changelog.d/1002.md`. Before the PR has a number,
  use a short slug (`tensorfold-provider.md`); renaming it later is not needed.
- Write one or more entries in the changelog's style. Each starts with `- `; a longer
  entry continues on lines indented by two spaces. No headings.
- `python scripts/changelog.py check` validates it; the test suite runs the same check
  and fails if an entry is added under `## Unreleased` in `CHANGELOG.md`.
- At release, the release pull request runs `python scripts/changelog.py release <version>`,
  which writes the version's section from the fragments and deletes them.

Details: [changelog.d/README.md](changelog.d/README.md).

## How changes are reviewed and merged

- **Checks:** Automated CI checks, the full test suite (`uv run pytest tests/ -v`, including the web/WebSocket suite), `uv run ruff check`, `python scripts/mypy_gate.py`, `python scripts/gen_reference.py --check` and `python scripts/changelog.py check` must pass before merge.
- **Independent review:** Every pull request requires at least one independent review from a reviewer who did not author the change. Changes touching security-sensitive areas — **pairing, credentials, approvals, pause/resume, links, networking, or privacy settings (what may be sent to hosted models)** — require **two independent reviews**.
- **Merging:** Approved pull requests are **squash-merged** into `main` on the maintainer's go. Direct pushes to `main` are not used.
- **Security reports:** Report vulnerabilities privately through [SECURITY.md](SECURITY.md) only — never in a public issue or pull request.
- **AI assistance:** AI coding assistants are used in this repository. Contributors, whether human or AI-assisted, remain responsible for understanding, testing, and verifying every change they submit.

## No real infrastructure identifiers in persisted content

This repo is **public**. Never put real tailnet/LAN host addresses, chat ids,
tokens, device ids or account ids into a PR body, a PR comment, a commit
message, docs, or an agent/scheduled-task prompt. Name hosts (`OAra-mini`) and
namespaces (`telegram:<operator-chat-id>`) instead, and resolve addresses at
runtime.

The pre-commit secret hook scans **tracked files only**, so it cannot catch any
of those surfaces — and GitHub keeps PR-body edit history, so a later redaction
limits future exposure without erasing it. Range constants that are part of the
logic (the CGNAT block `100.64.0.0/10`) are exempt. Full rule: `PROMETHEUS.md`
-> "No real infrastructure identifiers in persisted content".

## Architecture Decisions

If your contribution changes the architecture (new subsystem, new provider, new gateway), open an issue first to discuss. The guide pages under `docs/guide/` (especially the [feature reference](docs/guide/features.md)) are the reference for the current design.

## License

By contributing, you agree that your contributions will be licensed under the MIT License.

#!/usr/bin/env python3
"""Dogfood Audit Harness runner — Prometheus + Beacon end-to-end automated audit.

Usage::

    # Full Prometheus + Beacon run (local macOS):
    uv run python scripts/dogfood/run_dogfood.py \
        --root ~/projects/.scratch/dogfood \
        --beacon-dir ~/projects/.scratch/dogfood/beacon-app

    # Deterministic headless run (Linux / macOS CI, Scenarios 1–8):
    uv run python scripts/dogfood/run_dogfood.py \
        --root /tmp/dogfood-ci --skip-beacon
"""

from __future__ import annotations

import argparse
import datetime as _dt
import os
import platform
import re
import secrets
import shutil
import subprocess
import sys
import traceback
from pathlib import Path

_SCRIPT_DIR = Path(__file__).resolve().parent
_REPO_ROOT = _SCRIPT_DIR.parent.parent
if str(_SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPT_DIR))

from isolation import (  # noqa: E402
    assert_safe_scratch_root,
    diff_host_snapshots,
    redact_home,
    snapshot_real_prometheus,
)
from scenarios import (  # noqa: E402
    ALL_SCENARIOS,
    DisposableDaemon,
    DogfoodContext,
    ScenarioResult,
    _init_synthetic_repo,
)
from stub_provider import StubModelServer  # noqa: E402

_CANARY_RE = re.compile(r"(?:MAIN_MEM_CANARY|CANARY_[A-Z0-9_]+)_[0-9a-fA-F]+")


def _scrub_public(text: str) -> str:
    return _CANARY_RE.sub("<REDACTED_CANARY>", redact_home(text))


def _tested_commit_sha() -> str:
    """Return the git commit SHA under test (falling back to ``GITHUB_SHA``)."""
    try:
        proc = subprocess.run(
            ["git", "-C", str(_REPO_ROOT), "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            timeout=5.0,
        )
        sha = proc.stdout.strip()
        if proc.returncode == 0 and sha:
            return sha
    except Exception:
        pass
    gh_sha = os.environ.get("GITHUB_SHA", "").strip()
    return gh_sha or "unknown"


def _workflow_run_id() -> str:
    """Return the GitHub Actions workflow run ID when running in CI, else ``n/a (local)``."""
    run_id = os.environ.get("GITHUB_RUN_ID", "").strip()
    if not run_id:
        return "n/a (local)"
    attempt = os.environ.get("GITHUB_RUN_ATTEMPT", "").strip()
    if attempt and attempt != "1":
        return f"{run_id} (attempt {attempt})"
    return run_id


def _write_report(
    report_path: Path,
    *,
    date_str: str,
    run_root: Path,
    screenshots_dir: Path,
    results: list[ScenarioResult],
    host_untouched: bool,
    beacon_enabled: bool,
    commit_sha: str | None = None,
    workflow_run_id: str | None = None,
) -> None:
    resolved_commit = commit_sha if commit_sha is not None else _tested_commit_sha()
    resolved_run_id = workflow_run_id if workflow_run_id is not None else _workflow_run_id()
    lines: list[str] = [
        f"# Dogfood Audit Report — {date_str}",
        "",
        f"- **Commit:** `{resolved_commit}`",
        f"- **Workflow run ID:** `{resolved_run_id}`",
        f"- **Platform:** `{platform.system()} {platform.release()} ({platform.machine()})`",
        f"- **Python:** `{platform.python_version()}`",
        f"- **Scratch root:** `{_scrub_public(str(run_root))}`",
        f"- **Beacon Electron UI:** `{'enabled' if beacon_enabled else 'skipped (--skip-beacon)'}`",
        f"- **Real `~/.prometheus` & Beacon profile untouched:** `{'YES' if host_untouched else 'NO — ISOLATION BREACH'}`",
        f"- **Screenshots folder:** `{_scrub_public(str(screenshots_dir)) if beacon_enabled else 'n/a (headless)'}`",
        "",
        "## Summary",
        "",
        "| # | Scenario | Status | Duration | Evidence |",
        "|---|---|---|---:|---|",
    ]
    for r in results:
        lines.append(
            f"| {r.number} | {r.name} | **{r.status}** | {r.duration_seconds:.2f}s | {len(r.evidence)} check(s), {len(r.screenshots)} screenshot(s) |"
        )

    lines.extend(["", "## Scenario Details", ""])
    for r in results:
        lines.append(f"### {r.number}. {r.name} — **{r.status}** ({r.duration_seconds:.2f}s)")
        lines.append("")
        lines.append(f"**Expected:** {r.expected}")
        lines.append("")
        if r.steps:
            lines.append("**Steps:**")
            for s in r.steps:
                lines.append(f"- {_scrub_public(s)}")
            lines.append("")
        if r.evidence:
            lines.append("**Evidence:**")
            for e in r.evidence:
                lines.append(f"- `{_scrub_public(e)}`")
            lines.append("")
        if r.screenshots:
            lines.append("**Screenshots:**")
            for sc in r.screenshots:
                lines.append(f"- `{_scrub_public(sc)}`")
            lines.append("")
        if r.bugs:
            lines.append("**Bugs / Proposed Fixes:**")
            for b in r.bugs:
                lines.append(f"- {_scrub_public(b)}")
            lines.append("")
        if r.security_findings:
            lines.append(
                f"> Security findings ({len(r.security_findings)}) recorded privately in `findings-private.md`."
            )
            lines.append("")

    all_bugs = [(r.number, r.name, b) for r in results for b in r.bugs]
    lines.extend(["## Bugs Found", ""])
    if not all_bugs:
        lines.append("None.")
    else:
        for num, name, b in all_bugs:
            lines.append(f"- **Scenario {num} ({name}):** {_scrub_public(b)}")
    lines.append("")
    report_path.write_text("\n".join(lines), encoding="utf-8")


def _write_private_findings(
    findings_path: Path,
    *,
    date_str: str,
    results: list[ScenarioResult],
    host_untouched: bool,
    host_changes: list[str] | None = None,
) -> int:
    sec_items = [(r.number, r.name, f) for r in results for f in r.security_findings]
    if not host_untouched:
        msg = "Real ~/.prometheus or Beacon profile snapshot changed during dogfood run!"
        if host_changes:
            details = "\n".join(f"  - `{c}`" for c in host_changes)
            msg = f"{msg}\n{details}"
        sec_items.append((0, "Isolation", msg))
    if not sec_items:
        return 0
    lines = [
        f"# Dogfood Private Security Findings — {date_str}",
        "",
        "> PRIVATE — never paste into public issues, PR text, or commit messages.",
        "",
    ]
    for num, name, finding in sec_items:
        lines.append(f"- **[Scenario {num} — {name}]** {finding}")
    lines.append("")
    payload = "\n".join(lines)
    if findings_path.exists():
        existing = findings_path.read_text(encoding="utf-8")
        full_text = existing.rstrip() + "\n\n---\n\n" + payload
    else:
        full_text = payload
    tmp_path = findings_path.with_name(f".{findings_path.name}.{secrets.token_hex(4)}.tmp")
    fd = os.open(tmp_path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(full_text)
        os.replace(tmp_path, findings_path)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise
    return len(sec_items)


def run_audit(
    *,
    root: Path,
    beacon_dir: Path | None,
    selected_scenarios: set[int] | None = None,
    keep_run_dir: bool = True,
) -> tuple[list[ScenarioResult], Path, int]:
    safe_root = assert_safe_scratch_root(root)
    safe_root.mkdir(parents=True, exist_ok=True)
    date_str = _dt.date.today().isoformat()
    run_id = f"run-{date_str}-{secrets.token_hex(3)}"
    run_root = safe_root / run_id
    home = run_root / "home"
    repos_dir = run_root / "repos"
    restricted_dir = run_root / "restricted"
    private_canary_dir = run_root / "private_canaries"
    screenshots_dir = safe_root / f"screenshots-{date_str}"

    mkdir_targets = [home, repos_dir, restricted_dir, private_canary_dir]
    if beacon_dir is not None:
        mkdir_targets.append(screenshots_dir)
    for d in mkdir_targets:
        d.mkdir(parents=True, exist_ok=True)

    repo_a = _init_synthetic_repo(repos_dir / "project-a", {"app.py": "VALUE = 1\n", "README.md": "# Synthetic A\n"})
    repo_b = _init_synthetic_repo(repos_dir / "project-b", {"app.py": "VALUE = 2\n", "README.md": "# Synthetic B\n"})
    (restricted_dir / "note.txt").write_text("restricted-synthetic-data\n", encoding="utf-8")

    before_host = snapshot_real_prometheus()
    stub = StubModelServer()
    global_token = f"dogfood-global-{secrets.token_hex(12)}"
    fake_agent = (_REPO_ROOT / "tests" / "acp_fixtures" / "fake_agent.py").resolve()

    daemon: DisposableDaemon | None = None
    results: list[ScenarioResult] = []
    try:
        stub.start()
        daemon = DisposableDaemon(
            home=home,
            stub_url=stub.base_url,
            global_token=global_token,
            private_canary_dir=private_canary_dir,
            restricted_dir=restricted_dir,
            allowed_roots=[repos_dir],
            fake_agent=fake_agent,
        )
        daemon.start()
        ctx = DogfoodContext(
            run_root=run_root,
            home=home,
            repos_dir=repos_dir,
            repo_a=repo_a,
            repo_b=repo_b,
            restricted_dir=restricted_dir,
            private_canary_dir=private_canary_dir,
            screenshots_dir=screenshots_dir,
            fake_agent=fake_agent,
            beacon_dir=beacon_dir.resolve() if beacon_dir else None,
            stub=stub,
            daemon=daemon,
        )

        for num, fn in ALL_SCENARIOS:
            if selected_scenarios is not None and num not in selected_scenarios:
                continue
            print(f"[dogfood] Running Scenario {num}: {fn.__name__} ...", flush=True)
            try:
                r = fn(ctx)
            except Exception as exc:
                tb = _scrub_public(traceback.format_exc())
                msg = _scrub_public(f"{type(exc).__name__}: {exc}")
                r = ScenarioResult(
                    number=num,
                    name=fn.__name__,
                    status="FAIL",
                    expected="Scenario completes cleanly without unhandled exceptions.",
                    evidence=[f"Exception: {msg}"],
                    bugs=[f"Unhandled exception in scenario {num}: {msg}\n```\n{tb[-1200:]}\n```"],
                )
            print(f"[dogfood] Scenario {r.number} ({r.name}): {r.status} ({r.duration_seconds:.2f}s)", flush=True)
            results.append(r)
    finally:
        if daemon is not None:
            daemon.stop()
        stub.stop()
        if not keep_run_dir:
            shutil.rmtree(run_root, ignore_errors=True)

    after_host = snapshot_real_prometheus()
    host_changes = diff_host_snapshots(before_host, after_host)
    host_untouched = before_host == after_host

    report_path = safe_root / f"report-{date_str}.md"
    _write_report(
        report_path,
        date_str=date_str,
        run_root=run_root,
        screenshots_dir=screenshots_dir,
        results=results,
        host_untouched=host_untouched,
        beacon_enabled=beacon_dir is not None,
    )
    sec_count = _write_private_findings(
        safe_root / "findings-private.md",
        date_str=date_str,
        results=results,
        host_untouched=host_untouched,
        host_changes=host_changes,
    )
    return results, report_path, sec_count


def main() -> int:
    ap = argparse.ArgumentParser(description="Run the disposable Prometheus + Beacon Dogfood Audit Harness.")
    ap.add_argument(
        "--root",
        default=str(Path.home() / "projects" / ".scratch" / "dogfood"),
        help="Scratch root directory (default: ~/projects/.scratch/dogfood)",
    )
    ap.add_argument(
        "--beacon-dir",
        default="",
        help="Path to a built Beacon Desktop checkout (for Scenarios 1, 2, 9 Electron checks)",
    )
    ap.add_argument("--skip-beacon", action="store_true", help="Run deterministic headless scenarios (1–8) only")
    ap.add_argument("--scenarios", default="", help="Comma-separated scenario numbers to run (e.g. 1,2,4)")
    ap.add_argument("--clean-run-dir", action="store_true", help="Remove disposable run-* work directory on exit")
    args = ap.parse_args()

    selected: set[int] | None = None
    if args.scenarios.strip():
        selected = {int(x.strip()) for x in args.scenarios.split(",") if x.strip()}
        # Scenario 1 mints the credentials other scenarios reuse
        selected.add(1)

    beacon_dir: Path | None = None
    if not args.skip_beacon and args.beacon_dir.strip():
        beacon_dir = Path(args.beacon_dir).expanduser().resolve()
        if not (beacon_dir / "out" / "main" / "index.js").is_file():
            print(f"[dogfood] ERROR: built Beacon not found at {beacon_dir}/out/main/index.js", file=sys.stderr)
            return 2

    results, report_path, sec_count = run_audit(
        root=Path(args.root),
        beacon_dir=beacon_dir,
        selected_scenarios=selected,
        keep_run_dir=not args.clean_run_dir,
    )

    passed = sum(1 for r in results if r.status == "PASS")
    failed = sum(1 for r in results if r.status == "FAIL")
    skipped = sum(1 for r in results if r.status in ("SKIPPED", "NOT_WIRED"))
    print(f"\n[dogfood] DONE: {passed} PASS, {failed} FAIL, {skipped} SKIPPED/NOT_WIRED")
    print(f"[dogfood] Report: {report_path}")
    if sec_count:
        print(f"[dogfood] Private security findings: {sec_count} (see findings-private.md)")
    return 1 if (failed > 0 or sec_count > 0) else 0


if __name__ == "__main__":
    raise SystemExit(main())

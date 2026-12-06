"""Coding session — drives the agent loop in episodes under the policy.

One :class:`CodingSession` = one task against one sandbox. The existing
``run_loop`` is reused unmodified (Phase 0 finding: knobs, not surgery):
each *episode* is one ``run_loop`` invocation that ends when the model
stops requesting tools — its "I believe I'm done" signal. The session then
applies :class:`~prometheus.coding.policy.IterateToGreenPolicy`:

1. model evidence missing → inject the no-evidence rejection, next episode;
2. model evidence present → the session runs the ACCEPTANCE COMMAND ITSELF
   (ground truth; bakeoff F3) — exit 0 accepts, anything else injects the
   real failure output and continues;
3. caps (rounds / wall) → honest abandonment, never a success claim.

Terminal artifact either way: a branch in the sandbox clone with the work
committed (repo-local identity), a diff stat, and the final acceptance
output. Never merges, never pushes.
"""

from __future__ import annotations

import asyncio
import json
import logging
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from uuid import uuid4

from prometheus.coding.control import RunControl
from prometheus.coding.policy import IterateToGreenPolicy
from prometheus.coding.sandbox import Sandbox
from prometheus.coding.tools import build_coding_registry
from prometheus.engine.agent_loop import LoopContext, run_loop
from prometheus.engine.messages import ConversationMessage
from prometheus.engine.stream_events import (
    AssistantTurnComplete,
    ToolExecutionCompleted,
    ToolExecutionStarted,
)

log = logging.getLogger(__name__)

_GIT_IDENTITY = ("-c", "user.name=prometheus-coding",
                 "-c", "user.email=coding@prometheus.local")

# Loop Manager Sprint 2 — episode-seam control re-poll cadence while a run is paused.
_CONTROL_POLL_SECONDS = 0.5


def coding_system_prompt(task_description: str, acceptance_command: str) -> str:
    """The native coding contract. Appended to nothing — coding runs are
    fresh sessions; the daemon's chat system prompt does not apply here."""
    return (
        "You are Prometheus running a CODING TASK inside a sandboxed clone "
        "of the target repository. Work only through your tools.\n"
        "\n"
        f"TASK:\n{task_description}\n"
        "\n"
        f"ACCEPTANCE COMMAND (the task is done ONLY when this exits 0):\n"
        f"    {acceptance_command}\n"
        "\n"
        "RULES:\n"
        "1. View before you edit: code_str_replace requires the exact "
        "current text — use code_view first, always.\n"
        "2. Run tests with code_run. A failing run is information: read the "
        "failure output and act on it. Never re-run an identical command "
        "expecting a different result without editing in between.\n"
        "3. DONE IS A VERDICT, NOT A CLAIM: before you finish, execute the "
        "acceptance command via code_run and confirm exit 0. Turns that "
        "claim success without a passing acceptance run are rejected.\n"
        "4. Keep edits minimal and within the repo's existing style. Do not "
        "fix unrelated issues.\n"
    )


@dataclass(frozen=True)
class CodingTask:
    task_id: str
    description: str
    acceptance_command: str


@dataclass
class CodingRunReport:
    """Honest terminal report — the managed task's output payload."""

    task_id: str
    status: str  # "success" | "failed_abandoned" — never success without green
    reason: str
    rounds_used: int
    episodes: int
    wall_seconds: float
    acceptance_exit: int | None
    acceptance_output_tail: str
    branch: str
    diff_stat: str
    model_usage_note: str = (
        "per-round tokens + thinking flag are in telemetry.subsystem_runs "
        "(subsystem='agent_loop', session_id=coding:<task_id>)"
    )

    def to_summary(self) -> dict[str, Any]:
        return {
            "task_id": self.task_id,
            "status": self.status,
            "reason": self.reason,
            "rounds": self.rounds_used,
            "episodes": self.episodes,
            "wall_seconds": round(self.wall_seconds, 1),
            "acceptance_exit": self.acceptance_exit,
            "branch": self.branch,
        }


class CodingGitError(RuntimeError):
    """A git command inside the sandbox exited non-zero.

    Raised rather than returned so a failed branch creation cannot be mistaken
    for a successful one. See `CodingSession._git`.
    """


class CodingSession:
    """One coding run. See module docstring."""

    def __init__(
        self,
        *,
        provider: Any,
        model: str,
        sandbox: Sandbox,
        task: CodingTask,
        adapter: Any | None = None,
        telemetry: Any | None = None,
        max_tokens: int = 4096,
        output_caps: Any | None = None,
        max_rounds: int = 30,
        max_wall_seconds: float = 1_200.0,
        suppress_thinking: bool | None = False,  # coding turns THINK by default
        acceptance_timeout_seconds: float = 240.0,
        control_dir: str | None = None,  # Loop Manager Sprint 2 — mid-run control (off if None)
        training_config: dict[str, Any] | None = None,
        coding_run_id: str | None = None,
        branch_suffix: str = "",
        worktree_source_repo: str | Path | None = None,
    ) -> None:
        self._provider = provider
        self._model = model
        self._sandbox = sandbox
        self._task = task
        self._adapter = adapter
        self._telemetry = telemetry
        self._max_tokens = max_tokens
        self._output_caps = output_caps
        self._suppress_thinking = suppress_thinking
        self._acceptance_timeout = acceptance_timeout_seconds
        self._control = RunControl(control_dir)
        # The run's `training:` block, from the config the runner loaded. None
        # means the caller owns pair capture and the session leaves it alone.
        self._training_config = training_config
        self._policy = IterateToGreenPolicy(
            acceptance_command=task.acceptance_command,
            max_rounds=max_rounds,
            max_wall_seconds=max_wall_seconds,
        )
        self._registry = build_coding_registry(sandbox)
        # The branch this run's work lands on. ``branch_suffix`` makes it
        # unique per run when the checkout is a WORKTREE of the source repo
        # (worktree_per_run): worktrees share the source's refs, so two runs
        # on one source must not share a branch name. The clone path passes
        # nothing and keeps the historical coding/<task_id> exactly.
        self._branch = f"coding/{task.task_id}{branch_suffix}"
        # Explicit linked-worktree provenance set at session construction time
        # (before any untrusted agent code runs). Never inferred dynamically from
        # an agent-writable `.git` file inside the sandbox.
        self._worktree_source_repo: Path | None = (
            Path(worktree_source_repo).resolve()
            if worktree_source_repo is not None
            else None
        )
        # Telemetry v2 (WP-X.54 T-3, ruling 5): each episode is one turn, and
        # every one of them carries this run's id. The runner passes the
        # sandbox instance id; a caller that passes none still gets an id
        # unique to this run, because a task id may be reused.
        self._coding_run_id = coding_run_id or f"{task.task_id}-{uuid4().hex[:8]}"

    # ------------------------------------------------------------------
    # Git plumbing (inside the sandbox, repo-local identity, never pushes)
    # ------------------------------------------------------------------

    def _uses_host_worktree_git(self) -> bool:
        """True iff this session was explicitly constructed for a linked worktree."""
        return getattr(self, "_worktree_source_repo", None) is not None

    async def _git(self, *args: str, check: bool = True) -> str:
        """Run git for session plumbing. RAISES on a non-zero exit unless check=False.

        For a full clone (the default), runs inside ``self._sandbox.run(...)``
        exactly as before — even if an agent overwrites ``.git`` inside the
        sandbox. When explicitly constructed with ``worktree_source_repo`` for
        a linked worktree, re-validates bidirectional worktree ownership on
        every call and runs :func:`prometheus.security.git_hardened.run_hardened_git`
        with explicit ``--git-dir`` and ``--work-tree`` so confined sandboxes
        never need write access to ``<source>/.git`` and tampered ``.git`` files
        or ``core.worktree`` cannot redirect host git.
        """
        worktree_source: Path | None = getattr(self, "_worktree_source_repo", None)
        if worktree_source is not None:
            from prometheus.coding.worktrees import validated_worktree_gitdir
            from prometheus.security.git_hardened import (
                HardenedGitError,
                run_hardened_git,
            )

            gitdir = validated_worktree_gitdir(worktree_source, self._sandbox.root)
            if gitdir is None:
                raise CodingGitError(
                    f"refusing host git: {self._sandbox.root} is not a verified "
                    f"linked worktree of {worktree_source}"
                )
            wt_root = Path(self._sandbox.root).resolve()
            try:
                proc = await asyncio.to_thread(
                    run_hardened_git,
                    wt_root,
                    *args,
                    timeout=60.0,
                    git_dir=gitdir,
                    work_tree=wt_root,
                    author_name="prometheus-coding",
                    author_email="coding@prometheus.invalid",
                )
            except HardenedGitError as exc:
                raise CodingGitError(
                    f"git {' '.join(args)} failed: {exc}"
                ) from exc
            combined = (proc.stdout or "") + (proc.stderr or "")
            if check and proc.returncode != 0:
                raise CodingGitError(
                    f"git {' '.join(args)} failed (exit {proc.returncode}): "
                    f"{combined.strip()[:400]}"
                )
            return proc.stdout or ""

        cmd = "git " + " ".join(args)
        result = await self._sandbox.run(cmd, timeout_seconds=60)
        if check and result.exit_code != 0:
            raise CodingGitError(
                f"{cmd} failed (exit {result.exit_code}): "
                f"{(result.output or '').strip()[:400]}"
            )
        return result.output

    async def _prepare_branch(self) -> None:
        if self._uses_host_worktree_git():
            current = (await self._git("symbolic-ref", "--quiet", "--short", "HEAD", check=False)).strip()
            if current == self._branch:
                return
        await self._git("checkout", "-q", "-b", self._branch)

    async def _commit_artifact(self, status: str) -> str:
        await self._git("add", "-A")
        if self._uses_host_worktree_git():
            await self._git(
                "commit", "--no-verify", "--no-gpg-sign", "-q", "--allow-empty",
                "-m", f"coding task {self._task.task_id}: {status}",
            )
        else:
            await self._git(
                *_GIT_IDENTITY,
                "commit", "-q", "--allow-empty",
                "-m", f"'coding task {self._task.task_id}: {status}'",
            )
        # A diff over a range that does not exist yet (first commit, empty
        # repo) exits non-zero and that is not a failure — the artifact
        # summary is best-effort reporting, not a control.
        return await self._git(
            "diff", "--no-ext-diff", "--no-textconv", "--stat", "HEAD~1..HEAD", check=False
        )

    # ------------------------------------------------------------------
    # Ground truth
    # ------------------------------------------------------------------

    async def _run_acceptance(self) -> tuple[int | None, str]:
        result = await self._sandbox.run(
            self._task.acceptance_command,
            timeout_seconds=self._acceptance_timeout,
        )
        exit_code = None if result.timed_out else result.exit_code
        # Livestream enrichment: persist every ground-truth verdict, not just
        # the terminal one. Until this row existed, per-episode pass/fail was
        # computed and DISCARDED (policy.record_ground_truth_* hold it in
        # memory only), so the live view could show rounds but never whether
        # the acceptance command was going green — the single fact the whole
        # iterate-to-green design turns on. Deliberately recorded HERE, at
        # the one seam that knows the verdict, rather than derived from the
        # model's own code_run rows: those return is_error=False on failing
        # commands by design (tools.py — flipping that would drag in the
        # circuit breaker), so telemetry cannot see pass/fail through them.
        if self._telemetry is not None and hasattr(self._telemetry, "record_run"):
            try:
                self._telemetry.record_run(
                    subsystem="coding_mode",
                    operation="acceptance",
                    outcome="success" if exit_code == 0 else "failed",
                    summary={
                        "exit_code": exit_code,  # None = timed out
                        "timed_out": result.timed_out,
                        "output_tail": result.output[-500:],
                    },
                    session_id=f"coding:{self._task.task_id}",
                    model=self._model,
                )
            except Exception:
                # Observation must never break the run — same posture as the
                # terminal record_run below.
                log.exception("coding_mode: acceptance telemetry write failed")
        # Telemetry v2 outcomes (WP-X.54 T-4, rulings 3 and 4): the verdict
        # lands on the episode it judged, the run's latest. Queued, and it
        # never raises.
        if self._telemetry is not None:
            from prometheus.telemetry import outcomes

            outcomes.coding_acceptance(self._telemetry, self._coding_run_id, exit_code)
        return exit_code, result.output

    # ------------------------------------------------------------------
    # The run
    # ------------------------------------------------------------------

    def _configure_pair_capture(self) -> None:
        """Set up repair-pair capture for this run (WP-X.54 T-2).

        A coding run is its own process (``oara code``), and capture's setup
        call lived only in the daemon's boot and the gym harvest, so every
        capture here returned at its no-store guard: about 135 "validation
        failed, then succeeded" arcs from local-model coding runs became no
        pair. ``configure`` honours ``capture_enabled``. A store that cannot
        be opened is logged and recorded, never a failed run.
        """
        if self._training_config is None:
            return
        from prometheus.learning import pair_capture
        try:
            pair_capture.configure(self._training_config)
        except Exception as exc:
            log.error("coding run: pair capture setup failed; capturing nothing",
                      exc_info=True)
            try:
                if self._telemetry is not None:
                    self._telemetry.record_silent_failure(
                        subsystem="pair_capture", operation="configure", exc=exc,
                        context={"task_id": self._task.task_id},
                    )
            except Exception:
                log.exception("coding run: silent-failure recording also failed")

    async def run(self) -> CodingRunReport:
        started = time.monotonic()
        self._configure_pair_capture()
        await self._prepare_branch()

        context = LoopContext(
            provider=self._provider,
            model=self._model,
            system_prompt=coding_system_prompt(
                self._task.description, self._task.acceptance_command
            ),
            max_tokens=self._max_tokens,
            output_caps=self._output_caps,
            tool_registry=self._registry,
            adapter=self._adapter,
            telemetry=self._telemetry,
            cwd=self._sandbox.root,
            session_id=f"coding:{self._task.task_id}",
            suppress_thinking=self._suppress_thinking,
            max_turns=self._policy.max_rounds,         # re-tightened per episode
            max_tool_iterations=self._policy.max_rounds * 4,
        )
        messages = [ConversationMessage.from_user_text(
            f"Begin the coding task. Repository root: {self._sandbox.root}. "
            "Start by exploring the relevant files."
        )]

        episodes = 0
        # Track in-flight code_run calls so completions can be paired with
        # the command that produced them.
        pending_runs: dict[str, str] = {}

        while True:
            # Loop Manager Sprint 2 — mid-run supervise check at the episode seam (dormant
            # unless --control-dir is set; run_loop is UNTOUCHED). Pause/inject/resume happen
            # HERE, between episodes, where the conversation is well-formed.
            if self._control.enabled and await self._apply_control(messages, started):
                # Paused past the wall cap — honest abandonment NOW, from the pause state,
                # without running another episode past the wall (the wall is monotonic; a
                # pause never stops it, so a forgotten pause dies here, never orphaned).
                wall = time.monotonic() - started
                reason = (self._policy.over_cap(wall) or "wall-clock cap") + " — run was paused"
                exit_code, output = await self._run_acceptance()
                if exit_code == 0:
                    return await self._finish(
                        "success", f"green at cap ({reason})",
                        episodes, wall, exit_code, output,
                    )
                return await self._finish(
                    "failed_abandoned", reason, episodes, wall, exit_code, output,
                )
            episodes += 1
            # An episode may use at most the remaining round budget.
            context.max_turns = max(
                1, self._policy.max_rounds - self._policy.rounds_used
            )

            rounds_before = self._policy.rounds_used
            try:
                async for event, _usage in run_loop(
                    context, messages, surface="coding_mode", coding_run_id=self._coding_run_id,
                ):
                    if isinstance(event, AssistantTurnComplete):
                        self._policy.observe_round()
                    elif isinstance(event, ToolExecutionStarted):
                        if event.tool_name == "code_run":
                            pending_runs[event.tool_use_id] = str(
                                (event.tool_input or {}).get("command", "")
                            )
                    elif isinstance(event, ToolExecutionCompleted):
                        if event.tool_name == "code_run":
                            command = pending_runs.pop(event.tool_use_id, "")
                            self._policy.observe_code_run(command, event.output)
            except RuntimeError as exc:
                # run_loop raises this when an episode consumes its whole
                # per-episode turn allowance without the model stopping — the
                # model kept tool-calling past the budget. Treat it as a hard
                # episode end (rounds are already counted from the yielded
                # AssistantTurnComplete events) and fall through to the cap
                # check, which abandons honestly or accepts if green. Any
                # OTHER RuntimeError is a real fault and must propagate.
                if "maximum turn limit" not in str(exc):
                    raise
                log.info(
                    "coding task %s: episode %d hit its turn allowance — "
                    "evaluating", self._task.task_id, episodes,
                )

            wall = time.monotonic() - started

            # Cap check — honest abandonment, with ground truth attached.
            cap_reason = self._policy.over_cap(wall)
            stalled = self._policy.rounds_used == rounds_before
            if cap_reason or stalled:
                reason = cap_reason or (
                    "episode made no model progress (0 rounds) — aborting "
                    "to avoid an injection loop"
                )
                exit_code, output = await self._run_acceptance()
                if exit_code == 0:
                    # The work is actually green even though we hit a cap —
                    # report success honestly (the evidence is the run).
                    return await self._finish(
                        "success", f"green at cap ({reason})",
                        episodes, wall, exit_code, output,
                    )
                return await self._finish(
                    "failed_abandoned", reason, episodes, wall, exit_code, output,
                )

            # Done-is-a-verdict, layer 1: the model's own evidence.
            if not self._policy.has_recent_green_evidence():
                messages.append(ConversationMessage.from_injected(
                    self._policy.no_evidence_rejection(),
                    provenance="orchestrator",
                    is_trusted=True,
                ))
                continue

            # Layer 2: ground truth — the session runs acceptance itself.
            exit_code, output = await self._run_acceptance()
            if exit_code == 0:
                self._policy.record_ground_truth_success()
                wall = time.monotonic() - started
                return await self._finish(
                    "success", "acceptance command exited 0",
                    episodes, wall, exit_code, output,
                )
            self._policy.record_ground_truth_failure(output)
            messages.append(ConversationMessage.from_injected(
                self._policy.ground_truth_rejection(output),
                provenance="orchestrator",
                is_trusted=True,
            ))

    async def _apply_control(
        self, messages: list[ConversationMessage], started: float
    ) -> bool:
        """Episode-seam supervise check (Loop Manager Sprint 2). Returns True iff the run must
        ABANDON NOW — a run paused past its wall cap, detected from INSIDE the pause loop, so a
        forgotten pause dies on the wall (monotonic; pause never stops it) and never runs on or
        orphans. Dormant unless a control dir is set. PAUSE blocks until resume or the cap;
        INJECT enters the NEXT episode's context trust-tagged ``provenance="supervisor"`` —
        actionable guidance (is_trusted, so NOT untrusted-bannered) yet excluded from memory
        fact-mining by provenance (memory/extractor.py:177-180). Any control-channel error is
        swallowed and returns False — a broken channel never wedges, abandons, or orphans."""
        try:
            state = self._control.read()
            was_paused = False
            while state.paused:
                if self._policy.over_cap(time.monotonic() - started):
                    return True  # paused past the wall cap → abandon from inside the pause
                if not was_paused:
                    was_paused = True
                    self._emit_control_event("pause")
                await asyncio.sleep(_CONTROL_POLL_SECONDS)
                state = self._control.read()
            if was_paused:
                self._emit_control_event("resume")
            for injection in self._control.take_new_injections(state):
                messages.append(ConversationMessage.from_injected(
                    injection.text, provenance="supervisor", is_trusted=True,
                ))
                self._emit_control_event("inject", injection_id=injection.id)
        except Exception:  # noqa: BLE001 — a broken control channel never wedges a run
            log.warning(
                "coding task %s: control seam check failed — continuing run",
                self._task.task_id, exc_info=True,
            )
        return False

    def _emit_control_event(self, kind: str, **detail: Any) -> None:
        """One telemetry row per supervise action (pause/inject/resume) so a supervised run is
        auditable and the eventual Beacon view can reflect state. Best-effort — a telemetry
        failure never affects the run."""
        if self._telemetry is None or not hasattr(self._telemetry, "record_run"):
            return
        try:
            self._telemetry.record_run(
                subsystem="coding_control",
                operation=kind,
                outcome="success",
                duration_ms=0.0,
                summary={"task_id": self._task.task_id, **detail},
                session_id=f"coding:{self._task.task_id}",
                model=self._model,
            )
        except Exception:  # noqa: BLE001
            log.debug(
                "coding task %s: control telemetry write failed (%s)",
                self._task.task_id, kind, exc_info=True,
            )

    async def _finish(
        self,
        status: str,
        reason: str,
        episodes: int,
        wall: float,
        acceptance_exit: int | None,
        acceptance_output: str,
    ) -> CodingRunReport:
        diff_stat = await self._commit_artifact(status)
        report = CodingRunReport(
            task_id=self._task.task_id,
            status=status,
            reason=reason,
            rounds_used=self._policy.rounds_used,
            episodes=episodes,
            wall_seconds=wall,
            acceptance_exit=acceptance_exit,
            acceptance_output_tail=acceptance_output[-3_000:],
            branch=self._branch,
            diff_stat=diff_stat.strip(),
        )
        if self._telemetry is not None and hasattr(self._telemetry, "record_run"):
            try:
                self._telemetry.record_run(
                    subsystem="coding_mode",
                    operation="run",
                    outcome="success" if status == "success" else "failed",
                    duration_ms=wall * 1000.0,
                    summary=report.to_summary(),
                    session_id=f"coding:{self._task.task_id}",
                    model=self._model,
                )
            except Exception:
                log.exception("coding_mode: terminal telemetry write failed")
        log.info(
            "coding task %s: %s (%s) — %d rounds, %d episodes, %.0fs",
            self._task.task_id, status, reason,
            self._policy.rounds_used, episodes, wall,
        )
        return report


# ---------------------------------------------------------------------------
# Report recovery from a run's output (audit P9.7 follow-up / Beacon#130)
# ---------------------------------------------------------------------------

#: Fields that only a :class:`CodingRunReport` carries. Used to tell the real
#: report apart from any other JSON object a subprocess may have printed.
_REPORT_MARKERS = ("acceptance_exit", "sandbox_root", "diff_stat")

#: How many bytes from the END of a run's output to scan for its report. See parse_coding_report.
_REPORT_SCAN_BYTES = 256 * 1024


def parse_coding_report(output: str) -> dict[str, Any] | None:
    """Extract the run's report JSON from its captured stdout, or None.

    WHY THIS EXISTS. ``GET /api/code/{task_id}`` returned ``output[-4_000:]`` and
    left the client to dig the report out of that tail. The report is the LAST
    JSON object in the output — but the cap slices from the FRONT, so any report
    larger than 4000 bytes begins mid-object and no client-side parser can
    recover it. That is reachable, not theoretical: ``acceptance_output_tail`` is
    capped at 3000 chars (see ``_finalize``) and ``diff_stat`` is UNCAPPED (one
    line per changed file), so a run touching many files exceeds the cap. The
    client then shows "No report" for a run that finished and printed one.

    Reading the whole file server-side and returning the parsed object removes
    the size dependency entirely — the tail stops being a transport for
    structured data and goes back to being a diagnostic tail.

    Scans BACKWARDS: the report is the last JSON object, so a reverse walk over
    ``{`` positions finds it immediately and stops. That matters because output
    files are not bounded by anything here — a 34 MB one exists on disk — and a
    forward scan would be quadratic on it.

    ``json.JSONDecoder.raw_decode`` is used rather than brace-matching because
    the report's ``acceptance_output_tail`` and ``diff_stat`` routinely contain
    braces, quotes and newlines; only a real JSON parser can tell where the
    object ends. A candidate that fails to parse is skipped, not an error.

    Returns the parsed dict, or None when no report-shaped object is present
    (a run still in progress, or one killed before it printed).
    """
    if not output:
        return None
    # Bounded scan window, measured from the END. The report is the last JSON object, so only the
    # file's tail can contain it — and its own fields are bounded upstream (acceptance_output_tail
    # is capped at 3000 chars in _finalize; the rest are scalars plus diff_stat, one line per
    # changed file). 256 KiB is ~80x the largest report observed on disk (2.1 KB across 124 real
    # task logs) and still 64x the old 4000-byte tail, so this is not a re-introduction of the
    # ceiling that caused the bug — it is a bound on how much of an UNBOUNDED log we scan.
    # Measured: an unbounded reverse scan of a 34 MB output file took 865 ms inside an async route;
    # bounded, it is sub-millisecond, and the answer is identical.
    window = output[-_REPORT_SCAN_BYTES:] if len(output) > _REPORT_SCAN_BYTES else output
    decoder = json.JSONDecoder()
    # Reverse over '{' positions; the first candidate that parses AND looks like
    # a report is the one (they are emitted once, at the end).
    for start in range(len(window) - 1, -1, -1):
        if window[start] != "{":
            continue
        try:
            obj, _end = decoder.raw_decode(window, start)
        except ValueError:
            continue
        if not isinstance(obj, dict):
            continue
        status = obj.get("status")
        if not isinstance(status, str) or not status:
            continue
        if not any(marker in obj for marker in _REPORT_MARKERS):
            continue
        return obj
    return None

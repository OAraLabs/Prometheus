"""Root test conftest — TRIPWIRE enforcement (Piece 1).

This file exists for exactly one purpose: make ``@pytest.mark.acceptance``
mean something structural. An acceptance-marked test that PASSES while any
registered double (tests/support/doubles.py) was touched is turned into a
FAILURE with an explicit message — "green over doubles" can no longer merge
quietly (#73/#74 failure class).

Escape hatch: ``@pytest.mark.acceptance(allow_doubles=["name", ...])`` for
genuinely-unreachable externals (e.g. the real Anthropic API). Names must be
listed individually; wildcards are rejected loudly. The allowance is per-test
and visible at the test site — never global, never implicit.
"""

from __future__ import annotations

import functools
import warnings

import pytest
import pytest_asyncio

from tests.support import gate_manifest, real_env_file
from tests.support.doubles import registry
from tests.support.plumbing_allowlist import PLUMBING_TARGETS

_VIOLATION_TEMPLATE = (
    "ACCEPTANCE TEST TERMINATED IN DOUBLE: {name} (replaces {replaces}). "
    "An acceptance test must exercise the real path. Either un-double it or "
    "demote the test (remove the acceptance mark) — do not suppress this check."
)


def pytest_configure(config: pytest.Config) -> None:
    config.addinivalue_line(
        "markers",
        "acceptance(allow_doubles=[...]): end-to-end test entering at a real "
        "entry point; FAILS if any registered double is touched on its path. "
        "allow_doubles lists individually-named permitted doubles (no wildcards).",
    )
    # Before collection imports any test module, and while os.environ is still the one the run started in.
    real_env_file.install()


@pytest.fixture(autouse=True)
def _tripwire_reset():
    """Zero every double's touch counter so enforcement reads only the current test."""
    registry.reset()
    yield


@pytest.fixture(autouse=True)
def _process_read_floor_reset():
    """Each test starts from the process read floor it found, and leaves it that way.

    ``safe_fs.register_read_floor`` is process-wide: every SecurityGate a test builds adds its floor, and with a
    per-test config dir those entries are new each time. Left alone the list grew through the suite (thousands of
    entries by the vault tests), and every reader that compiles it (``path_guard._plan``) took seconds per call:
    the suite ran about twice as long on CI.
    """
    from prometheus.security import safe_fs

    saved = list(safe_fs._read_floor)
    yield
    safe_fs._read_floor[:] = saved
    safe_fs._identity_cache = None


@pytest.fixture(autouse=True)
def _isolated_state_dirs(tmp_path, monkeypatch):
    """Point ALL live-state roots at per-test tmp dirs.

    Found live 2026-07-05: a test_wiring MessageEvent(chat_id=99) flowed
    through TelegramAdapter.on_message → _save_chat_id → the REAL
    ``~/.prometheus/last_telegram_chat_id`` — so every suite run broke the
    daemon's startup greeting (400 "Chat not found" on chat 99). Tests
    must never touch ``~/.prometheus`` or ``~/.config/prometheus``; this
    kills the whole leak class. Tests that need a specific dir still win —
    their own monkeypatch.setenv overrides this default.
    """
    monkeypatch.setenv("PROMETHEUS_CONFIG_DIR", str(tmp_path / "prom-config"))
    monkeypatch.setenv("PROMETHEUS_ENV_FILE", str(tmp_path / "prom-env"))
    # #332 closed a member of the same leak class this fixture was built
    # for: get_data_dir() defaults to the REAL ~/.prometheus/data and was
    # never pointed at tmp, so any data-dir-backed store written by a test
    # (mcp_servers.json being the first heavy one) landed on the live box.
    monkeypatch.setenv("PROMETHEUS_DATA_DIR", str(tmp_path / "prom-data"))
    # A developer who exports PROMETHEUS_WEB_BIND (the listen address) must not
    # change which interface a test's server binds, or which Host header the
    # TestClient's "testserver" is allowed to use.
    monkeypatch.delenv("PROMETHEUS_WEB_BIND", raising=False)
    # The developer's OWN checkout config is a live-state root too, and it
    # only became reachable when `config.defaults` stopped naming a path one
    # directory above the repo root. `config/prometheus.yaml` is gitignored,
    # so it exists in a working checkout and NOT in a worktree or on CI —
    # exactly the shape that passes here and fails there (or worse, the
    # reverse). `SecurityGate.from_config()` is the sharp case:
    # tests/test_cron_security.py deliberately exercises the lazily-built
    # default gate, and without this it would be built from whatever
    # workspace_root and allowed_commands the developer happens to run with.
    #
    # Tests that WANT a config still win — they pass config_path= explicitly,
    # which short-circuits the search (as all of them already do).
    monkeypatch.setattr(
        "prometheus.config.defaults.REPO_CONFIG_PATH",
        tmp_path / "no-repo-config" / "prometheus.yaml",
    )


@pytest.fixture(autouse=True)
def _real_env_file_guard():
    """Fail a test that reaches the real ``~/.config/prometheus/env``.

    ``_isolated_state_dirs`` points ``PROMETHEUS_ENV_FILE`` at a stand-in, but a test that clears the whole
    environment clears that too, and ``HOME`` with it: ``Path.home()`` is then the account's real home folder and
    ``get_env_file_path()`` names the real env file, every provider key of whoever runs the suite. The guard
    (tests/support/real_env_file.py) refuses to open that file and refuses to name it while a test runs; this turns
    either into a failure of the test that did it, even where the code under test caught the refusal.
    """
    before = real_env_file.take_reached()
    if before:
        pytest.fail(
            "the real Prometheus env file was reached before this test's own fixtures ran (by an import, or a "
            "module or session fixture): " + "; ".join(before),
            pytrace=False,
        )
    real_env_file.start_test()
    yield
    reached = real_env_file.end_test()
    if reached:
        pytest.fail(
            "this test reached the real Prometheus env file: " + "; ".join(reached) + ". Clear the environment "
            "with the cleared_env fixture, which keeps HOME and the env file in the test's temporary folder.",
            pytrace=False,
        )


@pytest.fixture
def cleared_env(tmp_path):
    """``with cleared_env(env):`` is ``patch.dict(os.environ, env, clear=True)`` without the real home folder.

    Only *env* (default: nothing) is set, plus ``HOME`` in ``tmp_path / "home"`` and the isolation variables of
    ``_isolated_state_dirs``. A bare ``clear=True`` drops ``HOME``, and the code under test then finds the real
    ``~/.config/prometheus/env`` through the password database.
    """
    return functools.partial(real_env_file.cleared_environ, tmp_path / "home")


@pytest.fixture(autouse=True)
def _unwired_shell_floor():
    """``create_tool_registry`` wires a PROCESS-WIDE shell floor
    (security/shell_floor.py). One test's security section must not floor the
    next test's background tasks and cron jobs, so each test starts unwired —
    which means "read the floor from the (isolated) config", not "no floor"."""
    from prometheus.security.shell_floor import set_shell_floor

    set_shell_floor(None)
    yield
    set_shell_floor(None)


def _validated_allowance(marker: pytest.Mark) -> set[str]:
    allow = marker.kwargs.get("allow_doubles", [])
    if isinstance(allow, str) or not isinstance(allow, (list, tuple, set)):
        pytest.fail(
            "acceptance(allow_doubles=...) must be a list/tuple/set of individual "
            f"double names, got {allow!r} — no bare strings, no blanket allows.",
            pytrace=False,
        )
    names = set()
    for entry in allow:
        if not isinstance(entry, str) or not entry or "*" in entry:
            pytest.fail(
                f"acceptance(allow_doubles=...) entries must be explicit double names, "
                f"got {entry!r} — wildcards are not permitted, name each double.",
                pytrace=False,
            )
        names.add(entry)
    unknown = names - registry.known_names()
    if unknown:
        pytest.fail(
            f"acceptance(allow_doubles=...) names unknown double(s) {sorted(unknown)} — "
            f"known: {sorted(registry.known_names())}. Register the double or fix the name.",
            pytrace=False,
        )
    return names


def _sentinel_target_name(target: object, attr: str) -> str:
    """Render a monkeypatched target as '<owner>.<attr>' for allowlist matching."""
    owner = getattr(target, "__module__", None)
    qual = getattr(target, "__qualname__", None) or getattr(target, "__name__", None)
    if owner and qual and owner != qual:
        return f"{owner}.{qual}.{attr}"
    return f"{qual or type(target).__name__}.{attr}"


def _warn_unregistered_substitutes(item: pytest.Item) -> None:
    """Coverage sentinel (checkpoint-1 condition): an acceptance test that
    monkeypatches a behavior substitute NOT in the double registry gets a loud
    WARNING — the gap self-announces until TRIPWIRE-2 registers the long tail.

    Heuristic by design: scans the function-scoped ``monkeypatch`` fixture's
    setattr log; a replacement that is callable (or a class) and carries no
    ``__tripwire_record__`` and is not in the plumbing allowlist is flagged.
    unittest.mock.patch and fixture-private MonkeyPatch instances are outside
    this net (documented limitation).
    """
    mp = item.funcargs.get("monkeypatch") if hasattr(item, "funcargs") else None
    setattr_log = getattr(mp, "_setattr", None) if mp is not None else None
    if not setattr_log:
        return
    for target, attr, _old in setattr_log:
        current = getattr(target, attr, None)
        if not callable(current):
            continue  # value/config swap, not a behavior substitute
        if getattr(current, "__tripwire_record__", None) is not None:
            continue  # registered double — the tripwire proper covers it
        if isinstance(current, type) and getattr(current, "__tripwire_record__", None) is not None:
            continue
        name = _sentinel_target_name(target, attr)
        if name in PLUMBING_TARGETS:
            continue
        warnings.warn(
            f"ACCEPTANCE TEST USED UNREGISTERED SUBSTITUTE: {name} — tripwire "
            "cannot verify this path until it is registered (TRIPWIRE-2).",
            UserWarning,
            stacklevel=2,
        )


@pytest.hookimpl(wrapper=True)
def pytest_runtest_call(item: pytest.Item):
    try:
        result = yield
    except BaseException:
        raise  # the test failed on its own — report that, don't mask it

    marker = item.get_closest_marker("acceptance")
    if marker is None:
        return result

    allowed = _validated_allowance(marker)
    violations = [r for r in registry.touched_records() if r.name not in allowed]
    if violations:
        pytest.fail(
            "\n".join(
                _VIOLATION_TEMPLATE.format(name=r.name, replaces=r.replaces)
                for r in violations
            ),
            pytrace=False,
        )
    _warn_unregistered_substitutes(item)
    return result


@pytest.fixture(autouse=True)
def _hermetic_prometheus_env(monkeypatch):
    """Strip ambient PROMETHEUS_* vars the daemon exports into agent shells.

    PROMETHEUS_API_TOKEN turns the web server's bearer-auth middleware on,
    which 401s every API test that doesn't send a header (the suite's
    default). PROMETHEUS_FILES_ROOT overrides PROMETHEUS_WORKSPACE_DIR,
    making /api/files tests browse the real ~/.prometheus instead of the
    fixture workspace. Tests that need auth set their own token via
    create_app({"web": {"api_token": ...}}); this fixture makes the suite
    independent of whatever the host environment happens to export.
    """
    monkeypatch.delenv("PROMETHEUS_API_TOKEN", raising=False)
    # ...and the file form of it (a container secret), which turns auth on just the same.
    monkeypatch.delenv("PROMETHEUS_API_TOKEN_FILE", raising=False)
    monkeypatch.delenv("PROMETHEUS_FILES_ROOT", raising=False)
    monkeypatch.delenv("PROMETHEUS_TELEGRAM_TOKEN", raising=False)
    # Real provider keys also leak from the daemon env and flip
    # "nothing set" assertions (e.g. the provider-key catalog).
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.delenv("QWEN_API_KEY", raising=False)
    monkeypatch.delenv("QWEN_BASE_URL", raising=False)
    # The endpoint variables a subscription plan writes (providers/plans.py): a host's own plan would change the
    # models and plan every catalog test reads.
    monkeypatch.delenv("ZAI_BASE_URL", raising=False)
    monkeypatch.delenv("MOONSHOT_BASE_URL", raising=False)


# ── the gate manifest (#479) ───────────────────────────────────────────────
# Two runs on one tree produced different pass/skip splits, and nothing in
# either output said so. The probes that decide the split are RIGHT to depend on
# live host state — a bwrap floor test that ran where bwrap cannot work would be
# worse than one that skips — but a run that does not record what gated it makes
# "no regression vs pristine main" an unearned claim. See
# tests/support/gate_manifest.py for the full reasoning and the comparison rule:
# same manifest FIRST, then same failure sets; different manifest → VOID.

# --------------------------------------------------------------------------- #
# GC ATTRIBUTION — turning a timing-dependent unraisable into a named one
#
# `BaseSubprocessTransport.__del__` calls `self._loop.call_soon(...)`. When the
# transport outlives its loop, that raises `RuntimeError: Event loop is closed`
# from inside a finaliser — an UNRAISABLE exception. pytest reports it as a
# PytestUnraisableExceptionWarning attributed to whichever test was running at
# GC time, which is usually NOT the test that created the transport.
#
# That is why the count swings 0-5 per CI run with no code change: it is
# garbage-collection timing, nothing else. It also means the failure-level
# annotations it produces land on innocent tests, which makes "nothing else
# moved" unprovable by inspection on any CI receipt this repo produces.
#
# Forcing a collection at the END OF EVERY TEST removes the timing variable:
# the finaliser runs while pytest still has the owning test on the stack, so
# the warning names its owner. Function-scoped rather than session-scoped on
# purpose — a single collect at session end is deterministic too, but it
# attributes everything to the last test and names nothing.
# --------------------------------------------------------------------------- #


@pytest.fixture(autouse=True)
def _gc_attribution(request):
    yield
    if request.config.getoption("--gc-attribute", default=False):
        import gc

        gc.collect()


# --------------------------------------------------------------------------- #
# BACKGROUND TASK MANAGERS — drained centrally, so no test has to remember
#
# `BackgroundTaskManager` spawns a real subprocess and an `asyncio.create_task`
# waiter per task. A manager that is not shut down leaves its subprocess
# transport alive when the test's event loop closes; the GC finalises it later,
# `BaseSubprocessTransport.__del__` calls `self._loop.call_soon(...)` on a
# closed loop, and that raises `RuntimeError: Event loop is closed` from inside
# a finaliser.
#
# pytest attributes that to whichever test was running when GC fired — almost
# never the one that leaked it — so it reads as a 0-to-5-per-run flake and puts
# failure-level annotations on innocent CI jobs.
#
# WHY THIS IS IN conftest AND KEYED ON A REGISTRY
# ------------------------------------------------
# The first fix was a fixture inside tests/test_tasks.py. It worked, and it was
# the wrong shape: 25 more construction sites across 5 other files did not have
# it, and site 26 would not either. Draining `tasks.manager.live_managers()` —
# a WeakSet every manager joins in `__init__` — means a new test cannot opt out
# by omission, because there is nothing to opt into.
#
# ASYNC on purpose. A sync fixture's teardown runs AFTER pytest-asyncio has
# closed the test's loop, so the reap would target transports bound to a dead
# loop and change nothing. That is measured, not assumed: the sync version of
# this fixture left the failure exactly where it was.
#
# ⚠ It therefore CANNOT reach a test that calls `asyncio.run()` per call — the
# loop is gone before teardown starts. Those sites are converted to
# `pytest.mark.asyncio` instead; `tests/test_no_leaked_task_managers.py` is the
# guard that keeps them converted.
# --------------------------------------------------------------------------- #


@pytest_asyncio.fixture(autouse=True)
async def _drain_task_managers(monkeypatch, request):
    """Shut down every BackgroundTaskManager a test constructs.

    ⚠ HOLDS STRONG REFERENCES, and that is the whole trick. The obvious
    implementation — iterate ``tasks.manager.live_managers()`` at teardown —
    DOES NOT WORK, and fails silently: that registry is a WeakSet, a manager
    created as a test-local is collected when the test's frame is freed, and
    collection happens BEFORE fixture teardown runs. Measured: 8 of 12 managers
    in test_tasks.py escaped a WeakSet-based drain while it reported success.
    Collection is also precisely what raises "Event loop is closed", so the
    weak registry loses exactly the managers that matter.

    Wrapping the constructor keeps each one alive until this fixture has
    drained it. Autouse and constructor-level rather than per-test, because 25
    construction sites across 5 files did not remember and site 26 would not
    either.

    ASYNC on purpose. A sync fixture's teardown runs AFTER pytest-asyncio has
    closed the test's loop, so the reap would target transports bound to a dead
    loop and change nothing — measured, not assumed.
    """
    # One test needs to leak a manager ON PURPOSE, to prove the leak DETECTOR
    # works. Holding a strong reference to it would stop it being collected and
    # the detector's own test could never pass — the guard defeating its own
    # precondition. Explicit marker, not a name check, so it cannot be opted
    # into by accident.
    if request.node.get_closest_marker("no_manager_drain"):
        yield
        return
    try:
        import prometheus.tasks.manager as _m
    except Exception:  # pragma: no cover - import failure is not ours to mask
        yield
        return

    built: list = []
    real_init = _m.BackgroundTaskManager.__init__

    def _tracking_init(self, *a, **kw):
        real_init(self, *a, **kw)
        built.append(self)

    monkeypatch.setattr(_m.BackgroundTaskManager, "__init__", _tracking_init)
    yield
    for mgr in built:
        try:
            await mgr.shutdown()
        except Exception:  # noqa: BLE001
            # Teardown is the last thing that runs: one manager failing to
            # drain must not stop the rest, nor mask the test's own result.
            pass


def pytest_addoption(parser: pytest.Parser) -> None:
    parser.addoption(
        "--gate-manifest",
        action="store",
        default=None,
        metavar="PATH",
        help=(
            "write this run's gate manifest (JSON) to PATH, so a later run can "
            "be compared against it with scripts/compare_gate_manifests.py. "
            "The manifest records the host-state probes that decided which "
            "tests ran vs skipped; two runs are only comparable when their "
            "manifest hashes match."
        ),
    )


    parser.addoption(
        "--gc-attribute",
        action="store_true",
        default=False,
        help=(
            "force a gc.collect() after every test, so an unraisable "
            "exception from a finaliser is attributed to the test that "
            "CREATED the object rather than to whichever test happened to be "
            "running when GC fired. Off by default because it costs real time "
            "over 8k tests; turn it on to hunt a nondeterministic "
            "'Event loop is closed' and it becomes deterministic."
        ),
    )


def pytest_sessionstart(session: pytest.Session) -> None:
    """Probe the gates ONCE, before collection, and say what they returned.

    Before collection, because the `skipif` markers that consume these verdicts
    are evaluated as test modules are imported — printing afterwards would
    report a state that had already been superseded by the skips it explains.
    """
    session.config._gate_manifest = gate_manifest.as_dict()

    path = session.config.getoption("--gate-manifest", default=None)
    if path:
        gate_manifest.write_manifest(path)


def pytest_report_header(config: pytest.Config) -> str:
    """The manifest at the top of every run, not only when it is asked for."""
    manifest = getattr(config, "_gate_manifest", None)
    if manifest is None:  # pragma: no cover - sessionstart always runs first
        return ""
    return gate_manifest.render(manifest)


def pytest_terminal_summary(terminalreporter, exitstatus, config: pytest.Config) -> None:
    """Repeat the manifest in the summary, and catch a gate that flipped mid-run.

    Repeated because the summary is the part of the output that gets quoted into
    an issue or a PR — a verdict without the state that produced it is how an
    unearned "no regression" gets written down.

    The floor gates are re-probed here, and if a verdict CHANGED during the run
    the summary says so loudly: the manifest at the top would then be a record
    of what the gates were before collection, not of what they were while the
    tests ran, and printing it unqualified would be a lie of exactly the kind
    this exists to prevent.
    """
    manifest = getattr(config, "_gate_manifest", None)
    if manifest is None:  # pragma: no cover
        return

    terminalreporter.write_sep("=", "GATE MANIFEST — what gated this run")
    terminalreporter.line(gate_manifest.render(manifest))

    now = {g.name: g.value for g in gate_manifest.collect_gates()}
    before = {n: g["value"] for n, g in manifest["gates"].items()}
    flipped = {n: (before.get(n), now.get(n)) for n in before if before.get(n) != now.get(n)}
    if flipped:
        terminalreporter.write_sep("!", "GATE STATE CHANGED DURING THIS RUN")
        for name, (was, is_now) in sorted(flipped.items()):
            terminalreporter.line(f"  {name}: {was} → {is_now}")
        terminalreporter.line(
            "  The manifest above records the gates as they were BEFORE "
            "collection. Tests collected after a flip were gated by the NEW "
            "state, so this run's composition is not faithfully described by "
            "either manifest and it is NOT comparable to any other run."
        )

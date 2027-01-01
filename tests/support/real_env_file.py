"""Keep tests off the real Prometheus env file, even in a cleared environment.

conftest points ``PROMETHEUS_ENV_FILE``, the config folder and the data folder at a per-test temporary folder, so
``get_env_file_path()`` names a stand-in. A test that clears the whole environment, ``patch.dict(os.environ, {},
clear=True)``, removes that override and ``HOME`` with it. ``Path.home()`` then comes from the password database,
which is the account's real home folder, and the env file it names is the real ``~/.config/prometheus/env`` of
whoever runs the suite, with every provider key they have set. ``Doctor._check_cloud_keys`` and
``read_key_variable`` read it, so what a test saw depended on the machine it ran on.

:func:`cleared_environ` is the cleared environment those tests want, without the leak: only the variables the test
names, plus ``HOME`` in a temporary folder and conftest's three isolation variables.

:func:`install` is the guard behind it. For the rest of the session, opening the real env file raises
:class:`RealEnvFileReached` before anything is opened, and so does ``get_env_file_path()`` while a test runs if it
names that file. Each is recorded, and conftest fails the test that did it. The guard compares paths; it never
opens, reads or stats the file. It does not reach child processes, which have their own interpreter.
"""

from __future__ import annotations

import functools
import os
import sys
from collections.abc import Callable, Iterator, Mapping
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch

#: conftest's per-test isolation variables. A cleared environment keeps them, so the code under test still finds
#: its config, data and env file in the test's own temporary folders.
ISOLATION_VARIABLES = ("PROMETHEUS_CONFIG_DIR", "PROMETHEUS_ENV_FILE", "PROMETHEUS_DATA_DIR")


@contextmanager
def cleared_environ(home: Path, env: Mapping[str, str] | None = None) -> Iterator[None]:
    """``os.environ`` holding only *env*, ``HOME`` = *home* and conftest's isolation variables, restored after.

    What ``patch.dict(os.environ, env, clear=True)`` was for, without handing ``Path.home()`` to the password
    database. ``XDG_CONFIG_HOME`` stays unset, so it resolves under *home* as well.
    """
    home.mkdir(parents=True, exist_ok=True)
    kept = {name: os.environ[name] for name in ISOLATION_VARIABLES if name in os.environ}
    with patch.dict(os.environ, {**kept, "HOME": str(home), **(env or {})}, clear=True):
        yield


class RealEnvFileReached(PermissionError):
    """Raised instead of opening the real env file, or naming it, from a test.

    A ``PermissionError``, so code that handles an unreadable env file (``read_key_variable``) goes on as it would;
    conftest still fails the test from the record.
    """


_protected: set[str] = set()
_names: frozenset[str] = frozenset()  # their file names: the cheap test, before a path is resolved
_reached: list[str] = []
_in_test = False
_installed = False


def _account_home() -> str | None:
    """The home folder ``Path.home()`` falls back to once ``HOME`` is gone."""
    try:
        import pwd
    except ImportError:  # pragma: no cover - not a POSIX host
        return None
    try:
        return pwd.getpwuid(os.getuid()).pw_dir
    except KeyError:  # pragma: no cover - a uid with no passwd entry
        return None


def real_env_files(environ: Mapping[str, str] | None = None) -> frozenset[str]:
    """The env files a test must never reach, as real paths.

    The one under the account's home folder, where ``Path.home()`` goes once ``HOME`` is cleared, and the ones the
    environment the suite started in names: its ``HOME``, ``XDG_CONFIG_HOME`` and ``PROMETHEUS_ENV_FILE``.
    """
    environ = os.environ if environ is None else environ
    homes = {home for home in (_account_home(), environ.get("HOME")) if home}
    candidates = [os.path.join(home, ".config", "prometheus", "env") for home in homes]
    if environ.get("XDG_CONFIG_HOME"):
        candidates.append(os.path.join(environ["XDG_CONFIG_HOME"], "prometheus", "env"))
    if environ.get("PROMETHEUS_ENV_FILE"):
        candidates.append(environ["PROMETHEUS_ENV_FILE"])
    return frozenset(os.path.realpath(os.path.expanduser(candidate)) for candidate in candidates)


def _refuse(what: str, path: str) -> None:
    _reached.append(f"{what} {path}")
    raise RealEnvFileReached(
        f"a test {what} the real Prometheus env file ({path}). Tests use stand-ins only: clear the environment "
        "with the cleared_env fixture (tests/support/real_env_file.py), which keeps HOME in a temporary folder."
    )


def _is_protected(path: str) -> bool:
    if os.path.basename(path) not in _names:
        return False
    try:
        return os.path.realpath(path) in _protected
    except OSError:  # a relative path in a working folder that is gone: not one of them
        return False


def _audit(event: str, args: tuple[object, ...]) -> None:
    # Runs for every audited event in the process for the rest of the session: return at once unless it opens.
    if event != "open" or not args:
        return
    target = args[0]
    if target is None or isinstance(target, int):
        return
    try:
        path = os.fsdecode(target)  # type: ignore[arg-type]
    except TypeError:
        return
    if _is_protected(path):
        _refuse("opened", path)


def _guarded(resolve: Callable[[], Path]) -> Callable[[], Path]:
    @functools.wraps(resolve)
    def get_env_file_path() -> Path:
        path = resolve()
        if _in_test and _is_protected(os.fspath(path)):
            _refuse("resolved", os.fspath(path))
        return path

    return get_env_file_path


def install() -> None:
    """Start the guard for the rest of the session (an audit hook cannot be removed). Call once, before any test."""
    global _installed, _names
    if _installed:
        return
    _installed = True
    _protected.update(real_env_files())
    _names = frozenset(os.path.basename(path) for path in _protected)
    sys.addaudithook(_audit)

    from prometheus.config import env_file

    original = env_file.get_env_file_path
    guarded = _guarded(original)
    # Modules that imported it by name before now (``from prometheus.config.env_file import get_env_file_path``)
    # hold their own reference; every later import gets the guarded one from the module.
    for module in list(sys.modules.values()):
        namespace = getattr(module, "__dict__", None)  # not getattr(module, name): a lazy module would import
        if isinstance(namespace, dict) and namespace.get("get_env_file_path") is original:
            namespace["get_env_file_path"] = guarded


@contextmanager
def protecting(path: Path) -> Iterator[None]:
    """Treat *path* as a real env file too, for the guard's own tests: they prove it on a stand-in, never the file."""
    global _names
    real = os.path.realpath(path)
    added = real not in _protected
    saved_names = _names
    _protected.add(real)
    _names = _names | {os.path.basename(real)}
    try:
        yield
    finally:
        if added:
            _protected.discard(real)
        _names = saved_names


def start_test() -> None:
    """Begin a test: the resolution check is on until :func:`end_test`."""
    global _in_test
    _in_test = True


def end_test() -> list[str]:
    """End a test: returns what it reached, and turns the resolution check off until the next one."""
    global _in_test
    _in_test = False
    return take_reached()


def take_reached() -> list[str]:
    """What was reached since the last call, cleared."""
    reached = list(_reached)
    _reached.clear()
    return reached

"""A test that clears the environment never reaches the real ``~/.config/prometheus/env``.

``patch.dict(os.environ, {}, clear=True)`` dropped conftest's ``PROMETHEUS_ENV_FILE`` and ``HOME`` with it, so
``Path.home()`` came from the password database and the doctor's cloud-keys row read the real env file of whoever ran
the suite: ``TestDoctorCloudKeys`` failed on a Mac with keys set. ``cleared_env`` is the cleared environment without
that, and tests/support/real_env_file.py is the guard that fails a test which still gets there.

These tests prove the guard on stand-in files it is told to protect, and on path resolution, which opens nothing: a
broken guard cannot make them read the real file.
"""

from __future__ import annotations

import os
import re
from pathlib import Path
from unittest.mock import patch

import pytest

from prometheus.config import env_file
from tests.support import real_env_file
from tests.support.real_env_file import RealEnvFileReached

_TESTS = Path(__file__).resolve().parent


def test_a_cleared_environment_keeps_home_and_the_env_file_in_the_test_folder(cleared_env, tmp_path):
    with cleared_env({"STAND_IN_KEY": "stand-in"}):
        assert set(os.environ) == {"STAND_IN_KEY", "HOME", *real_env_file.ISOLATION_VARIABLES}
        assert Path.home() == tmp_path / "home"
        assert env_file.get_env_file_path().is_relative_to(tmp_path)
        # Without conftest's override the default is under the temporary home, never the account's.
        del os.environ["PROMETHEUS_ENV_FILE"]
        assert env_file.get_env_file_path() == tmp_path / "home" / ".config" / "prometheus" / "env"
    assert "STAND_IN_KEY" not in os.environ
    assert os.environ["HOME"] != str(tmp_path / "home")


def test_the_doctor_reads_the_test_s_own_env_file_in_a_cleared_environment(cleared_env):
    from prometheus.infra.doctor import Doctor

    Path(os.environ["PROMETHEUS_ENV_FILE"]).write_text("MOONSHOT_API_KEY=stand-in-value\n", encoding="utf-8")
    with cleared_env():
        message = Doctor({})._check_cloud_keys().message
    assert "Kimi set" in message
    assert "DeepSeek not set" in message
    assert "stand-in-value" not in message


def test_a_bare_clear_names_the_real_env_file_and_the_guard_refuses_it():
    """The leak itself: with HOME gone, get_env_file_path() names the account's real env file. It only names it."""
    with patch.dict(os.environ, {}, clear=True):
        with pytest.raises(RealEnvFileReached):
            env_file.get_env_file_path()
    reached = real_env_file.take_reached()  # taken, so this test is not failed for what it set out to do
    assert len(reached) == 1
    what, path = reached[0].split(" ", 1)
    assert what == "resolved"
    assert os.path.realpath(path) in real_env_file.real_env_files()


def test_a_refusal_the_code_under_test_catches_is_still_recorded(tmp_path):
    """read_key_variable treats an unreadable env file as no key; the record is what fails the test."""
    from prometheus.providers.registry import read_key_variable

    stand_in = tmp_path / ".config" / "prometheus" / "env"
    stand_in.parent.mkdir(parents=True)
    stand_in.write_text("STAND_IN_KEY=stand-in-value\n", encoding="utf-8")
    with real_env_file.protecting(stand_in), patch.dict(os.environ, {"HOME": str(tmp_path)}, clear=True):
        assert read_key_variable("STAND_IN_KEY") == ""
    assert real_env_file.take_reached() == [f"resolved {stand_in}"]


def test_opening_a_protected_env_file_is_refused_before_it_is_opened(tmp_path, monkeypatch):
    stand_in = tmp_path / "env"
    stand_in.write_text("STAND_IN_KEY=stand-in-value\n", encoding="utf-8")
    monkeypatch.chdir(tmp_path)
    with real_env_file.protecting(stand_in):
        with pytest.raises(RealEnvFileReached):
            stand_in.read_text(encoding="utf-8")
        with pytest.raises(RealEnvFileReached):
            os.open(stand_in, os.O_RDONLY)
        with pytest.raises(RealEnvFileReached), open("env", encoding="utf-8"):  # relative: resolved, then compared
            pass
        with pytest.raises(RealEnvFileReached):
            env_file.parse_env_file(stand_in)  # a path passed in is not resolved; opening it is what is refused
    assert real_env_file.take_reached() == [
        f"opened {stand_in}", f"opened {stand_in}", "opened env", f"opened {stand_in}",
    ]
    # Protection ends with the block: the stand-in reads normally again.
    assert env_file.parse_env_file(stand_in) == {"STAND_IN_KEY": "stand-in-value"}


def test_the_protected_files_are_the_account_home_s_and_the_starting_environment_s(tmp_path):
    import pwd

    account_home = pwd.getpwuid(os.getuid()).pw_dir
    assert os.path.realpath(os.path.join(account_home, ".config", "prometheus", "env")) in (
        real_env_file.real_env_files({})
    )
    named = real_env_file.real_env_files({
        "HOME": str(tmp_path / "h"),
        "XDG_CONFIG_HOME": str(tmp_path / "x"),
        "PROMETHEUS_ENV_FILE": str(tmp_path / "e" / "prometheus.env"),
    })
    for path in (tmp_path / "h" / ".config" / "prometheus" / "env", tmp_path / "x" / "prometheus" / "env",
                 tmp_path / "e" / "prometheus.env"):
        assert os.path.realpath(path) in named


_BARE_CLEAR = re.compile(r"patch\.dict\(\s*[\"']?os\.environ[\"']?\s*,[^)]*clear\s*=\s*True")


def test_no_test_clears_the_environment_without_the_fixture():
    """The guard catches a cleared test that reaches the file; this catches one whose code only does not yet."""
    offenders = [
        f"{path.relative_to(_TESTS)}:{text.count(chr(10), 0, match.start()) + 1}"
        for path in sorted(_TESTS.rglob("test_*.py"))
        for text in [path.read_text(encoding="utf-8")]
        for match in _BARE_CLEAR.finditer(text)
        if path.name != Path(__file__).name
    ]
    assert offenders == [], (
        "these tests clear os.environ with patch.dict(..., clear=True), which drops HOME: use the cleared_env "
        f"fixture (tests/conftest.py) instead: {offenders}"
    )

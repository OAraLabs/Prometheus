"""The Mac shell floor refuses mounting over what it denies writing.

Seatbelt's write denies are by path. A mount replaces what is AT a path without writing under it: measured, from the
agent's shell, ``hdiutil attach -mountpoint`` put an image of the shell's own over a write-denied folder. Every
Seatbelt profile the daemon generates for code it does not control now denies ``file-mount``, the Mach services
that mount on a caller's behalf (traced, not guessed), the programs that only mount, and the IPC routes that start
a process outside the floor. The boot probe tries each mount route; the daemon records each denied folder's device
after the probe and reports one that becomes a mount point.
"""

from __future__ import annotations

import logging
import os
import subprocess
import sys
from pathlib import Path

import pytest

from prometheus.cli import doctor
from prometheus.permissions import confinement as C

MAC = sys.platform == "darwin"
live = pytest.mark.skipif(not MAC or not os.path.exists(C.SANDBOX_EXEC), reason="Seatbelt is macOS")


def _profiles(tmp_path: Path) -> dict[str, str]:
    return {
        "agent shell": C.seatbelt_profile(tmp_path),
        "outside agent": C.outside_agent_seatbelt_profile(writable=[tmp_path / "w"], home=tmp_path),
    }


@pytest.mark.parametrize("which", ["agent shell", "outside agent"])
def test_every_generated_profile_denies_mounting_and_the_ipc_routes(tmp_path, which):
    profile = _profiles(tmp_path)[which]
    assert "(deny file-mount file-mount-update)" in profile
    for name in C.SEATBELT_MOUNT_SERVICES:
        assert f'(global-name "{name}")' in profile
    for rule in ("(deny lsopen)", "(deny appleevent-send)", "(deny job-creation)", "(deny process-exec"):
        assert rule in profile
    assert '(literal "/usr/bin/hdiutil")' in profile and '(literal "/usr/sbin/diskutil")' in profile


def test_the_services_denied_are_the_traced_ones():
    # Traced 2026-12-15 on macOS 15: each of these alone stops hdiutil attach or diskutil mount. Adding a name
    # here without a trace is a guess; removing one reopens a route. storagekitd is left out on purpose: denying
    # it makes diskutil hang rather than fail.
    assert C.SEATBELT_MOUNT_SERVICES == (
        "com.apple.DiskArbitration.diskarbitrationd",
        "com.apple.system.hdiejectd.xpc",
        "com.apple.system.hdiejectd",
    )
    assert "storagekitd" not in "".join(C.SEATBELT_ESCAPE_DENIES)


@live
def test_live_the_boot_probe_refuses_every_mount_route_and_leaves_nothing():
    ok, detail = C._probe_seatbelt()
    assert ok, detail
    assert C.seatbelt_mount_state == "refused", detail
    assert "mounting over a denied folder refused" in detail
    assert "prometheus-read-floor" not in subprocess.run(["/sbin/mount"], capture_output=True, text=True).stdout
    assert "probe.dmg" not in subprocess.run(["/usr/bin/hdiutil", "info"], capture_output=True, text=True).stdout


def _layers(monkeypatch, **off: bool) -> None:
    monkeypatch.setattr(C, "SEATBELT_ESCAPE_DENIES", C.seatbelt_escape_denies(**{k: False for k in off}))


@live
def test_live_without_the_denies_the_probe_sees_the_mount_and_cleans_up(monkeypatch):
    """The probe is not passing for another reason: with the mount rules gone, hdiutil mounts and the probe fails."""
    _layers(monkeypatch, mount=True, mount_services=True, programs=True)
    ok, detail = C._probe_seatbelt()
    assert not ok and "mount" in detail
    assert C.seatbelt_mount_state == "mounted"
    assert "prometheus-read-floor" not in subprocess.run(["/sbin/mount"], capture_output=True, text=True).stdout
    assert "probe.dmg" not in subprocess.run(["/usr/bin/hdiutil", "info"], capture_output=True, text=True).stdout


@live
@pytest.mark.parametrize("off, what", [
    ({"mount": True}, "the service and program denies, without file-mount"),
    ({"mount_services": True, "programs": True}, "the file-mount deny alone"),
    ({"programs": True}, "without the program denies"),
])
def test_live_the_layers_that_remain_still_refuse(monkeypatch, off, what):
    _layers(monkeypatch, **off)
    ok, detail = C._probe_seatbelt()
    if off == {"mount": True}:
        # Measured: without file-mount a plain user's mount() of devfs succeeds, so that route needs file-mount.
        assert not ok and "mount()" in detail, f"{what}: {detail}"
    else:
        assert ok and C.seatbelt_mount_state == "refused", f"{what}: {detail}"
    assert "prometheus-read-floor" not in subprocess.run(["/sbin/mount"], capture_output=True, text=True).stdout


def _home_with_denied_folders(tmp_path: Path) -> Path:
    home = tmp_path / "home"
    (home / "Library" / "LaunchAgents").mkdir(parents=True)
    (home / ".config" / "prometheus").mkdir(parents=True)
    (home / ".ssh").mkdir()
    return home


def test_mount_watch_lists_the_denied_folders_below_home_and_never_home(tmp_path):
    home = _home_with_denied_folders(tmp_path)
    paths = C.mount_watch_paths(home)
    real = os.path.realpath(home)
    assert os.path.join(real, "Library", "LaunchAgents") in paths
    assert os.path.join(real, ".config", "prometheus") in paths
    assert os.path.join(real, ".ssh") in paths
    assert real not in paths
    assert not any(real.startswith(p + os.sep) for p in paths), "nothing above the home"


def test_a_device_change_since_boot_is_reported_once(tmp_path, monkeypatch, caplog):
    home = _home_with_denied_folders(tmp_path)
    monkeypatch.setattr(C, "_mount_baseline", {})
    monkeypatch.setattr(C, "_mount_reported", set())
    assert C.record_mount_baseline(home) == []
    assert C.mounts_over_denied(home) == []
    agents = os.path.join(os.path.realpath(home), "Library", "LaunchAgents")
    real_stat = os.stat

    class _St:
        def __init__(self, st):
            self._st = st

        def __getattr__(self, name):
            return self._st.st_dev + 1 if name == "st_dev" else getattr(self._st, name)

    monkeypatch.setattr(C.os, "stat", lambda p, *a, **k: _St(real_stat(p)) if p == agents else real_stat(p, *a, **k))
    assert C.mounts_over_denied(home) == [agents]
    monkeypatch.setattr(C, "mount_watch_paths", lambda h=None: [agents])
    assert C.mount_changes_since_boot() == [agents]
    with caplog.at_level(logging.WARNING, logger=C.logger.name):
        C._report_mounts()
        C._report_mounts()
    hits = [r for r in caplog.records if "MOUNT POINT" in r.getMessage()]
    assert len(hits) == 1 and hits[0].levelno == logging.ERROR


def test_a_mount_point_already_there_at_boot_is_a_warning(tmp_path, monkeypatch, caplog):
    home = _home_with_denied_folders(tmp_path)
    monkeypatch.setattr(C, "_mount_baseline", {})
    monkeypatch.setattr(C, "_mount_reported", set())
    agents = os.path.join(os.path.realpath(home), "Library", "LaunchAgents")
    monkeypatch.setattr(C.os.path, "ismount", lambda p: p == agents)
    assert C.record_mount_baseline(home) == [agents]
    monkeypatch.setattr(C, "mount_watch_paths", lambda h=None: [agents])
    monkeypatch.setattr(C, "_mount_reported", set())
    with caplog.at_level(logging.WARNING, logger=C.logger.name):
        C._report_mounts()
    recs = [r for r in caplog.records if agents in r.getMessage()]
    assert recs and all(r.levelno == logging.WARNING for r in recs)


def test_a_config_folder_outside_home_has_its_parents_watched(tmp_path, monkeypatch):
    home = _home_with_denied_folders(tmp_path)
    cfg = tmp_path / "elsewhere" / "deep" / "cfg"
    cfg.mkdir(parents=True)
    monkeypatch.setattr(C, "_config_dirs", lambda h: [str(Path(os.path.realpath(cfg)))])
    paths = C.mount_watch_paths(home)
    real = os.path.realpath(tmp_path)
    assert os.path.join(real, "elsewhere", "deep", "cfg") in paths
    assert os.path.join(real, "elsewhere", "deep") in paths and os.path.join(real, "elsewhere") in paths
    real_home = os.path.realpath(home)
    assert not any(real_home.startswith(p + os.sep) for p in paths), "never the folders above the home"


def test_a_mount_point_without_a_baseline_is_found(tmp_path, monkeypatch):
    """Another process (the doctor) has no boot record: a mount point below the home is still found."""
    home = _home_with_denied_folders(tmp_path)
    monkeypatch.setattr(C, "_mount_baseline", {})
    agents = os.path.join(os.path.realpath(home), "Library", "LaunchAgents")
    monkeypatch.setattr(C.os.path, "ismount", lambda p: p == agents)
    assert C.mounts_over_denied(home) == [agents]


def test_the_doctor_row_is_an_error_naming_the_folder(tmp_path, monkeypatch):
    monkeypatch.setattr(C, "mounts_over_denied", lambda home=None: ["/Users/x/Library/LaunchAgents"])
    row = doctor.check_mounts_over_denied()
    # A warning: a folder kept on its own volume on purpose is a mount point too.
    assert row.status == "warning" and "LaunchAgents" in row.message and row.fix
    monkeypatch.setattr(C, "mounts_over_denied", lambda home=None: [])
    assert doctor.check_mounts_over_denied().status == "ok"


@live
def test_live_a_real_mount_over_a_watched_folder_is_found(tmp_path):
    """Outside any profile, mount an image over a folder of a scratch home and check the daemon side sees it."""
    home = _home_with_denied_folders(tmp_path)
    target = os.path.join(os.path.realpath(home), "Library", "LaunchAgents")
    src = tmp_path / "src"
    src.mkdir()
    (src / "x").write_text("x\n")
    image = tmp_path / "t.dmg"
    subprocess.run(["/usr/bin/hdiutil", "create", "-quiet", "-srcfolder", str(src), "-format", "UDRW", "-fs",
                    "HFS+", str(image)], check=True, timeout=60)
    C._mount_baseline.clear()
    C.record_mount_baseline(home)
    try:
        subprocess.run(["/usr/bin/hdiutil", "attach", "-nobrowse", "-noverify", "-mountpoint", target, str(image)],
                       check=True, capture_output=True, timeout=60)
        assert target in C.mounts_over_denied(home)
    finally:
        subprocess.run(["/usr/bin/hdiutil", "detach", "-force", target], capture_output=True, timeout=60)
        C._mount_baseline.clear()
    assert not os.path.ismount(target)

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
import time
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


def _own_probe_image(monkeypatch) -> list[Path]:
    """Record the disk image THIS test's probe makes, so a leak is judged by its own image, not by any other run's."""
    images: list[Path] = []
    real = C._probe_seatbelt_mount

    def spy(home: Path, profile: str) -> tuple[str, str]:
        images.append(home / "mount-probe" / "probe.dmg")
        return real(home, profile)

    monkeypatch.setattr(C, "_probe_seatbelt_mount", spy)
    return images


def _assert_detached(images: list[Path]) -> None:
    assert images, "the mount probe did not run"
    for image in images:
        assert C.attached_image_devices(image) == [], f"{image} is still attached"


@live
def test_live_the_boot_probe_refuses_every_mount_route_and_leaves_nothing(monkeypatch):
    images = _own_probe_image(monkeypatch)
    ok, detail = C._probe_seatbelt()
    assert ok, detail
    assert C.seatbelt_mount_state == "refused", detail
    assert "mounting over a denied folder refused" in detail
    assert "diskutil not measured" not in detail
    assert "prometheus-read-floor" not in subprocess.run(["/sbin/mount"], capture_output=True, text=True).stdout
    _assert_detached(images)


def _layers(monkeypatch, **off: bool) -> None:
    monkeypatch.setattr(C, "SEATBELT_ESCAPE_DENIES", C.seatbelt_escape_denies(**{k: False for k in off}))


@live
def test_live_an_image_the_attach_output_did_not_name_is_still_detached(monkeypatch):
    """The CI leak (2026-12-18): the probe's own lookup of the attached device comes back empty, and the image must
    still be found by its path and detached."""
    real, calls = C._image_devices, {"n": 0}

    def first_lookup_fails(entities):
        calls["n"] += 1
        return ("", "") if calls["n"] == 1 else real(entities)

    monkeypatch.setattr(C, "_image_devices", first_lookup_fails)
    images = _own_probe_image(monkeypatch)
    ok, detail = C._probe_seatbelt()
    assert ok and "diskutil not measured" in detail, detail
    _assert_detached(images)


@live
def test_live_without_the_denies_the_probe_sees_the_mount_and_cleans_up(monkeypatch):
    """The probe is not passing for another reason: with the mount rules gone, hdiutil mounts and the probe fails."""
    _layers(monkeypatch, mount=True, mount_services=True, programs=True)
    images = _own_probe_image(monkeypatch)
    ok, detail = C._probe_seatbelt()
    assert not ok and "mount" in detail
    assert C.seatbelt_mount_state == "mounted"
    assert "prometheus-read-floor" not in subprocess.run(["/sbin/mount"], capture_output=True, text=True).stdout
    _assert_detached(images)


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


def _make_image(src: Path, image: Path, attempts: int = 3) -> None:
    """Make the test's disk image, outside any profile. ``hdiutil create`` can fail for a moment on a GitHub macOS
    runner ("Resource busy"); main 031b6414 failed here once with the same tree green on its PR. Try again after a
    short wait, and fail with hdiutil's own message (``-quiet`` would hide it) if it never succeeds."""
    out = ""
    for attempt in range(attempts):
        image.unlink(missing_ok=True)
        made = subprocess.run(["/usr/bin/hdiutil", "create", "-srcfolder", str(src), "-format", "UDRW", "-fs",
                               "HFS+", str(image)], capture_output=True, text=True, timeout=60)
        if made.returncode == 0 and image.exists():
            return
        out = (made.stderr or made.stdout).strip()
        if attempt + 1 < attempts:
            time.sleep(2 * (attempt + 1))
    pytest.fail(f"hdiutil create failed {attempts} times; last output: {out or '(none)'}")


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
    _make_image(src, image)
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


# The probe's device lookup and cleanup, without a Mac: hdiutil names an HFS+ partition ``Apple_HFS`` in ``attach``
# output and by its GUID in ``info`` output (both seen on macOS 15.6); a GitHub macOS 15 runner left the probe's image
# attached (2026-12-18), so the lookup must take either spelling and the cleanup must not depend on it.
_HFS_GUID = "48465300-0000-11AA-AA11-00306543ECAC"


@pytest.mark.parametrize("hint", ["Apple_HFS", _HFS_GUID])
def test_the_image_devices_are_found_in_either_spelling(hint):
    entities = [{"dev-entry": "/dev/disk5", "content-hint": "GUID_partition_scheme"},
                {"dev-entry": "/dev/disk5s1", "content-hint": hint}]
    assert C._image_devices(entities) == ("/dev/disk5", "/dev/disk5s1")


def test_an_unhinted_single_partition_is_still_found_and_nothing_is_guessed_among_several():
    one = [{"dev-entry": "/dev/disk7"}, {"dev-entry": "/dev/disk7s1", "content-hint": "something-new"}]
    assert C._image_devices(one) == ("/dev/disk7", "/dev/disk7s1")
    two = [{"dev-entry": "/dev/disk7"}, {"dev-entry": "/dev/disk7s1"}, {"dev-entry": "/dev/disk7s2"}]
    assert C._image_devices(two) == ("/dev/disk7", "")
    assert C._image_devices([]) == ("", "")


def _hdiutil_info(monkeypatch, images: list[dict]) -> None:
    import plistlib

    def run(argv, **kw):
        assert argv[:3] == ["/usr/bin/hdiutil", "info", "-plist"]
        return subprocess.CompletedProcess(argv, 0, plistlib.dumps({"images": images}), b"")

    monkeypatch.setattr(C.subprocess, "run", run)


def test_attached_image_devices_matches_only_this_image(tmp_path, monkeypatch):
    mine, other = tmp_path / "mine" / "probe.dmg", tmp_path / "other" / "probe.dmg"
    _hdiutil_info(monkeypatch, [
        {"image-path": str(other), "system-entities": [{"dev-entry": "/dev/disk4"}, {"dev-entry": "/dev/disk4s1"}]},
        {"image-path": str(mine), "system-entities": [{"dev-entry": "/dev/disk5"},
                                                      {"dev-entry": "/dev/disk5s1", "content-hint": _HFS_GUID}]},
    ])
    assert C.attached_image_devices(mine) == ["/dev/disk5"]
    assert C.attached_image_devices(tmp_path / "none.dmg") == []


def test_attached_image_devices_is_none_when_hdiutil_info_cannot_be_read(tmp_path, monkeypatch):
    def run(argv, **kw):
        return subprocess.CompletedProcess(argv, 1, b"", b"hdiutil: info failed")

    monkeypatch.setattr(C.subprocess, "run", run)
    assert C.attached_image_devices(tmp_path / "probe.dmg") is None


def test_detach_retries_plainly_then_forces_and_reports_whether_it_is_gone(monkeypatch):
    calls: list[list[str]] = []
    gone_after = {"n": 3}

    def run(argv, **kw):
        calls.append(argv)
        return subprocess.CompletedProcess(argv, 0 if len(calls) >= gone_after["n"] else 16, b"", b"")

    monkeypatch.setattr(C.subprocess, "run", run)
    monkeypatch.setattr(C, "_attached", lambda target: len(calls) < gone_after["n"])
    monkeypatch.setattr(C.time, "sleep", lambda s: None)
    assert C._detach("/dev/disk9", tries=4) is True
    assert calls == [["/usr/bin/hdiutil", "detach", "/dev/disk9"]] * 3  # gone on the third plain try, no -force

    calls.clear()
    gone_after["n"] = 99
    assert C._detach("/dev/disk9", tries=3) is False
    assert calls[:2] == [["/usr/bin/hdiutil", "detach", "/dev/disk9"]] * 2
    assert calls[2] == ["/usr/bin/hdiutil", "detach", "-force", "/dev/disk9"]  # -force only as the last resort


def test_a_leftover_probe_image_is_logged(tmp_path, monkeypatch, caplog):
    image = tmp_path / "probe.dmg"
    monkeypatch.setattr(C, "attached_image_devices", lambda img: ["/dev/disk6"])
    monkeypatch.setattr(C, "_detach", lambda target, **kw: False)
    with caplog.at_level(logging.WARNING, logger=C.__name__):
        C._detach_image(image)
    assert "still attached as /dev/disk6" in caplog.text

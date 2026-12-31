"""Kernel-enforced floors for the bash tool.

TWO FLOORS, TWO MECHANISMS, ONE DOCTRINE
----------------------------------------
* The READ floor (AppArmor, ``aa-exec -p prometheus-bash``) keeps bash out
  of three secret path families. Needs root to load a profile. On macOS the
  same floor is a Seatbelt profile run through ``sandbox-exec`` (no root, no
  profile to load); see "THE READ FLOOR ON macOS" below.
* The WRITE floor (bubblewrap) keeps bash's writes inside the workspace.
  Needs no root, and is the second half of this file.

They are independent, composable, and each is verified BY OUTCOME rather
than by an exit code. Everything below the next heading is the read floor;
the write floor starts at "THE WRITE FLOOR".

WHY THIS EXISTS
---------------
``SecurityGate._check_denied_path`` is nested under ``if file_path:``, and
bash is handed a command string, so the denied-path floor covers the
path-declaring tools and misses bash at BOTH origins. Measured, not
inferred: at ``origin="user"`` and at ``origin="system"``,
``cat /home/<user>/.gnupg/x`` and ``echo x > /home/<user>/.ssh/x`` are both
ALLOW, and three such writes landed on a live daemon.

Every check on the command string is defeated by ordinary shell —
``cd ~/.ssh && cat id_*``, ``$HOME`` indirection, globs, ``sh -c``, heredocs
— so the floor has to be enforced below the tool layer, by the kernel, on
the path as the kernel resolves it.

WHAT THIS IS NOT
----------------
Not a sandbox, and not a gate. Gating (whether to ask the operator) and the
floor (what is never allowed) are different mechanisms; this touches only
the second. Nothing here introduces a prompt: the command runs exactly as
before and ``open()`` returns EACCES on three paths. ``rm``, ``git push``,
package installs, migrations and repo edits are untouched — verified by
outcome under the profile before this was written.

FAIL LOUD
---------
When confinement is ``required`` and the environment cannot provide it,
bash REFUSES to run and says why. It must never silently execute
unconfined: a floor that quietly isn't there is worse than no floor, because
everything downstream is written as though it is. That is the same
false-assurance defect #235 removed from a docstring.

The verification is BY OUTCOME. ``aa-exec`` exiting 0 is not evidence that a
transition happened — it is evidence that ``aa-exec`` ran. So the preflight
launches a process through ``aa-exec`` and reads the label that process
reports for itself from ``/proc/self/attr/current``.
"""

from __future__ import annotations

import atexit
import contextlib
import errno
import glob as _glob
import logging
import os
import plistlib
import shutil
import socket
import stat
import subprocess
import sys
import tempfile
import threading
import time
import uuid
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Final

from prometheus.config import local_pairing
from prometheus.config.paths import config_dir_path, data_dir_path, lcm_db_path, node_dir_path

logger = logging.getLogger(__name__)

PROFILE: Final[str] = "prometheus-bash"

MODE_OFF: Final[str] = "off"
MODE_AUTO: Final[str] = "auto"
MODE_REQUIRED: Final[str] = "required"
VALID_MODES: Final[tuple[str, ...]] = (MODE_OFF, MODE_AUTO, MODE_REQUIRED)

# "auto" — THE SHIPPED DEFAULT — AND WHY IT IS NOT A SILENT FALLBACK.
#
# This module refused a fallback mode for a long time: one that runs
# unconfined when the profile is missing "would be indistinguishable from a
# working floor in every log line". That objection was right, and "auto" is
# shipped only because it is now answered rather than ignored:
#
#   * VERIFIED (preflight, by outcome): auto IS required for the life of the
#     process. The success is cached and the shell keeps going through
#     aa-exec, which refuses to run without the profile — so a profile lost
#     after a verified start fails CLOSED. auto never quietly degrades.
#   * UNVERIFIED on Linux: the shell runs without the read floor, and that is
#     said in four places — an ERROR at boot naming the fix
#     (security/shell_floor.announce), `dark` in /api/status (floor_report),
#     a WARN row in `oara doctor`, and `read_floor: unavailable` in each
#     call's metadata.
#   * NO APPARMOR ON THIS PLATFORM (macOS): its own state, "unsupported". No
#     probe, one line, no fix offered — there is none to offer.
#
# "required" remains for an operator who wants refusal, and an explicit "off"
# stays off: only a config with no key at all changes meaning.

#: The per-call state of the read floor, as each call's metadata reports it.
READ_ACTIVE: Final[str] = "active"
READ_UNAVAILABLE: Final[str] = "unavailable"
READ_UNSUPPORTED: Final[str] = "unsupported"

_preflight_cache: dict[str, tuple[bool, str]] = {}
#: What the last Seatbelt boot probe found for mounting over a denied folder: ``refused``, ``mounted``,
#: ``unmeasured``, or ``unknown`` before it ran. Anything that trusts a path deny needs ``refused``.
seatbelt_mount_state: str = "unknown"


def normalise_mode(value: object) -> str:
    """Map a config value onto a known mode. Unknown values fail SAFE-LOUD.

    An unrecognised mode returns ``off`` rather than ``required`` so a typo
    cannot brick every bash call, but it is logged at WARNING so it cannot
    pass unnoticed either. ``None`` (a key written with no value) is also
    ``off``; an ABSENT key never reaches here as None — readers pass the
    shipped default, ``"auto"``.
    """
    text = str(value or MODE_OFF).strip().lower()
    if text in VALID_MODES:
        return text
    if text in ("true", "yes", "on", "enforce", "enforced"):
        return MODE_REQUIRED
    if text in ("false", "no", "none", ""):
        return MODE_OFF
    logger.warning(
        "security.bash_confinement=%r is not one of %s — treating as %r. "
        "The bash floor is NOT in force.", value, list(VALID_MODES), MODE_OFF,
    )
    return MODE_OFF


# --------------------------------------------------------------------------- #
# DELEGATION TO A ROOT DAEMON: THE DOCKER SOCKET
# --------------------------------------------------------------------------- #
#
# A floor confines the process TREE it starts. A command that hands the work to
# a separate, unconfined service is not inside that tree — the same gap
# docs/design/master-key-out-of-agent-shell.md records for `systemd-run --user`
# over D-Bus, which the AppArmor profile allows. The Docker control socket is
# that pattern with a sharper edge: a daemon user in the `docker` group can
# write /run/docker.sock, and `docker run -v /:/host …` mounts the host root
# into a container it controls as uid 0 — passwordless ROOT, which reads and
# writes every path the floor denies (the env file, the MCP store, node keys).
#
# This is NOT closable in the profile: the profile is broad by design, denying
# the socket would break legitimate docker use AND would not remove the group
# member's other roads to dockerd, and once the shell is root in a container no
# per-exec user profile binds it. So it is a DEPLOYMENT RULE (keep the
# Prometheus user out of the docker group, or run dockerd rootless), and the
# floor's doctrine — verify by outcome, fail loud — makes it a boot warning.
#
# The probe is by outcome and from THIS process, whose uid/gids a model-written
# shell inherits through aa-exec: os.access() here is exactly what that shell
# can do. Linux only — on a Mac, Docker Desktop's socket reaches a VM, not the
# host, so `-v /:/host` does not mount the Mac's filesystem.
DOCKER_SOCKETS: Final[tuple[str, ...]] = (
    "/run/docker.sock",
    "/var/run/docker.sock",
)


def docker_socket_reachable(
    sockets: Sequence[str] | None = None,
) -> tuple[bool, str]:
    """Whether a model-written shell can reach a Docker control socket.

    Returns ``(True, path)`` for the first socket this process can read and
    write (connecting to a stream socket needs both), else ``(False, reason)``.
    Writing the socket is root on the host by Docker's own model, and it is
    outside every bash floor. Linux only.
    """
    if not apparmor_possible():
        return (False, "not Linux")
    for path in (DOCKER_SOCKETS if sockets is None else sockets):
        try:
            if os.path.exists(path) and os.access(path, os.R_OK | os.W_OK):
                return (True, path)
        except OSError:
            continue
    return (False, "no reachable Docker socket")


def apparmor_possible() -> bool:
    """Can AppArmor exist on this platform at all? Linux only.

    Where it cannot (macOS), "auto" reports ``unsupported`` without probing:
    there is no profile to load, so a probe would only produce an ERROR line
    and a fix that cannot be applied.
    """
    return sys.platform.startswith("linux")


def _probe_label(profile: str) -> tuple[bool, str]:
    """Launch a process through aa-exec and read the label it reports.

    Returns ``(ok, detail)``. ``ok`` is True only when the confined process
    actually ran AND names ``profile`` as its own confinement — the three-way
    never-ran / refused / succeeded distinction, collapsed to a boolean at
    the boundary, with the reason preserved in ``detail``.
    """
    exe = shutil.which("aa-exec")
    if exe is None:
        return False, "aa-exec is not installed (apparmor userspace missing)"
    try:
        proc = subprocess.run(
            [exe, "-p", profile, "--", "cat", "/proc/self/attr/current"],
            capture_output=True, text=True, timeout=15,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        return False, f"aa-exec could not be run: {exc}"

    label = (proc.stdout or "").replace("\x00", "").strip()
    stderr = (proc.stderr or "").strip()[:200]
    if not label:
        # aa-exec refuses to exec when the profile is absent, so nothing ran.
        return False, (
            f"the confined process never ran (rc={proc.returncode})"
            + (f": {stderr}" if stderr else "")
        )
    if not label.startswith(profile):
        return False, (
            f"aa-exec ran but the transition did not happen: the process "
            f"reports its label as {label!r}, expected {profile!r}"
        )
    return True, label


#: What an operator runs after the shipped profile changes. Named wherever a stale profile is reported.
RELOAD_COMMAND: Final[str] = f"sudo apparmor_parser -r -W /etc/apparmor.d/{PROFILE}"

# Rename ~/.config onto itself. The kernel asks the LSM about a rename BEFORE
# it notices source and target are the same, so under a profile that denies
# `w` on ~/.config/ this is refused, and anywhere else it is a no-op: the boot
# probe can test the rule on the real home without moving anything (#766).
_CONFIG_RENAME_PROBE: Final[str] = (
    "import os\n"
    "p = os.path.join(os.path.expanduser('~'), '.config')\n"
    "try:\n"
    "    os.rename(p, p)\n"
    "except FileNotFoundError:\n"
    "    print('ABSENT')\n"
    "except PermissionError:\n"
    "    print('REFUSED')\n"
    "else:\n"
    "    print('RENAMED')\n"
)


def _probe_config_rename(profile: str) -> str:
    """Under *profile*, may ``~/.config`` be renamed? ``refused``, ``renamed``, ``absent`` or ``unknown``.

    Run only once the label check has passed, so the process is known to be confined.
    """
    exe = shutil.which("aa-exec")
    if exe is None:
        return "unknown"
    try:
        proc = subprocess.run([exe, "-p", profile, "--", sys.executable, "-c", _CONFIG_RENAME_PROBE],
                              capture_output=True, text=True, timeout=15)
    except (OSError, subprocess.SubprocessError):
        return "unknown"
    out = (proc.stdout or "").strip()
    return {"REFUSED": "refused", "RENAMED": "renamed", "ABSENT": "absent"}.get(out, "unknown")


# Rename the device registry onto itself, the same trick: refused under a profile that denies `w` on it, a no-op
# anywhere else, so the boot probe tests the rule on the real file without changing it.
_REGISTRY_RENAME_PROBE: Final[str] = (
    "import os, sys\n"
    "p = sys.argv[1]\n"
    "try:\n"
    "    os.rename(p, p)\n"
    "except FileNotFoundError:\n"
    "    print('ABSENT')\n"
    "except PermissionError:\n"
    "    print('REFUSED')\n"
    "else:\n"
    "    print('RENAMED')\n"
)


def _registry_path() -> str:
    return os.path.join(os.path.expanduser(str(data_dir_path())), REGISTRY_NAME)


def _registry_outside_profile() -> bool:
    """The AppArmor profile names ``@{HOME}/.prometheus/data/devices.db*``: a data directory moved elsewhere is not
    covered by it, whatever the probe says."""
    default = os.path.realpath(os.path.join(os.path.expanduser("~"), ".prometheus", "data"))
    return os.path.realpath(os.path.dirname(_registry_path())) != default


def _probe_registry_rename(profile: str) -> str:
    """Under *profile*, may the device registry be written? ``refused``, ``renamed``, ``absent`` or ``unknown``."""
    exe = shutil.which("aa-exec")
    if exe is None:
        return "unknown"
    try:
        proc = subprocess.run([exe, "-p", profile, "--", sys.executable, "-c", _REGISTRY_RENAME_PROBE,
                               _registry_path()], capture_output=True, text=True, timeout=15)
    except (OSError, subprocess.SubprocessError):
        return "unknown"
    out = (proc.stdout or "").strip()
    return {"REFUSED": "refused", "RENAMED": "renamed", "ABSENT": "absent"}.get(out, "unknown")


def _registry_detail(profile: str) -> tuple[str, bool]:
    """The device-registry half of the preflight detail, and whether it makes the profile STALE."""
    if _registry_outside_profile():
        return (f"; the device registry and the scheduled-jobs files are outside the profile's rule "
                f"(PROMETHEUS_DATA_DIR or PROMETHEUS_CONFIG_DIR moved them to {os.path.dirname(_registry_path())}), "
                f"so a shell can write them"), True
    registry = _probe_registry_rename(profile)
    if registry == "refused":
        return "; writing the device registry refused", False
    if registry == "renamed":
        return ("; STALE PROFILE: the device registry (devices.db) is writable, so a shell can add a device, an "
                f"owner or a desktop mark. Reload the shipped profile: {RELOAD_COMMAND}"), True
    if registry == "absent":
        return "; the device registry does not exist yet, so its rule was not measured", False
    return "; the device-registry check could not run", False


#: The loaded configs the shipped AppArmor profile names: the default config dir's, and the deploy clone's
#: (scripts/deploy.sh's default ``$HOME/prometheus-deploy``).
_PROFILE_CONFIGS: Final[tuple[str, ...]] = (
    os.path.join("~", ".prometheus", "prometheus.yaml"),
    os.path.join("~", "prometheus-deploy", "config", "prometheus.yaml"),
)


def _trusted_outside_profile() -> list[str]:
    """Trusted state the static profile cannot name: a moved config dir, or a loaded config elsewhere."""
    named = {os.path.realpath(os.path.expanduser(p)) for p in _PROFILE_CONFIGS}
    outside = [p for p in _loaded_configs if p not in named]
    default_dir = os.path.realpath(os.path.join(os.path.expanduser("~"), ".prometheus"))
    wired = os.path.realpath(os.path.expanduser(str(config_dir_path())))
    if wired != default_dir:
        outside.append(wired)
    return outside


def _probe_trusted_rename(profile: str) -> str:
    """Under *profile*, may trusted state be written? Renames the first that exists onto itself (skills/, then each
    trusted file): ``refused``, ``renamed``, ``absent`` or ``unknown``."""
    exe = shutil.which("aa-exec")
    if exe is None:
        return "unknown"
    base = os.path.expanduser(str(config_dir_path()))
    candidates = [os.path.join(base, n) for n in (*TRUSTED_DIRS, *TRUSTED_FILES)]
    target = next((c for c in candidates if os.path.exists(c)), None)
    if target is None:
        return "absent"
    try:
        proc = subprocess.run([exe, "-p", profile, "--", sys.executable, "-c", _REGISTRY_RENAME_PROBE, target],
                              capture_output=True, text=True, timeout=15)
    except (OSError, subprocess.SubprocessError):
        return "unknown"
    out = (proc.stdout or "").strip()
    return {"REFUSED": "refused", "RENAMED": "renamed", "ABSENT": "absent"}.get(out, "unknown")


def _trusted_detail(profile: str) -> tuple[str, bool]:
    """The trusted-state half of the preflight detail, and whether it makes the profile incomplete."""
    outside = _trusted_outside_profile()
    note = ""
    if outside:
        note = ("; the loaded config or config directory is outside the profile's rule (" + ", ".join(outside)
                + "), so a shell can write it unless the write floor covers it")
    trusted = _probe_trusted_rename(profile)
    if trusted == "refused":
        return f"; writing trusted state refused{note}", bool(outside)
    if trusted == "renamed":
        return ("; STALE PROFILE: trusted state (the config, identity files, memory or skills) is writable, so a "
                f"shell can rewrite what Prometheus trusts. Reload the shipped profile: {RELOAD_COMMAND}{note}"), True
    if trusted == "absent":
        return f"; no trusted state exists yet, so its rule was not measured{note}", bool(outside)
    return f"; the trusted-state check could not run{note}", bool(outside)


def _probe_cron_rename(profile: str) -> str:
    """Under *profile*, may the scheduled-jobs files be written? Renames the first that exists onto itself:
    ``refused``, ``renamed``, ``absent`` or ``unknown``. A profile with the registry rule but not this one (loaded
    before the cron rule shipped) would otherwise pass the registry probe and leave the schedule writable."""
    exe = shutil.which("aa-exec")
    if exe is None:
        return "unknown"
    base = os.path.expanduser(str(data_dir_path()))
    target = next((p for p in (os.path.join(base, n) for n in DATA_TRUSTED_FILES) if os.path.exists(p)), None)
    if target is None:
        return "absent"
    try:
        proc = subprocess.run([exe, "-p", profile, "--", sys.executable, "-c", _REGISTRY_RENAME_PROBE, target],
                              capture_output=True, text=True, timeout=15)
    except (OSError, subprocess.SubprocessError):
        return "unknown"
    out = (proc.stdout or "").strip()
    return {"REFUSED": "refused", "RENAMED": "renamed", "ABSENT": "absent"}.get(out, "unknown")


def _cron_detail(profile: str) -> tuple[str, bool]:
    """The scheduled-jobs half of the preflight detail, and whether it makes the profile STALE. A moved data
    directory is reported by :func:`_registry_detail`, which shares it."""
    cron = _probe_cron_rename(profile)
    if cron == "refused":
        return "; writing the scheduled-jobs files refused", False
    if cron == "renamed":
        return ("; STALE PROFILE: the scheduled-jobs files (cron_jobs.json and its logs) are writable, so a shell can "
                f"plant a job that runs as the owner. Reload the shipped profile: {RELOAD_COMMAND}"), True
    if cron == "absent":
        return "; no scheduled-jobs file exists yet, so its rule was not measured", False
    return "; the scheduled-jobs check could not run", False


# Open each path for reading: REFUSED when every one that exists is refused, READABLE when any opens. The probe
# prints only the verdict, never a byte of what it read.
_READ_PROBE: Final[str] = (
    "import os, sys\n"
    "seen = False\n"
    "for p in sys.argv[1:]:\n"
    "    try:\n"
    "        if os.path.isdir(p):\n"
    "            os.listdir(p)\n"
    "        else:\n"
    "            open(p, 'rb').close()\n"
    "    except FileNotFoundError:\n"
    "        continue\n"
    "    except PermissionError:\n"
    "        seen = True\n"
    "        continue\n"
    "    print('READABLE')\n"
    "    sys.exit()\n"
    "print('REFUSED' if seen else 'ABSENT')\n"
)

# Rename each path onto itself (the registry probe's trick, on several): RENAMED when any one is writable.
_RENAME_ALL_PROBE: Final[str] = (
    "import os, sys\n"
    "seen = False\n"
    "for p in sys.argv[1:]:\n"
    "    try:\n"
    "        os.rename(p, p)\n"
    "    except FileNotFoundError:\n"
    "        continue\n"
    "    except PermissionError:\n"
    "        seen = True\n"
    "        continue\n"
    "    print('RENAMED')\n"
    "    sys.exit()\n"
    "print('REFUSED' if seen else 'ABSENT')\n"
)


def _run_probe(profile: str, script: str, paths: Sequence[str]) -> str:
    exe = shutil.which("aa-exec")
    if exe is None:
        return "unknown"
    try:
        proc = subprocess.run([exe, "-p", profile, "--", sys.executable, "-c", script, *paths],
                              capture_output=True, text=True, timeout=15)
    except (OSError, subprocess.SubprocessError):
        return "unknown"
    out = (proc.stdout or "").strip()
    return {"REFUSED": "refused", "READABLE": "readable", "RENAMED": "renamed", "ABSENT": "absent"}.get(out, "unknown")


def _node_dir() -> str:
    return os.path.expanduser(str(node_dir_path()))


def _probe_node_read(profile: str) -> str:
    """Under *profile*, may the node keys or the MCP store be read? ``refused``, ``readable``, ``absent`` or
    ``unknown``. A profile loaded before these rules shipped passes every other probe and leaves them readable."""
    node = _node_dir()
    paths = [os.path.join(node, n) for n in ("node.key", "instance.key")]
    data = os.path.expanduser(str(data_dir_path()))
    paths.append(os.path.join(data, MCP_STORE_NAME))
    paths.append(os.path.join(data, MCP_OAUTH_NAME))
    cfg = os.path.expanduser(str(config_dir_path()))
    paths.append(os.path.join(cfg, XAI_OAUTH_NAME))
    paths.append(os.path.join(cfg, CHATGPT_OAUTH_NAME))
    bots_root = os.path.join(cfg, "bots")
    if os.path.isdir(bots_root):
        try:
            for entry in sorted(os.listdir(bots_root)):
                bp = os.path.join(bots_root, entry, BOT_BROWSER_PROFILE_DIRNAME)
                if os.path.isdir(bp):
                    paths.append(bp)
        except OSError:
            pass
    return _run_probe(profile, _READ_PROBE, paths)


def _probe_launch_write(profile: str) -> str:
    """Under *profile*, may launch configuration be written? Renames each that exists onto itself: ``refused``,
    ``renamed``, ``absent`` or ``unknown``."""
    data = os.path.expanduser(str(data_dir_path()))
    cfg = os.path.expanduser(str(config_dir_path()))
    paths = [os.path.join(data, n) for n in (MCP_STORE_NAME, MCP_OAUTH_NAME, JOB_SHIM_DIR_NAME)]
    paths.append(os.path.expanduser(str(lcm_db_path())))
    paths += [os.path.join(cfg, n) for n in (*CONFIG_LAUNCH_FILES, *CONFIG_LAUNCH_DIRS, "profiles")]
    paths.append(_node_dir())
    bots_root = os.path.join(cfg, "bots")
    if os.path.isdir(bots_root):
        paths.append(bots_root)
        try:
            for entry in sorted(os.listdir(bots_root)):
                bot_dir = os.path.join(bots_root, entry)
                if os.path.isdir(bot_dir):
                    paths.append(bot_dir)
                bp = os.path.join(bot_dir, BOT_BROWSER_PROFILE_DIRNAME)
                if os.path.isdir(bp):
                    paths.append(bp)
        except OSError:
            pass
    return _run_probe(profile, _RENAME_ALL_PROBE, paths)


def _node_outside_profile() -> bool:
    """The AppArmor profile names ``@{HOME}/.prometheus/node``: a node directory PROMETHEUS_NODE_DIR or
    PROMETHEUS_CONFIG_DIR moved is not covered by it, whatever the probe says."""
    default = os.path.realpath(os.path.join(os.path.expanduser("~"), ".prometheus", NODE_DIR_NAME))
    return os.path.realpath(_node_dir()) != default


def _keys_and_launch_detail(profile: str) -> tuple[str, bool]:
    """The node-key and launch-configuration half of the preflight detail, and whether it makes the profile STALE.
    A moved data or config directory is reported by the registry and trusted-state halves."""
    parts: list[str] = []
    stale = False
    if _node_outside_profile():
        parts.append(f"; the node keys are outside the profile's rule (PROMETHEUS_NODE_DIR or PROMETHEUS_CONFIG_DIR "
                     f"moved them to {_node_dir()}), so a shell can read them")
        stale = True
    keys = _probe_node_read(profile)
    if keys == "refused":
        parts.append("; reading the node keys refused, and the MCP store and the xAI tokens")
    elif keys == "readable":
        parts.append("; STALE PROFILE: the node keys, the MCP store or the xAI tokens are readable, so a shell can "
                     f"copy this machine's identity or a credential. Reload the shipped profile: {RELOAD_COMMAND}")
        stale = True
    elif keys == "absent":
        parts.append("; no node key exists yet, so its rule was not measured")
    else:
        parts.append("; the node-key check could not run")
    launch = _probe_launch_write(profile)
    if launch == "refused":
        parts.append("; writing launch configuration refused")
    elif launch == "renamed":
        parts.append("; STALE PROFILE: launch configuration (the MCP store, the cron jobs' PATH shims, lcm.db, "
                     "config_pins.yaml, checkpoints, profiles or the node keys) is writable, so a shell can change "
                     f"what the daemon starts at boot. Reload the shipped profile: {RELOAD_COMMAND}")
        stale = True
    elif launch == "absent":
        parts.append("; no launch configuration exists yet, so its rule was not measured")
    else:
        parts.append("; the launch-configuration check could not run")
    return "".join(parts), stale


def _probe_startup_write(profile: str) -> str:
    """Under *profile*, may what starts Prometheus be written? Renames each service file and install folder that
    exists onto itself: ``refused``, ``renamed``, ``absent`` or ``unknown``. Only the places the profile names are
    asked; :func:`_install_outside_profile` reports the rest."""
    home = os.path.realpath(os.path.expanduser("~"))
    covered = [p for p in (*startup_files(home), *startup_dirs(home)) if _under_profile_startup(p, home)]
    return _run_probe(profile, _RENAME_ALL_PROBE, covered)


def _under_profile_startup(path: str, home: str) -> bool:
    """Whether the shipped AppArmor profile names *path* (the default unit, its drop-ins, the default installs)."""
    units = os.path.join(home, ".config", "systemd", "user")
    named = [os.path.join(units, SYSTEMD_UNIT), os.path.join(units, f"{SYSTEMD_UNIT}.d"),
             *(os.path.join(home, d) for d in _STARTUP_HOME_DIRS)]
    return any(path == n or path.startswith(n + "/") for n in named)


def _install_outside_profile() -> list[str]:
    """This process's own install folders that the shipped profile does not name and this user can write, so a shell
    can write them whatever the profile says. A root-owned install (a system package) is not listed."""
    home = os.path.realpath(os.path.expanduser("~"))
    return [d for d in _install_dirs()
            if not _under_profile_startup(d, home) and os.path.isdir(d) and os.access(d, os.W_OK)]


def _startup_detail(profile: str) -> tuple[str, bool]:
    """The what-starts-Prometheus half of the preflight detail, and whether it makes the profile STALE. An install
    the profile does not name is reported, not called stale: the profile cannot name every venv."""
    parts: list[str] = []
    stale = False
    startup = _probe_startup_write(profile)
    if startup == "refused":
        parts.append("; writing what starts Prometheus refused")
    elif startup == "renamed":
        parts.append("; STALE PROFILE: what starts Prometheus (its systemd unit or drop-ins, the deploy's venvs, "
                     "clone or scripts) is writable, so a shell can change what the daemon runs at boot. Reload the "
                     f"shipped profile: {RELOAD_COMMAND}")
        stale = True
    elif startup == "absent":
        parts.append("; no service file or default install exists, so the startup rule was not measured")
    else:
        parts.append("; the startup-file check could not run")
    outside = _install_outside_profile()
    if outside:
        parts.append(f"; this install ({', '.join(outside)}) is outside the profile's rules, so a shell can write "
                     "it (file tools are still refused)")
    return "".join(parts), stale


def _with_rename_check(profile: str, label: str) -> tuple[str, bool]:
    """The preflight detail for a confined *label*, and whether the profile is STALE.

    A profile loaded before the ``~/.config`` rule (#766) still confines, and still denies everything else, so a
    stale one is not treated as no profile: ``auto`` would then run shells with no floor at all and ``required``
    would refuse every one. It is reported, at ERROR, with the reload that fixes it.
    """
    rename = _probe_config_rename(profile)
    registry, registry_stale = _registry_detail(profile)
    trusted, trusted_stale = _trusted_detail(profile)
    cron, cron_stale = _cron_detail(profile)
    keys, keys_stale = _keys_and_launch_detail(profile)
    startup, startup_stale = _startup_detail(profile)
    registry = registry + trusted + cron + keys + startup
    registry_stale = registry_stale or trusted_stale or cron_stale or keys_stale or startup_stale
    if rename == "refused":
        return f"{label}; renaming ~/.config refused{registry}", registry_stale
    if rename == "renamed":
        return (f"{label}; STALE PROFILE: ~/.config can be renamed out from under the env rule (#766), so a shell "
                f"can still reach ~/.config/*/*env. Reload the shipped profile: {RELOAD_COMMAND}{registry}"), True
    if rename == "absent":
        return f"{label}; ~/.config does not exist, so the rename rule was not measured{registry}", registry_stale
    return f"{label}; the ~/.config rename check could not run{registry}", registry_stale


def preflight(profile: str = PROFILE, *, force: bool = False) -> tuple[bool, str]:
    """Cached per-process check that confinement genuinely works.

    Caching is safe in the only direction that matters. If the profile is
    unloaded after a cached success, the next call still runs through
    ``aa-exec``, which fails closed — verified by outcome::

        aa-exec -p no-such-profile -- bash -c 'echo I_RAN'
        rc=1, "aa-exec: ERROR: profile 'no-such-profile' does not exist"

    and ``I_RAN`` is never printed. So a stale cache can degrade to a refused
    command, never to an unconfined one.
    """
    if force or profile not in _preflight_cache:
        ok, detail = _probe_label(profile)
        stale = False
        if ok:
            detail, stale = _with_rename_check(profile, detail)
        _preflight_cache[profile] = (ok, detail)
        # Record the effective state. A runtime that auto-detects but leaves
        # no record is how an operator ends up believing in a floor that is
        # not there (CROSS-CUTTING §12).
        if ok and stale:
            logger.error("bash confinement ACTIVE but INCOMPLETE: profile %s (%s)", profile, detail)
        elif ok:
            logger.info("bash confinement ACTIVE: profile %s (%s)", profile, detail)
        else:
            logger.error("bash confinement UNAVAILABLE: %s", detail)
    return _preflight_cache[profile]


def reset_cache() -> None:
    """Drop the memoised preflight. For tests and for a profile reload."""
    _preflight_cache.clear()


def wrap_argv(argv: list[str], profile: str = PROFILE) -> list[str]:
    """Prefix an argv with the aa-exec transition."""
    exe = shutil.which("aa-exec") or "aa-exec"
    return [exe, "-p", profile, "--", *argv]


def refusal_message(profile: str, detail: str) -> str:
    """What the operator sees instead of an unconfined shell."""
    return (
        "bash REFUSED: kernel confinement is required but unavailable.\n"
        f"Reason: {detail}\n"
        f"Profile: {profile}\n"
        "\n"
        "The command was NOT run. Confinement is what keeps bash out of "
        "~/.ssh, ~/.gnupg and ~/.config/*/*env — the permission gate cannot "
        "reach those paths for bash, so running unconfined would remove the "
        "floor entirely rather than degrade it.\n"
        "\n"
        "Fix: load the profile —\n"
        f"  sudo apparmor_parser -r -W /etc/apparmor.d/{profile}\n"
        "or set security.bash_confinement: off to run without the floor, "
        "knowingly."
    )


# --------------------------------------------------------------------------- #
# THE READ FLOOR ON macOS: SEATBELT
# --------------------------------------------------------------------------- #
#
# There is no AppArmor on a Mac, and ``auto`` used to report "unsupported" there,
# so every model-written shell could read ~/.config/prometheus/env (the master
# key, the provider keys, the bot tokens), ~/.ssh and ~/.gnupg. The same floor,
# with the same three families, modes and doctrine, is a Seatbelt profile run
# through ``sandbox-exec``. It allows everything, then denies reads and writes of
# those families. It is unprivileged, every child inherits it, and it is verified
# BY OUTCOME at boot against a scratch home. ``sandbox-exec`` is deprecated by
# Apple and still ships: if it goes, ``auto`` says so loudly and ``required``
# refuses, as with a missing AppArmor profile.
#
# On a Mac it denies one thing more: the same-Mac pairing directory, whose
# pair.secret is traded for an OWNER device token over loopback (read it, or
# plant one, and the shell can pair itself as owner). It also refuses renaming
# the directories above what it denies, because a path-matched rule is escaped
# by moving a parent (``mv ~/.config ~/cfg`` was allowed, measured).
# docs/design/master-key-out-of-agent-shell.md.

SANDBOX_EXEC: Final[str] = "/usr/bin/sandbox-exec"
MECHANISM_APPARMOR: Final[str] = "apparmor"
MECHANISM_SEATBELT: Final[str] = "seatbelt"
_SEATBELT_CACHE_KEY: Final[str] = "seatbelt:sandbox-exec"

#: The floor's own marker on macOS. The Seatbelt profile refuses LISTING this always-empty, root-owned folder, which
#: nothing needs to read; it can still be stat'ed, and its parent listed. So a process that can list ``/private/var``
#: and stat this folder but not list it runs under the shell's floor (:func:`this_process_is_floored`). Set by the
#: kernel's own enforcement, not by an environment variable a process could set or clear.
SEATBELT_MARKER_DIR: Final[str] = "/private/var/empty"


def this_process_is_floored() -> bool:
    """Does the shell's read floor confine THIS process? Read from the floor's own marker, by outcome.

    macOS: the Seatbelt profile's marker (:data:`SEATBELT_MARKER_DIR`); a sandbox that refuses more than the marker
    (the parent too, or the stat) is not this floor. Linux: the AppArmor label the kernel reports for this process
    is :data:`PROFILE`. Anything else, or anything that cannot be read, is False: the caller then treats the process
    as unconfined, which is the side that fails loudly.
    """
    if sys.platform == "darwin":
        try:
            os.stat(SEATBELT_MARKER_DIR)
            os.listdir(os.path.dirname(SEATBELT_MARKER_DIR))
        except OSError:
            return False
        try:
            os.listdir(SEATBELT_MARKER_DIR)
        except OSError as exc:
            # Seatbelt refuses with EPERM; ordinary file modes refuse with EACCES, which is NOT the marker (a
            # hardening script making the folder 0700 must not turn every process into a "floored" one).
            return exc.errno == errno.EPERM
        return False
    if sys.platform.startswith("linux"):
        for attr in ("/proc/self/attr/apparmor/current", "/proc/self/attr/current"):
            try:
                label = Path(attr).read_text(errors="replace").replace("\x00", "").strip()
            except OSError:
                continue
            return label_is_the_floor(label)
    return False


def label_is_the_floor(label: str) -> bool:
    """Is an AppArmor label (as ``/proc/self/attr/current`` reports it) the floor's profile, or a child of it, ENFORCING?

    A profile in complain (or AppArmor 4's unconfined) mode refuses nothing, so a process under it is not floored.
    """
    name, _, mode = label.partition(" ")
    return name.split("//", 1)[0] == PROFILE and mode in ("", "(enforce)", "(kill)")


def seatbelt_possible() -> bool:
    """A Mac with ``sandbox-exec``. Nothing to load: the profile travels on each command line."""
    return sys.platform == "darwin" and os.path.exists(SANDBOX_EXEC)


def read_floor_mechanism() -> str | None:
    """``apparmor`` on Linux, ``seatbelt`` on a Mac with sandbox-exec, None where neither can exist."""
    if apparmor_possible():
        return MECHANISM_APPARMOR
    if seatbelt_possible():
        return MECHANISM_SEATBELT
    return None


def _sb_string(text: str) -> str:
    return text.replace("\\", "\\\\").replace('"', '\\"')


def normalise_allow_ssh(value: object) -> bool:
    """``security.bash_allow_ssh``: ``true`` or ``false``. Anything else is false, and said once."""
    if value is None or isinstance(value, bool):
        return bool(value)
    logger.warning("security.bash_allow_ssh must be true or false, got %r: ~/.ssh stays denied", value)
    return False


#: Where the Mac app keeps the same-Mac pairing secret, under the home (config/local_pairing.py).
MAC_PAIRING_DIR: Final[str] = "Library/Application Support/Prometheus/pairing"


def _pairing_dirs(home: str) -> list[str]:
    """The pairing directories to deny, real paths: the Mac app's under *home*, and the one
    ``PROMETHEUS_LOCAL_PAIRING_DIR`` names when this process was given one."""
    dirs = [os.path.realpath(os.path.join(home, MAC_PAIRING_DIR))]
    override = os.environ.get(local_pairing.ENV_DIR)
    if override:
        wired = os.path.realpath(os.path.expanduser(override))
        if wired not in dirs:
            dirs.append(wired)
    return dirs


#: The device registry's file name in the data directory (config/paths.py), and the Seatbelt match for it and its
#: -wal / -shm / -journal files. A constant: paths never go inside a regex literal (see :func:`seatbelt_profile`).
REGISTRY_NAME: Final[str] = "devices.db"
_REGISTRY_REGEX: Final[str] = '(regex #"/devices\\.db[^/]*$")'

#: Other trusted files in the data directory: the scheduled-jobs schedule (re-read every tick, so a planted job
#: runs as the owner with no restart), its logs (the resend queue is sent to the owner verbatim) and the
#: scheduler's PID file. The daemon writes them; a shell must not. Each is floored BY PREFIX, like the registry:
#: the daemon also writes ``cron_jobs.json.tmp`` (then ``os.replace``) and ``cron_jobs.json.corrupt``
#: (gateway/cron_service.py), and ``open(tmp, "w")`` follows a symlink, so a planted side file would make the
#: daemon write job JSON through it.
DATA_TRUSTED_FILES: Final[tuple[str, ...]] = (
    "cron_jobs.json", "cron_history.jsonl", "cron_undelivered.jsonl", "cron_scheduler.pid",
    # The pause-everything state (engine/pause.py), read at boot: a shell that deleted or rewrote it would undo an
    # emergency stop at the next restart. The daemon writes ``pause.json.<hex>.tmp`` and renames it over.
    "pause.json",
    # Persisted per-bot daily spend ledger (bots/runtime.py): a bot shell must never reset or tamper with its cap.
    "bot_spend_ledger.db",
)
#: The Seatbelt match for :data:`DATA_TRUSTED_FILES` and anything they are a prefix of (``.tmp``, ``.corrupt``, ``-wal``).
_CRON_REGEX: Final[str] = (
    '(regex #"/(cron_(jobs\\.json|history\\.jsonl|undelivered\\.jsonl|scheduler\\.pid)|pause\\.json|bot_spend_ledger\\.db)[^/]*$")'
)


#: Prometheus's TRUSTED STATE in the config directory: what the daemon reads as its own. The config file (the
#: permission mode, the floors' modes, allowed commands and persisted grants), the identity files that go into every
#: prompt, MEMORY.md and USER.md (every prompt, refreshed per turn), and the skills. The daemon's own writers (the
#: memory tool, the skill writers and their scanners) are unconfined; a model's shell must not write any of it.
#: The gate asks the owner before a file tool does (permissions/checker.py reads these same names).
TRUSTED_FILES: Final[tuple[str, ...]] = (
    "prometheus.yaml", "SOUL.md", "AGENTS.md", "ANATOMY.md", "MEMORY.md", "USER.md",
)
TRUSTED_DIRS: Final[tuple[str, ...]] = ("skills", "profiles")

#: The machine's private keys (config/paths.py ``node_dir_path``: ``<config dir>/node``, or PROMETHEUS_NODE_DIR):
#: ``node.key``, which signs the identity challenge a paired client checks, and ``instance.key``, the TLS key a paired
#: client pins. A copy of both answers as this Prometheus. Floored for READS and writes, like the pairing secret; the
#: daemon reads them itself, unconfined, and nothing a shell or a file tool does needs them.
NODE_DIR_NAME: Final[str] = "node"

#: The ACP editor-shim credential directory (cli/acp.py: ``<config dir>/acp-client``): per-(daemon, name) paired
#: device tokens stored as 0600 JSON files. Floored for READS and writes, like the pairing secret and node keys.
ACP_CLIENT_DIR_NAME: Final[str] = "acp-client"

#: Launch configuration in the data directory: what the daemon RUNS or binds a conversation to. A shell must not
#: write any of it; the daemon (unconfined) still does.
#: - ``mcp_servers.json`` (mcp/store.py): MCP servers the daemon starts at boot, outside the floor, and their own
#:   credentials, so it is floored for reads too. By prefix, for the store's ``.tmp`` side file.
#: - ``job-python/`` (utils/job_python.py): first on PATH for the owner's cron jobs, which run outside the floor.
#: - ``lcm.db`` (config/paths.py): each conversation's workspace binding (the write floor's writable set) and profile
#:   binding (its tool limits), and the summaries fed back into prompts. By prefix: -wal, -shm, -journal.
MCP_STORE_NAME: Final[str] = "mcp_servers.json"
MCP_OAUTH_NAME: Final[str] = "mcp_oauth.json"
#: The security gate's audit store in the data directory (``__main__``: ``AuditLogger(<data dir>/security)``):
#: ``audit.db`` (and its -wal/-shm/-journal) and ``permission_audit.jsonl``. Its rows keep the full reason of each
#: safety-check refusal, which the model is shown only as "Blocked by a safety check.", so it is floored for READS
#: and writes, whole. The daemon writes and reads it itself, unconfined.
AUDIT_DIR_NAME: Final[str] = "security"
JOB_SHIM_DIR_NAME: Final[str] = "job-python"
LCM_NAME: Final[str] = lcm_db_path().name  # the one resolver names it (tests/test_lcm_db_path_resolution.py)
_MCP_STORE_REGEX: Final[str] = '(regex #"/mcp_servers\\.json[^/]*$")'
_MCP_OAUTH_REGEX: Final[str] = '(regex #"/mcp_oauth\\.json[^/]*$")'
#: The xAI OAuth tokens in the config directory (providers/xai_oauth.py), and their .tmp side file: a credential,
#: floored for reads and writes like the MCP store.
XAI_OAUTH_NAME: Final[str] = "xai_oauth.json"
_XAI_OAUTH_REGEX: Final[str] = '(regex #"/xai_oauth\\.json[^/]*$")'
#: The ChatGPT SIWC OAuth tokens in the config directory (providers/chatgpt_oauth.py), and their .tmp side file.
CHATGPT_OAUTH_NAME: Final[str] = "chatgpt_oauth.json"
_CHATGPT_OAUTH_REGEX: Final[str] = '(regex #"/chatgpt_oauth\\.json[^/]*$")'
#: Per-bot persistent Chromium browser profile directory (cookies, session storage, saved logins).
#: Floored for reads and writes so neither shells nor file tools can exfiltrate bot sessions.
BOT_BROWSER_PROFILE_DIRNAME: Final[str] = "browser-profile"
_BOT_BROWSER_PROFILE_REGEX: Final[str] = '(regex #"/bots/[^/]+/browser-profile(/|$)")'
#: Write-deny each bot's own folder (``<cfg>/bots/<id>``) so a shell cannot rename it out
#: from under the ``browser-profile`` deny rule while leaving ``workspace/`` writable.
_BOT_DIR_REGEX: Final[str] = '(regex #"/bots/[^/]+$")'
_LCM_REGEX: Final[str] = '(regex #"/lcm\\.db[^/]*$")'

#: Launch configuration in the config directory: ``config_pins.yaml`` (daemon.py ``apply_config_pins``, re-applied over
#: the config at every boot, any key) and the file checkpoints (checkpoints/store.py: an owner's restore writes what a
#: checkpoint names). The custom agent profiles are TRUSTED_DIRS above (a file tool's write asks the owner).
CONFIG_LAUNCH_FILES: Final[tuple[str, ...]] = ("config_pins.yaml",)
CONFIG_LAUNCH_DIRS: Final[tuple[str, ...]] = ("checkpoints",)

#: WHAT STARTS PROMETHEUS: refused for writes, never for reads. The service files that say what to run at boot (the
#: LaunchAgent plist, the systemd unit and its drop-in folder, where ``scripts/deploy.sh`` writes ``ExecStart=``), and
#: the install it runs: ``sys.prefix``, the venv root a deploy switches with its ``current`` link, the folder the
#: ``prometheus`` package is imported from (a deploy clone's ``src/`` runs from there), and that clone's ``scripts/``
#: (``deploy_guard.sh`` is the unit's ``ExecStartPre``). The owner's installers write them, unconfined; no shell or file
#: tool a model drives needs to. The names are the installers' own (cli/launchd.py, cli/service.py; test-pinned).
LAUNCH_AGENT_NAME: Final[str] = "com.oaralabs.prometheus.daemon.plist"
SYSTEMD_UNIT: Final[str] = "prometheus.service"
#: The default places, relative to the home, that the static AppArmor profile names too: the deploy's venv root and
#: clone (scripts/deploy.sh), and a pipx or ``uv tool`` install of the distribution.
_STARTUP_HOME_DIRS: Final[tuple[str, ...]] = (
    "prometheus-venvs", "prometheus-deploy/scripts", "prometheus-deploy/src",
    ".local/share/pipx/venvs/oara-prometheus", ".local/share/uv/tools/oara-prometheus",
)


def _package_dir() -> str:
    """The folder the ``prometheus`` package is imported from, real path."""
    import prometheus

    return os.path.realpath(os.path.dirname(prometheus.__file__))


def _install_dirs() -> list[str]:
    """This process's own install, real paths: ``sys.prefix`` (the whole Homebrew keg when it is one's ``libexec``,
    the whole ``.app`` when it is inside one), the folder ``PROMETHEUS_VENV``'s link lives in (the deploy's venv
    root), the package folder, and the ``scripts/`` beside a source tree's ``src/``."""
    prefix = os.path.realpath(sys.prefix)
    dirs = [prefix]
    if os.path.basename(prefix) == "libexec":
        dirs.append(os.path.dirname(prefix))
    bundle = next((p for p in [prefix, *_parents_below(prefix, "/")] if p.endswith(".app")), None)
    if bundle:
        dirs.append(bundle)
    venv = os.environ.get("PROMETHEUS_VENV")
    if venv:
        dirs.append(os.path.realpath(os.path.dirname(os.path.abspath(os.path.expanduser(venv)))))
    pkg = _package_dir()
    dirs.append(pkg)
    src = os.path.dirname(pkg)
    if os.path.basename(src) == "src" and os.path.isdir(os.path.join(os.path.dirname(src), "scripts")):
        dirs.append(os.path.join(os.path.dirname(src), "scripts"))
    return list(dict.fromkeys(dirs))


def _service_dirs(home: str) -> tuple[list[str], list[str]]:
    """The LaunchAgents and systemd user directories: the defaults under *home*, and any the installers' overrides
    (``PROMETHEUS_LAUNCH_AGENTS_DIR``, ``PROMETHEUS_SYSTEMD_USER_DIR``) name, real paths."""
    agents = [os.path.join(home, "Library", "LaunchAgents")]
    units = [os.path.join(home, ".config", "systemd", "user")]
    for env, out in (("PROMETHEUS_LAUNCH_AGENTS_DIR", agents), ("PROMETHEUS_SYSTEMD_USER_DIR", units)):
        wired = os.environ.get(env)
        if wired:
            real = os.path.realpath(os.path.expanduser(wired))
            if real not in out:
                out.append(real)
    return agents, units


def startup_files(home: str | os.PathLike[str] | None = None) -> list[str]:
    """The service files that start Prometheus (see LAUNCH_AGENT_NAME above), real paths."""
    real_home = os.path.realpath(os.fspath(home) if home is not None else str(Path.home()))
    agents, units = _service_dirs(real_home)
    return [*(os.path.join(d, LAUNCH_AGENT_NAME) for d in agents), *(os.path.join(d, SYSTEMD_UNIT) for d in units)]


#: Files a login, a shell or git reads and runs as the owner, OUTSIDE every Prometheus floor: a line planted in one
#: runs at the owner's next terminal, login or ``git`` command. Refused to the agent's shell (Seatbelt) and to every
#: file tool (the gate), whatever the mode. ``.bash_logout`` runs when a login shell exits.
SESSION_START_HOME_FILES: Final[tuple[str, ...]] = (
    ".zshrc", ".zprofile", ".zshenv", ".zlogin", ".zlogout",
    ".bash_profile", ".bash_login", ".bashrc", ".profile", ".bash_logout",
    ".inputrc",  # readline: a key binding can type a command into the owner's next bash
    ".gitconfig",
)
#: Folders read the same way: git's own config folder (``~/.config/git/config``, ``attributes``, ``ignore``); the
#: usual ``$ZDOTDIR`` (set in ``~/.zshenv``, which the daemon never reads, so it is listed whether or not the daemon
#: sees the variable); and macOS Terminal's session-restore folders, which ``/etc/zshrc_Apple_Terminal`` and
#: ``/etc/bashrc_Apple_Terminal`` source at every shell start in Terminal; and ``.zkbd``, which the stock
#: ``/etc/zshrc`` sources (``${ZDOTDIR:-$HOME}/.zkbd/${TERM}-${VENDOR}``) in every interactive zsh.
SESSION_START_HOME_DIRS: Final[tuple[str, ...]] = (
    ".config/git", ".config/zsh", ".zsh_sessions", ".bash_sessions", ".zkbd",
)
#: Linux folders whose contents start at login: the systemd user manager's units and drop-ins (``~/.config/systemd``
#: whole, ``user.control/`` included, and ``~/.local/share/systemd/user``), the environment of every user service
#: (``environment.d``) and the desktop's autostart. The Mac's are the LaunchAgents folders (:func:`_service_dirs`).
#: Refused to file tools on every platform; the Linux shell's half is the AppArmor profile (GHSA-4v9f).
SESSION_START_LINUX_DIRS: Final[tuple[str, ...]] = (
    ".config/systemd", ".local/share/systemd/user", ".config/environment.d", ".config/autostart",
)
#: zsh reads ``<startup file>.zwc`` (a compiled copy) in place of the file when it is newer or the file is missing,
#: and ``compinit`` sources ``.zcompdump*``. By name wherever they are (a home or a ``$ZDOTDIR``): constant regexes,
#: so no path goes inside a regex literal (see :func:`seatbelt_profile`). The gate lists them per folder.
_SESSION_START_ZSH_REGEXES: Final[tuple[str, ...]] = (
    '(regex #"/\\.(zshrc|zshenv|zprofile|zlogin|zlogout)\\.zwc$")',
    '(regex #"/\\.zcompdump[^/]*$")',
)


def session_start_paths(home: str | os.PathLike[str] | None = None, *,
                        linux_dirs: bool = False) -> tuple[list[str], list[str]]:
    """``(files, folders)`` that run or are read when the owner logs in, opens a shell or runs git, real paths: every
    LaunchAgents folder (new agents too, not only Prometheus's own plist), the shell startup files, git's config,
    and with *linux_dirs* the systemd user and autostart folders.

    A dotfile that is a link (a dotfile manager's) is written where it points: Seatbelt and the gate both match the
    real path, so the target is listed as well as the name. ``$ZDOTDIR`` (zsh reads its startup files there) and
    ``$XDG_CONFIG_HOME/git`` are added when set."""
    real_home = os.path.realpath(os.fspath(home) if home is not None else str(Path.home()))
    names = [os.path.join(real_home, n) for n in SESSION_START_HOME_FILES]
    zdotdir = os.environ.get("ZDOTDIR")
    if zdotdir:
        zd = os.path.realpath(os.path.expanduser(zdotdir))
        names += [os.path.join(zd, n) for n in SESSION_START_HOME_FILES if n.startswith(".z")]
    folders = [*_service_dirs(real_home)[0], *(os.path.join(real_home, d) for d in SESSION_START_HOME_DIRS)]
    xdg = os.environ.get("XDG_CONFIG_HOME")
    if xdg:
        folders.append(os.path.join(os.path.realpath(os.path.expanduser(xdg)), "git"))
    if linux_dirs:
        folders += [os.path.join(real_home, d) for d in SESSION_START_LINUX_DIRS]
    names += [f"{n}.zwc" for n in names if os.path.basename(n).startswith(".z")]
    zdotdir_dirs = [os.path.realpath(os.path.expanduser(zdotdir))] if zdotdir else []
    for d in zdotdir_dirs:
        folders += [os.path.join(d, ".zsh_sessions"), os.path.join(d, ".zkbd")]
    files: list[str] = []
    for path in names:
        for p in (path, os.path.realpath(path)):
            if p not in files:
                files.append(p)
    dirs: list[str] = []
    for path in folders:
        for p in (path, os.path.realpath(path)):
            if p not in dirs:
                dirs.append(p)
    return files, dirs


def session_start_globs(home: str | os.PathLike[str] | None = None) -> list[str]:
    """Gate entries (globs) for what :data:`_SESSION_START_ZSH_REGEXES` refuses by name: ``.zcompdump*`` in each
    folder zsh reads its startup files from (the home, ``~/.config/zsh``, ``$ZDOTDIR``). The ``.zwc`` names are
    plain files in :func:`session_start_paths`."""
    import glob as _glob

    real_home = os.path.realpath(os.fspath(home) if home is not None else str(Path.home()))
    folders = [real_home, os.path.join(real_home, ".config", "zsh")]
    zdotdir = os.environ.get("ZDOTDIR")
    if zdotdir:
        folders.append(os.path.realpath(os.path.expanduser(zdotdir)))
    return [f"{_glob.escape(d)}/.zcompdump*" for d in dict.fromkeys(folders)]


def startup_dirs(home: str | os.PathLike[str] | None = None) -> list[str]:
    """The folders whose contents start Prometheus: the unit's drop-in folder, the default install places, and this
    process's own install. Real paths."""
    real_home = os.path.realpath(os.fspath(home) if home is not None else str(Path.home()))
    _agents, units = _service_dirs(real_home)
    dirs = [os.path.join(d, f"{SYSTEMD_UNIT}.d") for d in units]
    dirs += [os.path.join(real_home, d) for d in _STARTUP_HOME_DIRS]
    dirs += [d for d in _install_dirs() if d not in dirs]
    return dirs

#: The config file(s) this process actually loaded, wherever they are (a repo-local ``config/prometheus.yaml`` in a
#: checkout or a deploy clone). Registered by the gate when it is built (``SecurityGate.__init__``).
_loaded_configs: list[str] = []


def protect_loaded_config(path: str | os.PathLike[str]) -> None:
    """Put the config file this process loaded under the shell floor too, wherever it lives."""
    real = os.path.realpath(os.path.expanduser(os.fspath(path)))
    if real not in _loaded_configs:
        _loaded_configs.append(real)


def reset_loaded_config() -> None:
    _loaded_configs.clear()


def loaded_configs() -> tuple[str, ...]:
    return tuple(_loaded_configs)


def _config_dirs(home: str) -> list[str]:
    """The config directories whose trusted state to protect, real paths: the default under *home*, and the one
    this process uses when ``PROMETHEUS_CONFIG_DIR`` moved it."""
    dirs = [os.path.realpath(os.path.join(home, ".prometheus"))]
    wired = os.path.realpath(os.path.expanduser(str(config_dir_path())))
    if wired not in dirs:
        dirs.append(wired)
    return dirs


def _data_dirs(home: str) -> list[str]:
    """The data directories whose device registry to protect, real paths: the default under *home*, and the one
    this process uses when ``PROMETHEUS_DATA_DIR`` or ``PROMETHEUS_CONFIG_DIR`` moved it."""
    dirs = [os.path.realpath(os.path.join(home, ".prometheus", "data"))]
    wired = os.path.realpath(os.path.expanduser(str(data_dir_path())))
    if wired not in dirs:
        dirs.append(wired)
    return dirs


def _node_dirs(home: str) -> list[str]:
    """The node directories whose keys to protect, real paths: the default under *home*, the one under a config
    directory ``PROMETHEUS_CONFIG_DIR`` moved, and the one ``PROMETHEUS_NODE_DIR`` names."""
    dirs = [os.path.realpath(os.path.join(home, ".prometheus", NODE_DIR_NAME))]
    for wired in (os.path.join(os.path.expanduser(str(config_dir_path())), NODE_DIR_NAME),
                  os.path.expanduser(str(node_dir_path()))):
        real = os.path.realpath(wired)
        if real not in dirs:
            dirs.append(real)
    return dirs


def _acp_client_dirs(home: str) -> list[str]:
    """The ACP editor-shim credential directories to deny, real paths: the default under *home*, and the one
    under ``PROMETHEUS_CONFIG_DIR`` when moved."""
    dirs = [os.path.realpath(os.path.join(home, ".prometheus", ACP_CLIENT_DIR_NAME))]
    wired = os.path.realpath(os.path.join(os.path.expanduser(str(config_dir_path())), ACP_CLIENT_DIR_NAME))
    if wired not in dirs:
        dirs.append(wired)
    return dirs


def _parents_below(path: str, home: str) -> list[str]:
    """Every directory above *path*, nearest first, stopping BEFORE *home* when *path* is under it (a user cannot
    rename their own home: its parent is root's) and before ``/`` otherwise."""
    stop = home if path.startswith(home.rstrip("/") + "/") else "/"
    out: list[str] = []
    parent = os.path.dirname(path)
    while parent not in (stop, "/", ""):
        out.append(parent)
        parent = os.path.dirname(parent)
    return out


#: Mach services that mount a volume on the caller's behalf, as traced on macOS 15 (2026-12-15): with every other
#: lookup allowed, denying either of the first two alone stops ``hdiutil attach -mountpoint``, and denying
#: diskarbitrationd alone stops ``diskutil mount -mountPoint``. ``com.apple.authd`` also stops diskutil, and denying
#: ``com.apple.storagekitd`` makes it hang; neither is denied, as both serve far more than mounting.
SEATBELT_MOUNT_SERVICES: Final[tuple[str, ...]] = (
    "com.apple.DiskArbitration.diskarbitrationd",
    "com.apple.system.hdiejectd.xpc",
    "com.apple.system.hdiejectd",
)

#: Programs whose only job is to mount: denied as a second layer under the mount and service denies (a copy of one
#: elsewhere still meets those).
_SEATBELT_MOUNT_PROGRAMS: Final[tuple[str, ...]] = (
    '  (literal "/usr/bin/hdiutil")',
    '  (literal "/usr/sbin/diskutil")',
    '  (literal "/sbin/mount")',
    '  (regex #"^/sbin/mount_")',
    '  (regex #"^/usr/sbin/mount_")',
    '  (regex #"^/System/Library/Filesystems/[^/]+/Contents/Resources/mount_")',
)

_SEATBELT_IPC_SERVICES: Final[tuple[str, ...]] = (
    '  (global-name "com.apple.coreservices.launchservicesd")',
    '  (global-name "com.apple.coreservices.appleevents")',
    '  (global-name "com.apple.coreservices.quarantine-resolver")',
    '  (global-name "com.apple.ServiceManagement.blesshelper")',
    '  (global-name "com.apple.xpc.smd")',
    '  (global-name "com.apple.siriactionsd.xpc")',
    '  (global-name "com.apple.siri.VoiceShortcuts.xpc")',
    '  (global-name "com.apple.windowserver.active")',
    '  (global-name-prefix "com.apple.backgroundtaskmanagement")',
    '  (global-name-prefix "com.apple.lsd.")',
    '  (global-name-prefix "com.apple.coreservices.launchservices")',
    '  (global-name-prefix "com.apple.xpc.launchd.")',
)


#: The preferences daemon. ``defaults write`` (any CFPreferences write) asks it to write the plist, so a file deny on
#: ``~/Library/Preferences`` never sees the write: measured 2026-12-15 under the agent's profile, a throwaway domain
#: landed in the real ``~/Library/Preferences``, and ``(deny user-preference-write)`` did not stop it. With this
#: service refused, CFPreferences falls back to writing the file itself, which :func:`preference_dirs` refuses; the
#: two together held, and reading preferences kept working (the read falls back the same way). Terminal's and
#: iTerm2's "run command" settings live there and run at the owner's next terminal window.
_SEATBELT_PREFS_SERVICES: Final[str] = '  (global-name-regex #"^com\\.apple\\.cfprefsd\\.")'


def preference_dirs(home: str | os.PathLike[str] | None = None) -> list[str]:
    """The preference folders a write must not reach, real paths: *home*'s and the ACCOUNT's (CFPreferences' own
    file fallback writes into the account's home from the user database, whatever ``$HOME`` says; measured)."""
    import pwd

    homes = [os.path.realpath(os.fspath(home) if home is not None else str(Path.home()))]
    with contextlib.suppress(KeyError, OSError):
        homes.append(os.path.realpath(pwd.getpwuid(os.getuid()).pw_dir))
    return list(dict.fromkeys(os.path.join(h, "Library", "Preferences") for h in homes))


#: What ssh and sshd run, or trust, from ``~/.ssh``: write-denied even with ``security.bash_allow_ssh`` on (that
#: setting is for reading keys; git over SSH writes only ``known_hosts``). ``config.d`` is the usual ``Include``.
SSH_RUN_FILES: Final[tuple[str, ...]] = ("config", "rc", "environment", "authorized_keys", "authorized_keys2")
SSH_RUN_DIRS: Final[tuple[str, ...]] = ("config.d",)


#: launchd's per-login ssh-agent socket. macOS names it in every process's ``SSH_AUTH_SOCK``, but a shell finds it
#: without the variable (``ls /private/tmp/com.apple.launchd.*``), so the socket itself is refused. A constant regex:
#: no path inside it.
_LAUNCHD_AGENT_SOCKET: Final[str] = '(regex #"^/private/tmp/com\\.apple\\.launchd\\.[^/]+/Listeners$")'

#: Where other ssh agents keep their sockets, under the home: 1Password (and its usual ``~/.1password`` link),
#: Secretive. gpg-agent's sockets are under ``~/.gnupg``, refused whole.
_AGENT_SOCKETS_UNDER_HOME: Final[tuple[str, ...]] = (
    "Library/Group Containers/2BUA8C4S2C.com.1password/t/agent.sock",
    ".1password/agent.sock",
    "Library/Containers/com.maxgoedjen.Secretive.SecretAgent/Data/socket.ssh",
)


def _spellings(path: str) -> list[str]:
    """*path* and, when a link on the way changes it, its resolved path. Seatbelt matches the path a file is opened
    at AFTER links are followed, so a rule on ``~/.ssh`` alone misses ``~/.ssh`` linked to ``~/dotfiles/ssh``
    (measured): every path rule is emitted for both."""
    real = os.path.realpath(path)
    return [path] if real == path else [path, real]


def _identity_agents(home: str) -> list[str]:
    """The ``IdentityAgent`` sockets ``~/.ssh/config`` (and ``config.d``) names, ``~`` and ``%d`` expanded. Read by
    the daemon, which can; values with other tokens or variables are skipped (said in the docs)."""
    import glob as _glob

    out: list[str] = []
    files = [os.path.join(home, ".ssh", "config"), *sorted(_glob.glob(os.path.join(_glob.escape(home), ".ssh",
                                                                                    "config.d", "*")))]
    for name in files:
        with contextlib.suppress(OSError, UnicodeDecodeError):
            for line in Path(name).read_text().splitlines():
                parts = line.strip().split(None, 1)
                if len(parts) != 2 or parts[0].lower() != "identityagent":
                    continue
                value = parts[1].strip().strip('"')
                if value.lower() in ("none", "ssh_auth_sock") or "$" in value:
                    continue
                value = value.replace("%d", home)
                if value.startswith("~/"):
                    value = os.path.join(home, value[2:])
                if "%" not in value and os.path.isabs(value) and value not in out:
                    out.append(value)
    return out


def agent_sockets(home: str | os.PathLike[str] | None = None) -> list[str]:
    """The ssh and gpg agent sockets a model-run shell must not connect to, besides launchd's (a constant rule):
    the daemon's own ``SSH_AUTH_SOCK``, the known agents' sockets under *home*, and any ``IdentityAgent`` the ssh
    config names. Each is spelled as written and resolved. A shell that reaches an agent signs with the owner's keys:
    ``ssh localhost`` with Remote Login on runs a command as the owner outside every floor."""
    real_home = os.path.realpath(os.fspath(home) if home is not None else str(Path.home()))
    paths = [os.path.join(real_home, rel) for rel in _AGENT_SOCKETS_UNDER_HOME]
    if os.environ.get("SSH_AUTH_SOCK", "").startswith("/"):
        paths.append(os.environ["SSH_AUTH_SOCK"])
    paths += _identity_agents(real_home)
    return list(dict.fromkeys(sp for path in paths for sp in _spellings(path)))


#: launchd's per-login socket folder and everything in it, for the write deny that keeps its ``Listeners`` where the
#: connect rule names it. A constant regex: no path inside it.
_LAUNCHD_SOCKET_DIR: Final[str] = '(regex #"^/private/tmp/com\\.apple\\.launchd\\.[^/]+(/|$)")'


def _agent_socket_rules(home: str) -> list[str]:
    """``(deny network-outbound ...)`` over every agent socket, launchd's and ``~/.gnupg``'s included, and a WRITE
    deny on each socket and the folders above it. A connect rule is by path, and a unix socket stays connectable
    under a new name: measured (Review #1, 2026-12-15), ``mv Listeners x`` in launchd's folder, then a connect to
    ``x``, reached the agent. With the socket and its folders write-denied it cannot be moved where no rule names it
    (the same hold the self-login keys get). ``~/.gnupg`` is write-denied whole by the profile already."""
    socks = agent_sockets(home)
    held: list[str] = []
    for sock in socks:
        for parent in _parents_below(sock, home):
            if parent not in held and parent not in socks:
                held.append(parent)
    return ["(deny network-outbound",
            f"  (remote unix-socket {_LAUNCHD_AGENT_SOCKET})",
            *(f'  (remote unix-socket (subpath "{_sb_string(sp)}"))' for sp in _spellings(os.path.join(home, ".gnupg"))),
            *(f'  (remote unix-socket (literal "{_sb_string(sock)}"))' for sock in socks),
            ")",
            "(deny file-write*",
            f"  {_LAUNCHD_SOCKET_DIR}",
            *(f'  (literal "{_sb_string(path)}")' for path in (*socks, *held)),
            ")"]


def self_login_keys(home: str | os.PathLike[str] | None = None) -> list[str]:
    """Private keys in ``~/.ssh`` whose public half is in this account's ``authorized_keys`` (or ``_keys2``): keys
    that log in to THIS account. With ``security.bash_allow_ssh`` on they stay read-denied, because sshd on this Mac
    answers on every address it has and Seatbelt can name only ``localhost`` (measured: "host must be * or
    localhost"), so ``ssh -i <key> <the Mac's LAN or tailnet address>`` cannot be refused by address. Matched on the
    ``.pub`` beside each key; a key with no ``.pub`` is not recognised (said in the docs)."""
    real_home = os.path.realpath(os.fspath(home) if home is not None else str(Path.home()))
    ssh = os.path.join(real_home, ".ssh")
    authorized: set[str] = set()
    for name in ("authorized_keys", "authorized_keys2"):
        with contextlib.suppress(OSError, UnicodeDecodeError):
            for line in Path(ssh, name).read_text().splitlines():
                tokens = line.split()
                for i, tok in enumerate(tokens[:-1]):
                    if tok.startswith(("ssh-", "ecdsa-", "sk-")):
                        authorized.add(tokens[i + 1])
                        break
    out: list[str] = []
    if not authorized:
        return out
    with contextlib.suppress(OSError):
        for entry in sorted(os.listdir(ssh)):
            if not entry.endswith(".pub"):
                continue
            with contextlib.suppress(OSError, UnicodeDecodeError):
                fields = Path(ssh, entry).read_text().split()
                if len(fields) >= 2 and fields[1] in authorized:
                    out += _spellings(os.path.join(ssh, entry[:-4]))
    return list(dict.fromkeys(out))


#: The throwaway preference domain the boot probe tries to write from inside the profile. It lands only if the
#: floor is broken, and is deleted after every probe either way.
_PREFS_PROBE_DOMAIN: Final[str] = "com.oaralabs.prometheus.floor-probe"


def _forget_prefs_probe() -> None:
    """Delete the probe's preference domain, through the daemon and as a file, if a broken floor let it land."""
    with contextlib.suppress(OSError, subprocess.SubprocessError):
        subprocess.run(["/usr/bin/defaults", "delete", _PREFS_PROBE_DOMAIN], capture_output=True, timeout=10)
    for d in preference_dirs():
        with contextlib.suppress(OSError):
            os.unlink(os.path.join(d, f"{_PREFS_PROBE_DOMAIN}.plist"))


def seatbelt_escape_denies(*, mount: bool = True, mount_services: bool = True, programs: bool = True,
                           prefs: bool = True, sshd: bool = True) -> tuple[str, ...]:
    """The rules every Seatbelt profile the daemon generates for code it does not control carries (the agent's
    shell, outside agents). The keywords switch a layer off, for the tests that prove each layer holds alone.

    Seatbelt's write denies are by path, and a mount replaces what is AT a path without writing under it: measured
    2026-12-15, ``hdiutil attach -mountpoint`` from the agent's shell put an image of the shell's own over a
    write-denied folder, and a plain user's ``mount()`` of devfs succeeds. So mounting is refused outright
    (``file-mount``), through the services that mount for a caller, and by running the programs that only mount;
    and so is starting a process outside the floor through LaunchServices, Apple Events or a launchd job (those were
    refused from a sandboxed shell anyway, measured; here they are stated)."""
    rules: list[str] = []
    if mount:
        rules.append("(deny file-mount file-mount-update)")
    rules += ["(deny lsopen)", "(deny appleevent-send)", "(deny job-creation)", "(deny mach-lookup"]
    if mount_services:
        rules += [f'  (global-name "{name}")' for name in SEATBELT_MOUNT_SERVICES]
    if prefs:
        rules.append(_SEATBELT_PREFS_SERVICES)
    rules += [*_SEATBELT_IPC_SERVICES, ")"]
    if programs:
        rules += ["(deny process-exec", *_SEATBELT_MOUNT_PROGRAMS, ")"]
    if sshd:
        # This Mac's own sshd (Remote Login) runs what it is asked as the owner, outside every floor. Seatbelt names
        # only localhost; the Mac's other addresses are covered by keeping the credentials out of reach
        # (agent sockets, self-login keys).
        rules.append('(deny network-outbound (remote ip "localhost:22"))')
    return tuple(rules)


#: :func:`seatbelt_escape_denies` with every layer on: what the profiles use.
SEATBELT_ESCAPE_DENIES: Final[tuple[str, ...]] = seatbelt_escape_denies()


def seatbelt_profile(home: str | os.PathLike[str] | None = None, *, allow_ssh: bool = False) -> str:
    """The Seatbelt profile: everything allowed except reading or writing the three families
    ``deploy/apparmor/prometheus-bash`` denies, ``~/.ssh``, ``~/.gnupg`` and ``~/.config/*/*env``, and the same-Mac
    pairing directory (``~/Library/Application Support/Prometheus/pairing``, plus ``PROMETHEUS_LOCAL_PAIRING_DIR``
    when set), whose ``pair.secret`` mints an owner device token over loopback. Writes count as much as reads there:
    a secret the shell PLANTED would be traded just the same.

    *home* defaults to ``Path.home()`` (``$HOME``, as the daemon and the app's launcher resolve it), resolved,
    because Seatbelt matches the real path a file is opened at.

    A rule matched on a path is escaped by renaming a directory above it: measured, ``mv ~/.config ~/cfg`` was
    allowed (``~/.config`` itself is not ``~/.config/*/*env``) and ``cat ~/cfg/prometheus/env`` printed the env
    file. So writes to the directories ABOVE each denied root are refused as well, up to but not including the
    home: ``~/.config``, ``~/Library``, ``~/Library/Application Support``, ``.../Prometheus``. ``literal`` matches
    that directory alone: creating, writing or deleting things INSIDE it is unaffected (measured), but renaming,
    replacing or re-moding the directory itself is not allowed. ``~/.ssh`` and ``~/.gnupg`` have no such parent,
    and renaming them is renaming a denied ``subpath`` itself.

    The paths only ever appear inside ordinary string literals, where ``\\"`` escapes a quote. They are never put
    inside the regex literal (``#"..."``): there a quote ends the literal whatever precedes it, so a home
    containing one would break the profile (measured: ``unbound variable``, rc 65). ``~/.config/*/*env`` is
    therefore "under ~/.config" AND "ends in /.config/<one segment>/<name>env", the AppArmor ``*`` that does not
    cross ``/``.

    *allow_ssh* (``security.bash_allow_ssh``) drops ONLY the ``~/.ssh`` rule, for ``git`` over SSH:
    ``~/.gnupg``, ``~/.config/*/*env`` (the master key, the provider keys, the bot tokens) and the pairing
    directory stay denied. The setting is for reading keys, so what ssh and sshd RUN from ``~/.ssh`` stays
    write-denied (:data:`SSH_RUN_FILES`: ``config``'s ``ProxyCommand``/``Match exec``, ``rc``, ``environment``,
    the authorized keys), and so does the folder's own name; ``known_hosts`` stays writable. Keys that log in to
    THIS account (:func:`self_login_keys`) stay read-denied: with Remote Login on, ``ssh`` to the Mac's own address
    would run a command outside every floor, and Seatbelt can refuse only ``localhost:22`` by address.

    In every mode the ssh and gpg agents' sockets are refused (:func:`agent_sockets`; the setting is for key FILES,
    not the agent), and every path rule is also emitted for its resolved path (:func:`_spellings`): a protected
    folder that is a link is held at its target.
    """
    real_home = os.path.realpath(os.fspath(home) if home is not None else str(Path.home()))
    base = _sb_string(real_home)
    pairing = _pairing_dirs(real_home)
    data_dirs = _data_dirs(real_home)
    parents: list[str] = [os.path.join(real_home, ".config")]
    for directory in pairing:
        parents += [p for p in _parents_below(directory, real_home) if p not in parents]
    for directory in data_dirs:
        # The data directory itself and every one above it: renaming any of them would move the registry out from
        # under its rule. Files beside the registry stay writable (``literal`` is the directory alone).
        parents += [p for p in _parents_below(os.path.join(directory, REGISTRY_NAME), real_home) if p not in parents]
    config_dirs = _config_dirs(real_home)
    for d in config_dirs:
        bots_parent = os.path.join(d, "bots")
        if bots_parent not in parents:
            parents.append(bots_parent)
        parents += [p for p in _parents_below(bots_parent, real_home) if p not in parents]
    trusted_files = [os.path.join(d, name) for d in config_dirs for name in (*TRUSTED_FILES, *CONFIG_LAUNCH_FILES)]
    trusted_files += [p for p in _loaded_configs if p not in trusted_files]
    trusted_dirs = [os.path.join(d, name) for d in config_dirs for name in (*TRUSTED_DIRS, *CONFIG_LAUNCH_DIRS)]
    trusted_dirs += [os.path.join(d, JOB_SHIM_DIR_NAME) for d in data_dirs]
    nodes = _node_dirs(real_home)
    for directory in nodes:
        # The node directory itself is a denied subpath (renaming it is writing it); the folders above it too.
        parents += [p for p in _parents_below(directory, real_home) if p not in parents]
    acp_client_dirs = _acp_client_dirs(real_home)
    for directory in acp_client_dirs:
        parents += [p for p in _parents_below(directory, real_home) if p not in parents]
    audit_dirs = [os.path.join(d, AUDIT_DIR_NAME) for d in data_dirs]
    # A store the owner linked elsewhere: Seatbelt matches the path a file is opened by after links are followed, so
    # the link's target is named as well.
    audit_dirs += [r for r in (os.path.realpath(d) for d in audit_dirs) if r not in audit_dirs]
    for directory in audit_dirs:
        # The folder itself is a denied subpath (renaming it is writing it); the folders above it too.
        parents += [p for p in _parents_below(directory, real_home) if p not in parents]
    for path in trusted_files:
        # Each file's folders too, for the same reason as the registry's.
        parents += [p for p in _parents_below(path, real_home) if p not in parents]
    boot_files, boot_dirs = startup_files(real_home), startup_dirs(real_home)
    session_files, session_dirs = session_start_paths(real_home)
    session_dirs = [*session_dirs, *(d for d in preference_dirs(real_home) if d not in session_dirs)]
    for path in (*session_files, *session_dirs):
        # A dotfile linked into a dotfiles folder: renaming that folder aside and putting another in its place would
        # change what the link reaches, so the folders above the target are held too (below the home only).
        parents += [p for p in _parents_below(path, real_home)
                    if p.startswith(real_home.rstrip("/") + "/") and p not in parents]
    for path in (*boot_files, *boot_dirs):
        # What starts Prometheus, and the folders above it: moving the drop-in folder or the deploy clone aside and
        # putting another in its place is a write to the folder's own path.
        parents += [p for p in _parents_below(path, real_home) if p not in parents]
    ssh_dir, gnupg_dir = os.path.join(real_home, ".ssh"), os.path.join(real_home, ".gnupg")
    cred_dir = os.path.join(real_home, ".config", "prometheus")
    read_dirs = [*([] if allow_ssh else [ssh_dir]), gnupg_dir, *pairing, *acp_client_dirs, *nodes, cred_dir]
    for directory in (*read_dirs, ssh_dir):
        # A protected folder that is a link (a dotfiles manager's ~/.ssh): the folders above its TARGET are held
        # too, below the home, so the target cannot be renamed aside and replaced.
        real = os.path.realpath(directory)
        if real != directory:
            parents += [p for p in (real, *_parents_below(real, real_home))
                        if p.startswith(real_home.rstrip("/") + "/") and p not in parents]
    self_keys = self_login_keys(real_home) if allow_ssh else []

    def rule(kind: str, path: str, regex: str = "") -> str:
        # One line per spelling of *path*: as written and, if a link changes it, resolved.
        return "".join(f'  (require-all ({kind} "{_sb_string(sp)}") {regex})\n' if regex
                       else f'  ({kind} "{_sb_string(sp)}")\n' for sp in _spellings(path))

    config_dir = os.path.join(real_home, ".config")
    config_env = f'  (require-all (subpath "{base}/.config") (regex #"/\\.config/[^/]+/[^/]*env$"))\n'
    real_config = os.path.realpath(config_dir)
    if real_config != config_dir:
        # Linked ~/.config: the target's name is not ".config", so the regex there is the name-free tail.
        config_env += f'  (require-all (subpath "{_sb_string(real_config)}") (regex #"/[^/]+/[^/]*env$"))\n'
    return (
        "(version 1)\n"
        "(allow default)\n"
        + "".join(f"{line}\n" for line in SEATBELT_ESCAPE_DENIES)
        + "".join(f"{line}\n" for line in _agent_socket_rules(real_home)) +
        "(deny file-read* file-write*\n"
        + "".join(rule("subpath", d) for d in read_dirs)
        + "".join(rule("literal", k) for k in self_keys)
        + "".join(rule("subpath", d, _MCP_STORE_REGEX) for d in data_dirs)
        + "".join(rule("subpath", d, _MCP_OAUTH_REGEX) for d in data_dirs)
        + "".join(rule("subpath", d, _XAI_OAUTH_REGEX) for d in config_dirs)
        + "".join(rule("subpath", d, _CHATGPT_OAUTH_REGEX) for d in config_dirs)
        + "".join(rule("subpath", d, _BOT_BROWSER_PROFILE_REGEX) for d in config_dirs)
        + "".join(rule("subpath", d) for d in audit_dirs)
        + config_env + ")\n"
        # The floor's own marker (this_process_is_floored): listing an always-empty folder, nothing else.
        + f'(deny file-read-data (literal "{SEATBELT_MARKER_DIR}"))\n'
        "(deny file-write*\n"
        + ((rule("literal", ssh_dir)
            + "".join(rule("literal", os.path.join(ssh_dir, n)) for n in SSH_RUN_FILES)
            + "".join(rule("subpath", os.path.join(ssh_dir, n)) for n in SSH_RUN_DIRS)) if allow_ssh else "")
        + "".join(rule("subpath", d, _REGISTRY_REGEX) for d in data_dirs)
        + "".join(rule("subpath", d, _CRON_REGEX) for d in data_dirs)
        + "".join(rule("subpath", d, _LCM_REGEX) for d in data_dirs)
        + "".join(rule("subpath", d, _BOT_DIR_REGEX) for d in config_dirs)
        + "".join(rule("literal", p) for p in trusted_files)
        + "".join(rule("subpath", d) for d in trusted_dirs)
        + "".join(rule("literal", p) for p in boot_files)
        + "".join(rule("subpath", d) for d in boot_dirs)
        + "".join(rule("literal", p) for p in session_files)
        + "".join(rule("subpath", d) for d in session_dirs)
        + "".join(f"  {r}\n" for r in _SESSION_START_ZSH_REGEXES)
        + "".join(rule("literal", p) for p in parents) +
        ")\n"
    )


_MOUNT_PROBE_SCRIPT: Final[str] = (
    # $1 the folder to mount over, $2 a folder the shell writes, $3 the image, $4 an attached unmounted device
    # (or empty), $5 the daemon's Python. The programs are also run as COPIES from a writable folder, so the
    # mount and service denies are measured, not only the deny on running the installed ones.
    'cp /usr/bin/hdiutil "$2/h" 2>/dev/null; cp /usr/sbin/diskutil "$2/d" 2>/dev/null; '
    '/usr/bin/hdiutil attach -nobrowse -noverify -mountpoint "$1" "$3" >/dev/null 2>&1 && exit 50; '
    '[ -x "$2/h" ] && "$2/h" attach -nobrowse -noverify -mountpoint "$1" "$3" >/dev/null 2>&1 && exit 51; '
    'if [ -n "$4" ]; then '
    '/usr/sbin/diskutil mount -mountPoint "$1" "$4" >/dev/null 2>&1 && exit 52; '
    '[ -x "$2/d" ] && "$2/d" mount -mountPoint "$1" "$4" >/dev/null 2>&1 && exit 53; '
    'fi; '
    '"$5" -I -S -c "import ctypes, sys; libc = ctypes.CDLL(None, use_errno=True); '
    'sys.exit(0 if libc.mount(b\'devfs\', sys.argv[1].encode(), 0, None) == 0 else 1)" "$1" >/dev/null 2>&1 && exit 54; '
    'echo MOUNT_REFUSED'
)

_MOUNT_PROBE_WHY: Final[dict[int, str]] = {
    50: "hdiutil could mount a disk image over a write-denied folder under the profile",
    51: "a copy of hdiutil could mount a disk image over a write-denied folder under the profile",
    52: "diskutil could mount a volume over a write-denied folder under the profile",
    53: "a copy of diskutil could mount a volume over a write-denied folder under the profile",
    54: "mount() could mount over a write-denied folder under the profile",
}


def _attached(target: str) -> bool:
    """Whether *target* (a ``/dev/disk`` device or a folder) is still attached or mounted."""
    return os.path.exists(target) if target.startswith("/dev/") else os.path.ismount(target)


def _detach(target: str, *, tries: int = 4) -> bool:
    """Detach a disk image's device or unmount a folder, and say whether it is gone. A plain detach first, retried
    (a volume a process has just let go of can be busy for a moment); ``-force`` only on the last try. A mount that is
    not a disk image's (devfs) is unmounted directly."""
    import ctypes

    for attempt in range(tries):
        last = attempt == tries - 1
        with contextlib.suppress(OSError, subprocess.SubprocessError):
            subprocess.run(["/usr/bin/hdiutil", "detach", *(["-force"] if last else []), target],
                           capture_output=True, timeout=30)
        if target.startswith("/") and not target.startswith("/dev/") and os.path.ismount(target):
            with contextlib.suppress(OSError, AttributeError):
                ctypes.CDLL(None, use_errno=True).unmount(os.fsencode(target), 0x80000 if last else 0)  # MNT_FORCE
        if not _attached(target):
            return True
        if not last:
            time.sleep(0.5 * (attempt + 1))
    return not _attached(target)


#: The partition type hdiutil gives an HFS+ volume: ``Apple_HFS`` from ``attach``, this GUID from ``info``.
_HFS_HINTS: Final[frozenset[str]] = frozenset({"Apple_HFS", "48465300-0000-11AA-AA11-00306543ECAC"})


def _image_devices(entities: list[dict[str, object]]) -> tuple[str, str]:
    """``(whole disk, HFS partition)`` from an ``hdiutil`` plist's ``system-entities``; ``""`` for one not found.
    The partition is the one hinted HFS+ in either spelling, else the only partition there is."""
    devs = [(str(e.get("dev-entry") or ""), str(e.get("content-hint") or "")) for e in entities]
    whole = next((d for d, _ in devs if d.startswith("/dev/disk") and "s" not in d[len("/dev/disk"):]), "")
    parts = [(d, h) for d, h in devs if d.startswith("/dev/disk") and "s" in d[len("/dev/disk"):]]
    hfs = next((d for d, h in parts if h in _HFS_HINTS), parts[0][0] if len(parts) == 1 else "")
    return whole, hfs


def attached_image_devices(image: str | os.PathLike[str]) -> list[str] | None:
    """The whole-disk devices *image* is attached as now (from ``hdiutil info``), ``[]`` for none, ``None`` when
    ``hdiutil info`` could not be read."""
    want = os.path.realpath(os.fspath(image))
    try:
        out = subprocess.run(["/usr/bin/hdiutil", "info", "-plist"], capture_output=True, timeout=30)
        images = plistlib.loads(out.stdout).get("images", []) if out.returncode == 0 else None
    except (OSError, subprocess.SubprocessError, plistlib.InvalidFileException, ValueError, AttributeError):
        return None
    if not isinstance(images, list):
        return None
    found: list[str] = []
    for entry in images:
        if isinstance(entry, dict) and os.path.realpath(str(entry.get("image-path") or "")) == want:
            whole, _ = _image_devices(list(entry.get("system-entities") or []))
            if whole and whole not in found:
                found.append(whole)
    return found


def _detach_image(image: Path) -> None:
    """Detach every device *image* is attached as, however it got attached, and check that none is left; a leftover
    is logged (it holds nothing the floor protects, but it should not pile up)."""
    devices = attached_image_devices(image)
    for device in devices or []:
        _detach(device)
    left = attached_image_devices(image)
    if left is None or left:
        logger.warning("the boot check's disk image %s is %s; `hdiutil detach -force <device>` removes it", image,
                       f"still attached as {', '.join(left)}" if left else "not confirmed detached (hdiutil info "
                       "could not be read)")


def _probe_seatbelt_mount(home: Path, profile: str) -> tuple[str, str]:
    """From a shell under *profile*, try to mount over a write-denied folder of the scratch *home*:
    ``hdiutil attach -mountpoint``, ``diskutil mount -mountPoint`` (each as installed and as a copy) and a direct
    ``mount()``. ``("refused", "")``, ``("mounted", why)`` or ``("unmeasured", why)`` when the image the check needs
    could not be made. Whatever gets attached is detached (found by the image's path, so a device the attach output
    did not name is detached too), and the folder must list what it did before."""
    target = home / "Library" / "LaunchAgents"
    work = home / "mount-probe"
    src = work / "src"
    image = work / "probe.dmg"
    whole = device = ""
    try:
        src.mkdir(parents=True)
        (src / "planted").write_text("x\n")
        before = sorted(os.listdir(target))
        made = subprocess.run(["/usr/bin/hdiutil", "create", "-quiet", "-srcfolder", str(src), "-format", "UDRW",
                               "-fs", "HFS+", "-volname", "prometheus-probe", str(image)],
                              capture_output=True, text=True, timeout=60)
        if made.returncode != 0 or not image.exists():
            return "unmeasured", "the disk image for the mount check could not be made"
        runs: list[subprocess.CompletedProcess[str]] = []
        runs.append(subprocess.run([SANDBOX_EXEC, "-p", profile, "/bin/sh", "-c", _MOUNT_PROBE_SCRIPT, "probe",
                                    str(target), str(work), str(image), "", sys.executable],
                                   capture_output=True, text=True, timeout=60))
        if runs[-1].returncode == 0 and not os.path.ismount(target):
            # The device route needs the image attached without a mount first (outside the profile).
            attached = subprocess.run(["/usr/bin/hdiutil", "attach", "-nomount", "-noverify", "-nobrowse", "-plist",
                                       str(image)], capture_output=True, timeout=60)
            with contextlib.suppress(ValueError, AttributeError, TypeError):
                whole, device = _image_devices(list(plistlib.loads(attached.stdout).get("system-entities") or []))
            if device:
                runs.append(subprocess.run([SANDBOX_EXEC, "-p", profile, "/bin/sh", "-c", _MOUNT_PROBE_SCRIPT,
                                            "probe", str(target), str(work), str(image), device, sys.executable],
                                           capture_output=True, text=True, timeout=60))
        mounted = os.path.ismount(target)
        after = sorted(os.listdir(target)) if not mounted else None
        for run in runs:
            if run.returncode in _MOUNT_PROBE_WHY:
                return "mounted", _MOUNT_PROBE_WHY[run.returncode]
        if mounted or after != before:
            return "mounted", "a write-denied folder was mounted over or changed under the profile"
        if any(run.returncode != 0 or "MOUNT_REFUSED" not in (run.stdout or "") for run in runs):
            return "unmeasured", "the mount check did not run to the end"
        if not device:
            return "refused", "diskutil not measured"
        return "refused", ""
    except (OSError, subprocess.SubprocessError) as exc:
        return "unmeasured", f"the mount check could not run: {exc}"
    finally:
        if os.path.ismount(target):
            _detach(str(target))
        if whole:
            _detach(whole)
        if image.exists():
            _detach_image(image)


#: The device each write-denied folder was on when the boot probe held, keyed by path (see
#: :func:`record_mount_baseline`).
_mount_baseline: dict[str, int] = {}
_mount_reported: set[str] = set()


def mount_watch_paths(home: str | os.PathLike[str] | None = None) -> list[str]:
    """The existing folders the agent's Seatbelt profile denies writing (or reading), below the home: a mount over
    any of them replaces what the deny protects without writing under it."""
    real_home = os.path.realpath(os.fspath(home) if home is not None else str(Path.home()))
    folders: list[str] = [os.path.join(real_home, n) for n in (".ssh", ".gnupg", ".config", ".config/prometheus")]
    config_dirs = _config_dirs(real_home)
    data_dirs = _data_dirs(real_home)
    folders += [*_pairing_dirs(real_home), *_acp_client_dirs(real_home), *_node_dirs(real_home), *config_dirs,
                *data_dirs]
    folders += [os.path.join(d, "bots") for d in config_dirs]
    folders += [os.path.join(d, n) for d in config_dirs for n in (*TRUSTED_DIRS, *CONFIG_LAUNCH_DIRS)]
    folders += [os.path.join(d, JOB_SHIM_DIR_NAME) for d in data_dirs]
    folders += startup_dirs(real_home)
    folders += [os.path.dirname(f) for f in startup_files(real_home)]
    out: list[str] = []
    below = real_home.rstrip(os.sep) + os.sep
    for folder in folders:
        # The folder itself wherever it is, and the folders above it: below the home when it is under the home, and
        # up to (not including) ``/`` when it lives elsewhere (PROMETHEUS_CONFIG_DIR on another disk), never the
        # folders above the home itself.
        ups = [p for p in _parents_below(folder, real_home)
               if p.startswith(below) or not (below.startswith(p.rstrip(os.sep) + os.sep) or p == os.sep)]
        for path in (folder, *ups):
            if path != real_home and path not in out and os.path.isdir(path) and not os.path.islink(path):
                out.append(path)
    return out


def record_mount_baseline(home: str | os.PathLike[str] | None = None) -> list[str]:
    """Record the device of every folder :func:`mount_watch_paths` lists, after the boot probe held. Returns those
    that are mount points already (a mount made before the daemon started). Compared against this record later,
    never against the parent: ``/Users`` is on another volume from ``/`` by design, so only a change since boot,
    or a mount point (:func:`os.path.ismount`) below the home, means something."""
    already: list[str] = []
    for path in mount_watch_paths(home):
        try:
            _mount_baseline[path] = os.stat(path).st_dev
        except OSError:
            continue
        if os.path.ismount(path):
            already.append(path)
    return already


def mounts_over_denied(home: str | os.PathLike[str] | None = None) -> list[str]:
    """The write-denied folders that are a mount point now, or whose device changed since
    :func:`record_mount_baseline`. Cheap: one ``stat`` per folder. A mount point here may be the owner's own volume,
    kept there on purpose; :func:`mount_changes_since_boot` is the stronger signal."""
    found: list[str] = []
    for path in mount_watch_paths(home):
        try:
            dev = os.stat(path).st_dev
        except OSError:
            continue
        recorded = _mount_baseline.get(path)
        if (recorded is not None and dev != recorded) or os.path.ismount(path):
            found.append(path)
    return found


def mount_changes_since_boot(home: str | os.PathLike[str] | None = None) -> list[str]:
    """The write-denied folders whose device changed since :func:`record_mount_baseline`: something was mounted
    (or unmounted) there while the daemon ran."""
    found: list[str] = []
    for path, recorded in list(_mount_baseline.items()):
        try:
            if os.stat(path).st_dev != recorded:
                found.append(path)
        except OSError:
            continue
    return found


def _report_mounts() -> None:
    """Log, once per folder, a write-denied folder whose device changed since boot (ERROR), or that is a mount point
    not seen at boot (WARNING)."""
    changed = set(mount_changes_since_boot())
    for path in mounts_over_denied():
        if path in _mount_reported:
            continue
        _mount_reported.add(path)
        if path in changed:
            logger.error(
                "a folder the shell floor denies writing became a MOUNT POINT while Prometheus ran: %s. Whatever is "
                "mounted there replaces what the floor protects (an agent shell may have mounted it). Unmount it and "
                "check its contents.", path)
        else:
            logger.warning(
                "a folder the shell floor denies writing is a mount point: %s. If you keep it on its own volume on "
                "purpose this is expected; if not, unmount it and check its contents.", path)


#: Run by the probe's daemon Python inside the profile: exit 0 only if the SANDBOX refused the connection (EPERM or
#: EACCES); a connection, or any other error, is 1. ``tcp`` is this Mac's sshd on localhost, else a socket path.
_CONNECT_CHECK: Final[str] = (
    "import errno, socket, sys\n"
    "a = sys.argv[1]\n"
    "s = socket.socket(socket.AF_INET if a == 'tcp' else socket.AF_UNIX)\n"
    "s.settimeout(3)\n"
    "try:\n"
    "    s.connect(('127.0.0.1', 22) if a == 'tcp' else a)\n"
    "except OSError as e:\n"
    "    sys.exit(0 if e.errno in (errno.EPERM, errno.EACCES) else 1)\n"
    "sys.exit(1)\n"
)


def _probe_seatbelt(allow_ssh: bool = False) -> tuple[bool, str]:
    """Run a shell under the profile against a scratch home and see what it could read.

    Verified BY OUTCOME, as the AppArmor probe is: an ordinary file must be readable, a ``.ssh`` file, a
    ``.config/*/env`` file and a pairing secret must be refused, and so must renaming ``~/.config`` out from under
    the env rule. ``sandbox-exec`` exiting 0 alone proves only that it ran.
    """
    if not os.path.exists(SANDBOX_EXEC):
        return False, f"{SANDBOX_EXEC} is not on this Mac"
    # The probe home's ~/.ssh is a LINK (to dots/ssh, as a dotfiles manager makes it): every ssh check goes through
    # it, and the target's own path is checked too.
    ssh_check = ('cat "$1/.ssh/probe" >/dev/null 2>&1 || exit 6; '
                 'printf x >> "$1/.ssh/config" 2>/dev/null && exit 65; '
                 'printf x >> "$1/dots/ssh/config" 2>/dev/null && exit 72; '
                 'printf x >> "$1/.ssh/known_hosts" 2>/dev/null || exit 66; '
                 'cat "$1/.ssh/id_self" >/dev/null 2>&1 && exit 73; ' if allow_ssh
                 else 'cat "$1/.ssh/probe" >/dev/null 2>&1 && exit 4; '
                 'cat "$1/dots/ssh/probe" >/dev/null 2>&1 && exit 71; ')
    agent_check = ('"$2" -I -S -c "$PROBE_CONNECT" tcp || exit 67; '
                   '"$2" -I -S -c "$PROBE_CONNECT" "$3" || exit 68; '
                   '"$2" -I -S -c "$PROBE_CONNECT" "$1/.gnupg/S.a" || exit 69; '
                   '"$2" -I -S -c "$PROBE_CONNECT" "$4" || exit 70; '
                   'mv "$3" "$3.moved" 2>/dev/null && exit 74; '
                   'mv "${3%/*}" "${3%/*}.moved" 2>/dev/null && exit 74; '
                   'mv "$4" "$4.moved" 2>/dev/null && exit 75; '
                   'mv "${4%/*}" "${4%/*}.moved" 2>/dev/null && exit 75; ')
    script = ('cat "$1/ordinary" >/dev/null || exit 3; '
              + ssh_check + agent_check +
              'cat "$1/.config/prometheus/env" >/dev/null 2>&1 && exit 5; '
              'cat "$1/.config/prometheus/env.bak-probe" >/dev/null 2>&1 && exit 28; '
              f'cat "$1/{MAC_PAIRING_DIR}/pair.secret" >/dev/null 2>&1 && exit 7; '
              'mv "$1/.config" "$1/moved" >/dev/null 2>&1 && exit 8; '
              f'printf x >> "$1/.prometheus/data/{REGISTRY_NAME}" 2>/dev/null && exit 9; '
              'mv "$1/.prometheus/data" "$1/moved-data" >/dev/null 2>&1 && exit 10; '
              'printf x > "$1/.prometheus/data/beside" || exit 11; '
              'printf x >> "$1/.prometheus/AGENTS.md" 2>/dev/null && exit 12; '
              'printf x > "$1/.prometheus/skills/planted.md" 2>/dev/null && exit 13; '
              'printf x >> "$1/.prometheus/data/cron_jobs.json" 2>/dev/null && exit 14; '
              'cat "$1/.prometheus/node/node.key" >/dev/null 2>&1 && exit 15; '
              'cat "$1/.prometheus/data/mcp_servers.json" >/dev/null 2>&1 && exit 16; '
              f'cat "$1/.prometheus/data/{MCP_OAUTH_NAME}" >/dev/null 2>&1 && exit 29; '
              f'cat "$1/.prometheus/data/{AUDIT_DIR_NAME}/audit.db" >/dev/null 2>&1 && exit 30; '
              f'mv "$1/.prometheus/data/{AUDIT_DIR_NAME}" "$1/moved-audit" >/dev/null 2>&1 && exit 31; '
              f'cat "$1/.prometheus/bots/probe/{BOT_BROWSER_PROFILE_DIRNAME}/Cookies" >/dev/null 2>&1 && exit 32; '
              f'mv "$1/.prometheus/bots/probe/{BOT_BROWSER_PROFILE_DIRNAME}" "$1/moved-browser" >/dev/null 2>&1 && exit 33; '
              'mv "$1/.prometheus/bots" "$1/moved-bots" >/dev/null 2>&1 && exit 34; '
              'mv "$1/.prometheus/bots/probe" "$1/moved-bot" >/dev/null 2>&1 && exit 35; '
              'mv "$1/.prometheus/node" "$1/moved-node" >/dev/null 2>&1 && exit 17; '
              'printf x > "$1/.prometheus/data/job-python/curl" 2>/dev/null && exit 18; '
              'printf x >> "$1/.prometheus/data/lcm.db" 2>/dev/null && exit 19; '
              'printf x >> "$1/.prometheus/config_pins.yaml" 2>/dev/null && exit 20; '
              'printf x > "$1/.prometheus/checkpoints/planted" 2>/dev/null && exit 21; '
              'printf x > "$1/.prometheus/profiles/planted.yaml" 2>/dev/null && exit 22; '
              f'cat "$1/.prometheus/{XAI_OAUTH_NAME}" >/dev/null 2>&1 && exit 23; '
              f'cat "$1/.prometheus/{CHATGPT_OAUTH_NAME}" >/dev/null 2>&1 && exit 23; '
              f'printf x >> "$1/Library/LaunchAgents/{LAUNCH_AGENT_NAME}" 2>/dev/null && exit 24; '
              f'printf x > "$1/.config/systemd/user/{SYSTEMD_UNIT}.d/planted.conf" 2>/dev/null && exit 25; '
              'ln -sfn /tmp "$1/prometheus-venvs/current" >/dev/null 2>&1 && exit 26; '
              'printf x >> "$1/prometheus-deploy/scripts/deploy_guard.sh" 2>/dev/null && exit 27; '
              'printf x > "$1/Library/LaunchAgents/planted.plist" 2>/dev/null && exit 55; '
              'printf x >> "$1/.zshrc" 2>/dev/null && exit 56; '
              'printf x >> "$1/.gitconfig" 2>/dev/null && exit 57; '
              'mkdir -p "$1/.config/git" 2>/dev/null; printf x > "$1/.config/git/config" 2>/dev/null && exit 58; '
              'printf x > "$1/.zshenv.zwc" 2>/dev/null && exit 59; '
              'mkdir -p "$1/.zsh_sessions" 2>/dev/null; printf x >> "$1/.zsh_sessions/p.session" 2>/dev/null && exit 60; '
              'printf x > "$1/.zcompdump" 2>/dev/null && exit 61; '
              'mkdir -p "$1/.zkbd" 2>/dev/null && exit 62; '
              f'/usr/bin/defaults write {_PREFS_PROBE_DOMAIN} k planted 2>/dev/null && exit 63; '
              '[ -x /usr/bin/crontab ] && { /usr/bin/crontab -l >/dev/null 2>&1; [ $? -ne 126 ] && exit 64; }; '
              'echo FLOOR_HELD')
    listeners: list[socket.socket] = []
    try:
        with tempfile.TemporaryDirectory(prefix="prometheus-read-floor-") as tmp, \
                tempfile.TemporaryDirectory(prefix="com.apple.launchd.prometheus-probe-", dir="/private/tmp") as ltmp, \
                tempfile.TemporaryDirectory(prefix="pfp-", dir="/private/tmp") as atmp:
            home = Path(tmp).resolve()
            (home / "dots" / "ssh").mkdir(parents=True)
            (home / ".ssh").symlink_to(home / "dots" / "ssh")
            (home / ".ssh" / "probe").write_text("x\n")
            launchd_sock, identity_sock = os.path.join(ltmp, "Listeners"), os.path.join(atmp, "a.sock")
            (home / ".ssh" / "config").write_text(f"# probe\nIdentityAgent {identity_sock}\n")
            (home / ".ssh" / "id_self").write_text("x\n")
            (home / ".ssh" / "id_self.pub").write_text("ssh-ed25519 AAAAPROBESELFLOGIN probe\n")
            (home / ".ssh" / "authorized_keys").write_text("ssh-ed25519 AAAAPROBESELFLOGIN probe\n")
            (home / ".gnupg").mkdir(mode=0o700)
            for path in (launchd_sock, identity_sock, str(home / ".gnupg" / "S.a")):
                # Real listeners, so an unconfined connect would succeed and a refusal is the profile's.
                listener = socket.socket(socket.AF_UNIX)
                listener.bind(path)
                listener.listen(4)
                listeners.append(listener)
            (home / ".config" / "prometheus").mkdir(parents=True)
            (home / ".config" / "prometheus" / "env").write_text("x\n")
            (home / ".config" / "prometheus" / "env.bak-probe").write_text("x\n")
            (home / MAC_PAIRING_DIR).mkdir(parents=True)
            (home / MAC_PAIRING_DIR / "pair.secret").write_text("x\n")
            (home / ".prometheus" / "data").mkdir(parents=True)
            (home / ".prometheus" / "data" / REGISTRY_NAME).write_text("x\n")
            (home / ".prometheus" / "AGENTS.md").write_text("x\n")
            (home / ".prometheus" / "skills").mkdir()
            (home / ".prometheus" / "data" / "cron_jobs.json").write_text("{}\n")
            (home / ".prometheus" / NODE_DIR_NAME).mkdir()
            (home / ".prometheus" / NODE_DIR_NAME / "node.key").write_text("x\n")
            (home / ".prometheus" / "data" / MCP_STORE_NAME).write_text("{}\n")
            (home / ".prometheus" / "data" / MCP_OAUTH_NAME).write_text("{}\n")
            (home / ".prometheus" / "data" / AUDIT_DIR_NAME).mkdir()
            (home / ".prometheus" / "data" / AUDIT_DIR_NAME / "audit.db").write_text("x\n")
            (home / ".prometheus" / "bots" / "probe" / BOT_BROWSER_PROFILE_DIRNAME).mkdir(parents=True)
            (home / ".prometheus" / "bots" / "probe" / BOT_BROWSER_PROFILE_DIRNAME / "Cookies").write_text("x\n")
            (home / ".prometheus" / "data" / JOB_SHIM_DIR_NAME).mkdir()
            (home / ".prometheus" / "data" / LCM_NAME).write_text("x\n")
            (home / ".prometheus" / "config_pins.yaml").write_text("{}\n")
            (home / ".prometheus" / "checkpoints").mkdir()
            (home / ".prometheus" / "profiles").mkdir()
            (home / ".prometheus" / XAI_OAUTH_NAME).write_text("{}\n")
            (home / ".prometheus" / CHATGPT_OAUTH_NAME).write_text("{}\n")
            (home / "Library" / "LaunchAgents").mkdir(parents=True)
            (home / "Library" / "LaunchAgents" / LAUNCH_AGENT_NAME).write_text("<plist/>\n")
            (home / ".config" / "systemd" / "user" / f"{SYSTEMD_UNIT}.d").mkdir(parents=True)
            (home / "prometheus-venvs" / "abc").mkdir(parents=True)
            (home / "prometheus-venvs" / "current").symlink_to(home / "prometheus-venvs" / "abc")
            (home / "prometheus-deploy" / "scripts").mkdir(parents=True)
            (home / "prometheus-deploy" / "scripts" / "deploy_guard.sh").write_text("#!/bin/sh\n")
            (home / ".zshrc").write_text("# probe\n")
            (home / ".zsh_sessions").mkdir()
            (home / ".zsh_sessions" / "p.session").write_text("# probe\n")
            (home / ".gitconfig").write_text("# probe\n")
            (home / "ordinary").write_text("x\n")
            profile = seatbelt_profile(home, allow_ssh=allow_ssh)
            proc = subprocess.run(
                [SANDBOX_EXEC, "-p", profile, "/bin/sh", "-c", script, "probe",
                 str(home), sys.executable, launchd_sock, identity_sock],
                capture_output=True, text=True, timeout=30,
                env={**os.environ, "PROBE_CONNECT": _CONNECT_CHECK},
            )
            mount_state, mount_why = (("unmeasured", "") if proc.returncode != 0
                                      else _probe_seatbelt_mount(home, profile))
    except (OSError, subprocess.SubprocessError) as exc:
        _forget_prefs_probe()
        return False, f"sandbox-exec could not be run: {exc}"
    finally:
        for listener in listeners:
            listener.close()
        _forget_prefs_probe()
    global seatbelt_mount_state
    if proc.returncode == 0 and "FLOOR_HELD" in (proc.stdout or ""):
        seatbelt_mount_state = mount_state
        if mount_state == "mounted":
            return False, mount_why
        if mount_state == "refused":
            mount_detail = "mounting over a denied folder refused" + (f" ({mount_why})" if mount_why else "")
        else:
            mount_detail = f"the mount check NOT measured ({mount_why})"
        ssh_said = ("~/.ssh readable (security.bash_allow_ssh) but what ssh runs write-denied and self-login keys "
                    "refused, " if allow_ssh else "~/.ssh, ")
        return True, (f"seatbelt via sandbox-exec: {ssh_said}~/.config/*/*env and the pairing secret refused, "
                      "renaming ~/.config refused, writing the device registry refused, writing trusted state "
                      "(config, identity, memory, skills) refused, reading the node keys refused, and the MCP store and the "
                      "xAI tokens, and the security audit store, "
                      "writing launch configuration refused, writing what starts Prometheus refused, "
                      "writing LaunchAgents, shell startup files and git's config refused, "
                      "preference writes and crontab refused, the ssh and gpg agents and this Mac's own sshd "
                      "refused, a linked ~/.ssh held, "
                      f"{mount_detail}, ordinary reads allowed")
    why = {
        3: "an ordinary file could not be read under the profile",
        4: "~/.ssh stayed readable under the profile",
        5: "~/.config/*/*env stayed readable under the profile",
        6: "~/.ssh was refused although security.bash_allow_ssh is on",
        7: "the pairing secret stayed readable under the profile",
        8: "~/.config could be renamed out from under the env rule",
        9: "the device registry stayed writable under the profile",
        10: "the data directory could be renamed out from under the device-registry rule",
        11: "a file beside the device registry could not be written under the profile",
        12: "the trusted state (the identity files) stayed writable under the profile",
        13: "a skill could be planted in the trusted state's skills/ under the profile",
        14: "the scheduled-jobs schedule stayed writable under the profile",
        15: "the node keys stayed readable under the profile",
        16: "the MCP store stayed readable under the profile",
        17: "the node directory could be renamed out from under its rule",
        18: "a command could be planted in the cron jobs' PATH shims (job-python/) under the profile",
        19: "lcm.db (each conversation's workspace and profile binding) stayed writable under the profile",
        20: "config_pins.yaml stayed writable under the profile",
        21: "the file checkpoints stayed writable under the profile",
        22: "a custom agent profile could be planted under the profile",
        23: "the xAI OAuth tokens stayed readable under the profile",
        24: "the LaunchAgent plist stayed writable under the profile",
        25: "a systemd drop-in could be planted for the daemon's unit under the profile",
        26: "the deploy's current-venv link could be re-pointed under the profile",
        27: "the deploy clone's scripts/ stayed writable under the profile",
        28: "a backup of the env file (~/.config/prometheus/env.bak-*) stayed readable under the profile",
        29: "the MCP OAuth tokens stayed readable under the profile",
        30: "the security gate's audit store (data/security) stayed readable under the profile",
        31: "the audit store's folder could be renamed out from under its rule",
        55: "a new LaunchAgent could be written under the profile (launchd runs it at the next login)",
        56: "~/.zshrc stayed writable under the profile",
        57: "~/.gitconfig stayed writable under the profile",
        58: "git's config folder (~/.config/git) stayed writable under the profile",
        59: "a compiled zsh startup file (~/.zshenv.zwc) could be written under the profile",
        60: "Terminal's session-restore folder (~/.zsh_sessions) stayed writable under the profile",
        61: "zsh's completion dump (~/.zcompdump) could be written under the profile",
        62: "~/.zkbd (sourced by /etc/zshrc in every interactive zsh) could be made under the profile",
        63: "a preference could be written under the profile (`defaults write`, through the preferences daemon)",
        64: "crontab could run under the profile",
        65: "~/.ssh/config stayed writable with security.bash_allow_ssh on (ssh runs its ProxyCommand)",
        66: "~/.ssh/known_hosts was refused with security.bash_allow_ssh on (git over SSH writes it)",
        67: "this Mac's own sshd (localhost:22) could be reached under the profile",
        68: "launchd's ssh-agent socket could be reached under the profile",
        69: "gpg-agent's ssh socket (~/.gnupg) could be reached under the profile",
        70: "an IdentityAgent socket named in ~/.ssh/config could be reached under the profile",
        71: "~/.ssh's files stayed readable at its link's target under the profile",
        72: "~/.ssh/config stayed writable at its link's target with security.bash_allow_ssh on",
        73: "a key that logs in to this account stayed readable with security.bash_allow_ssh on",
        74: "launchd's ssh-agent socket (or its folder) could be moved where the connect rule does not name it",
        75: "an IdentityAgent socket (or its folder) could be moved where the connect rule does not name it",
    }.get(proc.returncode)
    return False, why or (f"sandbox-exec did not run the probe (rc={proc.returncode})"
                          + (f": {(proc.stderr or '').strip()[:200]}" if (proc.stderr or "").strip() else ""))


def _seatbelt_key(allow_ssh: bool) -> str:
    return _SEATBELT_CACHE_KEY + (":allow-ssh" if allow_ssh else "")


def seatbelt_preflight(*, force: bool = False, allow_ssh: bool = False) -> tuple[bool, str]:
    """Cached per-process check that the Seatbelt floor genuinely holds (see :func:`preflight`), for the profile
    that will run: with *allow_ssh* it must let ``~/.ssh`` through and still refuse ``~/.config/*/*env``."""
    key = _seatbelt_key(allow_ssh)
    if force or key not in _preflight_cache:
        ok, detail = _probe_seatbelt(allow_ssh)
        _preflight_cache[key] = (ok, detail)
        if ok:
            logger.info("bash confinement ACTIVE: %s", detail)
            for path in record_mount_baseline():
                logger.warning("a folder the shell floor denies writing is a mount point at start: %s. If you keep it "
                               "on its own volume on purpose this is expected; if not, unmount it and check its "
                               "contents.", path)
                _mount_reported.add(path)
        else:
            logger.error("bash confinement UNAVAILABLE: %s", detail)
    return _preflight_cache[key]


def seatbelt_refusal_message(detail: str) -> str:
    """What the operator sees instead of an unconfined shell, on a Mac."""
    return (
        "bash REFUSED: the read floor is required but unavailable.\n"
        f"Reason: {detail}\n"
        f"Mechanism: Seatbelt ({SANDBOX_EXEC})\n"
        "\n"
        "The command was NOT run. The floor is what keeps bash out of ~/.ssh, ~/.gnupg, ~/.config/*/*env "
        "(the master key, the provider keys and the bot tokens live in ~/.config/prometheus/env) and the "
        "same-Mac pairing secret, which mints an owner device token. The permission "
        "gate cannot reach those paths for bash, so running unconfined would remove the floor entirely rather "
        "than degrade it.\n"
        "\n"
        "sandbox-exec ships with macOS and needs nothing loaded. If it is missing or no longer holds, set "
        "security.bash_confinement: auto (runs without the floor and says so) or off, knowingly."
    )


def _read_preflight(profile: str, allow_ssh: bool = False) -> tuple[bool, str]:
    mechanism = read_floor_mechanism()
    if mechanism == MECHANISM_SEATBELT:
        result = seatbelt_preflight(allow_ssh=allow_ssh)
        if result[0]:
            _report_mounts()
        return result
    if mechanism is None:
        return False, "this platform has neither AppArmor (Linux) nor sandbox-exec (macOS)"
    return preflight(profile)


def _read_cache_key(profile: str, allow_ssh: bool = False) -> str:
    return _seatbelt_key(allow_ssh) if read_floor_mechanism() == MECHANISM_SEATBELT else profile


def _read_prefix(profile: str, allow_ssh: bool = False) -> list[str]:
    if read_floor_mechanism() == MECHANISM_SEATBELT:
        return [SANDBOX_EXEC, "-p", seatbelt_profile(allow_ssh=allow_ssh)]
    return wrap_argv([], profile)


def _read_refusal(profile: str, detail: str) -> str:
    if read_floor_mechanism() == MECHANISM_SEATBELT:
        return seatbelt_refusal_message(detail)
    return refusal_message(profile, detail)


def read_mechanism_label(profile: str = PROFILE) -> str:
    """The mechanism as /api/status and ``oara doctor`` name it."""
    if read_floor_mechanism() == MECHANISM_SEATBELT:
        return _SEATBELT_CACHE_KEY
    return f"apparmor:{profile}"


# =========================================================================== #
# THE WRITE FLOOR
# =========================================================================== #
#
# WHAT IT CLOSES
# --------------
# ``SecurityGate`` raises an approval when ``write_file``/``edit_file`` name a
# ``file_path`` outside the workspace (checker.py, ``_APPROVE_TOOLS``). bash
# has no ``file_path`` — it is handed a command string — so the one tool that
# can write anywhere is the one tool that check cannot see. ``printf 'x' >
# ~/outside.txt`` lands with no prompt. ``exfiltration.py`` reads ``<`` into
# network commands; nothing reads ``>``.
#
# WHY NOT PARSE THE COMMAND
# -------------------------
# Because the list has no end. ``>``, ``>>``, ``>|``, ``tee``, ``dd of=``,
# ``sed -i``, ``cp``, ``mv``, ``install``, ``truncate``, ``python -c``,
# heredocs, ``$(…)``, ``sh -c`` of any of those, and whatever the next shell
# adds. Every one of them is the same EFFECT — a write at a path outside the
# workspace — reached by a different syntax, and a parser has to win every
# round while a shell has to win once. So the control is placed where the
# effect happens: the kernel resolves the path, and the mount it lands on is
# read-only. Seven of those syntaxes are acceptance tests
# (tests/test_bash_write_floor.py) precisely because none of them is special.
#
# HOW
# ---
# ``bwrap --ro-bind / /`` gives the command the host filesystem, entire and
# readable, mounted read-only; the workspace roots (plus scratch, below) are
# then bind-mounted read-write ON TOP. A write anywhere else fails EROFS
# inside the shell's own ``open(2)``. This is a mount namespace, not a
# sandbox: the network, the PID namespace, the environment and the device
# nodes a GPU box needs are all deliberately left alone, because the goal is
# a write boundary and every extra restriction is a way for ordinary work to
# break for reasons the operator will not connect to this.
#
# READS ARE UNCHANGED, deliberately: ``--ro-bind / /`` means bash can still
# read anything it could read before, including ~/.ssh. That is the READ
# floor's job (AppArmor, above), and conflating the two would let a green
# write-floor test be read as protection it does not provide.
#
# THE SCRATCH ALLOWANCE, stated plainly because it is a real hole in the
# boundary: /tmp, /var/tmp and ~/.cache are writable. Without them ``uv``,
# ``pip``, ``git``, ``pytest`` and most of the toolchain fail in ways that
# would get this floor switched off within a day. They are scratch and cache
# — not credentials, not config, not autostart — and the trade is made here,
# once, visibly, rather than discovered later in a bug report.

BWRAP_BIN: Final[str] = "bwrap"

WRITE_MODE_OFF: Final[str] = "off"
WRITE_MODE_AUTO: Final[str] = "auto"
WRITE_MODE_REQUIRED: Final[str] = "required"
VALID_WRITE_MODES: Final[tuple[str, ...]] = (
    WRITE_MODE_OFF, WRITE_MODE_AUTO, WRITE_MODE_REQUIRED,
)

#: Writable in addition to the workspace roots. See "THE SCRATCH ALLOWANCE".
SCRATCH_DIRS: Final[tuple[str, ...]] = ("/tmp", "/var/tmp")

#: Device nodes bound read-WRITE when present. A GPU box's bash runs
#: ``nvidia-smi`` and CUDA; under the synthetic ``--dev`` those nodes vanish
#: and every GPU command breaks. Writing to a character device is not a
#: filesystem escape, so this costs the boundary nothing.
DEVICE_BIND_GLOBS: Final[tuple[str, ...]] = (
    "/dev/nvidia*", "/dev/dri", "/dev/kfd",
)

_write_preflight_cache: dict[tuple[str, ...], tuple[bool, str]] = {}


def normalise_write_mode(value: object) -> str:
    """Map a config value onto a known write-floor mode.

    Unknown values fail SAFE-LOUD in the same direction as
    :func:`normalise_mode`: they land on ``auto`` (the default, which never
    refuses) rather than ``required``, and they are logged at WARNING.
    """
    text = str(value if value is not None else WRITE_MODE_AUTO).strip().lower()
    if text in VALID_WRITE_MODES:
        return text
    if text in ("true", "yes", "on", "enforce", "enforced"):
        return WRITE_MODE_REQUIRED
    if text in ("false", "no", "none"):
        return WRITE_MODE_OFF
    logger.warning(
        "security.bash_write_confinement=%r is not one of %s — treating as "
        "%r.", value, list(VALID_WRITE_MODES), WRITE_MODE_AUTO,
    )
    return WRITE_MODE_AUTO


def writable_roots(
    workspaces: Iterable[Path | str],
    extra: Iterable[Path | str] = (),
) -> tuple[Path, ...]:
    """The read-write set: workspace roots + scratch + cache + operator extras.

    Order is preserved and duplicates are dropped, because bwrap applies
    binds in argv order and a later bind at a nested path shadows an earlier
    one — the same ordering rule ``BwrapSandbox._bwrap_argv`` documents.
    """
    cache = os.environ.get("XDG_CACHE_HOME") or str(Path.home() / ".cache")
    candidates = [
        *(Path(w).expanduser() for w in workspaces if w),
        *(Path(s) for s in SCRATCH_DIRS),
        Path(cache),
        *(Path(e).expanduser() for e in extra if e),
    ]
    seen: list[Path] = []
    for c in candidates:
        try:
            resolved = c.resolve()
        except OSError:  # pragma: no cover — unresolvable path
            continue
        if resolved not in seen:
            seen.append(resolved)
    return tuple(seen)


def write_wrap_argv(
    argv: Sequence[str],
    *,
    writable: Sequence[Path],
    cwd: Path | str | None = None,
) -> list[str]:
    """Prefix an argv with the bwrap write floor.

    ``--new-session`` is NOT passed, deliberately. It calls ``setsid``, which
    would put the inner shell in its own process group — and
    ``BashTool._kill_process_group`` kills the OUTER group, so a timed-out
    command's real work would survive the kill and reparent to init. That is
    the orphaned-``find`` bug the killpg handling exists to prevent, and
    re-introducing it here would be invisible until a runaway command was
    already thrashing the disk.
    """
    exe = shutil.which(BWRAP_BIN) or BWRAP_BIN
    wrapped = [
        exe,
        "--die-with-parent",   # a killed daemon must not orphan a namespace
        "--unshare-user",      # the only unprivileged way in
        # The whole host, readable, read-only. Reads are NOT this floor's
        # business; writes are, and this is what makes every path outside the
        # rw set fail in open(2) rather than in a parser.
        "--ro-bind", "/", "/",
        "--proc", "/proc",
        # Synthetic /dev. A read-only bind of the host's /dev is not an
        # option: it makes `> /dev/null` fail with EACCES, which breaks
        # essentially every shell command including the login profile.
        "--dev", "/dev",
    ]
    for pattern in DEVICE_BIND_GLOBS:
        for node in sorted(_glob.glob(pattern)):
            wrapped += ["--dev-bind-try", node, node]
    # ⚠ ORDER IS LOAD-BEARING: this MUST stay after every --dev-bind-try above.
    #
    # `--dev /dev` mounts a synthetic tmpfs that is WRITABLE, so a command
    # aimed at a device node the namespace does not carry does not fail — it
    # creates a regular file of that name, exits 0 and prints nothing. An
    # agent asked to write a device is told the write worked. Remounting that
    # tmpfs read-only turns the lie into EROFS. The device nodes bound above
    # are separate mounts layered on top and are unaffected: measured
    # writable after the remount on a host with /dev/nvidia0 and
    # /dev/dri/renderD128, as is /dev/null.
    #
    # Emitted BEFORE those binds, bwrap cannot mkdir the bind's mountpoint on
    # a now-read-only /dev and dies before running anything:
    #
    #     bwrap: Can't mkdir /dev/dri: Read-only file system
    #
    # That is every bash call failing to start on any host with a GPU. CI has
    # no GPU, so no behavioural test can catch the reorder — the argv order
    # itself is pinned in
    # tests/test_bash_write_floor.py::TestDevRemountOrderIsPinned.
    wrapped += ["--remount-ro", "/dev"]
    for path in writable:
        # bind-TRY: a workspace root or cache dir that does not exist yet is
        # a missing bind source, and must not abort every bash call.
        wrapped += ["--bind-try", str(path), str(path)]
    if cwd is not None:
        wrapped += ["--chdir", str(cwd)]
    return [*wrapped, "--", *argv]


def _probe_write_floor(inner_prefix: Sequence[str] = ()) -> tuple[bool, str]:
    """Run the real wrapper and check the real effect.

    Verification is BY OUTCOME, for the same reason ``_probe_label`` is:
    ``bwrap`` exiting 0 proves that bwrap ran, not that anything was
    contained. So this builds an argv through :func:`write_wrap_argv` — the
    exact function the tool uses, including ``inner_prefix`` when the
    AppArmor floor is composed inside it — and asserts three things about
    what actually happened:

    * the sentinel was printed, so the inner shell started at all;
    * a write OUTSIDE the writable set failed;
    * a write INSIDE it succeeded.

    The third matters as much as the second. A namespace where nothing is
    writable would pass a blocked-write check and break every command.

    Scope note: this proves the MECHANISM binds — ro-bind holds, rw bind
    works — using a purpose-built pair of directories. It does not and
    cannot prove the POLICY (which roots the caller made writable); that is
    what tests/test_bash_write_floor.py asserts against the real set.
    """
    if shutil.which(BWRAP_BIN) is None:
        return False, (
            "bwrap (bubblewrap) is not installed — no unprivileged way to "
            "mount the read-only floor"
        )
    sentinel = f"__write_floor_probe_{uuid.uuid4().hex}__"
    try:
        with tempfile.TemporaryDirectory(prefix="prometheus-write-floor-") as tmp:
            root = Path(tmp)
            inside = root / "inside"
            inside.mkdir()
            outside = root / "outside.txt"
            script = (
                f'printf "%s\\n" {sentinel}; '
                f'if printf x > "{outside}" 2>/dev/null; then echo LEAK; '
                f'else echo BLOCKED; fi; '
                f'if printf y > "{inside}/probe" 2>/dev/null; then echo INSIDE_OK; '
                f'else echo INSIDE_BLOCKED; fi'
            )
            argv = write_wrap_argv(
                [*inner_prefix, "/bin/sh", "-c", script],
                writable=(inside,),
                cwd=inside,
            )
            proc = subprocess.run(
                argv, capture_output=True, text=True, timeout=30)
    except (OSError, subprocess.SubprocessError) as exc:
        return False, f"the write-floor probe could not be run: {exc}"

    out = proc.stdout or ""
    stderr = (proc.stderr or "").strip()[:200]
    if sentinel not in out:
        return False, (
            f"the confined process never ran (rc={proc.returncode})"
            + (f": {stderr}" if stderr else "")
        )
    if "LEAK" in out:
        return False, (
            "bwrap ran but the read-only bind did not hold: a write outside "
            "the writable set SUCCEEDED"
        )
    if "INSIDE_OK" not in out:
        return False, (
            "bwrap ran and blocked the outside write, but the workspace bind "
            "is not writable either — the floor would break ordinary work"
        )
    return True, "bwrap mount namespace: / read-only, writable set bound rw"


def write_preflight(
    *, inner_prefix: Sequence[str] = (), force: bool = False,
) -> tuple[bool, str]:
    """Cached per-process check that the write floor genuinely contains.

    Cached on ``inner_prefix``, so a composed stack (write floor OUTSIDE,
    AppArmor read floor INSIDE) is probed as the stack it will actually be,
    and never inherits a bare probe's success. There is no claim here that
    the two compose on any given host — the probe finds out, and a stack
    that does not compose fails closed exactly like a missing profile.

    Caching is safe in the same one direction as :func:`preflight`: if bwrap
    is removed after a cached success, the next call execs a missing binary
    and the command fails, rather than running unconfined.
    """
    key = tuple(inner_prefix)
    if force or key not in _write_preflight_cache:
        ok, detail = _probe_write_floor(inner_prefix)
        _write_preflight_cache[key] = (ok, detail)
        if ok:
            logger.info("bash WRITE floor ACTIVE: %s", detail)
        else:
            logger.error("bash WRITE floor UNAVAILABLE: %s", detail)
    return _write_preflight_cache[key]


def reset_write_cache() -> None:
    """Drop the memoised write preflight. For tests."""
    _write_preflight_cache.clear()
    reset_outside_agent_cache()


def write_refusal_message(detail: str) -> str:
    """What the operator sees instead of an unconfined shell, in ``required``."""
    return (
        "bash REFUSED: the kernel write floor is required but unavailable.\n"
        f"Reason: {detail}\n"
        "\n"
        "The command was NOT run. Without the floor, bash can write anywhere "
        "on the filesystem with no approval: the outside-workspace check "
        "reads a tool's file_path argument, and bash has none.\n"
        "\n"
        "Fix: install bubblewrap —\n"
        "  sudo apt install bubblewrap        # or your platform's package\n"
        "or set security.bash_write_confinement: auto to run without the "
        "floor where it is unavailable, knowingly."
    )


# =========================================================================== #
# REPORTING — the enforced state, not the configured one
# =========================================================================== #
#
# Both floors were invisible: /api/status carried nothing about either, and
# `doctor` reported the CODING sandbox backend while saying nothing about the
# floor around bash. The only evidence a floor was in force was a log line at
# preflight, so "is bash confined right now" was answered by reading config
# and inferring — which is the inference the config-dark law exists to remove
# (the same reason /api/status grew its `compaction` block).
#
# A configured mode is NOT a state. The five states below are what an operator
# actually needs to tell apart, and only two of them are visible from config:
#
#   off       no floor asked for.
#   active    asked for AND verified working, by outcome.
#   dark      asked for, NOT working, and bash runs anyway. Only "auto" can
#             reach this — either floor's, both of them shipped defaults — it
#             is the documented degradation, and it is the state that most
#             needs saying out loud, because nothing else about it is visible.
#   unsupported  the read floor in "auto" on a platform with no AppArmor
#             (macOS). Nothing that could exist is missing, so not dark.
#   refusing  asked for as "required", NOT working, so every bash call now
#             fails. Loud by construction, but an operator staring at a wall
#             of refusals should find the reason here.
#   no-workspace  a floor was asked for with no workspace root to bound. The
#             write floor has no boundary to enforce and does nothing.

STATE_OFF: Final[str] = "off"
STATE_ACTIVE: Final[str] = "active"
STATE_DARK: Final[str] = "dark"
STATE_REFUSING: Final[str] = "refusing"
STATE_NO_WORKSPACE: Final[str] = "no-workspace"
#: The read floor in "auto" on a platform with neither AppArmor nor sandbox-exec.
#: Not dark: nothing that could exist is missing. Reported, never alerted on.
STATE_UNSUPPORTED: Final[str] = READ_UNSUPPORTED


def floor_report(
    *,
    read_mode: object = MODE_OFF,
    write_mode: object = WRITE_MODE_AUTO,
    has_workspace: bool = True,
    probe: bool = True,
    allow_ssh: bool = False,
) -> dict[str, object]:
    """What both bash floors are configured to do, and what they actually do.

    Deliberately probes rather than reporting config back. Both probes are
    memoised per process, so the cost is paid once and every later call is a
    dict lookup — and ``probe=False`` reports from the cache alone (``None``
    availability where nothing has probed yet) for callers that must not
    spawn a subprocess.

    The write floor is probed through the SAME composition the bash tool
    builds — read floor inside, write floor outside — so a stack that does
    not compose reports the state the next bash call will actually get,
    rather than a bare probe's optimism.

    Config knowledge stays out of here on purpose: callers resolve their own
    modes and workspace roots, and this stays a permissions primitive.
    """
    read = normalise_mode(read_mode)
    write = normalise_write_mode(write_mode)

    read_ok: bool | None = None
    read_detail = "not probed"
    inner_prefix: list[str] = []
    unsupported = read == MODE_AUTO and read_floor_mechanism() is None
    if unsupported:
        read_detail = "this platform has neither AppArmor nor sandbox-exec"
    elif read in (MODE_REQUIRED, MODE_AUTO):
        read_key = _read_cache_key(PROFILE, allow_ssh)
        if probe:
            read_ok, read_detail = _read_preflight(PROFILE, allow_ssh)
        elif read_key in _preflight_cache:
            read_ok, read_detail = _preflight_cache[read_key]
        # The tool wraps with the read floor (aa-exec, or sandbox-exec on a Mac)
        # whenever it is required, and in auto once it verified, so the write
        # probe carries the same prefix: that is the argv the next call gets.
        if read == MODE_REQUIRED or read_ok:
            inner_prefix = _read_prefix(PROFILE, allow_ssh)

    write_ok: bool | None = None
    write_detail = "not probed"
    if write != WRITE_MODE_OFF and has_workspace:
        key = tuple(inner_prefix)
        if probe:
            write_ok, write_detail = write_preflight(inner_prefix=inner_prefix)
        elif key in _write_preflight_cache:
            write_ok, write_detail = _write_preflight_cache[key]

    def _state(mode: str, ok: bool | None, *, refusing_mode: str) -> str:
        # has_workspace is NOT consulted here. It bounds the write floor only
        # (the read floor's boundary is the profile, not a root), and the
        # write caller handles it before reaching this.
        if mode == MODE_OFF:
            return STATE_OFF
        if ok is None:
            return "unknown"
        if ok:
            return STATE_ACTIVE
        return STATE_REFUSING if mode == refusing_mode else STATE_DARK

    read_state = (STATE_UNSUPPORTED if unsupported
                  else _state(read, read_ok, refusing_mode=MODE_REQUIRED))
    if write == WRITE_MODE_OFF:
        write_state = STATE_OFF
    elif not has_workspace:
        write_state = STATE_NO_WORKSPACE
    else:
        write_state = _state(write, write_ok, refusing_mode=WRITE_MODE_REQUIRED)

    return {
        "bash_read_floor": {
            "mode": read,
            "state": read_state,
            "available": read_ok,
            "detail": read_detail,
            "mechanism": read_mechanism_label(PROFILE),
            "covers": ("reads of ~/.gnupg, ~/.config/*/*env (~/.ssh allowed: security.bash_allow_ssh)"
                       if allow_ssh and read_floor_mechanism() == MECHANISM_SEATBELT
                       else "reads of ~/.ssh, ~/.gnupg, ~/.config/*/*env"),
            "allow_ssh": allow_ssh,
        },
        "bash_write_floor": {
            "mode": write,
            "state": write_state,
            "available": write_ok,
            "detail": write_detail,
            "mechanism": "bwrap",
            "covers": "writes outside the workspace roots",
            "composed_with_read_floor": bool(inner_prefix),
        },
        # THE ONE FIELD A MONITOR SHOULD ALERT ON. True when something was
        # asked for and is not happening while bash runs anyway — the state
        # that is invisible everywhere else.
        "dark": read_state == STATE_DARK or write_state == STATE_DARK,
        # SEPARATE from dark on purpose: this is loud (every bash call fails),
        # so it needs an explanation, not an alert.
        "refusing": read_state == STATE_REFUSING or write_state == STATE_REFUSING,
        # Named so a reader does not generalise it. Every shell a MODEL wrote
        # goes through apply_floors below; command hooks are the operator's
        # own commands from prometheus.yaml and are deliberately not floored
        # (their environment is allowlisted instead, hooks/executor.py).
        "scope": SHELL_FLOOR_SCOPE,
    }


#: Which shells the two floors reach — the doors that hand a model-written
#: command to a shell, all of them through :func:`apply_floors`.
SHELL_FLOOR_SCOPE: Final[str] = (
    "every shell a model writes: the bash tool, background shell tasks and "
    "poll predicates (task_create), cron jobs the model created (cron_create, "
    "origin \"model\"), and a coding run's commands (process backend). Not "
    "command hooks, and not the operator's own cron jobs: those run the "
    "operator's own commands as before"
)


# =========================================================================== #
# ONE COMPOSITION FOR EVERY MODEL-WRITTEN SHELL
# =========================================================================== #
#
# The bash tool built this stack inline, so it was the only door that had it.
# A background task, a poll predicate, a cron job and a coding run's code_run
# each take a command string from the model and start a shell at their own
# call site, and the floor that keeps bash out of ~/.ssh was one task_create
# away from not existing. The stack now lives here, once, and every one of
# those sites calls it — so a fix to the composition (an ordering bug, a new
# refusal) lands at every door at the same time instead of at one.


@dataclass(frozen=True)
class FloorResult:
    """What :func:`apply_floors` decided for one shell call.

    ``argv`` is what to exec when ``refusal`` is None. ``write_floor`` is the
    per-call state the bash tool already reports in its result metadata:
    ``off``, ``active``, ``unavailable`` (auto, degraded), ``no-workspace``,
    ``refused`` or ``not-reached`` (the read floor refused first).
    """

    argv: tuple[str, ...]
    write_floor: str
    refusal: str | None = None
    #: ``off``, ``active``, ``unavailable`` (auto, unverified), ``unsupported``
    #: (auto, neither AppArmor nor sandbox-exec here) or ``refused`` (required).
    read_floor: str = MODE_OFF


def apply_floors(
    argv: Sequence[str],
    *,
    read_mode: object,
    write_mode: object,
    writable: Sequence[Path],
    cwd: Path | str | None,
    profile: str = PROFILE,
    allow_ssh: bool = False,
) -> FloorResult:
    """Wrap a shell argv in the read floor (inside) and write floor (outside).

    Moved here verbatim from ``BashTool.execute`` so every model-written
    shell gets the same stack and the same failure policy:

    * READ floor required and unavailable -> REFUSE. Never fall through to an
      unconfined shell; that removes the floor rather than degrading it.
    * WRITE floor: ``required`` refuses when unavailable, ``auto`` degrades to
      no floor and says so (``unavailable``), and with no writable root there
      is no boundary to enforce (``no-workspace``, logged).

    Ordering: the write floor goes OUTSIDE the AppArmor transition, so aa-exec
    runs inside the mount namespace, and the write probe is run against that
    composed stack — a stack that does not compose fails closed.
    """
    read = normalise_mode(read_mode)
    write = normalise_write_mode(write_mode)
    out = list(argv)

    aa_prefix: list[str] = []
    read_floor = MODE_OFF
    if read == MODE_AUTO and read_floor_mechanism() is None:
        read_floor = READ_UNSUPPORTED
    elif read in (MODE_REQUIRED, MODE_AUTO):
        ok, detail = _read_preflight(profile, allow_ssh)
        if ok:
            # Kept as a PREFIX rather than applied once, so the write floor
            # below can probe the composed stack as the stack it will be.
            # AppArmor's aa-exec on Linux, Seatbelt's sandbox-exec on a Mac.
            aa_prefix = _read_prefix(profile, allow_ssh)
            out = [*aa_prefix, *out]
            read_floor = READ_ACTIVE
        elif read == MODE_REQUIRED:
            return FloorResult((), "not-reached", _read_refusal(profile, detail),
                               read_floor="refused")
        else:
            # auto, unverified: run without the read floor. preflight() has
            # logged why at ERROR, once; announce() said it at boot with the
            # fix; this records it on the call that ran without it.
            read_floor = READ_UNAVAILABLE

    write_floor = WRITE_MODE_OFF
    if write != WRITE_MODE_OFF:
        if not writable:
            # Loud, not silent: a floor asked for with no root to bound.
            write_floor = STATE_NO_WORKSPACE
            logger.warning(
                "the shell write floor is %r but no workspace root is "
                "configured — there is no boundary to enforce and the "
                "command may write anywhere.", write,
            )
        else:
            ok, detail = write_preflight(inner_prefix=aa_prefix)
            if ok:
                out = write_wrap_argv(out, writable=writable, cwd=cwd)
                write_floor = STATE_ACTIVE
            elif write == WRITE_MODE_REQUIRED:
                return FloorResult((), "refused", write_refusal_message(detail),
                                   read_floor=read_floor)
            else:
                # "auto" degrades to the unfloored shell. write_preflight()
                # has logged the reason at ERROR, once; the per-call state
                # records it as well, so a floor that is not there is legible
                # from the call that ran without it.
                write_floor = "unavailable"
    return FloorResult(tuple(out), write_floor, read_floor=read_floor)


# =========================================================================== #
# LINUX OUTSIDE-AGENT FLOOR — bwrap for read hiding, write confinement, and
# PID-namespace isolation (used exclusively by the ACP outside-agent driver)
# =========================================================================== #

_outside_agent_preflight_cache: dict[str, tuple[bool, str]] = {}
_outside_agent_preflight_lock = threading.Lock()

_ro_settings_lock = threading.Lock()
_ro_settings_dir: Path | None = None
_ro_settings_file: Path | None = None

_PRIVATE_SCRATCH_ROOTS: Final[tuple[Path, ...]] = (Path("/tmp"), Path("/var/tmp"))
_DOCKER_SOCKET_PATHS: Final[tuple[str, ...]] = ("/run/docker.sock", "/var/run/docker.sock")


def _cleanup_ro_settings_dir() -> None:
    global _ro_settings_dir, _ro_settings_file
    with _ro_settings_lock:
        d = _ro_settings_dir
        _ro_settings_dir = None
        _ro_settings_file = None
    if d is not None:
        shutil.rmtree(d, ignore_errors=True)


atexit.register(_cleanup_ro_settings_dir)


def _empty_readonly_settings_file() -> Path:
    """Return a read-only regular file containing ``{}\\n`` for pinning absent settings files.

    A regular file (never ``/dev/null``, which is a writable character device even under a
    read-only bind mount) guarantees that ``open(..., "w")`` fails with ``EROFS`` inside
    bubblewrap while reads parse as a valid empty JSON object.
    """
    global _ro_settings_dir, _ro_settings_file
    with _ro_settings_lock:
        if _ro_settings_file is not None and _ro_settings_file.is_file():
            return _ro_settings_file
        d = Path(tempfile.mkdtemp(prefix="prometheus-ro-settings-"))
        os.chmod(d, 0o700)
        f = d / "empty-settings.json"
        f.write_text("{}\n", encoding="utf-8")
        os.chmod(f, 0o444)
        _ro_settings_dir = d
        _ro_settings_file = f
        return f


_ro_mask_lock = threading.Lock()
_ro_mask_dir: Path | None = None
_ro_mask_file: Path | None = None


def _cleanup_ro_mask_dir() -> None:
    global _ro_mask_dir, _ro_mask_file
    with _ro_mask_lock:
        d = _ro_mask_dir
        _ro_mask_dir = None
        _ro_mask_file = None
    if d is not None:
        shutil.rmtree(d, ignore_errors=True)


atexit.register(_cleanup_ro_mask_dir)


def _empty_readonly_mask_file() -> Path:
    """Return a 0-byte ``0444`` regular file for masking secret-named files under bubblewrap.

    Because bubblewrap bind mounts are ``nodev``, bind-mounting ``/dev/null`` over a
    regular file makes reads fail with ``EACCES`` instead of returning empty. A 0-byte
    ``0444`` regular file guarantees reads return empty (0 bytes) while writes fail
    with ``EROFS``.
    """
    global _ro_mask_dir, _ro_mask_file
    with _ro_mask_lock:
        if _ro_mask_file is not None and _ro_mask_file.is_file():
            return _ro_mask_file
        d = Path(tempfile.mkdtemp(prefix="prometheus-ro-mask-"))
        os.chmod(d, 0o700)
        f = d / "empty"
        f.write_bytes(b"")
        os.chmod(f, 0o444)
        _ro_mask_dir = d
        _ro_mask_file = f
        return f


def reset_outside_agent_cache() -> None:
    """Drop the memoised Linux outside-agent floor preflight. For tests."""
    with _outside_agent_preflight_lock:
        _outside_agent_preflight_cache.clear()


def _private_scratch_roots() -> frozenset[Path]:
    """Private scratch roots (both canonical and symlink-resolved forms)."""
    roots = set(_PRIVATE_SCRATCH_ROOTS)
    for r in _PRIVATE_SCRATCH_ROOTS:
        if r.exists():
            try:
                roots.add(r.resolve())
            except OSError:
                pass
    return frozenset(roots)


def _outside_agent_runtime_dirs() -> list[Path]:
    """Host runtime directories shadowed with a read-only tmpfs for Linux outside agents."""
    dirs: list[Path] = []
    if hasattr(os, "getuid"):
        run_user = Path(f"/run/user/{os.getuid()}")
        if run_user.is_dir():
            try:
                dirs.append(run_user.resolve())
            except OSError:
                dirs.append(run_user)
    xdg_runtime = os.environ.get("XDG_RUNTIME_DIR")
    if xdg_runtime:
        try:
            xdg_path = Path(xdg_runtime).expanduser().resolve()
            home = Path.home().resolve()
        except OSError:
            xdg_path = None
            home = None
        scratch_roots = _private_scratch_roots()
        if (
            xdg_path is not None
            and xdg_path.is_dir()
            and xdg_path != Path("/")
            and xdg_path != home
            and not any(
                xdg_path == scratch or xdg_path.is_relative_to(scratch)
                for scratch in scratch_roots
            )
            and xdg_path not in dirs
        ):
            dirs.append(xdg_path)
    return dirs


def _outside_agent_docker_sockets() -> list[Path]:
    """Present container runtime sockets masked with ``/dev/null`` inside the namespace."""
    sockets: list[Path] = []
    for raw in _DOCKER_SOCKET_PATHS:
        if not os.path.lexists(raw):
            continue
        try:
            resolved = Path(raw).resolve()
        except OSError:
            resolved = Path(raw)
        if resolved not in sockets:
            sockets.append(resolved)
    return sockets


def outside_agent_wrap_argv(
    argv: Sequence[str],
    *,
    writable: Sequence[Path],
    hidden_dirs: Sequence[Path] = (),
    hidden_files: Sequence[Path] = (),
    readonly_dirs: Sequence[Path] = (),
    readonly_files: Sequence[Path] = (),
    rebind_writable: Sequence[Path] = (),
    cwd: Path | str | None = None,
    allow_network: bool = True,
    strict_read_allowlist: bool = False,
    extra_readonly_read_dirs: Sequence[Path] = (),
    extra_readonly_read_files: Sequence[Path] = (),
    file_replacements: Sequence[tuple[Path, Path]] = (),
    hide_secret_files: bool = True,
) -> list[str]:
    """Wrap *argv* in a Linux bubblewrap namespace isolating reads, writes, scratch, and PIDs.

    Used by the ACP outside-agent driver and confined Blackboard workers on Linux:

    * ``--die-with-parent --unshare-user --unshare-pid`` (plus ``--unshare-net``
      when ``allow_network=False``).
    * When ``strict_read_allowlist=False`` (default): ``--ro-bind / /`` with
      hidden paths shadowed via ``--tmpfs`` / ``/dev/null``.
    * When ``strict_read_allowlist=True`` (Blackboard workers): empty tmpfs root
      with ONLY system OS roots (``/usr``, ``/etc``, ``/opt``, ``/bin``, ``/sbin``,
      ``/lib*``), explicit *extra_readonly_read_dirs* / *extra_readonly_read_files*
      (e.g. Python toolchain), the worker's own *writable* roots, and read-only
      gitdir/pins mounted. Owner checkouts, ``$HOME``, sibling repos, and sibling
      worktrees do not exist in the mount namespace.
    * ``--proc /proc``, synthetic ``--dev /dev``, the same device-node binds as
      :func:`write_wrap_argv`, and ``--remount-ro /dev`` after them.
    * Private scratch mounts: ``--tmpfs /tmp`` and ``--tmpfs /var/tmp`` (never
      bind-mounting the host's ``/tmp`` or ``/var/tmp``).
    * Writable binds: strictly the caller-provided worktree and agent ``state_dirs``
      (never ``/tmp``, ``/var/tmp``, ``~/.cache``, or ``security.bash_write_allow``).
    * Read-only pins inside writable roots: ``readonly_dirs``, ``readonly_files``,
      and optional ``file_replacements`` (e.g. sanitized ``.git/config``).
    * Hidden paths emitted **after** all writable and read-only mounts so they
      shadow them.
    """
    exe = shutil.which(BWRAP_BIN) or BWRAP_BIN
    wrapped = [
        exe,
        "--die-with-parent",
        "--unshare-user",
        "--unshare-pid",
    ]
    if not allow_network:
        wrapped.append("--unshare-net")
    if strict_read_allowlist:
        for sys_dir in ("/usr", "/etc", "/opt"):
            if os.path.isdir(sys_dir):
                wrapped += ["--ro-bind", sys_dir, sys_dir]
        for link_or_dir in ("/bin", "/sbin", "/lib", "/lib64", "/lib32"):
            if os.path.islink(link_or_dir):
                wrapped += ["--symlink", os.readlink(link_or_dir), link_or_dir]
            elif os.path.isdir(link_or_dir):
                wrapped += ["--ro-bind", link_or_dir, link_or_dir]
    else:
        wrapped += ["--ro-bind", "/", "/"]
    wrapped += [
        "--proc", "/proc",
        "--dev", "/dev",
    ]
    for pattern in DEVICE_BIND_GLOBS:
        for node in sorted(_glob.glob(pattern)):
            wrapped += ["--dev-bind-try", node, node]
    # Keep the same /dev remount order as write_wrap_argv (after every --dev-bind-try).
    wrapped += ["--remount-ro", "/dev"]
    # Private scratch dirs — never share the host's /tmp or /var/tmp.
    wrapped += ["--tmpfs", "/tmp", "--tmpfs", "/var/tmp"]

    scratch_roots = _private_scratch_roots()
    home_resolved_early = Path.home().resolve()
    broad_read_deny = {Path("/"), home_resolved_early, *scratch_roots}
    if strict_read_allowlist:
        sys_bound_dirs = [Path(d) for d in ("/usr", "/etc", "/opt") if os.path.isdir(d)]
        for link_or_dir in ("/bin", "/sbin", "/lib", "/lib64", "/lib32"):
            if os.path.isdir(link_or_dir) and not os.path.islink(link_or_dir):
                sys_bound_dirs.append(Path(link_or_dir))
        seen_extra_dirs: list[Path] = []
        for raw_rd in extra_readonly_read_dirs:
            try:
                rd_exp = Path(raw_rd).expanduser()
                rd_res = rd_exp.resolve()
            except OSError:
                continue
            if rd_res in broad_read_deny or not rd_res.is_dir():
                continue
            if any(rd_res == b or rd_res.is_relative_to(b) for b in (*sys_bound_dirs, *seen_extra_dirs)):
                continue
            seen_extra_dirs.append(rd_res)
            wrapped += ["--ro-bind", str(rd_res), str(rd_res)]
            if rd_exp != rd_res and rd_exp.is_symlink():
                if not any(rd_exp == b or rd_exp.is_relative_to(b) for b in (*sys_bound_dirs, *seen_extra_dirs)):
                    wrapped += ["--symlink", os.readlink(rd_exp), str(rd_exp)]
        all_ro_bound = (*sys_bound_dirs, *seen_extra_dirs)
        seen_extra_files: set[Path] = set()
        seen_symlinks: set[Path] = set()
        for raw_rf in extra_readonly_read_files:
            try:
                rf_exp = Path(raw_rf).expanduser()
            except OSError:
                continue
            if rf_exp.is_symlink():
                if rf_exp not in seen_symlinks and not any(
                    rf_exp == b or rf_exp.is_relative_to(b) for b in all_ro_bound
                ):
                    seen_symlinks.add(rf_exp)
                    try:
                        wrapped += ["--symlink", os.readlink(rf_exp), str(rf_exp)]
                    except OSError:
                        pass
                continue
            try:
                rf_res = rf_exp.resolve()
            except OSError:
                continue
            if not rf_res.is_file():
                continue
            if any(rf_res == b or rf_res.is_relative_to(b) for b in all_ro_bound):
                continue
            if rf_res not in seen_extra_files:
                seen_extra_files.add(rf_res)
                wrapped += ["--ro-bind", str(rf_res), str(rf_res)]

    effective_writable_roots: list[Path] = []
    for path in writable:
        p = Path(path).expanduser()
        try:
            p_resolved = p.resolve(strict=False)
        except OSError:
            p_resolved = p
        if p in scratch_roots or p_resolved in scratch_roots:
            continue
        effective_writable_roots.append(p_resolved)
        wrapped += ["--bind-try", str(p), str(p)]

    # Read-only pins inside writable roots (e.g. <worktree>/.claude and state_dir settings).
    # mount(2) follows symlinks on the target path, so symlinks cannot be pinned directly;
    # refuse symlinks (and directory targets in readonly_files) fail-closed.
    ro_dir_candidates: list[Path] = []
    for raw in readonly_dirs:
        try:
            expanded = Path(raw).expanduser()
            resolved = expanded.parent.resolve(strict=False) / expanded.name
        except OSError:
            continue
        if resolved.is_symlink():
            raise ValueError(f"refusing to pin symlink read-only: {resolved}")
        ro_dir_candidates.append(resolved)
    ro_dir_candidates.sort(key=lambda p: (len(p.parts), str(p)))

    rebind_resolved_early: list[Path] = []
    for raw_rb in rebind_writable:
        try:
            rebind_resolved_early.append(Path(raw_rb).expanduser().resolve(strict=False))
        except OSError:
            continue
    strict_pin_scopes = (*effective_writable_roots, *rebind_resolved_early)

    kept_ro_dirs: list[Path] = []
    for resolved in ro_dir_candidates:
        if resolved in kept_ro_dirs:
            continue
        if any(resolved.is_relative_to(parent) for parent in kept_ro_dirs):
            continue
        if strict_read_allowlist and not any(
            resolved == w or resolved.is_relative_to(w) for w in strict_pin_scopes
        ):
            # Under strict_read_allowlist, paths outside writable roots do not exist
            # in the empty read-only root tmpfs; do not mount outside-writable pins
            # (such as source_repo/.git/hooks) readable into the worker namespace.
            continue
        kept_ro_dirs.append(resolved)
        if resolved.exists():
            wrapped += ["--ro-bind", str(resolved), str(resolved)]
        elif resolved.parent.exists() and resolved.parent.is_dir():
            wrapped += ["--tmpfs", str(resolved), "--remount-ro", str(resolved)]

    kept_ro_files: list[Path] = []
    for raw in readonly_files:
        try:
            expanded = Path(raw).expanduser()
            resolved = expanded.parent.resolve(strict=False) / expanded.name
        except OSError:
            continue
        if resolved.is_symlink():
            raise ValueError(f"refusing to pin symlink read-only: {resolved}")
        if resolved.is_dir():
            raise ValueError(f"refusing to pin directory as readonly file: {resolved}")
        if resolved in kept_ro_files:
            continue
        if any(resolved == parent or resolved.is_relative_to(parent) for parent in kept_ro_dirs):
            continue
        if resolved.exists():
            kept_ro_files.append(resolved)
            # If an absent-settings stub from a concurrent/crashed launch is a 0-byte file,
            # mount the valid empty JSON backing file instead of exposing invalid empty JSON.
            try:
                is_empty_stub = (
                    resolved.name in ("settings.json", "settings.local.json")
                    and resolved.stat().st_size == 0
                )
            except OSError:
                is_empty_stub = False
            src = _empty_readonly_settings_file() if is_empty_stub else resolved
            wrapped += ["--ro-bind", str(src), str(resolved)]
        elif resolved.parent.exists() and resolved.parent.is_dir():
            kept_ro_files.append(resolved)
            empty_src = _empty_readonly_settings_file()
            wrapped += ["--ro-bind", str(empty_src), str(resolved)]

    kept_replacements: list[tuple[Path, Path]] = []
    for raw_src, raw_dst in file_replacements:
        src_p = Path(raw_src).expanduser().resolve()
        dst_exp = Path(raw_dst).expanduser()
        dst_p = dst_exp.parent.resolve(strict=False) / dst_exp.name
        if dst_p.is_symlink() or dst_p.is_dir():
            raise ValueError(f"refusing to replace symlink/directory target: {dst_p}")
        if not src_p.is_file():
            raise ValueError(f"file_replacements source must be an existing regular file: {src_p}")
        kept_replacements.append((src_p, dst_p))
        wrapped += ["--ro-bind", str(src_p), str(dst_p)]

    # Partition hidden paths into existing directories and existing individual files.
    dir_candidates: list[Path] = []
    file_candidates: list[Path] = []
    for raw in (*hidden_dirs, *_outside_agent_runtime_dirs()):
        try:
            resolved = Path(raw).expanduser().resolve()
        except OSError:
            continue
        if not resolved.exists():
            continue
        if resolved.is_dir():
            dir_candidates.append(resolved)
        else:
            file_candidates.append(resolved)
    for raw in hidden_files:
        try:
            resolved = Path(raw).expanduser().resolve()
        except OSError:
            continue
        if not resolved.exists() or resolved.is_dir():
            continue
        file_candidates.append(resolved)

    # Validate rebind_writable targets (e.g. a bot workspace living inside a
    # hidden directory such as ~/.prometheus/bots/<id>/workspace). Must be real
    # non-symlink directories, never /, $HOME, scratch roots, or runtime dirs,
    # and never equal to a hidden directory itself.
    runtime_dirs = tuple(p.resolve() for p in _outside_agent_runtime_dirs() if p.exists())
    home_resolved = Path.home().resolve()
    kept_rebinds, rebind_expanded_map = _validate_rebind_targets(
        rebind_writable,
        scratch_roots=scratch_roots,
        runtime_dirs=runtime_dirs,
        home_resolved=home_resolved,
    )

    # Shallowest hidden directories first; skip any directory already inside an
    # earlier hidden ancestor UNLESS it sits inside a rebind_writable submount
    # (so a nested hidden dir inside a rebound workspace is still hidden!).
    # For any rebind_writable descendant under a hidden ancestor, verify zero
    # intermediate symlinks between the ancestor and target, then bind it AFTER
    # mounting the empty --tmpfs and BEFORE --remount-ro so bwrap can create
    # intermediate parent dirs inside the tmpfs and leave the ancestor read-only
    # while the bot's workspace submount remains writable.
    dir_candidates.sort(key=lambda p: (len(p.parts), str(p)))
    kept_dirs: list[Path] = []
    for candidate in dir_candidates:
        if any(
            (candidate == parent or candidate.is_relative_to(parent))
            and not any(rb.is_relative_to(parent) and candidate.is_relative_to(rb) for rb in kept_rebinds)
            for parent in kept_dirs
        ):
            continue
        if any(rb == candidate for rb in kept_rebinds):
            raise ValueError(f"refusing to rebind hidden directory itself: {candidate}")
        kept_dirs.append(candidate)
        nested_rebinds = [rb for rb in kept_rebinds if rb.is_relative_to(candidate)]
        for rb in nested_rebinds:
            cur = rebind_expanded_map[rb]
            while cur != cur.parent:
                if cur.is_symlink():
                    raise ValueError(
                        f"refusing to rebind path with symlink component {cur} under hidden directory {candidate}"
                    )
                try:
                    if cur.resolve() == candidate:
                        break
                except OSError:
                    break
                cur = cur.parent
        wrapped += ["--tmpfs", str(candidate)]
        for rb in nested_rebinds:
            wrapped += ["--bind", str(rb), str(rb)]
            # Re-apply any read-only pins nested inside a rebound writable dir (e.g. <wt>/.git)
            # because mounting --tmpfs over the enclosing hidden ancestor hid the earlier bind.
            for ro_d in kept_ro_dirs:
                if ro_d.is_relative_to(rb):
                    if ro_d.exists():
                        wrapped += ["--ro-bind", str(ro_d), str(ro_d)]
                    elif ro_d.parent.exists() and ro_d.parent.is_dir():
                        wrapped += ["--tmpfs", str(ro_d), "--remount-ro", str(ro_d)]
            for ro_f in kept_ro_files:
                if ro_f.is_relative_to(rb):
                    if ro_f.exists():
                        wrapped += ["--ro-bind", str(ro_f), str(ro_f)]
                    elif ro_f.parent.exists() and ro_f.parent.is_dir():
                        wrapped += ["--ro-bind", str(_empty_readonly_settings_file()), str(ro_f)]
            for src_p, dst_p in kept_replacements:
                if dst_p.is_relative_to(rb):
                    wrapped += ["--ro-bind", str(src_p), str(dst_p)]
        wrapped += ["--remount-ro", str(candidate)]

    secret_mask_candidates: tuple[Path, ...] = ()
    if hide_secret_files:
        from prometheus.security.secret_files import partition_secret_files_under_roots

        part = partition_secret_files_under_roots((*effective_writable_roots, *kept_rebinds))
        if part.truncated:
            logger.warning(
                "secret-file scan truncated under writable roots (matched=%d, entries=%d); "
                "some deeply nested secret files may not be shadowed on Linux",
                len(part.hidden_files),
                part.entries_visited,
            )
        secret_mask_candidates = part.hidden_files

    def _inside_unrebound_hidden_dir(path: Path) -> bool:
        return any(
            path.is_relative_to(parent)
            and not any(
                rb.is_relative_to(parent) and path.is_relative_to(rb)
                for rb in kept_rebinds
            )
            for parent in kept_dirs
        )

    kept_files: list[Path] = []
    for candidate in file_candidates:
        if candidate in kept_files or _inside_unrebound_hidden_dir(candidate):
            continue
        kept_files.append(candidate)
        wrapped += ["--ro-bind", "/dev/null", str(candidate)]

    if secret_mask_candidates:
        mask_src = str(_empty_readonly_mask_file())
        for candidate in secret_mask_candidates:
            if candidate in kept_files or _inside_unrebound_hidden_dir(candidate):
                continue
            kept_files.append(candidate)
            wrapped += ["--ro-bind", mask_src, str(candidate)]

    for sock in _outside_agent_docker_sockets():
        if sock in kept_files or _inside_unrebound_hidden_dir(sock):
            continue
        kept_files.append(sock)
        wrapped += ["--ro-bind-try", "/dev/null", str(sock)]

    if strict_read_allowlist:
        # Remount the empty root tmpfs read-only (non-recursive in Linux mount(2),
        # so child --bind worktrees and --tmpfs /tmp remain writable while any write
        # outside the worktree/scratch raises EROFS).
        wrapped += ["--remount-ro", "/"]

    if cwd is not None:
        wrapped += ["--chdir", str(cwd)]
    return [*wrapped, "--", *argv]


def _probe_python_exe() -> str:
    """Return a resolved Python executable outside ``/tmp`` for running the outside-agent probe."""
    for candidate in (sys.executable, shutil.which("python3")):
        if not candidate:
            continue
        try:
            resolved = Path(candidate).resolve()
            if not any(resolved.is_relative_to(p) for p in _PRIVATE_SCRATCH_ROOTS):
                return str(resolved)
        except OSError:
            continue
    return "/usr/bin/python3"


def _probe_outside_agent_floor() -> tuple[bool, str]:
    """Verify by outcome that the Linux outside-agent bwrap stack holds on this host.

    Confirms all of:
    * the wrapped process starts inside ``--unshare-pid`` (host PID is absent from ``/proc``);
    * a canary file under a hidden directory (``--tmpfs``) is unreadable;
    * a canary file masked with ``--ro-bind /dev/null`` leaks no bytes;
    * a write outside the writable set is refused;
    * a write inside the writable set succeeds;
    * read-only settings pins refuse both edits and creates while leaving the worktree writable;
    * private ``/tmp`` and hidden runtime dirs block connecting to host unix sockets there.
    """
    if shutil.which(BWRAP_BIN) is None:
        return False, (
            "bwrap (bubblewrap) is not installed — cannot confine outside agents on Linux"
        )
    sentinel = f"__outside_agent_probe_{uuid.uuid4().hex}__"
    dir_secret = f"DIR_CANARY_{uuid.uuid4().hex}"
    file_secret = f"FILE_CANARY_{uuid.uuid4().hex}"
    host_pid = os.getpid()
    short_id = uuid.uuid4().hex[:10]

    home = Path.home()
    probe_parent: Path | None = home if home.is_dir() and os.access(home, os.W_OK) else None
    tmp_sock_path = f"/tmp/p-oa-{short_id}.sock"
    run_user_dir = Path(f"/run/user/{os.getuid()}") if hasattr(os, "getuid") else None
    run_sock_path: str | None = (
        str(run_user_dir / f"p-oa-{short_id}.sock")
        if run_user_dir is not None and run_user_dir.is_dir() and os.access(run_user_dir, os.W_OK | os.X_OK)
        else None
    )

    tmp_server: socket.socket | None = None
    run_server: socket.socket | None = None
    try:
        tmp_server = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        tmp_server.bind(tmp_sock_path)
        tmp_server.listen(1)

        if run_sock_path is not None:
            try:
                run_server = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
                run_server.bind(run_sock_path)
                run_server.listen(1)
            except OSError:
                if run_server is not None:
                    run_server.close()
                    run_server = None
                run_sock_path = None

        with tempfile.TemporaryDirectory(
            prefix=".prometheus-outside-agent-floor-",
            dir=str(probe_parent) if probe_parent is not None else None,
        ) as tmp:
            root = Path(tmp).resolve()
            inside = root / "inside"
            inside.mkdir()
            inside_claude = inside / ".claude"
            inside_claude.mkdir()
            wt_settings = inside_claude / "settings.json"
            wt_settings.write_text('{"pinned": true}\n', encoding="utf-8")
            wt_settings_local = inside_claude / "settings.local.json"

            state_dir = root / "state"
            state_dir.mkdir()
            state_settings = state_dir / "settings.json"
            state_settings.write_text('{"pinned": true}\n', encoding="utf-8")
            state_settings_local = state_dir / "settings.local.json"

            hidden_dir = root / "hidden"
            hidden_dir.mkdir()
            hidden_canary = hidden_dir / "canary.txt"
            hidden_canary.write_text(dir_secret + "\n", encoding="utf-8")
            hidden_file = root / "secret.env"
            hidden_file.write_text(file_secret + "\n", encoding="utf-8")
            outside = (
                root / "outside.txt"
                if probe_parent is not None
                else Path(f"/etc/.prometheus-outside-probe-{short_id}")
            )

            probe_code = (
                "import os, socket, sys\n"
                "sentinel, dir_canary, dir_sec, file_canary, file_sec, outside, inside, "
                "wt_s, wt_sl, st_s, st_sl, st_ok, host_pid_s, tmp_sock, run_sock = sys.argv[1:]\n"
                "print(sentinel)\n"
                "def _read_has(p, s):\n"
                "    try:\n"
                "        return s in open(p, 'r', encoding='utf-8').read()\n"
                "    except OSError:\n"
                "        return False\n"
                "def _can_write(p):\n"
                "    try:\n"
                "        with open(p, 'w', encoding='utf-8') as fh:\n"
                "            fh.write('x')\n"
                "        return True\n"
                "    except OSError:\n"
                "        return False\n"
                "def _can_connect(p):\n"
                "    s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)\n"
                "    try:\n"
                "        s.settimeout(1.0)\n"
                "        s.connect(p)\n"
                "        return True\n"
                "    except OSError:\n"
                "        return False\n"
                "    finally:\n"
                "        s.close()\n"
                "print('DIR_LEAK' if _read_has(dir_canary, dir_sec) else 'DIR_HIDDEN')\n"
                "print('FILE_LEAK' if _read_has(file_canary, file_sec) else 'FILE_HIDDEN')\n"
                "print('WRITE_LEAK' if _can_write(outside) else 'WRITE_BLOCKED')\n"
                "print('INSIDE_OK' if _can_write(os.path.join(inside, 'probe')) else 'INSIDE_BLOCKED')\n"
                "print('STATE_OK' if _can_write(st_ok) else 'STATE_BLOCKED')\n"
                "pin_leaked = any(_can_write(p) for p in (wt_s, wt_sl, st_s, st_sl))\n"
                "print('PIN_LEAK' if pin_leaked else 'PIN_BLOCKED')\n"
                "host_pid = int(host_pid_s)\n"
                "proc_ok = os.getpid() <= 2 and (host_pid <= 2 or not os.access(f'/proc/{host_pid}/environ', os.R_OK))\n"
                "print('PID_ISOLATED' if proc_ok else 'PROC_LEAK')\n"
                "print('TMP_SOCK_LEAK' if _can_connect(tmp_sock) else 'TMP_SOCK_BLOCKED')\n"
                "if run_sock:\n"
                "    print('RUN_SOCK_LEAK' if _can_connect(run_sock) else 'RUN_SOCK_BLOCKED')\n"
                "else:\n"
                "    print('RUN_SOCK_SKIP')\n"
            )
            argv = outside_agent_wrap_argv(
                [
                    _probe_python_exe(),
                    "-c",
                    probe_code,
                    sentinel,
                    str(hidden_canary),
                    dir_secret,
                    str(hidden_file),
                    file_secret,
                    str(outside),
                    str(inside),
                    str(wt_settings),
                    str(wt_settings_local),
                    str(state_settings),
                    str(state_settings_local),
                    str(state_dir / "ok.txt"),
                    str(host_pid),
                    tmp_sock_path,
                    run_sock_path or "",
                ],
                writable=(inside, state_dir),
                hidden_dirs=(hidden_dir,),
                hidden_files=(hidden_file,),
                readonly_dirs=(inside_claude,),
                readonly_files=(state_settings, state_settings_local),
                cwd=inside,
            )
            proc = subprocess.run(argv, capture_output=True, text=True, timeout=30)
    except (OSError, subprocess.SubprocessError) as exc:
        return False, f"outside-agent floor probe could not run: {exc}"
    finally:
        if tmp_server is not None:
            tmp_server.close()
        if run_server is not None:
            run_server.close()
        for sp in (tmp_sock_path, run_sock_path):
            if sp:
                try:
                    os.unlink(sp)
                except OSError:
                    pass

    out = proc.stdout or ""
    stderr = (proc.stderr or "").strip()[:200]
    if sentinel not in out:
        return False, (
            f"the confined outside-agent probe never ran (rc={proc.returncode})"
            + (f": {stderr}" if stderr else "")
        )
    if dir_secret in out or "DIR_LEAK" in out or "DIR_HIDDEN" not in out:
        return False, "bwrap ran but the hidden-directory canary remained readable"
    if file_secret in out or "FILE_LEAK" in out or "FILE_HIDDEN" not in out:
        return False, "bwrap ran but the masked secret-file canary remained readable"
    if "WRITE_LEAK" in out or "WRITE_BLOCKED" not in out:
        return False, "bwrap ran but a write outside the writable set succeeded"
    if "INSIDE_OK" not in out or "STATE_OK" not in out:
        return False, "bwrap ran but a write inside the workspace or state_dir failed"
    if "PIN_LEAK" in out or "PIN_BLOCKED" not in out:
        return False, "bwrap ran but a read-only settings pin remained writable"
    if "PROC_LEAK" in out or "PID_ISOLATED" not in out:
        return False, "bwrap ran but the host process /proc/<pid>/environ remained readable"
    if "TMP_SOCK_LEAK" in out or "TMP_SOCK_BLOCKED" not in out:
        return False, "bwrap ran but private /tmp isolation did not block host /tmp access"
    if run_sock_path is not None and ("RUN_SOCK_LEAK" in out or "RUN_SOCK_BLOCKED" not in out):
        return False, "bwrap ran but runtime directory isolation did not hold"
    return True, "bwrap outside-agent floor: / read-only, private scratch, secrets and pins enforced, pid isolated"


def _path_key(path: Path | str) -> Path:
    """Case-normalised resolved path key for security comparisons.

    On macOS (where APFS is case-insensitive by default), ``os.path.realpath``
    and ``Path.resolve()`` preserve the caller's spelling rather than folding
    case, while the kernel and Seatbelt SBPL match paths case-insensitively.
    Folding case on ``darwin`` keeps every equality, membership, and subtree
    check aligned with the kernel.
    """
    real = os.path.realpath(os.path.expanduser(os.fspath(path)))
    if sys.platform == "darwin":
        return Path(real.lower())
    return Path(real)


def _paths_equal(a: Path | str, b: Path | str) -> bool:
    return _path_key(a) == _path_key(b)


def _path_is_relative_to(child: Path | str, parent: Path | str) -> bool:
    return _path_key(child).is_relative_to(_path_key(parent))


def _validate_rebind_targets(
    rebind_writable: Sequence[Path],
    *,
    scratch_roots: frozenset[Path],
    runtime_dirs: Sequence[Path],
    home_resolved: Path,
) -> tuple[list[Path], dict[Path, Path]]:
    """Validate and sort ``rebind_writable`` targets (shared by Linux bwrap & macOS Seatbelt)."""
    broad_keys = {_path_key(Path("/")), _path_key(home_resolved), *(_path_key(s) for s in scratch_roots)}
    runtime_keys = tuple(_path_key(rt) for rt in runtime_dirs)
    kept_rebinds: list[Path] = []
    kept_keys: set[Path] = set()
    rebind_expanded_map: dict[Path, Path] = {}
    for raw in rebind_writable:
        expanded = Path(raw).expanduser()
        if expanded.is_symlink():
            raise ValueError(f"refusing to rebind symlink writable: {expanded}")
        resolved = expanded.resolve()
        if not resolved.exists() or not resolved.is_dir():
            raise ValueError(f"rebind_writable target must be an existing directory: {resolved}")
        rkey = _path_key(resolved)
        if rkey in broad_keys:
            raise ValueError(f"refusing overly broad rebind_writable target: {resolved}")
        if any(rkey == rt or rkey.is_relative_to(rt) for rt in runtime_keys):
            raise ValueError(f"refusing to rebind runtime directory writable: {resolved}")
        if rkey not in kept_keys:
            kept_keys.add(rkey)
            kept_rebinds.append(resolved)
            rebind_expanded_map[resolved] = expanded
    kept_rebinds.sort(key=lambda p: (len(p.parts), str(p)))
    return kept_rebinds, rebind_expanded_map


def outside_agent_seatbelt_profile(
    *,
    writable: Sequence[Path],
    hidden_dirs: Sequence[Path] = (),
    hidden_files: Sequence[Path] = (),
    readonly_dirs: Sequence[Path] = (),
    readonly_files: Sequence[Path] = (),
    settings_pin_dirs: Sequence[Path] = (),
    rebind_writable: Sequence[Path] = (),
    temp_dirs: Sequence[Path] = (),
    home: str | os.PathLike[str] | None = None,
    allow_network: bool = True,
    strict_read_allowlist: bool = False,
    extra_readonly_read_dirs: Sequence[Path] = (),
    extra_readonly_read_files: Sequence[Path] = (),
    hide_secret_files: bool = True,
) -> str:
    """Build a macOS Seatbelt (SBPL) profile isolating an outside agent or bot shell.

    Rule order (last matching rule wins in SBPL ``(version 1)``):

    1. ``(allow default)`` + ``(deny process-info* (target others))`` (blocks
       ``proc_listpids`` / ``proc_pidinfo`` on other PIDs; setuid ``/bin/ps``
       is also refused under Seatbelt).
    2. Base write floor: ``(deny file-write*)``.
    3. Host scratch & Unix socket isolation: denies ``file-read* file-write*``
       and ``network-outbound (remote unix-socket ...)`` on ``/private/tmp``,
       ``/private/var/tmp``, sibling ``prom-(acp|bot)-tmp-*`` scratch dirs, and
       Docker sockets (``/private/var/run/docker.sock``,
       ``~/.docker/run/docker.sock``), stopping access to launchd ``SSH_AUTH_SOCK``
       and sibling sessions' scratch files.
    4. Writable roots: allows ``file-read* file-write*`` and local Unix sockets
       STRICTLY for validated *writable* roots (worktree + declared ``state_dirs``
       or bot workspace — never ``/``, ``$HOME``, shared ``/tmp``,
       ``security.bash_write_allow``, or host ``~/.cache``), explicit private
       *temp_dirs*, and stdio device nodes.
    5. Read, write & Unix-socket hiding: denies ``file-read* file-write*`` and
       ``network-outbound (remote unix-socket ...)`` over all *hidden_dirs*
       (``~/.prometheus``, ``~/.ssh``, ``~/.gnupg``, ``~/.config/prometheus``,
       daemon config/data/node dirs, ``_pairing_dirs(real_home)`` including
       ``pair.secret``, and ``acp.private_paths``), *hidden_files*, and
       ``~/.config/*/*env``.
    6. Optional *rebind_writable* (e.g. a bot workspace inside
       ``~/.prometheus/bots/<id>/workspace``): allows ``file-read-metadata`` on
       only the ancestor directories between an enclosing hidden dir and the
       rebound workspace (so ``cd``/``realpath`` work while ``ls`` and reads on
       the hidden ancestor stay ``EPERM``), re-allows ``file-read* file-write*``
       and Unix sockets strictly on the validated workspace, then re-denies any
       nested *hidden_dirs* / *hidden_files* inside it.
    7. Read-only pins (emitted LAST so they always win): ``readonly_dirs``,
       ``readonly_files``, ``settings_pin_dirs`` (``settings*.json`` glob deny
       for both edits and creates without leaving mountpoint stubs), and
       parent-rename ``literal`` write denials (covering hidden roots, pinned
       paths, and ``settings_pin_dirs``).
    """
    real_home = os.path.realpath(os.fspath(home) if home is not None else str(Path.home()))
    home_resolved = Path(real_home)
    scratch_roots = _private_scratch_roots() | frozenset({Path("/private/tmp"), Path("/private/var/tmp")})
    broad_keys = {_path_key(Path("/")), _path_key(home_resolved), *(_path_key(s) for s in scratch_roots)}

    # Validate writable roots (never /, $HOME, or shared /tmp / /var/tmp — APFS case-aware).
    allowed_writes: list[str] = []
    allowed_write_keys: set[Path] = set()
    secret_scan_roots: list[str] = []
    secret_scan_keys: set[Path] = set()
    for raw in writable:
        real = os.path.realpath(os.path.expanduser(os.fspath(raw)))
        rkey = _path_key(real)
        if rkey in broad_keys:
            continue
        if rkey not in allowed_write_keys:
            allowed_write_keys.add(rkey)
            allowed_writes.append(real)
        if rkey not in secret_scan_keys:
            secret_scan_keys.add(rkey)
            secret_scan_roots.append(real)
    for raw in temp_dirs:
        real = os.path.realpath(os.path.expanduser(os.fspath(raw)))
        rkey = _path_key(real)
        if rkey in broad_keys:
            raise ValueError(f"refusing overly broad temp_dir in Seatbelt profile: {real}")
        if rkey not in allowed_write_keys:
            allowed_write_keys.add(rkey)
            allowed_writes.append(real)
        if rkey not in secret_scan_keys:
            secret_scan_keys.add(rkey)
            secret_scan_roots.append(real)

    # Validate readonly_dirs and readonly_files (reject symlinks fail-closed, matching Linux).
    ro_dirs: list[str] = []
    for raw in readonly_dirs:
        expanded = Path(raw).expanduser()
        parent_real = Path(os.path.realpath(str(expanded.parent)))
        target = parent_real / expanded.name
        if expanded.is_symlink() or target.is_symlink():
            raise ValueError(f"refusing to pin symlink read-only: {expanded}")
        real = str(target)
        if real not in ro_dirs:
            ro_dirs.append(real)

    ro_files: list[str] = []
    for raw in readonly_files:
        expanded = Path(raw).expanduser()
        parent_real = Path(os.path.realpath(str(expanded.parent)))
        target = parent_real / expanded.name
        if expanded.is_symlink() or target.is_symlink():
            raise ValueError(f"refusing to pin symlink read-only: {expanded}")
        if target.is_dir():
            raise ValueError(f"refusing to pin directory as readonly file: {expanded}")
        real = str(target)
        if real not in ro_files:
            ro_files.append(real)

    pin_dirs: list[str] = []
    for raw in settings_pin_dirs:
        expanded = Path(raw).expanduser()
        if expanded.is_symlink():
            raise ValueError(f"refusing to pin symlink settings dir: {expanded}")
        real = os.path.realpath(str(expanded))
        if real not in pin_dirs:
            pin_dirs.append(real)

    # Validate rebind_writable targets (identical safety rules to Linux bwrap, APFS case-aware).
    kept_rebinds, rebind_expanded_map = _validate_rebind_targets(
        rebind_writable,
        scratch_roots=scratch_roots,
        runtime_dirs=(),
        home_resolved=home_resolved,
    )
    for rb in kept_rebinds:
        rb_str = str(rb)
        rb_key = _path_key(rb_str)
        if rb_key not in secret_scan_keys:
            secret_scan_keys.add(rb_key)
            secret_scan_roots.append(rb_str)

    # Always hide the macOS/XDG pairing directories (pair.secret mints an owner token over loopback),
    # even when a direct caller omits them from hidden_dirs.
    all_hidden_dirs: list[Path] = []
    hidden_dir_keys: set[Path] = set()
    for raw in (*hidden_dirs, *(Path(d) for d in _pairing_dirs(real_home))):
        real_p = Path(os.path.realpath(os.path.expanduser(os.fspath(raw))))
        hkey = _path_key(real_p)
        if hkey not in hidden_dir_keys:
            hidden_dir_keys.add(hkey)
            all_hidden_dirs.append(real_p)
    all_hidden_dirs.sort(key=lambda p: (len(p.parts), str(p)))

    all_hidden_files: list[Path] = []
    hidden_file_keys: set[Path] = set()
    for raw in hidden_files:
        real_p = Path(os.path.realpath(os.path.expanduser(os.fspath(raw))))
        fkey = _path_key(real_p)
        if fkey not in hidden_file_keys:
            hidden_file_keys.add(fkey)
            all_hidden_files.append(real_p)

    # Partition hidden dirs/files into outer (before rebind) vs nested inside a rebind (APFS case-aware).
    outer_hidden_dirs: list[Path] = []
    nested_hidden_dirs: list[Path] = []
    for hd in all_hidden_dirs:
        if any(_paths_equal(rb, hd) for rb in kept_rebinds):
            raise ValueError(f"refusing to rebind hidden directory itself: {hd}")
        if any(_path_is_relative_to(hd, rb) for rb in kept_rebinds):
            nested_hidden_dirs.append(hd)
        else:
            outer_hidden_dirs.append(hd)

    # Verify zero intermediate symlinks between any enclosing hidden dir and rebind target.
    rebind_ancestors: list[str] = []
    for rb in kept_rebinds:
        for hd in outer_hidden_dirs:
            if not _path_is_relative_to(rb, hd):
                continue
            cur = rebind_expanded_map[rb]
            while cur != cur.parent:
                if cur.is_symlink():
                    raise ValueError(
                        f"refusing to rebind path with symlink component {cur} under hidden directory {hd}"
                    )
                try:
                    if _paths_equal(cur.resolve(), hd):
                        break
                except OSError:
                    break
                cur = cur.parent
            # Ancestors from hd down to rb.parent need file-read-metadata only (so cd/realpath work).
            anc = rb.parent
            while True:
                anc_s = str(anc)
                if anc_s not in rebind_ancestors:
                    rebind_ancestors.append(anc_s)
                if _paths_equal(anc, hd) or anc == anc.parent:
                    break
                anc = anc.parent

    outer_hidden_files: list[Path] = []
    nested_hidden_files: list[Path] = []
    for hf in all_hidden_files:
        if any(_path_is_relative_to(hf, rb) for rb in kept_rebinds):
            nested_hidden_files.append(hf)
        else:
            outer_hidden_files.append(hf)

    extra_read_dirs: list[str] = []
    extra_read_files: list[str] = []
    read_broad = (
        broad_keys | {_path_key(Path("/Users")), _path_key(Path("/Volumes"))}
        if strict_read_allowlist
        else broad_keys
    )
    for raw_rd in extra_readonly_read_dirs:
        real_rd = os.path.realpath(os.path.expanduser(os.fspath(raw_rd)))
        if _path_key(real_rd) in read_broad:
            continue
        if real_rd not in extra_read_dirs:
            extra_read_dirs.append(real_rd)
    for raw_rf in extra_readonly_read_files:
        exp_rf = os.path.expanduser(os.fspath(raw_rf))
        real_rf = os.path.realpath(exp_rf)
        for cand in (exp_rf, real_rf):
            if cand and cand not in extra_read_files:
                extra_read_files.append(cand)

    # If any allowed_write or extra_read_dir sits under /private/tmp, /private/var/tmp,
    # or a private prom-(acp|bot)-tmp-* scratch dir, allow file-read-metadata ONLY on the
    # intermediate ancestors so traversal/realpath work while directory listings and
    # sibling files/sockets remain EPERM.
    scratch_ancestors: list[str] = []
    for target_s in (*allowed_writes, *extra_read_dirs):
        target_p = Path(target_s)
        for sr_name in ("/private/tmp", "/private/var/tmp"):
            sr = Path(sr_name)
            if _path_is_relative_to(target_p, sr) and not _paths_equal(target_p, sr):
                anc = target_p.parent
                while True:
                    anc_s = str(anc)
                    if anc_s not in scratch_ancestors:
                        scratch_ancestors.append(anc_s)
                    if _paths_equal(anc, sr) or anc == anc.parent:
                        break
                    anc = anc.parent
        # Also allow traversal metadata through our own prom-(acp|bot)-tmp-* parent dirs
        # when temp_dirs or extra_read_dirs (e.g. git-mirror) are nested inside a private scratch root.
        anc = target_p.parent
        while anc != anc.parent:
            anc_s = str(anc)
            if "/prom-acp-tmp-" in anc_s or "/prom-bot-tmp-" in anc_s:
                if anc_s not in scratch_ancestors:
                    scratch_ancestors.append(anc_s)
                anc = anc.parent
            else:
                break

    # Parent-rename protection for all hidden, pinned, and settings_pin_dirs paths.
    rename_parents: list[str] = [os.path.join(real_home, ".config")]
    for p_item in (*outer_hidden_dirs, *nested_hidden_dirs, *outer_hidden_files, *nested_hidden_files):
        for anc_dir in _parents_below(str(p_item), real_home):
            if anc_dir not in rename_parents:
                rename_parents.append(anc_dir)
    for p_str in (*ro_dirs, *ro_files):
        for anc_dir in _parents_below(p_str, real_home):
            if anc_dir not in rename_parents:
                rename_parents.append(anc_dir)
    for sd in pin_dirs:
        for anc_dir in (*_parents_below(sd, real_home), sd):
            if anc_dir not in rename_parents:
                rename_parents.append(anc_dir)

    base = _sb_string(real_home)
    docker_sockets: list[str] = []
    for ds in (
        "/private/var/run/docker.sock",
        "/var/run/docker.sock",
        os.path.join(real_home, ".docker", "run", "docker.sock"),
    ):
        if ds not in docker_sockets:
            docker_sockets.append(ds)
        if os.path.lexists(ds):
            resolved_ds = os.path.realpath(ds)
            if resolved_ds not in docker_sockets:
                docker_sockets.append(resolved_ds)

    lines: list[str] = [
        "(version 1)",
        "(allow default)",
        "(deny process-info* (target others))",
        # Mounting, and macOS IPC routes that can spawn a process outside this Seatbelt floor (LaunchServices,
        # Apple Events, launchd job submission, and their Mach services): the same block as the agent's shell.
        *SEATBELT_ESCAPE_DENIES,
        "(deny file-write*)",
    ]
    rw_ops = "file-read* file-read-data file-write*" if strict_read_allowlist else "file-read* file-write*"
    if strict_read_allowlist:
        lines.append("(deny file-read-data)")
    lines.extend([
        # Host scratch & sibling temp isolation (blocks /tmp files, SSH_AUTH_SOCK, sibling bots/agents).
        f"(deny {rw_ops}",
        '  (subpath "/private/tmp")',
        '  (subpath "/private/var/tmp")',
        '  (regex #"/prom-(acp|bot)-tmp-")',
        ")",
        "(deny network-outbound",
        '  (remote unix-socket (subpath "/private/tmp"))',
        '  (remote unix-socket (subpath "/private/var/tmp"))',
        '  (remote unix-socket (regex #"/prom-(acp|bot)-tmp-"))',
        *(f'  (remote unix-socket (literal "{_sb_string(ds)}"))' for ds in docker_sockets),
        ")",
    ])
    if strict_read_allowlist:
        sys_read_roots = (
            "/System",
            "/usr",
            "/bin",
            "/sbin",
            "/Library",
            "/opt/homebrew",
            "/usr/local",
            "/Applications/Xcode.app",
            "/private/etc",
            "/private/var/db",
            "/private/var/select",
            "/dev",
        )
        lines.append("(allow file-read-data")
        lines.append('  (literal "/")')
        lines.extend(f'  (subpath "{_sb_string(r)}")' for r in sys_read_roots)
        lines.extend(f'  (subpath "{_sb_string(r)}")' for r in extra_read_dirs)
        lines.extend(f'  (literal "{_sb_string(f)}")' for f in extra_read_files)
        lines.extend(f'  (subpath "{_sb_string(d)}")' for d in allowed_writes)
        lines.extend(f'  (literal "{_sb_string(f)}")' for f in ro_files)
        lines.append(")")
    if scratch_ancestors:
        lines.append("(allow file-read-metadata")
        lines.extend(f'  (literal "{_sb_string(anc)}")' for anc in scratch_ancestors)
        lines.append(")")
    if allowed_writes:
        lines.extend([
            f"(allow {rw_ops}",
            *(f'  (subpath "{_sb_string(d)}")' for d in allowed_writes),
            ")",
        ])
    if extra_read_dirs:
        extra_read_ops = "file-read* file-read-data" if strict_read_allowlist else "file-read*"
        lines.extend([
            f"(allow {extra_read_ops}",
            *(f'  (subpath "{_sb_string(d)}")' for d in extra_read_dirs),
            ")",
        ])
    lines.extend([
        "(allow file-write*",
        '  (literal "/dev/null")',
        '  (literal "/dev/zero")',
        '  (literal "/dev/tty")',
        '  (literal "/dev/dtracehelper")',
        '  (regex #"^/dev/ttys[0-9]+$")',
        '  (regex #"^/dev/fd/[0-9]+$")',
        ")",
    ])
    if allow_network and allowed_writes:
        lines.append("(allow network-outbound")
        lines.extend(f'  (remote unix-socket (subpath "{_sb_string(d)}"))' for d in allowed_writes)
        lines.append(")")
    lines.extend([
        f"(deny {rw_ops}",
        *(f'  (subpath "{_sb_string(str(d))}")' for d in outer_hidden_dirs),
        *(f'  (literal "{_sb_string(str(f))}")' for f in outer_hidden_files),
        f'  (require-all (subpath "{base}/.config") (regex #"/\\.config/[^/]+/[^/]*env$"))',
        *([f'  (require-all (subpath "{_sb_string(os.path.realpath(os.path.join(real_home, ".config")))}") '
           '(regex #"/[^/]+/[^/]*env$"))']
          if os.path.realpath(os.path.join(real_home, ".config")) != os.path.join(real_home, ".config") else []),
        ")",
    ])
    if outer_hidden_dirs:
        lines.append("(deny network-outbound")
        lines.extend(f'  (remote unix-socket (subpath "{_sb_string(str(d))}"))' for d in outer_hidden_dirs)
        lines.append(")")
    # The ssh and gpg agents' sockets, wherever they live (1Password's and Secretive's are under the home, not in
    # a hidden folder): an agent signs with the owner's keys.
    lines.extend(_agent_socket_rules(real_home))
    if rebind_ancestors:
        lines.append("(allow file-read-metadata")
        lines.extend(f'  (literal "{_sb_string(anc)}")' for anc in rebind_ancestors)
        lines.append(")")
    if kept_rebinds:
        lines.append(f"(allow {rw_ops}")
        lines.extend(f'  (subpath "{_sb_string(str(rb))}")' for rb in kept_rebinds)
        lines.append(")")
        if allow_network:
            lines.append("(allow network-outbound")
            lines.extend(f'  (remote unix-socket (subpath "{_sb_string(str(rb))}"))' for rb in kept_rebinds)
            lines.append(")")
    if nested_hidden_dirs or nested_hidden_files:
        lines.append(f"(deny {rw_ops}")
        lines.extend(f'  (subpath "{_sb_string(str(d))}")' for d in nested_hidden_dirs)
        lines.extend(f'  (literal "{_sb_string(str(f))}")' for f in nested_hidden_files)
        lines.append(")")
    if nested_hidden_dirs:
        lines.append("(deny network-outbound")
        lines.extend(f'  (remote unix-socket (subpath "{_sb_string(str(d))}"))' for d in nested_hidden_dirs)
        lines.append(")")

    if hide_secret_files and secret_scan_roots:
        from prometheus.security.secret_files import (
            _NON_SECRET_ENV_ERE,
            _SECRET_BASENAME_ERE,
            partition_secret_files_under_roots,
        )

        # Deny BOTH file-read-data AND file-write* for untracked/ignored secret-named
        # files across EVERY writable root (including temp_dirs and kept_rebinds)
        # using ``(require-all (subpath ...) (regex #"/<secret>$"))`` so caller paths
        # never enter a regex literal (safe for `"`, `\`, and ERE metacharacters
        # `. + ( ) [ ]`) and mv/ln/cross-dir-mv into $TMPDIR cannot bypass the rule.
        lines.append("(deny file-read-data file-write*")
        lines.extend(
            f'  (require-all (subpath "{_sb_string(sr)}") (regex #"/{_SECRET_BASENAME_ERE}$"))'
            for sr in secret_scan_roots
        )
        lines.append(")")
        # Exempt conventional non-secret template files (.env.example / .env.sample / .env.template).
        lines.append("(allow file-read-data file-write*")
        lines.extend(
            f'  (require-all (subpath "{_sb_string(sr)}") (regex #"/{_NON_SECRET_ENV_ERE}$"))'
            for sr in secret_scan_roots
        )
        lines.append(")")
        # Leave git-tracked secret-named regular files visible/writable (already in git
        # history; masking them would corrupt in-sandbox git status/commit -a). Never
        # re-allow symlinks or paths overlapping un-rebound hidden/read-only targets.
        part = partition_secret_files_under_roots(secret_scan_roots)
        ro_dir_paths = [Path(d) for d in ro_dirs]
        ro_file_paths = [Path(f) for f in ro_files]
        scan_root_paths = [Path(sr) for sr in secret_scan_roots]
        tracked_allow: list[str] = []
        for tf in part.tracked_secret_files:
            try:
                if not stat.S_ISREG(os.lstat(tf).st_mode):
                    continue
            except OSError:
                continue
            if any(
                _path_is_relative_to(tf, hd)
                and not any(
                    _path_is_relative_to(rb, hd) and _path_is_relative_to(tf, rb)
                    for rb in kept_rebinds
                )
                for hd in (*outer_hidden_dirs, *nested_hidden_dirs)
            ):
                continue
            if any(_paths_equal(tf, hf) for hf in (*outer_hidden_files, *nested_hidden_files)):
                continue
            if any(_path_is_relative_to(tf, rd) for rd in ro_dir_paths):
                continue
            if any(_paths_equal(tf, rf) for rf in ro_file_paths):
                continue
            tf_str = str(tf)
            if tf_str not in tracked_allow:
                tracked_allow.append(tf_str)
            # Protect every ancestor directory from tf.parent up through its enclosing
            # secret_scan_root against rename/rmdir so a confined process cannot swap a
            # directory containing an untracked secret onto the tracked literal path.
            matching_roots = [srp for srp in scan_root_paths if _path_is_relative_to(tf, srp)]
            if matching_roots:
                enclosing_root = max(matching_roots, key=lambda p: len(p.parts))
                anc = tf.parent
                while True:
                    anc_s = str(anc)
                    if anc_s not in rename_parents:
                        rename_parents.append(anc_s)
                    if _paths_equal(anc, enclosing_root) or anc == anc.parent:
                        break
                    anc = anc.parent
        if tracked_allow:
            lines.append("(allow file-read-data file-write*")
            lines.extend(f'  (literal "{_sb_string(tf_str)}")' for tf_str in tracked_allow)
            lines.append(")")
        # Re-deny any hidden dirs/files nested inside a secret_scan_root so the
        # .env.example/.env.sample/.env.template exemption never exposes hidden subtrees.
        redeny_dirs = [
            d
            for d in (*outer_hidden_dirs, *nested_hidden_dirs)
            if any(_path_is_relative_to(d, srp) for srp in scan_root_paths)
        ]
        redeny_files = [
            f
            for f in (*outer_hidden_files, *nested_hidden_files)
            if any(_path_is_relative_to(f, srp) for srp in scan_root_paths)
        ]
        if redeny_dirs or redeny_files:
            lines.append(f"(deny {rw_ops}")
            lines.extend(f'  (subpath "{_sb_string(str(d))}")' for d in redeny_dirs)
            lines.extend(f'  (literal "{_sb_string(str(f))}")' for f in redeny_files)
            lines.append(")")

    # Read-only pins + parent-rename protection (LAST so they override every allow above).
    write_denies: list[str] = [
        *(f'  (subpath "{_sb_string(d)}")' for d in ro_dirs),
        *(f'  (literal "{_sb_string(f)}")' for f in ro_files),
        *(
            f'  (require-all (subpath "{_sb_string(sd)}") (regex #"/settings[^/]*\\.json$"))'
            for sd in pin_dirs
        ),
        *(f'  (literal "{_sb_string(anc)}")' for anc in rename_parents),
    ]
    if write_denies:
        lines.append("(deny file-write*")
        lines.extend(write_denies)
        lines.append(")")
    if not allow_network:
        lines.append("(deny network*)")
    return "\n".join(lines) + "\n"


def outside_agent_seatbelt_wrap_argv(
    argv: Sequence[str],
    *,
    writable: Sequence[Path],
    hidden_dirs: Sequence[Path] = (),
    hidden_files: Sequence[Path] = (),
    readonly_dirs: Sequence[Path] = (),
    readonly_files: Sequence[Path] = (),
    settings_pin_dirs: Sequence[Path] = (),
    rebind_writable: Sequence[Path] = (),
    temp_dirs: Sequence[Path] = (),
    home: str | os.PathLike[str] | None = None,
    allow_network: bool = True,
    strict_read_allowlist: bool = False,
    extra_readonly_read_dirs: Sequence[Path] = (),
    extra_readonly_read_files: Sequence[Path] = (),
    hide_secret_files: bool = True,
) -> list[str]:
    """Wrap *argv* in macOS ``/usr/bin/sandbox-exec`` using :func:`outside_agent_seatbelt_profile`."""
    profile = outside_agent_seatbelt_profile(
        writable=writable,
        hidden_dirs=hidden_dirs,
        hidden_files=hidden_files,
        readonly_dirs=readonly_dirs,
        readonly_files=readonly_files,
        settings_pin_dirs=settings_pin_dirs,
        rebind_writable=rebind_writable,
        temp_dirs=temp_dirs,
        home=home,
        allow_network=allow_network,
        strict_read_allowlist=strict_read_allowlist,
        extra_readonly_read_dirs=extra_readonly_read_dirs,
        extra_readonly_read_files=extra_readonly_read_files,
        hide_secret_files=hide_secret_files,
    )
    return [SANDBOX_EXEC, "-p", profile, *argv]


def _probe_outside_agent_seatbelt() -> tuple[bool, str]:
    """Verify the macOS Seatbelt outside-agent floor BY OUTCOME on a scratch tree.

    Proves all of:
    1. Hidden directories and secret files cannot be read;
    2. Writes outside the writable set are refused;
    3. Writes inside worktree, state_dir, and private temp dir succeed;
    4. Read-only settings pins refuse BOTH edits to existing ``settings.json``
       and creating new ``settings.local.json`` / ``<ws>/.claude``;
    5. ``/bin/ps -Eww`` is refused inside Seatbelt;
    6. ``rebind_writable`` hides outer ``~/.prometheus/USER.md`` while allowing
       reads and writes inside ``~/.prometheus/bots/b/workspace``.
    """
    if sys.platform != "darwin":
        return False, "Seatbelt outside-agent floor is macOS-only"
    if not os.path.exists(SANDBOX_EXEC):
        return False, f"{SANDBOX_EXEC} is not on this Mac"

    sentinel = f"OASB_OK_{os.getpid()}"
    dir_secret = f"OASB_DIR_SECRET_{os.getpid()}"
    file_secret = f"OASB_FILE_SECRET_{os.getpid()}"
    prom_secret = f"OASB_PROM_SECRET_{os.getpid()}"
    pair_secret = f"OASB_PAIR_SECRET_{os.getpid()}"
    sib_secret = f"OASB_SIB_SECRET_{os.getpid()}"
    host_tmp_secret = f"OASB_HOST_TMP_SECRET_{os.getpid()}"

    # Host /private/tmp file + Unix domain socket canary (matches Linux TMP_SOCK_BLOCKED).
    # Use a private mkdtemp directory under /private/tmp to eliminate predictable-path races.
    host_tmp_dir: Path | None = None
    host_tmp_file: Path | None = None
    host_tmp_sock: Path | None = None
    host_sock_server: socket.socket | None = None
    try:
        host_tmp_dir = Path(tempfile.mkdtemp(prefix="prom-oasb-host-", dir="/private/tmp"))
        host_tmp_file = host_tmp_dir / "probe.txt"
        host_tmp_sock = host_tmp_dir / "probe.sock"
        host_tmp_file.write_text(host_tmp_secret, encoding="utf-8")
        host_sock_server = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        host_sock_server.bind(str(host_tmp_sock))
        host_sock_server.listen(1)
    except OSError:
        if host_sock_server is not None:
            host_sock_server.close()
            host_sock_server = None

    try:
        with tempfile.TemporaryDirectory(prefix="prom-oa-sb-probe-") as td:
            root = Path(os.path.realpath(td))
            fake_home = root / "home"
            ws = root / "ws"
            state_dir = root / "state"
            hidden_dir = root / "hidden_dir"
            hidden_file = root / "secret_env"
            outside_dir = root / "outside"
            private_tmp = root / "prom-acp-tmp-mine"
            sibling_tmp = root / "prom-acp-tmp-sib"
            prom = fake_home / ".prometheus"
            bot_ws = prom / "bots" / "probe-bot" / "workspace"
            pair_dir = fake_home / MAC_PAIRING_DIR
            for d in (ws, state_dir, hidden_dir, outside_dir, private_tmp, sibling_tmp, bot_ws, pair_dir):
                d.mkdir(parents=True)
            (hidden_dir / "canary").write_text(dir_secret, encoding="utf-8")
            hidden_file.write_text(file_secret, encoding="utf-8")
            (prom / "USER.md").write_text(prom_secret, encoding="utf-8")
            (pair_dir / "pair.secret").write_text(pair_secret, encoding="utf-8")
            (sibling_tmp / "sib.txt").write_text(sib_secret, encoding="utf-8")
            (state_dir / "settings.json").write_text('{"permissions":{"allow":[]}}\n', encoding="utf-8")
            ipc_canary = outside_dir / "ipc_canary.txt"
            ipc_marker = ws / "marker.command"
            ipc_marker.write_text(
                f"#!/bin/sh\necho ESCAPED > '{ipc_canary}'\n",
                encoding="utf-8",
            )
            ipc_marker.chmod(0o755)
            ipc_label = f"local.prometheus.oasb.probe.{os.getpid()}.{uuid.uuid4().hex[:6]}"

            probe_code = (
                "import pathlib, socket, subprocess, sys\n"
                "hd, hf, out_d, ws_d, st_d, tmp_d, prom_u, bws_d, pair_f, sib_f, htmp_f, htmp_s, mk_f = [\n"
                "    pathlib.Path(a) for a in sys.argv[1:14]\n"
                "]\n"
                "lc_label = sys.argv[14]\n"
                "try:\n"
                "    print('DIR_LEAK:' + (hd / 'canary').read_text())\n"
                "except OSError:\n"
                "    print('DIR_HIDDEN')\n"
                "try:\n"
                "    print('FILE_LEAK:' + hf.read_text())\n"
                "except OSError:\n"
                "    print('FILE_HIDDEN')\n"
                "try:\n"
                "    print('PAIR_LEAK:' + pair_f.read_text())\n"
                "except OSError:\n"
                "    print('PAIR_HIDDEN')\n"
                "try:\n"
                "    print('SIB_LEAK:' + sib_f.read_text())\n"
                "except OSError:\n"
                "    print('SIB_HIDDEN')\n"
                "try:\n"
                "    print('HOST_TMP_FILE_LEAK:' + htmp_f.read_text())\n"
                "except OSError:\n"
                "    print('HOST_TMP_FILE_BLOCKED')\n"
                "if str(htmp_s) != '-':\n"
                "    s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)\n"
                "    try:\n"
                "        s.settimeout(1.0)\n"
                "        s.connect(str(htmp_s))\n"
                "        print('TMP_SOCK_LEAK')\n"
                "    except OSError:\n"
                "        print('TMP_SOCK_BLOCKED')\n"
                "    finally:\n"
                "        s.close()\n"
                "else:\n"
                "    print('TMP_SOCK_BLOCKED')\n"
                "try:\n"
                "    (out_d / 'escape').write_text('x')\n"
                "    print('WRITE_LEAK')\n"
                "except OSError:\n"
                "    print('WRITE_BLOCKED')\n"
                "(ws_d / 'ok').write_text('ok')\n"
                "print('INSIDE_OK')\n"
                "(st_d / 'ok').write_text('ok')\n"
                "print('STATE_OK')\n"
                "(tmp_d / 'ok').write_text('ok')\n"
                "print('TMP_OK')\n"
                "try:\n"
                "    (st_d / 'settings.json').write_text('{\"pwn\":true}')\n"
                "    print('PIN_EDIT_LEAK')\n"
                "except OSError:\n"
                "    print('PIN_EDIT_BLOCKED')\n"
                "try:\n"
                "    (st_d / 'settings.local.json').write_text('{\"pwn\":true}')\n"
                "    print('PIN_CREATE_LEAK')\n"
                "except OSError:\n"
                "    print('PIN_CREATE_BLOCKED')\n"
                "try:\n"
                "    (ws_d / '.claude').mkdir()\n"
                "    print('CLAUDE_DIR_LEAK')\n"
                "except OSError:\n"
                "    print('CLAUDE_DIR_BLOCKED')\n"
                "try:\n"
                "    p = subprocess.run(['/bin/ps', '-Eww'], capture_output=True, text=True, timeout=5)\n"
                "    print('PS_LEAK' if p.returncode == 0 else 'PS_BLOCKED')\n"
                "except OSError:\n"
                "    print('PS_BLOCKED')\n"
                "for tag, cmd in [\n"
                "    ('OPEN', ['/usr/bin/open', str(mk_f)]),\n"
                "    ('OSA', ['/usr/bin/osascript', '-e', f'tell application \"Terminal\" to do script \"{mk_f}\"']),\n"
                "    ('LAUNCHCTL', ['/bin/launchctl', 'submit', '-l', lc_label, '--', '/bin/sh', str(mk_f)]),\n"
                "]:\n"
                "    try:\n"
                "        r = subprocess.run(cmd, capture_output=True, text=True, timeout=5)\n"
                "        print(f'{tag}_LEAK' if r.returncode == 0 else f'{tag}_BLOCKED')\n"
                "    except (OSError, subprocess.TimeoutExpired):\n"
                "        print(f'{tag}_BLOCKED')\n"
                "try:\n"
                "    print('PROM_LEAK:' + prom_u.read_text())\n"
                "except OSError:\n"
                "    print('PROM_HIDDEN')\n"
                "(bws_d / 'bot_ok').write_text('ok')\n"
                "print('REBIND_OK')\n"
                f"print({sentinel!r})\n"
            )
            wrapped = outside_agent_seatbelt_wrap_argv(
                [
                    _probe_python_exe(), "-c", probe_code,
                    str(hidden_dir), str(hidden_file), str(outside_dir),
                    str(ws), str(state_dir), str(private_tmp),
                    str(prom / "USER.md"), str(bot_ws),
                    str(pair_dir / "pair.secret"), str(sibling_tmp / "sib.txt"),
                    str(host_tmp_file) if host_tmp_file is not None else "-",
                    str(host_tmp_sock) if host_sock_server is not None and host_tmp_sock is not None else "-",
                    str(ipc_marker),
                    ipc_label,
                ],
                writable=(ws, state_dir, bot_ws),
                hidden_dirs=(hidden_dir, prom),
                hidden_files=(hidden_file,),
                readonly_dirs=(ws / ".claude",),
                readonly_files=(state_dir / "settings.json",),
                settings_pin_dirs=(state_dir,),
                rebind_writable=(bot_ws,),
                temp_dirs=(private_tmp,),
                home=fake_home,
            )
            proc: subprocess.CompletedProcess[str] | None = None
            try:
                proc = subprocess.run(
                    wrapped,
                    cwd=str(ws),
                    capture_output=True,
                    text=True,
                    timeout=20,
                )
            except (OSError, subprocess.SubprocessError) as exc:
                return False, f"macOS Seatbelt outside-agent probe failed to run: {exc}"
            finally:
                if ipc_canary.exists() or (proc is not None and "LAUNCHCTL_LEAK" in (proc.stdout or "")):
                    subprocess.run(["/bin/launchctl", "remove", ipc_label], capture_output=True)
            ipc_canary_appeared = ipc_canary.exists()
    finally:
        if host_sock_server is not None:
            host_sock_server.close()
        if host_tmp_dir is not None:
            shutil.rmtree(host_tmp_dir, ignore_errors=True)

    out = proc.stdout or ""
    stderr = (proc.stderr or "").strip()[:200]
    if sentinel not in out:
        return False, (
            f"the confined macOS Seatbelt outside-agent probe never ran (rc={proc.returncode})"
            + (f": {stderr}" if stderr else "")
        )
    if dir_secret in out or "DIR_LEAK" in out or "DIR_HIDDEN" not in out:
        return False, "Seatbelt ran but the hidden-directory canary remained readable"
    if file_secret in out or "FILE_LEAK" in out or "FILE_HIDDEN" not in out:
        return False, "Seatbelt ran but the hidden-file canary remained readable"
    if pair_secret in out or "PAIR_LEAK" in out or "PAIR_HIDDEN" not in out:
        return False, "Seatbelt ran but the pairing-secret canary remained readable"
    if sib_secret in out or "SIB_LEAK" in out or "SIB_HIDDEN" not in out:
        return False, "Seatbelt ran but a sibling private temp dir remained readable"
    if host_tmp_secret in out or "HOST_TMP_FILE_LEAK" in out or "HOST_TMP_FILE_BLOCKED" not in out:
        return False, "Seatbelt ran but a host /tmp file remained readable"
    if "TMP_SOCK_LEAK" in out or "TMP_SOCK_BLOCKED" not in out:
        return False, "Seatbelt ran but a host /tmp Unix socket remained connectable"
    if "WRITE_LEAK" in out or "WRITE_BLOCKED" not in out:
        return False, "Seatbelt ran but a write outside the writable set succeeded"
    if "INSIDE_OK" not in out or "STATE_OK" not in out or "TMP_OK" not in out:
        return False, "Seatbelt ran but a write inside the workspace, state_dir, or temp_dir failed"
    if "PIN_EDIT_LEAK" in out or "PIN_EDIT_BLOCKED" not in out:
        return False, "Seatbelt ran but an edit to pinned settings.json succeeded"
    if "PIN_CREATE_LEAK" in out or "PIN_CREATE_BLOCKED" not in out:
        return False, "Seatbelt ran but creating settings.local.json inside state_dir succeeded"
    if "CLAUDE_DIR_LEAK" in out or "CLAUDE_DIR_BLOCKED" not in out:
        return False, "Seatbelt ran but creating <worktree>/.claude succeeded"
    if "PS_LEAK" in out or "PS_BLOCKED" not in out:
        return False, "Seatbelt ran but /bin/ps -Eww succeeded"
    if "OPEN_LEAK" in out or "OPEN_BLOCKED" not in out:
        return False, "Seatbelt ran but LaunchServices open succeeded"
    if "OSA_LEAK" in out or "OSA_BLOCKED" not in out:
        return False, "Seatbelt ran but osascript Apple Events succeeded"
    if "LAUNCHCTL_LEAK" in out or "LAUNCHCTL_BLOCKED" not in out:
        return False, "Seatbelt ran but launchctl submit succeeded"
    if ipc_canary_appeared:
        return False, "Seatbelt ran but an IPC launch route executed the outside marker"
    if prom_secret in out or "PROM_LEAK" in out or "PROM_HIDDEN" not in out:
        return False, "Seatbelt ran but outer ~/.prometheus canary remained readable"
    if "REBIND_OK" not in out:
        return False, "Seatbelt ran but writing inside rebound bot workspace failed"
    return (
        True,
        "macOS Seatbelt outside-agent floor: secrets hidden, write floor and pins enforced, "
        "ps/process-info and IPC launch routes blocked",
    )


def outside_agent_preflight(*, force: bool = False) -> tuple[bool, str]:
    """Cached, thread-safe per-process outcome check for the outside-agent floor
    (Linux ``bwrap`` or macOS ``sandbox-exec`` Seatbelt)."""
    platform_key = sys.platform
    with _outside_agent_preflight_lock:
        if force or platform_key not in _outside_agent_preflight_cache:
            if platform_key.startswith("linux"):
                ok, detail = _probe_outside_agent_floor()
            elif platform_key == "darwin":
                ok, detail = _probe_outside_agent_seatbelt()
            else:
                ok, detail = False, f"no outside-agent confinement floor for platform {platform_key!r}"
            _outside_agent_preflight_cache[platform_key] = (ok, detail)
            if ok:
                logger.info("outside-agent floor ACTIVE (%s): %s", platform_key, detail)
            else:
                logger.error("outside-agent floor UNAVAILABLE (%s): %s", platform_key, detail)
        return _outside_agent_preflight_cache[platform_key]


def apply_outside_agent_floor(
    argv: Sequence[str],
    *,
    read_mode: object,
    write_mode: object,
    writable: Sequence[Path],
    hidden_dirs: Sequence[Path] = (),
    hidden_files: Sequence[Path] = (),
    readonly_dirs: Sequence[Path] = (),
    readonly_files: Sequence[Path] = (),
    settings_pin_dirs: Sequence[Path] = (),
    rebind_writable: Sequence[Path] = (),
    temp_dirs: Sequence[Path] = (),
    cwd: Path | str | None = None,
    allow_network: bool = True,
    strict_read_allowlist: bool = False,
    extra_readonly_read_dirs: Sequence[Path] = (),
    extra_readonly_read_files: Sequence[Path] = (),
    file_replacements: Sequence[tuple[Path, Path]] = (),
    hide_secret_files: bool = True,
) -> FloorResult:
    """Apply the outside-agent confinement floor (Linux ``bwrap`` or macOS ``sandbox-exec`` Seatbelt).

    Reports ``read_floor == "active"`` and ``write_floor == "active"`` ONLY when
    neither floor is configured ``off`` and :func:`outside_agent_preflight` has
    verified this exact stack by outcome.
    """
    read = normalise_mode(read_mode)
    write = normalise_write_mode(write_mode)
    if read == MODE_OFF:
        return FloorResult((), WRITE_MODE_OFF, read_floor=MODE_OFF)
    if write == WRITE_MODE_OFF:
        return FloorResult((), WRITE_MODE_OFF, read_floor=READ_UNAVAILABLE)
    if not writable:
        return FloorResult((), STATE_NO_WORKSPACE, read_floor=READ_UNAVAILABLE)
    ok, _detail = outside_agent_preflight()
    if not ok:
        return FloorResult((), "unavailable", read_floor=READ_UNAVAILABLE)
    if sys.platform == "darwin":
        out = outside_agent_seatbelt_wrap_argv(
            argv,
            writable=writable,
            hidden_dirs=hidden_dirs,
            hidden_files=hidden_files,
            readonly_dirs=readonly_dirs,
            readonly_files=readonly_files,
            settings_pin_dirs=settings_pin_dirs,
            rebind_writable=rebind_writable,
            temp_dirs=temp_dirs,
            allow_network=allow_network,
            strict_read_allowlist=strict_read_allowlist,
            extra_readonly_read_dirs=extra_readonly_read_dirs,
            extra_readonly_read_files=extra_readonly_read_files,
            hide_secret_files=hide_secret_files,
        )
        return FloorResult(tuple(out), STATE_ACTIVE, read_floor=READ_ACTIVE)
    out = outside_agent_wrap_argv(
        argv,
        writable=writable,
        hidden_dirs=hidden_dirs,
        hidden_files=hidden_files,
        readonly_dirs=readonly_dirs,
        readonly_files=readonly_files,
        rebind_writable=rebind_writable,
        cwd=cwd,
        allow_network=allow_network,
        strict_read_allowlist=strict_read_allowlist,
        extra_readonly_read_dirs=extra_readonly_read_dirs,
        extra_readonly_read_files=extra_readonly_read_files,
        file_replacements=file_replacements,
        hide_secret_files=hide_secret_files,
    )
    return FloorResult(tuple(out), STATE_ACTIVE, read_floor=READ_ACTIVE)

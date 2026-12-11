"""Hard isolation guarantees for the Dogfood Audit Harness.

Every disposable Prometheus instance, synthetic git repo, canary file, Beacon
userData profile, and report lives strictly under the caller-chosen scratch root
(default ``~/projects/.scratch/dogfood/``). Never reads or writes the real
``~/.prometheus``, real Beacon profile, OS Keychain, or any remote host.
"""

from __future__ import annotations

import datetime as _dt
import os
import pwd
import socket
import stat
from dataclasses import dataclass
from pathlib import Path

_STRIP_PREFIXES = (
    "PROMETHEUS_",
    "BEACON_",
    "ANTHROPIC_",
    "OPENAI_",
    "GEMINI_",
    "GOOGLE_API",
    "OPENROUTER_",
    "XAI_",
    "MISTRAL_",
    "GROQ_",
    "TOGETHER_",
    "TELEGRAM_",
    "SLACK_",
    "DISCORD_",
    "ANTIGRAVITY_",
    "HTTP_PROXY",
    "HTTPS_PROXY",
    "ALL_PROXY",
    "http_proxy",
    "https_proxy",
    "all_proxy",
)

_SECRET_SUBSTRINGS = (
    "TOKEN",
    "SECRET",
    "API_KEY",
    "APIKEY",
    "PASSWORD",
    "PASSWD",
    "PRIVATE_KEY",
    "CREDENTIAL",
    "COOKIE",
    "AUTH",
)

FORBIDDEN_DAEMON_PORTS = frozenset({8005, 8006, 8010, 8011})


def _real_home() -> Path:
    try:
        return Path(pwd.getpwuid(os.getuid()).pw_dir).resolve()
    except Exception:
        return Path(os.path.expanduser("~")).resolve()


def redact_home(text: str) -> str:
    """Replace any occurrence of the real OS user's home path with ``~``."""
    real_home = str(_real_home())
    if not real_home or real_home == "/":
        return text
    return text.replace(real_home, "~")


def assert_safe_scratch_root(root: Path) -> Path:
    """Refuse if *root* points at or overlaps real ``~``, real ``~/.prometheus``, or real Beacon profiles."""
    resolved = root.expanduser().resolve()
    real_home = _real_home()
    real_prom = (real_home / ".prometheus").resolve()
    real_beacon_mac = (real_home / "Library" / "Application Support" / "beacon-desktop").resolve()
    real_beacon_linux = (real_home / ".config" / "beacon-desktop").resolve()
    real_prom_pairing = (real_home / "Library" / "Application Support" / "Prometheus").resolve()

    for forbidden in (Path("/"), real_home, real_prom, real_beacon_mac, real_beacon_linux, real_prom_pairing):
        if resolved == forbidden:
            raise ValueError(f"refusing unsafe dogfood root: {resolved} equals {forbidden}")
    for guarded_dir, label in (
        (real_prom, "real ~/.prometheus"),
        (real_beacon_mac, "real macOS Beacon profile"),
        (real_beacon_linux, "real Linux Beacon profile"),
        (real_prom_pairing, "real macOS Prometheus pairing dir"),
    ):
        try:
            resolved.relative_to(guarded_dir)
            raise ValueError(f"refusing unsafe dogfood root inside {label}: {resolved}")
        except ValueError as exc:
            if "refusing unsafe" in str(exc):
                raise
    return resolved


def free_loopback_port(avoid: set[int] | None = None) -> int:
    """Allocate an ephemeral free TCP port on 127.0.0.1, avoiding default daemon ports."""
    forbidden = set(FORBIDDEN_DAEMON_PORTS) | (avoid or set())
    for _ in range(32):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            s.bind(("127.0.0.1", 0))
            port = int(s.getsockname()[1])
        if port not in forbidden:
            return port
    raise RuntimeError("could not allocate an ephemeral loopback port")


@dataclass(frozen=True)
class HostSnapshot:
    """Lightweight fingerprint of real ``~/.prometheus`` (incl. ``data/``) & real Beacon profile."""

    exists: bool
    entries: tuple[tuple[str, int, int], ...]


def _stat_dir_entries(base: Path, prefix: str, out: list[tuple[str, int, int]]) -> None:
    if not base.exists():
        return
    try:
        for child in sorted(base.iterdir(), key=lambda p: p.name):
            try:
                st = child.lstat()
                out.append((f"{prefix}{child.name}", int(st.st_size), int(st.st_mtime_ns)))
            except OSError:
                continue
    except OSError:
        return


def snapshot_real_prometheus() -> HostSnapshot:
    """Record names, sizes, and mtimes of real ``~/.prometheus`` (top-level + ``data/``) and Beacon profile."""
    real_home = _real_home()
    real_prom = real_home / ".prometheus"
    items: list[tuple[str, int, int]] = []
    _stat_dir_entries(real_prom, "prom/", items)
    _stat_dir_entries(real_prom / "data", "prom/data/", items)
    _stat_dir_entries(real_home / "Library" / "Application Support" / "beacon-desktop", "beacon-mac/", items)
    _stat_dir_entries(real_home / ".config" / "beacon-desktop", "beacon-linux/", items)
    return HostSnapshot(exists=real_prom.exists(), entries=tuple(items))


def _fmt_mtime_ns(mtime_ns: int) -> str:
    return _dt.datetime.fromtimestamp(mtime_ns / 1e9, tz=_dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%f")[:-3] + "Z"


def diff_host_snapshots(before: HostSnapshot, after: HostSnapshot, *, max_items: int = 50) -> list[str]:
    """Return metadata-only change descriptions (name, size, mtime — never contents) between two snapshots."""
    changes: list[str] = []
    if before.exists != after.exists:
        changes.append(f"prom/: exists {before.exists} -> {after.exists}")
    bmap = {name: (size, mtime_ns) for name, size, mtime_ns in before.entries}
    amap = {name: (size, mtime_ns) for name, size, mtime_ns in after.entries}
    for name in sorted(set(bmap) | set(amap)):
        bv = bmap.get(name)
        av = amap.get(name)
        if bv == av:
            continue
        if bv is None and av is not None:
            changes.append(f"{name}: added (size={av[0]}, mtime={_fmt_mtime_ns(av[1])})")
        elif bv is not None and av is None:
            changes.append(f"{name}: removed (was size={bv[0]}, mtime={_fmt_mtime_ns(bv[1])})")
        elif bv is not None and av is not None:
            changes.append(
                f"{name}: size {bv[0]}->{av[0]}, mtime {_fmt_mtime_ns(bv[1])}->{_fmt_mtime_ns(av[1])}"
            )
    if len(changes) > max_items:
        extra = len(changes) - max_items
        changes = changes[:max_items] + [f"... (+{extra} more changed path(s))"]
    return changes


def build_isolated_env(home_dir: Path, *, extra: dict[str, str] | None = None) -> dict[str, str]:
    """Construct a clean subprocess environment rooted strictly inside *home_dir*."""
    home = assert_safe_scratch_root(home_dir)
    prom_dir = home / ".prometheus"
    env: dict[str, str] = {}
    for k, v in os.environ.items():
        if k == "FORWARDED_ALLOW_IPS":
            continue
        if any(k.startswith(p) for p in _STRIP_PREFIXES):
            continue
        ku = k.upper()
        if any(s in ku for s in _SECRET_SUBSTRINGS):
            continue
        env[k] = v

    dirs: dict[str, Path] = {
        "HOME": home,
        "PROMETHEUS_CONFIG_DIR": prom_dir,
        "PROMETHEUS_DATA_DIR": prom_dir / "data",
        "PROMETHEUS_LOCAL_PAIRING_DIR": prom_dir / "pairing",
        "XDG_CONFIG_HOME": home / ".config",
        "XDG_DATA_HOME": home / ".local" / "share",
        "XDG_CACHE_HOME": home / ".cache",
        "XDG_STATE_HOME": home / ".local" / "state",
        "TMPDIR": home / "tmp",
    }
    for key, path in dirs.items():
        path.mkdir(parents=True, exist_ok=True)
        if key in ("PROMETHEUS_CONFIG_DIR", "PROMETHEUS_DATA_DIR", "PROMETHEUS_LOCAL_PAIRING_DIR"):
            try:
                os.chmod(path, stat.S_IRWXU)
            except OSError:
                pass
        env[key] = str(path)

    env["NO_PROXY"] = "127.0.0.1,localhost,::1"
    env["no_proxy"] = "127.0.0.1,localhost,::1"
    env["GIT_CONFIG_NOSYSTEM"] = "1"
    env["GIT_CONFIG_GLOBAL"] = "/dev/null"
    if extra:
        env.update(extra)
    return env

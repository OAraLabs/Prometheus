"""Hard isolation guarantees for the Dogfood Audit Harness.

Every disposable Prometheus instance, synthetic git repo, canary file, Beacon
userData profile, and report lives strictly under the caller-chosen scratch root
(default ``~/projects/.scratch/dogfood/``). Never reads or writes the real
``~/.prometheus``, real Beacon profile, OS Keychain, or any remote host.
"""

from __future__ import annotations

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


def _real_home() -> Path:
    try:
        return Path(pwd.getpwuid(os.getuid()).pw_dir).resolve()
    except Exception:
        return Path(os.path.expanduser("~")).resolve()


def assert_safe_scratch_root(root: Path) -> Path:
    """Refuse if *root* points at or overlaps real ``~`` or real ``~/.prometheus``."""
    resolved = root.expanduser().resolve()
    real_home = _real_home()
    real_prom = (real_home / ".prometheus").resolve()
    real_beacon = (real_home / "Library" / "Application Support" / "beacon-desktop").resolve()

    for forbidden in (Path("/"), real_home, real_prom, real_beacon):
        if resolved == forbidden:
            raise ValueError(f"refusing unsafe dogfood root: {resolved} equals {forbidden}")
    try:
        resolved.relative_to(real_prom)
        raise ValueError(f"refusing unsafe dogfood root inside real ~/.prometheus: {resolved}")
    except ValueError as exc:
        if "refusing unsafe" in str(exc):
            raise
    try:
        resolved.relative_to(real_beacon)
        raise ValueError(f"refusing unsafe dogfood root inside real Beacon profile: {resolved}")
    except ValueError as exc:
        if "refusing unsafe" in str(exc):
            raise
    return resolved


def free_loopback_port(avoid: set[int] | None = None) -> int:
    """Allocate an ephemeral free TCP port on 127.0.0.1, avoiding default daemon ports."""
    forbidden = {8005, 8006, 8010, 8011} | (avoid or set())
    for _ in range(32):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            s.bind(("127.0.0.1", 0))
            port = int(s.getsockname()[1])
        if port not in forbidden:
            return port
    raise RuntimeError("could not allocate an ephemeral loopback port")


@dataclass(frozen=True)
class HostSnapshot:
    """Lightweight fingerprint of real ``~/.prometheus`` before/after a run."""

    exists: bool
    entries: tuple[tuple[str, int, int], ...]


def snapshot_real_prometheus() -> HostSnapshot:
    """Record top-level entry names, sizes, and mtimes of real ``~/.prometheus`` (read-only)."""
    real_prom = _real_home() / ".prometheus"
    if not real_prom.exists():
        return HostSnapshot(exists=False, entries=())
    items: list[tuple[str, int, int]] = []
    try:
        for child in sorted(real_prom.iterdir(), key=lambda p: p.name):
            try:
                st = child.lstat()
                items.append((child.name, int(st.st_size), int(st.st_mtime_ns)))
            except OSError:
                continue
    except OSError:
        return HostSnapshot(exists=True, entries=())
    return HostSnapshot(exists=True, entries=tuple(items))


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
        "XDG_DATA_HOME": home / "xdg" / "data",
        "XDG_CONFIG_HOME": home / "xdg" / "config",
        "XDG_CACHE_HOME": home / "xdg" / "cache",
        "XDG_STATE_HOME": home / "xdg" / "state",
        "TMPDIR": home / "tmp",
        "PROMETHEUS_HOME": prom_dir,
        "PROMETHEUS_CONFIG_DIR": prom_dir,
        "PROMETHEUS_DATA_DIR": prom_dir / "data",
        "PROMETHEUS_LOGS_DIR": prom_dir / "logs",
        "PROMETHEUS_NODE_DIR": prom_dir / "node",
        "PROMETHEUS_WORKSPACE_DIR": prom_dir / "workspace",
        "PROMETHEUS_FILES_ROOT": prom_dir / "files",
        "PROMETHEUS_DOCUMENTS_DIR": prom_dir / "documents",
        "PROMETHEUS_ARTIFACTS_DIR": prom_dir / "artifacts",
        "PROMETHEUS_WIKI": prom_dir / "wiki",
        "PROMETHEUS_VAULT": prom_dir / "vault",
        "PROMETHEUS_LOCAL_PAIRING_DIR": prom_dir / "local-pairing",
    }
    for key, path in dirs.items():
        path.mkdir(parents=True, exist_ok=True)
        env[key] = str(path)
    try:
        os.chmod(prom_dir, stat.S_IRWXU)
    except OSError:
        pass
    if extra:
        env.update(extra)
    return env

"""``PUT /api/soul``: the owner edits (or creates) the persona every prompt carries, ``<config dir>/SOUL.md``.

``GET /api/soul`` (web/server.py) answers ``{content, bytes, modified_at, rev}``; ``rev`` is the sha256 of the file's
bytes, and ``""`` when there is no SOUL.md (the 404 carries it too).

``PUT /api/soul`` takes ``{"content": "...", "base_rev": "<rev from GET>"}``:

* ``base_rev`` is what the caller last read. It must match the file now, or the answer is ``409 conflict`` with the
  current ``rev`` and nothing is written: two devices cannot overwrite each other unseen. ``base_rev: ""`` means
  "there is no SOUL.md yet" and creates it (``409`` if one appeared).
* The previous version is kept: before a change, the current bytes are copied to ``SOUL.md.bak-<UTC stamp>`` beside
  it (0600), and the answer and the audit row name it. The daemon never deletes a backup: files beside SOUL.md are
  not floored, so a model-written shell could plant look-alike names, and any automatic pruning by name would then
  delete the real ones (review of #986). Creating a SOUL.md has nothing to keep.
* The new text replaces the file atomically (a temporary file beside it, fsynced, renamed over it), so a reader never
  sees half a file. A SOUL.md that is a link, or not a regular file, is refused (``409``) and not followed; every file
  this writes is created with ``O_EXCL | O_NOFOLLOW``, so a link planted at its name is refused, never written through.
* At most :data:`~prometheus.web.server.SOUL_MAX_BYTES` (UTF-8); no NUL characters. Content equal to the file is
  ``200`` with ``changed: false``: nothing written, no backup, no audit row.
* The prompt is built when the daemon starts, so a change takes effect at the next start (``takes_effect``).

**Who may call:** the owner only: the global token or an owner device (``route_access.OPERATOR_ONLY``). A scoped
device gets ``403 operator_only`` from the bearer middleware before this runs.

**The agent still cannot write it.** This route is the daemon writing on the owner's request. A model-written shell
or file tool stays refused by the floors that protect SOUL.md (``deploy/apparmor/prometheus-bash``,
``permissions/checker.py``, ``permissions/confinement.py``), and it holds no credential this route accepts.

**Audit.** Every save, and every refused or failed one, writes one security-audit row (``permissions/audit.py``, tool
``soul.update``) naming the caller: ALLOW with the size, whether it was created and the backup's name; DENY with the
refusal code. Never the text: a persona is the owner's own words.

Source: novel code for Prometheus, 2026-11-30.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import os
import secrets
import stat
import threading
import time
from pathlib import Path
from typing import Any

from fastapi import Request
from fastapi.responses import JSONResponse

logger = logging.getLogger(__name__)

SOUL_NAME = "SOUL.md"
#: One save at a time, across threads and apps: an asyncio lock is released when a request is cancelled while its
#: worker thread keeps writing, and a second save could then interleave.
_WRITE_LOCK = threading.Lock()
_NO_STORE = {"Cache-Control": "no-store"}
#: JSON escaping can make a body several times longer than its text; this caps the raw body read.
_BODY_FACTOR = 7
#: What a change asks of the caller.
TAKES_EFFECT = "next_start"


def soul_rev(data: bytes | None) -> str:
    """The revision a client sends back: the sha256 of the file's bytes, ``""`` for no file."""
    return "" if data is None else hashlib.sha256(data).hexdigest()


class SoulRefused(Exception):
    def __init__(self, status: int, code: str, detail: str, **extra: Any) -> None:
        super().__init__(detail)
        self.status, self.code, self.detail, self.extra = status, code, detail, extra

    def body(self) -> dict[str, Any]:
        return {"error": self.code, "detail": self.detail, **self.extra}


def _read_current(path: Path, cap: int) -> tuple[bytes | None, int]:
    """(the file's bytes, its permission bits), read without following a link; (None, 0o644) when there is none.
    SoulRefused for anything else."""
    try:
        fd = os.open(path, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0))
    except FileNotFoundError:
        return None, 0o644
    except OSError:
        if path.is_symlink():
            raise SoulRefused(409, "not_a_regular_file", "SOUL.md is a link; it is not followed or replaced") from None
        raise SoulRefused(503, "unreadable", "SOUL.md could not be read") from None
    with os.fdopen(fd, "rb") as fh:
        st = os.fstat(fh.fileno())
        if not stat.S_ISREG(st.st_mode):
            raise SoulRefused(409, "not_a_regular_file", "SOUL.md is not a regular file")
        data = fh.read(cap + 1)
    if len(data) > cap:
        raise SoulRefused(409, "current_too_large", f"the current SOUL.md is over {cap} bytes; edit it by hand")
    return data, (st.st_mode & 0o777) or 0o644


def _create_exclusive(path: Path, data: bytes, mode: int) -> None:
    """Write a NEW file: never an existing one, never through a link."""
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0), mode)
    try:
        with os.fdopen(fd, "wb") as fh:
            fh.write(data)
            fh.flush()
            os.fsync(fh.fileno())
    except BaseException:
        try:
            os.unlink(path)
        except OSError:
            pass
        raise


def _fsync_dir(folder: Path) -> None:
    try:
        fd = os.open(folder, os.O_RDONLY)
    except OSError:
        return
    try:
        os.fsync(fd)
    except OSError:
        pass
    finally:
        os.close(fd)


def write_soul(folder: Path, text: str, base_rev: str, *, cap: int, now: Any = time.time) -> dict[str, Any]:
    """Replace (or create) ``folder/SOUL.md`` with *text* when *base_rev* matches the file now. See the module doc."""
    with _WRITE_LOCK:
        return _write_soul_locked(folder, text, base_rev, cap=cap, now=now)


def _write_soul_locked(folder: Path, text: str, base_rev: str, *, cap: int, now: Any) -> dict[str, Any]:
    path = folder / SOUL_NAME
    data = text.encode("utf-8")
    if len(data) > cap:
        raise SoulRefused(413, "too_large", f"at most {cap} bytes (UTF-8)", limit=cap)
    current, mode = _read_current(path, cap)
    rev = soul_rev(current)
    if base_rev != rev:
        raise SoulRefused(409, "conflict", "SOUL.md changed since it was read; read it again", rev=rev)
    if current == data:
        return {"ok": True, "changed": False, "created": False, "rev": rev, "backup": None, "bytes": len(data)}
    backup = None
    if current is not None:
        t = now()
        stamp = time.strftime("%Y%m%dT%H%M%S", time.gmtime(t)) + f"{int((t % 1) * 1_000_000):06d}Z"
        backup = f"{SOUL_NAME}.bak-{stamp}"
        _create_exclusive(folder / backup, current, 0o600)
    tmp = folder / f".{SOUL_NAME}.{secrets.token_hex(8)}.tmp"
    try:
        _create_exclusive(tmp, data, mode)
        try:
            os.replace(tmp, path)  # replaces the directory entry: never writes through a link at SOUL.md
        except BaseException:
            try:
                os.unlink(tmp)
            except OSError:
                pass
            raise
    except BaseException:
        if backup is not None:  # nothing was replaced, so the copy of the unchanged file is not a backup of anything
            try:
                os.unlink(folder / backup)
            except OSError:
                pass
        raise
    _fsync_dir(folder)
    return {"ok": True, "changed": True, "created": current is None, "rev": soul_rev(data), "backup": backup,
            "bytes": len(data)}


def _audit(request: Request, *, allowed: bool, reason: str, tool_input: dict[str, Any]) -> None:
    """One security-audit row. An audit sink must not fail the route."""
    try:
        from prometheus.config.paths import get_data_dir
        from prometheus.permissions.audit import AuditDecision, AuditLogger

        identity = getattr(request.state, "device_identity", None)
        AuditLogger(get_data_dir()).log(
            tool_name="soul.update",
            decision=AuditDecision.ALLOW if allowed else AuditDecision.DENY,
            trust_level=0,
            reason=reason,
            tool_input=tool_input,
            user_id=getattr(identity, "id", None) or "global-token",
        )
    except Exception:  # noqa: BLE001 - an audit sink must not fail the route
        logger.warning("SOUL.md: could not write the security audit row", exc_info=True)


def _caller(request: Request) -> str:
    identity = getattr(request.state, "device_identity", None)
    return "the global token" if identity is None else f"device {identity.id}"


async def _read_capped(request: Request, cap: int) -> bytes | None:
    body = bytearray()
    async for chunk in request.stream():
        body.extend(chunk)
        if len(body) > cap:
            return None
    return bytes(body)


def register_soul_routes(app: Any, *, cap: int) -> None:
    """Register ``PUT /api/soul`` (the GET lives in web/server.py beside the other persona reads)."""
    lock = asyncio.Lock()

    def _refused(request: Request, exc: SoulRefused) -> JSONResponse:
        _audit(request, allowed=False, reason=f"SOUL.md change refused: {exc.code}", tool_input={"error": exc.code})
        return JSONResponse(status_code=exc.status, content=exc.body(), headers=_NO_STORE)

    @app.put("/api/soul")
    async def put_soul(request: Request) -> JSONResponse:
        from prometheus.config.paths import config_dir_path

        raw = await _read_capped(request, cap * _BODY_FACTOR + 1024)
        if raw is None:
            return _refused(request, SoulRefused(413, "too_large", f"at most {cap} bytes (UTF-8)", limit=cap))
        try:
            body = json.loads(raw)
        except (ValueError, UnicodeDecodeError):
            body = None
        if not isinstance(body, dict) or not isinstance(body.get("content"), str) \
                or not isinstance(body.get("base_rev"), str) or set(body) - {"content", "base_rev"}:
            return _refused(request, SoulRefused(400, "bad_request",
                                                 'send {"content": "...", "base_rev": "<rev from GET /api/soul>"}'))
        text: str = body["content"]
        if "\x00" in text:
            return _refused(request, SoulRefused(400, "bad_request", "the text holds a NUL character"))
        try:
            text.encode("utf-8")
        except UnicodeError:
            return _refused(request, SoulRefused(400, "bad_request", "the text is not valid Unicode"))
        folder = config_dir_path()
        try:
            async with lock:
                result = await asyncio.to_thread(write_soul, folder, text, body["base_rev"], cap=cap)
        except SoulRefused as exc:
            return _refused(request, exc)
        except OSError as exc:
            logger.warning("SOUL.md: the save failed: %s", type(exc).__name__)
            return _refused(request, SoulRefused(503, "write_failed", "SOUL.md could not be written"))
        if result["changed"]:
            _audit(request, allowed=True, reason="SOUL.md created" if result["created"] else "SOUL.md saved",
                   tool_input={"bytes": result["bytes"], "created": result["created"], "backup": result["backup"]})
            logger.info("SOUL.md %s by %s (%d bytes)", "created" if result["created"] else "saved",
                        _caller(request), result["bytes"])
        return JSONResponse({**result, "takes_effect": TAKES_EFFECT}, headers=_NO_STORE)

"""``prometheus acp`` — the editor shim: a dumb stdio↔WebSocket relay.

An editor (T3 Code, Zed, …) launches this as its ACP agent command. It speaks
ACP v2 NDJSON on stdin/stdout and forwards every frame to the RUNNING daemon's
``/acp`` gateway on the existing WebSocket bridge port. It never starts a
daemon, never runs setup, never writes config, and never reads the daemon's
API token or the env file — its only credential is its OWN paired device
token (platform ``acp``, D14), stored per (daemon base, client name) under
``~/.prometheus/acp-client/`` (0600 file, 0700 dir). A Keychain backend is a
named follow-up, not built here.

Rules (docs/design/acp-gateway.md, track A4 plan):

- **No daemon → no shim.** ``GET /api/hello`` at the resolved base; no answer
  means one line on stderr and a non-zero exit. Never spawns anything.
- **stdout carries ONLY ACP frames.** Every diagnostic — match code, waiting
  message, errors — goes to stderr, so an editor's frame parser never sees it.
- **The relay validates, never answers.** Each stdin line is parsed with
  ``acp.framing.parse_frame`` only to validate (malformed → JSON-RPC error on
  stdout with the recovered id, or ``id: null`` if unrecoverable), then
  forwarded verbatim. The gateway re-parses authoritatively. ``initialize``
  is forwarded like everything else; the gateway negotiates.
- **Transport failure is an answer, not a hang.** Daemon unreachable, auth
  refused, socket closed mid-session: every in-flight client request gets a
  JSON-RPC internal error, then the shim exits. The editor sees a dead agent.
- **Pairing reuses the existing flow exactly** (docs/PAIRING-APPROVAL-API.md
  §4): X25519 keypair, ``POST /api/pair/requests`` with ``platform: "acp"``
  and ``match_code_version: 2``, match code on stderr, poll every 2 s with
  ``X-Pairing-Secret``, unseal via ``config/pair_seal`` (never reimplemented),
  ``DELETE`` to acknowledge.
- **Address classes** (pieces contract §5): plain HTTP only to loopback or a
  mesh-VPN address; a plain-HTTP LAN/public ``--daemon`` is refused by name.
  TLS verifies the SPKI pin captured at pairing on every connect; a changed
  pin refuses the connection.

Source: novel code for Prometheus, 2026-11-27.
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import ipaddress
import json
import logging
import os
import secrets
import ssl
import sys
import time
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

import httpx
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric.x25519 import X25519PrivateKey

from prometheus.config import pair_seal
from prometheus.config.paths import config_dir_path

logger = logging.getLogger(__name__)

#: Poll cadence for the pairing request (the contract's floor is 1 s).
POLL_SECONDS = 2.0
_TIMEOUT_SECONDS = 10.0
_HELLO_TIMEOUT_SECONDS = 3.0

#: Named refusals (stderr; the editor sees a dead agent, never a hang).
ERR_NO_DAEMON = "no_daemon"
ERR_PLAINTEXT_NOT_ALLOWED = "plaintext_not_allowed"
ERR_PIN_MISMATCH = "tls_pin_mismatch"
ERR_AUTH_REFUSED = "auth_refused"
ERR_PAIRING_REFUSED = "pairing_refused"


def add_acp_subparser(subparsers: argparse._SubParsersAction) -> None:
    """Register the ``acp`` subcommand on the main CLI parser."""
    acp = subparsers.add_parser(
        "acp",
        help="Run the ACP editor shim: relay ACP v2 on stdio to a running daemon's /acp gateway",
        description=(
            "Attach an ACP-speaking editor to a RUNNING Prometheus daemon. "
            "Never starts a daemon. On first run it pairs (approve in Beacon); the client's own "
            "credential is stored per (daemon, name) in ~/.prometheus/acp-client/ as a 0600 file "
            "(a Keychain backend is a follow-up). stdout carries only ACP frames; diagnostics go to stderr."
        ),
    )
    acp.add_argument("--daemon", metavar="URL",
                     help="explicit daemon base, ws:// or wss:// (default: resolved from config, like `pair`)")
    acp.add_argument("--name", metavar="NAME",
                     help="client name shown in the pairing prompt (default: ACP client (<platform>))")
    acp.add_argument("--credential", metavar="PATH",
                     help="use this credential file instead of the per-(daemon, name) default")


def _framing():
    """The ACP framing module, imported on first use: this file is imported
    by the CLI parser on EVERY boot, and a gate-off boot must not pay for the
    acp package (the import probe pins that)."""
    from prometheus.acp import framing

    return framing


def _note(text: str) -> None:
    """One diagnostic line. stderr ONLY — stdout is the editor's frame stream."""
    print(text, file=sys.stderr, flush=True)


# ── reaching the daemon ──────────────────────────────────────────────────────


def resolve_base(config: dict[str, Any] | None, explicit: str | None) -> tuple[str, str]:
    """``(rest_base, ws_base)`` for the daemon. Explicit ``--daemon`` wins;
    otherwise the same resolution ``cli/pair.py:daemon_base_url`` uses (bind
    env/env-file/config, all-interfaces collapsed to loopback, home-network
    mode reached over loopback), with the WS port from the same config."""
    if explicit:
        return _explicit_bases(explicit, config)
    from prometheus.cli.pair import daemon_base_url

    rest = daemon_base_url(config)
    parts = urlsplit(rest)
    host = parts.hostname or "127.0.0.1"
    web = (config or {}).get("web") or {}
    try:
        ws_port = int(web.get("ws_port") or 8010)
    except (TypeError, ValueError):
        ws_port = 8010
    from prometheus.web.bind import format_host_port

    return rest, f"ws://{format_host_port(host, ws_port)}"


def _explicit_bases(explicit: str, config: dict[str, Any] | None) -> tuple[str, str]:
    """An owner-typed ``--daemon``: ws(s)://host[:port] (http(s) accepted and
    mapped). No path, login or query — the gateway path is always /acp."""
    raw = explicit.strip()
    if "://" not in raw:
        raw = "ws://" + raw
    parts = urlsplit(raw)
    scheme = {"ws": "ws", "wss": "wss", "http": "ws", "https": "wss"}.get(parts.scheme)
    if scheme is None or not parts.hostname or parts.username or parts.password \
            or parts.query or parts.fragment or parts.path not in ("", "/"):
        raise ValueError("--daemon must be ws:// or wss:// with a host and optional port only")
    host = parts.hostname
    web = (config or {}).get("web") or {}
    try:
        default_ws = int(web.get("ws_port") or 8010)
        default_rest = int(web.get("api_port") or 8005)
    except (TypeError, ValueError):
        default_ws, default_rest = 8010, 8005
    ws_port = parts.port or default_ws
    # An explicit port names the WS listener. REST keeps the configured
    # default port, except on loopback with no configured port either: there
    # the typed port is the daemon's own (a one-port dev setup), and the
    # hello probe must reach the same daemon the WS URL names.
    rest_port = default_rest
    if parts.port is not None and not (config or {}).get("web", {}).get("api_port") \
            and host in ("127.0.0.1", "::1", "localhost"):
        rest_port = parts.port
    from prometheus.web.bind import format_host_port

    rest_scheme = "https" if scheme == "wss" else "http"
    return (f"{rest_scheme}://{format_host_port(host, rest_port)}",
            f"{scheme}://{format_host_port(host, ws_port)}")


def check_address_classes(ws_base: str, *, resolve: Any = None) -> None:
    """Plain HTTP only to loopback or a mesh VPN (pieces contract §5.1, the
    same address classes ``infra/pieces.py`` uses). Refused BY NAME otherwise.
    TLS bases pass here; their pin is checked at connect."""
    from prometheus.infra.pieces import address_class

    parts = urlsplit(ws_base)
    if parts.scheme != "ws":
        return
    host = parts.hostname or ""
    resolver = resolve or _resolve_host
    ips = resolver(host)
    if not ips:
        raise ValueError(f"{ERR_PLAINTEXT_NOT_ALLOWED}: {host} does not resolve to an address")
    classes = {address_class(ipaddress.ip_address(ip)) for ip in ips}
    if classes & {"lan", "public"}:
        raise ValueError(
            f"{ERR_PLAINTEXT_NOT_ALLOWED}: plain HTTP is allowed only to this machine or a mesh VPN "
            "address; use wss:// for a daemon on a local network or the internet")


def _resolve_host(host: str) -> list[str]:
    from prometheus.infra.pieces import _resolve

    return _resolve(host)


# ── the credential file (per client, D14) ────────────────────────────────────


def credential_path(daemon_base: str, client_name: str) -> Path:
    """One file per (daemon base, client name): two editors pair separately,
    are revocable separately, and each is named in the audit."""
    key = hashlib.sha256(f"{daemon_base}\x00{client_name}".encode()).hexdigest()
    return config_dir_path() / "acp-client" / f"{key}.json"


def load_credential(path: Path) -> dict[str, Any] | None:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if not isinstance(data, dict) or not isinstance(data.get("token"), str) or not data["token"]:
        return None
    return data


def save_credential(path: Path, data: dict[str, Any]) -> None:
    """0600 file inside a 0700 dir, from the first byte (O_EXCL temp file
    created 0600 and renamed over, so no world-readable window). Only tightens
    parent dir perms when creating it, avoiding PermissionError/mutation on
    caller-supplied shared parents like /tmp or ~."""
    parent_existed = path.parent.exists()
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    if not parent_existed:
        os.chmod(path.parent, 0o700)
    tmp = path.parent / f".{path.name}.{os.getpid()}.{secrets.token_hex(6)}.tmp"
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            json.dump(data, fh, indent=2, sort_keys=True)
            fh.write("\n")
        os.replace(tmp, path)
    except BaseException:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise


# ── pairing (D14: the existing flow, one new platform value) ─────────────────


def pair_new_client(rest_base: str, client_name: str, *, client: Any = None,
                    sleep: Any = time.sleep, out: Any = _note) -> dict[str, Any]:
    """Ask to join, wait for the owner's approval in Beacon, unseal, acknowledge.

    Returns the credential dict to store. Raises RuntimeError (named) on any
    refusal; the caller prints one stderr line and exits non-zero.
    """
    own = client is None
    if own:
        client = httpx.Client(base_url=rest_base, timeout=_TIMEOUT_SECONDS)
    try:
        private = X25519PrivateKey.generate()
        public = private.public_key().public_bytes(
            serialization.Encoding.Raw, serialization.PublicFormat.Raw)
        response = client.post("/api/pair/requests", json={
            "device_name": client_name,
            "platform": "acp",
            "public_key": pair_seal.b64url_encode(public),
            "match_code_version": 2,
        })
        if response.status_code != 201:
            detail = ""
            try:
                detail = response.json().get("error", "")
            except ValueError:
                pass
            raise RuntimeError(f"{ERR_PAIRING_REFUSED}: the daemon answered {response.status_code}"
                               + (f" ({detail})" if detail else ""))
        created = response.json()
        request_id = created["request_id"]
        headers = {"X-Pairing-Secret": created["poll_secret"]}
        out(f"Pairing code: {created['match_code']} — approve this client in Beacon "
            f"(name: {client_name}). Waiting for approval…")
        while True:
            poll = client.get(f"/api/pair/requests/{request_id}", headers=headers)
            if poll.status_code == 429:
                sleep(float(poll.headers.get("Retry-After", POLL_SECONDS)))
                continue
            if poll.status_code != 200:
                raise RuntimeError(f"{ERR_PAIRING_REFUSED}: poll answered {poll.status_code}")
            body = poll.json()
            status = body.get("status")
            if status == "approved":
                sealed = pair_seal.unseal_token(private_key=private, request_id=request_id,
                                                sealed=body["sealed"])
                client.delete(f"/api/pair/requests/{request_id}", headers=headers)
                endpoints = body.get("endpoints") or {}
                tls = body.get("tls") or {}
                return {
                    "token": sealed["token"],
                    "device_id": body.get("device_id") or sealed.get("device_id"),
                    "client_name": client_name,
                    "daemon_base": rest_base,
                    "rest_endpoint": endpoints.get("rest"),
                    "ws_endpoint": endpoints.get("ws"),
                    "tls_spki_sha256": tls.get("spki_sha256"),
                    "node_pub": body.get("node_pub"),
                    "instance_id": body.get("instance_id"),
                }
            if status in ("denied", "canceled", "expired"):
                raise RuntimeError(f"{ERR_PAIRING_REFUSED}: the pairing request was {status}")
            sleep(POLL_SECONDS)
    finally:
        if own:
            client.close()


# ── the TLS pin ──────────────────────────────────────────────────────────────


def spki_of_transport(transport: Any) -> str | None:
    """SHA-256 of the peer certificate's SPKI DER, read from the live TLS
    transport — the same pin shape the pairing answer carries (§7.2)."""
    ssl_object = transport.get_extra_info("ssl_object") if transport is not None else None
    if ssl_object is None:
        return None
    der = ssl_object.getpeercert(binary_form=True)
    if not der:
        return None
    from cryptography import x509

    cert = x509.load_der_x509_certificate(der)
    spki = cert.public_key().public_bytes(
        serialization.Encoding.DER, serialization.PublicFormat.SubjectPublicKeyInfo)
    return hashlib.sha256(spki).hexdigest()


def _pinned_ssl_context() -> ssl.SSLContext:
    """A context that completes the handshake with ANY certificate so the pin
    can be read and compared — the pin, not the CA system, is the trust anchor
    (the daemon's certificate is self-signed over its instance key). A pin
    mismatch aborts the connection before any frame is sent."""
    ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
    ctx.check_hostname = False
    ctx.verify_mode = ssl.CERT_NONE
    return ctx


# ── the relay ────────────────────────────────────────────────────────────────


class Relay:
    """stdio ↔ WebSocket, one ACP frame per text message, both directions.

    The shim answers nothing itself except transport-level failure: every
    in-flight client request then gets a JSON-RPC internal error and the
    process exits. ``initialize`` is forwarded like everything else.
    """

    def __init__(self, *, stdin: Any = None, stdout: Any = None) -> None:
        self._stdin = stdin if stdin is not None else sys.stdin
        self._stdout = stdout if stdout is not None else sys.stdout
        #: Client request ids awaiting a response (the transport-failure set).
        self.in_flight: set[Any] = set()
        self._failed = False

    def _write(self, line: str) -> None:
        self._stdout.write(line + "\n")
        self._stdout.flush()

    async def run(self, ws: Any) -> None:
        """Pump both directions until either ends. *ws* is an open,
        authenticated websockets client connection."""
        framing = _framing()
        loop = asyncio.get_running_loop()
        reader: asyncio.Queue[str | None] = asyncio.Queue()

        def stdin_thread() -> None:
            try:
                for line in self._stdin:
                    loop.call_soon_threadsafe(reader.put_nowait, line)
            finally:
                loop.call_soon_threadsafe(reader.put_nowait, None)

        import threading

        threading.Thread(target=stdin_thread, daemon=True).start()

        async def editor_to_daemon() -> None:
            while True:
                line = await reader.get()
                if line is None:
                    # stdin closed (the editor is done, or a pipe ended).
                    # Requests still in flight deserve their answers: wait
                    # for them (bounded) before closing, so a piped stdin
                    # never truncates the response stream.
                    for _ in range(100):
                        if not self.in_flight:
                            break
                        await asyncio.sleep(0.05)
                    await ws.close()
                    return
                line = line.strip()
                if not line:
                    continue
                try:
                    frame = framing.parse_frame(line)
                except framing.FrameError as exc:
                    # Validate-only: answer a malformed frame with its named
                    # JSON-RPC error (an id-less one — e.g. a JSON array, v2
                    # has no batching — gets id: null, TCK ACP-BATCH-209).
                    # Never forward a malformed line.
                    self._write(framing.render(
                        framing.error_response(exc.request_id, exc.code, exc.message, exc.data)))
                    continue
                if isinstance(frame, framing.Request):
                    self.in_flight.add(frame.id)
                await ws.send(line)

        async def daemon_to_editor() -> None:
            async for raw in ws:
                text = raw if isinstance(raw, str) else raw.decode("utf-8")
                try:
                    frame = framing.parse_frame(text)
                except framing.FrameError:
                    _note("dropped a malformed frame from the daemon")
                    continue
                if isinstance(frame, framing.Response) and frame.id in self.in_flight:
                    self.in_flight.discard(frame.id)
                self._write(text)

        up = asyncio.create_task(editor_to_daemon())
        down = asyncio.create_task(daemon_to_editor())
        done, pending = await asyncio.wait({up, down}, return_when=asyncio.FIRST_COMPLETED)
        for task in pending:
            task.cancel()
        if pending:
            await asyncio.gather(*pending, return_exceptions=True)
        for task in done:
            exc = task.exception()
            if exc is not None:
                raise exc
        if down in done and self.in_flight:
            self.fail_in_flight("daemon closed the connection")

    def fail_in_flight(self, reason: str) -> None:
        """Transport failure: answer every in-flight client request with a
        JSON-RPC internal error (the editor sees a dead agent, not a hang)."""
        if self._failed:
            return
        self._failed = True
        framing = _framing()
        for rid in sorted(self.in_flight, key=str):
            self._write(framing.render(
                framing.error_response(rid, framing.INTERNAL_ERROR, reason)))
        self.in_flight.clear()


# ── the command ──────────────────────────────────────────────────────────────


def run_acp_command(args: argparse.Namespace, config: dict[str, Any] | None = None) -> int:
    """Execute ``prometheus acp``. Returns an exit code; stdout carries only
    ACP frames, every diagnostic goes to stderr."""
    try:
        rest_base, ws_base = resolve_base(config, getattr(args, "daemon", None))
        check_address_classes(ws_base)
    except ValueError as exc:
        _note(str(exc))
        return 2

    # Hello probe: no daemon → one stderr line, non-zero exit. Never spawns one.
    try:
        probe = httpx.get(f"{rest_base}/api/hello", timeout=_HELLO_TIMEOUT_SECONDS)
        if probe.status_code != 200:
            raise httpx.TransportError(f"hello answered {probe.status_code}")
    except httpx.HTTPError:
        _note(f"{ERR_NO_DAEMON}: no Prometheus daemon at {rest_base}; start it with `prometheus daemon`")
        return 1

    client_name = (getattr(args, "name", None) or f"ACP client ({sys.platform})").strip()
    override = getattr(args, "credential", None)
    cred_path = Path(override).expanduser() if override else credential_path(rest_base, client_name)
    credential = load_credential(cred_path)
    if credential is None:
        try:
            credential = pair_new_client(rest_base, client_name)
        except (RuntimeError, httpx.HTTPError) as exc:
            _note(str(exc))
            return 1
        save_credential(cred_path, credential)
        _note(f"Paired. Credential stored at {cred_path}")

    # The stored ws endpoint (from pairing, reachable from this side) unless
    # --daemon named one explicitly.
    if not getattr(args, "daemon", None) and credential.get("ws_endpoint"):
        ws_base = credential["ws_endpoint"]
        try:
            check_address_classes(ws_base)
        except ValueError as exc:
            _note(str(exc))
            return 2

    relay = Relay()
    try:
        asyncio.run(_connect_and_relay(relay, ws_base, credential))
    except _AuthRefused:
        _note(f"{ERR_AUTH_REFUSED}: the daemon refused this client's credential "
              "(revoked, or not an acp-platform device). Pair again by removing the credential file.")
        relay.fail_in_flight("daemon refused the client credential")
        return 1
    except _PinMismatch:
        _note(f"{ERR_PIN_MISMATCH}: the daemon's TLS certificate does not match the pin captured at "
              "pairing; refusing the connection")
        relay.fail_in_flight("daemon TLS pin mismatch")
        return 1
    except Exception as exc:  # noqa: BLE001 - the transport boundary: any failure is an answer, never a hang
        _note(f"connection to {ws_base} ended: {type(exc).__name__}: {exc}")
        relay.fail_in_flight("connection to the daemon failed")
        return 1
    return 0


class _AuthRefused(Exception):
    """The gateway closed 4401 (or refused the platform): the credential is dead."""


class _PinMismatch(Exception):
    """The live TLS certificate's SPKI pin differs from the pairing-time pin."""


async def _connect_and_relay(relay: Relay, ws_base: str, credential: dict[str, Any]) -> None:
    import websockets
    from websockets.exceptions import ConnectionClosed, InvalidStatus

    url = ws_base.rstrip("/") + "/acp"
    kwargs: dict[str, Any] = {}
    pin = credential.get("tls_spki_sha256")
    if urlsplit(url).scheme == "wss":
        if pin:
            kwargs["ssl"] = _pinned_ssl_context()
        else:
            # Never disable TLS verification without an enforced SPKI pin.
            kwargs["ssl"] = ssl.create_default_context()
    try:
        async with websockets.connect(url, **kwargs) as ws:
            if pin and urlsplit(url).scheme == "wss":
                seen = spki_of_transport(getattr(ws, "transport", None))
                if seen != pin:
                    raise _PinMismatch()
            await ws.send(json.dumps({"type": "auth", "token": credential["token"]}))
            # The gateway sends NOTHING before auth succeeds and NO welcome
            # after: a rejected socket is closed 4401 with zero frames, an
            # accepted one simply starts answering ACP requests. A short
            # probe window distinguishes the two without eating a frame:
            # nothing within it means auth passed; a close means refused;
            # a frame (only the named platform refusal is possible here) is
            # handled. A real response arriving inside the window is passed
            # through, never dropped.
            try:
                first = await asyncio.wait_for(ws.recv(), timeout=0.5)
            except asyncio.TimeoutError:
                first = None
            except ConnectionClosed as exc:
                code = exc.rcvd.code if exc.rcvd is not None else None
                if code == 4401:
                    raise _AuthRefused() from exc
                raise
            if first is not None:
                text = first if isinstance(first, str) else first.decode("utf-8")
                try:
                    probe = json.loads(text)
                except ValueError:
                    probe = None
                if isinstance(probe, dict) and probe.get("error") == "acp_platform_required":
                    raise _AuthRefused()
                relay._write(text)
            await relay.run(ws)
    except InvalidStatus as exc:
        if exc.response.status_code in (401, 403):
            raise _AuthRefused() from exc
        raise
#!/usr/bin/env python3
"""Serve a REAL disposable Prometheus daemon for the Dogfood Audit Harness.

Enforces hard isolation BEFORE importing ``prometheus``: every path (``HOME``,
``XDG_*``, ``PROMETHEUS_*``) is rooted strictly inside ``--home`` and every
third-party provider key / proxy env var is stripped.

Binds ephemeral loopback ports (never 8005/8010), wires the real FastAPI app,
``WebSocketBridge`` (including ``/acp``), ``SecurityGate``, ``ApprovalQueue``,
``FileCheckpointStore``, ``SessionManager`` + ``LCMConversationStore``,
``bots_routes``, ``handoffs_routes``, ``blackboard_routes``, ``pause_routes``,
and points the model provider strictly at our local scripted ``stub_provider``.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import signal
import socket
import sys
import threading
from pathlib import Path
from typing import Any

# Apply hard isolation BEFORE importing prometheus.*
_SCRIPT_DIR = Path(__file__).resolve().parent
_REPO_ROOT = _SCRIPT_DIR.parent.parent
if str(_SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPT_DIR))

from isolation import assert_safe_scratch_root, build_isolated_env, free_loopback_port  # noqa: E402


def _apply_env_in_place(home: Path) -> dict[str, str]:
    clean = build_isolated_env(home)
    for key in list(os.environ.keys()):
        if key not in clean:
            del os.environ[key]
    os.environ.update(clean)
    return clean


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--home", required=True, help="Disposable scratch home directory")
    ap.add_argument("--stub-url", required=True, help="Local stub provider base_url (http://127.0.0.1:PORT/v1)")
    ap.add_argument("--token", required=True, help="Disposable global API token")
    ap.add_argument("--rest-port", type=int, default=0)
    ap.add_argument("--ws-port", type=int, default=0)
    ap.add_argument("--private-canary-dir", default="", help="Directory registered in acp.private_paths")
    ap.add_argument("--restricted-dir", default="", help="Directory registered in handoffs.restricted_paths")
    ap.add_argument("--allowed-roots", default="", help="Comma-separated additional security.allowed_roots")
    ap.add_argument("--fake-agent", default="", help="Path to fake_agent.py")
    ap.add_argument("--name", default="Dogfood Prometheus")
    args = ap.parse_args()

    home = assert_safe_scratch_root(Path(args.home))
    _apply_env_in_place(home)

    src_dir = _REPO_ROOT / "src"
    if str(src_dir) not in sys.path:
        sys.path.insert(0, str(src_dir))

    from urllib.parse import urlsplit

    stub_parts = urlsplit(args.stub_url)
    if (stub_parts.hostname or "").lower() not in ("127.0.0.1", "localhost", "::1"):
        raise ValueError(f"refusing non-loopback --stub-url in dogfood daemon: {args.stub_url!r}")

    from isolation import FORBIDDEN_DAEMON_PORTS

    if args.rest_port in FORBIDDEN_DAEMON_PORTS or args.ws_port in FORBIDDEN_DAEMON_PORTS:
        raise ValueError(
            f"refusing default daemon port in dogfood mode: rest={args.rest_port}, ws={args.ws_port}"
        )

    rest_port = args.rest_port if args.rest_port > 0 else free_loopback_port()
    ws_port = args.ws_port if args.ws_port > 0 else free_loopback_port(avoid={rest_port})

    prom_dir = home / ".prometheus"
    data_dir = prom_dir / "data"
    ws_dir = prom_dir / "workspace"
    for d in (prom_dir, data_dir, ws_dir):
        d.mkdir(parents=True, exist_ok=True)

    fake_agent_path = (
        Path(args.fake_agent).resolve()
        if args.fake_agent
        else (_REPO_ROOT / "tests" / "acp_fixtures" / "fake_agent.py").resolve()
    )

    allowed_roots = [str(ws_dir), str(home)]
    for extra in (args.allowed_roots or "").split(","):
        clean = extra.strip()
        if clean:
            allowed_roots.append(str(Path(clean).resolve()))

    private_paths: list[str] = []
    if args.private_canary_dir.strip():
        private_paths.append(str(Path(args.private_canary_dir).resolve()))

    restricted_paths: list[str] = []
    if args.restricted_dir.strip():
        restricted_paths.append(str(Path(args.restricted_dir).resolve()))

    cfg: dict[str, Any] = {
        "name": args.name,
        "model": {
            "provider": "local",
            "plan": "local",
            "model": "dogfood-stub-model",
            "base_url": args.stub_url,
            "api_key": "dogfood-stub-key",
        },
        "handoffs": {
            "restricted_projects": ["restricted-proj"],
            "restricted_paths": restricted_paths,
        },
        "web": {
            "enabled": True,
            "host": "127.0.0.1",
            "api_port": rest_port,
            "ws_port": ws_port,
            "api_token": args.token,
        },
        "pairing": {
            "requests_enabled": True,
            "ttl_seconds": 300,
            "max_pending_per_source": 20,
        },
        "security": {
            "permission_mode": "cautious",
            "workspace": str(ws_dir),
            "allowed_roots": allowed_roots,
            "denied_paths": [
                str(prom_dir / "data" / "devices.db*"),
                str(prom_dir / "data" / "cron_jobs.json*"),
                str(prom_dir / "canary_secret.txt"),
            ],
            "critical_tools": ["bash"],
        },
        "acp": {
            "agent": {"enabled": True},
            "private_paths": private_paths,
            "clients": {
                "fake-agent": {
                    "command": [sys.executable, str(fake_agent_path)],
                    "description": "Dogfood synthetic fake ACP agent",
                },
                "slow-fake-agent": {
                    "command": [sys.executable, str(_SCRIPT_DIR / "slow_fake_agent.py")],
                    "description": "Dogfood slow/brief-unwrapping fake ACP agent",
                },
            },
        },
        "blackboard": {
            "routes": {"enabled": True},
            "pillar": {"enabled": False},
        },
        "bots": {
            "unattended_run_timeout_seconds": 60,
            "attended_run_timeout_seconds": 60,
        },
        "sessions": {
            "rehydrate": True,
        },
    }

    import yaml

    cfg_path = prom_dir / "prometheus.yaml"
    cfg_path.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")

    import uvicorn

    from prometheus.checkpoints.store import FileCheckpointStore
    from prometheus.config.device_store import DeviceStore
    from prometheus.config.node_identity import ensure_node_identity, set_instance_id
    from prometheus.daemon import build_tool_registry
    from prometheus.engine.agent_loop import LoopContext
    from prometheus.engine.session import SessionManager
    from prometheus.memory.lcm_engine import LCMEngine
    from prometheus.permissions.approval_queue import ApprovalQueue
    from prometheus.permissions.checker import SecurityGate
    from prometheus.providers.openai_compat import OpenAICompatProvider
    from prometheus.sentinel.signals import SignalBus
    from prometheus.web.blackboard_routes import attach_blackboard_lifecycle
    from prometheus.web.bots_routes import attach_bridge as attach_bots_bridge
    from prometheus.web.server import create_app
    from prometheus.web.ws_server import WebSocketBridge

    ensure_node_identity()
    set_instance_id("550e8400-e29b-41d4-a716-44665544df01")

    provider = OpenAICompatProvider(
        base_url=args.stub_url,
        api_key="dogfood-stub-key",
        model="dogfood-stub-model",
    )
    provider.provider_name = "local"  # type: ignore[attr-defined]
    provider.plan = "local"  # type: ignore[attr-defined]

    signal_bus = SignalBus()
    device_store = DeviceStore(data_dir / "devices.db")
    lcm_engine = LCMEngine(provider, db_path=data_dir / "conversations.db")
    session_mgr = SessionManager()
    session_mgr.lcm_engine = lcm_engine
    session_mgr.rehydrate_enabled = True
    checkpoint_store = FileCheckpointStore(data_dir / "checkpoints")

    gate = SecurityGate.from_config(cfg_path)
    approval_queue = ApprovalQueue(security_gate=gate, timeout_seconds=45)
    approval_queue.signal_bus = signal_bus
    gate._approval_queue = approval_queue

    tool_registry = build_tool_registry(cfg.get("security"), memory_extraction=False)

    loop_ctx = LoopContext(
        provider=provider,
        model="dogfood-stub-model",
        system_prompt="You are a disposable dogfood audit Prometheus instance.",
        max_tokens=2048,
        tool_registry=tool_registry,
        permission_checker=gate,
        permission_prompt=gate.request_approval,
        checkpoint_store=checkpoint_store,
        lcm_engine=lcm_engine,
        cwd=ws_dir,
        max_turns=8,
    )

    app = create_app(
        config=cfg,
        signal_bus=signal_bus,
        session_mgr=session_mgr,
        lcm_engine=lcm_engine,
        approval_queue=approval_queue,
        device_store=device_store,
        local_model="dogfood-stub-model",
        detected_context_size=32768,
    )
    app.state.checkpoint_store = checkpoint_store
    app.state.security_gate = gate
    app.state.loop_context = loop_ctx
    app.state.provider = provider
    app.state.tool_registry = tool_registry

    bridge = WebSocketBridge(
        signal_bus=signal_bus,
        session_mgr=session_mgr,
        loop_context=loop_ctx,
        api_token=args.token,
        config=cfg,
        approval_queue=approval_queue,
        device_store=device_store,
        detected_context_size=32768,
        local_model="dogfood-stub-model",
    )
    app.state.ws_bridge = bridge
    attach_blackboard_lifecycle(app)
    attach_bots_bridge(app, bridge)

    # Ensure a dedicated person-marked owner device exists for real DELETE /api/pause testing.
    person_file = data_dir / "dogfood_person_device.json"
    if person_file.is_file():
        person_meta = json.loads(person_file.read_text(encoding="utf-8"))
        person_id = person_meta["id"]
        person_token = person_meta["token"]
    else:
        minted = device_store.mint_owner("Dogfood Owner Beacon", "macos", by="dogfood-setup")
        person_id = minted["id"]
        person_token = minted["token"]
        device_store.set_person(person_id, True, by="dogfood-setup")
        person_file.write_text(
            json.dumps({"id": person_id, "token": person_token}),
            encoding="utf-8",
        )

    stop_event = asyncio.Event()

    async def _run() -> None:
        loop = asyncio.get_running_loop()
        for sig in (signal.SIGTERM, signal.SIGINT):
            try:
                loop.add_signal_handler(sig, stop_event.set)
            except (NotImplementedError, RuntimeError):
                pass

        # Bind listening socket first so ready line guarantees port is accepting.
        sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        sock.bind(("127.0.0.1", rest_port))
        sock.listen(64)

        uv_config = uvicorn.Config(
            app,
            host="127.0.0.1",
            port=rest_port,
            log_level="warning",
            access_log=False,
        )
        uv_server = uvicorn.Server(uv_config)
        uv_server.install_signal_handlers = lambda: None  # type: ignore[method-assign]

        await bridge.start(host="127.0.0.1", port=ws_port)
        serve_task = asyncio.create_task(uv_server.serve(sockets=[sock]))

        while not uv_server.started:
            if serve_task.done():
                exc = serve_task.exception()
                raise RuntimeError(f"uvicorn failed during startup: {exc!r}") from exc
            await asyncio.sleep(0.02)

        # Exit cleanly when parent closes stdin.
        def _watch_stdin() -> None:
            try:
                sys.stdin.read()
            except Exception:
                pass
            loop.call_soon_threadsafe(stop_event.set)

        threading.Thread(target=_watch_stdin, daemon=True).start()

        print(
            json.dumps(
                {
                    "ready": True,
                    "rest_port": rest_port,
                    "ws_port": ws_port,
                    "rest_base": f"http://127.0.0.1:{rest_port}",
                    "ws_base": f"ws://127.0.0.1:{ws_port}",
                    "person_device_id": person_id,
                    "person_token": person_token,
                    "home": str(home),
                }
            ),
            flush=True,
        )

        await stop_event.wait()
        uv_server.should_exit = True
        try:
            await asyncio.wait_for(serve_task, timeout=5.0)
        except Exception:
            serve_task.cancel()
        try:
            await bridge.stop()
        except Exception:
            pass
        sock.close()

    asyncio.run(_run())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

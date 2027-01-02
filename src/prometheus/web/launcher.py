"""Convenience launcher for the Mission Control web stack.

Starts both the FastAPI REST server (8005) and WebSocket bridge (8010)
as async tasks. The daemon is the only caller (``oara daemon``, in
daemon.py); there is no standalone entry point, and no
``python -m prometheus.web``.

Both listeners bind the one address resolved by :mod:`prometheus.web.bind`
(``--bind`` > ``PROMETHEUS_WEB_BIND`` > ``web.bind`` > ``0.0.0.0``).

Usage in daemon.py:
    from prometheus.web.launcher import launch_web
    web_task = asyncio.create_task(launch_web(config=config, session_mgr=mgr, ...))
"""

from __future__ import annotations

import asyncio
import logging
from typing import Any

logger = logging.getLogger(__name__)


async def launch_web(
    config: dict[str, Any],
    boot_sha: str = "unknown",
    signal_bus: Any | None = None,
    session_mgr: Any | None = None,
    telemetry: Any | None = None,
    skill_registry: Any | None = None,
    profile_store: Any | None = None,
    profile_state: Any | None = None,
    lcm_engine: Any | None = None,
    agent_loop: Any | None = None,
    approval_queue: Any | None = None,
    loop_context: Any | None = None,
    skill_creator: Any | None = None,
    gateway_adapter: Any | None = None,
    mcp_runtime: Any | None = None,
    on_tools_changed: Any | None = None,
    checkpoint_store: Any | None = None,
    memory_store: Any | None = None,
    wiki_compiler: Any | None = None,
    static_dir: str | None = None,
    detected_context_size: int | None = None,
    local_model: str | None = None,
    detected_kv_cache: dict[str, Any] | None = None,
    backend_registry: Any | None = None,
    computer_integration: Any | None = None,
    computer_runner: Any | None = None,
    hold_lifts: Any | None = None,
    origin_fetcher: Any | None = None,
    bind: str | None = None,
    bind_source: str | None = None,
    config_path: str | None = None,
    api_host: str | None = None,
    api_port: int = 8005,
    ws_host: str | None = None,
    ws_port: int = 8010,
    lan_tls: Any | None = None,
    request_restart: Any | None = None,
    gateway_registry: Any | None = None,
) -> None:
    """Start both REST API and WebSocket servers.

    *bind* is the already-resolved listen address (the daemon passes the result
    of ``--bind`` > ``PROMETHEUS_WEB_BIND`` > ``web.bind``) and *bind_source*
    says which of those decided it (``"flag"``, ``"env"``, ``"config"`` or
    ``"default"``); when *bind* is omitted both are resolved here from the
    environment and *config*. A *bind* given without a source is treated as
    pinned by the caller, so ``PUT /api/network`` never claims the config file
    can change it. *config_path* is the file the daemon read its config from
    (``PUT /api/network`` writes the SAME file), or ``None``. *api_host* / *ws_host*
    override it per server and exist for callers that need the two apart. An
    invalid address raises :class:`~prometheus.web.bind.BindError` before
    anything is built or bound.

    *lan_tls* (``web.tls.lan_tls_plan``) is the home network: plain HTTP then
    listens on loopback only, and a second REST server and a second WebSocket
    listener serve the LAN bind over TLS with the instance certificate
    (pairing PR 5, docs/design/lan-tls-pr5.md).
    """

    from pathlib import Path
    from prometheus.web.bind import (
        ResolvedBind,
        all_interfaces_warning,
        format_host_port,
        parse_bind,
        resolve_bind,
    )
    from prometheus.web.server import create_app, start_web
    from prometheus.web.ws_server import WebSocketBridge

    from prometheus.web.tls import listener_hosts, server_ssl_context

    if bind is not None:
        resolved = ResolvedBind(parse_bind(bind, "bind"), bind_source or "caller")
    else:
        resolved = resolve_bind(config)
    address = resolved.address
    # Home network over TLS (pairing PR 5): plain HTTP then listens on loopback only.
    plain_host, _tls_host = listener_hosts(address, lan_tls)
    api_host = plain_host if api_host is None else api_host
    ws_host = plain_host if ws_host is None else ws_host

    # Polish sprint WS2: when no explicit static_dir is passed, fall back to
    # the shipped frontend at <package>/web/static/. Users can override via
    # config.web.static_dir, but the package default means a fresh install
    # gets a working dashboard without extra wiring.
    if static_dir is None:
        cfg_static = config.get("web", {}).get("static_dir")
        if cfg_static:
            static_dir = str(cfg_static)
        else:
            shipped = Path(__file__).resolve().parent / "static"
            if shipped.exists():
                static_dir = str(shipped)

    # Shared mutable state ref for agent state
    agent_state_ref = {"state": "idle"}

    # GRAFT-MOBILE-BRIDGE 1: ONE DeviceStore shared by the REST middleware and
    # the WS bridge, so a revocation or last_seen stamp is immediately visible
    # to both. Created unconditionally — on an open (token-less) daemon device
    # tokens are simply never consulted.
    from prometheus.config.device_store import DeviceStore

    device_store = DeviceStore()
    # Computer use v1.1 (the door): a device counts as a person only once
    # marked, and the marks live in THIS store — the one the middleware reads.
    # Desktop prompts are answered through the same surfaces as every other
    # approval, so the web gets both queues.
    if computer_runner is not None:
        computer_runner.people.bind_device_store(device_store)
        from prometheus.permissions.approval_queue import ApprovalQueues

        approval_queue = ApprovalQueues(approval_queue, computer_runner.channel)
    # Lifting a device's hold asks a person (permissions/hold_lifts.py): the holds live in THIS store, and the
    # request is answered through the same surfaces as every other approval, the WebSocket's included.
    if hold_lifts is not None:
        from prometheus.permissions.approval_queue import ApprovalQueues

        hold_lifts.bind_device_store(device_store)
        approval_queue = ApprovalQueues(approval_queue, hold_lifts)

    # Create FastAPI app
    app = create_app(
        config=config,
        boot_sha=boot_sha,
        signal_bus=signal_bus,
        session_mgr=session_mgr,
        telemetry=telemetry,
        skill_registry=skill_registry,
        profile_store=profile_store,
        profile_state=profile_state,
        lcm_engine=lcm_engine,
        agent_loop=agent_loop,
        approval_queue=approval_queue,
        model_router=getattr(loop_context, "model_router", None),
        static_dir=static_dir,
        skill_creator=skill_creator,
        device_store=device_store,
        # The resolved-budget inputs. Without these the web app has no context
        # window in scope, which is how /api/lcm came to publish a literal.
        detected_context_size=detected_context_size,
        local_model=local_model,
        detected_kv_cache=detected_kv_cache,
        backend_registry=backend_registry,
        computer_integration=computer_integration,
        computer_runner=computer_runner,
        hold_lifts=hold_lifts,
    )

    # The facts store and the wiki built from it. A session purge reads and retracts both so that
    # what was learned from a purged chat goes with it. None when memory is not running; the purge
    # route then says so instead of reporting a retraction that did not happen.
    app.state.memory_store = memory_store
    app.state.wiki_compiler = wiki_compiler

    # Wire agent state ref into the app
    app.state.agent_state_ref = agent_state_ref
    # Sprint 2 (OAra): surface the compactor so /api/status can report the
    # compaction block — the middleware config audit probes it (config-dark law).
    app.state.compactor = getattr(loop_context, "compactor", None)
    # Gateway liveness so /api/status can report a dark gateway. None when no
    # gateway is wired — /api/status then reports "wired: false" rather than
    # inventing a health verdict for something that isn't there.
    app.state.gateway_adapter = gateway_adapter
    # #332: the live MCP runtime (None = MCP unconfigured this boot). The
    # /api/mcp routes drive connect/disconnect/probe through this handle and
    # reach the tool registry via loop_context, same as _deferred_status.
    app.state.mcp_runtime = mcp_runtime
    # #370: the daemon's grammar refresh. Anything that registers or
    # unregisters tools in the shared registry AFTER boot must call it,
    # or the model keeps decoding against the boot-time tool set — the
    # registry says a tool exists and the grammar cannot produce it.
    app.state.on_tools_changed = on_tools_changed
    app.state.checkpoint_store = checkpoint_store
    # The independent refresh behind `deployment.tree_vs_origin`.
    # None here means the axis has no evidence of its own and will
    # degrade to unknown once the cached ref goes stale — which is
    # the intended behaviour, not a gap.
    app.state.origin_fetcher = origin_fetcher

    # What GET/PUT /api/network report and change: the address the daemon listens on and which source decided
    # it, and the config file it was read from (docs/PAIRING-APPROVAL-API.md, 2.2).
    app.state.resolved_bind = resolved
    app.state.config_path = config_path
    # The Pillars settings routes switch the shadow seam live through the slot both loops hold
    # (pillars/live.ShadowSlot; web/pillars_routes.py). None when no pillar program is configured: nothing to switch.
    _slot = getattr(loop_context, "shadow_seam", None)
    app.state.shadow_slot = _slot if callable(getattr(_slot, "lease", None)) else None

    # Announce the daemon on the home network. The advertiser is timid by construction (web/discovery.py):
    # it does nothing unless the mode is home_network and discovery.mdns is on, it needs the optional
    # `discovery` extra and says so once when that is missing, and a failure is a status, never an exception.
    # It starts and stops with the web server; the TXT record is the same dictionary GET /api/hello answers.
    from prometheus.config.display_name import display_name
    from prometheus.web.discovery import Advertiser
    from prometheus.web.network import ALL_INTERFACES, NetworkSettings, describe

    from prometheus.web.tls import advertised_endpoint

    network_settings = NetworkSettings.from_config(config)       # says once if a switch is not a boolean
    # Home network over TLS (pairing PR 5): the mode is home_network because TLS serves the LAN, and mDNS
    # announces the TLS REST port with tls=1 (the TXT record is hello for THAT port).
    app.state.lan_tls = lan_tls
    network_state = describe(address, resolved.source, network_settings, tls=lan_tls is not None)
    advertised_port, advertised_tls = advertised_endpoint(lan_tls, api_port)
    advertiser = Advertiser(
        state=network_state,
        settings=network_settings,
        port=advertised_port,
        hello=lambda: app.state.hello_payload(tls=advertised_tls),
        display_name=lambda: display_name(config),
    )
    app.state.advertiser = advertiser
    app.router.add_event_handler("startup", advertiser.start)
    app.router.add_event_handler("shutdown", advertiser.stop)

    # Create WebSocket bridge. The WS uses the SAME token as the REST
    # middleware (config.web.api_token or PROMETHEUS_API_TOKEN); empty => auth
    # disabled on both, in lockstep. Resolved here, never logged.
    import os as _os
    _api_token = config.get("web", {}).get("api_token") or _os.environ.get(
        "PROMETHEUS_API_TOKEN", ""
    )
    bridge = WebSocketBridge(
        signal_bus=signal_bus,
        session_mgr=session_mgr,
        loop_context=loop_context,
        agent_state_ref=agent_state_ref,
        api_token=_api_token,
        config=config,
        approval_queue=approval_queue,
        device_store=device_store,
        detected_context_size=detected_context_size,
        local_model=local_model,
    )

    # The main server's window can be read only after a model is loaded (LM Studio), so it can change after start.
    def _window_is(window: int | None) -> None:
        app.state.detected_context_size = window
        bridge.detected_context_size = window

    if app.state.compactor is not None:
        app.state.compactor.window_listeners.append(_window_is)

    # Expose the bridge on the FastAPI app so REST routes (e.g.
    # POST /api/chat/send) can dispatch user messages through the same flow
    # the WebSocket uses, without duplicating the session+agent plumbing.
    app.state.ws_bridge = bridge
    # The speech route's reply holder hears every frame the bridge broadcasts (web/speech_routes.py).
    from prometheus.web.speech_routes import attach_bridge

    attach_bridge(app, bridge)
    # The git status of a work folder (web/git_routes.py): the watcher hears the bridge's frames and tells owner
    # sockets when a folder changed; its startup proves the process limit holds before git/1 is advertised.
    from prometheus.web.git_routes import attach_bridge as attach_git_watch

    attach_git_watch(app, bridge)
    # Blackboard pillar & worker lifecycle (blackboard/0): auto-starts the confined pillar ONLY if
    # blackboard.routes.enabled and blackboard.pillar.enabled are true; stops pillar + revokes its
    # self-minted D22 token + cancels active workers on shutdown.
    from prometheus.web.blackboard_routes import attach_blackboard_lifecycle

    attach_blackboard_lifecycle(app)
    # Declarative Bots (WP-X.48): attaches the lazy bot-session guard hook to the bridge and
    # starts the daemon-side routine scheduler only if bot manifests exist on disk (zero boot import).
    from prometheus.web.bots_routes import attach_bridge as attach_bots_bridge

    attach_bots_bridge(app, bridge, gateway_registry=gateway_registry)
    # POST /api/restart: the daemon's own restart, when it was started as the daemon.
    if request_restart is not None:
        app.state.request_restart = request_restart
    # Task re-engagement for non-Telegram conversations goes through the
    # bridge, so a worker's result shows in the Beacon conversation that
    # spawned it (tasks/reengage.py).
    from prometheus.tasks.reengage import get_reengage_router

    get_reengage_router().set_bridge(bridge.inject_turn)
    # A spawned worker asks its parent conversation for approval here
    # (POST /api/workers/approvals, loopback only).
    from prometheus.tasks.manager import get_task_manager

    from prometheus.tasks.worker_auth import worker_approval_url

    get_task_manager().worker_approval_url = worker_approval_url(api_host, api_port)
    # Pairing requests (docs/PAIRING-APPROVAL-API.md): the owner's Beacon sockets hear about a new device
    # asking to join, and a socket that connects later is told what is still waiting. Telegram prompts
    # are OPT-IN (pairing.telegram_prompts, off by default): attach() does nothing unless it is on.
    pairing = getattr(app.state, "pairing", None)
    if pairing is not None:
        bridge.attach_pairing(pairing)
        if gateway_adapter is not None:
            from prometheus.gateway.telegram_pairing import TelegramPairingPrompts

            TelegramPairingPrompts(gateway_adapter, pairing).attach()
    # The chat Stop (WS interrupt / POST /api/chat/interrupt) stops a
    # session's desktop tasks first (computer-use v1.1 §5.1.7).
    bridge.computer_runner = computer_runner
    # The cockpit (computer-use v1.1 PR 6): the desktop action log goes out
    # on the SignalBus (durable, backfilled, promoted to computer_* frames)
    # and, for clients without its decoders, as chat-timeline frames.
    if computer_runner is not None and signal_bus is not None:
        from prometheus.computer.livestream import (
            ComputerLiveStream,
            keep_per_session_from,
        )
        from prometheus.computer.thumbnails import ThumbnailConfig
        from prometheus.config.paths import data_dir_path

        # PR 6b: the bridge IS the ThumbnailSink — it holds the per-socket
        # identity and capability maps, so it is the only place that can
        # answer "which sockets may receive a desktop picture". Its
        # send_thumbnail/viewer_count gate on all four conditions; a
        # global-token connection is never eligible.
        #
        # A malformed thumbnails block is logged, not swallowed: the
        # config-dark law says a subsystem that is expected-enabled but dark
        # is a failure state. Note the defaults are themselves fail-safe —
        # `persist` parses to OFF on any bad value, so a typo cannot turn on
        # the one path that writes desktop pixels to disk.
        thumb_errors: list[str] = []
        thumb_config = ThumbnailConfig.from_config(config, thumb_errors)
        for err in thumb_errors:
            logger.warning("computer_use.thumbnails: %s", err)

        computer_runner.live = ComputerLiveStream(
            signal_bus, bridge=bridge, telemetry=telemetry,
            keep_per_session=keep_per_session_from(config),
            thumbnail_sink=bridge, thumb_config=thumb_config,
            thumbnail_data_dir=str(data_dir_path()))
        # No pick survives a restart: end the ones the durable log still
        # shows as on, so a reconnecting Beacon does not show a stale pick.
        await computer_runner.live.end_stale_picks()

    # GRAFT Piece 2: APNs push. Enabled-but-broken fails the BOOT, loudly —
    # a missing key or missing deps must not degrade to silent no-pushes
    # (config-dark law, same stance as the Paperclip gateway below).
    push_cfg = (config.get("push") or {})
    if isinstance(push_cfg, dict) and push_cfg.get("enabled", False):
        try:
            import cryptography  # noqa: F401
            import h2  # noqa: F401
        except ImportError as exc:
            raise RuntimeError(
                "push.enabled is true but the push deps are missing — "
                "pip install 'oara-prometheus[push]' (cryptography + h2)"
            ) from exc
        from prometheus.push.apns import APNsSender, ApnsConfig
        from prometheus.push.dispatcher import PushDispatcher

        apns_config = ApnsConfig.from_config(push_cfg)  # raises on bad config
        sender = APNsSender(apns_config)
        dispatcher = PushDispatcher(device_store, sender, bridge)
        bridge.push_dispatcher = dispatcher
        if signal_bus:
            signal_bus.subscribe("*", dispatcher.on_signal)
        # Piece 18: a Live Activity for a job the phone did not start. One 10 s tick over what is running; the
        # sources are the bridge's turns, the TaskManager's tasks and coding runs, and the desktop tasks.
        from prometheus.push.job_activity import (
            DesktopSource,
            JobActivityWatcher,
            JobSource,
            TaskSource,
            TurnSource,
        )

        def _known_tool(name: str) -> bool:
            # Read at each call: tools are registered and dropped after boot (MCP servers, packs).
            registry = getattr(loop_context, "tool_registry", None)
            return registry is not None and registry.get(name) is not None

        dispatcher.known_tool = _known_tool
        coding_source = TaskSource(get_task_manager(), kind="coding", known_tool=_known_tool)
        job_sources: list[JobSource] = [TurnSource(bridge, known_tool=_known_tool),
                                        TaskSource(get_task_manager(), kind="task"), coding_source]
        if computer_runner is not None:
            job_sources.append(DesktopSource(computer_runner))
        if signal_bus:
            signal_bus.subscribe("coding_round", coding_source.on_signal)
            signal_bus.subscribe("coding_tool", coding_source.on_signal)
        job_watcher = JobActivityWatcher(dispatcher, device_store, sources=job_sources)
        job_watcher.start()
        app.state.job_activity_watcher = job_watcher
        logger.info("APNs push enabled — topic %s, key %s",
                    apns_config.topic, apns_config.key_id)

    # Paperclip fleet orchestration: when gateway.paperclip.enabled, mount the
    # heartbeat client behind POST /api/paperclip/wake. Runs work turns through
    # the SAME bridge flow as Beacon chat (sessions paperclip:issue:{id}).
    # A bad config raises here — an enabled-but-broken gateway must fail the
    # boot loudly, not silently drop wakes (config-dark law).
    paperclip_cfg = (config.get("gateway", {}) or {}).get("paperclip") or {}
    if isinstance(paperclip_cfg, dict) and paperclip_cfg.get("enabled"):
        from prometheus.gateway.paperclip import PaperclipGateway

        app.state.paperclip_gateway = PaperclipGateway(
            paperclip_cfg, bridge, daemon_config=config
        )
        logger.info(
            "Paperclip gateway enabled — wake endpoint POST /api/paperclip/wake -> %s",
            paperclip_cfg.get("api_url"),
        )

    logger.info(
        "Starting Mission Control — REST on %s, WebSocket on %s",
        format_host_port(api_host, api_port), format_host_port(ws_host, ws_port),
    )
    servers = [
        start_web(app, host=api_host, port=api_port, config=config),
        bridge.start(host=ws_host, port=ws_port),
    ]
    tls_hosts: tuple[str, ...] = ()
    if lan_tls is not None:
        servers += [
            start_web(app, host=lan_tls.host, port=lan_tls.api_port, config=config, tls=lan_tls),
            bridge.start(host=lan_tls.host, port=lan_tls.ws_port, ssl=server_ssl_context(lan_tls)),
        ]
        tls_hosts = (lan_tls.host,)
        logger.info(
            "Home network: REST over TLS on %s, WebSocket over TLS on %s; plain HTTP on this machine only",
            format_host_port(lan_tls.host, lan_tls.api_port), format_host_port(lan_tls.host, lan_tls.ws_port),
        )
    # One warning per start, not one per listener: it is the same exposure.
    for wide_host in (api_host, ws_host, *tls_hosts):
        warning = all_interfaces_warning(wide_host)
        if warning:
            logger.warning(warning)
            break
    # What the network mode adds: plain HTTP on the home network, a home_network switch that cannot work.
    # (The all-interfaces warning above is already in `warnings` for an open bind; it is not said twice.)
    for notice in network_state.warnings:
        if notice.code != ALL_INTERFACES:
            logger.warning("network: %s", notice.message)

    # The git self-test (is git held by the process limit here?) runs BEFORE any listener binds, so no client's
    # `subscribed` ack can be built before `git/1` is decided (web/git_routes.py).
    await app.state.git_watch.prepare()
    # Run every listener concurrently
    await asyncio.gather(*servers)

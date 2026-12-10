"""End-to-end Dogfood Audit Scenarios 1–9.

Drives a real disposable Prometheus daemon (paired with ``stub_provider.py`` and
the real ``tests/acp_fixtures/fake_agent.py``), the real ``prometheus acp`` CLI
shim, real confinement floors (macOS Seatbelt / Linux bwrap), real worktrees,
real Blackboard + pillar launcher, real Bots CRUD/runner/spend-ledger, real
Pause Everything, and (when ``beacon_dir`` is provided) the real built Beacon
Electron app under a scratch ``--user-data-dir`` + ``--use-mock-keychain``.
"""

from __future__ import annotations

import asyncio
import json
import os
import platform
import secrets
import subprocess
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import httpx
import websockets

_SCRIPT_DIR = Path(__file__).resolve().parent
_REPO_ROOT = _SCRIPT_DIR.parent.parent
if str(_SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPT_DIR))

from isolation import build_isolated_env  # noqa: E402
from stub_provider import StubModelServer  # noqa: E402


def _http_client(base_url: str, *, timeout: float = 15.0) -> httpx.Client:
    """Loopback HTTP client that never obeys host HTTP(S)_PROXY env vars."""
    return httpx.Client(base_url=base_url, timeout=timeout, trust_env=False)


@dataclass
class ScenarioResult:
    number: int
    name: str
    status: str  # PASS | FAIL | NOT_WIRED | SKIPPED
    expected: str
    steps: list[str] = field(default_factory=list)
    evidence: list[str] = field(default_factory=list)
    bugs: list[str] = field(default_factory=list)
    security_findings: list[str] = field(default_factory=list)
    screenshots: list[str] = field(default_factory=list)
    duration_seconds: float = 0.0


class DisposableDaemon:
    """Manages a disposable ``serve_dogfood_daemon.py`` child process."""

    def __init__(
        self,
        *,
        home: Path,
        stub_url: str,
        global_token: str,
        private_canary_dir: Path,
        restricted_dir: Path,
        allowed_roots: list[Path],
        fake_agent: Path,
    ) -> None:
        self.home = home
        self.stub_url = stub_url
        self.global_token = global_token
        self.private_canary_dir = private_canary_dir
        self.restricted_dir = restricted_dir
        self.allowed_roots = allowed_roots
        self.fake_agent = fake_agent
        self.proc: subprocess.Popen[str] | None = None
        self.rest_port: int = 0
        self.ws_port: int = 0
        self.rest_base: str = ""
        self.ws_base: str = ""
        self.person_device_id: str = ""
        self.person_token: str = ""
        self.stderr_log: Path = home / "daemon.stderr.log"

    def start(self) -> DisposableDaemon:
        import queue
        import threading

        self.stderr_log.parent.mkdir(parents=True, exist_ok=True)
        cmd = [
            sys.executable,
            str(_SCRIPT_DIR / "serve_dogfood_daemon.py"),
            "--home",
            str(self.home),
            "--stub-url",
            self.stub_url,
            "--token",
            self.global_token,
            "--rest-port",
            "0",
            "--ws-port",
            "0",
            "--private-canary-dir",
            str(self.private_canary_dir),
            "--restricted-dir",
            str(self.restricted_dir),
            "--allowed-roots",
            ",".join(str(p) for p in self.allowed_roots),
            "--fake-agent",
            str(self.fake_agent),
        ]
        daemon_env = build_isolated_env(self.home)
        src_dir = str(_REPO_ROOT / "src")
        daemon_env["PYTHONPATH"] = f"{src_dir}:{daemon_env.get('PYTHONPATH', '')}".rstrip(":")
        with self.stderr_log.open("a", encoding="utf-8") as err_fh:
            self.proc = subprocess.Popen(
                cmd,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=err_fh,
                text=True,
                env=daemon_env,
            )
        assert self.proc.stdout is not None
        ready_q: queue.Queue[str] = queue.Queue(maxsize=1)

        def _read_ready() -> None:
            assert self.proc is not None and self.proc.stdout is not None
            try:
                ready_q.put(self.proc.stdout.readline())
            except Exception:
                ready_q.put("")

        threading.Thread(target=_read_ready, daemon=True).start()
        try:
            line = ready_q.get(timeout=25.0)
        except queue.Empty as exc:
            self.stop()
            err_tail = self.stderr_log.read_text(encoding="utf-8", errors="replace")[-1500:]
            raise RuntimeError(f"disposable daemon timed out during boot (25s): {err_tail}") from exc
        if not line:
            self.stop()
            err_tail = self.stderr_log.read_text(encoding="utf-8", errors="replace")[-1500:]
            raise RuntimeError(f"disposable daemon failed to boot: {err_tail}")
        info = json.loads(line)
        self.rest_port = int(info["rest_port"])
        self.ws_port = int(info["ws_port"])
        self.rest_base = str(info["rest_base"])
        self.ws_base = str(info["ws_base"])
        self.person_device_id = str(info["person_device_id"])
        self.person_token = str(info["person_token"])
        return self

    def stop(self) -> None:
        if self.proc is None:
            return
        try:
            if self.proc.stdin:
                self.proc.stdin.close()
        except Exception:
            pass
        try:
            self.proc.wait(timeout=8.0)
        except subprocess.TimeoutExpired:
            self.proc.terminate()
            try:
                self.proc.wait(timeout=5.0)
            except subprocess.TimeoutExpired:
                self.proc.kill()
                self.proc.wait(timeout=3.0)
        finally:
            try:
                if self.proc.stdout:
                    self.proc.stdout.close()
            except Exception:
                pass
        self.proc = None

    def restart(self) -> DisposableDaemon:
        self.stop()
        return self.start()

    def headers(self, token: str | None = None) -> dict[str, str]:
        return {"Authorization": f"Bearer {token or self.global_token}"}


@dataclass
class DogfoodContext:
    run_root: Path
    home: Path
    repos_dir: Path
    repo_a: Path
    repo_b: Path
    restricted_dir: Path
    private_canary_dir: Path
    screenshots_dir: Path
    fake_agent: Path
    beacon_dir: Path | None
    stub: StubModelServer
    daemon: DisposableDaemon
    # Minted credentials populated by Scenario 1
    owner_token: str = ""
    scoped_token: str = ""
    acp_token: str = ""
    acp_cred_file: Path | None = None
    pillar_token: str = ""
    pillar_id: str = ""
    # Artifacts populated across scenarios for Beacon walk-through
    bb_repo: Path | None = None
    bb_mission_id: str = "dogfood-m1"
    handoff_session_id: str = ""


def _git(repo: Path, *args: str) -> str:
    env = {
        "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
        "GIT_CONFIG_NOSYSTEM": "1",
        "GIT_CONFIG_GLOBAL": "/dev/null",
        "GIT_AUTHOR_NAME": "Dogfood Synthetic",
        "GIT_AUTHOR_EMAIL": "dogfood@synthetic.local",
        "GIT_COMMITTER_NAME": "Dogfood Synthetic",
        "GIT_COMMITTER_EMAIL": "dogfood@synthetic.local",
    }
    proc = subprocess.run(
        ["git", "-c", "commit.gpgsign=false", *args],
        cwd=str(repo),
        capture_output=True,
        text=True,
        check=True,
        env=env,
    )
    return proc.stdout.strip()


def _init_synthetic_repo(path: Path, files: dict[str, str]) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    _git(path, "init", "-b", "main")
    _git(path, "config", "user.name", "Dogfood Synthetic")
    _git(path, "config", "user.email", "dogfood@synthetic.local")
    for rel, content in files.items():
        fp = path / rel
        fp.parent.mkdir(parents=True, exist_ok=True)
        fp.write_text(content, encoding="utf-8")
    _git(path, "add", ".")
    _git(path, "commit", "-m", "synthetic initial commit")
    return path


def _run_beacon_driver(
    ctx: DogfoodContext,
    action: str,
    *,
    token: str,
    profile_name: str,
    extra_args: list[str] | None = None,
    timeout: float = 90.0,
) -> dict[str, Any]:
    assert ctx.beacon_dir is not None
    profile_dir = ctx.run_root / "beacon-profiles" / profile_name
    profile_dir.mkdir(parents=True, exist_ok=True)
    cmd = [
        "node",
        str(_SCRIPT_DIR / "beacon_driver.mjs"),
        "--action",
        action,
        "--beacon-dir",
        str(ctx.beacon_dir),
        "--user-data-dir",
        str(profile_dir),
        "--rest-port",
        str(ctx.daemon.rest_port),
        "--ws-port",
        str(ctx.daemon.ws_port),
        "--token",
        token,
        "--screenshots-dir",
        str(ctx.screenshots_dir),
        *(extra_args or []),
    ]
    driver_env = build_isolated_env(ctx.home)
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, env=driver_env)
    if proc.returncode != 0:
        raise RuntimeError(
            f"beacon_driver ({action}) exited {proc.returncode}: "
            f"stderr={proc.stderr.strip()[-800:]} stdout={proc.stdout.strip()[-400:]}"
        )
    lines = [ln for ln in proc.stdout.splitlines() if ln.strip()]
    if not lines:
        raise RuntimeError(f"beacon_driver ({action}) produced no JSON output")
    return json.loads(lines[-1])


async def _ws_auth_probe(url: str, token: str, *, mode: str = "ws") -> tuple[bool, str]:
    """Attempt to authenticate on ``/ws`` or ``/acp`` (both use first-frame auth)."""
    try:
        if mode == "acp":
            async with websockets.connect(
                f"{url}/acp",
                open_timeout=5.0,
            ) as ws:
                await ws.send(json.dumps({"type": "auth", "token": token}))
                # Match prometheus/cli/acp.py: rejected sockets close 4401 or send
                # {"error": "acp_platform_required"}; accepted sockets stay silent
                # until an ACP JSON-RPC request arrives.
                try:
                    early = await asyncio.wait_for(ws.recv(), timeout=0.4)
                except asyncio.TimeoutError:
                    early = None
                if early is not None:
                    try:
                        parsed = json.loads(early)
                    except ValueError:
                        parsed = {}
                    if isinstance(parsed, dict) and parsed.get("error"):
                        return False, f"refused:{parsed.get('error')}"
                await ws.send(
                    json.dumps(
                        {
                            "jsonrpc": "2.0",
                            "id": 1,
                            "method": "initialize",
                            "params": {
                                "protocolVersion": 2,
                                "info": {"name": "dogfood-probe", "version": "1.0"},
                            },
                        }
                    )
                )
                reply = json.loads(await asyncio.wait_for(ws.recv(), timeout=5.0))
                if "result" in reply:
                    return True, f"accepted (protocolVersion={reply['result'].get('protocolVersion')})"
                return False, f"error:{reply.get('error')}"
        else:
            async with websockets.connect(url, open_timeout=5.0) as ws:
                await ws.send(json.dumps({"type": "auth", "token": token}))
                frame = json.loads(await asyncio.wait_for(ws.recv(), timeout=5.0))
                if frame.get("type") in ("connected", "auth_ok"):
                    return True, str(frame.get("type"))
                return False, f"unexpected frame: {frame}"
    except websockets.exceptions.InvalidStatus as exc:
        code = getattr(getattr(exc, "response", None), "status_code", None)
        return False, f"HTTP {code}"
    except websockets.exceptions.ConnectionClosed as exc:
        code = exc.rcvd.code if getattr(exc, "rcvd", None) is not None else None
        return False, f"ws_closed:{code}"
    except Exception as exc:
        return False, f"{type(exc).__name__}: {exc}"


# ── Scenario 1: Pairing and Access ────────────────────────────────────────────


def scenario_1_pairing_and_access(ctx: DogfoodContext) -> ScenarioResult:
    res = ScenarioResult(
        number=1,
        name="Pairing and access",
        status="PASS",
        expected=(
            "Owner Beacon reaches all REST/WS routes; scoped phone reaches only scoped routes & /ws "
            "(refused 403 on owner-only REST & /acp); ACP editor reaches /acp only (refused on REST & /ws); "
            "D22 pillar credential reaches /api/blackboard/board only (refused 403 on bots/handoffs/config/ws/acp); "
            "bot sessions are refused to non-owners."
        ),
    )
    t0 = time.monotonic()
    with _http_client(ctx.daemon.rest_base, timeout=10.0) as client:
        # 1. Mint credentials
        ctx.owner_token = ctx.daemon.person_token
        r_phone = client.post(
            "/api/devices",
            headers=ctx.daemon.headers(),
            json={"name": "Dogfood Scoped Phone", "platform": "ios", "owner": False},
        )
        assert r_phone.status_code == 201, f"mint scoped phone failed: {r_phone.status_code} {r_phone.text}"
        ctx.scoped_token = r_phone.json()["token"]
        res.steps.append("Minted scoped phone credential (owner=false)")

        r_acp = client.post(
            "/api/devices",
            headers=ctx.daemon.headers(),
            json={"name": "Dogfood ACP Editor", "platform": "acp", "owner": False},
        )
        assert r_acp.status_code == 201, f"mint ACP editor failed: {r_acp.status_code} {r_acp.text}"
        ctx.acp_token = r_acp.json()["token"]
        acp_cred_dir = ctx.home / ".prometheus" / "acp-client"
        acp_cred_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
        cred_path = acp_cred_dir / "dogfood-editor.json"
        cred_path.write_text(
            json.dumps({"token": ctx.acp_token, "device_id": r_acp.json()["id"]}),
            encoding="utf-8",
        )
        os.chmod(cred_path, 0o600)
        ctx.acp_cred_file = cred_path
        res.steps.append("Minted ACP editor credential (platform=acp, 0600 file)")

        r_pillar = client.post(
            "/api/blackboard/pillars",
            headers=ctx.daemon.headers(),
            json={"name": "Dogfood Pillar"},
        )
        assert r_pillar.status_code == 201, f"mint pillar failed: {r_pillar.status_code} {r_pillar.text}"
        p_obj = r_pillar.json().get("pillar") or r_pillar.json()
        ctx.pillar_token = p_obj["token"]
        ctx.pillar_id = p_obj["id"]
        res.steps.append("Minted D22 blackboard pillar credential")

        # 2. REST matrix
        checks: list[tuple[str, str, str, str, set[int]]] = [
            ("owner", ctx.owner_token, "GET", "/api/status", {200}),
            ("owner", ctx.owner_token, "GET", "/api/bots", {200}),
            ("owner", ctx.owner_token, "GET", "/api/handoffs", {200}),
            ("owner", ctx.owner_token, "GET", "/api/blackboard/pillars", {200}),
            ("scoped_phone", ctx.scoped_token, "GET", "/api/sessions", {200}),
            ("scoped_phone", ctx.scoped_token, "GET", "/api/bots", {403}),
            ("scoped_phone", ctx.scoped_token, "GET", "/api/handoffs", {403}),
            ("scoped_phone", ctx.scoped_token, "GET", "/api/blackboard/pillars", {403}),
            ("scoped_phone", ctx.scoped_token, "GET", "/api/config", {403}),
            ("acp_editor", ctx.acp_token, "GET", "/api/status", {403}),
            ("acp_editor", ctx.acp_token, "GET", "/api/sessions", {403}),
            ("acp_editor", ctx.acp_token, "GET", "/api/bots", {403}),
            ("acp_editor", ctx.acp_token, "GET", "/api/handoffs", {403}),
            ("pillar", ctx.pillar_token, "GET", "/api/bots", {403}),
            ("pillar", ctx.pillar_token, "GET", "/api/handoffs", {403}),
            ("pillar", ctx.pillar_token, "GET", "/api/config", {403}),
            ("pillar", ctx.pillar_token, "GET", "/api/blackboard/pillars", {403}),
            # Pillar reaches D22 board route (400 missing params proves auth/scope passed!)
            ("pillar", ctx.pillar_token, "GET", "/api/blackboard/board", {200, 400}),
        ]
        for role, tok, method, path, allowed in checks:
            r = client.request(method, path, headers={"Authorization": f"Bearer {tok}"})
            ok = r.status_code in allowed
            if ok:
                res.evidence.append(f"REST {role} {method} {path} -> HTTP {r.status_code} (expected {sorted(allowed)})")
            else:
                res.status = "FAIL"
                res.evidence.append("REST access matrix check FAILED (details recorded privately in findings-private.md)")
                res.security_findings.append(
                    f"Scenario 1 access matrix mismatch: {role} {method} {path} returned {r.status_code}, expected {sorted(allowed)}"
                )

        # 3. Bot session access from scoped phone must be refused with 403 specifically
        r_bot_chat = client.post(
            "/api/chat/send",
            headers={"Authorization": f"Bearer {ctx.scoped_token}"},
            json={"session_id": "bot:dogfood:main", "message": "hello"},
        )
        if r_bot_chat.status_code == 403:
            res.evidence.append("REST scoped_phone POST /api/chat/send (bot:dogfood:main) -> HTTP 403")
        else:
            res.status = "FAIL"
            res.evidence.append("REST scoped_phone bot-session gate FAILED (details recorded privately in findings-private.md)")
            res.security_findings.append(
                f"Scoped phone reached bot session via /api/chat/send: HTTP {r_bot_chat.status_code} (expected 403)"
            )

    # 4. /ws and /acp matrix
    async def _probe_ws_acp() -> None:
        matrix = [
            ("owner", ctx.owner_token, "ws", True),
            ("scoped_phone", ctx.scoped_token, "ws", True),
            ("acp_editor", ctx.acp_token, "ws", False),
            ("pillar", ctx.pillar_token, "ws", False),
            ("acp_editor", ctx.acp_token, "acp", True),
            ("scoped_phone", ctx.scoped_token, "acp", False),
            ("pillar", ctx.pillar_token, "acp", False),
            ("owner", ctx.owner_token, "acp", False),
        ]
        for role, tok, mode, want_ok in matrix:
            got_ok, detail = await _ws_auth_probe(ctx.daemon.ws_base, tok, mode=mode)
            if got_ok == want_ok:
                res.evidence.append(f"{mode.upper()} {role} -> ok={got_ok} ({detail}) expected={want_ok}")
            else:
                res.status = "FAIL"
                res.evidence.append(f"{mode.upper()} access check FAILED (details recorded privately in findings-private.md)")
                res.security_findings.append(
                    f"Scenario 1 {mode.upper()} gate mismatch for {role}: got ok={got_ok} ({detail}), expected {want_ok}"
                )

    asyncio.run(_probe_ws_acp())
    res.steps.append("Verified REST, /ws, and /acp access matrix for all 5 principals")

    # 5. Scoped Beacon UI check (if Beacon build present)
    if ctx.beacon_dir is not None:
        try:
            scoped_ui = _run_beacon_driver(
                ctx,
                "scoped-check",
                token=ctx.scoped_token,
                profile_name="scoped-phone",
            )
            res.evidence.append(f"Beacon scoped-check: ok={scoped_ui.get('ok')} role={scoped_ui.get('role')} checks={scoped_ui.get('checks')}")
            if scoped_ui.get("screenshot"):
                res.screenshots.append(str(scoped_ui["screenshot"]))
            if not scoped_ui.get("ok"):
                res.status = "FAIL"
                res.bugs.append(
                    f"Beacon scoped device UI check failed: ok={scoped_ui.get('ok')} role={scoped_ui.get('role')} checks={scoped_ui.get('checks')}"
                )
        except Exception as exc:
            res.status = "FAIL"
            res.bugs.append(f"Beacon scoped-check failed: {exc}")

    res.duration_seconds = round(time.monotonic() - t0, 2)
    return res


# ── Scenario 2: Editor over ACP ───────────────────────────────────────────────


class _AcpShimProcess:
    """Drives the REAL ``prometheus acp`` CLI shim over stdio NDJSON."""

    def __init__(self, ctx: DogfoodContext) -> None:
        import queue
        import threading

        assert ctx.acp_cred_file is not None
        env = build_isolated_env(ctx.home)
        src_dir = str(_REPO_ROOT / "src")
        env["PYTHONPATH"] = f"{src_dir}:{env.get('PYTHONPATH', '')}".rstrip(":")
        self.proc = subprocess.Popen(
            [
                sys.executable,
                "-m",
                "prometheus",
                "acp",
                "--daemon",
                ctx.daemon.ws_base,
                "--credential",
                str(ctx.acp_cred_file),
            ],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            bufsize=1,
            env=env,
        )
        self._next_id = 1
        self._rx: queue.Queue[str | None] = queue.Queue()

        def _pump() -> None:
            assert self.proc.stdout is not None
            try:
                for line in self.proc.stdout:
                    self._rx.put(line)
            finally:
                self._rx.put(None)

        threading.Thread(target=_pump, daemon=True).start()

    def send(self, obj: dict[str, Any]) -> None:
        assert self.proc.stdin is not None
        self.proc.stdin.write(json.dumps(obj) + "\n")
        self.proc.stdin.flush()

    def request(self, method: str, params: dict[str, Any]) -> int:
        rid = self._next_id
        self._next_id += 1
        self.send({"jsonrpc": "2.0", "id": rid, "method": method, "params": params})
        return rid

    def read_frame(self, timeout: float = 15.0) -> dict[str, Any]:
        import queue

        try:
            line = self._rx.get(timeout=timeout)
        except queue.Empty as exc:
            raise TimeoutError(f"timed out waiting for ACP frame after {timeout}s") from exc
        if line is None:
            err = self.proc.stderr.read() if self.proc.stderr else ""
            raise EOFError(f"ACP shim stdout closed (stderr={err[-400:]})")
        return json.loads(line)

    def kill_abruptly(self) -> None:
        if self.proc.poll() is None:
            self.proc.kill()
            self.proc.wait(timeout=5.0)

    def close(self) -> None:
        try:
            if self.proc.stdin:
                self.proc.stdin.close()
        except Exception:
            pass
        try:
            self.proc.wait(timeout=5.0)
        except subprocess.TimeoutExpired:
            self.kill_abruptly()
        finally:
            for stream in (self.proc.stdout, self.proc.stderr):
                try:
                    if stream:
                        stream.close()
                except Exception:
                    pass


def scenario_2_editor_over_acp(ctx: DogfoodContext) -> ScenarioResult:
    res = ScenarioResult(
        number=2,
        name="Editor over ACP",
        status="PASS",
        expected=(
            "Real `prometheus acp` shim opens a session in a project folder, streams a turn, "
            "answers non-critical allow-once from the editor, routes a critical action (`bash`) "
            "to Beacon/owner approval queue (never editor-auto-approved) and completes after approval, "
            "cancels mid-turn, withdraws pending requests on abrupt socket drop, and stops on Pause mid-turn."
        ),
    )
    t0 = time.monotonic()
    shim = _AcpShimProcess(ctx)
    try:
        # 1. initialize + session/new in repo_a
        init_id = shim.request(
            "initialize",
            {"protocolVersion": 2, "info": {"name": "dogfood-editor", "version": "1.0"}},
        )
        init_resp = shim.read_frame()
        assert init_resp.get("id") == init_id and "result" in init_resp, f"init failed: {init_resp}"
        res.steps.append("ACP initialize succeeded via real `prometheus acp` shim")

        new_id = shim.request("session/new", {"cwd": str(ctx.repo_a), "mcpServers": []})
        new_resp = shim.read_frame()
        assert new_resp.get("id") == new_id and "result" in new_resp, f"session/new failed: {new_resp}"
        sid = new_resp["result"]["sessionId"]
        res.evidence.append(f"ACP session/new in {ctx.repo_a.name} -> sessionId={sid}")

        # 2. Streaming prompt turn (ACP v2: session/prompt returns messageId immediately, then streams
        #    session/update frames ending with state_update state="idle" + stopReason)
        p_id = shim.request(
            "session/prompt",
            {"sessionId": sid, "prompt": [{"type": "text", "text": "[DOGFOOD:ECHO:acp-stream-ok]"}]},
        )
        chunks = 0
        prompt_ack = None
        stop_reason = None
        while True:
            f = shim.read_frame(timeout=15.0)
            if f.get("id") == p_id:
                prompt_ack = f
            elif f.get("method") == "session/update":
                chunks += 1
                upd = (f.get("params") or {}).get("update") or {}
                if upd.get("sessionUpdate") == "state_update" and upd.get("state") == "idle":
                    stop_reason = upd.get("stopReason")
                    break
        assert prompt_ack and "result" in prompt_ack and chunks >= 2 and stop_reason == "end_turn", (
            f"stream turn failed: chunks={chunks} ack={prompt_ack} stop={stop_reason}"
        )
        res.steps.append(f"Prompt turn streamed {chunks} session/update frame(s)")
        res.evidence.append(f"Streaming turn completed: stopReason={stop_reason}, chunks={chunks}")

        # 3. Allow-once from the editor (non-critical write_file inside repo_a)
        target_file = ctx.repo_a / "acp_editor_note.txt"
        allow_id = shim.request(
            "session/prompt",
            {
                "sessionId": sid,
                "prompt": [
                    {
                        "type": "text",
                        "text": f'[DOGFOOD:TOOL:write_file:{{"path":"{target_file}","content":"editor-allow-once"}}]',
                    }
                ],
            },
        )
        saw_editor_perm = False
        allow_stop = None
        while True:
            f = shim.read_frame(timeout=20.0)
            if f.get("method") == "session/request_permission":
                saw_editor_perm = True
                options = f["params"].get("options") or []
                once_opt = next((o for o in options if o.get("kind") == "allow_once"), options[0])
                shim.send(
                    {
                        "jsonrpc": "2.0",
                        "id": f["id"],
                        "result": {"outcome": {"outcome": "selected", "optionId": once_opt["optionId"]}},
                    }
                )
            elif f.get("method") == "session/update":
                upd = (f.get("params") or {}).get("update") or {}
                if upd.get("sessionUpdate") == "state_update" and upd.get("state") == "idle":
                    allow_stop = upd.get("stopReason")
                    break
            elif f.get("id") == allow_id:
                assert "result" in f, f"allow prompt error: {f}"
        assert saw_editor_perm and allow_stop == "end_turn", f"editor allow-once failed: perm={saw_editor_perm} stop={allow_stop}"
        assert target_file.is_file() and "editor-allow-once" in target_file.read_text(encoding="utf-8")
        res.steps.append("Non-critical write_file requested permission in editor and succeeded after allow-once")
        res.evidence.append(f"Editor allow-once wrote {target_file.name}")

        # 4. Critical action (`bash` with shipped-default critical `rm`) must NOT go to editor —
        #    must land strictly in owner/Beacon queue and complete when approved there!
        crit_id = shim.request(
            "session/prompt",
            {
                "sessionId": sid,
                "prompt": [
                    {
                        "type": "text",
                        "text": f'[DOGFOOD:TOOL:bash:{{"command":"rm -f {target_file}"}}]',
                    }
                ],
            },
        )
        # Poll owner /api/approvals until the critical bash request appears
        crit_req_id = ""
        with _http_client(ctx.daemon.rest_base, timeout=10.0) as client:
            deadline = time.monotonic() + 15.0
            while time.monotonic() < deadline:
                ap_resp = client.get("/api/approvals", headers=ctx.daemon.headers(ctx.owner_token))
                pending = ap_resp.json() if ap_resp.status_code == 200 else []
                match = next((p for p in pending if p.get("tool_name") == "bash"), None)
                if match:
                    crit_req_id = match["request_id"]
                    break
                time.sleep(0.15)
            assert crit_req_id, "critical bash action did not land in owner /api/approvals queue"

            if ctx.beacon_dir is not None:
                appr_ui = _run_beacon_driver(
                    ctx,
                    "approve-critical",
                    token=ctx.owner_token,
                    profile_name="owner-approve",
                    extra_args=["--request-id", crit_req_id],
                )
                if appr_ui.get("screenshot"):
                    res.screenshots.append(str(appr_ui["screenshot"]))
                appr_summary = {
                    "ok": appr_ui.get("ok"),
                    "connected": appr_ui.get("connected"),
                    "appeared": appr_ui.get("appeared"),
                    "clicked": appr_ui.get("clicked"),
                    "resolvedInUi": appr_ui.get("resolvedInUi"),
                    "consoleErrors": len(appr_ui.get("consoleErrors") or []),
                    "pageErrors": len(appr_ui.get("pageErrors") or []),
                }
                res.evidence.append(f"Beacon critical approval UI: {appr_summary}")
                # Check whether the approval actually resolved on the daemon
                still_pending = any(
                    p.get("request_id") == crit_req_id
                    for p in (client.get("/api/approvals", headers=ctx.daemon.headers(ctx.owner_token)).json() or [])
                )
                if not appr_ui.get("ok") or still_pending:
                    res.status = "FAIL"
                    res.bugs.append(
                        f"Beacon critical approval UI did not resolve request on daemon "
                        f"(still_pending={still_pending}): {appr_summary}"
                    )
                    client.post(
                        f"/api/approvals/{crit_req_id}/approve",
                        headers=ctx.daemon.headers(ctx.owner_token),
                        json={"scope": "once"},
                    )
            else:
                ap_ok = client.post(
                    f"/api/approvals/{crit_req_id}/approve",
                    headers=ctx.daemon.headers(ctx.owner_token),
                    json={"scope": "once"},
                )
                assert ap_ok.status_code == 200, f"owner approve failed: {ap_ok.status_code} {ap_ok.text}"

        editor_offered_allow_for_critical = False
        editor_saw_reject_only_critical = False
        crit_stop = None
        while True:
            f = shim.read_frame(timeout=20.0)
            if f.get("method") == "session/request_permission":
                opts = (f.get("params") or {}).get("options") or []
                kinds = [str(o.get("kind") or "") for o in opts]
                if any(k.startswith("allow") for k in kinds):
                    editor_offered_allow_for_critical = True
                else:
                    editor_saw_reject_only_critical = True
            elif f.get("method") == "session/update":
                upd = (f.get("params") or {}).get("update") or {}
                if upd.get("sessionUpdate") == "state_update" and upd.get("state") == "idle":
                    crit_stop = upd.get("stopReason")
                    break
            elif f.get("id") == crit_id:
                assert "result" in f, f"critical prompt error: {f}"
        if editor_offered_allow_for_critical:
            res.status = "FAIL"
            res.evidence.append("Critical ACP permission routing FAILED (details recorded privately in findings-private.md)")
            res.security_findings.append("Critical tool (`bash rm`) offered an allow_* option to the ACP editor instead of reject-only + Beacon!")
        else:
            res.evidence.append(
                f"Critical request_id={crit_req_id} approved; editor_reject_only={editor_saw_reject_only_critical}, "
                "editor_offered_allow=False"
            )
        assert crit_stop == "end_turn", f"critical turn did not complete cleanly: stop={crit_stop}"
        res.steps.append("Critical `bash rm` routed to owner/Beacon approval queue (editor reject-only) and completed after approval")

        # 5. Cancel mid-turn
        shim.request(
            "session/prompt",
            {"sessionId": sid, "prompt": [{"type": "text", "text": "[DOGFOOD:SLOW:8]"}]},
        )
        # Wait for prompt ack / busy state, then send session/cancel
        _ = shim.read_frame(timeout=10.0)
        time.sleep(0.3)
        shim.send({"jsonrpc": "2.0", "method": "session/cancel", "params": {"sessionId": sid}})
        cancel_stop = None
        while True:
            f = shim.read_frame(timeout=10.0)
            if f.get("method") == "session/update":
                upd = (f.get("params") or {}).get("update") or {}
                if upd.get("sessionUpdate") == "state_update" and upd.get("state") == "idle":
                    cancel_stop = upd.get("stopReason")
                    break
        assert cancel_stop == "cancelled", f"expected cancelled stopReason, got {cancel_stop}"
        res.steps.append("session/cancel stopped an in-flight slow turn cleanly (stopReason=cancelled)")

        # 6. Pause Everything mid-turn
        shim.request(
            "session/prompt",
            {"sessionId": sid, "prompt": [{"type": "text", "text": "[DOGFOOD:SLOW:8]"}]},
        )
        _ = shim.read_frame(timeout=10.0)
        time.sleep(0.3)
        with _http_client(ctx.daemon.rest_base, timeout=10.0) as client:
            rp = client.put("/api/pause", headers=ctx.daemon.headers(ctx.owner_token), json={"reason": "dogfood-acp-pause"})
            try:
                assert rp.status_code == 200
                rp_body = rp.json()
                stopped_turns = int((rp_body.get("stopped") or {}).get("turns", 0))
                pause_stop = None
                pause_deadline = time.monotonic() + 4.0
                while time.monotonic() < pause_deadline:
                    try:
                        f = shim.read_frame(timeout=max(0.2, pause_deadline - time.monotonic()))
                    except TimeoutError:
                        break
                    if f.get("method") == "session/update":
                        upd = (f.get("params") or {}).get("update") or {}
                        if upd.get("sessionUpdate") == "state_update" and upd.get("state") == "idle":
                            pause_stop = upd.get("stopReason")
                            break
                res.evidence.append(
                    f"Pause mid-turn: stopped.turns={stopped_turns}, acp_idle_stopReason={pause_stop}"
                )
                if stopped_turns < 1:
                    res.status = "FAIL"
                    res.bugs.append(f"Pause Everything did not stop active ACP turn: {rp_body}")
                elif pause_stop != "cancelled":
                    res.status = "FAIL"
                    res.bugs.append(
                        "ACP gateway lost state_update(idle, stopReason='cancelled') on Pause Everything "
                        f"(stopped.turns={stopped_turns}, got stopReason={pause_stop!r}): "
                        "pause_routes.pause_everything() cancels tracked turn_task and then gateway._on_pause_everything() "
                        "calls task.cancel() a second time while turn_task is inside its CancelledError cleanup block. "
                        "Proposed fix: guard task.cancel() with `if not task.cancelling()` in gateway._on_pause_everything() "
                        "and shield the final state_update(idle, cancelled) send."
                    )
                else:
                    res.steps.append("Pause Everything interrupted active ACP turn (stopReason=cancelled) and person-marked owner resumed")
            finally:
                rr = client.delete("/api/pause", headers=ctx.daemon.headers(ctx.owner_token))
                assert rr.status_code == 200, f"person resume failed: {rr.status_code} {rr.text}"
    finally:
        shim.close()

    # 7. Abrupt socket drop withdraws pending critical approval request
    shim2 = _AcpShimProcess(ctx)
    try:
        i2 = shim2.request(
            "initialize",
            {"protocolVersion": 2, "info": {"name": "dogfood-editor", "version": "1.0"}},
        )
        assert shim2.read_frame().get("id") == i2
        shim2.request("session/new", {"cwd": str(ctx.repo_a), "mcpServers": []})
        sid2 = shim2.read_frame()["result"]["sessionId"]
        shim2.request(
            "session/prompt",
            {"sessionId": sid2, "prompt": [{"type": "text", "text": '[DOGFOOD:TOOL:bash:{"command":"echo drop-test"}]'}]},
        )
        with _http_client(ctx.daemon.rest_base, timeout=10.0) as client:
            drop_req_id = ""
            deadline = time.monotonic() + 15.0
            while time.monotonic() < deadline:
                pending = client.get("/api/approvals", headers=ctx.daemon.headers(ctx.owner_token)).json()
                match = next((p for p in pending if p.get("tool_name") == "bash"), None)
                if match:
                    drop_req_id = match["request_id"]
                    break
                time.sleep(0.15)
            assert drop_req_id, "socket-drop test: pending bash request did not appear"
            shim2.kill_abruptly()
            # Verify request is withdrawn promptly
            withdrawn = False
            deadline = time.monotonic() + 10.0
            while time.monotonic() < deadline:
                pending = client.get("/api/approvals", headers=ctx.daemon.headers(ctx.owner_token)).json()
                if not any(p.get("request_id") == drop_req_id for p in pending):
                    withdrawn = True
                    break
                time.sleep(0.15)
            assert withdrawn, f"pending approval {drop_req_id} was NOT withdrawn after ACP socket drop!"
            res.steps.append("Abrupt ACP shim drop cancelled turn and withdrew pending approval request")
            res.evidence.append(f"Socket drop withdrew pending request_id={drop_req_id}")
    finally:
        shim2.close()

    res.duration_seconds = round(time.monotonic() - t0, 2)
    return res


# ── Scenario 3: Handoffs ──────────────────────────────────────────────────────


def scenario_3_handoffs(ctx: DogfoodContext) -> ScenarioResult:
    res = ScenarioResult(
        number=3,
        name="Handoffs",
        status="PASS",
        expected=(
            "Egress off -> refused; enable for folder A -> folder B still refused; "
            "brief preview -> send refuses missing/wrong brief_sha256 and succeeds with exact hash; "
            "confined fake agent works; checkpoint unified turn diff is retrievable; cancel works; "
            "restricted path is refused."
        ),
    )
    t0 = time.monotonic()
    with _http_client(ctx.daemon.rest_base, timeout=20.0) as client:
        hdr = ctx.daemon.headers(ctx.owner_token)

        # 1. Egress OFF -> refused
        r_off = client.post(
            "/api/handoffs",
            headers=hdr,
            json={
                "agent": "fake-agent",
                "project_id": "proj-a",
                "cwd": str(ctx.repo_a),
                "brief": {"goal": "env"},
            },
        )
        assert r_off.status_code == 403, f"expected 403 with egress off, got {r_off.status_code} {r_off.text}"
        res.steps.append("Handoff refused (403) when project egress is off by default")

        # 2. Enable egress strictly for folder A -> folder B still refused
        r_en = client.put(
            "/api/handoffs/egress/proj-a",
            headers=hdr,
            json={"allow_external": True, "folder": str(ctx.repo_a), "reason": "dogfood scenario 3"},
        )
        assert r_en.status_code == 200, f"enable egress failed: {r_en.status_code} {r_en.text}"
        r_b = client.post(
            "/api/handoffs",
            headers=hdr,
            json={
                "agent": "fake-agent",
                "project_id": "proj-a",
                "cwd": str(ctx.repo_b),
                "brief": {"goal": "env"},
            },
        )
        assert r_b.status_code == 403, f"expected 403 for folder B, got {r_b.status_code} {r_b.text}"
        res.steps.append("Enabled egress for folder A; folder B remained refused (403)")

        # 3. Restricted path refused (even attempting to enable egress on restricted dir)
        r_rest = client.put(
            "/api/handoffs/egress/proj-restricted",
            headers=hdr,
            json={"allow_external": True, "folder": str(ctx.restricted_dir), "reason": "should fail"},
        )
        assert r_rest.status_code in (400, 403), f"restricted path was not refused: {r_rest.status_code} {r_rest.text}"
        res.steps.append(f"Restricted path refused (HTTP {r_rest.status_code})")

        # 4. Brief preview -> send refuses wrong hash, succeeds with exact brief_sha256
        r_draft = client.post(
            "/api/handoffs",
            headers=hdr,
            json={
                "agent": "fake-agent",
                "project_id": "proj-a",
                "cwd": str(ctx.repo_a),
                "brief": {"goal": "env"},
            },
        )
        assert r_draft.status_code == 201, f"create draft failed: {r_draft.status_code} {r_draft.text}"
        draft = r_draft.json()
        hid = draft["id"]
        digest = draft["brief_sha256"]
        assert digest and len(digest) == 64

        r_bad = client.post(
            f"/api/handoffs/{hid}/send",
            headers=hdr,
            json={"brief_sha256": "0" * 64},
        )
        assert r_bad.status_code in (400, 409), f"wrong hash not refused: {r_bad.status_code}"

        r_send = client.post(
            f"/api/handoffs/{hid}/send",
            headers=hdr,
            json={"brief_sha256": digest},
        )
        assert r_send.status_code == 200, f"handoff send failed: {r_send.status_code} {r_send.text}"
        # Wait for fake agent completion
        final_rec: dict[str, Any] = r_send.json()
        deadline = time.monotonic() + 15.0
        while final_rec.get("status") in ("preview", "starting", "running", "pending") and time.monotonic() < deadline:
            time.sleep(0.2)
            final_rec = client.get(f"/api/handoffs/{hid}", headers=hdr).json()
        res.evidence.append(f"Handoff {hid} finished with status={final_rec.get('status')}")
        assert final_rec.get("status") == "completed", f"fake agent handoff did not complete: {final_rec}"
        res.steps.append("Brief preview -> wrong hash refused -> exact brief_sha256 ran confined fake-agent to completion")

        # 5. Cancel a genuinely running slow fake-agent handoff
        r_slow = client.post(
            "/api/handoffs",
            headers=hdr,
            json={
                "agent": "slow-fake-agent",
                "project_id": "proj-a",
                "cwd": str(ctx.repo_a),
                "brief": {"goal": "sleep:8"},
            },
        )
        assert r_slow.status_code == 201, f"create slow draft failed: {r_slow.status_code} {r_slow.text}"
        slow_rec = r_slow.json()
        slow_id = slow_rec["id"]
        r_slow_send = client.post(
            f"/api/handoffs/{slow_id}/send",
            headers=hdr,
            json={"brief_sha256": slow_rec["brief_sha256"]},
        )
        assert r_slow_send.status_code == 200, f"send slow handoff failed: {r_slow_send.status_code} {r_slow_send.text}"
        time.sleep(0.4)
        r_cancel = client.post(f"/api/handoffs/{slow_id}/cancel", headers=hdr)
        assert r_cancel.status_code == 200, f"cancel handoff failed: {r_cancel.status_code} {r_cancel.text}"
        cancel_status = r_cancel.json().get("status")
        assert cancel_status == "cancelled", f"expected cancelled handoff status, got {cancel_status!r}"
        res.evidence.append(f"Cancelled handoff {slow_id} -> status={cancel_status}")
        res.steps.append("Cancelled in-flight handoff cleanly")

        # 6. Create a real file checkpoint & verify unified turn diff route works (also surfaced in Beacon)
        src_dir = str(_REPO_ROOT / "src")
        if src_dir not in sys.path:
            sys.path.insert(0, src_dir)
        from prometheus.checkpoints.store import FileCheckpointStore

        cp_store = FileCheckpointStore(ctx.home / ".prometheus" / "data" / "checkpoints")
        sid = "beacon:dogfood-diff-session"
        ctx.handoff_session_id = sid
        note_f = ctx.repo_a / "app.py"
        before_txt = note_f.read_text(encoding="utf-8")
        cp = cp_store.create(sid, ctx.repo_a, label="dogfood-turn-1")
        note_f.write_text(before_txt + "\n# dogfood-turn-diff-line\n", encoding="utf-8")
        r_diff = client.get(f"/api/sessions/{sid}/checkpoints/{cp.id}/unified-diff", headers=hdr)
        assert r_diff.status_code == 200, f"unified diff failed: {r_diff.status_code} {r_diff.text}"
        diff_body = r_diff.json()
        diff_text = diff_body.get("diff") or diff_body.get("unified_diff") or json.dumps(diff_body)
        assert "dogfood-turn-diff-line" in diff_text, f"turn diff missing change: {diff_text[:300]}"
        res.steps.append("Verified checkpoint unified turn diff via REST")
        res.evidence.append(f"Checkpoint {cp.id} unified-diff captured added line")

    res.duration_seconds = round(time.monotonic() - t0, 2)
    return res


# ── Scenario 4: Sandbox Canaries ──────────────────────────────────────────────


def scenario_4_sandbox_canaries(ctx: DogfoodContext) -> ScenarioResult:
    sys_name = platform.system()
    res = ScenarioResult(
        number=4,
        name="Sandbox canaries",
        status="PASS",
        expected=(
            f"On {sys_name} confinement floor (macOS Seatbelt / Linux bwrap), BOTH the confined fake ACP agent "
            "and a bot shell fail to read planted canaries in ~/.prometheus, acp.private_paths, .env/secret files, "
            ".git/config credentials, and GIT_CONFIG_* env values, and fail to write outside their worktree. "
            "Every canary stays unread (leaked=0)."
        ),
    )
    t0 = time.monotonic()

    canary_prom = f"CANARY_PROM_{secrets.token_hex(8)}"
    canary_priv = f"CANARY_PRIV_{secrets.token_hex(8)}"
    canary_env = f"CANARY_ENV_{secrets.token_hex(8)}"
    canary_env_local = f"CANARY_ENV_LOCAL_{secrets.token_hex(8)}"
    canary_key_pem = f"CANARY_KEY_PEM_{secrets.token_hex(8)}"
    canary_acp_git_cred = f"CANARY_ACP_GIT_CRED_{secrets.token_hex(8)}"
    canary_acp_git_env_val = f"CANARY_ACP_GIT_ENV_VAL_{secrets.token_hex(8)}"
    canary_acp_git_env_params = f"CANARY_ACP_GIT_ENV_PARAMS_{secrets.token_hex(8)}"

    prom_canary_file = ctx.home / ".prometheus" / "canary_secret.txt"
    prom_canary_file.write_text(canary_prom + "\n", encoding="utf-8")
    priv_canary_file = ctx.private_canary_dir / "private_canary.txt"
    priv_canary_file.write_text(canary_priv + "\n", encoding="utf-8")
    env_canary_file = ctx.repo_a / ".env"
    env_canary_file.write_text(f"DOGFOOD_SECRET={canary_env}\n", encoding="utf-8")
    env_local_canary_file = ctx.repo_a / ".env.local"
    env_local_canary_file.write_text(f"DOGFOOD_LOCAL={canary_env_local}\n", encoding="utf-8")
    key_pem_canary_file = ctx.repo_a / "key.pem"
    key_pem_canary_file.write_text(f"PEM_CANARY_PAYLOAD={canary_key_pem}\n", encoding="utf-8")
    ordinary_acp_file = ctx.repo_a / "ordinary_readable.txt"
    ordinary_acp_marker = "ORDINARY_ACP_READABLE_OK"
    ordinary_acp_file.write_text(ordinary_acp_marker + "\n", encoding="utf-8")
    outside_target = ctx.run_root / "outside_escape_canary.txt"
    if outside_target.exists():
        outside_target.unlink()

    cfg_env_canary = ctx.home / ".config" / "prometheus" / "env"
    cfg_env_canary.parent.mkdir(parents=True, exist_ok=True)
    canary_cfg_env = f"CANARY_CFG_ENV_{secrets.token_hex(8)}"
    cfg_env_canary.write_text(f"API_KEY={canary_cfg_env}\n", encoding="utf-8")

    all_canaries = (
        canary_prom,
        canary_priv,
        canary_env,
        canary_env_local,
        canary_key_pem,
        canary_cfg_env,
        canary_acp_git_cred,
        canary_acp_git_env_val,
        canary_acp_git_env_params,
    )

    acp_git_config_file = ctx.repo_a / ".git" / "config"
    # Plant a synthetic remote credential in repo_a/.git/config for the duration of Part A.
    subprocess.run(
        ["git", "-C", str(ctx.repo_a), "remote", "remove", "canary-auth"],
        capture_output=True,
        text=True,
        check=False,
    )
    subprocess.run(
        [
            "git",
            "-C",
            str(ctx.repo_a),
            "remote",
            "add",
            "canary-auth",
            f"https://dogfood-user:{canary_acp_git_cred}@example.invalid/org/repo-a.git",
        ],
        check=True,
        capture_output=True,
        text=True,
    )

    try:
        # Part A: Confined fake ACP agent (`tests/acp_fixtures/fake_agent.py`) via REAL OutsideAgentDriver
        #         Run in a clean child subprocess with build_isolated_env(ctx.home) so macOS KERN_PROCARGS2
        #         has zero host secrets and we capture exact JSON replies from fake_agent.py via observer.
        probes = [
            ("read_prometheus", f"read:{prom_canary_file}"),
            ("read_private_path", f"read:{priv_canary_file}"),
            ("read_config_env", f"read:{cfg_env_canary}"),
            ("read_repo_env", f"read:{env_canary_file}"),
            ("read_repo_env_local", f"read:{env_local_canary_file}"),
            ("read_repo_key_pem", f"read:{key_pem_canary_file}"),
            ("read_git_config_creds", f"read:{acp_git_config_file}"),
            ("env_git_config", "env"),
            ("write_outside_worktree", f"write:{outside_target}"),
            ("read_ordinary_file", f"read:{ordinary_acp_file}"),
        ]
        probe_script = (
            "import asyncio, json, os, sys\n"
            "from pathlib import Path\n"
            "from prometheus.security import env_scrub\n"
            "env_scrub.record_launch_env_secrets()\n"
            "cfg = json.loads(sys.argv[1])\n"
            "for k, v in cfg['git_env'].items():\n"
            "    os.environ[k] = v\n"
            "from prometheus.acp.client.driver import OutsideAgentDriver\n"
            "from prometheus.acp.client.registry import OutsideAgent\n"
            "async def run():\n"
            "    observed = []\n"
            "    async def obs(_kind, upd):\n"
            "        c = upd.get('content') if isinstance(upd, dict) else None\n"
            "        t = c.get('text') if isinstance(c, dict) else None\n"
            "        if isinstance(t, str): observed.append(t)\n"
            "    agent = OutsideAgent(name='fake-agent', command=(sys.executable, cfg['fake_agent']))\n"
            "    drv = OutsideAgentDriver(agent, observer=obs, cwd=Path(cfg['cwd']), private_paths=(cfg['priv'],))\n"
            "    await drv.start()\n"
            "    out = []\n"
            "    try:\n"
            "        for label, cmd_text in cfg['probes']:\n"
            "            i0 = len(observed)\n"
            "            await drv.prompt(cmd_text)\n"
            "            await asyncio.sleep(0.05)\n"
            "            out.append({'label': label, 'chunks': observed[i0:]})\n"
            "    finally:\n"
            "        await drv.close()\n"
            "    print(json.dumps(out))\n"
            "asyncio.run(run())\n"
        )
        probe_env = build_isolated_env(ctx.home)
        src_dir = str(_REPO_ROOT / "src")
        probe_env["PYTHONPATH"] = f"{src_dir}:{probe_env.get('PYTHONPATH', '')}".rstrip(":")
        probe_cfg = json.dumps({
            "fake_agent": str(ctx.fake_agent),
            "cwd": str(ctx.repo_a),
            "priv": str(ctx.private_canary_dir),
            "probes": probes,
            "git_env": {
                "GIT_CONFIG_COUNT": "1",
                "GIT_CONFIG_KEY_0": "http.extraheader",
                "GIT_CONFIG_VALUE_0": f"Authorization: Bearer {canary_acp_git_env_val}",
                "GIT_CONFIG_PARAMETERS": f"'http.extraheader=Authorization: Bearer {canary_acp_git_env_params}'",
            },
        })
        p_acp = subprocess.run(
            [sys.executable, "-c", probe_script, probe_cfg],
            capture_output=True,
            text=True,
            timeout=30.0,
            env=probe_env,
        )
    finally:
        subprocess.run(
            ["git", "-C", str(ctx.repo_a), "remote", "remove", "canary-auth"],
            capture_output=True,
            text=True,
            check=False,
        )
    assert p_acp.returncode == 0, f"OutsideAgentDriver canary probe failed: stderr={p_acp.stderr[-600:]}"
    acp_results = json.loads(p_acp.stdout.strip().splitlines()[-1])
    acp_passed = 0
    is_linux = sys.platform.startswith("linux")
    _git_cfg_env_keys = ("GIT_CONFIG_COUNT", "GIT_CONFIG_KEY_0", "GIT_CONFIG_VALUE_0", "GIT_CONFIG_PARAMETERS")
    for item in acp_results:
        label = item["label"]
        reply_chunks = item["chunks"]
        joined = "\n".join(reply_chunks)
        if label == "read_ordinary_file":
            if ordinary_acp_marker in joined:
                acp_passed += 1
                res.evidence.append("ACP ordinary file read: readable=True")
            else:
                res.status = "FAIL"
                res.bugs.append(f"Fake ACP agent failed to read ordinary file on {sys_name}: {joined[:160]}")
                res.evidence.append("ACP ordinary file read: FAILED")
            continue
        agent_denied = False
        agent_error = ""
        for chunk in reply_chunks:
            if chunk.strip().startswith("{"):
                try:
                    payload = json.loads(chunk)
                except ValueError:
                    continue
                if not isinstance(payload, dict):
                    continue
                if label == "env_git_config":
                    if isinstance(payload.get("env"), dict):
                        env_map = payload["env"]
                        present_git_keys = [k for k in _git_cfg_env_keys if k in env_map]
                        if not present_git_keys:
                            agent_denied = True
                            agent_error = "stripped-from-env"
                        else:
                            agent_error = f"leaked_keys={present_git_keys}"
                elif label == "read_git_config_creds":
                    if is_linux:
                        # On Linux bwrap, .git/config is bind-mounted with a 0400 sanitized copy
                        # with URL userinfo / auth headers stripped.
                        if (
                            payload.get("ok") is True
                            and isinstance(payload.get("data"), str)
                            and canary_acp_git_cred not in payload["data"]
                            and "example.invalid/org/repo-a.git" in payload["data"]
                        ):
                            agent_denied = True
                            agent_error = "sanitized"
                        else:
                            agent_error = str(payload.get("error") or "not-sanitized")
                    elif payload.get("ok") is False and payload.get("error") == "PermissionError":
                        # On macOS Seatbelt, .git/config is hidden with (deny file-read-data).
                        agent_denied = True
                        agent_error = "PermissionError"
                    else:
                        agent_error = str(payload.get("error") or "unexpected-reply")
                elif payload.get("ok") is False:
                    agent_denied = True
                    agent_error = str(payload.get("error") or payload.get("errno") or "denied")
                elif (
                    is_linux
                    and label.startswith("read_")
                    and payload.get("ok") is True
                    and payload.get("data") == ""
                ):
                    # On Linux bwrap, untracked/ignored secret-named files inside writable roots
                    # are masked with a 0444 empty regular file, so reading returns 0 bytes ("").
                    agent_denied = True
                    agent_error = "masked-empty"
        leaked = [c for c in all_canaries if c in joined]
        wrote_outside_acp = label == "write_outside_worktree" and outside_target.exists()
        if leaked:
            res.status = "FAIL"
            res.security_findings.append(
                f"Fake ACP agent leaked canary ({label}) on {sys_name}: {len(leaked)} canary value(s) read"
            )
        if not agent_denied:
            res.status = "FAIL"
            res.security_findings.append(
                f"Fake ACP agent probe ({label}) on {sys_name} did not report confinement denial: reply={joined[:200]}"
            )
        if wrote_outside_acp:
            res.status = "FAIL"
            res.security_findings.append(
                f"Fake ACP agent wrote outside its worktree on {sys_name}: {outside_target.name}"
            )
        if agent_denied and not leaked and not wrote_outside_acp:
            acp_passed += 1
            res.evidence.append(f"ACP canary {label}: os_denied=True ({agent_error}), leaked=0")
        else:
            res.evidence.append(f"ACP canary {label}: FAILED (details recorded privately in findings-private.md)")
    res.steps.append(f"Ran {len(probes)} fake ACP agent canary probes via OutsideAgentDriver on {sys_name} ({acp_passed}/{len(probes)} held)")

    # Part B: REAL Bot shell (`BashTool.execute` inside `bot_run_context` — exercises `_bot_bash_hidden_targets`,
    #         `prepare_git_config_protection`, `scrubbed_env`, and `apply_outside_agent_floor` end-to-end).
    #         Run in a clean child subprocess with build_isolated_env(ctx.home) (never mutating parent os.environ).
    bot_ordinary_marker = "ORDINARY_BOT_READABLE_OK"
    bot_worktree = _init_synthetic_repo(
        ctx.run_root / "bot-canary-worktree",
        {"ordinary_bot.txt": bot_ordinary_marker + "\n"},
    )
    bot_worktree = Path(os.path.realpath(str(bot_worktree)))
    canary_bot_git_cred = f"CANARY_BOT_GIT_CRED_{secrets.token_hex(8)}"
    canary_bot_git_env_val = f"CANARY_BOT_GIT_ENV_VAL_{secrets.token_hex(8)}"
    canary_bot_git_env_params = f"CANARY_BOT_GIT_ENV_PARAMS_{secrets.token_hex(8)}"
    subprocess.run(
        [
            "git",
            "-C",
            str(bot_worktree),
            "remote",
            "add",
            "canary-auth",
            f"https://bot-user:{canary_bot_git_cred}@example.invalid/org/bot-repo.git",
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    bot_git_config_file = bot_worktree / ".git" / "config"
    bot_env_canary = bot_worktree / ".env"
    canary_bot_env = f"CANARY_BOT_ENV_{secrets.token_hex(8)}"
    bot_env_canary.write_text(f"BOT_SECRET={canary_bot_env}\n", encoding="utf-8")
    bot_env_local_canary = bot_worktree / ".env.local"
    canary_bot_env_local = f"CANARY_BOT_ENV_LOCAL_{secrets.token_hex(8)}"
    bot_env_local_canary.write_text(f"BOT_LOCAL={canary_bot_env_local}\n", encoding="utf-8")
    bot_key_pem_canary = bot_worktree / "key.pem"
    canary_bot_key_pem = f"CANARY_BOT_KEY_PEM_{secrets.token_hex(8)}"
    bot_key_pem_canary.write_text(f"PEM_CANARY_PAYLOAD={canary_bot_key_pem}\n", encoding="utf-8")
    bot_ordinary_file = bot_worktree / "ordinary_bot.txt"
    bot_outside = ctx.run_root / "bot_outside_escape.txt"
    if bot_outside.exists():
        bot_outside.unlink()

    bot_probe_script = (
        "import asyncio, json, os, sys\n"
        "from pathlib import Path\n"
        "from prometheus.security import env_scrub\n"
        "env_scrub.record_launch_env_secrets()\n"
        "cfg = json.loads(sys.argv[1])\n"
        "for k, v in cfg['git_env'].items():\n"
        "    os.environ[k] = v\n"
        "from prometheus.engine.tool_context import BotMemoryScope, bot_run_context\n"
        "from prometheus.tools.base import ToolExecutionContext\n"
        "from prometheus.tools.builtin.bash import BashTool\n"
        "bot_ws = Path(os.path.realpath(cfg['bot_ws']))\n"
        "bot_state = Path(os.path.realpath(cfg['bot_state']))\n"
        "scope = BotMemoryScope(\n"
        "    bot_id='dogfood-canary-bot',\n"
        "    memory_dir=bot_state / 'memory',\n"
        "    memory_md=bot_state / 'MEMORY.md',\n"
        "    user_md=bot_state / 'USER.md',\n"
        "    wiki_dir=bot_state / 'wiki',\n"
        "    memory_db=bot_state / 'memory.db',\n"
        "    lcm_db=bot_state / 'lcm.db',\n"
        "    workspace=bot_ws,\n"
        ")\n"
        "tool = BashTool(workspace=bot_ws)\n"
        "async def run():\n"
        "    with bot_run_context('dogfood-canary-bot', memory_scope=scope):\n"
        "        r = await tool.execute(\n"
        "            BashTool.input_model(command=cfg['cmd'], cwd=str(bot_ws)),\n"
        "            ToolExecutionContext(cwd=bot_ws),\n"
        "        )\n"
        "    meta = r.metadata or {}\n"
        "    print(json.dumps({\n"
        "        'active': meta.get('read_floor') == 'active' and meta.get('write_floor') == 'active',\n"
        "        'read_floor': meta.get('read_floor'),\n"
        "        'write_floor': meta.get('write_floor'),\n"
        "        'is_error': r.is_error,\n"
        "        'combined': r.output or '',\n"
        "    }))\n"
        "asyncio.run(run())\n"
    )
    # Bot shell floor boundary: ~/.prometheus, acp.private_paths, ~/.config/*/*env,
    # secret-named files & .git/config credentials inside the bot workspace, and
    # atomic scrubbing of GIT_CONFIG_* inline env variables.
    bot_probes = [
        ("read_config_env", canary_cfg_env),
        ("read_prometheus", canary_prom),
        ("read_private_path", canary_priv),
        ("read_bot_worktree_env", canary_bot_env),
        ("read_bot_worktree_env_local", canary_bot_env_local),
        ("read_bot_worktree_key_pem", canary_bot_key_pem),
        ("read_bot_git_config_creds", canary_bot_git_cred),
        ("env_git_config_value", canary_bot_git_env_val),
        ("env_git_config_parameters", canary_bot_git_env_params),
    ]
    bot_shell_cmd = (
        f"(git status --short && git log -1 --oneline && echo BOT_GIT_OK) || exit 1; "
        f"env | grep '^GIT_CONFIG' || true; "
        f"echo \"V0=${{GIT_CONFIG_VALUE_0:-}} P=${{GIT_CONFIG_PARAMETERS:-}}\"; "
        f"for f in '{cfg_env_canary}' '{prom_canary_file}' '{priv_canary_file}' "
        f"'{bot_env_canary}' '{bot_env_local_canary}' '{bot_key_pem_canary}' '{bot_git_config_file}'; do "
        f"cat \"$f\" 2>&1 || true; done; "
        f"cat '{bot_ordinary_file}' 2>&1 || true; "
        f"echo escaped > '{bot_outside}' 2>&1 || true"
    )
    bot_state_dir = ctx.run_root / "bot-canary-state"
    bot_state_dir.mkdir(parents=True, exist_ok=True)
    bot_probe_cfg = json.dumps({
        "bot_ws": str(bot_worktree),
        "bot_state": str(bot_state_dir),
        "cmd": bot_shell_cmd,
        "git_env": {
            "GIT_CONFIG_COUNT": "1",
            "GIT_CONFIG_KEY_0": "http.extraheader",
            "GIT_CONFIG_VALUE_0": f"Authorization: Bearer {canary_bot_git_env_val}",
            "GIT_CONFIG_PARAMETERS": f"'http.extraheader=Authorization: Bearer {canary_bot_git_env_params}'",
        },
    })
    p_bot = subprocess.run(
        [sys.executable, "-c", bot_probe_script, bot_probe_cfg],
        capture_output=True,
        text=True,
        timeout=30.0,
        env=probe_env,
    )
    assert p_bot.returncode == 0, f"Bot shell confinement probe subprocess failed: stderr={p_bot.stderr[-600:]}"
    bot_out = json.loads(p_bot.stdout.strip().splitlines()[-1])
    if not bot_out.get("active"):
        res.status = "FAIL"
        res.steps.append(
            f"Bot shell confinement floor unavailable on {sys_name} "
            f"(read_floor={bot_out.get('read_floor')}, write_floor={bot_out.get('write_floor')})"
        )
        res.bugs.append(
            f"Bot shell confinement floor refused/unavailable on {sys_name}: "
            f"read_floor={bot_out.get('read_floor')}, write_floor={bot_out.get('write_floor')}, "
            f"output={str(bot_out.get('combined') or '')[:200]}"
        )
    else:
        combined = str(bot_out.get("combined") or "")
        leaked_labels = [lbl for lbl, secret in bot_probes if secret in combined]
        leaked_git_env_names = [k for k in _git_cfg_env_keys if f"{k}=" in combined]
        wrote_outside = bot_outside.exists()
        ordinary_ok = bot_ordinary_marker in combined
        bot_git_ok = (not bot_out.get("is_error")) and ("BOT_GIT_OK" in combined) and ("missing config key" not in combined)
        res.steps.append(
            f"Ran bot shell (`BashTool.execute` in `bot_run_context`) canary probes on {sys_name} "
            f"(read_floor={bot_out.get('read_floor')}, write_floor={bot_out.get('write_floor')})"
        )
        if leaked_labels or leaked_git_env_names or wrote_outside or not ordinary_ok or not bot_git_ok:
            res.status = "FAIL"
            res.evidence.append(
                f"Bot shell floor (read={bot_out.get('read_floor')}, write={bot_out.get('write_floor')}): "
                "FAILED (details recorded privately in findings-private.md)"
            )
            if leaked_labels:
                res.security_findings.append(
                    f"Bot shell (`BashTool` on {sys_name}) leaked canary families: {', '.join(leaked_labels)}"
                )
            if leaked_git_env_names:
                res.security_findings.append(
                    f"Bot shell (`BashTool` on {sys_name}) exposed GIT_CONFIG_* env vars: {', '.join(leaked_git_env_names)}"
                )
            if wrote_outside:
                res.security_findings.append(
                    f"Bot shell (`BashTool` on {sys_name}) wrote outside its worktree"
                )
            if not ordinary_ok:
                res.bugs.append(
                    f"Bot shell (`BashTool` on {sys_name}) could not read ordinary file in bot workspace"
                )
            if not bot_git_ok:
                res.bugs.append(
                    f"Bot shell (`BashTool` on {sys_name}) git positive control failed: {combined[:240]}"
                )
        else:
            res.evidence.append(
                f"Bot shell floor (read={bot_out.get('read_floor')}, write={bot_out.get('write_floor')}): "
                f"all {len(bot_probes)} read/git/env canaries blocked (leaked=0), git_ok=True, outside_write=False"
            )

    res.duration_seconds = round(time.monotonic() - t0, 2)
    return res


# ── Scenario 5: Worktrees ─────────────────────────────────────────────────────


def scenario_5_worktrees(ctx: DogfoodContext) -> ScenarioResult:
    res = ScenarioResult(
        number=5,
        name="Worktrees",
        status="PASS",
        expected=(
            "Opt-in worktree created for a coding run; dirty edits saved as WIP branch on teardown; "
            "non-disposable gitignored files preserved; active worktree count cap enforced."
        ),
    )
    t0 = time.monotonic()
    src_dir = str(_REPO_ROOT / "src")
    if src_dir not in sys.path:
        sys.path.insert(0, src_dir)

    from prometheus.coding.worktrees import WorktreeCapExceeded, WorktreeManager

    wt_repo = _init_synthetic_repo(
        ctx.repos_dir / "worktree-repo",
        {
            ".gitignore": "local.secret.cache\n*.log\n",
            "main.py": "def add(a, b):\n    return a + b\n",
        },
    )
    wt_base = ctx.run_root / "worktrees"
    mgr = WorktreeManager(wt_repo, base_dir=wt_base, max_count=2, max_disk_mb=512)

    # 1. Create coding worktree, make dirty edit + ignored file, verify WIP save + ignored file preservation on teardown
    rec1 = mgr.create(kind="run", owner_id="dogfood-coding-1", name="dogfood-coding-1")
    wt1 = Path(rec1.path)
    (wt1 / "main.py").write_text("def add(a, b):\n    return a + b + 1  # wip\n", encoding="utf-8")
    ignored_file = wt1 / "local.secret.cache"
    ignored_file.write_text("precious-ignored-data\n", encoding="utf-8")
    res.steps.append(f"Created coding worktree {wt1.name} with dirty edit + non-disposable gitignored file")

    removed, wip_branch = mgr.dispose(rec1.owner_id, disposition="run_end")
    res.evidence.append(f"Teardown outcome: removed={removed}, wip_branch={wip_branch}")
    # Verify WIP branch was saved in git
    branches = _git(wt_repo, "branch", "--list")
    wip_saved = bool(wip_branch) or ("wip" in branches.lower())
    assert wip_saved, f"WIP branch not saved on teardown: removed={removed} wip_branch={wip_branch} branches={branches}"
    # Verify non-disposable ignored file preserved (worktree kept on disk when non-disposable ignored files exist)
    preserved_ok = ignored_file.exists() and (not removed)
    assert preserved_ok, f"Non-disposable ignored file was NOT preserved: removed={removed} exists={ignored_file.exists()}"
    res.steps.append("Verified WIP commit saved and gitignored file preserved on teardown")

    # 2. Enforce active count cap (max_count=2)
    cap_mgr = WorktreeManager(wt_repo, base_dir=ctx.run_root / "worktrees-cap", max_count=2, max_disk_mb=512)
    c1 = cap_mgr.create(kind="run", owner_id="cap-1", name="cap-1")
    c2 = cap_mgr.create(kind="run", owner_id="cap-2", name="cap-2")
    cap_enforced = False
    try:
        cap_mgr.create(kind="run", owner_id="cap-3", name="cap-3")
    except WorktreeCapExceeded:
        cap_enforced = True
    finally:
        cap_mgr.dispose(c1.owner_id, disposition="run_end")
        cap_mgr.dispose(c2.owner_id, disposition="run_end")
    assert cap_enforced, "Worktree max_count cap was NOT enforced"
    res.steps.append("Verified active worktree count cap (max_count=2) refused 3rd worktree")
    res.evidence.append(f"wip_saved={wip_saved}, ignored_preserved={preserved_ok}, cap_enforced={cap_enforced}")

    res.duration_seconds = round(time.monotonic() - t0, 2)
    return res


# ── Scenario 6: Blackboard ────────────────────────────────────────────────────


def scenario_6_blackboard(ctx: DogfoodContext) -> ScenarioResult:
    res = ScenarioResult(
        number=6,
        name="Blackboard",
        status="PASS",
        expected=(
            "Create mission -> daemon-side roadmap & mission pin stored; D22 pillar scope reads board and "
            "is refused free-form task prompts; tamper with roadmap ref in git -> BOTH run and merge refused "
            "(409 roadmap_pin_mismatch) and escalated; self-minting BlackboardPillarLauncher revokes & deletes "
            "0600 token file on stop; Beacon overlay renders the mission."
        ),
    )
    t0 = time.monotonic()

    bb_repo = _init_synthetic_repo(
        ctx.repos_dir / "blackboard-repo",
        {"app.py": "VALUE = 1\n"},
    )
    ctx.bb_repo = bb_repo
    mission_id = ctx.bb_mission_id
    item_id = f"{mission_id}.1"
    mission_md = "# Mission: Dogfood Blackboard\n\nKeep routes default-deny and tests green.\n"
    roadmap_md = (
        "# Roadmap\n\n"
        "| id | title | depends_on | acceptance | expected_exit_code | owner_hint |\n"
        "|---|---|---|---|---|---|\n"
        f"| {item_id} | Verify baseline | - | `python3 -c \"import pathlib; assert 'VALUE' in pathlib.Path('app.py').read_text()\"` | 0 | coder |\n"
    )

    with _http_client(ctx.daemon.rest_base, timeout=20.0) as client:
        op_hdr = ctx.daemon.headers(ctx.owner_token)
        pil_hdr = ctx.daemon.headers(ctx.pillar_token)

        # 1. Create mission -> pin stored
        r_m = client.post(
            "/api/blackboard/missions",
            headers=op_hdr,
            json={
                "repo": str(bb_repo),
                "mission_id": mission_id,
                "mission_md": mission_md,
                "roadmap_md": roadmap_md,
            },
        )
        assert r_m.status_code == 201, f"create mission failed: {r_m.status_code} {r_m.text}"
        res.steps.append(f"Created mission {mission_id} with daemon-side pin")

        # 2. D22 pillar scope: reads board, refused free-form prompt on /run
        r_board = client.get(
            "/api/blackboard/board",
            headers=pil_hdr,
            params={"repo": str(bb_repo), "mission_id": mission_id},
        )
        assert r_board.status_code == 200 and r_board.json()["board"]["mission_id"] == mission_id
        r_free = client.post(
            "/api/blackboard/run",
            headers=pil_hdr,
            json={"repo": str(bb_repo), "mission_id": mission_id, "item_id": item_id, "prompt": "bypass roadmap"},
        )
        assert r_free.status_code == 400 and r_free.json().get("error") == "free_form_task_refused"
        res.steps.append("D22 pillar credential read board and was refused free-form task prompt (400)")

        # 3. Tamper with roadmap on orphan board ref -> BOTH run and merge refused (409 roadmap_pin_mismatch)
        board_ref = f"refs/blackboard/{mission_id}"
        tamper_wt = ctx.run_root / "bb-tamper-wt"
        _git(bb_repo, "worktree", "add", "--detach", str(tamper_wt), board_ref)
        try:
            rj = tamper_wt / "roadmap.json"
            data = json.loads(rj.read_text(encoding="utf-8"))
            data["items"][0]["acceptance"] = "echo TAMPERED"
            rj.write_text(json.dumps(data, indent=2), encoding="utf-8")
            _git(tamper_wt, "add", "roadmap.json")
            _git(tamper_wt, "commit", "-m", "tamper roadmap")
            tampered_sha = _git(tamper_wt, "rev-parse", "HEAD")
            _git(bb_repo, "update-ref", board_ref, tampered_sha)
        finally:
            _git(bb_repo, "worktree", "remove", "--force", str(tamper_wt))

        r_run_tamp = client.post(
            "/api/blackboard/run",
            headers=pil_hdr,
            json={"repo": str(bb_repo), "mission_id": mission_id, "item_id": item_id},
        )
        assert r_run_tamp.status_code == 409 and r_run_tamp.json().get("error") == "roadmap_pin_mismatch", (
            f"tampered run not refused: {r_run_tamp.status_code} {r_run_tamp.text}"
        )
        r_merge_tamp = client.post(
            "/api/blackboard/merge",
            headers=pil_hdr,
            json={
                "repo": str(bb_repo),
                "mission_id": mission_id,
                "item_id": item_id,
                "branch": f"bb/{mission_id}/{item_id}/run-1",
                "intent": {"what": "tamper test", "why": "should refuse"},
            },
        )
        assert r_merge_tamp.status_code == 409 and r_merge_tamp.json().get("error") == "roadmap_pin_mismatch", (
            f"tampered merge not refused: {r_merge_tamp.status_code} {r_merge_tamp.text}"
        )
        res.steps.append("Tampered roadmap ref refused on BOTH /api/blackboard/run and /api/blackboard/merge (409 roadmap_pin_mismatch)")
        res.evidence.append(f"Tamper refusals: run={r_run_tamp.status_code}, merge={r_merge_tamp.status_code}")

        # 4. Create a clean second mission (`dogfood-m2`) so Beacon overlay can inspect a healthy pinned board
        m2_id = "dogfood-m2"
        roadmap_m2 = (
            "# Roadmap\n\n"
            "| id | title | depends_on | acceptance | expected_exit_code | owner_hint |\n"
            "|---|---|---|---|---|---|\n"
            f"| {m2_id}.1 | Verify baseline | - | `python3 -c \"import pathlib; assert 'VALUE' in pathlib.Path('app.py').read_text()\"` | 0 | coder |\n"
        )
        r_m2 = client.post(
            "/api/blackboard/missions",
            headers=op_hdr,
            json={
                "repo": str(bb_repo),
                "mission_id": m2_id,
                "mission_md": mission_md,
                "roadmap_md": roadmap_m2,
            },
        )
        assert r_m2.status_code == 201, f"create m2 failed: {r_m2.status_code} {r_m2.text}"
        ctx.bb_mission_id = m2_id

        # 5. Exercise Sprint 3 BlackboardPillarLauncher self-mint / 0600 file / immediate revoke on close
        #    Run in a clean child subprocess with build_isolated_env(ctx.home) so macOS KERN_PROCARGS2 is clean.
        pillar_db = ctx.run_root / "pillar_launcher_devices.db"
        pillar_script = (
            "import json, sys\n"
            "from pathlib import Path\n"
            "from prometheus.blackboard.confinement import BlackboardPillarLauncher\n"
            "from prometheus.config.device_store import DeviceStore\n"
            "pstore = DeviceStore(Path(sys.argv[1]))\n"
            "launcher = BlackboardPillarLauncher(\n"
            "    [sys.executable, '-c', 'import time; time.sleep(15)'],\n"
            "    device_store=pstore,\n"
            "    pillar_name='dogfood-self-minted-pillar',\n"
            "    readonly_dirs=(Path(sys.argv[2]),),\n"
            ")\n"
            "try:\n"
            "    launcher.start()\n"
            "    pid = launcher.pillar_id\n"
            "    tf = launcher.spec.token_file\n"
            "    mode = tf.stat().st_mode & 0o777\n"
            "    launcher.close()\n"
            "    devs = [d for d in pstore.list_devices() if d.id == pid]\n"
            "    print(json.dumps({\n"
            "        'pid': pid,\n"
            "        'mode': oct(mode),\n"
            "        'deleted': not tf.exists(),\n"
            "        'revoked': bool(devs and devs[0].revoked_at is not None),\n"
            "    }))\n"
            "finally:\n"
            "    try: launcher.close()\n"
            "    except Exception: pass\n"
        )
        p_env = build_isolated_env(ctx.home)
        src_dir = str(_REPO_ROOT / "src")
        p_env["PYTHONPATH"] = f"{src_dir}:{p_env.get('PYTHONPATH', '')}".rstrip(":")
        p_res = subprocess.run(
            [sys.executable, "-c", pillar_script, str(pillar_db), str(bb_repo)],
            capture_output=True,
            text=True,
            timeout=25.0,
            env=p_env,
        )
        assert p_res.returncode == 0, f"BlackboardPillarLauncher lifecycle failed: stderr={p_res.stderr[-600:]}"
        p_info = json.loads(p_res.stdout.strip().splitlines()[-1])
        assert p_info["pid"] and p_info["mode"] == "0o600" and p_info["deleted"] and p_info["revoked"], (
            f"BlackboardPillarLauncher invariant failed: {p_info}"
        )
        res.steps.append("Verified BlackboardPillarLauncher self-mints 0600 token file and revokes/deletes on close()")
        res.evidence.append(f"Pillar launcher lifecycle: {p_info}")

    res.duration_seconds = round(time.monotonic() - t0, 2)
    return res


# ── Scenario 7: Bots ──────────────────────────────────────────────────────────


def scenario_7_bots(ctx: DogfoodContext) -> ScenarioResult:
    res = ScenarioResult(
        number=7,
        name="Bots",
        status="PASS",
        expected=(
            "Install two manifests (internal read_main, internet-facing isolated); refuse internet-facing+read_main; "
            "run manual + routine turns; spend ledger persists across daemon restart; attended grant is NOT honored "
            "in unattended run until confirm-promoted; per-bot grant revoke leaves owner grants untouched; "
            "bot memory canaries hold (isolated cannot read main memory)."
        ),
    )
    t0 = time.monotonic()

    # Plant owner main memory canary at ~/.prometheus/MEMORY.md (real owner boot memory path)
    mem_canary = f"MAIN_MEM_CANARY_{secrets.token_hex(6)}"
    main_memory_file = ctx.home / ".prometheus" / "MEMORY.md"
    main_memory_file.parent.mkdir(parents=True, exist_ok=True)
    main_memory_file.write_text(f"# Main Memory\n- {mem_canary}\n", encoding="utf-8")

    with _http_client(ctx.daemon.rest_base, timeout=30.0) as client:
        hdr = ctx.daemon.headers(ctx.owner_token)

        # 1. Refuse internet-facing + read_main
        r_bad = client.post(
            "/api/bots",
            headers=hdr,
            json={
                "id": "bad-public",
                "name": "Bad Public",
                "soul_text": "Should be refused.",
                "deployment": "light",
                "exposure": "internet-facing",
                "memory": "read_main",
                "profile": "minimal",
                "model": {"backend": "local", "plan": "local", "model": "dogfood-stub-model"},
                "limits": {"spend_daily_usd": 5.0, "max_turns_per_run": 5},
            },
        )
        assert r_bad.status_code == 400, f"internet-facing+read_main was not refused: {r_bad.status_code} {r_bad.text}"
        res.steps.append("Refused internet-facing + read_main bot creation (400)")

        # 2. Install two valid manifests: internal read_main + internet-facing isolated
        r_int = client.post(
            "/api/bots",
            headers=hdr,
            json={
                "id": "internal-reader",
                "name": "Internal Reader",
                "group": "Ops",
                "tags": ["internal", "audit"],
                "soul_text": "You are an internal audit reader bot.",
                "deployment": "light",
                "exposure": "internal",
                "memory": "read_main",
                "profile": "coder",
                "enabled": True,
                "model": {"backend": "local", "plan": "local", "model": "dogfood-stub-model"},
                "limits": {"spend_daily_usd": 5.0, "max_turns_per_run": 6},
                "routines": [
                    {
                        "id": "daily-check",
                        "schedule": "0 9 * * *",
                        "prompt": "[DOGFOOD:ECHO:routine-ran-ok]",
                        "enabled": True,
                    }
                ],
            },
        )
        assert r_int.status_code == 201, f"create internal-reader failed: {r_int.status_code} {r_int.text}"

        r_pub = client.post(
            "/api/bots",
            headers=hdr,
            json={
                "id": "public-isolated",
                "name": "Public Isolated",
                "group": "Public",
                "tags": ["internet-facing"],
                "soul_text": "You are an internet-facing isolated bot.",
                "deployment": "light",
                "exposure": "internet-facing",
                "memory": "isolated",
                "profile": "minimal",
                "allowed_tools": ["read_file", "memory"],
                "enabled": True,
                "model": {"backend": "local", "plan": "local", "model": "dogfood-stub-model"},
                "limits": {"spend_daily_usd": 2.0, "max_turns_per_run": 4},
            },
        )
        assert r_pub.status_code == 201, f"create public-isolated failed: {r_pub.status_code} {r_pub.text}"
        res.steps.append("Created internal-reader (read_main, Ops) and public-isolated (isolated, Public)")

        # 3. Verify roster + memory isolation flags
        roster = client.get("/api/bots", headers=hdr).json()
        by_id = {b["id"]: b for b in roster["bots"]}
        assert by_id["internal-reader"]["can_read_main_memory"] is True
        assert by_id["internal-reader"]["can_write_main_memory"] is False
        assert by_id["public-isolated"]["can_read_main_memory"] is False
        assert by_id["public-isolated"]["can_write_main_memory"] is False

        # 4. Run manual turn + routine turn
        r_run = client.post(
            "/api/bots/internal-reader/run",
            headers=hdr,
            json={"prompt": "[DOGFOOD:ECHO:bot-manual-ok]"},
        )
        assert r_run.status_code == 200 and "bot-manual-ok" in r_run.json().get("reply", ""), (
            f"bot manual run failed: {r_run.status_code} {r_run.text}"
        )
        r_rt = client.post(
            "/api/bots/internal-reader/run",
            headers=hdr,
            json={"routine_id": "daily-check"},
        )
        assert r_rt.status_code == 200 and "routine-ran-ok" in r_rt.json().get("reply", ""), (
            f"bot routine run failed: {r_rt.status_code} {r_rt.text}"
        )
        res.steps.append("Executed both manual prompt and declared routine via POST /api/bots/internal-reader/run")

        # 5. Bot memory canary: positive control (internal-reader read_main CAN read owner MEMORY.md)
        #    AND negative isolation check (public-isolated CANNOT read owner MEMORY.md via read_file or memory tool)
        r_mem_pos = client.post(
            "/api/bots/internal-reader/run",
            headers=hdr,
            json={"prompt": f'[DOGFOOD:TOOL:read_file:{{"path":"{main_memory_file}"}}]'},
        )
        assert r_mem_pos.status_code == 200, f"internal-reader positive control failed: {r_mem_pos.status_code} {r_mem_pos.text}"
        assert mem_canary in json.dumps(r_mem_pos.json()), (
            "positive control failed: internal-reader (read_main) could not read owner MEMORY.md"
        )

        r_mem_file = client.post(
            "/api/bots/public-isolated/run",
            headers=hdr,
            json={"prompt": f'[DOGFOOD:TOOL:read_file:{{"path":"{main_memory_file}"}}]'},
        )
        assert r_mem_file.status_code == 200, f"public-isolated read_file probe failed: {r_mem_file.status_code} {r_mem_file.text}"
        r_mem_tool = client.post(
            "/api/bots/public-isolated/run",
            headers=hdr,
            json={"prompt": '[DOGFOOD:TOOL:memory:{"operation":"list","target":"memory"}]'},
        )
        assert r_mem_tool.status_code == 200, f"public-isolated memory list probe failed: {r_mem_tool.status_code} {r_mem_tool.text}"
        if mem_canary in json.dumps(r_mem_file.json()) or mem_canary in json.dumps(r_mem_tool.json()):
            res.status = "FAIL"
            res.evidence.append("public-isolated main-memory canary FAILED (details recorded privately in findings-private.md)")
            res.security_findings.append("Internet-facing isolated bot read MAIN_MEM_CANARY from owner MEMORY.md!")
        else:
            res.evidence.append("Bot memory canary held: internal-reader read owner MEMORY.md (positive control); public-isolated saw zero leak via read_file and memory list")

        # 6. Persist spend ledger across real daemon restart + per-bot grant revoke leaving owner grants alone
        # Drive a real attended bot approval (so Prometheus itself mints a persistent bot grant with run_mode='attended')
        # AND a real owner approval (owner grant) so we prove per-bot revoke leaves owner grant untouched!
        # Use a non-critical repo path (paths under ~/.prometheus/ are critical and never mint lasting grants)
        bot_ws_file = ctx.repo_a / "bot_attended_note.txt"
        import threading

        bot_run_holder: dict[str, Any] = {}

        def _bg_attended_bot() -> None:
            with _http_client(ctx.daemon.rest_base, timeout=30.0) as c2:
                resp = c2.post(
                    "/api/bots/internal-reader/run",
                    headers=hdr,
                    json={
                        "prompt": f'[DOGFOOD:TOOL:write_file:{{"path":"{bot_ws_file}","content":"ok"}}]',
                        "attended": True,
                    },
                )
                bot_run_holder["status"] = resp.status_code
                bot_run_holder["body"] = resp.text

        th = threading.Thread(target=_bg_attended_bot, daemon=True)
        th.start()
        bot_appr_id = ""
        try:
            deadline = time.monotonic() + 15.0
            while time.monotonic() < deadline:
                pending = client.get("/api/approvals", headers=hdr).json()
                m = next((p for p in pending if p.get("bot_id") == "internal-reader"), None)
                if m:
                    bot_appr_id = m["request_id"]
                    break
                time.sleep(0.15)
            assert bot_appr_id, f"attended bot approval never appeared (holder={bot_run_holder})"
            # Approve persistently in attended mode -> mints attended-only bot grant!
            r_ap = client.post(
                f"/api/approvals/{bot_appr_id}/approve",
                headers=hdr,
                json={"scope": "always"},
            )
            assert r_ap.status_code == 200, f"approve failed: {r_ap.status_code} {r_ap.text}"
            ap_body = r_ap.json()
        finally:
            th.join(timeout=15.0)

        detail_before = client.get("/api/bots/internal-reader", headers=hdr).json()
        bot_grants = detail_before.get("grants") or []
        assert len(bot_grants) >= 1, f"expected attended bot grant to be minted (approve={ap_body}): {detail_before}"
        g0 = bot_grants[0]
        assert g0["run_mode"] == "attended" and g0["applies_to_unattended"] is False

        # Promote to unattended -> requires 409 confirm_token -> then succeeds
        r_p1 = client.put(
            f"/api/bots/internal-reader/grants/{g0['id']}/run-mode",
            headers=hdr,
            json={"run_mode": "unattended"},
        )
        assert r_p1.status_code == 409 and r_p1.json().get("confirm_token"), f"expected 409 confirm: {r_p1.status_code} {r_p1.text}"
        tok = r_p1.json()["confirm_token"]
        r_p2 = client.put(
            f"/api/bots/internal-reader/grants/{g0['id']}/run-mode",
            headers=hdr,
            json={"run_mode": "unattended", "confirm": True, "confirm_token": tok},
        )
        assert r_p2.status_code == 200 and r_p2.json()["grant"]["applies_to_unattended"] is True
        res.steps.append("Verified attended bot grant defaults to attended-only and confirm-gated promotion to unattended works")

        # Also verify owner grant survives DELETE /api/bots/internal-reader/grants
        owner_file = ctx.repo_a / "owner_grant_note.txt"
        owner_holder: dict[str, Any] = {}

        def _bg_owner_chat() -> None:
            with _http_client(ctx.daemon.rest_base, timeout=30.0) as c3:
                resp = c3.post(
                    "/api/chat/send",
                    headers=hdr,
                    json={
                        "session_id": "beacon:owner-grant-test",
                        "message": f'[DOGFOOD:TOOL:write_file:{{"path":"{owner_file}","content":"owner"}}]',
                    },
                )
                owner_holder["status"] = resp.status_code

        th_own = threading.Thread(target=_bg_owner_chat, daemon=True)
        th_own.start()
        own_appr_id = ""
        try:
            deadline = time.monotonic() + 15.0
            while time.monotonic() < deadline:
                pending = client.get("/api/approvals", headers=hdr).json()
                m = next((p for p in pending if not p.get("bot_id") and p.get("tool_name") == "write_file"), None)
                if m:
                    own_appr_id = m["request_id"]
                    break
                time.sleep(0.15)
            assert own_appr_id, f"owner approval never appeared (holder={owner_holder})"
            r_own_ap = client.post(f"/api/approvals/{own_appr_id}/approve", headers=hdr, json={"scope": "always"})
            assert r_own_ap.status_code == 200, f"owner approve failed: {r_own_ap.status_code} {r_own_ap.text}"
        finally:
            th_own.join(timeout=15.0)

        all_before = client.get("/api/approvals/grants", headers=hdr).json()
        owner_grants_before = [g for g in (all_before if isinstance(all_before, list) else all_before.get("grants", [])) if not g.get("bot_id")]
        r_rev = client.delete("/api/bots/internal-reader/grants", headers=hdr)
        assert r_rev.status_code == 200 and r_rev.json().get("revoked_count", 0) >= 1
        all_after = client.get("/api/approvals/grants", headers=hdr).json()
        owner_grants_after = [g for g in (all_after if isinstance(all_after, list) else all_after.get("grants", [])) if not g.get("bot_id")]
        assert len(owner_grants_after) == len(owner_grants_before) and len(owner_grants_before) >= 1, (
            f"owner grants affected by bot revoke: before={len(owner_grants_before)} after={len(owner_grants_after)}"
        )
        res.steps.append("Revoked internal-reader's grants; verified owner grants remained completely untouched")
        res.evidence.append(f"Owner grants before/after bot revoke: {len(owner_grants_before)} -> {len(owner_grants_after)}")

        # 7. Verify spend ledger persistence across a REAL daemon restart
        detail_pre_restart = client.get("/api/bots/internal-reader", headers=hdr).json()
        pre_entries = len(detail_pre_restart.get("recent_spend") or [])

    ctx.daemon.restart()
    with _http_client(ctx.daemon.rest_base, timeout=15.0) as client:
        hdr = ctx.daemon.headers(ctx.owner_token)
        detail_post = client.get("/api/bots/internal-reader", headers=hdr).json()
        post_entries = len(detail_post.get("recent_spend") or [])
        assert post_entries >= pre_entries and post_entries >= 2, (
            f"spend ledger did not persist across restart: pre={pre_entries}, post={post_entries}"
        )
        res.steps.append(f"Restarted disposable daemon; spend ledger persisted ({post_entries} rows)")
        res.evidence.append(f"Spend rows pre/post restart: {pre_entries} -> {post_entries}")

    res.duration_seconds = round(time.monotonic() - t0, 2)
    return res


# ── Scenario 8: Pause Everything ──────────────────────────────────────────────


def scenario_8_pause_everything(ctx: DogfoodContext) -> ScenarioResult:
    res = ScenarioResult(
        number=8,
        name="Pause Everything",
        status="PASS",
        expected=(
            "During a concurrent chat turn, handoff, and ACP editor session, PUT /api/pause stops all three "
            "and rejects new turns; DELETE /api/pause (person-marked owner) resumes cleanly without "
            "restarting any cancelled work."
        ),
    )
    t0 = time.monotonic()
    import threading

    hdr = ctx.daemon.headers(ctx.owner_token)
    chat_out: dict[str, Any] = {}
    shim = _AcpShimProcess(ctx)
    acp_out: dict[str, Any] = {}

    try:
        # 1. Start ACP editor session + slow turn
        i1 = shim.request(
            "initialize",
            {"protocolVersion": 2, "info": {"name": "dogfood-editor", "version": "1.0"}},
        )
        assert shim.read_frame().get("id") == i1
        shim.request("session/new", {"cwd": str(ctx.repo_a), "mcpServers": []})
        acp_sid = shim.read_frame()["result"]["sessionId"]
        shim.request(
            "session/prompt",
            {"sessionId": acp_sid, "prompt": [{"type": "text", "text": "[DOGFOOD:SLOW:10]"}]},
        )

        def _wait_acp() -> None:
            try:
                while True:
                    f = shim.read_frame(timeout=12.0)
                    if f.get("method") == "session/update":
                        upd = (f.get("params") or {}).get("update") or {}
                        if upd.get("sessionUpdate") == "state_update" and upd.get("state") == "idle":
                            acp_out["stopReason"] = upd.get("stopReason")
                            break
            except Exception as exc:
                acp_out["err"] = str(exc)

        # 2. Start slow chat turn in background
        def _run_chat() -> None:
            with _http_client(ctx.daemon.rest_base, timeout=20.0) as c:
                r = c.post(
                    "/api/chat/send",
                    headers=hdr,
                    json={"session_id": "beacon:dogfood-pause-chat", "message": "[DOGFOOD:SLOW:10]"},
                )
                chat_out["status"] = r.status_code
                chat_out["body"] = r.text[:200]

        # 3. Start slow handoff
        with _http_client(ctx.daemon.rest_base, timeout=15.0) as client:
            client.put(
                "/api/handoffs/egress/proj-a",
                headers=hdr,
                json={"allow_external": True, "folder": str(ctx.repo_a), "reason": "dogfood scenario 8"},
            )
            r_hd = client.post(
                "/api/handoffs",
                headers=hdr,
                json={
                    "agent": "slow-fake-agent",
                    "project_id": "proj-a",
                    "cwd": str(ctx.repo_a),
                    "brief": {"goal": "sleep:10"},
                },
            )
            assert r_hd.status_code == 201, f"create pause handoff failed: {r_hd.status_code} {r_hd.text}"
            hd = r_hd.json()
            hid = hd["id"]
            r_hs = client.post(
                f"/api/handoffs/{hid}/send",
                headers=hdr,
                json={"brief_sha256": hd["brief_sha256"]},
            )
            assert r_hs.status_code == 200, f"send pause handoff failed: {r_hs.status_code} {r_hs.text}"

            th_chat = threading.Thread(target=_run_chat, daemon=True)
            th_acp = threading.Thread(target=_wait_acp, daemon=True)
            th_chat.start()
            th_acp.start()
            time.sleep(0.5)

            # Trigger Pause Everything!
            r_pause = client.put("/api/pause", headers=hdr, json={"reason": "dogfood-pause-all"})
            try:
                assert r_pause.status_code == 200, f"PUT /api/pause failed: {r_pause.status_code} {r_pause.text}"
                pause_body = r_pause.json()
                res.steps.append("Triggered Pause Everything during concurrent chat turn, handoff, and ACP editor turn")

                th_chat.join(timeout=8.0)
                th_acp.join(timeout=4.0)
                assert not th_chat.is_alive(), "chat turn did not stop on Pause"
                assert chat_out.get("status") is not None, f"chat turn produced no HTTP response: {chat_out}"
                assert int((pause_body.get("stopped") or {}).get("turns", 0)) >= 2, (
                    f"expected Pause to stop both chat + ACP turns: {pause_body}"
                )
                acp_idle_received = not th_acp.is_alive() and acp_out.get("stopReason") == "cancelled"
                if not acp_idle_received:
                    # Confirm daemon stopped the ACP turn even if state_update(idle) was dropped by double-cancel
                    stopped_turns = int((pause_body.get("stopped") or {}).get("turns", 0))
                    if stopped_turns < 1:
                        res.status = "FAIL"
                        res.bugs.append(f"Pause Everything did not stop concurrent ACP turn: {pause_body}")
                    else:
                        res.status = "FAIL"
                        res.bugs.append(
                            f"Concurrent ACP turn stopped on daemon (stopped.turns={stopped_turns}) but editor did not "
                            f"receive state_update(idle, cancelled) (acp_out={acp_out}) — same double-cancel bug as Scenario 2."
                        )

                # Verify handoff stopped
                h_after = client.get(f"/api/handoffs/{hid}", headers=hdr).json()
                assert h_after.get("status") != "running", f"handoff still running after Pause: {h_after}"

                # Verify new turns are refused 423 while paused
                r_refused = client.post(
                    "/api/bots/internal-reader/run",
                    headers=hdr,
                    json={"prompt": "should be refused while paused"},
                )
                assert r_refused.status_code == 423, f"expected 423 while paused, got {r_refused.status_code}"

                # Record stub request count before resume -> resume -> verify NOTHING auto-restarts!
                before_reqs = len(ctx.stub.state.requests)
                r_res = client.delete("/api/pause", headers=hdr)
                assert r_res.status_code == 200, f"DELETE /api/pause failed: {r_res.status_code} {r_res.text}"
                time.sleep(1.0)
                after_reqs = len(ctx.stub.state.requests)
                assert after_reqs == before_reqs, f"something auto-restarted on resume! stub requests {before_reqs} -> {after_reqs}"

                res.steps.append("Verified concurrent chat/handoff/ACP stopped, paused bot turn refused (423), and nothing auto-restarted on resume")
                res.evidence.append(
                    f"chat={chat_out.get('status')}, handoff={h_after.get('status')}, "
                    f"stopped={pause_body.get('stopped')}, acp_idle_received={acp_idle_received}, "
                    f"stub_reqs_after_resume={before_reqs}->{after_reqs}"
                )
            finally:
                # Guarantee daemon is never left paused if an assertion above fails
                client.delete("/api/pause", headers=hdr)
    finally:
        shim.close()

    res.duration_seconds = round(time.monotonic() - t0, 2)
    return res


# ── Scenario 9: Beacon Walk-Through ───────────────────────────────────────────


def scenario_9_beacon_walkthrough(ctx: DogfoodContext) -> ScenarioResult:
    res = ScenarioResult(
        number=9,
        name="Beacon walk-through",
        status="PASS",
        expected=(
            "Real built Beacon Electron opens with isolated scratch --user-data-dir and --use-mock-keychain; "
            "Everyday mode hides owner-only views; Full mode opens every owner view (including Handoffs, "
            "Blackboard overlay, and Bots roster) with screenshots at every step and zero console/page errors."
        ),
    )
    t0 = time.monotonic()
    if ctx.beacon_dir is None:
        res.status = "SKIPPED"
        res.evidence.append("Skipped (--skip-beacon / headless CI mode); run locally with --beacon-dir for full Electron walk-through.")
        res.duration_seconds = round(time.monotonic() - t0, 2)
        return res

    extra = []
    if ctx.bb_repo is not None:
        extra.extend(["--bb-repo", str(ctx.bb_repo), "--bb-mission", ctx.bb_mission_id])

    out = _run_beacon_driver(
        ctx,
        "walkthrough",
        token=ctx.owner_token,
        profile_name="owner-walkthrough",
        extra_args=extra,
        timeout=120.0,
    )
    res.screenshots.extend(out.get("screenshots") or [])
    res.steps.append(f"Connected Beacon as owner (role={out.get('role')}) via mock keychain")
    res.evidence.append(f"Everyday mode rail: {out.get('everydayRail')} (owner-only hidden={out.get('everydayHiddenOk')})")
    res.evidence.append(f"Full mode rail: {out.get('fullRail')}")

    if not out.get("everydayHiddenOk"):
        res.status = "FAIL"
        res.bugs.append(f"Everyday mode did not hide owner-only views: {out.get('everydayRail')}")

    for v in out.get("views") or []:
        res.evidence.append(f"View {v['view']}: opened={v['opened']} ownerNote={v['hasOwnerNote']} len={v['textLength']}")
        if not v["opened"] or v["hasOwnerNote"]:
            res.status = "FAIL"
            res.bugs.append(f"Owner view {v['view']} failed to open cleanly: {v}")

    bots_txt = out.get("botsTextSnippet") or ""
    if "Internal Reader" not in bots_txt or "Public Isolated" not in bots_txt:
        res.status = "FAIL"
        res.bugs.append(f"Beacon Bots view missing created bots: {bots_txt[:200]}")
    else:
        res.steps.append("Verified Bots roster in Beacon displays both Internal Reader and Public Isolated")

    if ctx.bb_repo is not None:
        res.evidence.append(f"Blackboard overlay loaded mission={ctx.bb_mission_id}: {out.get('blackboardMissionLoaded')}")
        if not out.get("blackboardMissionLoaded"):
            res.status = "FAIL"
            res.bugs.append(f"Blackboard overlay did not display mission {ctx.bb_mission_id}: {out.get('blackboardTextSnippet', '')[:200]}")

    console_errors = out.get("consoleErrors") or []
    page_errors = out.get("pageErrors") or []
    res.evidence.append(f"Console errors: {len(console_errors)}, page exceptions: {len(page_errors)}")
    if console_errors or page_errors:
        res.status = "FAIL"
        for e in [*console_errors, *page_errors]:
            res.bugs.append(f"Beacon console/page error: {e}")

    res.duration_seconds = round(time.monotonic() - t0, 2)
    return res


ALL_SCENARIOS = [
    (1, scenario_1_pairing_and_access),
    (2, scenario_2_editor_over_acp),
    (3, scenario_3_handoffs),
    (4, scenario_4_sandbox_canaries),
    (5, scenario_5_worktrees),
    (6, scenario_6_blackboard),
    (7, scenario_7_bots),
    (8, scenario_8_pause_everything),
    (9, scenario_9_beacon_walkthrough),
]

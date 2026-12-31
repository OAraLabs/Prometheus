"""LCM summaries and GEPA variants are sent the main model, and an open summary breaker tries again after a while.

``LCMSummarizer`` was sent the model name ``"default"`` (``CompactionConfig.summary_model``) and
``OpenAICompatProvider`` passed it on, so a vLLM answered 404: on a real server, two batches failed. GEPA had the same
literal (``learning.gepa_model: default``). Now a side call on the main provider is sent the model a primary chat
turn is sent, read at each call, unless its key names a model. After three failed calls the summary breaker stayed
open until a restart, because nothing called ``reset()``; it now lets one call through after ``retry_after_s``.

The server here answers the way vLLM does: a model it does not serve is refused with 404
("The model `default` does not exist."), and a request with no model name gets the one it serves.
"""

from __future__ import annotations

import ast
import asyncio
import json
import threading
from collections.abc import Iterator
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import httpx
import pytest

from prometheus.memory import lcm_engine as lcm_engine_mod
from prometheus.memory.lcm_engine import LCMEngine
from prometheus.memory.lcm_summarize import LCMCircuitBreakerOpen, LCMSummarizer
from prometheus.memory.lcm_types import CompactionConfig, MessagePart
from prometheus.providers.base import ApiTextDeltaEvent
from prometheus.providers.main_model import live_main_model, model_now, named_model
from prometheus.providers.registry import ProviderRegistry
from prometheus.router.model_router import ModelRouter, load_router_config
from tests.test_gepa import BETTER, GOOD, ready_world, world  # noqa: F401 - the GEPA world fixtures

REPO = Path(__file__).resolve().parent.parent
MAIN = "served-27b"


class VllmStandIn:
    """An OpenAI-compatible server that refuses a model it does not serve, as vLLM does.

    ``served`` can be changed while it runs (the server was restarted on another model). ``asked`` is the model
    name of every chat request, in order, refused or not.
    """

    def __init__(self, served: list[str], replies: list[str] | None = None) -> None:
        self.served = list(served)
        self.replies = list(replies or [])
        self.asked: list[str] = []
        stand = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args: Any) -> None:  # noqa: D401 - quiet
                return

            def _json(self, status: int, body: dict[str, Any]) -> None:
                data = json.dumps(body).encode()
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def do_GET(self) -> None:  # noqa: N802
                if self.path != "/v1/models":
                    return self._json(404, {"detail": "Not Found"})
                self._json(200, {"object": "list", "data": [
                    {"id": m, "object": "model", "root": f"/models/{m}"} for m in stand.served]})

            def do_POST(self) -> None:  # noqa: N802
                if self.path != "/v1/chat/completions":
                    return self._json(404, {"detail": "Not Found"})
                request = json.loads(self.rfile.read(int(self.headers.get("Content-Length") or 0)))
                name = str(request.get("model") or "")
                stand.asked.append(name)
                if name and name not in stand.served:
                    return self._json(404, {"object": "error", "message": f"The model `{name}` does not exist.",
                                            "type": "NotFoundError", "param": None, "code": 404})
                model = name or stand.served[0]
                text = stand.replies.pop(0) if stand.replies else f"Summary written by {model}."
                chunks = [
                    {"id": "c1", "object": "chat.completion.chunk", "model": model,
                     "choices": [{"index": 0, "delta": {"role": "assistant", "content": text},
                                  "finish_reason": None}]},
                    {"id": "c1", "object": "chat.completion.chunk", "model": model,
                     "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]},
                    {"id": "c1", "object": "chat.completion.chunk", "model": model, "choices": [],
                     "usage": {"prompt_tokens": 20, "completion_tokens": 5, "total_tokens": 25}},
                ]
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.end_headers()
                for chunk in chunks:
                    self.wfile.write(f"data: {json.dumps(chunk)}\n\n".encode())
                self.wfile.write(b"data: [DONE]\n\n")

        self._httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self._httpd.server_address[1]}/v1"
        self._thread = threading.Thread(target=self._httpd.serve_forever, daemon=True)

    def __enter__(self) -> VllmStandIn:
        self._thread.start()
        return self

    def __exit__(self, *exc: object) -> None:
        self._httpd.shutdown()
        self._httpd.server_close()
        self._thread.join(timeout=5)


@pytest.fixture
def vllm() -> Iterator[VllmStandIn]:
    with VllmStandIn([MAIN]) as stand:
        yield stand


def _provider(stand: VllmStandIn, model: str = MAIN) -> Any:
    """The main provider as the daemon builds it for ``provider: vllm``."""
    return ProviderRegistry.create({"provider": "vllm", "base_url": stand.url, "model": model})


def _router(provider: Any, model: str = MAIN) -> ModelRouter:
    """The router the daemon builds: a primary turn is sent ``primary_model``."""
    return ModelRouter(load_router_config({}), primary_provider=provider, primary_adapter=None, primary_model=model)


def _engine(tmp_path: Path, provider: Any, main_model: Any, **config: Any) -> LCMEngine:
    cfg = CompactionConfig(fresh_tail_count=2, compaction_batch_size=2, **config)
    return LCMEngine(provider, config=cfg, db_path=tmp_path / "lcm.db", main_model=main_model)


def _talk(engine: LCMEngine, session: str, n: int, start: int = 0) -> None:
    for i in range(start, start + n):
        engine.ingest_sync(session, "user" if i % 2 == 0 else "assistant", f"message {i} about the release",
                           turn_index=i)


def _summaries(engine: LCMEngine, session: str) -> list[str]:
    return [node.summary_text for node in engine.summary_store.get_leaf_summaries(session)]


# ---------------------------------------------------------------------------
# The bug, on a server that refuses unknown names
# ---------------------------------------------------------------------------


async def test_the_old_literal_is_refused_by_the_server(vllm: VllmStandIn) -> None:
    """The control: what was sent before. Three attempts, three 404s, no summary."""
    summarizer = LCMSummarizer(_provider(vllm), model="default")
    with pytest.raises(RuntimeError) as failed:
        await summarizer.summarize_messages([MessagePart(role="user", content="hi", session_id="s")])
    assert vllm.asked == ["default"] * 3
    assert isinstance(failed.value.__cause__, httpx.HTTPStatusError)
    assert failed.value.__cause__.response.status_code == 404


async def test_compaction_sends_the_main_model(vllm: VllmStandIn, tmp_path: Path) -> None:
    provider = _provider(vllm)
    engine = _engine(tmp_path, provider, live_main_model(_router(provider), MAIN))
    _talk(engine, "s1", 6)

    result = await engine.maybe_compact("s1")

    assert result is not None and result.summaries_created == 2 and result.messages_compacted == 4
    assert vllm.asked == [MAIN, MAIN]
    assert _summaries(engine, "s1") == [f"Summary written by {MAIN}."] * 2
    engine.close()


async def test_the_summary_reads_the_main_model_at_each_call(vllm: VllmStandIn, tmp_path: Path) -> None:
    """The name is the router's primary at the time of the call, not the one the engine was built with. Nothing in
    the daemon changes the primary while it runs today (a new main model applies at the next start), so the test sets
    it by hand. A session moved to another model does not move the summaries: they stay on the main provider."""
    provider = _provider(vllm)
    router = _router(provider)
    engine = _engine(tmp_path, provider, live_main_model(router, MAIN))
    _talk(engine, "s1", 4)
    assert (await engine.compact("s1")).summaries_created == 1

    vllm.served = ["served-35b"]          # the server now serves another model; the old name is refused
    router.primary_model = "served-35b"   # set by hand: what a primary turn would now be sent
    router.set_override("s1", {"provider": "anthropic", "model": "claude-sonnet-5"}, persist=False)
    _talk(engine, "s1", 2, start=4)
    result = await engine.compact("s1")

    assert result.summaries_created == 1
    assert vllm.asked == [MAIN, "served-35b"]
    assert _summaries(engine, "s1")[-1] == "Summary written by served-35b."
    engine.close()


async def test_a_named_summary_model_wins(vllm: VllmStandIn, tmp_path: Path) -> None:
    vllm.served = [MAIN, "small-summarizer"]
    provider = _provider(vllm)
    engine = _engine(tmp_path, provider, live_main_model(_router(provider), MAIN), summary_model="small-summarizer")
    _talk(engine, "s1", 4)
    assert (await engine.compact("s1")).summaries_created == 1
    assert vllm.asked == ["small-summarizer"]
    engine.close()


@pytest.mark.parametrize("value", ["default", "", None])
async def test_summary_model_default_blank_or_null_means_the_main_model(
    vllm: VllmStandIn, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, value: str | None,
) -> None:
    """``context.summary_model: default`` (the old literal), blank or null in prometheus.yaml: the main model."""
    import yaml

    path = tmp_path / "prometheus.yaml"
    path.write_text(yaml.safe_dump({"context": {"summary_model": value}}), encoding="utf-8")
    monkeypatch.setattr(lcm_engine_mod, "_prometheus_yaml", lambda: path)
    provider = _provider(vllm)
    engine = LCMEngine(provider, db_path=tmp_path / "lcm.db", main_model=live_main_model(_router(provider), MAIN))
    assert engine._summarizer.model == MAIN
    engine.close()


def test_with_no_main_model_no_name_is_sent_and_the_provider_uses_its_own(tmp_path: Path) -> None:
    """A caller that passes no main model (the gym) sends ``""``: OpenAI-compatible providers then send their own
    model (``request.model or self._model``), never the word ``default``."""
    engine = LCMEngine(object(), config=CompactionConfig(), db_path=tmp_path / "lcm.db")  # type: ignore[arg-type]
    assert engine._summarizer.model == ""
    engine.close()


def test_named_model_and_live_main_model() -> None:
    assert [named_model(v) for v in (None, "", " ", "default", "qwen3.6-27b")] == ["", "", "", "", "qwen3.6-27b"]
    assert model_now(lambda: "a") == "a" and model_now("b") == "b" and model_now(None) == ""
    router = _router(object(), "m1")
    now = live_main_model(router, "boot-name")
    assert now() == "m1"
    router.primary_model = "m2"
    assert now() == "m2"
    assert live_main_model(None, "boot-name")() == "boot-name"


# ---------------------------------------------------------------------------
# The breaker tries again after a while
# ---------------------------------------------------------------------------


class _Clock:
    def __init__(self) -> None:
        self.now = 1000.0

    def __call__(self) -> float:
        return self.now


def _part() -> list[MessagePart]:
    return [MessagePart(role="user", content="hello", session_id="s")]


async def _fail_three_times(summarizer: LCMSummarizer) -> None:
    for _ in range(3):
        with pytest.raises(RuntimeError):
            await summarizer.summarize_messages(_part())


async def test_the_breaker_opens_then_lets_one_call_through_after_the_wait(vllm: VllmStandIn) -> None:
    clock = _Clock()
    summarizer = LCMSummarizer(_provider(vllm), model=lambda: "gone-model", retry_after_s=300, clock=clock)
    await _fail_three_times(summarizer)
    assert summarizer.circuit_open is True and len(vllm.asked) == 9

    clock.now += 299
    with pytest.raises(LCMCircuitBreakerOpen):
        await summarizer.summarize_messages(_part())
    assert len(vllm.asked) == 9   # refused here, the server was not asked

    clock.now += 1
    assert summarizer.circuit_open is False
    vllm.served = ["gone-model"]  # the server is back with that model
    assert await summarizer.summarize_messages(_part()) == "Summary written by gone-model."
    assert summarizer.circuit_open is False and summarizer._consecutive_failures == 0
    assert await summarizer.summarize_messages(_part())  # closed: no wait now
    assert len(vllm.asked) == 11


async def test_a_failed_try_opens_the_breaker_for_another_wait(vllm: VllmStandIn) -> None:
    clock = _Clock()
    summarizer = LCMSummarizer(_provider(vllm), model="gone-model", retry_after_s=300, clock=clock)
    await _fail_three_times(summarizer)

    clock.now += 300
    with pytest.raises(RuntimeError):     # the try: still refused by the server
        await summarizer.summarize_messages(_part())
    assert len(vllm.asked) == 12
    clock.now += 299                      # the wait counts from the failed try
    with pytest.raises(LCMCircuitBreakerOpen):
        await summarizer.summarize_messages(_part())
    clock.now += 1
    assert summarizer.circuit_open is False


async def test_only_one_call_tries_at_a_time() -> None:
    """Sessions compact concurrently: while the one try is under way, the others are refused, not sent."""

    class Gated:
        def __init__(self) -> None:
            self.calls = 0
            self.fail = True
            self.gate = asyncio.Event()

        async def stream_message(self, request: Any):  # noqa: ANN201
            self.calls += 1
            if self.fail:
                raise RuntimeError("down")
            await self.gate.wait()
            yield ApiTextDeltaEvent(text="back")

    provider = Gated()
    clock = _Clock()
    summarizer = LCMSummarizer(provider, model=MAIN, max_retries=0, retry_after_s=60, clock=clock)  # type: ignore[arg-type]
    await _fail_three_times(summarizer)
    provider.fail = False
    clock.now += 60

    first = asyncio.ensure_future(summarizer.summarize_messages(_part()))
    await asyncio.sleep(0)
    with pytest.raises(LCMCircuitBreakerOpen):
        await summarizer.summarize_messages(_part())
    provider.gate.set()
    assert await first == "back"
    assert provider.calls == 4 and summarizer.circuit_open is False


async def test_compaction_resumes_after_the_wait_without_a_restart(vllm: VllmStandIn, tmp_path: Path) -> None:
    """Through the real engine: three failed batches open the breaker, compaction stops; after the wait it runs."""
    provider = _provider(vllm)
    router = _router(provider, "not-served-yet")
    engine = _engine(tmp_path, provider, live_main_model(router, "not-served-yet"))
    clock = _Clock()
    engine._summarizer._clock = clock
    _talk(engine, "s1", 8)                 # 6 compactable: three batches, three failures

    result = await engine.compact("s1")
    assert result.summaries_created == 0 and engine._summarizer.circuit_open is True
    assert len(vllm.asked) == 9
    assert (await engine.compact("s1")).summaries_created == 0
    assert len(vllm.asked) == 9           # open: nothing sent

    vllm.served = ["not-served-yet"]
    clock.now += 300
    result = await engine.compact("s1")
    assert result.summaries_created == 3 and result.messages_compacted == 6
    assert engine._summarizer.circuit_open is False
    engine.close()


# ---------------------------------------------------------------------------
# GEPA: the same literal, the same fix
# ---------------------------------------------------------------------------


async def test_gepa_sends_the_main_model_for_the_template_default(vllm: VllmStandIn) -> None:
    from prometheus.learning.gepa import GEPAOptimizer

    provider = _provider(vllm)
    router = _router(provider)
    template = GEPAOptimizer(provider, provider_name="vllm", config={"gepa_model": "default"},
                             main_model=live_main_model(router, MAIN))
    assert await template._call_provider("write a variant") == f"Summary written by {MAIN}."
    router.primary_model = "served-35b"
    vllm.served = ["served-35b"]
    assert await template._call_provider("write a variant") == "Summary written by served-35b."

    named = GEPAOptimizer(provider, provider_name="vllm", config={"gepa_model": "x-not-served"},
                          main_model=live_main_model(router, MAIN))
    with pytest.raises(httpx.HTTPStatusError):   # a name in gepa_model is sent as it is
        await named._call_provider("write a variant")
    assert vllm.asked == [MAIN, "served-35b", "x-not-served"]


def test_a_gepa_cycle_on_vllm_records_the_model_that_wrote_the_variants(ready_world) -> None:  # noqa: F811
    with VllmStandIn([MAIN], replies=[GOOD, BETTER]) as stand:
        provider = _provider(stand)
        report = asyncio.run(ready_world.optimizer(
            provider=provider, provider_name="vllm", main_model=live_main_model(_router(provider), MAIN),
            config={"gepa_model": "default"},
        ).run_optimization_cycle())
        assert stand.asked == [MAIN, MAIN]
    assert report.proposed == 1
    [sidecar] = list(ready_world.proposals.glob("gepa-*.json"))
    assert json.loads(sidecar.read_text())["generator"]["model"] == MAIN


# ---------------------------------------------------------------------------
# Wiring: the daemon hands both the live main model; the teacher never carries the literal
# ---------------------------------------------------------------------------


def test_the_terminal_chat_passes_its_model() -> None:
    """``prometheus`` (the CLI chat) builds its engine with the model it chats with."""
    tree = ast.parse((REPO / "src" / "prometheus" / "__main__.py").read_text(encoding="utf-8"))
    calls = [n for n in ast.walk(tree)
             if isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id == "create_lcm_engine"]
    assert calls and all([getattr(a, "id", None) for a in c.args] == ["provider", "model_name"] for c in calls)
    [engine] = [n for n in ast.walk(tree)
                if isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id == "LCMEngine"]
    assert [(k.arg, getattr(k.value, "id", None)) for k in engine.keywords] == [("main_model", "main_model")]


@pytest.mark.parametrize("callee", ["LCMEngine", "GEPAOptimizer"])
def test_the_daemon_passes_the_live_main_model(callee: str) -> None:
    tree = ast.parse((REPO / "src" / "prometheus" / "daemon.py").read_text(encoding="utf-8"))
    calls = [n for n in ast.walk(tree)
             if isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id == callee]
    assert calls, f"no {callee}(...) in daemon.py"
    for call in calls:
        [value] = [k.value for k in call.keywords if k.arg == "main_model"]
        assert isinstance(value, ast.Call) and getattr(value.func, "id", "") == "live_main_model"
        assert [getattr(a, "id", None) for a in value.args] == ["model_router", "model_name"]


def test_the_teacher_skill_creator_never_gets_the_default_literal() -> None:
    from prometheus.escalation.teacher import TeacherEscalation

    class _Provider:
        async def stream_message(self, request: Any):  # noqa: ANN201
            raise AssertionError("the persist path makes no model call")
            yield  # pragma: no cover

    teacher = TeacherEscalation(teacher_model="claude-sonnet-5", provider=_Provider())  # type: ignore[arg-type]
    creator = teacher._ensure_skill_creator()
    assert creator is not None and creator._model == "claude-sonnet-5"

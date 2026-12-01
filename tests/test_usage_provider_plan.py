"""Each usage row records the provider and plan it went through, stamped at call time.

`GET /api/usage` gave one row per model with how it was paid for, but not WHICH provider or plan.
A client could only guess from today's `/api/providers/keys`, which is wrong for a model two
providers serve and for history after a plan change. So `subsystem_runs` gains `provider` and
`plan`, stamped by the envelope from the provider object the call actually used (the same object
`billing_mode` is stamped from), and the route reports them on every `models[]` row and
`billing_breakdown` segment.

The providers here are built by the real `ProviderRegistry.create`, so the stamp is read from the
object a real call would use. Their `stream_message` is replaced on the instance; nothing leaves the
process. Endpoints come from the committed plan list (`providers/plans.py`) or are `.invalid`.
"""

from __future__ import annotations

import asyncio
import json
import sqlite3

import pytest

from prometheus.engine.messages import ConversationMessage, TextBlock
from prometheus.engine.usage import UsageSnapshot
from prometheus.learning.llm_envelope import LLMCallEnvelope
from prometheus.providers.base import ApiMessageCompleteEvent, ApiMessageRequest, ApiTextDeltaEvent
from prometheus.providers.plans import CUSTOM_PLAN, WORKSPACE_PLAN, plan_by_id, workspace_endpoint
from prometheus.providers.registry import ProviderRegistry
from prometheus.telemetry.cost import provider_plan_stamp
from prometheus.telemetry.tracker import ToolCallTelemetry, set_telemetry_handle

pytest.importorskip("fastapi")
from fastapi.testclient import TestClient  # noqa: E402

from prometheus.web.server import create_app  # noqa: E402

# A placeholder, asserted never to reach the answer. Not a key for anything.
FAKE_KEY = "test-key-not-a-real-credential-0000"
CUSTOM_URL = "https://custom-endpoint.example.invalid/v1"


def _endpoint(service: str, plan: str) -> str:
    found = plan_by_id(service, plan)
    assert found is not None and found.endpoint, f"premise: {service}/{plan} is on the committed list"
    return found.endpoint


def _provider(name: str, *, base_url: str | None = None, model: str = "m", tokens: int = 100):
    cfg: dict = {"provider": name, "model": model}
    if name not in ("llama_cpp", "ollama"):
        cfg["api_key"] = FAKE_KEY
    if base_url is not None:
        cfg["base_url"] = base_url
    provider = ProviderRegistry.create(cfg)

    async def _stream(request):  # noqa: ANN001
        yield ApiTextDeltaEvent(text="ok")
        yield ApiMessageCompleteEvent(
            message=ConversationMessage(role="assistant", content=[TextBlock(text="ok")]),
            usage=UsageSnapshot(input_tokens=tokens, output_tokens=1), stop_reason="stop")

    provider.stream_message = _stream  # type: ignore[method-assign]
    return provider


def _call(tel, provider, model: str) -> None:
    """The call() path, as the curator and the memory extractor use it."""
    env = LLMCallEnvelope(subsystem="curator", telemetry=tel, on_failure="return_none")
    asyncio.run(env.call(provider=provider, model=model, prompt="p", operation="_call_model"))


def _stream(tel, provider, model: str) -> None:
    """The stream() path: the agent loop's rounds, a hosted override's and the fallback's alike."""
    env = LLMCallEnvelope(subsystem="agent_loop", telemetry=tel)

    async def _drain():
        request = ApiMessageRequest(model=model, messages=[ConversationMessage.from_user_text("hi")])
        async for _ in env.stream(provider=provider, request=request, operation="loop_round"):
            pass

    asyncio.run(_drain())


def _rows(tel):
    return tel._conn.execute(
        "SELECT model, billing_mode, provider, plan FROM subsystem_runs ORDER BY rowid").fetchall()


# ── stamping at call time ────────────────────────────────────────────────────


def test_a_metered_provider_is_stamped_with_its_service_id_and_no_plan(tmp_path):
    tel = ToolCallTelemetry(db_path=tmp_path / "t.db")
    _call(tel, _provider("anthropic", model="claude-haiku-4-5"), "claude-haiku-4-5")
    # The registry name is `anthropic`; the key card the phone shows is `claude`.
    assert _rows(tel) == [("claude-haiku-4-5", "metered", "claude", None)]


def test_a_subscription_plan_is_stamped_with_its_plan_id(tmp_path):
    tel = ToolCallTelemetry(db_path=tmp_path / "t.db")
    _call(tel, _provider("qwen", base_url=_endpoint("qwen", "token-plan")), "qwen3.8-max")
    assert _rows(tel) == [("qwen3.8-max", "subscription", "qwen", "token-plan")]


def test_a_local_backend_is_stamped_with_its_registry_name(tmp_path):
    tel = ToolCallTelemetry(db_path=tmp_path / "t.db")
    _call(tel, _provider("llama_cpp", base_url="http://localhost:8080"), "local.gguf")
    assert _rows(tel) == [("local.gguf", "local", "llama_cpp", None)]


def test_the_stream_path_stamps_too(tmp_path):
    """The agent loop's rounds go through stream(), not call(); a stamp on one only is the old asymmetry."""
    tel = ToolCallTelemetry(db_path=tmp_path / "t.db")
    _stream(tel, _provider("glm", base_url=_endpoint("glm", "coding-plan")), "glm-5.3")
    assert _rows(tel) == [("glm-5.3", "subscription", "glm", "coding-plan")]


def test_a_failed_call_is_stamped_too(tmp_path):
    tel = ToolCallTelemetry(db_path=tmp_path / "t.db")
    provider = _provider("qwen", base_url=_endpoint("qwen", "payg-intl"))

    async def _boom(request):  # noqa: ANN001
        raise RuntimeError("provider exploded")
        yield  # pragma: no cover

    provider.stream_message = _boom  # type: ignore[method-assign]
    _call(tel, provider, "qwen3.8-max")
    assert _rows(tel) == [("qwen3.8-max", "metered", "qwen", "payg-intl")]


def test_workspace_and_custom_endpoints_stamp_their_fixed_ids_never_the_host(tmp_path):
    ws_url = workspace_endpoint("my-workspace", "ap-southeast-1")
    tel = ToolCallTelemetry(db_path=tmp_path / "t.db")
    _call(tel, _provider("qwen", base_url=ws_url), "qwen3.8-max")
    _call(tel, _provider("qwen", base_url=CUSTOM_URL), "qwen3.8-max")
    plans = [r[3] for r in _rows(tel)]
    assert plans == [WORKSPACE_PLAN, CUSTOM_PLAN]
    stored = json.dumps(_rows(tel))
    assert "my-workspace" not in stored and "example.invalid" not in stored and "://" not in stored


def test_a_provider_that_names_nothing_stamps_nothing():
    class _Anon:
        _base_url = _endpoint("qwen", "token-plan")

    assert provider_plan_stamp(_Anon()) == (None, None)


def test_a_provider_without_a_readable_endpoint_gets_no_plan_rather_than_the_default():
    """`plan_for_endpoint("")` answers the default plan; with no endpoint that would be a guess."""
    class _NoUrl:
        provider_name = "qwen"

    assert provider_plan_stamp(_NoUrl()) == ("qwen", None)


def test_a_hostile_provider_costs_the_label_not_the_row(tmp_path):
    class _Hostile:
        @property
        def provider_name(self):
            raise RuntimeError("mid-reload")

        @property
        def _base_url(self):
            raise RuntimeError("mid-reload")

        async def stream_message(self, request):  # noqa: ANN001
            yield ApiTextDeltaEvent(text="ok")

    tel = ToolCallTelemetry(db_path=tmp_path / "t.db")
    _call(tel, _Hostile(), "m")
    assert [(r[2], r[3]) for r in _rows(tel)] == [(None, None)]


# ── the API ──────────────────────────────────────────────────────────────────

# The fields each shape had before provider and plan; a client that knows only these sees no change.
OLD_MODEL_KEYS = {
    "model", "runs", "input_tokens", "output_tokens", "cached_input_tokens", "cache_reported_runs",
    "first_seen", "last_seen", "billing", "billing_source", "billing_reason", "cost_usd", "billing_breakdown",
}
OLD_SEGMENT_KEYS = {
    "billing", "billing_source", "billing_reason", "runs", "input_tokens", "output_tokens", "cost_usd",
}


def _usage(tel, monkeypatch, *, qwen_url: str | None = None) -> dict:
    if qwen_url is not None:
        monkeypatch.setenv("QWEN_BASE_URL", qwen_url)
    set_telemetry_handle(tel)
    return TestClient(create_app({})).get("/api/usage").json()


def _model(body: dict, name: str) -> dict:
    return next(m for m in body["models"] if m["model"] == name)


def test_a_plan_change_between_calls_is_two_segments(tmp_path, monkeypatch):
    """History survives a plan change: the old plan's tokens stay on the old plan."""
    tel = ToolCallTelemetry(db_path=tmp_path / "t.db")
    _call(tel, _provider("qwen", base_url=_endpoint("qwen", "token-plan"), tokens=1_000), "qwen3.8-max")
    _call(tel, _provider("qwen", base_url=_endpoint("qwen", "payg-intl"), tokens=250), "qwen3.8-max")
    # Today's configuration says pay as you go; the first call must still read Token Plan.
    row = _model(_usage(tel, monkeypatch, qwen_url=_endpoint("qwen", "payg-intl")), "qwen3.8-max")

    segs = {b["plan"]: b for b in row["billing_breakdown"]}
    assert set(segs) == {"token-plan", "payg-intl"}
    assert segs["token-plan"]["input_tokens"] == 1_000 and segs["token-plan"]["billing"] == "subscription"
    assert segs["payg-intl"]["input_tokens"] == 250 and segs["payg-intl"]["billing"] == "metered"
    assert {b["provider"] for b in row["billing_breakdown"]} == {"qwen"}
    assert row["provider"] == "qwen", "every segment went through qwen"
    assert row["plan"] == "mixed"
    assert row["input_tokens"] == 1_250, "still one row per model, with the model's total"


def test_one_model_through_two_providers_is_two_segments_on_one_row(tmp_path, monkeypatch):
    """The case grouping by model alone gets wrong: same model, same billing mode, two providers."""
    tel = ToolCallTelemetry(db_path=tmp_path / "t.db")
    _call(tel, _provider("llama_cpp", base_url="http://localhost:8080", tokens=300), "shared.gguf")
    _call(tel, _provider("ollama", base_url="http://localhost:11434", tokens=200), "shared.gguf")
    body = _usage(tel, monkeypatch)
    rows = [m for m in body["models"] if m["model"] == "shared.gguf"]
    assert len(rows) == 1
    [row] = rows
    assert row["billing"] == "local", "the billing answer is unchanged by the provider split"
    assert row["provider"] == "mixed"
    by_provider = {b["provider"]: b["input_tokens"] for b in row["billing_breakdown"]}
    assert by_provider == {"llama_cpp": 300, "ollama": 200}


def test_a_single_provider_model_names_it_on_the_row(tmp_path, monkeypatch):
    tel = ToolCallTelemetry(db_path=tmp_path / "t.db")
    _call(tel, _provider("qwen", base_url=_endpoint("qwen", "token-plan")), "qwen3.8-max")
    row = _model(_usage(tel, monkeypatch), "qwen3.8-max")
    assert (row["provider"], row["plan"]) == ("qwen", "token-plan")
    [seg] = row["billing_breakdown"]
    assert (seg["provider"], seg["plan"]) == ("qwen", "token-plan")


def test_old_unstamped_rows_report_null(tmp_path, monkeypatch):
    tel = ToolCallTelemetry(db_path=tmp_path / "t.db")
    # What a writer from before the columns left behind: tokens, model, maybe a billing mode, no provider.
    tel.record_run("llm", "completion", "success", input_tokens=10, output_tokens=1, model="old-model",
                   billing_mode="metered")
    row = _model(_usage(tel, monkeypatch), "old-model")
    assert row["provider"] is None and row["plan"] is None
    [seg] = row["billing_breakdown"]
    assert seg["provider"] is None and seg["plan"] is None


def test_an_unstamped_segment_is_left_out_of_the_row_summary(tmp_path, monkeypatch):
    tel = ToolCallTelemetry(db_path=tmp_path / "t.db")
    tel.record_run("llm", "completion", "success", input_tokens=10, output_tokens=1, model="claude-haiku-4-5",
                   billing_mode="metered")
    _call(tel, _provider("anthropic", model="claude-haiku-4-5"), "claude-haiku-4-5")
    row = _model(_usage(tel, monkeypatch), "claude-haiku-4-5")
    assert row["billing"] == "metered"
    # Older (unstamped) rows do not drag every model to "mixed" after an upgrade; their segment still says null.
    assert row["provider"] == "claude"
    assert {b["provider"] for b in row["billing_breakdown"]} == {None, "claude"}


def test_the_shape_is_additive(tmp_path, monkeypatch):
    tel = ToolCallTelemetry(db_path=tmp_path / "t.db")
    _call(tel, _provider("qwen", base_url=_endpoint("qwen", "token-plan")), "qwen3.8-max")
    tel.record_run("llm", "completion", "success", input_tokens=10, output_tokens=1, model="old-model")
    body = _usage(tel, monkeypatch)
    assert set(body) >= {"tracking_since", "window_days", "totals", "coverage", "models", "daily"}
    for row in body["models"]:
        assert set(row) == OLD_MODEL_KEYS | {"provider", "plan"}
        for seg in row["billing_breakdown"]:
            assert set(seg) == OLD_SEGMENT_KEYS | {"provider", "plan"}
    qwen = _model(body, "qwen3.8-max")
    # The old fields keep their meaning: subscription tokens are never a dollar figure.
    assert qwen["billing"] == "subscription" and qwen["cost_usd"] is None
    assert qwen["billing_source"] == "recorded"


def test_no_host_url_or_key_in_the_answer(tmp_path, monkeypatch):
    tel = ToolCallTelemetry(db_path=tmp_path / "t.db")
    urls = [
        _endpoint("qwen", "token-plan"), _endpoint("glm", "coding-plan"), CUSTOM_URL,
        workspace_endpoint("my-workspace", "ap-southeast-1"),
    ]
    for url in urls:
        _call(tel, _provider("qwen" if "z.ai" not in url else "glm", base_url=url), "some-model")
    _call(tel, _provider("anthropic", model="claude-haiku-4-5"), "claude-haiku-4-5")
    set_telemetry_handle(tel)
    text = TestClient(create_app({})).get("/api/usage").text
    assert FAKE_KEY not in text
    assert "://" not in text
    for url in urls:
        host = url.split("//", 1)[1].split("/", 1)[0]
        assert host not in text, f"{host} reached the answer"
    assert "my-workspace" not in text


def test_the_capability_is_advertised():
    from prometheus.web.ws_server import WebSocketBridge

    assert "usage_provider" in WebSocketBridge(loop_context=object(), config={})._server_capabilities()


# ── the migration ────────────────────────────────────────────────────────────


def _columns(db) -> list[str]:
    con = sqlite3.connect(db)
    try:
        return [r[1] for r in con.execute("PRAGMA table_info(subsystem_runs)")]
    finally:
        con.close()


def test_the_migration_adds_the_columns_to_an_existing_db_and_is_idempotent(tmp_path):
    db = tmp_path / "t.db"
    # A telemetry.db as the previous build left it: billing columns, no provider or plan, one row.
    first = ToolCallTelemetry(db_path=db)
    first.close()
    con = sqlite3.connect(db)
    con.execute("ALTER TABLE subsystem_runs DROP COLUMN provider")
    con.execute("ALTER TABLE subsystem_runs DROP COLUMN plan")
    con.execute(
        "INSERT INTO subsystem_runs (id, timestamp, subsystem, outcome, input_tokens, output_tokens, model, "
        "billing_mode) VALUES ('old1', 1.0, 'agent_loop', 'success', 10, 1, 'old-model', 'metered')")
    con.commit()
    con.close()
    before = _columns(db)
    assert "provider" not in before and "plan" not in before, "premise: the columns are gone"

    tel = ToolCallTelemetry(db_path=db)
    cols = _columns(db)
    assert cols[-2:] == ["provider", "plan"], cols
    assert tel._conn.execute(
        "SELECT provider, plan FROM subsystem_runs WHERE id = 'old1'").fetchone() == (None, None)
    version = tel._read_stored_schema_version()
    tel.close()

    again = ToolCallTelemetry(db_path=db)
    assert _columns(db) == cols, "a second open changed the schema"
    assert again._read_stored_schema_version() == version, "an additive column bumped the schema version"
    again.close()


def test_an_openai_provider_on_a_third_party_host_keeps_its_registry_name(tmp_path, monkeypatch):
    tel = ToolCallTelemetry(db_path=tmp_path / "t.db")
    _call(tel, _provider("openai", base_url="https://llm.example.net/v1", model="m-third"), "m-third")
    _call(tel, _provider("openai", model="m-native"), "m-native")
    body = _usage(tel, monkeypatch)
    assert _model(body, "m-third")["provider"] == "openai"     # not joined to the gpt key card it did not pay through
    assert _model(body, "m-native")["provider"] == "gpt"


def test_splitting_by_provider_keeps_each_models_totals_and_reason(tmp_path, monkeypatch):
    tel = ToolCallTelemetry(db_path=tmp_path / "t.db")
    _call(tel, _provider("qwen", base_url=_endpoint("qwen", "token-plan"), model="shared", tokens=70), "shared")
    _call(tel, _provider("openai", base_url="https://llm.example.net/v1", model="shared", tokens=30), "shared")
    row = _model(_usage(tel, monkeypatch), "shared")
    assert row["input_tokens"] == 100 and row["output_tokens"] == 2
    assert sum(b["input_tokens"] for b in row["billing_breakdown"]) == 100
    assert len(row["billing_breakdown"]) == 2 and row["provider"] == "mixed"
    if row["billing"] == "mixed":
        n = len({b["billing"] for b in row["billing_breakdown"]})
        assert row["billing_reason"].startswith(f"{n} billing periods")

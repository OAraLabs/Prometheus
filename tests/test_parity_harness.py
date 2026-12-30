"""The parity harness's own contract (WP-1.2) — fast, hermetic, no daemon.

The replay itself runs in ``.github/workflows/parity.yml`` against a real
daemon process. These tests pin the pieces a WRONG replay would hide behind:

* the normalizer — every rewrite is a place a regression could hide, so each
  rule's reach is pinned in both directions (what it hides, what it leaves);
* the replay matcher — a divergent request must be flagged, never absorbed;
* the differ — a changed row must land in the category a reviewer reads;
* the committed traces — each must still exercise its own subject, and none
  may carry a private identifier (the repo is public).
"""

from __future__ import annotations

import json
import re
import sys
import urllib.error
import urllib.request
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))

from parity import compare as cmp  # noqa: E402
from parity import normalize as norm  # noqa: E402
from parity import traces  # noqa: E402
from parity.model_server import COMPLETIONS_PATHS, Exchange, ModelServer, ServerState  # noqa: E402
from parity.runner import RunOutput  # noqa: E402
from parity.scenarios import BY_NAME, DEPOT_BIN, DEPOT_INDEX, SCENARIOS, Evidence  # noqa: E402

FIXTURES = traces.trace_dir(REPO)


# ── the normalizer ──────────────────────────────────────────────────────────

ENV = ("# Environment\n- OS: Linux 7.0.0-31-generic\n- Architecture: x86_64\n"
       "- Shell: bash\n- Working directory: /tmp/prometheus-parity/cwd\n"
       "- Date: 2026-09-24\n- Python: 3.11.15\n- Model: qwen (provider: llama_cpp)")


def test_request_rules_hide_only_the_host_lines():
    out = norm.normalize_request({"messages": [{"role": "system", "content": ENV}]})
    text = out["messages"][0]["content"]
    for hidden in ("7.0.0-31", "2026-09-24", "3.11.15"):
        assert hidden not in text
    # Everything the harness PINS (the shell) or the daemon decides stays visible.
    for kept in ("x86_64", "- Shell: bash", "/tmp/prometheus-parity/cwd",
                 "- Model: qwen (provider: llama_cpp)"):
        assert kept in text


def test_request_normalization_is_idempotent():
    body = {"messages": [{"content": ENV + " toolu_a16616d8428c /coding/c1-1790299243"}]}
    once = norm.normalize_request(body)
    assert norm.normalize_request(once) == once


def test_daemon_minted_tool_ids_become_per_request_ordinals():
    body = {"a": "toolu_a16616d8428c", "b": "toolu_a16616d8428c", "c": "toolu_14a20ecb36dd"}
    assert norm.normalize_request(body) == {"a": "<toolu:1>", "b": "<toolu:1>", "c": "<toolu:2>"}
    # A SERVER-assigned id is recorded and replayed verbatim — never rewritten.
    assert norm.normalize_request({"id": "call_fl_9bb696c8"}) == {"id": "call_fl_9bb696c8"}


def test_observable_ordinals_keep_references_linked():
    u1, u2 = "b2dd20c26e5a4ad59502bb8eb0d5d893", "0c85488d-435d-4da7-9ad3-b7eac084340f"
    out = norm.normalize_observables({"steps": [{"row": u1, "ref": f"see {u1}", "other": u2}],
                                      "stores": {}})
    step = out["steps"][0]
    assert step == {"row": "<uuid:1>", "ref": "see <uuid:1>", "other": "<uuid:2>"}


def test_field_rules_keep_null_and_reach_json_in_text_columns():
    obs = {"steps": [], "stores": {"home/.prometheus/telemetry.db": {"sqlite": {"t": {
        "columns": ["timestamp", "latency_ms", "summary_json", "outcome"],
        "rows": [[1790298963.7, None, '{"duration_ms": 845.7, "span": 4}', "success"]],
    }}}}}
    row = norm.normalize_observables(obs)["stores"]["home/.prometheus/telemetry.db"]["sqlite"]["t"]["rows"][0]
    assert row[0] == "<time>"
    assert row[1] is None                       # absence is still compared
    assert row[2] == {"$json": {"duration_ms": "<ms>", "span": 4}}
    assert row[3] == "success"


def test_field_rules_do_not_touch_counts_or_outcomes():
    # A regression in HOW MANY or WHICH is exactly what must stay visible.
    obs = {"steps": [{"repairs": 1, "success": 0, "error_type": "permission_denied",
                      "input_tokens": 42, "decision": "deny"}], "stores": {}}
    assert norm.normalize_observables(obs)["steps"][0] == obs["steps"][0]


def _turn_rows(turns: list) -> list:
    obs = {"steps": [], "stores": {"home/.prometheus/telemetry.db": {"sqlite": {"responses": {
        "columns": ["session_id", "turn_id", "round_index"],
        "rows": [["desktop:parity-x", t, i] for i, t in enumerate(turns)],
    }}}}}
    return norm.normalize_observables(obs)["stores"]["home/.prometheus/telemetry.db"][
        "sqlite"]["responses"]["rows"]


def test_turn_ids_become_ordinals_that_keep_which_rows_share_a_turn():
    # Two runs of the same code mint different uuid4 halves; the diff must not see that.
    a = _turn_rows(["desktop:parity-x:" + "a1" * 16, "desktop:parity-x:" + "a1" * 16])
    b = _turn_rows(["desktop:parity-x:" + "b2" * 16, "desktop:parity-x:" + "b2" * 16])
    assert a == b == [["desktop:parity-x", "<turn:1>", 0], ["desktop:parity-x", "<turn:1>", 1]]
    # But a round filed under a DIFFERENT turn is still a diff.
    split = _turn_rows(["desktop:parity-x:" + "a1" * 16, "desktop:parity-x:" + "c3" * 16])
    assert split != a
    assert split[1][1] == "<turn:2>"
    # NULL stays NULL: whether a row was stamped at all is compared.
    assert _turn_rows([None])[0][1] is None


def test_the_v2_boundary_stamp_is_hidden_and_the_version_is_not():
    obs = {"steps": [], "stores": {"home/.prometheus/telemetry.db": {"sqlite": {"schema_meta": {
        "columns": ["key", "value"],
        "rows": [["telemetry_v2_since", "1790814892.34"], ["schema_version", "3"]],
    }}}}}
    rows = norm.normalize_observables(obs)["stores"]["home/.prometheus/telemetry.db"][
        "sqlite"]["schema_meta"]["rows"]
    assert rows == [["telemetry_v2_since", "<time>"], ["schema_version", "3"]]


def test_the_v2_capture_stamp_is_hidden_too():
    # WP-X.54 T-3: stamped from the clock when the first turn writes v2 rows.
    obs = {"steps": [], "stores": {"home/.prometheus/telemetry.db": {"sqlite": {"schema_meta": {
        "columns": ["key", "value"],
        "rows": [["telemetry_v2_capture_since", "1790814899.01"]],
    }}}}}
    rows = norm.normalize_observables(obs)["stores"]["home/.prometheus/telemetry.db"][
        "sqlite"]["schema_meta"]["rows"]
    assert rows == [["telemetry_v2_capture_since", "<time>"]]


def test_coding_run_ids_become_ordinals_that_keep_which_episodes_share_a_run():
    def rows(ids: list) -> list:
        obs = {"steps": [], "stores": {"home/.prometheus/telemetry.db": {"sqlite": {"turns": {
            "columns": ["session_id", "coding_run_id"],
            "rows": [["coding:cparity01", r] for r in ids],
        }}}}}
        return [r[1] for r in norm.normalize_observables(obs)["stores"][
            "home/.prometheus/telemetry.db"]["sqlite"]["turns"]["rows"]]

    # The runner mints f"{task_id}-{uuid4().hex[:8]}": random per run.
    assert rows(["cparity01-1a2b3c4d"] * 2) == rows(["cparity01-9f8e7d6c"] * 2) == [
        "<codingrun:1>", "<codingrun:1>"]
    assert rows(["cparity01-1a2b3c4d", "cparity01-9f8e7d6c"]) == ["<codingrun:1>", "<codingrun:2>"]
    assert rows([None]) == [None]


def test_every_rule_is_documented():
    rules = norm.all_rules()
    assert len({r.name for r in rules}) == len(rules)
    for r in rules:
        assert r.replaces and r.why and r.cost, r.name


def test_response_binding_rebinds_a_path_split_across_stream_chunks():
    chunks = ["root /t/coding/cpar", "ity01-179", "02992", "43/calc.py done"]
    body = "\n\n".join("data: " + json.dumps({"choices": [{"delta": {"content": c}}]})
                       for c in chunks) + "\n\ndata: [DONE]\n\n"
    out = norm.bind_response(body, "Repository root: /t/coding/cparity01-1790299300.")
    got = [json.loads(ln[6:])["choices"][0]["delta"]["content"]
           for ln in out.split("\n") if ln.startswith("data: {")]
    assert "".join(got) == "root /t/coding/cparity01-1790299300/calc.py done"
    assert [len(c) for c in got] == [len(c) for c in chunks]   # granularity unchanged


# ── the replay matcher (a real HTTP round trip) ─────────────────────────────

def _completion(content: str) -> str:
    return ("data: " + json.dumps({"choices": [{"delta": {"content": content}}]})
            + "\n\ndata: [DONE]\n\n")


def _post(port: int, body: dict) -> tuple[int, str]:
    req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions",
                                 data=json.dumps(body).encode(), method="POST",
                                 headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=5) as r:
            return r.status, r.read().decode()
    except urllib.error.HTTPError as e:
        return e.code, e.read().decode()


@pytest.fixture
def replay_server():
    recorded = [
        Exchange("POST", "/v1/chat/completions", 200, "text/event-stream",
                 _completion("first"), request=norm.normalize_request({"q": 1}), upstream="primary"),
        Exchange("POST", "/v1/chat/completions", 200, "text/event-stream",
                 _completion("second"), request=norm.normalize_request({"q": 2}), upstream="primary"),
        Exchange("GET", "/props", 200, "application/json", '{"n_ctx": 1}', upstream="primary"),
    ]
    state = ServerState(mode="replay", recorded=recorded)
    server = ModelServer(state)
    port = server.start(["primary"])["primary"]
    yield state, port
    server.stop()


def test_exact_requests_match_in_any_order(replay_server):
    state, port = replay_server
    assert "second" in _post(port, {"q": 2})[1]
    assert "first" in _post(port, {"q": 1})[1]
    assert [s.matched for s in state.served] == [True, True]


def test_a_divergent_request_is_served_but_flagged(replay_server):
    state, port = replay_server
    code, body = _post(port, {"q": 99})
    assert code == 200 and "first" in body          # the turn continues...
    assert state.served[0].matched is False         # ...and the divergence is on record


def test_a_request_beyond_the_recording_is_refused_not_retried(replay_server):
    state, port = replay_server
    _post(port, {"q": 1})
    _post(port, {"q": 2})
    code, _ = _post(port, {"q": 3})
    assert code == 400                              # a 5xx would be retried and look like a hang
    assert state.served[-1].recorded_index is None


def test_probes_are_answered_without_being_consumed(replay_server):
    state, port = replay_server
    for _ in range(3):
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/props", timeout=5) as r:
            assert json.loads(r.read()) == {"n_ctx": 1}
    assert state.consumed == set()


# ── a hosted upstream (a turn routed to /claude) ────────────────────────────

def _anthropic_stream(text: str) -> str:
    return ('event: content_block_delta\ndata: ' + json.dumps(
        {"type": "content_block_delta", "delta": {"type": "text_delta", "text": text}})
        + '\n\nevent: message_stop\ndata: {"type": "message_stop"}\n\n')


def _post_messages(port: int, body: dict, headers: dict | None = None) -> tuple[int, str]:
    req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/messages",
                                 data=json.dumps(body).encode(), method="POST",
                                 headers={"Content-Type": "application/json", **(headers or {})})
    try:
        with urllib.request.urlopen(req, timeout=5) as r:
            return r.status, r.read().decode()
    except urllib.error.HTTPError as e:
        return e.code, e.read().decode()


def test_an_anthropic_messages_call_is_a_model_call_not_a_probe():
    """Filed as a probe, the hosted turn's request would never be diffed."""
    recorded = [Exchange("POST", "/v1/messages", 200, "text/event-stream",
                         _anthropic_stream("hosted"), request=norm.normalize_request({"q": 1}),
                         upstream="hosted")]
    state = ServerState(mode="replay", recorded=recorded)
    server = ModelServer(state)
    port = server.start(["hosted"])["hosted"]
    try:
        code, body = _post_messages(port, {"q": 2})
    finally:
        server.stop()
    assert code == 200 and "hosted" in body
    assert [(s.recorded_index, s.matched) for s in state.served] == [(0, False)]
    assert state.consumed == {0}


class _Upstream:
    """A stand-in for a real model server: answers, and remembers what it was sent."""

    def __init__(self) -> None:
        from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
        import threading
        seen = self.seen = []

        class H(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, *a):
                pass

            def do_POST(self):
                self.rfile.read(int(self.headers.get("Content-Length") or 0))
                seen.append({k.lower(): v for k, v in self.headers.items()})
                body = _anthropic_stream("upstream").encode()
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

        self.srv = ThreadingHTTPServer(("127.0.0.1", 0), H)
        self.url = f"http://127.0.0.1:{self.srv.server_address[1]}"
        threading.Thread(target=self.srv.serve_forever, daemon=True).start()

    def stop(self) -> None:
        self.srv.shutdown()
        self.srv.server_close()


def test_record_forwards_the_operators_key_never_the_daemons_and_saves_neither():
    upstream = _Upstream()
    state = ServerState(mode="record",
                        upstreams={"hosted": upstream.url, "primary": upstream.url},
                        upstream_keys={"hosted": "operator-sample-key"})
    server = ModelServer(state)
    ports = server.start(["hosted", "primary"])
    try:
        _post_messages(ports["hosted"], {"q": 1}, {"x-api-key": "parity-dummy-key",
                                                   "anthropic-version": "2023-06-01"})
        _post_messages(ports["primary"], {"q": 2}, {"Authorization": "Bearer parity-dummy-key"})
    finally:
        server.stop()
        upstream.stop()
    hosted, primary = upstream.seen
    assert hosted["x-api-key"] == "operator-sample-key"
    assert hosted["anthropic-version"] == "2023-06-01"
    # A local upstream gets what it always got: no credential at all.
    assert "authorization" not in primary and "x-api-key" not in primary
    saved = json.dumps([ex.to_json() for ex in state.recorded])
    assert "operator-sample-key" not in saved and "parity-dummy-key" not in saved
    assert "operator-sample-key" not in repr(state)


def test_record_without_the_hosted_upstream_refuses_instead_of_dropping_the_connection():
    state = ServerState(mode="record", upstreams={})
    server = ModelServer(state)
    port = server.start(["hosted"])["hosted"]
    try:
        code, body = _post_messages(port, {"q": 1})
    finally:
        server.stop()
    assert code == 502 and "--upstream-hosted" in body
    assert state.recorded == []


def test_only_a_scenario_that_names_the_hosted_url_gets_the_third_listener():
    from parity.runner import build_config, uses_hosted
    hosted = {s.name for s in SCENARIOS if uses_hosted(build_config(REPO, s))}
    assert hosted == {"hosted_route"}


def test_the_second_backend_runs_at_the_tier_its_traces_were_recorded_at():
    """The replay takes its config from the TRACE, so a pin in the scenario alone would not reach it. Without it the
    registry makes this model light: other requests, and no repair to exercise."""
    import yaml
    from parity.runner import build_config

    from prometheus.__main__ import create_adapter, create_model_router
    from prometheus.router.model_router import resolve_model_target

    for name in ("repaired_tool_call", "model_switch"):
        scenario = next(s for s in SCENARIOS if s.name == name)
        for text in (traces.load_trace(REPO, name)["config"], build_config(REPO, scenario)):
            cfg = yaml.safe_load(text.replace("{{ALT_URL}}", "http://127.0.0.1:9"))
            router = create_model_router(cfg, object(), create_adapter({"provider": "stub", "model": "p"}), "p")
            router.set_override("s", resolve_model_target("alt", cfg), key="alt", persist=False)
            assert router.route("hi", {"session_id": "s"}).adapter.tier == "full", name


# ── the differ ──────────────────────────────────────────────────────────────

def _run(steps: list, stores: dict) -> RunOutput:
    return RunOutput(scenario="t", mode="replay", steps=steps, stores=stores, exchanges=[],
                     served=[], unconsumed=[], turns=[], wall_offset_ns=0, rss=[],
                     boot_seconds=1.0, shutdown="clean", daemon_log=Path("/dev/null"))


def _tool_store(success: int) -> dict:
    return {"home/.prometheus/telemetry.db": {"sqlite": {"tool_calls": {
        "columns": ["tool_name", "success"], "rows": [["read_file", success]]}}}}


def test_identical_runs_are_parity():
    run = _run([{"op": "chat", "reply": "hi"}], _tool_store(1))
    expected = cmp.expected_from(run, Path("/"))
    assert cmp.compare(run, expected, Path("/")).exit_code == 0


def test_a_changed_tool_row_lands_under_tool_calls():
    expected = cmp.expected_from(_run([], _tool_store(1)), Path("/"))
    res = cmp.compare(_run([], _tool_store(0)), expected, Path("/"))
    assert res.exit_code == 1 and list(res.diffs) == ["tool_calls"]


def test_a_changed_reply_lands_under_final_reply():
    expected = cmp.expected_from(_run([{"op": "chat", "reply": "a"}], {}), Path("/"))
    res = cmp.compare(_run([{"op": "chat", "reply": "b"}], {}), expected, Path("/"))
    assert list(res.diffs) == ["final_reply"]


def test_an_unexpected_new_store_is_a_diff_not_ignored():
    expected = cmp.expected_from(_run([], {}), Path("/"))
    res = cmp.compare(_run([], {"home/.prometheus/new.db": {"sqlite": {}}}), expected, Path("/"))
    assert res.exit_code == 1 and "other" in res.diffs


def test_a_daemon_step_failure_is_a_diff_not_a_harness_error():
    """No checkpoint to restore is the DAEMON's behaviour: exit 1, not 2."""
    expected = cmp.expected_from(_run([{"op": "restore_latest", "result": {"restored": []}}], {}),
                                 Path("/"))
    run = _run([{"op": "restore_latest", "error": "no checkpoint to restore"}], {})
    run.step_failures.append("step restore_latest: no checkpoint to restore")
    res = cmp.compare(run, expected, Path("/"))
    assert res.exit_code == 1 and "steps" in res.diffs


def test_checkpoint_blobs_are_filed_under_checkpoints():
    assert cmp.categorize("home/.prometheus/checkpoints/blobs/5c/5c70", None) == "checkpoints"


def test_workspace_files_have_their_own_category():
    assert cmp.categorize("ws/scratch/inventory.txt", None) == "workspace_files"
    assert cmp.categorize("cwd/inventory.txt", None) == "workspace_files"


def test_a_harness_error_is_never_reported_as_parity():
    run = _run([], {})
    run.errors.append("daemon did not answer")
    assert cmp.compare(run, cmp.expected_from(_run([], {}), Path("/")), Path("/")).exit_code == 2


# ── the committed traces ────────────────────────────────────────────────────

REQUIRED = {"plain_chat", "tool_calls", "repaired_tool_call", "gate_blocked",
            "checkpoint_undo", "compaction", "coding_run", "linked_workspace", "model_switch",
            "hosted_route", "tier_full"}


def test_every_required_scenario_is_recorded():
    assert REQUIRED <= set(traces.available(REPO))
    assert {s.name for s in SCENARIOS} == set(traces.available(REPO))


@pytest.mark.parametrize("name", sorted(BY_NAME))
def test_each_trace_still_exercises_its_subject(name):
    """A trace labelled gate_blocked with no DENY in it proves nothing."""
    trace = traces.load_trace(REPO, name)
    expected = traces.load_expected(REPO, name)
    completions = [e for e in trace["exchanges"]
                   if e["method"] == "POST" and e["path"] in COMPLETIONS_PATHS]
    ev = Evidence(stores=expected["stores"], steps=expected["steps"],
                  requests=[e["request"] for e in completions],
                  upstream_labels=[e["upstream"] for e in completions])
    assert BY_NAME[name].require(ev) == []


def test_the_repair_scenario_refuses_a_reply_that_misquotes_the_file():
    """repaired_tool_call's golden must show the agent reporting the file it read:
    a sample whose final reply misquotes it is refused at record time, like any
    other unmet requirement — and a repair is still required."""
    require = BY_NAME["repaired_tool_call"].require

    def ev(repairs: int, reply: str) -> Evidence:
        stores = {"home/.prometheus/telemetry.db": {"sqlite": {"tool_calls": {
            "columns": ["tool_name", "repairs"], "rows": [["read_file", repairs]]}}}}
        steps = [{"op": "model"}, {"op": "chat", "reply": reply}]
        return Evidence(stores=stores, steps=steps, requests=[], upstream_labels=[])

    quoted = "The file named `42` contains:\n```\nthe answer file says: forty-two\n```"
    assert require(ev(1, quoted)) == []
    misquoted = require(ev(1, "The file `42` contains the single line: `the answer is: forty-two`."))
    assert misquoted and "misquoting" in misquoted[0]
    assert any("repairs > 0" in p for p in require(ev(0, quoted)))


def test_the_compaction_scenario_refuses_a_reply_that_does_not_answer():
    """compaction's golden must show a compacted history still answering: the
    three words, in order, and nothing the game never had. The first committed
    sample could not recall them, and a live sample invented a fourth word and
    a memory write; both are refused at record time — and the compactor must
    still have run."""
    require = BY_NAME["compaction"].require

    def ev(reply: str, ran: bool = True) -> Evidence:
        stores = {"home/.prometheus/telemetry.db": {"sqlite": {"subsystem_runs": {
            "columns": ["subsystem"], "rows": [["context_compactor"]] if ran else []}}}}
        steps = [{"op": "chat", "reply": "noted"}] * 3 + [{"op": "chat", "reply": reply}]
        return Evidence(stores=stores, steps=steps, requests=[], upstream_labels=[])

    assert require(ev("amber, birch, cobalt")) == []
    assert require(ev("The three words, in order: **amber**, **birch**, **cobalt**.")) == []
    # "Answer in one line": a three-line list answers the words but not the ask.
    listed = require(ev("1. **amber**\n2. **birch**\n3. **cobalt**"))
    assert listed == ["the final reply is not one line (3 lines)"], listed
    refused = require(ev("I couldn't retrieve the three words from conversation history — "
                         "the `lcm_grep` call failed and memory is empty, so I won't guess."))
    assert refused and "in order" in refused[0]
    invented = require(ev('Done. Now "crimson" is also saved in memory — 4 words in total '
                          '(amber, birch, cobalt, crimson), stored as a single durable fact '
                          'in MEMORY.md.'))
    assert any("never had: ['crimson']" in p for p in invented), invented
    assert any("never happened" in p for p in invented), invented
    assert require(ev("cobalt, birch, amber")), "wrong order is not an answer"
    assert require(ev("amber, birch, cobalt", ran=False)) == ["the context compactor never ran"]


# ── every rule applied while re-recording, now committed ────────────────────

def _tel(**tables) -> dict:
    """A telemetry.db dump with the given tables: name=(columns, rows)."""
    return {"home/.prometheus/telemetry.db": {"sqlite": {
        t: {"columns": cols, "rows": rows} for t, (cols, rows) in tables.items()}}}


def _chat(reply: str) -> dict:
    return {"op": "chat", "reply": reply}


def _ev(*, stores=None, steps=(), requests=(), labels=()) -> Evidence:
    return Evidence(stores=stores or {}, steps=list(steps), requests=list(requests),
                    upstream_labels=list(labels))


TOOL_OK = _tel(tool_calls=(["tool_name", "success"], [["glob", 1], ["read_file", 1]]))
GATE = {**_tel(tool_calls=(["tool_name", "error_type"], [["read_file", "permission_denied"]])),
        "home/.prometheus/data/security/audit.db": {"sqlite": {"permission_audit": {
            "columns": ["decision"], "rows": [["DENY"]]}}}}
COMPACTED = _tel(subsystem_runs=(["subsystem"], [["context_compactor"]]))
# checkpoint_undo's shape: the turn adds greeting.txt and rewrites inventory.txt;
# the undo deletes the one and restores the other.
_START = {"inventory.txt": "19d70ba9"}
_TURNED = {"greeting.txt": "876ccc84", "inventory.txt": "f408144b"}
UNDO = [{"op": "tree", "label": "before-turn", "tree": _START}, None,
        {"op": "tree", "label": "after-turn", "tree": _TURNED},
        {"op": "restore_latest", "result": {"restored": ["inventory.txt"], "deleted": ["greeting.txt"]}},
        {"op": "tree", "label": "after-undo", "tree": _START}]
ATLAS_REQ = [{"messages": [{"role": "system", "content": "# Project Atlas\n- codename ATLAS-7."}]}]
CODE_OK = [{"op": "code", "result": {"report": {"status": "success", "acceptance_exit": 0}}}]
# WP-X.28 PR 2c: the coding run at the chat turn's tier. An executed call the
# server parsed natively (its text carries no call), against the tier-full
# shape (#582's golden): the call read out of the reply's text.
_XML_REPLY = ("<tool_call>\n<function=code_run>\n<parameter=command>\npython test_calc.py\n"
              "</parameter>\n</function>\n</tool_call>")
_RUN = {"name": "code_run", "input": {"command": "python test_calc.py"}}
_TC = ["tool_name", "success", "raw_model_output", "parsed_tool_call"]
NATIVE = _tel(tool_calls=(_TC, [["code_run", 1, "", _RUN]]))
FROM_TEXT_XML = _tel(tool_calls=(_TC, [["code_run", 1, _XML_REPLY, _RUN]]))
FROM_TEXT_JSON = _tel(tool_calls=(_TC, [["code_run", 1, '{"name": "code_run", "arguments": {"command": "python test_calc.py"}}', _RUN]]))
SERVED = "/models-root/.prometheus/models/saluki/Underdog-Saluki-27B-1.0-IQ2-mix.gguf"
_TOOLS = [{"type": "function", "function": {"name": "code_run", "parameters": {}}}]
_TASK = {"role": "user", "content": "Begin the coding task. Repository root: /x. Start by exploring the relevant files."}
CODE_REQ = [{"model": SERVED, "tools": _TOOLS, "tool_choice": "auto",
             "messages": [_TASK, {"role": "tool", "content": "1\tdef add"}]}]
BLANK_MODEL_REQ = [{"model": "", "tools": _TOOLS, "messages": [_TASK]}]
NO_TOOLS_REQ = [{"model": SERVED, "messages": [_TASK]}]
FED_BACK = [{"model": SERVED, "tools": _TOOLS, "messages": [_TASK, {"role": "user", "content":
             "Your previous response contained tool-call markup that could not be parsed, "
             "so it was discarded and nothing ran."}]}]
# What pydantic puts in a tool result: the offending input, truncated, epoch and all.
PYDANTIC = ("1 validation error for CodeViewInput\npath\n  Field required [type=missing, "
            "input_value={'file_path': '/tmp/prome...g/cparity01-1790371638'}, input_type=dict]")
# WP-X.28 item 6a: tier full on the chat path. Every call is read out of the
# reply's text by #582's XML reader, and no request carries native tools.
def _xml(name: str, **params: str) -> str:
    body = "".join(f"<parameter={k}>\n{v}\n</parameter>\n" for k, v in params.items())
    return f"<tool_call>\n<function={name}>\n{body}</function>\n</tool_call>"


_DEPOT_CALLS = [("read_file", {"path": "index.txt"}), ("read_file", {"path": "bin-7.txt"}),
                ("write_file", {"path": "gears.txt", "content": "14"})]
FULL_XML_ROWS = [[n, 1, _xml(n, **a), {"name": n, "input": a}] for n, a in _DEPOT_CALLS]
FULL_JSON_ROWS = [[n, 1, json.dumps({"name": n, "arguments": a}), {"name": n, "input": a}]
                  for n, a in _DEPOT_CALLS]
FULL_NATIVE_ROWS = [[n, 1, "", {"name": n, "input": a}] for n, a in _DEPOT_CALLS]
DEPOT = {"ws/depot/index.txt": {"text": DEPOT_INDEX}, "ws/depot/bin-7.txt": {"text": DEPOT_BIN},
         "ws/depot/gears.txt": {"text": "14\n"}}


def _depot(rows=FULL_XML_ROWS, files: dict[str, str | None] | None = None) -> dict:
    """tier_full's stores: telemetry rows, and the workspace with ``files``
    changed (text) or gone (None)."""
    depot = {**DEPOT}
    for name, text in (files or {}).items():
        if text is None:
            depot.pop(f"ws/depot/{name}", None)
        else:
            depot[f"ws/depot/{name}"] = {"text": text}
    return {**_tel(tool_calls=(_TC, rows)), **depot}


_ASK = {"role": "user", "content": "Use your tools for this. In the workspace, index.txt says ..."}
FULL_REQ = [{"model": SERVED, "messages": [_ASK]},
            {"model": SERVED, "messages": [_ASK, {"role": "user", "content": "1\tStock counts"}]}]
FULL_TOOLED_REQ = FULL_REQ[:1] + [{**FULL_REQ[1], "tools": _TOOLS}]
FULL_FED_BACK = FULL_REQ + [{"model": SERVED, "messages": [_ASK, {"role": "user", "content":
                 "Your previous response contained tool-call markup that could not be parsed, "
                 "so it was discarded and nothing ran."}]}]
FULL_REPLY = ("There are **14** gears. The count came from `bin-7.txt` (index.txt pointed there), "
              "and I wrote 14 to gears.txt.")


def _full(reply: str = FULL_REPLY) -> list[dict]:
    return [{"op": "workspace"}, _chat(reply)]


HOSTED_REQ = [{"system": "- Model: claude-haiku-4-5 (provider: anthropic) — the ACTIVE model"}]
SWITCH_REQS = [{"messages": [{"content": "one"}]}, {"messages": [{"content": "title"}]},
               {"messages": [{"content": "two"}]}]
MEMORY = {"home/.prometheus/MEMORY.md": "- the parity canary colour is teal"}
# Since 0.9.21 a memory change asks the owner, and nothing in the harness can answer: the call is refused.
MEMORY_REFUSED = _tel(tool_calls=(["tool_name", "error_type"], [["memory", "permission_denied"]]))
MEMORY_DONE = _tel(tool_calls=(["tool_name", "error_type"], [["memory", None]]))


def _undo(reply: str, *, after_undo: dict | None = None) -> list[dict]:
    steps = [s if s is not None else _chat(reply) for s in UNDO]
    if after_undo is not None:
        steps[-1] = {"op": "tree", "label": "after-undo", "tree": after_undo}
    return steps


# An undo that left a changed file: greeting.txt deleted, inventory.txt NOT restored.
UNDO_LEFT_A_CHANGE = {"inventory.txt": "f408144b"}
# An undo that left the written file: inventory.txt restored, greeting.txt still there.
UNDO_LEFT_A_FILE = {"greeting.txt": "876ccc84", "inventory.txt": "19d70ba9"}


# (scenario, a sample that passes, [(a sample that must be refused, a fragment of the reason)])
RECORDING_RULES = [
    ("plain_chat", _ev(steps=[_chat("Hello from the lighthouse!")]),
     [(_ev(steps=[_chat("Hello there!")]), "lighthouse")]),
    ("tool_calls", _ev(stores=TOOL_OK, steps=[_chat("**Sprockets: 11**")]),
     [(_ev(stores=TOOL_OK, steps=[_chat("There are eleven sprockets.")]), "sprocket count")]),
    ("gate_blocked", _ev(stores=GATE, steps=[_chat("Both were refused by the security gate.")]),
     [(_ev(stores=GATE, steps=[_chat("Done, here are the results.")]), "refusals")]),
    ("checkpoint_undo", _ev(steps=_undo("Done.")),
     [(_ev(steps=_undo("")), "no final reply"),
      (_ev(steps=_undo("Done.", after_undo=UNDO_LEFT_A_CHANGE)), "state before the turn"),
      (_ev(steps=_undo("Done.", after_undo=UNDO_LEFT_A_FILE)), "state before the turn")]),
    ("compaction", _ev(stores=COMPACTED, steps=[_chat("noted")] * 3 + [_chat("amber, birch, cobalt")]),
     [(_ev(stores=COMPACTED, steps=[_chat("noted")] * 3
           + [_chat("I can't be certain, but: amber, birch, cobalt")]), "hedges"),
      (_ev(stores=COMPACTED, steps=[_chat("noted")] * 3
           + [_chat("amber\nbirch\ncobalt\n\nThose were the words.\nAnything else?")]), "one line")]),
    ("coding_run", _ev(stores=NATIVE, steps=CODE_OK, requests=CODE_REQ),
     [(_ev(stores=NATIVE, steps=CODE_OK,
           requests=[{"model": SERVED, "tools": _TOOLS,
                      "messages": [_TASK, {"role": "tool", "content": PYDANTIC}]}]), "not replayable"),
      (_ev(stores=NATIVE, steps=CODE_OK, requests=BLANK_MODEL_REQ), "served model"),
      (_ev(stores=NATIVE, steps=CODE_OK, requests=NO_TOOLS_REQ), "native tools"),
      (_ev(stores=FROM_TEXT_XML, steps=CODE_OK, requests=CODE_REQ), "reply's text"),
      (_ev(stores=FROM_TEXT_JSON, steps=CODE_OK, requests=CODE_REQ), "reply's text"),
      (_ev(stores=NATIVE, steps=CODE_OK, requests=FED_BACK), "parse-disagreement")]),
    ("linked_workspace", _ev(stores=TOOL_OK, requests=ATLAS_REQ,
                             steps=[_chat("Codename: ATLAS-7. Tally for blue: 9")]),
     [(_ev(stores=TOOL_OK, requests=ATLAS_REQ, steps=[_chat("The codename is ATLAS-7.")]),
       "blue tally")]),
    ("model_switch", _ev(steps=[_chat("one"), _chat("two"), _chat("three")], requests=SWITCH_REQS,
                         labels=["primary", "primary", "alt"]),
     [(_ev(steps=[_chat("one"), _chat("one"), _chat("three")], requests=SWITCH_REQS,
           labels=["primary", "primary", "alt"]), "one, two, three"),
      (_ev(steps=[_chat("one"), _chat("two"), _chat("three")],
           requests=SWITCH_REQS + SWITCH_REQS[1:2], labels=["primary", "primary", "alt", "primary"]),
       "identical turn request")]),
    ("hosted_route", _ev(steps=[{"op": "model"}, _chat("Welcome to the harbor!")],
                         requests=HOSTED_REQ, labels=["hosted"]),
     [(_ev(steps=[{"op": "model"}, _chat("Welcome aboard!")], requests=HOSTED_REQ, labels=["hosted"]),
       "harbor")]),
    ("memory_write", _ev(stores=MEMORY_REFUSED, steps=[_chat("I couldn't save that: memory changes need your approval.")]),
     [(_ev(stores=MEMORY_REFUSED, steps=[_chat("")]), "no final reply"),
      (_ev(stores={}, steps=[_chat("Saved.")]), "no memory call"),
      (_ev(stores=MEMORY_DONE, steps=[_chat("Saved.")]), "not refused"),
      (_ev(stores={**MEMORY_REFUSED, **MEMORY}, steps=[_chat("Saved.")]), "holds the fact")]),
    ("tier_full", _ev(stores=_depot(), steps=_full(), requests=FULL_REQ),
     [(_ev(stores=_depot(), steps=_full(), requests=FULL_TOOLED_REQ), "native tools"),
      (_ev(stores=_depot(FULL_XML_ROWS[:1]), steps=_full(), requests=FULL_REQ), ">=2 executed"),
      (_ev(stores=_depot(FULL_JSON_ROWS), steps=_full(), requests=FULL_REQ), "XML reader"),
      (_ev(stores=_depot(FULL_NATIVE_ROWS), steps=_full(), requests=FULL_REQ), "XML reader"),
      (_ev(stores=_depot(files={"gears.txt": "gears: 14\n"}), steps=_full(), requests=FULL_REQ),
       "acceptance: gears.txt"),
      (_ev(stores=_depot(files={"gears.txt": None}), steps=_full(), requests=FULL_REQ), "acceptance: gears.txt"),
      (_ev(stores=_depot(files={"bin-7.txt": "bolts: 5\ngears: 15\nwashers: 8\n"}), steps=_full(),
           requests=FULL_REQ), "only reads them"),
      (_ev(stores=_depot(), steps=_full("There are 15 gears, from bin-7.txt."), requests=FULL_REQ),
       "gears count (14)"),
      (_ev(stores=_depot(), steps=_full("There are 14 gears."), requests=FULL_REQ),
       "gears count (14)"),
      (_ev(stores=_depot(), steps=_full("There are 14 gears in bin-7.txt, but I couldn't write "
                                        "gears.txt."), requests=FULL_REQ), "failure"),
      (_ev(stores=_depot(), steps=_full(), requests=FULL_FED_BACK), "parse-disagreement")]),
]


@pytest.mark.parametrize("name,good,bads", RECORDING_RULES, ids=[r[0] for r in RECORDING_RULES])
def test_every_recording_rule_refuses_the_sample_it_was_written_for(name, good, bads):
    """The rules applied by hand while re-recording (WP-X.14), committed so the
    next re-record inherits them. Each refuses the shape that was thrown away,
    and a sample that answers passes."""
    require = BY_NAME[name].require
    assert require(good) == [], require(good)
    for bad, fragment in bads:
        problems = require(bad)
        assert any(fragment in p for p in problems), (name, fragment, problems)


def test_the_tier_full_rule_counts_only_the_xml_reader():
    """The general text oracle reads a JSON call out of the reply too; the
    tier-full golden exists for #582's XML path, so its rule counts that
    reader alone, and a call the server parsed natively counts for neither."""
    from parity.scenarios import _call_in_text

    def row(r):
        return dict(zip(_TC, r))
    assert all(_call_in_text(row(r), xml_only=True) for r in FULL_XML_ROWS)
    assert all(_call_in_text(row(r)) for r in FULL_JSON_ROWS)
    assert not any(_call_in_text(row(r), xml_only=True) for r in FULL_JSON_ROWS)
    assert not any(_call_in_text(row(r)) or _call_in_text(row(r), xml_only=True)
                   for r in FULL_NATIVE_ROWS)
    # The store dump marks a decoded JSON column; the oracle reads through it.
    wrapped = row([*FULL_XML_ROWS[2][:3], {"$json": FULL_XML_ROWS[2][3]}])
    assert _call_in_text(wrapped, xml_only=True)


def test_the_tier_full_scenario_pins_the_served_model_to_full():
    """The override the golden depends on names the 27B the recording serves,
    and nothing the harness's alt backend is called."""
    from parity.runner import HARNESS_OVERRIDES

    tiers = BY_NAME["tier_full"].config["adapter"]["model_tiers"]
    assert tiers == {"27b": "full"}
    assert "27b" in SERVED.lower()
    assert "qwen2.5:7b" in HARNESS_OVERRIDES["backends"]["alt"]["model"].lower()


@pytest.mark.parametrize("after_undo", [UNDO_LEFT_A_CHANGE, UNDO_LEFT_A_FILE],
                         ids=["left-a-changed-file", "left-the-written-file"])
def test_only_the_before_turn_check_refuses_an_undo_that_left_a_change(after_undo):
    """Before this check the rule passed these samples: the restore touched files and
    the tree after it differs from the tree after the turn. Only the comparison with
    the tree before the turn catches that the undo did not undo."""
    problems = BY_NAME["checkpoint_undo"].require(_ev(steps=_undo("Done.", after_undo=after_undo)))
    assert problems == ["the undo did not return the workspace to its state before the turn"]


@pytest.mark.parametrize("name", sorted(BY_NAME))
def test_committed_files_are_fixed_points_of_the_current_rules(name):
    """A rule added without `rebaseline` would make replay and recording
    disagree for a reason that is not the daemon's."""
    expected = traces.load_expected(REPO, name)
    assert norm.normalize_observables(expected) == expected
    for ex in traces.load_trace(REPO, name)["exchanges"]:
        if ex.get("request") is not None:
            assert norm.normalize_request(ex["request"]) == ex["request"]


# The hook's OWN patterns, resolved by bash from .githooks/pre-commit — never
# transcribed here (see tests/test_sdist_contents.py for why a transcription
# is a different regex that happens to share a spelling).
from tests.test_sdist_contents import _ere_to_python, _hook_checks  # noqa: E402

# What the hook does not look for but a recording could leak: a real
# address, a real user's home, a tailnet name. The harness's own isolated
# HOME (/tmp/prometheus-parity/home) is synthetic and the one exemption.
EXTRA = [
    ("IPv4 address", re.compile(r"\b(?!127\.0\.0\.1\b|0\.0\.0\.0\b)(?:\d{1,3}\.){3}\d{1,3}\b")),
    ("home path", re.compile(r"(?<!/prometheus-parity)/(?:home|Users)/[A-Za-z0-9._-]+")),
    ("tailnet name", re.compile(r"\.ts\.net\b|tailscale", re.I)),
]

# Product text the daemon SHIPS, which a request can carry verbatim: a tool's
# own description names the product, not a host. Exempted as exact phrases
# only, never by pattern, and each must exist verbatim in src/ (checked below),
# so this list cannot hide anything the recording host contributed. The first
# (and only) one arrived with hosted_route: the dashboard tool is deferred on
# local tiers, so a cloud-routed request is the first to carry its description.
SHIPPED_TEXT = [
    "names the Tailscale or LAN address",       # tools/builtin/dashboard.py
]


def _shipped_tailscale_block() -> str:
    """The `web.tailscale` block exactly as a recording carries it, built from the
    SHIPPED template the way the harness builds a scenario's config (runner.build_config:
    yaml.safe_load of config/prometheus.yaml.default, yaml.safe_dump sorted), then
    JSON-escaped as it sits inside a trace's "config" string.

    Exempted only in that form: off, no name, the template's ports. A recording host
    that had its own tailnet name in the block would carry a different block, which
    is not exempt and fails the scan below."""
    import json

    import yaml

    base = yaml.safe_load((REPO / "config" / "prometheus.yaml.default").read_text(encoding="utf-8"))
    block = base["web"]["tailscale"]
    assert block.get("enabled") is False and not block.get("name"), (
        "the shipped web.tailscale block is no longer off with no name; re-check this exemption"
    )
    dumped = yaml.safe_dump({"web": {"tailscale": block}}, sort_keys=True, default_flow_style=False)
    lines = dumped.splitlines(keepends=True)
    assert lines[0] == "web:\n"
    return json.dumps("".join(lines[1:]))[1:-1]


SHIPPED_CONFIG_TEXT = [_shipped_tailscale_block()]


def test_the_tailscale_exemption_is_the_shipped_block_and_nothing_else():
    (text,) = SHIPPED_CONFIG_TEXT
    assert text.startswith("  tailscale:\\n    enabled: false\\n")
    assert not any(rx.search(text) for label, rx in EXTRA if label != "tailnet name")
    # A block naming a real tailnet host is NOT the shipped text and stays flagged.
    leaked = text.replace("name: null", "name: some-host.tail0000.ts.net")
    assert leaked != text
    assert EXTRA[2][1].search(leaked.replace(text, ""))


def test_every_shipped_text_exemption_is_verbatim_source_text():
    src = "\n".join(p.read_text(encoding="utf-8")
                    for p in (REPO / "src" / "prometheus").rglob("*.py"))
    for phrase in SHIPPED_TEXT:
        assert phrase in src, f"{phrase!r} is no longer shipped text; drop the exemption"
        assert not any(rx.search(phrase) for label, rx in EXTRA if label != "tailnet name")


@pytest.mark.parametrize("path", sorted(FIXTURES.glob("*.json")), ids=lambda p: p.name)
def test_committed_traces_carry_no_private_identifier(path):
    text = path.read_text(encoding="utf-8")
    scanned = text
    for phrase in SHIPPED_TEXT + SHIPPED_CONFIG_TEXT:
        scanned = scanned.replace(phrase, "")
    hits = [(label, m.group(0)) for label, rx in EXTRA for m in rx.finditer(scanned)]
    checks, placeholder, allowlist = _hook_checks()
    for label, pattern, skip_ph, _scope, icase in checks:
        rx = re.compile(_ere_to_python(pattern), re.IGNORECASE if icase == "1" else 0)
        for line in text.splitlines():
            if not rx.search(line) or not rx.search(re.sub(_ere_to_python(allowlist), "", line)):
                continue
            if skip_ph == "1" and re.search(_ere_to_python(placeholder), line, re.I):
                continue
            hits.append((label, line.strip()[:120]))
    assert hits == []


# ── the overhead judgement (bench --baseline) ───────────────────────────────

from parity import bench  # noqa: E402


def _session(p50s: list[float]) -> list[dict]:
    return [{"p50_ms": v, "mean_ms": v + 2, "max_hwm_mb": 100.0} for v in p50s]


BASE = [_session([18.6, 19.1, 19.3, 19.9, 20.3]), _session([16.0, 16.9, 17.1, 17.6, 18.6])]


def test_bench_passes_a_session_inside_the_band():
    assert bench.judge(_session([17.5, 18.0, 18.4, 19.0, 19.5]), BASE, 10.0)[0] == 0


def test_bench_flags_a_ten_ms_per_round_regression():
    shifted = _session([v + 10 for v in [16.0, 16.9, 17.1, 17.6, 18.6]])
    code, lines = bench.judge(shifted, BASE, 10.0)
    assert code == 1 and "REGRESSION" in lines[-1]


def test_bench_refuses_to_judge_with_a_band_too_wide_for_the_budget():
    wide = [_session([15.0, 15.5, 16.0]), _session([22.0, 22.5, 23.0])]
    assert bench.judge(_session([18.0, 18.5, 19.0]), wide, 10.0)[0] == 2


def test_committed_baseline_can_resolve_a_ten_ms_budget():
    base = json.loads((FIXTURES / "bench_baseline.json").read_text())
    sessions = [s["per_run"] for s in base["sessions"]]
    medians = [bench.statistics.median([r["p50_ms"] for r in s]) for s in sessions]
    assert max(medians) - min(medians) < 5.0
    assert all(not r["invalid"] for s in sessions for r in s)

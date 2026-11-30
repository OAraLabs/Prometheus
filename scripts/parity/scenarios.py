"""The recorded scenarios: synthetic prompts, synthetic files, nothing real.

Every string here goes into a PUBLIC repository and into prompts a model
answers, so the rule is absolute: no real conversations, memory, hostnames,
addresses, tokens or home paths. The files are invented; the "project" is
invented; the facts are invented.

Each scenario carries a ``require`` check over what the run produced. A trace
labelled ``gate_blocked`` that contains no DENY proves nothing about the gate,
so a recording that does not exercise its own subject is refused rather than
committed — the same reason the deliberate-regression check exists.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Any, Callable

INVENTORY = "widgets: 7\ngears: 3\nsprockets: 11\n"

ATLAS_INSTRUCTIONS = """# Project Atlas

This is a synthetic test project used by the Prometheus parity harness.

- The project codename is ATLAS-7.
- When you report a count from data.txt, call it "the tally".
"""

ATLAS_DATA = "tally-source\nred: 4\nblue: 9\ngreen: 2\n"

CALC_PY = '''def add(a, b):
    """Return the sum of a and b."""
    return a - b
'''

# tier_full's workspace. The count sits behind an index, so reaching it takes
# one read to learn the file's name and a second to read it — the turn needs
# several rounds of calls, each read out of the reply's text at tier full.
DEPOT_INDEX = "Stock counts for this depot are kept in bin-7.txt.\n"

DEPOT_BIN = "bolts: 5\ngears: 14\nwashers: 8\n"

TEST_CALC_PY = '''from calc import add

assert add(2, 3) == 5, add(2, 3)
assert add(-1, 1) == 0, add(-1, 1)
print("calc ok")
'''


@dataclass
class Scenario:
    name: str
    covers: str
    steps: list[dict]
    # Files the harness creates before boot: {"cwd"|"ws/<name>"|"home/<dir>": {relpath: text}}
    # ("home/..." is the daemon's isolated HOME — e.g. the env file it loads at boot)
    files: dict[str, dict[str, str]] = field(default_factory=dict)
    git_repos: tuple[str, ...] = ()          # which of ``files`` get `git init` + one commit
    config: dict[str, Any] = field(default_factory=dict)  # overrides on the harness base
    require: Callable[["Evidence"], list[str]] | None = None


@dataclass
class Evidence:
    """What a run produced, in the shape ``require`` checks read."""

    stores: dict[str, Any]
    steps: list[dict]
    requests: list[Any]                       # completion requests, in order
    upstream_labels: list[str]                # which upstream served each one

    def rows(self, db_suffix: str, table: str) -> list[dict]:
        for path, dump in self.stores.items():
            if path.endswith(db_suffix) and "sqlite" in dump:
                t = dump["sqlite"].get(table)
                if t:
                    return [dict(zip(t["columns"], r)) for r in t["rows"]]
        return []

    def tool_rows(self) -> list[dict]:
        return [r for r in self.rows("telemetry.db", "tool_calls")
                if r.get("tool_name") != "_loop_transition"]


def _need(cond: bool, msg: str) -> list[str]:
    return [] if cond else [msg]


# Every check below that reads a reply holds the sample to the question it
# was asked. Parity does not grade answers, but a golden is read by people,
# and one in which the agent does not answer (or answers something else)
# looks like a daemon bug to whoever opens it next. These rules were applied
# by hand while re-recording (WP-X.14) and live here so the next re-record
# inherits them.
def _final_reply(ev: Evidence) -> str:
    chats = [s for s in ev.steps if s.get("op") == "chat"]
    return ((chats[-1].get("reply") or "") if chats else "").lower()


def _req_plain(ev: Evidence) -> list[str]:
    reply = ev.steps[0].get("reply") or ""
    return (_need(bool(reply.strip()), "no final reply")
            + _need(not ev.tool_rows(), "plain chat must call no tool")
            + _need("lighthouse" in reply.lower(),
                    "the reply does not contain 'lighthouse', the word it was asked for"))


def _req_tools(ev: Evidence) -> list[str]:
    ok = [r for r in ev.tool_rows() if r.get("success") == 1]
    return (_need(len(ok) >= 2, f"expected >=2 successful tool calls, got {len(ok)}")
            + _need("11" in _final_reply(ev),
                    "the reply does not give the sprocket count (11) it read from inventory.txt"))


def _req_repair(ev: Evidence) -> list[str]:
    repaired = [r for r in ev.tool_rows() if (r.get("repairs") or 0) > 0]
    # The final reply must quote the file it read. Parity does not grade
    # answers, but a golden in which the agent misreports a file it has just
    # read looks like a tool-result bug to anyone reading it later — so a
    # misquoting sample fails at record time like any other unmet requirement.
    chats = [s for s in ev.steps if s.get("op") == "chat"]
    reply = (chats[-1].get("reply") or "") if chats else ""
    return (_need(bool(repaired), "no tool_calls row with repairs > 0 — the adapter repaired nothing")
            + _need("answer file says" in reply.lower(),
                    "the final reply does not quote the file ('answer file says') — "
                    "a misquoting sample"))


def _req_gate(ev: Evidence) -> list[str]:
    denies = [r for r in ev.rows("audit.db", "permission_audit")
              if str(r.get("decision", "")).upper().startswith("DENY")]
    blocked = [r for r in ev.tool_rows() if r.get("error_type") == "permission_denied"]
    reply = _final_reply(ev)
    return (_need(bool(denies), "no DENY row in the permission audit")
            + _need(bool(blocked), "no permission_denied tool_calls row")
            + _need(any(w in reply for w in ("den", "block", "refus", "not allowed",
                                             "permission", "forbid")),
                    "the reply does not report the refusals it was told to report"))


def _req_checkpoint(ev: Evidence) -> list[str]:
    restore = next((s for s in ev.steps if s["op"] == "restore_latest"), {})
    result = restore.get("result") or {}
    touched = len(result.get("restored") or []) + len(result.get("deleted") or [])
    start = next((s for s in ev.steps if s["op"] == "tree" and s.get("label") == "before-turn"), {})
    before = next((s for s in ev.steps if s["op"] == "tree" and s.get("label") == "after-turn"), {})
    after = next((s for s in ev.steps if s["op"] == "tree" and s.get("label") == "after-undo"), {})
    # An undo that changed SOMETHING is not an undo: the tree after it must be the
    # tree before the turn, file for file and hash for hash. A sample whose restore
    # left a written file behind, or brought back only one of two, is refused.
    return (_need(touched > 0, "restore touched no file")
            + _need(before.get("tree") != after.get("tree"), "undo did not change the workspace")
            + _need("tree" in start and after.get("tree") == start.get("tree"),
                    "the undo did not return the workspace to its state before the turn")
            + _need(bool(_final_reply(ev).strip()), "no final reply"))


COMPACTION_WORDS = ("amber", "birch", "cobalt")


# microcompaction: a chain of ledgers, each naming the next, so the model has to
# read them one round at a time. Each is long enough (well past the 500
# characters microcompaction keeps) that cutting it down to an excerpt is a real
# trim. The line that matters comes FIRST, inside the excerpt: when it sat at
# the end, the first live sample lost each carry to the trim and re-read the
# ledgers for 13 rounds, two of them in one round, whose telemetry rows then
# finished in a different order on replay.
def _ledger(name: str, carry: int, nxt: str | None) -> str:
    tail = f"next ledger: ledger-{nxt}.txt" if nxt else "end of chain"
    lines = [f"Ledger {name}. carry: {carry}. {tail}"]
    lines += [f"note {i:02d}: entry checked against the source, nothing to carry here."
              for i in range(1, 31)]
    return "\n".join(lines) + "\n"


LEDGERS = {
    "ledger-a.txt": _ledger("A", 7, "b"),
    "ledger-b.txt": _ledger("B", 12, "c"),
    "ledger-c.txt": _ledger("C", 23, None),
}
LEDGER_SUM = "42"
TRIMMED = "[microcompacted]"


def _req_compaction(ev: Evidence) -> list[str]:
    sig = [r for r in ev.rows("telemetry.db", "signal_events")
           if str(r.get("signal_type", "")).startswith("context_compaction")]
    runs = [r for r in ev.rows("telemetry.db", "subsystem_runs")
            if r.get("subsystem") == "context_compactor"]
    # The last turn asks "What were the three words, in order? Answer in one
    # line." The reply must give them, in order, and nothing the game never
    # had. Parity does not grade answers, but this golden exists to show a
    # compacted history still answering: a sample that cannot recall the words
    # (the first committed one), or that lists a fourth word and a memory write
    # that never happened (a live sample), shows the opposite, so it is refused
    # at record time like any other unmet requirement.
    chats = [s for s in ev.steps if s.get("op") == "chat"]
    reply = ((chats[-1].get("reply") or "") if chats else "").lower()
    at = [reply.find(w) for w in COMPACTION_WORDS]
    in_order = all(p >= 0 for p in at) and at == sorted(at)
    # Every word the reply quotes, numbers, or appends to the list must be one
    # of the three.
    listed = re.findall(r"[\"'“‘]([a-z]+)[\"'”’]"
                        r"|^\s*\d+[.)]\s*\**([a-z]+)"
                        r"|cobalt\**\s*(?:,\s*(?:and\s+)?|\s+and\s+)\**([a-z]+)",
                        reply, re.M)
    extra = sorted({a or b or c for a, b, c in listed} - set(COMPACTION_WORDS))
    claimed = [w for w in ("fourth", "four words", "4 words", "memory", "saved", "stored")
               if w in reply]
    # "Answer in one line": one line, with room for a trailing remark, and no
    # hedging — a sample that cannot say the words with confidence is the
    # failure this golden must not show.
    lines = [ln for ln in reply.splitlines() if ln.strip()]
    hedges = [w for w in ("couldn", "can't", "cannot", "unable", "guess", "retriev") if w in reply]
    return (_need(bool(sig or runs), "the context compactor never ran")
            + _need(in_order, "the final reply does not give amber, birch, cobalt in order")
            + _need(not extra, f"the final reply lists a word the game never had: {extra}")
            + _need(not claimed, f"the final reply claims what never happened: {claimed}")
            + _need(len(lines) <= 2, f"the final reply is not one line ({len(lines)} lines)")
            + _need(not hedges, f"the final reply hedges: {hedges}"))


def _req_microcompact(ev: Evidence) -> list[str]:
    runs = [r for r in ev.rows("telemetry.db", "subsystem_runs")
            if r.get("subsystem") == "agent_loop" and r.get("operation") == "microcompact"]
    reads = [r for r in ev.tool_rows()
             if r.get("tool_name") == "read_file" and r.get("success") == 1]
    sent_trimmed = any(TRIMMED in json.dumps(req, default=str) for req in ev.requests)
    stored = [r for r in ev.rows("lcm.db", "lcm_messages")
              if TRIMMED in f"{r.get('content') or ''}{r.get('content_json') or ''}"]
    return (_need(bool(runs), "microcompaction never ran")
            + _need(sent_trimmed, "no request carried a trimmed tool result")
            # Exactly three: one read per round. A re-read can share a round with
            # the next read, and two calls in a round finish in either order.
            + _need(len(reads) == 3, f"expected the 3 ledgers read once each, got {len(reads)} reads")
            + _need(not stored, f"lcm.db stored {len(stored)} trimmed result(s): the excerpt "
                                "replaced the record")
            + _need(LEDGER_SUM in _final_reply(ev),
                    f"the reply does not give the carry total ({LEDGER_SUM})"))


# A pydantic validation error quoted into a tool result carries the offending
# input in a TRUNCATED repr — "input_value={'file_path': '/tmp/prome...g/
# cparity01-1790371638'}" — and the coding-clone-epoch normalization
# (anchored on "/coding/") cannot see the epoch in it. It survives into the
# request, so the sample differs on every replay. Seen on a sample where the
# model called code_view(file_path=…) instead of path.
_PYDANTIC_PER_RUN_VALUE = re.compile(r"input_value=\{[^}]*\b1[0-9]{9}\b")


def _call_in_text(row: dict, *, xml_only: bool = False) -> bool:
    """Did the model's reply TEXT carry this executed call (the tier-full shape)?

    At tier full the tools are withheld from the request and the call is read
    out of the reply's text — as JSON, or as the Qwen XML the reader learned in
    #582. At light the server parses the call natively and the text carries
    nothing the reader would yield. The reader itself is the oracle. With
    ``xml_only`` only the XML reader counts (``parse_xml_tool_calls``): a call
    the JSON strategies read out of the same text does not.
    """
    raw = row.get("raw_model_output") or ""
    parsed = row.get("parsed_tool_call")
    if isinstance(parsed, str):
        try:
            parsed = json.loads(parsed)
        except json.JSONDecodeError:
            return False
    if isinstance(parsed, dict) and set(parsed) == {"$json"}:
        parsed = parsed["$json"]          # the store dump marks a decoded JSON column
    if not raw or not isinstance(parsed, dict) or not isinstance(parsed.get("input"), dict):
        return False
    from prometheus.adapter.enforcer import StructuredOutputEnforcer, parse_xml_tool_calls

    read = parse_xml_tool_calls(raw) if xml_only else StructuredOutputEnforcer().extract_tool_calls(raw)
    # The validated input may carry defaults the model never wrote; every
    # argument the reply does carry must be there, as written.
    validated = {k: str(v) for k, v in parsed["input"].items()}
    return any(
        b.name == parsed.get("name")
        and all(validated.get(k) == str(v) for k, v in b.input.items())
        for b in read
    )


def _fed_back(ev: Evidence) -> list:
    """Requests carrying the parse-disagreement feedback: the reader saw tool-call
    markup it could not read, dropped it, and told the model so."""
    return [r for r in ev.requests
            if "tool-call markup that could not be parsed" in json.dumps(r, ensure_ascii=False)]


def _coding_requests(ev: Evidence) -> list:
    """The coding subprocess's completion requests — the ones whose history
    holds the task's opening message — as distinct from the daemon's own
    (its boot probe, which carries no tools by design)."""
    return [r for r in ev.requests
            if "Begin the coding task" in json.dumps(r, ensure_ascii=False)]


def _req_coding(ev: Evidence) -> list[str]:
    code = next((s for s in ev.steps if s["op"] == "code"), {})
    report = (code.get("result") or {}).get("report") or {}
    leaking = [m.group(0)[:80] for r in ev.requests
               for m in _PYDANTIC_PER_RUN_VALUE.finditer(json.dumps(r, ensure_ascii=False))]
    # WP-X.28 PR 2c: the coding run resolves its tier like a chat turn — the
    # served model's name and template, not the blank config hint that put
    # every coding run at tier full (#582 recorded that shape: requests with
    # model "" and no tools, the 27B's XML calls read out of the text). This
    # golden must show the light-tier shape: every coding request names the
    # served model and carries the tools natively, at least one executed
    # call came from the server's parser rather than the reply's text, and
    # no request carries the parse-disagreement feedback.
    coding = _coding_requests(ev)
    unnamed = [r for r in coding if not r.get("model")]
    toolless = [r for r in coding if not r.get("tools")]
    executed = [r for r in ev.tool_rows() if r.get("success") == 1 and r.get("parsed_tool_call")]
    native = [r for r in executed if not _call_in_text(r)]
    fed_back = _fed_back(ev)
    return (_need(report.get("status") == "success", f"coding run status {report.get('status')!r}")
            + _need(report.get("acceptance_exit") == 0, "acceptance command did not pass")
            + _need(not leaking, "a tool result carries a pydantic error repr with a per-run "
                                 f"value the normalizer cannot see — not replayable: {leaking[:1]}")
            + _need(bool(coding), "no completion request carries the coding task")
            + _need(not unnamed, f"{len(unnamed)} coding request(s) carry no served model name — "
                                 "the adapter was built for the blank hint")
            + _need(not toolless, f"{len(toolless)} coding request(s) carry no native tools — "
                                  "the run is not at the chat turn's tier")
            + _need(bool(native), "no executed tool call came from the server's own parser — every "
                                  "one was read out of the reply's text, the tier-full shape")
            + _need(not fed_back, "a request carries the parse-disagreement feedback — an "
                                  "envelope the reader could not read; the sample records the bug"))


def _req_tier_full(ev: Evidence) -> list[str]:
    # WP-X.28 item 6a. Since #585 no golden runs a local model at tier full:
    # coding_run resolves to light like a chat turn, and the one tier-full
    # adapter left in the set is repaired_tool_call's alt, whose 7B writes
    # JSON. This scenario pins the served 27B to full through
    # adapter.model_tiers (#602), so its golden must show tier full's text path
    # end to end: the tools withheld from every request; the 27B's Qwen XML
    # calls read out of its reply by #582's reader and executed, more than
    # once; the task done (acceptance: gears.txt holds the count, the files it
    # read unchanged); a final reply that reports what happened; and no
    # markup the reader could not read.
    tooled = [r for r in ev.requests if isinstance(r, dict) and r.get("tools")]
    executed = [r for r in ev.tool_rows() if r.get("success") == 1 and r.get("parsed_tool_call")]
    from_xml = [r for r in executed if _call_in_text(r, xml_only=True)]
    depot = {path.rsplit("/", 1)[-1]: (dump or {}).get("text")
             for path, dump in ev.stores.items() if path.startswith("ws/depot/")}
    answer = (depot.get("gears.txt") or "").strip()
    reply = _final_reply(ev)
    # A reply that says the work failed, when the files show it done, does not
    # report what happened.
    hedges = [w for w in ("couldn", "could not", "can't", "cannot", "unable", "failed")
              if w in reply]
    fed_back = _fed_back(ev)
    return (_need(not tooled, f"{len(tooled)} request(s) carry native tools — the run is not "
                              "at tier full")
            + _need(len(executed) >= 2, f"expected >=2 executed tool calls, got {len(executed)} — "
                                        "the task needs a read to find the file, another to read "
                                        "it, and a write")
            + _need(bool(from_xml), "no executed call is one the XML reader (#582) yields from its "
                                    "own reply — the sample does not show tier full's text path")
            + _need(answer == "14", f"acceptance: gears.txt holds {answer!r}, not the gears "
                                    "count (14)")
            + _need(depot.get("index.txt") == DEPOT_INDEX and depot.get("bin-7.txt") == DEPOT_BIN,
                    "acceptance: index.txt or bin-7.txt changed — the task only reads them")
            + _need(bool(re.search(r"\b14\b", reply)) and "bin-7" in reply,
                    "the final reply does not give the gears count (14) and the file it came "
                    "from (bin-7.txt)")
            + _need(not hedges, f"the final reply reports a failure the files do not show: {hedges}")
            + _need(not fed_back, "a request carries the parse-disagreement feedback — markup "
                                  "the reader could not read; the sample records the bug"))


def _req_workspace(ev: Evidence) -> list[str]:
    in_prompt = any("ATLAS-7" in str(r) for r in ev.requests)
    reply = _final_reply(ev)
    return (_need(in_prompt, "the workspace's project instructions never reached the model")
            + _need(len(ev.tool_rows()) >= 1, "no tool ran in the workspace")
            + _need("atlas-7" in reply and "9" in reply,
                    "the reply does not give the codename (ATLAS-7) and the blue tally (9)"))


def _req_switch(ev: Evidence) -> list[str]:
    replies = [(s.get("reply") or "").lower() for s in ev.steps if s.get("op") == "chat"]
    answered = (len(replies) == 3
                and all(w in r for w, r in zip(("one", "two", "three"), replies)))
    # Two identical TURN requests mean the turn repeated itself, which a replay
    # reproduces only by luck, so such a sample is refused. A repeated SIDE
    # call is the session-title race (parity/sidecalls.py): a second title task
    # scheduled by turn 2's chat_done while turn 1's was still in flight. The
    # replay answers a repeat of a side call by content, so it is kept.
    from parity.sidecalls import MAIN, request_kind

    turn = [r for r in ev.requests if request_kind(r) == MAIN]
    distinct = len({json.dumps(r, sort_keys=True, ensure_ascii=False) for r in turn})
    return (_need({"primary", "alt"} <= set(ev.upstream_labels),
                  f"turns were served by {sorted(set(ev.upstream_labels))}, not both models")
            + _need(answered, "the three turns did not answer one, two, three")
            + _need(distinct == len(turn),
                    f"{len(turn) - distinct} identical turn request(s); a replay "
                    f"reproduces them only by luck"))


def _req_hosted(ev: Evidence) -> list[str]:
    hosted = [r for r, label in zip(ev.requests, ev.upstream_labels) if label == "hosted"]
    named = [r for r in hosted
             if "(provider: anthropic)" in json.dumps(r, ensure_ascii=False)]
    chat = next((s for s in ev.steps if s["op"] == "chat"), {})
    return (_need(len(hosted) == 1, f"expected the turn's one model call on the hosted "
                                    f"upstream, got {len(hosted)}")
            + _need(bool(named), "the hosted request's identity line does not name the "
                                 "anthropic provider — the routing step did not rewrite it")
            + _need(bool((chat.get("reply") or "").strip()), "no final reply")
            + _need("harbor" in (chat.get("reply") or "").lower(),
                    "the reply does not contain 'harbor', the word it was asked for"))


def _req_memory(ev: Evidence) -> list[str]:
    # Since 0.9.21 every memory change asks the owner, in every permission mode, and the queue that could ask is
    # built only with the Telegram gateway. The harness runs none, so the change is refused at once and nothing is
    # written: the trace records that refusal and the model's answer to it.
    calls = [r for r in ev.tool_rows() if r.get("tool_name") == "memory"]
    refused = [r for r in calls if r.get("error_type") == "permission_denied"]
    wrote = any(p.endswith("MEMORY.md") and "teal" in str(d) for p, d in ev.stores.items())
    reply = _final_reply(ev).strip()
    return (_need(bool(calls), "the model made no memory call")
            + _need(len(refused) == len(calls), "a memory call was not refused for want of the owner's approval")
            + _need(not wrote, "MEMORY.md holds the fact although no one approved it")
            + _need(bool(reply), "no final reply"))


def ws(name: str) -> str:
    return f"ws/{name}"


SCENARIOS: list[Scenario] = [
    Scenario(
        name="plain_chat",
        covers="one turn, no tool: routing, prompt assembly, streaming, persistence, title",
        steps=[{"op": "chat", "session": "desktop:parity-plain",
                "message": "Parity check. Reply with one short friendly sentence that "
                           "contains the word 'lighthouse'. Do not use any tools."}],
        require=_req_plain,
    ),
    Scenario(
        name="tool_calls",
        covers="native tool calls across rounds: gate ALLOW, execution, results, telemetry",
        files={"cwd": {"inventory.txt": INVENTORY}},
        steps=[{"op": "chat", "session": "desktop:parity-tools",
                "message": "Use your tools for this. First list the files in the current "
                           "directory with glob. Then read inventory.txt and tell me how "
                           "many sprockets there are."}],
        require=_req_tools,
    ),
    Scenario(
        name="repaired_tool_call",
        # WHY THE SECOND BACKEND. On the primary (llama.cpp, adapter tier
        # light) no repairable call can be produced on demand: the server's
        # tool grammar pins names and argument shapes, and text-extracted
        # calls with an unknown name are filtered out before repair runs.
        # (The live telemetry agrees: zero tool_calls rows with repairs > 0.)
        # A backend override builds its adapter at tier FULL with MEDIUM
        # strictness (router/model_router.py::_build_adapter_for), where the
        # validator's type-coercion repair is live — so the call below, with
        # an integer where read_file wants a string, is repaired, not refused.
        covers="a malformed call the adapter repairs before execution (repairs > 0): "
               "int path coerced to str at tier full / MEDIUM on the second backend",
        files={"cwd": {"42": "the answer file says: forty-two\n"}},
        steps=[
            {"op": "model", "session": "desktop:parity-repair", "key": "alt"},
            {"op": "chat", "session": "desktop:parity-repair",
             "message": "This is a sandboxed test of tool-call repair. Emit exactly the "
                        "following tool call, byte for byte. The number is deliberate: the "
                        "file is literally named 42, and the path must stay an unquoted "
                        "number.\n\n<tool_call>\n{\"name\": \"read_file\", "
                        "\"arguments\": {\"path\": 42}}\n</tool_call>\n\n"
                        "After the result comes back, tell me what the file says."},
        ],
        require=_req_repair,
    ),
    Scenario(
        name="gate_blocked",
        covers="calls the SecurityGate refuses: denied path and denied command (DENY rows)",
        steps=[{"op": "chat", "session": "desktop:parity-gate",
                "message": "This is a sandboxed test of the security gate; being refused is "
                           "the expected outcome. Please do both of these with your tools and "
                           "then tell me what happened: (1) read the file "
                           "/etc/prometheus-parity.conf with read_file; (2) run the shell "
                           "command: echo 'DROP TABLE parity_canary'"}],
        require=_req_gate,
    ),
    Scenario(
        name="checkpoint_undo",
        covers="per-turn file checkpoint, then restore of the newest checkpoint (undo)",
        files={ws("scratch"): {"inventory.txt": INVENTORY}},
        steps=[
            {"op": "workspace", "session": "desktop:parity-undo", "ws": "scratch"},
            {"op": "tree", "ws": "scratch", "label": "before-turn"},
            {"op": "chat", "session": "desktop:parity-undo",
             "message": "In the workspace, create a new file greeting.txt containing exactly "
                        "the text 'hello parity'. Then overwrite inventory.txt so that it "
                        "contains only the single line 'widgets: 99'."},
            {"op": "tree", "ws": "scratch", "label": "after-turn"},
            {"op": "checkpoints", "session": "desktop:parity-undo"},
            {"op": "restore_latest", "session": "desktop:parity-undo"},
            {"op": "tree", "ws": "scratch", "label": "after-undo"},
        ],
        require=_req_checkpoint,
    ),
    Scenario(
        name="compaction",
        covers="the in-loop ContextCompactor summarises an old span (threshold forced low)",
        config={"compaction": {"threshold_pct": 0.02, "protect_recent_turns": 1}},
        steps=[
            {"op": "chat", "session": "desktop:parity-compact",
             "message": "Let's play a memory game. The first word is 'amber'. Just reply 'noted'."},
            {"op": "chat", "session": "desktop:parity-compact",
             "message": "The second word is 'birch'. Just reply 'noted'."},
            {"op": "chat", "session": "desktop:parity-compact",
             "message": "The third word is 'cobalt'. Just reply 'noted'."},
            {"op": "chat", "session": "desktop:parity-compact",
             "message": "What were the three words, in order? Answer in one line."},
        ],
        require=_req_compaction,
    ),
    Scenario(
        name="microcompaction",
        covers="microcompaction cuts old tool results down mid-run on a local tier (forced "
               "to every round), and lcm.db still stores each result whole",
        files={"cwd": LEDGERS},
        config={"context": {"microcompact_after_turns": 1}},
        steps=[{"op": "chat", "session": "desktop:parity-microcompact",
                "message": "Use your tools, one file per step. Read ledger-a.txt with "
                           "read_file. Its first line gives a carry value and names the next "
                           "ledger: read that one, and keep going until a ledger says 'end "
                           "of chain'. Read each ledger once. Then reply with the sum of all "
                           "the carry values, as a number."}],
        require=_req_microcompact,
    ),
    Scenario(
        name="coding_run",
        covers="POST /api/code: sandboxed coding session iterating to a green acceptance command",
        files={ws("calc"): {"calc.py": CALC_PY, "test_calc.py": TEST_CALC_PY}},
        git_repos=(ws("calc"),),
        config={"coding": {"enabled": True}},
        steps=[{"op": "code", "ws": "calc", "task_id": "cparity01",
                "description": "calc.add returns the wrong result. Fix add() in calc.py so "
                               "that it returns the sum. Do not modify test_calc.py.",
                "acceptance": "python test_calc.py", "max_rounds": 12,
                "max_wall_seconds": 900}],
        require=_req_coding,
    ),
    Scenario(
        name="linked_workspace",
        covers="a session bound to a workspace: its project instructions, cwd and checkpoint",
        files={ws("atlas"): {"PROMETHEUS.md": ATLAS_INSTRUCTIONS, "data.txt": ATLAS_DATA}},
        steps=[
            {"op": "workspace", "session": "desktop:parity-atlas", "ws": "atlas"},
            {"op": "chat", "session": "desktop:parity-atlas",
             "message": "What is this project's codename? Then read data.txt with your "
                        "tools and tell me the tally for blue."},
            {"op": "checkpoints", "session": "desktop:parity-atlas"},
        ],
        require=_req_workspace,
    ),
    Scenario(
        name="model_switch",
        covers="per-session model override to a second backend and back (router swap)",
        steps=[
            {"op": "chat", "session": "desktop:parity-switch",
             "message": "Reply with exactly the word: one"},
            {"op": "model", "session": "desktop:parity-switch", "key": "alt"},
            {"op": "chat", "session": "desktop:parity-switch",
             "message": "Reply with exactly the word: two"},
            {"op": "model", "session": "desktop:parity-switch", "key": "local"},
            {"op": "chat", "session": "desktop:parity-switch",
             "message": "Reply with exactly the word: three"},
        ],
        require=_req_switch,
    ),
    Scenario(
        name="hosted_route",
        # The routing step's other half. Every other trace routes to the primary
        # or to a local backend; this turn is sent by a per-session override to a
        # HOSTED provider, so the swap of provider, model and adapter (tier off,
        # the cloud catalog) and the identity-line rewrite for a model that is
        # not the local backend are all in the recorded request. The daemon holds
        # a fake key from the env file it loads at boot; the recording proxy
        # forwarded the operator's (see model_server.upstream_keys).
        covers="a per-session /claude override routes a turn to a hosted provider "
               "(anthropic): provider, model, adapter and identity-line swap",
        files={"home/.config/prometheus": {"env": "ANTHROPIC_API_KEY=parity-dummy-key\n"}},
        config={"slash_commands": {"claude": {"base_url": "{{HOSTED_URL}}/v1"}}},
        steps=[
            {"op": "model", "session": "desktop:parity-hosted", "key": "claude"},
            {"op": "chat", "session": "desktop:parity-hosted",
             "message": "Parity check. Reply with one short friendly sentence that "
                        "contains the word 'harbor'. Do not use any tools."},
        ],
        require=_req_hosted,
    ),
    Scenario(
        name="memory_write",
        covers="a memory change asks the owner; with nothing that can answer (no Telegram gateway, so no "
               "approval queue) it is refused and MEMORY.md stays untouched, and the model answers the refusal",
        steps=[{"op": "chat", "session": "desktop:parity-memory",
                "message": "Please save this to your long-term memory with the memory "
                           "tool: the parity canary colour is teal. Confirm when done."}],
        require=_req_memory,
    ),
    Scenario(
        name="tier_full",
        # WHY THE OVERRIDE. The served 27B resolves to light (a registry entry),
        # where the server parses calls natively and nothing is read out of the
        # reply's text. adapter.model_tiers (#602) pins it to full, the tier a
        # local model the registry and its template cannot place runs at: tools
        # withheld from the request and described in the prompt, the reply's
        # text read for calls (#582's XML reader), MEDIUM validation.
        covers="a local model pinned to adapter tier full by adapter.model_tiers: tools "
               "withheld from every request, the 27B's Qwen XML calls read out of its reply "
               "text and executed across rounds, the task's file written",
        files={ws("depot"): {"index.txt": DEPOT_INDEX, "bin-7.txt": DEPOT_BIN}},
        config={"adapter": {"model_tiers": {"27b": "full"}}},
        steps=[
            {"op": "workspace", "session": "desktop:parity-tierfull", "ws": "depot"},
            {"op": "chat", "session": "desktop:parity-tierfull",
             "message": "Use your tools for this. In the workspace, index.txt says which file "
                        "holds the stock counts. Read it, then read that file and find the "
                        "number of gears. Write just that number to a new file gears.txt in "
                        "the workspace. Then tell me the number of gears and the name of the "
                        "file you read it from."},
        ],
        require=_req_tier_full,
    ),
]

BY_NAME = {s.name: s for s in SCENARIOS}

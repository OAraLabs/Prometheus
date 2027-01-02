"""The APNs approval body is a deliberate narrow subset, and stays one.

WHY THIS FILE EXISTS
--------------------
``ApprovalQueue.serialize_pending`` has THREE consumers, not the two its
docstring claimed until 2026-09-19: ``GET /api/approvals``, the
``approval_pending`` WS signal, and ``push.PushDispatcher`` — which the web
launcher subscribes to ``"*"`` on the SignalBus whenever ``push.enabled``, and
which fans out to **every registered device, unconditionally and off-box**.

The first two answer someone already holding a bearer token or a socket. The
third is unsolicited delivery through Apple to every phone that ever
registered. That asymmetry is invisible in the code: ``on_signal`` takes the
same dict the other two take, and ``_push_approval`` simply happens to read
four keys out of it.

"Happens to read four keys" is not a control. Milestone 1 added ``arguments``
to that dict — the literal text a desktop action is about to type — and the
only reason it does not reach Apple is that nobody added the line. This file
turns that into a decision someone has to make on purpose.

⚠ IF YOU ARE HERE BECAUSE THIS TEST FAILED: adding a key to the push body
ships it to every registered device. That may be right! But it is a consent
and privacy decision, not a formatting one — say so in the PR, and update the
docstrings in ``approval_queue.serialize_pending`` and ``_push_approval``
which both describe this set.
"""

from __future__ import annotations

import ast
import asyncio
from pathlib import Path

import pytest

from prometheus.permissions.approval_queue import ApprovalQueue, PendingAction
from prometheus.permissions.checker import SecurityGate

#: What the APNs body is allowed to carry, top level. Reviewed 2026-09-19.
#: `node_pub` (reviewed 2026-11-11, Beacon iOS "Piece 14"): the node's own PUBLIC key, which `/api/status` and the
#: identity challenge already publish, so a phone paired with several instances knows which one is pushing. It
#: comes from the node identity, not from the approval payload, so ALLOWED_PAYLOAD_READS below is unchanged.
#: `critical` (reviewed 2026-11-12, Beacon iOS "Piece 15"): a boolean the daemon computed (permissions/critical.py),
#: sent only as `true`, saying "answer this in the app"; it carries nothing about the call.
#: `bot_id` (reviewed 2027-01-01, Beacon iOS "Piece 25", approved by the owner): which bot asks, when a bot does, so a
#: locked phone, which cannot fetch the request, can say so. The id alone: a name its owner chose, which passes
#: through Apple as the tool's name does. Never the bot's name, its chat or its words.
ALLOWED_TOP_LEVEL = {"aps", "request_id", "tool_name", "expires_at", "critical", "node_pub", "bot_id"}

#: Which keys of the serialized approval the push path may READ. `arguments`
#: and `extents` are deliberately absent: the first is the text a tool was
#: about to type, the second describes lasting grants an operator has not yet
#: been offered.
#: `task_id` (computer-use v1.1 PR 6, reviewed 2026-10-04) is read ONLY to
#: choose the NARROWER body: a desktop task's prompt pushes no tool name, no
#: description and no category — just request_id and expires_at.
#: `bot_id` (reviewed 2027-01-01): read for the field above, and only as a plain id (`_plain_bot_id`).
ALLOWED_PAYLOAD_READS = {"tool_name", "description", "request_id", "expires_at",
                         "task_id", "critical", "bot_id"}


class _Store:
    def __init__(self) -> None:
        self.delivered: list[dict] = []

    def push_targets(self):
        return ["device-1", "device-2"]

    def approval_push_targets(self, *, desktop):           # owner devices only (test_approval_push_owner_only.py)
        return self.push_targets()


class _Sender:
    pass


def _dispatcher(store):
    from prometheus.push.dispatcher import PushDispatcher

    d = PushDispatcher(store, _Sender(), bridge=None)

    async def _deliver(target, body):
        store.delivered.append({"target": target, "body": body})

    d._deliver = _deliver  # type: ignore[method-assign]
    return d


def _serialized_approval() -> dict:
    """A real serialize_pending dict, not a hand-built one.

    Hand-building it would prove the dispatcher filters a shape the caller
    never produces — the defect `tool_paths.py` records at length.
    """
    queue = ApprovalQueue(security_gate=SecurityGate(), telegram_adapter=None, default_chat_id=None,
                          timeout_seconds=60)
    action = PendingAction(
        request_id="r1",
        tool_name="computer_type_text",
        description="computer_type_text acts on the desktop",
        arguments={"text": "transfer 500 to account 9", "app": "mail"},
    )
    return queue.serialize_pending(action)


# ── THE EFFECT: what actually reaches a device ──────────────────────────────

def test_the_typed_text_never_reaches_a_device():
    """The whole point. `arguments` carries what a tool is about to type."""
    store = _Store()
    payload = _serialized_approval()
    assert "transfer 500" in str(payload["arguments"]), (
        "the fixture is not exercising the risk — serialize_pending did not "
        "carry the arguments at all"
    )

    asyncio.run(_dispatcher(store).on_signal(
        type("S", (), {"kind": "approval_pending", "payload": payload})()
    ))

    assert store.delivered, "nothing was delivered; the test proves nothing"
    for row in store.delivered:
        blob = str(row["body"])
        assert "transfer 500" not in blob, (
            f"the text a tool was about to type reached a registered device "
            f"via APNs: {blob}"
        )


def test_the_push_body_carries_only_reviewed_keys():
    store = _Store()
    asyncio.run(_dispatcher(store).on_signal(
        type("S", (), {"kind": "approval_pending",
                       "payload": _serialized_approval()})()
    ))
    for row in store.delivered:
        extra = set(row["body"]) - ALLOWED_TOP_LEVEL
        assert not extra, (
            f"new key(s) {sorted(extra)} in the APNs approval body — this "
            f"ships to EVERY registered device. See this module's docstring."
        )


def _pushed(payload: dict) -> dict:
    """The one body *payload* becomes (the same for every device)."""
    store = _Store()
    asyncio.run(_dispatcher(store).on_signal(type("S", (), {"kind": "approval_pending", "payload": payload})()))
    assert len(store.delivered) == 2, "nothing was delivered; the test proves nothing"
    assert store.delivered[0]["body"] == store.delivered[1]["body"]
    return store.delivered[0]["body"]


def _full_payload(**action) -> dict:
    """What the queue sends for a bot's request, with something to leak in every field that can hold words."""
    queue = ApprovalQueue(security_gate=SecurityGate(), telegram_adapter=None, default_chat_id=None,
                          timeout_seconds=60)
    fields = {
        "request_id": "r1", "tool_name": "bash", "description": "List the folder\nCANARY second line",
        "arguments": {"command": "CANARY argument"}, "session_id": "bot:scout:CANARY-chat", "bot_id": "scout",
        "card": {"title": "CANARY card"}, "grant_file_path": "/CANARY/path", "unattended": True, **action,
    }
    payload = queue.serialize_pending(PendingAction(**fields))
    # Not on the wire today. A field added to the request later must not reach a push by itself either.
    payload.update(bot_name="CANARY name", title="CANARY title", reply="CANARY reply", summary="CANARY summary")
    assert str(payload).count("CANARY") >= 8, "the fixture is not exercising the risk"
    return payload


#: Every kind of request a push is sent for: what makes it, and EXACTLY what its push holds, at every level.
_SHAPES = {
    "a bot's request": (
        {}, {"aps", "request_id", "tool_name", "bot_id", "expires_at"},
        {"alert", "category", "sound", "interruption-level", "mutable-content"}),
    "a request that no bot made": (
        {"bot_id": None, "session_id": "web:CANARY", "unattended": False},
        {"aps", "request_id", "tool_name", "expires_at"},
        {"alert", "category", "sound", "interruption-level", "mutable-content"}),
    "a bot's critical request": (
        {"critical_matches": ("CANARY rule",)}, {"aps", "request_id", "tool_name", "bot_id", "expires_at", "critical"},
        {"alert", "sound", "interruption-level", "mutable-content"}),
    "a critical request that no bot made": (
        {"critical_matches": ("CANARY rule",), "bot_id": None, "session_id": "web:CANARY"},
        {"aps", "request_id", "tool_name", "expires_at", "critical"},
        {"alert", "sound", "interruption-level", "mutable-content"}),
    "a worker's request in a bot's chat": (
        {"worker_task_id": "CANARY-worker"}, {"aps", "request_id", "tool_name", "bot_id", "expires_at"},
        {"alert", "category", "sound", "interruption-level", "mutable-content"}),
    "a request that is always asked": (
        {"always_ask": True}, {"aps", "request_id", "tool_name", "bot_id", "expires_at", "critical"},
        {"alert", "sound", "interruption-level", "mutable-content"}),
    "a request to lift a device's hold": (
        {"hold_device_id": "CANARY-device", "bot_id": None, "unattended": False},
        {"aps", "request_id", "tool_name", "expires_at", "critical"},
        {"alert", "sound", "interruption-level", "mutable-content"}),
    "a desktop task's request": (
        {"task_id": "CANARY-task", "description": "CANARY description", "tool_name": "CANARY_tool"},
        {"aps", "request_id", "expires_at"}, {"alert", "sound", "interruption-level", "mutable-content"}),
    "a memory change": (
        {"tool_name": "memory", "description": "CANARY the entry itself"},
        {"aps", "request_id", "expires_at"}, {"alert", "sound", "interruption-level"}),
}


@pytest.mark.parametrize("shape", _SHAPES)
def test_approval_push_body_stays_narrow(shape):
    """EXACTLY these keys, at every level, and none of the request's words but the first line of its description.

    Widened on purpose for ``bot_id`` (2027-01-01). Any other new key, in the body, in ``aps`` or in the alert, fails
    here, and so does ``bot_id`` in a body it was not reviewed for.
    """
    action, top, aps = _SHAPES[shape]
    body = _pushed(_full_payload(**action))
    assert set(body) - {"node_pub"} == top
    assert set(body["aps"]) == aps
    assert set(body["aps"]["alert"]) == {"title", "body"}
    assert "CANARY" not in str(body)


@pytest.mark.parametrize(("shape", "wakes"), [("a desktop task's request", True), ("a memory change", False)])
def test_a_push_without_a_tool_names_no_bot_and_only_a_critical_one_wakes_the_phones_code(shape, wakes):
    """A woken phone fetches the request and shows its words on the notification, with an Approve unless the request is
    ``critical``. A desktop task's always is. A memory change's words are the entry itself, and it is not."""
    payload = _full_payload(**_SHAPES[shape][0])
    assert payload["bot_id"] == "scout", "the fixture's request is no bot's; the test proves nothing"
    assert payload["critical"] is wakes
    body = _pushed(payload)
    assert body["aps"].get("mutable-content") == (1 if wakes else None)
    assert body["aps"]["alert"] == {"title": "Approval required", "body": "Prometheus needs a decision"}
    assert "scout" not in str(body)


def _asked(tool: str = "bash", *, bot: str | None, session: str | None) -> dict:
    """The ``approval_pending`` payload of a request raised the real way, inside a run."""
    from prometheus.engine.tool_context import RUN_BOT_ID, RUN_SESSION
    from prometheus.permissions.approver import OPEN, Approver

    seen: list = []

    class _Bus:
        async def emit(self, signal):
            if signal.kind == "approval_pending":
                seen.append(signal.payload)
                assert await queue.deny(signal.payload["request_id"], by=Approver(kind=OPEN, id="test"))

    queue = ApprovalQueue(security_gate=SecurityGate(), telegram_adapter=None, default_chat_id=None,
                          timeout_seconds=5)
    queue.signal_bus = _Bus()

    async def run():
        RUN_BOT_ID.set(bot)
        RUN_SESSION.set(session)
        await queue.request_approval(tool, "List the folder")

    asyncio.run(run())
    assert len(seen) == 1
    return seen[0]


@pytest.mark.parametrize(("bot", "session", "said"), [
    ("scout", "bot:scout:routine-threads", "scout"),
    ("mail-two", "bot:mail-two:main", "mail-two"),
    ("scout", "bot:scout:sub-1", "scout"),                 # a bot's helper
    (None, "bot:scout:main", "scout"),                     # a bot's worker: only the chat it is filed under says so
    ("scout", "bot:mail:main", "scout"),                   # they differ: the bot that is running
    ("scout", "web:1", "scout"),
    (None, "web:1", None),
    (None, None, None),
])
def test_a_bots_request_says_which_bot(bot, session, said):
    """The request's own bot id, the one ``GET /api/approvals`` shows; absent, not empty or null, when there is none."""
    payload = _asked(bot=bot, session=session)
    body = _pushed(payload)
    assert body.get("bot_id") == said == payload.get("bot_id")
    assert ("bot_id" in body) == (said is not None)
    assert body["tool_name"] == "bash"


@pytest.mark.parametrize("bad", [
    "", " ", "Scout", "scout ", " scout", "scout\n", "scout:main", "bot:scout:main", "../scout", "a/b", "a.b", "-scout",
    "scout-", "sc out", "sc\u043eut", "s\u0000", "x" * 65, "x" * 5000, "Community Scout", 5, True, b"scout", ["scout"],
    {"id": "scout"}, None,
])
def test_an_id_that_is_not_a_plain_id_is_not_pushed(bad):
    """Left out whole, never cut or tidied into one that could be another bot's, and the push still goes."""
    payload = _asked(bot="scout", session="bot:scout:main")
    body = _pushed({**payload, "bot_id": bad})
    assert "bot_id" not in body
    assert body == {k: v for k, v in _pushed(payload).items() if k != "bot_id"}


@pytest.mark.parametrize("good", ["a", "7", "scout", "mail-two", "a_b", "x" * 64])
def test_every_id_a_bot_can_have_is_pushed_whole(good):
    assert _pushed({**_asked(bot="scout", session="bot:scout:main"), "bot_id": good})["bot_id"] == good


def test_extents_never_reach_a_device():
    """`extents` describes lasting grants the operator has not been offered."""
    store = _Store()
    payload = _serialized_approval()
    payload["extents"] = {"always": "CANARY-EXTENT-VALUE"}
    asyncio.run(_dispatcher(store).on_signal(
        type("S", (), {"kind": "approval_pending", "payload": payload})()
    ))
    for row in store.delivered:
        assert "CANARY-EXTENT-VALUE" not in str(row["body"])


# ── THE STRUCTURE: which keys the code reads at all ─────────────────────────

def test_push_approval_reads_only_the_reviewed_payload_keys():
    """Read by AST, so a key read into a local still counts.

    The effect tests above catch a value that LANDS in the body. This catches
    the earlier move — reading a key at all — because the natural next step
    after reading one is putting it somewhere.
    """
    import prometheus.push.dispatcher as mod

    src = Path(mod.__file__).read_text()
    tree = ast.parse(src)
    fn = next(
        n for n in ast.walk(tree)
        if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))
        and n.name == "_push_approval"
    )
    read: set[str] = set()
    for node in ast.walk(fn):
        # payload.get("x")
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) \
           and node.func.attr == "get" and node.args:
            a = node.args[0]
            if isinstance(a, ast.Constant) and isinstance(a.value, str):
                read.add(a.value)
        # payload["x"]
        elif isinstance(node, ast.Subscript) and isinstance(node.slice, ast.Constant) \
                and isinstance(node.slice.value, str):
            read.add(node.slice.value)

    extra = read - ALLOWED_PAYLOAD_READS
    assert not extra, (
        f"_push_approval now reads {sorted(extra)} from the approval payload. "
        f"Anything it reads is one line away from every registered device."
    )


def test_the_docstrings_name_three_consumers_not_two():
    """The claim that was wrong, pinned in both places it was made.

    'One false claim does not audit the sentence' — it appeared in
    serialize_pending AND in the REST route's comment, and only the first was
    noticed initially.
    """
    import prometheus.permissions.approval_queue as aq
    import prometheus.web.server as srv

    for mod in (aq, srv):
        text = Path(mod.__file__).read_text()
        assert "two transports" not in text.lower(), (
            f"{Path(mod.__file__).name} still claims two transports; the "
            f"approval wire shape has three consumers, the third being APNs "
            f"fan-out to every registered device"
        )

    assert "APNs" in Path(aq.__file__).read_text(), (
        "serialize_pending's docstring does not name the push consumer"
    )


def test_the_dispatcher_subscribes_to_everything():
    """Pins WHY the third consumer is easy to miss.

    The launcher subscribes it to "*", so it receives every signal kind
    rather than an enumerated list — there is no per-kind registration a
    reader would grep for and find.
    """
    from prometheus.web import launcher

    text = Path(launcher.__file__).read_text()
    assert 'subscribe("*", dispatcher.on_signal)' in text, (
        "the push dispatcher's bus subscription changed shape; re-check "
        "which signals reach every registered device"
    )

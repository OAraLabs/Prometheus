"""Values a FRESH INSTALL ships with — imported by the readers AND the writer.

WHY THIS MODULE EXISTS (FIRSTLIGHT FL-2u)
-----------------------------------------
``config/prometheus.yaml.default`` is the documented shape of a config, but
it is **not installed**: ``pyproject.toml`` packages only ``src/prometheus``
and the template lives at the repo root, so a ``pip install`` has no copy of
it. Anything that needs a shipped default AT RUNTIME therefore cannot read
the template — it must read a constant, and that constant must live where
both the reader and the writer can import it without either depending on
the other.

That is this module: zero imports, no side effects, safe from
``cli/init.py`` (the stdlib-only fast setup path) and from the runtime
readers alike. ``tests/test_setup_advertised_defaults.py`` pins every
value here equal to the template, so "the constant" and "the documented
default" cannot drift.

THE RULE THIS ENCODES
---------------------
A key's fallback must be a WORKING value, not a degenerate one. FL-2u:
``setup`` learned to write ``tools.deferred_loading.always_loaded``, but an
install that UPGRADES keeps its old config — and the reader's fallback was
``[]``, which with deferred loading active means *advertise nothing*. The
fix is not to write config into an existing install; it is to make absence
safe (CROSS-CUTTING §5 — a property that cannot be violated beats a check
that must remember to run). See ``tests/test_absence_hostile_keys.py``.
"""

from __future__ import annotations

import logging

_log = logging.getLogger(__name__)

# tools.deferred_loading.always_loaded — EVERY tool set Prometheus has shipped
# as the default, oldest first, read from git history (2026-09-28): the
# template's list since the initial commit, and this module's constant since
# FL-2. Each was the same list, in the same order, wherever it appeared. The
# NEWEST is the default.
#
# To change the default, APPEND a set and leave the old ones: a config that
# holds one of them exactly did not choose it. Setup wrote the default into
# every config it made from 2026-08-12 (FL-2) until 0.9.5, and a copied
# template carries it too, so pinning those configs to the set of their day is
# what hid `skill` from them (option C2). ``resolve_always_loaded`` gives such a
# config the newest set instead; any other list is the operator's.
ALWAYS_LOADED_DEFAULTS_SHIPPED: tuple[tuple[str, ...], ...] = (
    # The initial commit's template (before v0.1.0).
    ("bash", "read_file", "write_file", "edit_file", "grep", "glob", "tool_search"),
    # + task_create (#27, 2026-06-09): v0.1.0.
    ("bash", "task_create", "read_file", "write_file", "edit_file", "grep", "glob",
     "tool_search"),
    # + web_search, web_fetch, memory (#159, 2026-08-11): v0.9.0 to v0.9.4.
    ("bash", "task_create", "read_file", "write_file", "edit_file", "grep", "glob",
     "tool_search", "web_search", "web_fetch", "memory"),
    # + skill (#593, option C2, 2026-09-26).
    ("bash", "task_create", "read_file", "write_file", "edit_file", "grep", "glob",
     "tool_search", "skill", "web_search", "web_fetch", "memory"),
)

# The tool set a fresh install advertises: the newest shipped default. Absent
# from an upgraded config, and the old fallback of [] meant the model was handed
# nothing it could call.
SHIPPED_ALWAYS_LOADED: tuple[str, ...] = ALWAYS_LOADED_DEFAULTS_SHIPPED[-1]

#: Where ``tools.deferred_loading.always_loaded`` came from
#: (:func:`always_loaded_origin`).
ALWAYS_LOADED_ABSENT = "absent"      # no key: the shipped default
ALWAYS_LOADED_SHIPPED = "shipped"    # a set Prometheus shipped: the newest one
ALWAYS_LOADED_PINNED = "pinned"      # the operator's own list, used as written

# security.workspace_root — where write_file/edit_file may write without
# asking. NOT confinement: bash is gated on its command string, not on the
# paths a command touches. See config/prometheus.yaml.default.
# Absent from an upgraded config, and every reader's fallback was None, which
# ``SecurityGate._within_workspace`` reads as "no boundary at all".
SHIPPED_WORKSPACE_ROOT: str = "~/.prometheus/workspace"

#: Tool-call ceiling per user message, local (llama.cpp) routing.
#:
#: RAISED 50 -> 500 (LONGHAUL-1b) once the progress-aware repeat detector
#: shipped (#263). Round count alone cannot tell a long productive run from a
#: stuck one, so the flat cap was killing real work: of 38 recorded
#: ``max_iterations_hit`` events, 24 show near-total tool-signature diversity
#: (0.93-1.00) -- agents covering ground, cut off mid-task. 22 of those 38 came
#: AFTER the earlier 25 -> 50 raise, so 50 was still binding.
#:
#: The loops the cap used to contain are now contained far earlier and on the
#: right signal: the worst recorded case, ``bash: echo "Paris"`` issued 15
#: times, trips the detector at occurrence 3.
#:
#: THIS NUMBER IS NOT THE SAFETY MECHANISM. Progress is. The cap is only a
#: backstop for the shape the detector cannot see -- a flail with DIFFERENT
#: arguments every round (see _ProgressRepeatDetector's blind-spot note). Do
#: not read a high value here as permission to remove it.
SHIPPED_MAX_TOOL_ITERATIONS: int = 500

#: Tool-call ceiling for cloud routing (tier=off).
#:
#: EQUAL TO THE LOCAL CAP (Will's call, 2026-09-07), superseding LONGHAUL-1b.
#: That earlier change set cloud BELOW local (100 vs 500) on the rationale that
#: cloud rounds cost money per call while local rounds cost only wall-clock on
#: hardware already paid for — so the generous budget went to local. The
#: ordering has been deliberately removed: there is now one ceiling (500) for
#: every provider, and a session that routes to cloud mid-run no longer changes
#: its iteration budget underneath itself.
#:
#: WHY 100 WAS WRONG IN PRACTICE: the cap is a backstop for the varied-argument
#: flail the progress detector cannot see (below), not a cost governor. Cost is
#: governed by the budget/quota layer and by the operator's provider plan, not
#: by a round count that silently differs between the local and cloud halves of
#: ONE session. A lower cloud cap meant a long legitimate multi-step task that
#: happened to route to cloud hit "Tool iteration limit reached" where the same
#: task on local would not — a correctness cliff keyed on which provider served
#: the turn, not on runaway behaviour.
#:
#: ⚠ KNOWN RISK, CARRIED FORWARD FROM LONGHAUL-1b AND NOW APPLIES TO CLOUD TOO:
#: this hands the largest budget to a path the progress detector can partly not
#: see. The detector keys on the exact (name, input) signature, so a flail with
#: DIFFERENT arguments every round is invisible to it. On cloud that now costs
#: money per round up to 500. If unattended runs start costing hours or dollars,
#: the lever is the progress detector's varied-argument blind spot — not this
#: number. THIS NUMBER IS NOT THE SAFETY MECHANISM; progress is.
SHIPPED_MAX_TOOL_ITERATIONS_CLOUD: int = 500

#: Model-round ceiling for ONE turn (``LoopContext.max_turns``), local and cloud.
#:
#: A different budget from the two above: those count TOOL CALLS, this counts
#: MODEL ROUNDS, and a round can carry several calls. It was a hard-coded
#: dataclass default with no config key until #774, so the configured
#: ``max_tool_iterations_cloud: 500`` never bound a long turn — on 2026-10-13 a
#: 223-call turn stopped here, at 200 rounds, first.
#:
#: Reaching it is a BUDGET stop, not a failure: the turn's work is kept and
#: saved, and the next message continues from it (#774). It was 200, the value
#: the dataclass always had, which meant a long turn ended on the round cap
#: before the 500-call tool budget it was meant to match; it is 500 now.
#: Like those tool budgets, THIS NUMBER IS NOT THE SAFETY MECHANISM: the loop's
#: repetition self-halt (identical calls that return nothing new) is, and it is
#: unchanged.
SHIPPED_MAX_TURNS: int = 500

# gateway.media.allowed_*_types — inbound MIME allowlists on the Telegram
# surface, the one exposed to the public internet by design. Absent from a
# config predating PR #141, and the readers' fallback of [] means
# "no restriction" (``media_guard``'s ``if allowed and ...``), so the MIME
# check was skipped entirely.
#
# ⚠ Spelled as the SNIFFER emits, not as a human would write it: "audio/mp3"
# looks right and is wrong — real MP3s sniff as "audio/mpeg", and that one
# entry silently refused every MP3 (#140 → #141).
SHIPPED_ALLOWED_IMAGE_TYPES: tuple[str, ...] = (
    "image/jpeg", "image/png", "image/gif", "image/webp",
)
# EVERY audio list Prometheus has shipped as the default, oldest first; the NEWEST is
# the default. As with DENIED_PATHS_DEFAULTS_SHIPPED: to change it, APPEND a list
# and leave the old ones. Setup copies the template, so an install holds the list
# of its day written out, and ``resolve_media_allowlist`` gives a config holding an
# earlier one exactly the newest. The image and document lists have never changed.
ALLOWED_AUDIO_TYPES_DEFAULTS_SHIPPED: tuple[tuple[str, ...], ...] = (
    # v0.9.0 to 0.9.20 (0584fa7, #141).
    ("audio/ogg", "audio/mpeg", "audio/wav"),
    # + m4a and WebM, the two formats phones and browsers record in (#902).
    ("audio/ogg", "audio/mpeg", "audio/wav", "audio/mp4", "audio/webm"),
)
SHIPPED_ALLOWED_AUDIO_TYPES: tuple[str, ...] = ALLOWED_AUDIO_TYPES_DEFAULTS_SHIPPED[-1]
SHIPPED_ALLOWED_DOCUMENT_TYPES: tuple[str, ...] = (
    "application/pdf", "text/plain", "text/markdown", "text/csv",
    "text/html", "text/javascript", "text/x-python", "text/x-shellscript",
    "text/typescript", "application/json", "application/sql",
    "application/toml", "application/xml", "application/x-yaml",
)

_SHIPPED_MEDIA_ALLOWLISTS: dict[str, tuple[str, ...]] = {
    "allowed_image_types": SHIPPED_ALLOWED_IMAGE_TYPES,
    "allowed_audio_types": SHIPPED_ALLOWED_AUDIO_TYPES,
    "allowed_document_types": SHIPPED_ALLOWED_DOCUMENT_TYPES,
}

#: Each allowlist's earlier shipped defaults (not the newest, which is simply in force).
_EARLIER_MEDIA_ALLOWLISTS: dict[str, tuple[tuple[str, ...], ...]] = {
    "allowed_audio_types": ALLOWED_AUDIO_TYPES_DEFAULTS_SHIPPED[:-1],
}

# gateway.telegram_enabled — whether the Telegram gateway starts at all.
#
# The behaviour site (daemon.py) defaulted this to True while the template,
# both setup-wizard display surfaces and every sibling gateway said False.
# Absence therefore meant "start the public gateway", and it only took a token
# in the environment to trigger it.
#
# ⚠ It never failed alone. `allowed_chat_ids` is the adjacent key in the same
# section, and empty/absent there meant "allow EVERY chat" — so the config
# that omitted one omitted the other, and the compound outcome was a bot live
# to anyone who found it while the status panel reported it off. They are
# fixed together because they fail together.
SHIPPED_TELEGRAM_ENABLED: bool = False

# security.denied_paths — the file boundary every path gate resolves against.
#
# ⚠ THE ABSENT KEY MEANT NO BOUNDARY AT ALL. `checker.py` did
# `[... for p in (denied_paths or [])]`, so a config omitting the key produced
# an EMPTY list and `read_file ~/.ssh/id_rsa` was permitted. Verified by
# outcome, not inferred: with the key present both `~/.ssh/id_rsa` and
# `/etc/shadow` are denied; with it absent, or with an empty `security:`
# section, both are ALLOWED.
#
# That mattered more than a single key normally would, because every path gate
# merged this week — grep/glob roots (#214), cron cwd (#215), task watch_dir
# (#216) — resolves against this list. The gating work was correct and rested
# on a key that need not exist.
#
# The command side never had this problem, and the reason is the model for the
# fix: `checker._ALWAYS_BLOCKED_PATTERNS` is a hardcoded floor applied BEFORE
# the config list, so `rm -rf /` is refused whether or not anyone wrote
# `denied_commands`. Paths now have both halves — this resolver for absence,
# and `checker._ALWAYS_DENIED_PATHS` as the structural floor beneath any
# config at all.
# ⚠ The three ``~``-relative entries covered ONLY the daemon user's home —
# `~` expands to whoever the process runs as, so another user's keys and env
# files were outside the boundary. All three are now home-agnostic globs.
# `/etc`, `/sys` and `/boot` are absolute and never had the gap.
#
# `.ssh` and `.gnupg` ALSO sit in `checker._ALWAYS_DENIED_PATHS`, so they hold
# beneath any config. `.config/*/*env` stays policy-only — env files are
# credential-bearing but an operator may have a legitimate reason to read one,
# and the floor should stay small enough to deserve being unoverridable.
#
# EVERY list Prometheus has shipped as the default, oldest first, read from the
# template's git history (2026-10-13). The NEWEST is the default. As with
# ALWAYS_LOADED_DEFAULTS_SHIPPED: to change the default, APPEND a list and leave
# the old ones. Setup copies the template, so every install holds the list of
# its day written out, and a config that holds one of them exactly did not
# choose it. ``resolve_denied_paths`` gives such a config the newest list; any
# other list, ``[]`` included, is the operator's and is used exactly as written.
DENIED_PATHS_DEFAULTS_SHIPPED: tuple[tuple[str, ...], ...] = (
    # The initial commit's template (cfebf6c, 2026-04-20).
    ("/etc", "/sys", "/boot", "~/.ssh"),
    # + the config file, relative (647f824, 2026-04-21). The gate now refuses a
    # relative entry at boot and denies its own config file by itself.
    ("/etc", "/sys", "/boot", "~/.ssh", "config/prometheus.yaml"),
    # Absolute-only, + .gnupg and credential env files (b741494, 2026-08-12).
    ("/etc", "/sys", "/boot", "~/.ssh", "~/.gnupg", "~/.config/*/*env"),
    # Any home, not just the daemon's (bef0729, 2026-08-15): v0.9.0 to v0.9.8.
    ("/etc", "/sys", "/boot", "/*/.ssh", "/*/.gnupg", "/*/.config/*/*env"),
    # + the same-Mac pairing directories, whose pair.secret mints an OWNER
    # device token (config/local_pairing.py); they sit in the floor too.
    ("/etc", "/sys", "/boot", "/*/.ssh", "/*/.gnupg", "/*/.config/*/*env",
     "/*/Library/Application Support/Prometheus/pairing",
     "/*/.local/share/prometheus/pairing"),
    # + the device registry (devices.db and its -wal/-shm/-journal), which says
    # who may call the API, who is an owner and which device may run desktop
    # tasks; it sits in the floor too.
    ("/etc", "/sys", "/boot", "/*/.ssh", "/*/.gnupg", "/*/.config/*/*env",
     "/*/Library/Application Support/Prometheus/pairing",
     "/*/.local/share/prometheus/pairing",
     "/*/.prometheus/data/devices.db*"),
    # + the scheduled-jobs schedule, its logs and the scheduler's PID file, read live by the cron scheduler; a
    # planted job runs as the owner. By prefix, so the schedule's .tmp and .corrupt side files are covered.
    ("/etc", "/sys", "/boot", "/*/.ssh", "/*/.gnupg", "/*/.config/*/*env",
     "/*/Library/Application Support/Prometheus/pairing",
     "/*/.local/share/prometheus/pairing",
     "/*/.prometheus/data/devices.db*",
     "/*/.prometheus/data/cron_jobs.json*",
     "/*/.prometheus/data/cron_history.jsonl*",
     "/*/.prometheus/data/cron_undelivered.jsonl*",
     "/*/.prometheus/data/cron_scheduler.pid*"),
    # + the machine's private keys (node/: node.key and instance.key, which paired apps pin), the MCP store,
    # whose servers the daemon starts at boot with their own credentials, and the xAI OAuth tokens; all three
    # sit in the floor too.
    ("/etc", "/sys", "/boot", "/*/.ssh", "/*/.gnupg", "/*/.config/*/*env",
     "/*/Library/Application Support/Prometheus/pairing",
     "/*/.local/share/prometheus/pairing",
     "/*/.prometheus/data/devices.db*",
     "/*/.prometheus/data/cron_jobs.json*",
     "/*/.prometheus/data/cron_history.jsonl*",
     "/*/.prometheus/data/cron_undelivered.jsonl*",
     "/*/.prometheus/data/cron_scheduler.pid*",
     "/*/.prometheus/node",
     "/*/.prometheus/data/mcp_servers.json*",
     "/*/.prometheus/xai_oauth.json*"),
    # + the pause-everything state, read at boot: a shell that removed it would undo an emergency stop at the next
    # restart. By prefix, so the daemon's pause.json.<hex>.tmp is covered.
    ("/etc", "/sys", "/boot", "/*/.ssh", "/*/.gnupg", "/*/.config/*/*env",
     "/*/Library/Application Support/Prometheus/pairing",
     "/*/.local/share/prometheus/pairing",
     "/*/.prometheus/data/devices.db*",
     "/*/.prometheus/data/cron_jobs.json*",
     "/*/.prometheus/data/cron_history.jsonl*",
     "/*/.prometheus/data/cron_undelivered.jsonl*",
     "/*/.prometheus/data/cron_scheduler.pid*",
     "/*/.prometheus/node",
     "/*/.prometheus/data/mcp_servers.json*",
     "/*/.prometheus/xai_oauth.json*",
     "/*/.prometheus/data/pause.json*"),
    # + the credentials folder, whole (~/.config/prometheus: the env file, its backups, the APNs signing key and any
    # token beside them); it sits in the floor too.
    ("/etc", "/sys", "/boot", "/*/.ssh", "/*/.gnupg", "/*/.config/*/*env",
     "/*/Library/Application Support/Prometheus/pairing",
     "/*/.local/share/prometheus/pairing",
     "/*/.prometheus/data/devices.db*",
     "/*/.prometheus/data/cron_jobs.json*",
     "/*/.prometheus/data/cron_history.jsonl*",
     "/*/.prometheus/data/cron_undelivered.jsonl*",
     "/*/.prometheus/data/cron_scheduler.pid*",
     "/*/.prometheus/node",
     "/*/.prometheus/data/mcp_servers.json*",
     "/*/.prometheus/xai_oauth.json*",
     "/*/.prometheus/data/pause.json*",
     "/*/.config/prometheus"),
    # + the MCP OAuth token store (mcp/oauth.py) and its temp side file; it sits in the floor too.
    ("/etc", "/sys", "/boot", "/*/.ssh", "/*/.gnupg", "/*/.config/*/*env",
     "/*/Library/Application Support/Prometheus/pairing",
     "/*/.local/share/prometheus/pairing",
     "/*/.prometheus/data/devices.db*",
     "/*/.prometheus/data/cron_jobs.json*",
     "/*/.prometheus/data/cron_history.jsonl*",
     "/*/.prometheus/data/cron_undelivered.jsonl*",
     "/*/.prometheus/data/cron_scheduler.pid*",
     "/*/.prometheus/node",
     "/*/.prometheus/data/mcp_servers.json*",
     "/*/.prometheus/xai_oauth.json*",
     "/*/.prometheus/data/pause.json*",
     "/*/.config/prometheus",
     "/*/.prometheus/data/mcp_oauth.json*"),
    # + the security gate's audit store (data/security: audit.db and permission_audit.jsonl), whose rows hold the
    # full reasons of safety-check refusals the model is shown only generically; it sits in the floor too.
    ("/etc", "/sys", "/boot", "/*/.ssh", "/*/.gnupg", "/*/.config/*/*env",
     "/*/Library/Application Support/Prometheus/pairing",
     "/*/.local/share/prometheus/pairing",
     "/*/.prometheus/data/devices.db*",
     "/*/.prometheus/data/cron_jobs.json*",
     "/*/.prometheus/data/cron_history.jsonl*",
     "/*/.prometheus/data/cron_undelivered.jsonl*",
     "/*/.prometheus/data/cron_scheduler.pid*",
     "/*/.prometheus/node",
     "/*/.prometheus/data/mcp_servers.json*",
     "/*/.prometheus/xai_oauth.json*",
     "/*/.prometheus/data/pause.json*",
     "/*/.config/prometheus",
     "/*/.prometheus/data/mcp_oauth.json*",
     "/*/.prometheus/data/security"),
    # + per-bot persistent Chromium browser profiles (cookies/session storage; Phase 4); floored too.
    ("/etc", "/sys", "/boot", "/*/.ssh", "/*/.gnupg", "/*/.config/*/*env",
     "/*/Library/Application Support/Prometheus/pairing",
     "/*/.local/share/prometheus/pairing",
     "/*/.prometheus/data/devices.db*",
     "/*/.prometheus/data/cron_jobs.json*",
     "/*/.prometheus/data/cron_history.jsonl*",
     "/*/.prometheus/data/cron_undelivered.jsonl*",
     "/*/.prometheus/data/cron_scheduler.pid*",
     "/*/.prometheus/node",
     "/*/.prometheus/data/mcp_servers.json*",
     "/*/.prometheus/xai_oauth.json*",
     "/*/.prometheus/data/pause.json*",
     "/*/.config/prometheus",
     "/*/.prometheus/data/mcp_oauth.json*",
     "/*/.prometheus/data/security",
     "/*/.prometheus/bots/*/browser-profile"),
    # + Sign in with ChatGPT OAuth tokens (providers/chatgpt_oauth.py); floored too.
    ("/etc", "/sys", "/boot", "/*/.ssh", "/*/.gnupg", "/*/.config/*/*env",
     "/*/Library/Application Support/Prometheus/pairing",
     "/*/.local/share/prometheus/pairing",
     "/*/.prometheus/data/devices.db*",
     "/*/.prometheus/data/cron_jobs.json*",
     "/*/.prometheus/data/cron_history.jsonl*",
     "/*/.prometheus/data/cron_undelivered.jsonl*",
     "/*/.prometheus/data/cron_scheduler.pid*",
     "/*/.prometheus/node",
     "/*/.prometheus/data/mcp_servers.json*",
     "/*/.prometheus/xai_oauth.json*",
     "/*/.prometheus/data/pause.json*",
     "/*/.config/prometheus",
     "/*/.prometheus/data/mcp_oauth.json*",
     "/*/.prometheus/data/security",
     "/*/.prometheus/bots/*/browser-profile",
     "/*/.prometheus/chatgpt_oauth.json*"),
)

SHIPPED_DENIED_PATHS: tuple[str, ...] = DENIED_PATHS_DEFAULTS_SHIPPED[-1]


def always_loaded_origin(deferred_cfg: dict | None) -> str:
    """Where a ``tools.deferred_loading`` section's ``always_loaded`` comes from.

    * key ABSENT (or null) -> :data:`ALWAYS_LOADED_ABSENT`.
    * a list EQUAL, item for item and in order, to any set in
      :data:`ALWAYS_LOADED_DEFAULTS_SHIPPED` -> :data:`ALWAYS_LOADED_SHIPPED`.
      Exact on purpose: a list that differs in any way, order included, may be
      a choice, and a choice is never replaced.
    * anything else -> :data:`ALWAYS_LOADED_PINNED`, ``[]`` included.
    """
    configured = (deferred_cfg or {}).get("always_loaded")
    if configured is None:
        return ALWAYS_LOADED_ABSENT
    if (isinstance(configured, (list, tuple))
            and tuple(configured) in ALWAYS_LOADED_DEFAULTS_SHIPPED):
        return ALWAYS_LOADED_SHIPPED
    return ALWAYS_LOADED_PINNED


def resolve_always_loaded(deferred_cfg: dict | None) -> list[str]:
    """The tool names advertised under deferred loading, for a
    ``tools.deferred_loading`` section.

    Absent, or a set Prometheus itself shipped as the default ->
    :data:`SHIPPED_ALWAYS_LOADED`, the newest. So an install whose config setup
    wrote, or copied from the template, follows the shipped default across
    upgrades. Any other value is the operator's and is used exactly as written:
    ``[]`` advertises nothing, on purpose (FL-2u).
    """
    if always_loaded_origin(deferred_cfg) == ALWAYS_LOADED_PINNED:
        return list((deferred_cfg or {})["always_loaded"])
    return list(SHIPPED_ALWAYS_LOADED)


def denied_paths_is_earlier_default(security_cfg: dict | None) -> bool:
    """The section holds, exactly and in order, a ``denied_paths`` list an EARLIER
    version shipped as the default (not the newest one, which is simply in force)."""
    value = (security_cfg or {}).get("denied_paths")
    return (isinstance(value, list)
            and tuple(str(v) for v in value) in DENIED_PATHS_DEFAULTS_SHIPPED[:-1])


def resolve_denied_paths(security_cfg: dict | None) -> list[str]:
    """The denied-path list for a security config section.

    * key ABSENT (or null) -> :data:`SHIPPED_DENIED_PATHS`.
    * a list EQUAL, item for item and in order, to any list in
      :data:`DENIED_PATHS_DEFAULTS_SHIPPED` -> :data:`SHIPPED_DENIED_PATHS`, the
      newest. Setup wrote the default of its day into the config; that was not
      a choice, and pinning it would keep every upgraded install on an old list.
    * any other LIST -> that list verbatim, **including ``[]``**.

    The empty-list case is honoured deliberately, and it is safe here in a way
    it would not have been before: `checker._ALWAYS_DENIED_PATHS` still denies
    the credential locations regardless. So an operator who writes
    ``denied_paths: []`` gets what they asked for — no *policy* denials — and
    still cannot hand an agent their private keys.

    Absence is NOT that statement. It is a config written before the key
    existed, or trimmed by hand, and collapsing the two with
    ``cfg.get(k) or []`` is exactly what made the boundary vanish.
    """
    value = (security_cfg or {}).get("denied_paths")
    if isinstance(value, list):
        listed = [str(v) for v in value]
        if tuple(listed) in DENIED_PATHS_DEFAULTS_SHIPPED:
            return list(SHIPPED_DENIED_PATHS)
        return listed
    return list(SHIPPED_DENIED_PATHS)


def resolve_telegram_enabled(gateway_cfg: dict | None) -> bool:
    """Whether the Telegram gateway may start.

    Absent -> :data:`SHIPPED_TELEGRAM_ENABLED` (False). Every writer of a
    config writes this key explicitly (``setup_wizard``, ``cli/init``,
    ``web/setup_server``, ``cli/migrate``), so an absent key means a
    hand-written or hand-trimmed config — not an operator's decision to run a
    public gateway.
    """
    value = (gateway_cfg or {}).get("telegram_enabled")
    if value is None:
        return SHIPPED_TELEGRAM_ENABLED
    return bool(value)


def resolve_allowed_chat_ids(gateway_cfg: dict | None) -> list[int]:
    """The chats permitted to drive the agent over Telegram.

    Returns the configured ids, or an EMPTY list — and empty is refused by the
    caller rather than treated as "no restriction". ``daemon`` will not start
    the gateway on an empty result, and ``PlatformConfig.chat_allowed`` denies
    on empty, so the two layers disagree about nothing.

    ⚠ THIS DELIBERATELY DIVERGES FROM ``resolve_media_allowlist`` ABOVE, and
    the divergence is the point. There, an explicit ``[]`` is honoured as the
    operator's opt-out, because "accept any file type" is a coherent thing to
    want. Here it is not: an unrestricted chat allowlist hands an agent with
    shell access to anyone who finds the bot, and there is no configuration in
    which that is the intent.

    The second reason is sharper. The shipped template writes
    ``allowed_chat_ids: []`` as its PLACEHOLDER. Honouring ``[]`` verbatim —
    the #141 rule — would mean every fresh install is open to the world the
    moment someone flips ``telegram_enabled: true``. The #141 analogy holds
    for media types and breaks exactly here, so absent and ``[]`` are treated
    identically and both are refused upstream.
    """
    value = (gateway_cfg or {}).get("allowed_chat_ids")
    if not isinstance(value, list):
        return []
    out: list[int] = []
    for v in value:
        try:
            out.append(int(v))
        except (TypeError, ValueError):
            # A malformed entry is neither an allow nor a crash: dropping it
            # shrinks the allowlist, which is the fail-closed direction, and
            # an allowlist that ends up empty is refused by the caller
            # (CROSS-CUTTING §8 — a control must not fail by exception).
            continue
    return out


def resolve_owner_user_ids(section: dict | None) -> list[str]:
    """``owner_user_ids`` from a gateway config section, as platform user ids (text). Empty when absent.

    The owner is the only person on a chat gateway who may approve tool calls, change what the agent may do, or
    teach it (gateway trust). What empty means differs per gateway, and is decided in ``PlatformConfig.owner_ids``:
    Telegram falls back to the private chats in ``allowed_chat_ids``, Discord to the bot application's owner,
    Slack to nobody.
    """
    value = (section or {}).get("owner_user_ids")
    if not isinstance(value, list):
        return []
    return [str(v).strip() for v in value if str(v).strip()]


def resolve_telegram_owner_ids(gateway_cfg: dict | None) -> list[int]:
    """The Telegram owner's user ids: ``gateway.owner_user_ids``, else the positive ``allowed_chat_ids`` (a private
    chat's id IS its user's id). One answer for approvals, desktop tasks and pairing prompts."""
    explicit: list[int] = []
    for v in resolve_owner_user_ids(gateway_cfg):
        try:
            explicit.append(int(v))
        except ValueError:
            continue  # not a Telegram id: it names nobody, which shrinks the owner set (fail closed)
    if explicit:
        return explicit
    return [chat for chat in resolve_allowed_chat_ids(gateway_cfg) if chat > 0]


def resolve_owner_chat_id(gateway_cfg: dict | None) -> int | None:
    """The Telegram chat for what is the owner's alone and has no chat of its own, or ``None`` to send none:
    tool-approval prompts for a request raised elsewhere (a worker's, a non-Telegram session's), cron-failure
    notices with the resend queue, and the heartbeat's background-task notices.

    Always a PRIVATE chat. A Telegram private chat's id is positive and equals the user's own id; a group,
    supergroup or channel id is negative, and everything sent there is read by its members. In order:

    1. ``gateway.briefing_chat_id``, when it is private. A group there is refused for these, with a WARNING.
    2. the owner's private chat: the first of :func:`resolve_telegram_owner_ids` (``gateway.owner_user_ids``,
       else the private chats in ``allowed_chat_ids``).
    3. nothing — with a WARNING when Telegram has allowed chats but none of them is private and no owner is set.
       An approval prompt then still waits in Beacon and the API; it is just not posted.

    This replaces ``allowed_chat_ids[0]`` (the approvals chat) and ``briefing_chat_id or allowed_chat_ids[0]``
    (the notices chat), which took a group whenever one was listed first. A quoted number is accepted
    (``"456"`` -> 456), matching :func:`_positive_int`; a bool is not a chat id.
    """
    cfg = gateway_cfg or {}
    raw = cfg.get("briefing_chat_id")
    briefing = 0
    if not isinstance(raw, bool):
        try:
            briefing = int(raw)  # type: ignore[call-overload]
        except (TypeError, ValueError):
            briefing = 0
    if briefing > 0:
        return briefing
    if briefing < 0:
        _log.warning(
            "gateway.briefing_chat_id is a group or channel (%d): approval prompts and the daemon's own notices "
            "go only to a private chat, so it is not used for them. Set briefing_chat_id to your private chat's id.",
            briefing,
        )
    owners = [o for o in resolve_telegram_owner_ids(cfg) if o > 0]
    if owners:
        return owners[0]
    if resolve_allowed_chat_ids(cfg):
        _log.warning(
            "No private Telegram chat for approval prompts and the daemon's own notices: gateway.allowed_chat_ids "
            "lists only groups and gateway.owner_user_ids is empty, so none will be sent. Set "
            "gateway.briefing_chat_id (or gateway.owner_user_ids) to your private chat's id.",
        )
    return None


# ---------------------------------------------------------------------------
# Resolvers — THE single reader for each absence-hostile key.
#
# One function per key, not a fallback repeated at each call site. Four
# separate ``sec.get("workspace_root")`` calls is the shape §1b warns about:
# "six edits and a seventh next quarter". ``tests/test_absence_hostile_keys``
# asserts nothing outside this module reads these keys directly.
# ---------------------------------------------------------------------------

def resolve_max_tool_iterations(model_cfg: dict | None) -> int:
    """The local tool-call ceiling for a ``model:`` config section.

    ONE source of truth on purpose. This value was previously written out at
    eight separate sites (four code defaults of 25, the LoopContext dataclass,
    two AgentLoop signatures, the shipped template) and had ALREADY drifted --
    live ran 50 against a template of 25, a divergence
    ``docs/sprints/SPRINT-CONSENT.md`` names explicitly because the config
    drift guard checks key PRESENCE and cannot see a value mismatch. Raising
    the number by editing eight sites would have guaranteed a ninth.

    Absent, blank or non-integer -> :data:`SHIPPED_MAX_TOOL_ITERATIONS`.
    """
    return _positive_int(
        (model_cfg or {}).get("max_tool_iterations"), SHIPPED_MAX_TOOL_ITERATIONS
    )


def resolve_max_tool_iterations_cloud(model_cfg: dict | None) -> int:
    """The cloud tool-call ceiling. See :func:`resolve_max_tool_iterations`."""
    return _positive_int(
        (model_cfg or {}).get("max_tool_iterations_cloud"),
        SHIPPED_MAX_TOOL_ITERATIONS_CLOUD,
    )


def resolve_max_turns(model_cfg: dict | None) -> int:
    """The model-round ceiling for one turn. See :data:`SHIPPED_MAX_TURNS`.

    Absent, blank, non-integer, zero or negative -> :data:`SHIPPED_MAX_TURNS`.
    """
    return _positive_int((model_cfg or {}).get("max_turns"), SHIPPED_MAX_TURNS)


def _positive_int(value: object, fallback: int) -> int:
    """Coerce a config value to a POSITIVE int, else the shipped default.

    A zero or negative ceiling would halt every turn on its first tool batch,
    so it is treated as "not configured" rather than obeyed.

    A quoted number IS obeyed: ``int("100")`` parses, so a hand-edited YAML
    that writes ``max_tool_iterations: "100"`` gets 100, not the default.
    (This paragraph previously claimed the opposite. Corrected 2026-09-08
    after measuring it — the claim had been wrong since the function was
    written, and `config/divergence.py` classified against the docstring
    rather than the behaviour until the measurement caught it.)
    """
    try:
        n = int(value)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return fallback
    return n if n > 0 else fallback


def resolve_workspace_root(security_cfg: dict | None) -> str | list[str]:
    """The workspace root(s) for a security config section.

    Names where write_file/edit_file may write unprompted — not a
    filesystem confinement; see the module comment above.

    Absent or blank -> :data:`SHIPPED_WORKSPACE_ROOT`. Never None: a None
    reaching ``SecurityGate`` disables confinement entirely, which is the
    defect this exists to close.

    ``SecurityGate(workspace_root=None)`` still means "no confinement" — that
    is a deliberate API choice used by 39 of its 43 construction sites (tests,
    and callers confined another way). What must never happen is a *config*
    that merely omits the key landing on it.
    """
    value = (security_cfg or {}).get("workspace_root")
    if isinstance(value, str) and value.strip():
        return value
    if isinstance(value, list):
        roots = [v for v in value if isinstance(v, str) and v.strip()]
        if roots:
            return roots
    return SHIPPED_WORKSPACE_ROOT


def resolve_media_allowlist(media_cfg: dict | None, key: str) -> list[str]:
    """One inbound MIME allowlist for the gateway media section.

    * key ABSENT (or null/blank) -> the shipped allowlist.
    * a list EQUAL, item for item and in order, to an earlier shipped default
      (:data:`ALLOWED_AUDIO_TYPES_DEFAULTS_SHIPPED`) -> the shipped allowlist.
      Setup wrote the list of its day; pinning it kept every pre-#902 install
      refusing m4a and WebM.
    * any other LIST -> that list verbatim, **including ``[]``**.

    The empty-list case is load-bearing and deliberate: the template documents
    ``[]`` as "no restriction for that kind", and an operator who wrote it
    meant it. Absence is not that statement — it is a config written before
    the key existed. Collapsing the two with ``cfg.get(key) or []`` is exactly
    what left every pre-#141 install with no type filtering.

    A blank/``null`` value resolves to the SHIPPED list, not to "no
    restriction": ``allowed_image_types:`` with nothing after it is a
    half-written key, and the fail-closed reading is the safe one on a
    surface exposed to the public internet.
    """
    shipped = _SHIPPED_MEDIA_ALLOWLISTS[key]
    value = (media_cfg or {}).get(key)
    if isinstance(value, list) and not media_allowlist_is_earlier_default(media_cfg, key):
        return list(value)
    return list(shipped)


def media_allowlist_is_earlier_default(media_cfg: dict | None, key: str) -> bool:
    """The media section holds, exactly and in order, an allowlist an EARLIER
    version shipped as the default for ``key`` (not the newest one)."""
    value = (media_cfg or {}).get(key)
    return (isinstance(value, list)
            and tuple(str(v) for v in value) in _EARLIER_MEDIA_ALLOWLISTS.get(key, ()))

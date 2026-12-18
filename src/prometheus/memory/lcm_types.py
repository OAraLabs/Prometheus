"""Data types for Lossless Context Management (LCM).

Defines the core dataclasses used by the LCM DAG-based compression system
for conversation compaction and context assembly.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from uuid import uuid4


@dataclass
class MessagePart:
    """A chunk of a conversation message."""

    role: str
    content: str
    timestamp: float = field(default_factory=time.time)
    message_id: str = field(default_factory=lambda: uuid4().hex)
    session_id: str = ""
    turn_index: int = 0
    token_count: int = 0
    # Durable SQLite rowid, populated by the store on insert/read. Monotonic, unique,
    # restart-stable (the store is append-only) — the canonical on-the-wire message id.
    # 0 means "not yet persisted / unknown".
    row_id: int = 0
    # Lossless JSON of the structured content blocks (text / tool_use / tool_result), persisted
    # alongside the flat-text ``content``. ``None`` for legacy rows written before this field
    # existed (unrecoverable). Added LAST so positional MessagePart construction stays valid.
    content_json: str | None = None
    # Trust provenance for the turn this part belongs to — persisted so the
    # inject_turn tag survives the LCM write→read round-trip. Defaults are the
    # SAFE history values: a caller (or legacy row) that omits them reads back as
    # a trusted user turn, NEVER mis-tagged as untrusted. Injected turns (e.g. a
    # task_supervisor result) pass their real values explicitly (is_trusted=False).
    # Appended last so positional MessagePart construction stays valid.
    provenance: str = "user"
    is_trusted: bool = True
    # Who wrote a gateway turn ("telegram:<user id>", ...): the owner or a member of a group chat. None for every
    # other surface and for rows written before it existed. Appended last, like the fields above.
    author: str | None = None


@dataclass
class SummaryNode:
    """A node in the summary DAG.

    Leaf nodes have not yet been summarised further (is_leaf=True).
    Depth 0 nodes are direct summaries of raw messages; higher depths
    summarise earlier summaries.
    """

    id: str = field(default_factory=lambda: uuid4().hex)
    parent_ids: list[str] = field(default_factory=list)
    source_message_ids: list[str] = field(default_factory=list)
    summary_text: str = ""
    depth: int = 0
    token_count: int = 0
    created_at: float = field(default_factory=time.time)
    is_leaf: bool = True


@dataclass
class CompactionConfig:
    """Tunable settings for the compaction engine."""

    context_threshold: int = 18_000
    """Token budget before compaction is triggered."""

    fresh_tail_count: int = 32
    """Number of most-recent messages to keep uncompacted."""

    summary_model: str = "default"
    """Model identifier used for summarisation calls."""

    max_summary_depth: int = 5
    """Maximum DAG depth before refusing further compaction."""

    compaction_batch_size: int = 10
    """Number of messages to compact in a single pass."""

    summarizer_thinking: str = ""
    """Internal summarizer thinking profile ('', 'off', 'low', 'on')."""

    summarizer_max_tokens: int = 1024
    """Hard output token cap for internal LCM summary calls."""

    summarizer_timeout_seconds: float = 45.0
    """Wall-clock timeout in seconds for each internal LCM summary call."""


@dataclass
class AssemblyResult:
    """Result of assembling context from the LCM stores."""

    summaries: list[SummaryNode] = field(default_factory=list)
    fresh_messages: list[MessagePart] = field(default_factory=list)
    total_tokens: int = 0
    compression_ratio: float = 1.0
    # The two halves ``total_tokens`` is the sum of. The assembler has always
    # computed both and then discarded them by adding them together, so this is
    # the SAME arithmetic surfaced rather than a second estimate: by
    # construction fresh_tokens + summary_tokens == total_tokens. That identity
    # is what makes a segmented bar honest — a split derived by re-estimating
    # the two lists separately could disagree with the total it is drawn
    # inside, and the viewer would have no way to tell.
    #
    # Default 0/0 keeps positional construction valid for older callers; a
    # result built without them reports a total with no split, which consumers
    # must render as unsegmented rather than as "all fresh".
    fresh_tokens: int = 0
    summary_tokens: int = 0


@dataclass
class CompactionResult:
    """Result of a single compaction pass."""

    summaries_created: int = 0
    messages_compacted: int = 0
    new_depth: int = 0
    tokens_saved: int = 0


@dataclass
class LCMStats:
    """Runtime statistics for the LCM system."""

    total_messages: int = 0
    total_summaries: int = 0
    max_depth: int = 0
    total_compactions: int = 0
    last_compaction_at: float | None = None

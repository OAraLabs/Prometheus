"""Prune denied paths out of a read tool's results.

WHY PRUNE RATHER THAN REFUSE
-----------------------------
The security gate refuses a search whose ROOT is itself denied — there is
nothing legitimate to return from ``grep --root ~/.ssh``. But a root that
merely *contains* a denied path (``~`` contains ``~/.ssh``) is the common,
legitimate case, and refusing it outright has a cost the measurement makes
concrete: across 399 recorded grep/glob calls, refusing on "contains" would
have blocked exactly one — while making ``grep --root ~`` unusable for every
future call.

The behavioural argument is the stronger one. Refusing a broad search
teaches the model to route around the boundary, and we have watched it do
precisely that with ``bash`` — the file tools are confined and the shell is
not, so a blocked file tool becomes a shell command. A boundary that makes
the sanctioned path unusable does not prevent the read; it relocates it
somewhere with no boundary at all.

So: return the legitimate hits, minus anything under a denied path, and say
that something was withheld. The secret stays unread and the tool stays
worth using.

DEFENCE IN DEPTH, NOT THE ONLY CONTROL. The gate is the primary check and
runs first; this is the second layer, and it also covers construction sites
that build tools without a gate at all.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Iterable, Sequence

from prometheus.security.path_guard import matches_any_denied

log = logging.getLogger(__name__)


def resolve_denied(denied_paths: Iterable[str] | None) -> tuple[str, ...]:
    """Normalise the configured denied paths to absolute matcher entries.

    Entries are returned as STRINGS and matched with :func:`matches_any_denied`,
    NOT expanded against the filesystem. Expansion was the defect: the gate
    matches ``/*/.ssh`` with ``fnmatch`` (where ``*`` spans ``/``) but this layer
    expanded it with ``Path.glob`` (where ``*`` is one component), so
    ``Path('/').glob('*/.ssh')`` returned ``[]`` and the shipped credential floor
    resolved to nothing here while the gate denied the same path. Keeping the
    pattern as a pattern makes the two layers symmetric by construction — there
    is no second interpretation of the entry left to drift.

    A relative entry is skipped with a warning rather than resolved: resolving it
    against the daemon's cwd is the exact defect ``_normalise_denied_path``
    raises on at boot, and this layer must not quietly reinstate it.

    The gate's credential floor (``checker._ALWAYS_DENIED_PATHS``) and this
    process's pairing directory come first, whatever was configured. They were
    the gate's alone, so ``denied_paths: []``, or a config written before an
    entry was added to the floor, left ``grep --root ~`` free to print a
    floored file: the root is not denied, and the prune saw only the config.
    """
    from prometheus.config.local_pairing import pairing_dir
    from prometheus.config.paths import data_dir_path
    from prometheus.permissions.checker import _ALWAYS_DENIED_PATHS, _this_process_state
    from prometheus.permissions.confinement import DATA_TRUSTED_FILES

    # The device registry and the scheduled-jobs files of THIS process's data directory, wherever
    # PROMETHEUS_DATA_DIR or PROMETHEUS_CONFIG_DIR moved it, as the gate denies them.
    data = data_dir_path().expanduser().resolve()
    moved = [str(data / "devices.db") + "*", *(str(data / name) + "*" for name in DATA_TRUSTED_FILES)]
    out: list[str] = []
    for raw in (*_ALWAYS_DENIED_PATHS, str(pairing_dir().resolve()), *_this_process_state(writes=False), *moved,
                *(denied_paths or ())):
        text = str(raw).strip()
        if not text:
            continue
        expanded = str(Path(text).expanduser())
        if not Path(expanded).is_absolute():
            log.warning(
                "denied_paths entry %r is not absolute — skipping it in the "
                "prune layer rather than resolving it against the daemon's cwd "
                "(the gate refuses to start on such an entry)",
                text,
            )
            continue
        if expanded not in out:
            out.append(expanded)
    return tuple(out)


def is_denied(path: Path | str, denied: Sequence[str]) -> bool:
    """True when *path* is denied by any entry.

    ⚠ SHARES THE PREDICATE, NOT THE RESOLVER, and the difference is
    load-bearing. This said "the SAME matcher the gate uses", which is false
    and was read by two people as meaning the gate inherited this function's
    behaviour. What is actually shared is ``path_guard.denying_entry`` — the
    decision (since WP-X.27 it also compares each entry's resolved spelling
    and, failing that, file identity). The gate (``checker.py``) and workspace
    binding (``context/workspace.py``) each resolve the path THEMSELVES and
    call it directly; neither goes through ``matches_any_denied``. So when
    the resolver here failed open, it did not follow that the write gate did
    — and it did not. Say which part is shared, because "same matcher" made
    a read/disclosure bug look like a write-gate bug.

    Fails closed on a path that cannot be resolved (broken symlink, loop): a path
    we cannot reason about is not one to hand back from inside a search that may
    be rooted anywhere.
    """
    from prometheus.config.paths import held_sensitive_entry

    try:
        if held_sensitive_entry(Path(path).resolve()) is not None:   # a voice device's grep/glob skip them too
            return True
    except (OSError, RuntimeError):
        return True
    if not denied:
        return False
    return matches_any_denied(path, denied)


def withheld_note(count: int) -> str:
    """The line appended when results were pruned.

    Stated rather than silent: a caller who cannot tell a complete result
    from a filtered one will read absence as proof, and that is how a
    boundary becomes a source of wrong conclusions.
    """
    if count <= 0:
        return ""
    noun = "path" if count == 1 else "paths"
    # "or could not be verified" is not hedging — the guard fails CLOSED on a
    # path it cannot resolve, so a file removed mid-scan is withheld WITHOUT
    # being a deny-rule hit. Claiming "under a denied path" for it would name
    # a rule the operator could then go and look for, and not find. The reader
    # is told what is certain: it was withheld, and here are the two reasons
    # that can produce that. No taxonomy, and no counting the two apart:
    # distinguishing them would mean the matcher reporting WHY, which is a
    # wider change than an honest sentence needs.
    return (
        f"\n\n[{count} {noun} withheld: under a denied path "
        f"(security.denied_paths), or could not be verified]"
    )

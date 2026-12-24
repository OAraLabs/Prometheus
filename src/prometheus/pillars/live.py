"""The live switch for the shadow seam: one slot every turn reads, swapped without a restart.

WHY THIS EXISTS
---------------
The settings API (``PUT /api/pillars/{id}``) turns a pillar on or off, or changes whether it reads messages, while
the daemon runs. The seam used to be built once at boot and handed to the loop as a plain object, so a change needed
a restart. Now both loop construction sites (the web bridge's ``LoopContext`` and ``AgentLoop``) hold this slot
instead, and ``run_loop`` resolves it ONCE per turn, on the turn's own context copy, to whatever seam is current at
that moment (possibly none).

THE RULES
---------
* **A turn finishes as it started.** :meth:`ShadowSlot.lease` pins the current seam for the turn. A swap installs
  the new seam for the NEXT turn; the old one stays open while any turn still holds it and is closed when the last
  of them releases it. A turn that started with the pillar off never sees it, and one that started with it on keeps
  recording to the seam it started with even if the owner switches it off mid-turn.
* **Nothing blocks the event loop.** A lease and a release are a lock and a counter. :meth:`ShadowSlot.swap` may join
  the old seam's worker (up to a few seconds), so callers run it in a thread (the route uses ``asyncio.to_thread``).
  A release that retires the last holder closes that seam on a background thread of its own.
* **Off costs a lease.** With no seam in the slot, ``lease()`` returns ``None`` as the turn's seam, and the turn is
  exactly the turn it was with ``shadow_seam=None``: every seam read downstream sees ``None``.

This module imports nothing heavy (no sqlite3, no subprocess): the daemon builds a slot on every boot, pillar or not.

Source: novel code for Prometheus, 2026-12-23.
"""

from __future__ import annotations

import logging
import threading
from typing import Any

log = logging.getLogger(__name__)


class SeamLease:
    """One turn's hold on the seam that was current when the turn began. ``release()`` is idempotent."""

    __slots__ = ("_slot", "seam", "_released")

    def __init__(self, slot: ShadowSlot, seam: Any) -> None:
        self._slot = slot
        self.seam = seam
        self._released = False

    def release(self) -> None:
        if self._released:
            return
        self._released = True
        if self.seam is not None:
            self._slot._release(self.seam)


def _close_in_background(seam: Any) -> None:
    def _close() -> None:
        try:
            seam.close()
        except Exception:  # noqa: BLE001 - closing a retired seam must never surface anywhere
            log.warning("pillars.shadow: error closing a retired seam", exc_info=True)

    threading.Thread(target=_close, name="pillars-shadow-retire", daemon=True).start()


class ShadowSlot:
    """Holds the daemon's current shadow seam (or none) and the seams retired while a turn still held them."""

    def __init__(self, seam: Any = None) -> None:
        self._lock = threading.Lock()
        self._seam = seam
        #: id(seam) -> how many turns hold it. A seam object is unhashable (a mutable dataclass), and an id is
        #: stable while the seam is referenced, which it is: by ``_seam``, by ``_retired`` or by a live lease.
        self._held: dict[int, int] = {}
        self._retired: dict[int, Any] = {}
        #: What the pillar last said about itself (version, model, network), kept across swaps so the settings
        #: view can still name a pillar that is idle after a switch. Only identifier-shaped values reach here.
        self.last_facts: dict[str, str | None] = {"version": None, "model": None, "network": None}
        #: Why the last build gave no seam although the config asked for one (one plain sentence), or None.
        self.build_problem: str | None = None

    @property
    def seam(self) -> Any:
        """The current seam, or None. For the settings view; a turn uses :meth:`lease`."""
        return self._seam

    def lease(self) -> SeamLease:
        """Pin the current seam for one turn. Cheap and non-blocking: call it on the event loop."""
        with self._lock:
            seam = self._seam
            if seam is not None:
                key = id(seam)
                self._held[key] = self._held.get(key, 0) + 1
        return SeamLease(self, seam)

    def _release(self, seam: Any) -> None:
        to_close = None
        with self._lock:
            key = id(seam)
            left = self._held.get(key, 0) - 1
            if left > 0:
                self._held[key] = left
            else:
                self._held.pop(key, None)
                to_close = self._retired.pop(key, None)
        if to_close is not None:
            _close_in_background(to_close)

    def held(self, seam: Any) -> int:
        """How many turns hold *seam* now (for tests and the log)."""
        with self._lock:
            return self._held.get(id(seam), 0)

    def swap(self, new_seam: Any) -> None:
        """Make *new_seam* (or None) the seam the next turn gets.

        The previous seam is closed now if no turn holds it, else by the release of the last turn that does.
        BLOCKING: closing joins the old seam's worker thread. Call it off the event loop.
        """
        close_now = None
        with self._lock:
            old = self._seam
            self._seam = new_seam
            if old is not None and old is not new_seam:
                if self._held.get(id(old), 0) > 0:
                    self._retired[id(old)] = old
                else:
                    close_now = old
        if close_now is not None:
            close_now.close()

    def close(self) -> None:
        """Daemon shutdown: close the current seam and every retired one. BLOCKING; call it off the event loop."""
        with self._lock:
            seams = [s for s in (self._seam, *self._retired.values()) if s is not None]
            self._seam = None
            self._retired.clear()
            self._held.clear()
        for seam in seams:
            try:
                seam.close()
            except Exception:  # noqa: BLE001 - shutdown goes on
                log.warning("pillars.shadow: error closing the seam", exc_info=True)

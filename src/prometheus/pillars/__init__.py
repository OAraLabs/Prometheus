"""Local pillars (hooks/1.0, hooks/1.1). Observe-only shadow seam.

A pillar is a locally installed package that advises the daemon over a
subprocess transport (docs/contracts/hooks.md). What exists here is the
observe-only SHADOW SEAM: the daemon sends content-free decision requests or
run events to the pillar, RECORDS its answer in telemetry with ``applied = 0``,
and never acts on the reply. The turn behaves byte-identically with the seam
on or off; any action a pillar takes goes through the daemon API with its own
scoped token, never through the seam's reply.
"""

- Connectors: a connector whose server stops, restarts or refuses a call no longer stops the daemon. Its card reads
  `failed` with the reason, its tools answer with an error that says so, and everything else keeps running. The same
  goes for a local connector that prints something that is not text. A connector that lost its connection stays off
  until you switch it off and on under Connectors or restart Prometheus: nothing reconnects by itself.
- Connectors: a call made after a connector's server went away answers at once. It used to wait for the tool timeout
  (5 minutes) or fail with an empty message. One exception: a call already running on a streamable HTTP server when
  that server dies still waits, until the timeout or until somebody opens the connector list.
- Connectors: adding a connector or switching one on no longer drops the next request from the same app, and a local
  connector that misses its connection timeout is stopped instead of left running.
- Connectors: one that is switched off, deleted or connected again while it is still connecting stays that way, and
  keeps its `allowed_tools`.
- Connectors: the reason a connection failed no longer repeats the connector's address or a header.
- Connectors: a server that goes silent during the handshake holds up the start for its connection timeout plus 10
  seconds at most, and several that do not answer the goodbye no longer add up at shutdown.

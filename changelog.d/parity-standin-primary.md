- Parity tooling: `scripts/parity/rerecord.py --standin-primary` serves the primary side from the committed
  exchanges too, so a re-record whose only request change is a tolerated one (e.g. `--tolerate-skill-tail
  SCENARIO:primary`) uses no live model and reads nothing from the deploy config. A re-record still runs on
  x86_64 Linux with the default root `/tmp/prometheus-parity`: the goldens carry that host's `- Architecture:`
  line and `/tmp` paths, which `normalize.py` leaves as they are. Tooling only; no golden changes.

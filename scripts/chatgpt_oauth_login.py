#!/usr/bin/env python3
"""Sign in with ChatGPT to use a ChatGPT Plus/Pro plan in OAra Prometheus.

Usage:
    uv run python scripts/chatgpt_oauth_login.py              # sign in
    uv run python scripts/chatgpt_oauth_login.py --status     # show current state
    uv run python scripts/chatgpt_oauth_login.py --models     # list account models
    uv run python scripts/chatgpt_oauth_login.py --logout     # revoke & sign out

Equivalent to `oara chatgpt-login`.
"""
from __future__ import annotations

import sys

from prometheus.cli.chatgpt_login import main

if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))

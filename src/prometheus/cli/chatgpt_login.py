"""CLI subcommand: ``oara chatgpt-login`` — Sign in with ChatGPT plan usage."""

from __future__ import annotations

import argparse
import sys
from datetime import datetime, timezone

from prometheus.providers import chatgpt_oauth


def add_chatgpt_login_subparser(subparsers: argparse._SubParsersAction) -> None:
    p = subparsers.add_parser(
        "chatgpt-login",
        help="Sign in with ChatGPT to use your ChatGPT Plus/Pro plan in OAra Prometheus",
    )
    p.add_argument("--status", action="store_true", help="Show active ChatGPT account and token status")
    p.add_argument("--logout", action="store_true", help="Revoke session and clear local ChatGPT tokens")
    p.add_argument("--models", action="store_true", help="List ChatGPT models available to the signed-in account")
    p.add_argument("--switch", metavar="CLIENT_ID", help="Switch active saved ChatGPT account by client_id")
    p.add_argument("--new-account", action="store_true", help="Register a new ChatGPT account/workspace")
    p.add_argument("--account", metavar="CLIENT_ID", help="Reauthorize a specific saved ChatGPT account")
    p.add_argument("--reconsent", action="store_true", help="Request consent again to enable ChatGPT plan usage")
    p.add_argument("--import-credentials", metavar="PATH", help="Import transferred SIWC credentials on a self-hosted VM (preserves local host ID)")
    p.add_argument(
        "--port",
        type=int,
        default=chatgpt_oauth.DEFAULT_CALLBACK_PORT,
        help=f"Loopback callback port on 127.0.0.1 (default: {chatgpt_oauth.DEFAULT_CALLBACK_PORT})",
    )
    p.add_argument("--no-open", action="store_true", help="Print the sign-in URL without opening a browser")


def run_chatgpt_login(args: argparse.Namespace) -> int:
    if getattr(args, "status", False):
        st = chatgpt_oauth.token_status()
        print(f"Host ID: {st.get('ext_agent_host_id') or '(not initialized)'}")
        if st["logged_in"]:
            exp = st.get("expires_at")
            exp_str = (
                datetime.fromtimestamp(exp, tz=timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
                if isinstance(exp, (int, float))
                else "unknown"
            )
            print(f"Active account: {st.get('email') or st.get('client_id')} ({st.get('client_id')})")
            print(f"ChatGPT plan usage: enabled (access token expires {exp_str})")
            print(f"Manage app limits: {chatgpt_oauth.CHATGPT_USAGE_SETTINGS_URL}")
        elif st["signed_in"]:
            print(f"Active account: {st.get('email') or st.get('client_id')} ({st.get('client_id')})")
            print("ChatGPT plan usage: DISABLED (missing chatgpt.tokens.use.direct scope).")
            print("Run `oara chatgpt-login --reconsent` to enable plan usage, or configure OPENAI_API_KEY.")
        else:
            print("Not signed in with ChatGPT. Run `oara chatgpt-login` to continue with ChatGPT.")
        accounts = st.get("accounts") or []
        if accounts:
            print("Saved registrations:")
            for a in accounts:
                marker = "*" if a.get("active") else " "
                state = "plan-enabled" if a.get("plan_usage_enabled") else ("signed-in" if a.get("signed_in") else "signed-out")
                print(f"  {marker} {a['client_id']}  {a.get('email') or a['label']}  [{state}]")
        return 0

    if getattr(args, "switch", None):
        if chatgpt_oauth.switch_account(args.switch):
            print(f"Switched active ChatGPT account to {args.switch}.")
            return 0
        print(f"Account not found: {args.switch}", file=sys.stderr)
        return 1

    if getattr(args, "import_credentials", None):
        try:
            store = chatgpt_oauth.import_credentials(args.import_credentials)
        except Exception as exc:
            print(f"Import failed: {exc}", file=sys.stderr)
            return 1
        print(f"Imported credentials (preserved local host ID: {store['ext_agent_host_id']}).")
        return 0

    if getattr(args, "logout", False):
        res = chatgpt_oauth.logout(client_id=getattr(args, "account", None))
        if not res["logged_out"]:
            print("Nothing to sign out — no active ChatGPT tokens stored.")
            return 0
        if res["remote_revoked"]:
            print("Signed out of ChatGPT and revoked renewable session remotely.")
        else:
            print("Cleared local ChatGPT tokens, but remote revocation was not confirmed.")
            print(f"You can disconnect OAra Prometheus in ChatGPT Settings: {chatgpt_oauth.CHATGPT_USAGE_SETTINGS_URL}")
        return 0

    if getattr(args, "models", False):
        try:
            models = chatgpt_oauth.list_models()
        except Exception as exc:
            print(f"Could not list models: {exc}", file=sys.stderr)
            return 1
        if not models:
            print("No list-visible models returned for this ChatGPT account.")
            return 0
        for m in models:
            print(f"{m['slug']:30s}  {m['display_name']}")
        return 0

    try:
        chatgpt_oauth.browser_login(
            port=getattr(args, "port", chatgpt_oauth.DEFAULT_CALLBACK_PORT),
            open_browser=not getattr(args, "no_open", False),
            new_account=getattr(args, "new_account", False),
            account_client_id=getattr(args, "account", None),
            force_consent=getattr(args, "reconsent", False),
        )
    except Exception as exc:
        print(f"Sign in with ChatGPT failed: {exc}", file=sys.stderr)
        return 1
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="oara chatgpt-login")
    sub = parser.add_subparsers()
    add_chatgpt_login_subparser(sub)
    ns = parser.parse_args(["chatgpt-login", *(argv if argv is not None else sys.argv[1:])])
    return run_chatgpt_login(ns)

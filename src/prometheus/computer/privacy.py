"""Password-manager vault floor and user private-app/site denylist for computer use.

THE FLOOR (never configurable to weaken)
----------------------------------------
Prometheus's password-field check skips screenshots whenever an input carries a
password/protected role, and per-app binding keeps unbound desktop apps out of
reach. One narrow gap remains: an *already-unlocked* password-manager vault (or
a bound browser switched to ``vault.bitwarden.com``, ``chrome://password-manager``,
``about:logins``, or a self-hosted Vaultwarden tab) may render secrets as
ordinary text with no ``<input type="password">`` node on screen.

:func:`is_vault_app` and :func:`is_vault_window` close that gap as a code
floor. No config key can remove or weaken a vault entry.

USER PRIVATE LIST (strictly additive)
-------------------------------------
``computer_use.privacy.private_apps`` and ``computer_use.privacy.private_sites``
let the operator name additional apps, window-title keywords, or domains (e.g.
banking apps or sites) that computer use must never bind to, observe/act on, or
capture thumbnails from. Every match fails closed without leaking window text
into prompts or logs.
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass
from typing import Any, Iterable, Mapping
from urllib.parse import urlsplit

#: Maximum entries per user privacy list (caps config & matching work).
MAX_PRIVATE_ENTRIES = 64
#: Maximum length of a single private-list entry.
MAX_PRIVATE_ENTRY_LEN = 120

#: Exact normalized bundle IDs / process names of OS & third-party password vaults.
VAULT_APP_EXACT: frozenset[str] = frozenset({
    "com.apple.passwords",
    "com.apple.passwords.menubarextra",
    "com.apple.keychainaccess",
    "keychain access",
    "passwords",
    "seahorse",
    "gnome-keyring",
    "kwalletmanager",
    "kwalletmanager5",
    "in.sinew.enpass-desktop",
    "keepassxc",
    "keepass",
})

#: Substring markers matching password-manager app names / bundle IDs.
_VAULT_APP_RE = re.compile(
    r"(?:1password|agilebits|bitwarden|vaultwarden|lastpass|dashlane|"
    r"nordpass|keepass(?:xc)?|keepersecurity|keeper\s*password|enpass|"
    r"roboform|strongbox|proton\s*\.?\s*pass|keychain\s*access)",
    re.IGNORECASE,
)

#: Exact browser hosts belonging to hosted password-manager vaults.
VAULT_URL_HOSTS: frozenset[str] = frozenset({
    "vault.bitwarden.com",
    "vault.bitwarden.eu",
    "passwords.google.com",
    "app.dashlane.com",
    "pass.proton.me",
    "app.nordpass.com",
    "online.roboform.com",
    "vault.zoho.com",
    "password-manager",
})

#: 1Password regional suffixes whose subdomains (except public marketing/docs)
#: host user vaults (e.g. ``my.1password.com``, ``acme.1password.eu``).
_ONEPASSWORD_SUFFIXES: tuple[str, ...] = (
    ".1password.com",
    ".1password.eu",
    ".1password.ca",
)
_ONEPASSWORD_PUBLIC_SUBS: frozenset[str] = frozenset({
    "www", "support", "blog", "developer", "releases", "status",
})

#: Browser internal schemes & host+path patterns for built-in password vaults.
_VAULT_URL_PATH_RE = re.compile(
    r"^(?:"
    r"lastpass\.com/vault(?:/|$)|"
    r"(?:[\w-]+\.)?keepersecurity\.\w+(?:\.\w+)?/vault(?:/|$)|"
    r"(?:www\.)?icloud\.com/passwords(?:/|$)|"
    r"(?:settings/(?:.*/)?passwords|wallet/passwords|preferences/passwords)(?:/|$)"
    r")",
    re.IGNORECASE,
)

_VAULT_BROWSER_SCHEME_RE = re.compile(
    r"^(?:about:logins|(?:chrome|edge|brave|vivaldi|opera)://(?:password-manager|settings/passwords|wallet/passwords))\b",
    re.IGNORECASE,
)

#: Browser/window titles of self-hosted or hosted password vaults.
_VAULT_TITLE_RE = re.compile(
    r"\b(?:"
    r"bitwarden(?:\s+web)?\s+vault|"
    r"vaultwarden(?:\s+web)?|"
    r"google\s+password\s+manager|"
    r"keeper\s+vault|"
    r"1password\s+(?:vault|web)|"
    r"proton\s+pass\b|"
    r"dashlane\s+(?:web\s+)?vault|"
    r"lastpass\s+vault|"
    r"nordpass\s+vault|"
    r"my\s+vault\b.*\b(?:1password|lastpass|nordpass|dashlane|roboform|zoho)"
    r")\b",
    re.IGNORECASE,
)

#: URL-like substrings that may appear inside a window title or address bar.
_URL_IN_TEXT_RE = re.compile(
    r"(?:(?:https?|chrome|edge|brave|vivaldi|opera)://[^\s\"'<>]+|about:logins\b)",
    re.IGNORECASE,
)


def _fold(text: str) -> str:
    """NFKD-normalize, strip invisible Cf/Mn and non-space Cc chars, collapse space."""
    decomposed = unicodedata.normalize("NFKD", text or "")
    out: list[str] = []
    for ch in decomposed:
        cat = unicodedata.category(ch)
        if cat in ("Cf", "Mn"):
            continue
        if cat == "Cc" and not ch.isspace():
            continue
        out.append(ch)
    return " ".join("".join(out).lower().split())


def _normalize_entries(raw: Any, key: str, errors: list[str] | None) -> tuple[str, ...]:
    if raw is None:
        return ()
    if not isinstance(raw, (list, tuple)):
        if errors is not None:
            errors.append(f"{key} must be a list of non-empty strings")
        return ()
    seen: set[str] = set()
    cleaned: list[str] = []
    for item in raw:
        if not isinstance(item, str):
            if errors is not None:
                errors.append(f"{key} entries must be strings")
            continue
        folded = _fold(item)
        if not folded:
            continue
        if len(folded) > MAX_PRIVATE_ENTRY_LEN:
            if errors is not None:
                errors.append(f"{key} entry exceeds {MAX_PRIVATE_ENTRY_LEN} characters; ignored")
            continue
        if folded not in seen:
            seen.add(folded)
            cleaned.append(folded)
        if len(cleaned) >= MAX_PRIVATE_ENTRIES:
            break
    return tuple(cleaned)


@dataclass(frozen=True)
class PrivacyConfig:
    """User-declared private apps and sites (strictly additive on the vault floor)."""

    private_apps: tuple[str, ...] = ()
    private_sites: tuple[str, ...] = ()

    @classmethod
    def from_config(
        cls,
        block: Mapping[str, Any] | None,
        errors: list[str] | None = None,
    ) -> PrivacyConfig:
        if block is None:
            return cls()
        if not isinstance(block, Mapping):
            if errors is not None:
                errors.append("computer_use.privacy must be a mapping")
            return cls()
        apps = _normalize_entries(
            block.get("private_apps"), "computer_use.privacy.private_apps", errors
        )
        sites = _normalize_entries(
            block.get("private_sites"), "computer_use.privacy.private_sites", errors
        )
        return cls(private_apps=apps, private_sites=sites)


def is_vault_app(app_name: str) -> bool:
    """True when *app_name* (display name, bundle id, or basename) is a password vault."""
    folded = _fold(app_name)
    if not folded:
        return False
    if folded in VAULT_APP_EXACT:
        return True
    return _VAULT_APP_RE.search(folded) is not None


def is_vault_url(url: str) -> bool:
    """True when *url* points at a built-in browser password manager or hosted vault."""
    raw = _fold(url)
    if not raw:
        return False
    if _VAULT_BROWSER_SCHEME_RE.search(raw):
        return True
    candidate = raw if "://" in raw else f"https://{raw}"
    try:
        parsed = urlsplit(candidate)
    except ValueError:
        return False
    host = (parsed.hostname or "").lower().rstrip(".")
    if not host:
        return False
    if host in VAULT_URL_HOSTS or any(host.endswith(f".{h}") for h in VAULT_URL_HOSTS):
        return True
    for suffix in _ONEPASSWORD_SUFFIXES:
        if host.endswith(suffix):
            sub = host[: -len(suffix)]
            if sub and sub not in _ONEPASSWORD_PUBLIC_SUBS:
                return True
    bare_host = host[4:] if host.startswith("www.") else host
    host_path = f"{bare_host}{parsed.path or ''}"
    return _VAULT_URL_PATH_RE.match(host_path) is not None


def is_vault_window(app_name: str = "", title: str = "", url: str = "") -> bool:
    """True when app, window title, or URL identifies a password-manager vault."""
    if is_vault_app(app_name):
        return True
    if url and is_vault_url(url):
        return True
    folded_title = _fold(title)
    if not folded_title:
        return False
    if _VAULT_TITLE_RE.search(folded_title) is not None:
        return True
    for match in _URL_IN_TEXT_RE.findall(folded_title):
        if is_vault_url(match):
            return True
    return False


def _word_or_phrase_match(needle: str, haystack: str) -> bool:
    """Match a folded needle as whole-word boundary in haystack (or domain match)."""
    if not needle or not haystack:
        return False
    if needle == haystack:
        return True
    pattern = r"(?<![a-z0-9])" + re.escape(needle) + r"(?![a-z0-9])"
    return re.search(pattern, haystack) is not None


def _host_matches_site(host: str, site: str) -> bool:
    host = host.lower().rstrip(".")
    site = site.lower().strip().lstrip(".")
    if not host or not site:
        return False
    if host == site or host.endswith(f".{site}"):
        return True
    return False


def _matches_private_entry(
    entry: str,
    *,
    app_names: tuple[str, ...],
    title: str,
    url: str,
    check_app: bool,
    check_site: bool,
) -> bool:
    # Strip leading scheme/www if the user typed "https://chase.com/..."
    clean_site = entry
    if "://" in clean_site:
        try:
            clean_site = (urlsplit(clean_site).hostname or clean_site).lower()
        except ValueError:
            pass
    clean_site = clean_site.split("/", 1)[0]
    if clean_site.startswith("www."):
        clean_site = clean_site[4:]

    if check_app:
        for name in app_names:
            if _word_or_phrase_match(entry, name):
                return True
    if title:
        if _word_or_phrase_match(entry, title):
            return True
        if check_site and clean_site and clean_site != entry:
            if _word_or_phrase_match(clean_site, title):
                return True
        # Also match the bare stem of a domain ("chase" from "chase.com")? No:
        # "apple.com" shouldn't block "apple pie". Match exact domain or exact entry.
        if check_site:
            for found_url in _URL_IN_TEXT_RE.findall(title):
                try:
                    h = (urlsplit(found_url).hostname or "").lower()
                except ValueError:
                    h = ""
                if h and _host_matches_site(h, clean_site):
                    return True
    if check_site and url:
        candidate = url if "://" in url else f"https://{url}"
        try:
            h = (urlsplit(candidate).hostname or "").lower()
        except ValueError:
            h = ""
        if h and _host_matches_site(h, clean_site):
            return True
    return False


def private_target_reason(
    app_name: str = "",
    title: str = "",
    url: str = "",
    *,
    config: PrivacyConfig | None = None,
    app_names: Iterable[str] = (),
) -> str | None:
    """Return ``'vault'``, ``'private'``, or ``None`` for a desktop app/window.

    Hardcoded password-manager vaults are ALWAYS checked first and cannot be
    overridden by *config*.
    """
    all_raw_names = [app_name, *app_names]
    folded_names = tuple(f for f in (_fold(n) for n in all_raw_names if n) if f)
    folded_title = _fold(title)
    folded_url = _fold(url)

    # 1. Hardcoded password-manager vault floor (always enforced).
    for name in folded_names:
        if is_vault_app(name):
            return "vault"
    if is_vault_window("", folded_title, folded_url):
        return "vault"

    # 2. Operator's additive private-app / private-site denylist.
    if config is None:
        return None
    for entry in config.private_apps:
        if _matches_private_entry(
            entry,
            app_names=folded_names,
            title=folded_title,
            url=folded_url,
            check_app=True,
            check_site=False,
        ):
            return "private"
    for entry in config.private_sites:
        if _matches_private_entry(
            entry,
            app_names=folded_names,
            title=folded_title,
            url=folded_url,
            check_app=False,
            check_site=True,
        ):
            return "private"
    return None

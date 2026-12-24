"""Tests for multi-language HIGH_CONSEQUENCE, goal negative constraints, and vault/private floor."""

from __future__ import annotations

import asyncio
import base64

import pytest

from prometheus.computer.discovery import AppRecord, WindowRecord
from prometheus.computer.door import PrivateTargetRefused
from prometheus.computer.driver import FixtureDriver
from prometheus.computer.privacy import (
    PrivacyConfig,
    extract_browser_url,
    is_vault_app,
    is_vault_url,
    is_vault_window,
    private_target_reason,
)
from prometheus.computer.task import (
    ComputerTaskInput,
    SCOPE_SESSION,
    forbidden_verbs_for_goal,
    high_consequence,
    ruled_out_by_goal,
)
from prometheus.computer.thumbnails import decide_capture
from prometheus.computer.types import Element, Observation, WindowCapture
from prometheus.computer.wiring import wire_computer_use
from prometheus.permissions.checker import PermissionMode, SecurityGate

from tests.test_computer_door import (  # noqa: F401 - _linux_site_rule autouse fixture
    PERSON,
    SESSION,
    _linux_site_rule,
    _rig,
)


# ── 1. Multi-language high-consequence labels ─────────────────────────────

@pytest.mark.parametrize(
    "label",
    [
        "Send",
        "Löschen",
        "Senden",
        "Bezahlen",
        "Envoyer",
        "Supprimer",
        "Comprar",
        "Eliminar",
        "Acquista",
        "Verwijderen",
        "Wyślij",
        "Gönder",
        "送信",
        "削除する",
        "购买",
        "보내기",
        "Удалить",
        "שלח",
        "إرسال",
        # Unicode spoofing with zero-width joiner
        "L\u200böschen",
        "送\u200b信",
    ],
)
def test_multilanguage_high_consequence_triggers(label: str):
    assert high_consequence(label) is not None


@pytest.mark.parametrize("label", ["Open", "Cancel", "Back", "Next", "Settings", "Abbrechen", "Öffnen"])
def test_benign_labels_do_not_trigger_high_consequence(label: str):
    assert high_consequence(label) is None


# ── 2. Code-enforced negative constraints from goal ───────────────────────

def test_forbidden_verbs_extracted_from_goal():
    assert "send" in forbidden_verbs_for_goal("Draft the reply, but don't send it")
    assert "clos" in forbidden_verbs_for_goal("Check preferences without closing the tab")
    assert "delete" in forbidden_verbs_for_goal("Never delete anything here")
    assert forbidden_verbs_for_goal("Click Save") == ()


def test_ruled_out_asks_on_matching_button_and_does_not_block_return():
    assert ruled_out_by_goal(
        "Fill out the draft, don't send it",
        verb="click",
        label="Send Message",
    ) is not None
    # Return already always asks via BINDING_KEYS; never ruled out here
    assert ruled_out_by_goal(
        "Type hello and press enter. Don't delete anything.",
        verb="press_key",
        key="Return",
    ) is None
    assert ruled_out_by_goal(
        "Fill out the draft, don't send it",
        verb="click",
        label="Save Draft",
    ) is None
    assert ruled_out_by_goal(
        "Review notes without closing",
        verb="click",
        label="Close Window",
    ) is not None
    # Enclosing dialog label also respected
    assert ruled_out_by_goal(
        "Review notes, never delete",
        verb="click",
        label="OK",
        dialog_labels=("Delete this note?",),
    ) is not None


@pytest.mark.asyncio
async def test_task_asks_person_with_reason_when_goal_forbids_action(tmp_path):
    """'without closing' bypasses binding and prompts the person with the reason; denying stops safely."""
    from tests.test_computer_door import _next_pending

    obs = Observation(
        snapshot_id="s-1",
        target="box",
        app="gedit",
        pid=4242,
        window_id=7,
        elements=(
            Element(
                element_index=0,
                element_token="tok-close",
                role="push button",
                label="Close",
                enabled=True,
                in_web_content=False,
            ),
        ),
        degraded=False,
        truncated=False,
        elements_complete=True,
        total_element_count=1,
        returned_element_count=1,
        web_content_seen=False,
    )
    driver = FixtureDriver(
        [obs, obs],
        apps=[AppRecord(pid=4242, name="gedit")],
        windows=[WindowRecord(window_id=7, pid=4242, app_name="gedit", title="notes.txt", z_index=1)],
    )
    rig = _rig(tmp_path, ["click-0"], driver=driver)
    await rig.runner.bind(SESSION, "gedit", scope=SCOPE_SESSION, by=PERSON, surface="beacon")
    task = await rig.runner.start(
        ComputerTaskInput(goal="Inspect notes without closing"),
        session_id=SESSION,
        surface="beacon",
        by=PERSON,
    )
    seen: set[str] = set()
    rid = await _next_pending(rig.channel, seen)
    pending = rig.channel.pending[rid]
    assert "close" in pending.description.lower()
    assert "forbid" in pending.description.lower()
    assert await rig.channel.deny(rid, by=PERSON)
    ended = await rig.runner.wait(task.task_id, timeout=5.0)
    assert ended.outcome == "refused"
    assert driver.dispatched == []


# ── 3. Hardcoded vault floor & additive private-app/site denylist ─────────

@pytest.mark.parametrize(
    "app",
    [
        "1Password",
        "com.agilebits.onepassword7",
        "Bitwarden",
        "com.apple.Passwords",
        "com.apple.keychainaccess",
        "KeePassXC",
        "Proton Pass",
        "seahorse",
        "1P\u200bassword",
    ],
)
def test_vault_apps_always_detected(app: str):
    assert is_vault_app(app) is True
    assert private_target_reason(app) == "vault"


@pytest.mark.parametrize(
    "url",
    [
        "chrome://password-manager/passwords",
        "about:logins",
        "https://vault.bitwarden.com/#/vault",
        "https://my.1password.com/vaults/all",
        "https://pass.proton.me/u/0/",
        "https://passwords.google.com/",
        "https://www.icloud.com/passwords",
    ],
)
def test_vault_urls_always_detected(url: str):
    assert is_vault_url(url) is True
    assert is_vault_window("Chrome", url=url) is True


def test_public_1password_docs_not_blocked_as_vault():
    assert is_vault_url("https://support.1password.com/getting-started/") is False
    assert is_vault_url("https://www.1password.com/") is False


def test_self_hosted_vault_title_detected():
    assert is_vault_window("Firefox", title="Bitwarden Web Vault — Mozilla Firefox") is True
    assert is_vault_window("Chrome", title="Vaultwarden Web — Google Chrome") is True


def test_user_private_config_is_strictly_additive():
    cfg = PrivacyConfig.from_config({
        "private_apps": ["Signal", "TaxApp"],
        "private_sites": ["chase.com", "mybank.example"],
    })
    assert private_target_reason("1Password", config=cfg) == "vault"
    assert private_target_reason("Signal", config=cfg) == "private"
    assert private_target_reason("Chrome", title="Checking - chase.com - Chrome", config=cfg) == "private"
    assert private_target_reason("Chrome", title="Docs - example.org", config=cfg) is None


@pytest.mark.asyncio
async def test_bind_refuses_password_manager_and_hides_from_app_names(tmp_path):
    rig = _rig(tmp_path, [])
    rig.driver.apps.append(AppRecord(pid=202, name="1Password", bundle_id="com.agilebits.onepassword"))
    rig.driver.windows.append(
        WindowRecord(window_id=2, pid=202, app_name="1Password", title="1Password Vault", z_index=2)
    )

    names = await rig.runner.app_names()
    assert "1Password" not in names
    assert "gedit" in names

    with pytest.raises(PrivateTargetRefused):
        await rig.runner.bind(SESSION, "1Password", scope=SCOPE_SESSION, by=PERSON, surface="beacon")


@pytest.mark.asyncio
async def test_bound_browser_refused_if_switched_to_vault_or_private_tab(tmp_path):
    cfg = PrivacyConfig(private_sites=("chase.com",))
    rig = _rig(tmp_path, ["c1"])
    rig.runner.privacy = cfg
    await rig.runner.bind(SESSION, "gedit", scope=SCOPE_SESSION, by=PERSON, surface="beacon")
    # Simulate the bound window navigating to a private banking page before start
    rig.driver.windows[0] = WindowRecord(
        window_id=7, pid=4242, app_name="gedit", title="Account Summary — chase.com", z_index=1
    )
    with pytest.raises(PrivateTargetRefused):
        await rig.runner.start(
            ComputerTaskInput(goal="Click Next"),
            session_id=SESSION,
            surface="beacon",
            by=PERSON,
        )


def test_thumbnail_capture_skipped_for_vault_or_private_window():
    png_b64 = base64.b64encode(b"\x89PNG\r\n\x1a\n" + b"\x00" * 32).decode()
    cap_vault = WindowCapture(
        target="local",
        app="Chrome",
        pid=10,
        window_id=1,
        app_name="Chrome",
        window_title="Bitwarden Web Vault - Google Chrome",
        roles=("push button",),
        image_mime="image/png",
        image_base64=png_b64,
    )
    skip, img = decide_capture(cap_vault, app_names=["Chrome"])
    assert skip == "private_target"
    assert img is None

    cap_private = WindowCapture(
        target="local",
        app="Chrome",
        pid=10,
        window_id=1,
        app_name="Chrome",
        window_title="Account - chase.com",
        roles=("push button",),
        image_mime="image/png",
        image_base64=png_b64,
    )
    skip2, img2 = decide_capture(
        cap_private,
        app_names=["Chrome"],
        privacy=PrivacyConfig(private_sites=("chase.com",)),
    )
    assert skip2 == "private_target"
    assert img2 is None


def test_wiring_loads_computer_use_privacy_config():
    gate = SecurityGate(mode=PermissionMode.DEFAULT)
    wiring = wire_computer_use(
        {
            "computer_use": {
                "enabled": True,
                "targets": {"local": {"kind": "local"}},
                "privacy": {
                    "private_apps": ["Signal"],
                    "private_sites": ["chase.com"],
                },
            }
        },
        gate=gate,
    )
    assert wiring.runner is not None
    assert wiring.runner.privacy.private_apps == ("signal",)
    assert wiring.runner.privacy.private_sites == ("chase.com",)


# ── 4. Review #1 regression tests ─────────────────────────────────────────

def test_review1_multilang_and_false_positive_hardening():
    # Polish ł pre-fold
    assert high_consequence("Zapłać teraz") == "zaplac"
    # Spaced CJK buttons
    assert high_consequence("送 信") is not None
    assert high_consequence("削 除") is not None
    # Turkish exact "sil" triggers, English "Silent"/"Silver"/"Silicon" do NOT
    assert high_consequence("Sil") == "sil"
    assert high_consequence("Silent Mode") is None
    assert high_consequence("Silver") is None


def test_review1_negative_goal_quotes_compounds_and_keys():
    assert "send" in forbidden_verbs_for_goal('Draft the reply, don\'t click "Send"')
    assert "save" in forbidden_verbs_for_goal("Edit draft, don't auto-save")
    assert set(forbidden_verbs_for_goal("Edit without saving or closing")) >= {"save", "clos"}
    assert "send" in forbidden_verbs_for_goal("Be sure not to send it")
    # Comma-separated multiple negation clauses must all be captured
    assert set(forbidden_verbs_for_goal("Fill out the form, don't save, don't send")) >= {"save", "send"}
    assert set(forbidden_verbs_for_goal("Don't delete it, and never close the tab")) >= {"delete", "clos"}
    assert set(forbidden_verbs_for_goal("Don't send it, without closing")) >= {"send", "clos"}
    # No false positives on "quite" / "closely"
    assert forbidden_verbs_for_goal("Work without quite finishing") == ()
    assert forbidden_verbs_for_goal("Inspect without closely editing") == ()
    # Delete key flagged for never delete; menu path checked; Return NOT blocked
    assert ruled_out_by_goal("Never delete anything", verb="press_key", key="Return") is None
    assert ruled_out_by_goal("Never delete anything", verb="press_key", key="Delete") is not None
    assert ruled_out_by_goal("Inspect without closing", verb="invoke_menu", menu_path=("File", "Close")) is not None


def test_review2_positive_idioms_not_misread_as_forbidding():
    assert forbidden_verbs_for_goal("Don't forget to send it") == ()
    assert forbidden_verbs_for_goal("Reply to Sam and don't forget to save the file") == ()
    assert forbidden_verbs_for_goal("Don't hesitate to reply") == ()
    assert forbidden_verbs_for_goal("don't stop until you submit the form") == ()
    assert forbidden_verbs_for_goal("Why don't you send the email to Bob") == ()
    # Double negation: "close" is forbidden, "save" is NOT
    verbs = forbidden_verbs_for_goal("Don't close the document without saving")
    assert "clos" in verbs
    assert "save" not in verbs


def test_review2_narrow_vault_titles_and_browser_address_bar():
    # Search results & articles mentioning "password manager" or "1Password" must NOT be blocked
    for benign_title in (
        "Best password manager 2026 - Google Search",
        "How 1Password works - TechBlog",
        "1Password review — Ars Technica",
        "Comparing password managers on Linux - YouTube",
    ):
        assert is_vault_window("Google Chrome", title=benign_title) is False, benign_title

    # Browser address bar URL extraction catches chase.com even when title says "Chase Online"
    obs = Observation(
        target="local",
        app="Google Chrome",
        pid=10,
        window_id=1,
        snapshot_id="s-url",
        window_title="Chase Online - Google Chrome",
        elements=(
            Element(
                element_index=0,
                element_token="tok-addr",
                role="text",
                label="Address and search bar",
                value="https://secure.chase.com/web/auth/dashboard",
                in_web_content=False,
            ),
        ),
    )
    url = extract_browser_url(obs)
    assert url == "https://secure.chase.com/web/auth/dashboard"
    cfg = PrivacyConfig(private_sites=("chase.com",))
    assert private_target_reason(obs.app, obs.window_title, url, config=cfg) == "private"


@pytest.mark.asyncio
async def test_review2_post_approval_recheck_sets_stale_on_missing_or_error(tmp_path):
    """A missing window or lookup error after approval sets stale_approval (never silently passes)."""
    from prometheus.computer.task import ComputerTask, SessionConsent, _SeeingDriver
    from tests.test_computer_door import _next_pending

    obs = Observation(
        snapshot_id="s-1",
        target="box",
        app="gedit",
        pid=4242,
        window_id=7,
        elements=(Element(0, "tok-send", "push button", "Send", enabled=True, in_web_content=False),),
    )
    driver = FixtureDriver(
        [obs],
        apps=[AppRecord(pid=4242, name="gedit")],
        windows=[WindowRecord(window_id=7, pid=4242, app_name="gedit", title="notes.txt", z_index=1)],
    )
    rig = _rig(tmp_path, ["click-0"], driver=driver)
    binding = await rig.runner.bind(SESSION, "gedit", scope=SCOPE_SESSION, by=PERSON, surface="beacon")
    seeing = _SeeingDriver(driver)
    seeing.observe("box", "gedit", 4242, 7)
    task = ComputerTask(
        task_id="t-stale", session_id=SESSION, goal="Send note",
        app="gedit", target="box", surface="beacon", started_by=PERSON,
    )
    consent = SessionConsent(rig.runner, task, binding, seeing)
    args = {
        "target": "box", "app": "gedit", "site": "-", "pid": 4242,
        "window_id": 7, "snapshot_id": "s-1", "element_token": "tok-send",
    }

    # Case A: window disappears during approval wait -> stale_approval = True
    seen: set[str] = set()
    driver.windows.clear()
    coro = asyncio.create_task(consent.approve("computer_click", "", arguments=args))
    rid = await _next_pending(rig.channel, seen)
    assert await rig.channel.approve(rid, by=PERSON)
    ok = await coro
    assert ok is False
    assert consent.stale_approval is True

    # Case B: list_windows raises during re-check -> stale_approval = True
    consent.begin_step()

    def _boom(*_a, **_kw):
        raise RuntimeError("driver hiccup")

    driver.list_windows = _boom  # type: ignore[method-assign]
    coro2 = asyncio.create_task(consent.approve("computer_click", "", arguments=args))
    rid2 = await _next_pending(rig.channel, seen)
    assert await rig.channel.approve(rid2, by=PERSON)
    ok2 = await coro2
    assert ok2 is False
    assert consent.stale_approval is True


def test_review1_real_browser_vault_titles_linux_ids_and_site_formats():
    for title in (
        "Password Manager - Google Chrome",
        "Logins & Passwords — Mozilla Firefox",
        "Passwords — Mozilla Firefox",
        "All Items — 1Password - Google Chrome",
        "My Vault — Bitwarden - Google Chrome",
        "vault.bitwarden.com - Google Chrome",
        "iCloud Passwords",
    ):
        assert is_vault_window("Chrome", title=title) is True, title
    for app in (
        "org.gnome.seahorse.Application",
        "Passwords and Keys",
        "org.kde.kwalletmanager5",
        "kwalletmanager6",
        "gnome-keyring-daemon",
    ):
        assert is_vault_app(app) is True, app

    errors: list[str] = []
    cfg = PrivacyConfig.from_config(
        {
            "private_apps": "Signal",
            "private_sites": ["*.chase.com", ".mybank.org.", "bank.example:8443"],
        },
        errors,
    )
    assert errors == []
    assert cfg.private_apps == ("signal",)
    assert cfg.private_sites == ("chase.com", "mybank.org", "bank.example")
    assert private_target_reason("Chrome", title="Checking - chase.com", config=cfg) == "private"
    assert private_target_reason("Chrome", title="Portal - bank.example", config=cfg) == "private"

    # Truncation past 64 entries records an explicit warning/error
    many_errors: list[str] = []
    PrivacyConfig.from_config({"private_apps": [f"app{i}" for i in range(70)]}, many_errors)
    assert any("limit" in e.lower() for e in many_errors)


@pytest.mark.asyncio
async def test_review1_propose_refuses_vault_and_filters_options(tmp_path):
    rig = _rig(tmp_path, [])
    rig.driver.apps.append(AppRecord(pid=202, name="1Password", bundle_id="com.agilebits.onepassword"))
    rig.driver.windows.append(
        WindowRecord(window_id=2, pid=202, app_name="1Password", title="1Password Vault", z_index=2)
    )
    with pytest.raises(PrivateTargetRefused):
        await rig.runner.propose("1Password")
    name, opts = await rig.runner.propose("nonexistent-app")
    assert name is None
    assert "1Password" not in opts
    assert "gedit" in opts


def test_vault_titles_are_compared_by_whole_segment():
    """The vault's name is the page's last (or first) segment; words inside a segment never count."""
    for title in (
        "Vaults | Bitwarden Web Vault",
        "Vaults | Bitwarden Web vault - Google Chrome",
        "Vaults | Bitwarden Web vault - Google Chrome - Work",
        "Vaults | Vaultwarden Web",
        "Personal | 1Password",
        "My LastPass Vault",
        "Vault — LastPass",
        "Passwords - Google Password Manager",
        "All items - Proton Pass",
        "Passwords — Mozilla Firefox",
    ):
        assert is_vault_window("Google Chrome", title=title) is True, title
    for title in (
        "best password manager 2026 - Google Search",
        "The best password manager in 2026",
        "Password manager - Wikipedia",
        "1Password - Wikipedia",
        "How to use Bitwarden Web Vault - YouTube",
        "Bitwarden review - Wirecutter",
        "Passwords - Wikipedia - Google Chrome",
        "Google Chrome",
        "- | -",
    ):
        assert is_vault_window("Google Chrome", title=title) is False, title

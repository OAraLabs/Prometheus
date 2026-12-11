"""The brain vault's root is pinned, and the read floor holds inside it.

``vault_read`` and ``vault_search`` run in the daemon, outside the shell's floor, and the gate does not check
``vault_read``'s path. A shell that can write the folder holding the vault could put a link to a protected folder
where the vault was; these tests do exactly that and require the read to be refused. Each refusal has an admission
twin: a vault tool that reads nothing would pass every refusal here.
"""

from __future__ import annotations

import asyncio
import os
from pathlib import Path

import pytest

from prometheus.config.paths import set_vault_root
from prometheus.security import safe_fs
from prometheus.security.path_guard import volume_folds_case
from prometheus.tools.builtin import vault as vault_mod
from prometheus.tools.builtin.vault import VaultReadTool, VaultSearchTool

SECRET = "PROTECTED-SECRET-LINE"


def _read(path: str, tool: VaultReadTool | None = None):
    tool = tool or VaultReadTool()
    return asyncio.run(tool.execute(VaultReadTool.input_model(path=path), None))


def _search(query: str):
    return asyncio.run(VaultSearchTool().execute(VaultSearchTool.input_model(query=query), None))


@pytest.fixture
def home(tmp_path, monkeypatch):
    """A home folder with a vault, a credentials folder and a .ssh folder, the vault set as the root."""
    h = tmp_path / "home"
    vault = h / "vault"
    (vault / "wiki").mkdir(parents=True)
    (vault / "wiki" / "index.md").write_text("# Index\n\n- [Page](page.md) — kept notes\n", encoding="utf-8")
    (vault / "wiki" / "page.md").write_text("# Page\n\nkept notes about tulips\n", encoding="utf-8")
    creds = h / ".config" / "prometheus"
    creds.mkdir(parents=True)
    (creds / "env").write_text(f"{SECRET}\n", encoding="utf-8")
    (h / ".ssh").mkdir()
    (h / ".ssh" / "id_ed25519").write_text(f"{SECRET}\n", encoding="utf-8")
    monkeypatch.delenv("PROMETHEUS_VAULT", raising=False)
    set_vault_root(vault)
    try:
        yield h, vault, creds
    finally:
        set_vault_root(None)


def _swap_for_link(vault: Path, target: Path) -> None:
    os.rename(vault, vault.with_name("vault.moved"))
    vault.symlink_to(target, target_is_directory=True)


def test_a_root_swapped_for_a_link_after_first_use_is_refused(home):
    h, vault, creds = home
    first = _read("wiki/page.md")
    assert not first.is_error and "tulips" in first.output          # admission: the pinned root reads
    _swap_for_link(vault, creds)
    r = _read("env")
    assert r.is_error and SECRET not in r.output
    s = _search("secret line")
    assert s.is_error and SECRET not in s.output


def test_the_pin_alone_refuses_a_swap_to_an_unfloored_folder(home):
    """The floor refuses the credentials folder by itself; the pin is what refuses anywhere else."""
    h, vault, creds = home
    elsewhere = h / "elsewhere"
    elsewhere.mkdir()
    (elsewhere / "file.md").write_text(f"{SECRET}\n", encoding="utf-8")
    assert not _read("wiki/page.md").is_error
    _swap_for_link(vault, elsewhere)
    r = _read("file.md")
    assert r.is_error and SECRET not in r.output
    assert "changed after this process first used it" in r.output


def test_the_root_is_pinned_when_the_tool_is_built(home):
    """The daemon builds the tools at boot, before any turn could move the root."""
    h, vault, creds = home
    tool = VaultReadTool()
    _swap_for_link(vault, creds)
    r = _read("env", tool)
    assert r.is_error and SECRET not in r.output


def test_a_root_under_the_read_floor_is_refused_even_on_first_use(tmp_path, monkeypatch):
    creds = tmp_path / "h" / ".config" / "prometheus"
    creds.mkdir(parents=True)
    (creds / "env").write_text(f"{SECRET}\n", encoding="utf-8")
    monkeypatch.delenv("PROMETHEUS_VAULT", raising=False)
    set_vault_root(creds)
    try:
        r = _read("env")
    finally:
        set_vault_root(None)
    assert r.is_error and SECRET not in r.output
    assert "never reads for a tool" in r.output


def test_floored_files_under_a_wide_root_are_refused(home):
    """A root that holds a floored folder (here, the whole home) still never reads it."""
    h, vault, creds = home
    set_vault_root(h)
    for rel in (".ssh/id_ed25519", ".config/prometheus/env"):
        r = _read(rel)
        assert r.is_error and SECRET not in r.output, rel
    listing = _read(".")
    assert not listing.is_error
    assert "vault/" in listing.output                                 # admission: the rest is listed
    assert ".ssh" not in listing.output
    ok = _read("vault/wiki/page.md")
    assert not ok.is_error and "tulips" in ok.output


@pytest.mark.skipif(not volume_folds_case(Path(__file__).parent), reason="the disk here keeps case apart")
def test_case_spelling_does_not_reach_a_floored_file(home):
    h, vault, creds = home
    set_vault_root(h)
    for rel in (".SSH/id_ed25519", ".Config/Prometheus/env"):
        r = _read(rel)
        assert r.is_error and SECRET not in r.output, rel


@pytest.mark.skipif(not volume_folds_case(Path(__file__).parent), reason="the disk here keeps case apart")
def test_git_internals_are_refused_whatever_the_case(home):
    h, vault, creds = home
    (vault / ".git").mkdir()
    (vault / ".git" / "config").write_text("[remote]\n", encoding="utf-8")
    for rel in (".git/config", ".GIT/config", ".Git/config"):
        r = _read(rel)
        assert r.is_error and "non-content" in r.output, rel


def test_a_folder_swapped_between_the_check_and_the_open_is_refused(home, monkeypatch):
    h, vault, creds = home
    assert not _read("wiki/page.md").is_error                        # admission
    (creds / "page.md").write_text(f"{SECRET}\n", encoding="utf-8")

    def swap(path: Path) -> None:
        if path.name == "page.md" and (vault / "wiki").is_dir() and not (vault / "wiki").is_symlink():
            _swap_for_link(vault / "wiki", creds)

    monkeypatch.setattr(safe_fs, "before_open", swap)
    r = _read("wiki/page.md")
    assert r.is_error and SECRET not in r.output


def test_search_never_prints_a_floored_file_inside_the_tree(home):
    h, vault, creds = home
    inner = vault / "wiki" / "keys" / ".ssh"
    inner.mkdir(parents=True)
    (inner / "notes.md").write_text(f"tulips {SECRET}\n", encoding="utf-8")
    s = _search("tulips")
    assert not s.is_error and "kept notes about tulips" in s.output  # admission
    assert SECRET not in s.output
    r = _read("wiki/keys/.ssh/notes.md")
    assert r.is_error and SECRET not in r.output


def test_a_hard_link_to_a_floored_file_is_refused(home, monkeypatch):
    h, vault, creds = home
    monkeypatch.setattr(safe_fs, "_read_floor", [str(h / ".ssh")])
    monkeypatch.setattr(safe_fs, "_identity_cache", None)
    try:
        os.link(h / ".ssh" / "id_ed25519", vault / "wiki" / "linked.md")
    except OSError as exc:
        pytest.skip(f"no hard links here ({exc})")
    r = _read("wiki/linked.md")
    assert r.is_error and SECRET not in r.output


def test_a_new_root_location_is_its_own_pin(home, tmp_path):
    """Pointing the config at another folder is not a swap: each configured location has its own pin."""
    h, vault, creds = home
    assert not _read("wiki/page.md").is_error
    other = tmp_path / "other-vault"
    (other / "wiki").mkdir(parents=True)
    (other / "wiki" / "page.md").write_text("other tulips\n", encoding="utf-8")
    set_vault_root(other)
    r = _read("wiki/page.md")
    assert not r.is_error and "other tulips" in r.output
    assert str(other) in {str(p) for p in vault_mod._ROOT_PINS}


def test_a_linked_raw_folder_counts_nothing(home):
    """The miss message counts raw/ files; a raw/ that is a link out of the vault is not walked."""
    h, vault, creds = home
    (vault / "raw").symlink_to(h / ".ssh", target_is_directory=True)
    r = _search("nothingmatchesthis")
    assert not r.is_error and "holds 0 unsummarised" in r.output
    (vault / "raw").unlink()
    (vault / "raw" / "chats").mkdir(parents=True)
    (vault / "raw" / "chats" / "a.md").write_text("x\n", encoding="utf-8")
    assert "holds 1 unsummarised" in _search("nothingmatchesthis").output     # admission


def test_a_replaced_root_says_so_and_says_to_restart(home):
    h, vault, creds = home
    assert not _read("wiki/page.md").is_error
    os.rename(vault, vault.with_name("vault.old"))
    (vault / "wiki").mkdir(parents=True)
    r = _read("wiki/page.md")
    assert r.is_error and "was replaced by another one" in r.output and "restart Prometheus" in r.output


def test_a_root_absent_at_boot_and_later_made_a_link_to_a_floored_folder_is_refused(home):
    """An install with no vault still has the tools (they fall back to ``~/brain-vault``), so a shell can create
    the missing root as a link to the credentials folder after the daemon started. The first use resolves it under
    the read floor and refuses; a later real vault at that place reads (the admission twin)."""
    h, _vault, creds = home
    missing = h / "brain-vault"
    set_vault_root(missing)
    read_tool, search_tool = VaultReadTool(), VaultSearchTool()           # built while the root does not exist
    assert _read("env", read_tool).is_error                               # absent: a loud error, nothing read

    missing.symlink_to(creds, target_is_directory=True)
    r = _read("env", read_tool)
    assert r.is_error and SECRET not in r.output
    s = asyncio.run(search_tool.execute(VaultSearchTool.input_model(query="PROTECTED"), None))
    assert SECRET not in s.output


def test_a_root_absent_at_boot_then_created_as_a_real_folder_reads(home):
    h, _vault, _creds = home
    missing = h / "brain-vault"
    set_vault_root(missing)
    tool = VaultReadTool()
    (missing / "wiki").mkdir(parents=True)
    (missing / "wiki" / "note.md").write_text("# Note\n\nfresh vault\n", encoding="utf-8")
    r = _read("wiki/note.md", tool)
    assert not r.is_error and "fresh vault" in r.output

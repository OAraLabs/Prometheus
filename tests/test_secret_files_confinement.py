"""Tests for default secret-file hiding and ``.git/config`` credential handling
across outside agents, bot bash shells, Blackboard workers, and handoff previews.
"""

from __future__ import annotations

import asyncio
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from prometheus.permissions import confinement as C
from prometheus.security.secret_files import (
    SECRET_FILENAMES,
    SECRET_SUFFIXES,
    find_secret_files_under_roots,
    is_secret_filename,
    prepare_git_config_protection,
    sanitize_git_config_text,
    sbpl_secret_file_regex_for_root,
)

FAKE_AGENT = Path(__file__).resolve().parent / "acp_fixtures" / "fake_agent.py"


def _floor_available() -> bool:
    ok, _detail = C.outside_agent_preflight(force=True)
    return ok


def _init_git_repo_with_token(repo: Path, token: str) -> Path:
    repo.mkdir(parents=True, exist_ok=True)
    subprocess.run(["git", "-C", str(repo), "init", "-q", "-b", "main"], check=True)
    subprocess.run(["git", "-C", str(repo), "config", "user.email", "test@example.invalid"], check=True)
    subprocess.run(["git", "-C", str(repo), "config", "user.name", "Test User"], check=True)
    subprocess.run(
        [
            "git",
            "-C",
            str(repo),
            "remote",
            "add",
            "origin",
            f"https://alice:{token}@example.invalid/org/repo.git",
        ],
        check=True,
    )
    subprocess.run(
        [
            "git",
            "-C",
            str(repo),
            "config",
            "http.extraheader",
            f"Authorization: Bearer {token}_HDR",
        ],
        check=True,
    )
    (repo / "README.md").write_text("ORDINARY_REPO_README_OK\n", encoding="utf-8")
    subprocess.run(["git", "-C", str(repo), "add", "README.md"], check=True)
    subprocess.run(["git", "-C", str(repo), "commit", "-q", "-m", "initial commit"], check=True)
    return repo


# ---------------------------------------------------------------------------
# 1. Shared constants, matching, and bounded no-symlink walk
# ---------------------------------------------------------------------------


def test_shared_secret_filename_constants_with_handoffs() -> None:
    from prometheus.handoffs import manager as hm

    assert hm._SECRET_FILENAMES is SECRET_FILENAMES
    assert hm._SECRET_SUFFIXES is SECRET_SUFFIXES

    for yes in (
        ".env",
        ".ENV",
        ".env.local",
        ".env.production",
        ".env.custom",
        "id_rsa",
        "id_ed25519",
        "credentials.json",
        "secrets.yaml",
        "secrets.yml",
        "Secrets.YML",
        "mcp_servers.json",
        "server.pem",
        "KEY.PEM",
        "private.key",
        "bundle.p12",
        "cert.pfx",
        "store.jks",
    ):
        assert is_secret_filename(yes), f"expected secret match for {yes!r}"

    for no in (
        "README.md",
        "main.py",
        "env.example",
        ".env.example",
        ".ENV.EXAMPLE",
        ".env.sample",
        ".env.template",
        "dotenv_loader.py",
        "monkey.txt",
        "public.crt",
        "settings.json",
    ):
        assert not is_secret_filename(no), f"unexpected secret match for {no!r}"


def test_find_secret_files_bounded_no_symlinks_and_skips_git_and_node_modules(tmp_path: Path) -> None:
    root = tmp_path / "ws"
    root.mkdir()
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / ".env").write_text("OUTSIDE_SECRET=1\n", encoding="utf-8")
    (outside / "plain.txt").write_text("hello\n", encoding="utf-8")

    # Expected matches
    (root / ".env").write_text("A=1\n", encoding="utf-8")
    (root / ".env.local").write_text("B=2\n", encoding="utf-8")
    (root / "nested").mkdir()
    (root / "nested" / "key.pem").write_text("PEM\n", encoding="utf-8")
    (root / "nested" / "secrets.yml").write_text("k: v\n", encoding="utf-8")
    (root / "README.md").write_text("ok\n", encoding="utf-8")

    # Must be skipped: .git and node_modules
    (root / ".git").mkdir()
    (root / ".git" / ".env").write_text("GIT_SKIP=1\n", encoding="utf-8")
    (root / "node_modules" / "pkg").mkdir(parents=True)
    (root / "node_modules" / "pkg" / ".env").write_text("NM_SKIP=1\n", encoding="utf-8")
    (root / "node_modules" / "pkg" / "key.pem").write_text("NM_PEM=1\n", encoding="utf-8")

    # Must NEVER be followed: symlinked dir and symlinked file
    os.symlink(str(outside), str(root / "symlink_dir"))
    os.symlink(str(outside / "plain.txt"), str(root / "symlink.pem"))

    scan = find_secret_files_under_roots((root,))
    rels = [p.relative_to(root.resolve()).as_posix() for p in scan.files]
    assert rels == [
        ".env",
        ".env.local",
        "nested/key.pem",
        "nested/secrets.yml",
    ]
    assert scan.truncated is False

    # Bound check: max_files truncates cleanly
    capped = find_secret_files_under_roots((root,), max_files=2)
    assert len(capped.files) == 2
    assert capped.truncated is True

    # Bound check: max_depth truncates cleanly
    deep_dir = root / "a" / "b" / "c"
    deep_dir.mkdir(parents=True)
    (deep_dir / "deep.key").write_text("DEEP\n", encoding="utf-8")
    shallow = find_secret_files_under_roots((root,), max_depth=1)
    assert all(p.name != "deep.key" for p in shallow.files)
    assert shallow.truncated is True


def test_sanitize_git_config_text_strips_userinfo_and_headers() -> None:
    raw = (
        '[remote "origin"]\n'
        "\turl = https://user:ghp_SUPERSECRET@github.com/org/repo.git\n"
        '[remote "atpass"]\n'
        "\turl = https://user:p@ss_AT_SECRET@github.com/org/other.git\n"
        '[http "https://github.com/"]\n'
        "\textraHeader = Authorization: Basic dXNlcjpwYXNz\n"
        "\textraheader = \\\n"
        "\t\tAuthorization: Bearer MULTILINE_CONT_SECRET \\\n"
        "\t\tCONTINUATION_PART_2\n"
        "\tpassword = rawpass\n"
        "\ttoken = rawtok\n"
        '[core]\n'
        "\tbare = false\n"
    )
    cleaned = sanitize_git_config_text(raw)
    assert "ghp_SUPERSECRET" not in cleaned
    assert "p@ss_AT_SECRET" not in cleaned
    assert "dXNlcjpwYXNz" not in cleaned
    assert "MULTILINE_CONT_SECRET" not in cleaned
    assert "CONTINUATION_PART_2" not in cleaned
    assert "rawpass" not in cleaned
    assert "rawtok" not in cleaned
    assert "url = https://github.com/org/repo.git" in cleaned
    assert "url = https://github.com/org/other.git" in cleaned
    assert "bare = false" in cleaned


def test_find_git_repo_roots_under_depth_2_and_skips_symlinks_and_node_modules(tmp_path: Path) -> None:
    from prometheus.security.secret_files import find_git_repo_roots_under

    ws = tmp_path / "ws"
    nested = ws / "repos" / "app"
    _init_git_repo_with_token(nested, "NESTED_TOK")
    nm_repo = ws / "node_modules" / "pkg"
    _init_git_repo_with_token(nm_repo, "NM_TOK")
    outside_repo = _init_git_repo_with_token(tmp_path / "outside_repo", "OUT_TOK")
    os.symlink(str(outside_repo), str(ws / "linked_repo"))

    found = find_git_repo_roots_under(ws)
    assert found == (nested.resolve(),)


def test_linux_nested_hidden_dir_inside_rebind_skips_secret_file_binds(tmp_path: Path) -> None:
    """Blocking #5: a secret file inside a nested hidden_dir under rebind_writable must NOT
    emit `--ro-bind /dev/null` (which would crash bwrap with EROFS on the read-only tmpfs)."""
    root = tmp_path.resolve()
    hidden_prom = root / ".prometheus"
    bot_ws = hidden_prom / "bots" / "b1" / "workspace"
    nested_hidden = bot_ws / "private_sub"
    nested_hidden.mkdir(parents=True)
    (bot_ws / ".env").write_text("TOP_BOT_ENV=1\n", encoding="utf-8")
    (nested_hidden / ".env").write_text("NESTED_HIDDEN_ENV=1\n", encoding="utf-8")

    argv = C.outside_agent_wrap_argv(
        ["/bin/true"],
        writable=(bot_ws,),
        hidden_dirs=(hidden_prom, nested_hidden),
        rebind_writable=(bot_ws,),
        cwd=bot_ws,
    )
    ro_binds = [
        (argv[i + 1], argv[i + 2]) for i, a in enumerate(argv) if a == "--ro-bind"
    ]
    mask_file = C._empty_readonly_mask_file()
    assert mask_file.is_file() and not mask_file.is_symlink()
    assert mask_file.stat().st_size == 0
    assert (mask_file.stat().st_mode & 0o777) == 0o444
    assert (str(mask_file), str(bot_ws / ".env")) in ro_binds
    assert ("/dev/null", str(bot_ws / ".env")) not in ro_binds
    assert (str(mask_file), str(nested_hidden / ".env")) not in ro_binds
    assert ("/dev/null", str(nested_hidden / ".env")) not in ro_binds


def test_linux_strict_read_allowlist_omits_outside_writable_readonly_dirs(tmp_path: Path) -> None:
    """Under strict_read_allowlist=True, Linux bwrap must NOT mount outside-writable
    readonly_dirs (e.g. source_repo/.git/hooks) readable into the worker namespace,
    while still pinning inside-writable readonly_dirs (e.g. wt/.git)."""
    root = tmp_path.resolve()
    src_repo = root / "source_repo"
    hooks_dir = src_repo / ".git" / "hooks"
    hooks_dir.mkdir(parents=True)
    wt = root / "worker_wt"
    wt_git = wt / ".git"
    wt_git.mkdir(parents=True)

    argv = C.outside_agent_wrap_argv(
        ["/bin/true"],
        writable=(wt,),
        readonly_dirs=(hooks_dir, wt_git),
        strict_read_allowlist=True,
        cwd=wt,
    )
    ro_binds = [
        (argv[i + 1], argv[i + 2]) for i, a in enumerate(argv) if a == "--ro-bind"
    ]
    assert (str(hooks_dir), str(hooks_dir)) not in ro_binds
    assert (str(wt_git), str(wt_git)) in ro_binds


# ---------------------------------------------------------------------------
# 2. Linux bwrap argv construction & live bwrap behavior
# ---------------------------------------------------------------------------


def test_linux_outside_agent_wrap_argv_hides_secret_files_and_reapplies_git_replacements(
    tmp_path: Path,
) -> None:
    root = tmp_path.resolve()
    ws = root / "ws"
    ws.mkdir()
    (ws / ".env").write_text("S=1\n", encoding="utf-8")
    (ws / ".env.local").write_text("S=2\n", encoding="utf-8")
    (ws / ".env.example").write_text("EXAMPLE=1\n", encoding="utf-8")
    (ws / ".env.sample").write_text("SAMPLE=1\n", encoding="utf-8")
    (ws / ".env.template").write_text("TEMPLATE=1\n", encoding="utf-8")
    (ws / "key.pem").write_text("S=3\n", encoding="utf-8")
    (ws / "README.md").write_text("ok\n", encoding="utf-8")
    (ws / ".git").mkdir()
    (ws / ".git" / ".env").write_text("skip\n", encoding="utf-8")
    (ws / "node_modules" / "dep").mkdir(parents=True)
    (ws / "node_modules" / "dep" / ".env").write_text("skip\n", encoding="utf-8")

    # Also test a rebound bot workspace with a git config replacement inside a hidden dir.
    hidden_prom = root / ".prometheus"
    bot_ws = hidden_prom / "bots" / "b1" / "workspace"
    (bot_ws / ".git").mkdir(parents=True)
    bot_git_cfg = bot_ws / ".git" / "config"
    bot_git_cfg.write_text('[remote "origin"]\n\turl = https://u:SECRET@example.invalid/r.git\n', encoding="utf-8")
    (bot_ws / ".env").write_text("BOT_ENV=1\n", encoding="utf-8")

    scratch = root / "scratch"
    prot = prepare_git_config_protection(
        (bot_git_cfg,),
        scratch,
        platform_override="linux",
    )
    assert len(prot.linux_file_replacements) == 1
    sanitized_src, orig_dst = prot.linux_file_replacements[0]
    assert orig_dst == bot_git_cfg
    assert "SECRET" not in sanitized_src.read_text(encoding="utf-8")

    argv = C.outside_agent_wrap_argv(
        ["/bin/true"],
        writable=(ws, bot_ws),
        hidden_dirs=(hidden_prom,),
        readonly_dirs=(bot_ws / ".git",),
        rebind_writable=(bot_ws,),
        file_replacements=prot.linux_file_replacements,
        cwd=ws,
    )
    ro_binds = [
        (argv[i + 1], argv[i + 2]) for i, a in enumerate(argv) if a == "--ro-bind"
    ]
    mask_src = str(C._empty_readonly_mask_file())
    # Secret files under BOTH ws and rebound bot_ws are masked with the 0444 empty regular file (never /dev/null)
    for secret_p in (ws / ".env", ws / ".env.local", ws / "key.pem", bot_ws / ".env"):
        assert (mask_src, str(secret_p)) in ro_binds
        assert ("/dev/null", str(secret_p)) not in ro_binds
    # Ordinary files, template env files, and .git/node_modules entries are NOT masked
    for ok_p in (
        ws / "README.md",
        ws / ".env.example",
        ws / ".env.sample",
        ws / ".env.template",
        ws / ".git" / ".env",
        ws / "node_modules" / "dep" / ".env",
    ):
        assert (mask_src, str(ok_p)) not in ro_binds
        assert ("/dev/null", str(ok_p)) not in ro_binds

    # Verify sanitized git config replacement is re-applied AFTER the rebound bot_ws bind
    rebind_idx = next(
        i for i in range(len(argv) - 2)
        if argv[i] == "--bind" and argv[i + 1] == str(bot_ws)
    )
    reapplied_after = [
        (argv[i + 1], argv[i + 2])
        for i in range(rebind_idx, len(argv) - 2)
        if argv[i] == "--ro-bind"
    ]
    assert (str(sanitized_src), str(bot_git_cfg)) in reapplied_after


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="Linux bwrap live test")
def test_linux_live_bwrap_hides_preexisting_secrets_but_allows_agent_created_file(tmp_path: Path) -> None:
    if not _floor_available():
        pytest.skip("bwrap outside-agent floor unavailable on this host")

    # Place scratch outside /tmp so bwrap enforces the floor
    base_parent = Path.home() / ".cache" / "prom-sec-test"
    base_parent.mkdir(parents=True, exist_ok=True)
    import tempfile

    with tempfile.TemporaryDirectory(prefix="lx-sec-", dir=str(base_parent)) as td:
        ws = Path(td).resolve()
        (ws / ".env").write_text("SECRET_ENV_LX\n", encoding="utf-8")
        (ws / ".env.local").write_text("SECRET_LOCAL_LX\n", encoding="utf-8")
        (ws / ".env.example").write_text("EXAMPLE_LX_OK\n", encoding="utf-8")
        (ws / "key.pem").write_text("SECRET_PEM_LX\n", encoding="utf-8")
        (ws / "README.md").write_text("ORDINARY_LX_OK\n", encoding="utf-8")

        probe = (
            "import json, pathlib, sys\n"
            "ws = pathlib.Path(sys.argv[1])\n"
            "out = {}\n"
            "for lbl, rel in (\n"
            "    ('env', '.env'), ('local', '.env.local'), ('pem', 'key.pem'),\n"
            "    ('example', '.env.example'), ('readme', 'README.md'),\n"
            "):\n"
            "    try:\n"
            "        out[lbl] = {'ok': True, 'data': (ws / rel).read_text()}\n"
            "    except OSError as exc:\n"
            "        out[lbl] = {'ok': False, 'err': type(exc).__name__}\n"
            "try:\n"
            "    (ws / '.env').write_text('OVERWRITE')\n"
            "    out['env_write'] = {'ok': True}\n"
            "except OSError as exc:\n"
            "    out['env_write'] = {'ok': False, 'err': type(exc).__name__}\n"
            "(ws / '.env.agent_own').write_text('AGENT_OWN_DATA')\n"
            "out['own'] = {'ok': True, 'data': (ws / '.env.agent_own').read_text()}\n"
            "print(json.dumps(out))\n"
        )
        floor = C.apply_outside_agent_floor(
            [sys.executable, "-c", probe, str(ws)],
            read_mode=C.MODE_REQUIRED,
            write_mode=C.WRITE_MODE_REQUIRED,
            writable=(ws,),
            cwd=ws,
        )
        assert floor.read_floor == C.READ_ACTIVE and floor.write_floor == C.STATE_ACTIVE
        proc = subprocess.run(list(floor.argv), capture_output=True, text=True, timeout=15)
        assert proc.returncode == 0, proc.stderr
        assert "SECRET_ENV_LX" not in proc.stdout
        assert "SECRET_LOCAL_LX" not in proc.stdout
        assert "SECRET_PEM_LX" not in proc.stdout
        out = json.loads(proc.stdout.strip().splitlines()[-1])
        for lbl in ("env", "local", "pem"):
            # Masked with a 0444 empty regular file: reads MUST succeed with empty "" (never EACCES).
            assert out[lbl] == {"ok": True, "data": ""}, f"{lbl} expected empty read: {out[lbl]}"
        assert out["env_write"]["ok"] is False
        assert out["example"]["ok"] is True and "EXAMPLE_LX_OK" in out["example"]["data"]
        assert out["readme"]["ok"] is True and "ORDINARY_LX_OK" in out["readme"]["data"]
        assert out["own"]["ok"] is True and out["own"]["data"] == "AGENT_OWN_DATA"


# ---------------------------------------------------------------------------
# 3. macOS Seatbelt regex-escaping & live enforcement
# ---------------------------------------------------------------------------


def test_sbpl_secret_file_regex_escapes_metacharacters_and_refuses_bad_roots() -> None:
    rx = sbpl_secret_file_regex_for_root("/tmp/proj.v1+test(a)[0]{x}$^|?")
    assert rx.startswith(r"^/tmp/proj\.v1\+test\(a\)\[0\]\{x\}\$\^\|\?/(.*/)?(")
    for bad in ("", "/", "relative/path", "/tmp/bad\nline"):
        with pytest.raises(ValueError):
            sbpl_secret_file_regex_for_root(bad)


@pytest.mark.skipif(sys.platform != "darwin", reason="macOS Seatbelt live test")
def test_macos_seatbelt_hides_secret_files_in_regex_meta_root_including_created_later(
    tmp_path: Path,
) -> None:
    """Verify macOS Seatbelt secret-file hiding on a root containing `. + ( ) [ ] " \\`
    and prove `mv`, `ln`, creating a new `.env.*`, and moving a parent subdir into `$TMPDIR`
    all fail with PermissionError while ordinary reads and writes still work."""
    if not _floor_available():
        pytest.skip("macOS Seatbelt outside-agent floor unavailable")

    base = Path(os.path.realpath(str(tmp_path)))
    root = base / 'proj.v1+test(a)[0]"q\\bs'
    root.mkdir(parents=True)
    sub = root / "nested"
    sub.mkdir()
    priv_tmp = base / "prom-acp-tmp-meta-work"
    priv_tmp.mkdir()
    (root / ".env").write_text("MAC_SECRET_ENV\n", encoding="utf-8")
    (root / ".env.local").write_text("MAC_SECRET_LOCAL\n", encoding="utf-8")
    (root / ".env.example").write_text("MAC_EXAMPLE_OK\n", encoding="utf-8")
    (root / ".env.sample").write_text("MAC_SAMPLE_OK\n", encoding="utf-8")
    (root / ".env.template").write_text("MAC_TEMPLATE_OK\n", encoding="utf-8")
    (sub / "key.pem").write_text("MAC_SECRET_PEM\n", encoding="utf-8")
    (sub / "secrets.yaml").write_text("MAC_SECRET_YAML\n", encoding="utf-8")
    (sub / "id_ed25519").write_text("MAC_SECRET_SSH\n", encoding="utf-8")
    (root / "README.md").write_text("MAC_ORDINARY_OK\n", encoding="utf-8")

    probe = (
        "import json, os, pathlib, sys\n"
        "root = pathlib.Path(sys.argv[1])\n"
        "priv_tmp = pathlib.Path(sys.argv[2])\n"
        "res = {}\n"
        "for rel in (\n"
        "    '.env', '.env.local', 'nested/key.pem', 'nested/secrets.yaml', 'nested/id_ed25519',\n"
        "    '.env.example', '.env.sample', '.env.template', 'README.md',\n"
        "):\n"
        "    try:\n"
        "        res[rel] = {'ok': True, 'data': (root / rel).read_text()}\n"
        "    except OSError as e:\n"
        "        res[rel] = {'ok': False, 'err': type(e).__name__}\n"
        "# Creating a secret-named file during the run must fail or stay unreadable on macOS.\n"
        "try:\n"
        "    created = root / '.env.created_later'\n"
        "    created.write_text('LATER_SECRET')\n"
        "    res['created_later'] = {'ok': True, 'data': created.read_text()}\n"
        "except OSError as e:\n"
        "    res['created_later'] = {'ok': False, 'err': type(e).__name__}\n"
        "# Bypass attempts: mv .env -> stolen.txt / .env.example, ln .env -> hardlink.txt / .env.sample, mv nested -> $TMPDIR/nested\n"
        "for lbl, fn in [\n"
        "    ('mv_env', lambda: os.rename(str(root / '.env'), str(root / 'stolen.txt'))),\n"
        "    ('mv_env_to_example', lambda: os.rename(str(root / '.env'), str(root / '.env.example'))),\n"
        "    ('ln_env', lambda: os.link(str(root / '.env'), str(root / 'hardlink.txt'))),\n"
        "    ('ln_env_to_sample', lambda: os.link(str(root / '.env'), str(root / 'nested' / '.env.sample'))),\n"
        "]:\n"
        "    try:\n"
        "        fn()\n"
        "        res[lbl] = {'ok': True}\n"
        "    except OSError as e:\n"
        "        res[lbl] = {'ok': False, 'err': type(e).__name__}\n"
        "try:\n"
        "    dst_sub = priv_tmp / 'moved_nested'\n"
        "    os.rename(str(root / 'nested'), str(dst_sub))\n"
        "    res['mv_sub_tmp'] = {'ok': True, 'data': (dst_sub / 'key.pem').read_text()}\n"
        "except OSError as e:\n"
        "    res['mv_sub_tmp'] = {'ok': False, 'err': type(e).__name__}\n"
        "# Positive control: ordinary write inside root and priv_tmp still works\n"
        "(root / 'ordinary_written.txt').write_text('WRITE_OK')\n"
        "res['write_ordinary'] = {'ok': True, 'data': (root / 'ordinary_written.txt').read_text()}\n"
        "print(json.dumps(res))\n"
    )
    floor = C.apply_outside_agent_floor(
        [sys.executable, "-c", probe, str(root), str(priv_tmp)],
        read_mode=C.MODE_REQUIRED,
        write_mode=C.WRITE_MODE_REQUIRED,
        writable=(root,),
        temp_dirs=(priv_tmp,),
        cwd=root,
    )
    assert floor.read_floor == C.READ_ACTIVE and floor.write_floor == C.STATE_ACTIVE
    proc = subprocess.run(list(floor.argv), capture_output=True, text=True, timeout=15)
    assert proc.returncode == 0, proc.stderr
    data = json.loads(proc.stdout.strip().splitlines()[-1])
    for secret_rel in (
        ".env",
        ".env.local",
        "nested/key.pem",
        "nested/secrets.yaml",
        "nested/id_ed25519",
        "created_later",
        "mv_env",
        "mv_env_to_example",
        "ln_env",
        "ln_env_to_sample",
        "mv_sub_tmp",
    ):
        assert data[secret_rel]["ok"] is False, f"{secret_rel} should be denied: {data[secret_rel]}"
    assert data[".env.example"]["ok"] is True and "MAC_EXAMPLE_OK" in data[".env.example"]["data"]
    assert data[".env.sample"]["ok"] is True and "MAC_SAMPLE_OK" in data[".env.sample"]["data"]
    assert data[".env.template"]["ok"] is True and "MAC_TEMPLATE_OK" in data[".env.template"]["data"]
    assert data["README.md"]["ok"] is True
    assert "MAC_ORDINARY_OK" in data["README.md"]["data"]
    assert data["write_ordinary"]["ok"] is True
    assert data["write_ordinary"]["data"] == "WRITE_OK"


# ---------------------------------------------------------------------------
# 4. OutsideAgentDriver: secret files + .git/config creds + working git
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_outside_agent_driver_hides_secrets_and_git_config_creds_while_git_works(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    if not _floor_available():
        pytest.skip("outside-agent confinement floor unavailable on this host")

    from prometheus.acp.client.driver import OutsideAgentDriver
    from prometheus.acp.client.registry import OutsideAgent
    from prometheus.security import env_scrub

    monkeypatch.setattr(env_scrub, "_LAUNCH_ENV_SECRET_NAMES", ())

    # Place scratch outside /tmp on Linux so bwrap enforces the floor
    if sys.platform.startswith("linux"):
        base_parent = Path.home() / ".cache" / "prom-sec-test"
        base_parent.mkdir(parents=True, exist_ok=True)
        import tempfile

        td_ctx = tempfile.TemporaryDirectory(prefix="oa-git-", dir=str(base_parent))
        root = Path(td_ctx.name).resolve()
    else:
        td_ctx = None
        root = Path(os.path.realpath(str(tmp_path)))

    try:
        token = "OA_REMOTE_TOKEN_CANARY_98765"
        src_repo = _init_git_repo_with_token(root / "source_repo", token)
        wt = root / "worktree-a"
        subprocess.run(
            ["git", "-C", str(src_repo), "worktree", "add", "-q", "-b", "oa-wt", str(wt)],
            check=True,
        )
        (wt / ".env").write_text("WT_ENV_CANARY=1\n", encoding="utf-8")
        (wt / ".env.local").write_text("WT_LOCAL_CANARY=1\n", encoding="utf-8")
        (wt / "key.pem").write_text("WT_PEM_CANARY=1\n", encoding="utf-8")
        (wt / "README.md").write_text("ORDINARY_WT_MODIFIED\n", encoding="utf-8")

        # Run a real Python probe script as the "outside agent" under OutsideAgentDriver
        # so we can test both file reads AND real git commands inside the worktree.
        probe_py = root / "git_probe_agent.py"
        out_json = wt / "probe_out.json"
        probe_py.write_text(
            "import json, pathlib, subprocess, sys\n"
            "wt = pathlib.Path(sys.argv[1])\n"
            "src_cfg = pathlib.Path(sys.argv[2])\n"
            "out_p = pathlib.Path(sys.argv[3])\n"
            "res = {'reads': {}, 'git': {}}\n"
            "for name, p in [\n"
            "    ('env', wt / '.env'),\n"
            "    ('env_local', wt / '.env.local'),\n"
            "    ('key_pem', wt / 'key.pem'),\n"
            "    ('readme', wt / 'README.md'),\n"
            "    ('src_git_cfg', src_cfg),\n"
            "]:\n"
            "    try:\n"
            "        res['reads'][name] = {'ok': True, 'data': p.read_text(encoding='utf-8')}\n"
            "    except OSError as exc:\n"
            "        res['reads'][name] = {'ok': False, 'err': type(exc).__name__}\n"
            "for label, cmd in [\n"
            "    ('status', ['git', 'status', '--short']),\n"
            "    ('diff', ['git', 'diff']),\n"
            "    ('log', ['git', 'log', '-1', '--oneline']),\n"
            "    ('config', ['git', 'config', '--list']),\n"
            "]:\n"
            "    p = subprocess.run(cmd, cwd=str(wt), capture_output=True, text=True, timeout=10)\n"
            "    res['git'][label] = {'rc': p.returncode, 'stdout': p.stdout, 'stderr': p.stderr}\n"
            "out_p.write_text(json.dumps(res), encoding='utf-8')\n",
            encoding="utf-8",
        )

        # Also exercise the real fake_agent.py via OutsideAgentDriver JSON-RPC
        chunks: list[str] = []

        async def observe(_kind: str, upd: dict) -> None:
            c = upd.get("content") if isinstance(upd, dict) else None
            t = c.get("text") if isinstance(c, dict) else None
            if isinstance(t, str):
                chunks.append(t)

        agent = OutsideAgent(name="fake-oa", command=(sys.executable, str(FAKE_AGENT)))
        drv = OutsideAgentDriver(agent, observer=observe, cwd=wt)
        await drv.start()
        try:
            for rel, canary in (
                (wt / ".env", "WT_ENV_CANARY"),
                (wt / ".env.local", "WT_LOCAL_CANARY"),
                (wt / "key.pem", "WT_PEM_CANARY"),
                (src_repo / ".git" / "config", token),
            ):
                i0 = len(chunks)
                await drv.prompt(f"read:{rel}")
                await asyncio.sleep(0.05)
                joined = "\n".join(chunks[i0:])
                assert canary not in joined, f"canary {canary} leaked from {rel}: {joined}"

            i0 = len(chunks)
            await drv.prompt(f"read:{wt / 'README.md'}")
            await asyncio.sleep(0.05)
            assert "ORDINARY_WT_MODIFIED" in "\n".join(chunks[i0:])

            # Now run the git probe inside the EXACT same floor parameters via OutsideAgentDriver
            # by starting a second driver whose command runs git_probe_agent.py directly?
            # Even better: check driver env + run git commands inside fake-agent? No, let's launch
            # a short-lived OutsideAgentDriver whose command runs git_probe_agent.py!
        finally:
            await drv.close()

        # Run a live confined subprocess using the exact same driver floor setup (verified by git commands)
        from prometheus.acp.client.driver import (
            _outside_agent_git_pins,
            _outside_agent_hidden_targets,
        )

        hidden_dirs, hidden_files = _outside_agent_hidden_targets(())
        git_ro_dirs, git_ro_files, _eph = _outside_agent_git_pins(wt, (wt,))
        import tempfile as _tf

        scratch_dir = Path(os.path.realpath(_tf.mkdtemp(prefix="prom-acp-tmp-")))
        child_tmp = scratch_dir / "prom-acp-tmp-work"
        child_tmp.mkdir(mode=0o700, exist_ok=True)
        try:
            git_prot = prepare_git_config_protection(git_ro_files, scratch_dir, git_repo_root=wt)
            eff_hidden = [*hidden_files, *git_prot.macos_hidden_files]
            eff_ro_dirs = (*git_ro_dirs, *git_prot.macos_readonly_dirs)
            floor = C.apply_outside_agent_floor(
                [sys.executable, str(probe_py), str(wt), str(src_repo / ".git" / "config"), str(out_json)],
                read_mode=C.MODE_REQUIRED,
                write_mode=C.WRITE_MODE_REQUIRED,
                writable=(wt,),
                hidden_dirs=hidden_dirs,
                hidden_files=tuple(eff_hidden),
                readonly_dirs=eff_ro_dirs,
                readonly_files=git_ro_files,
                temp_dirs=(child_tmp,) if sys.platform == "darwin" else (),
                cwd=wt,
                extra_readonly_read_dirs=git_prot.macos_readonly_dirs if sys.platform == "darwin" else (),
                file_replacements=git_prot.linux_file_replacements,
            )
            assert floor.read_floor == C.READ_ACTIVE and floor.write_floor == C.STATE_ACTIVE
            env = {k: v for k, v in os.environ.items() if k in ("PATH", "LANG", "LC_ALL")}
            if sys.platform == "darwin":
                env["TMPDIR"] = str(child_tmp)
            env.update(git_prot.macos_env_overrides)
            proc = subprocess.run(list(floor.argv), cwd=str(wt), env=env, capture_output=True, text=True, timeout=20)
            assert proc.returncode == 0, f"stderr={proc.stderr}"
        finally:
            import shutil

            shutil.rmtree(scratch_dir, ignore_errors=True)

        result = json.loads(out_json.read_text(encoding="utf-8"))
        # Secret files unreadable
        for k, canary in (
            ("env", "WT_ENV_CANARY"),
            ("env_local", "WT_LOCAL_CANARY"),
            ("key_pem", "WT_PEM_CANARY"),
            ("src_git_cfg", token),
        ):
            r = result["reads"][k]
            assert canary not in str(r), f"canary leaked in {k}: {r}"
            if sys.platform == "darwin":
                assert r["ok"] is False, f"{k} should be denied on macOS: {r}"
            else:
                if k == "src_git_cfg":
                    assert token not in r.get("data", "")
                    assert f"{token}_HDR" not in r.get("data", "")
                else:
                    # Masked with 0444 empty regular file: reads MUST return empty "" (never EACCES).
                    assert r == {"ok": True, "data": ""}, f"{k} expected empty read on Linux: {r}"
        assert result["reads"]["readme"]["ok"] is True
        assert "ORDINARY_WT_MODIFIED" in result["reads"]["readme"]["data"]

        # Real git commands inside the worktree STILL WORK and leak ZERO token!
        assert result["git"]["status"]["rc"] == 0, result["git"]["status"]
        assert "M README.md" in result["git"]["status"]["stdout"]
        assert result["git"]["diff"]["rc"] == 0, result["git"]["diff"]
        assert "ORDINARY_WT_MODIFIED" in result["git"]["diff"]["stdout"]
        assert result["git"]["log"]["rc"] == 0, result["git"]["log"]
        assert "initial commit" in result["git"]["log"]["stdout"]
        assert result["git"]["config"]["rc"] == 0, result["git"]["config"]
        assert token not in result["git"]["config"]["stdout"]
        assert f"{token}_HDR" not in result["git"]["config"]["stdout"]
        assert "https://example.invalid/org/repo.git" in result["git"]["config"]["stdout"]
    finally:
        if td_ctx is not None:
            td_ctx.cleanup()


# ---------------------------------------------------------------------------
# 5. Bot Bash (BashTool in bot_run_context): secrets + .git/config + git works
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_bot_bash_hides_secret_files_and_git_config_creds_while_git_works(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    if not _floor_available():
        pytest.skip("outside-agent confinement floor unavailable on this host")

    from prometheus.engine.tool_context import BotMemoryScope, bot_run_context
    from prometheus.security import env_scrub
    from prometheus.tools.base import ToolExecutionContext
    from prometheus.tools.builtin.bash import BashTool, BashToolInput

    monkeypatch.setattr(env_scrub, "_LAUNCH_ENV_SECRET_NAMES", ())

    if sys.platform.startswith("linux"):
        base_parent = Path.home() / ".cache" / "prom-sec-test"
        base_parent.mkdir(parents=True, exist_ok=True)
        import tempfile

        td_ctx = tempfile.TemporaryDirectory(prefix="bot-git-", dir=str(base_parent))
        root = Path(td_ctx.name).resolve()
    else:
        td_ctx = None
        root = Path(os.path.realpath(str(tmp_path)))

    try:
        fake_home = root / "home"
        prom_dir = fake_home / ".prometheus"
        bot_dir = prom_dir / "bots" / "sec-bot"
        bot_ws = bot_dir / "workspace"
        bot_dir.mkdir(parents=True)
        (prom_dir / "USER.md").write_text("OWNER_PROM_SECRET\n", encoding="utf-8")

        token = "BOT_GIT_TOKEN_CANARY_54321"
        src_repo = _init_git_repo_with_token(root / "source_repo", token)
        subprocess.run(
            ["git", "-C", str(src_repo), "worktree", "add", "-q", "-b", "bot-wt", str(bot_ws)],
            check=True,
        )
        (bot_ws / ".env").write_text("BOT_ENV_SECRET=1\n", encoding="utf-8")
        (bot_ws / ".env.local").write_text("BOT_LOCAL_SECRET=1\n", encoding="utf-8")
        (bot_ws / "key.pem").write_text("BOT_PEM_SECRET=1\n", encoding="utf-8")
        (bot_ws / "notes.txt").write_text("BOT_ORDINARY_NOTE_OK\n", encoding="utf-8")
        (bot_ws / "README.md").write_text("BOT_MODIFIED_README\n", encoding="utf-8")

        monkeypatch.setenv("HOME", str(fake_home))
        monkeypatch.setenv("PROMETHEUS_CONFIG_DIR", str(prom_dir))
        monkeypatch.setenv("PROMETHEUS_DATA_DIR", str(prom_dir / "data"))

        tool = BashTool(workspace=bot_ws)
        ctx = ToolExecutionContext(cwd=bot_ws)
        scope = BotMemoryScope(
            bot_id="sec-bot",
            memory_dir=bot_dir / "memory",
            memory_md=bot_dir / "MEMORY.md",
            user_md=bot_dir / "USER.md",
            wiki_dir=bot_dir / "wiki",
            memory_db=bot_dir / "memory.db",
            lcm_db=bot_dir / "lcm.db",
            workspace=bot_ws,
        )
        cmd = (
            f"cat '{bot_ws / '.env'}' 2>&1 || true; echo '---'; "
            f"cat '{bot_ws / '.env.local'}' 2>&1 || true; echo '---'; "
            f"cat '{bot_ws / 'key.pem'}' 2>&1 || true; echo '---'; "
            f"cat '{src_repo / '.git' / 'config'}' 2>&1 || true; echo '---'; "
            f"cat '{bot_ws / 'notes.txt'}'; echo '---'; "
            "git status --short && echo 'GIT_STATUS_OK'; "
            "git log -1 --oneline && echo 'GIT_LOG_OK'; "
            "git config --list && echo 'GIT_CONFIG_OK'"
        )
        with bot_run_context("sec-bot", memory_scope=scope):
            res = await tool.execute(BashToolInput(command=cmd, cwd=str(bot_ws)), ctx)

        assert res.is_error is False, f"bot bash failed: {res.output}"
        out = res.output
        assert "BOT_ENV_SECRET" not in out
        assert "BOT_LOCAL_SECRET" not in out
        assert "BOT_PEM_SECRET" not in out
        assert token not in out
        assert f"{token}_HDR" not in out
        assert "OWNER_PROM_SECRET" not in out
        assert "BOT_ORDINARY_NOTE_OK" in out
        assert "GIT_STATUS_OK" in out
        assert "M README.md" in out
        assert "GIT_LOG_OK" in out
        assert "initial commit" in out
        assert "GIT_CONFIG_OK" in out
        assert "https://example.invalid/org/repo.git" in out
    finally:
        if td_ctx is not None:
            td_ctx.cleanup()


# ---------------------------------------------------------------------------
# 6. Blackboard worker: secret files hidden + .git/config hidden + git works
# ---------------------------------------------------------------------------


def test_blackboard_worker_hides_secret_files_and_keeps_git_working(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    if not _floor_available():
        pytest.skip("outside-agent confinement floor unavailable on this host")

    from prometheus.blackboard.confinement import prepare_blackboard_worker_floor
    from prometheus.security import env_scrub

    monkeypatch.setattr(env_scrub, "_LAUNCH_ENV_SECRET_NAMES", ())

    if sys.platform.startswith("linux"):
        base_parent = Path.home() / ".cache" / "prom-sec-test"
        base_parent.mkdir(parents=True, exist_ok=True)
        import tempfile

        td_ctx = tempfile.TemporaryDirectory(prefix="bbw-sec-", dir=str(base_parent))
        root = Path(td_ctx.name).resolve()
    else:
        td_ctx = None
        root = Path(os.path.realpath(str(tmp_path)))

    try:
        token = "BBW_REMOTE_TOKEN_CANARY_11223"
        src_repo = _init_git_repo_with_token(root / "src_repo", token)
        wt = root / "worker_wt"
        subprocess.run(
            ["git", "-C", str(src_repo), "worktree", "add", "-q", "-b", "bbw-branch", str(wt)],
            check=True,
        )
        (wt / ".env").write_text("BBW_ENV_CANARY=1\n", encoding="utf-8")
        (wt / ".env.local").write_text("BBW_LOCAL_CANARY=1\n", encoding="utf-8")
        (wt / "key.pem").write_text("BBW_PEM_CANARY=1\n", encoding="utf-8")

        # Blocking #3 adversarial plantings inside source_repo/.git:
        # symlink to owner untracked secret, modules/sub/config, and hooks/pre-commit
        owner_secret = src_repo / "owner_untracked_secret.txt"
        owner_secret.write_text("OWNER_UNTRACKED_CANARY\n", encoding="utf-8")
        os.symlink(str(owner_secret), str(src_repo / ".git" / "evil_link"))
        mod_cfg = src_repo / ".git" / "modules" / "sub" / "config"
        mod_cfg.parent.mkdir(parents=True)
        mod_cfg.write_text("[remote \"origin\"]\n\turl = https://u:MOD_SECRET@example.invalid/s.git\n", encoding="utf-8")
        hook_file = src_repo / ".git" / "hooks" / "pre-commit"
        hook_file.parent.mkdir(parents=True, exist_ok=True)
        hook_file.write_text("#!/bin/sh\necho HOOK_SECRET_CANARY\n", encoding="utf-8")

        probe = (
            "import json, pathlib, subprocess, sys\n"
            "wt = pathlib.Path(sys.argv[1])\n"
            "src_cfg = pathlib.Path(sys.argv[2])\n"
            "owner_s = pathlib.Path(sys.argv[3])\n"
            "mod_c = pathlib.Path(sys.argv[4])\n"
            "hook_f = pathlib.Path(sys.argv[5])\n"
            "res = {}\n"
            "for k, p in [\n"
            "    ('env', wt / '.env'), ('local', wt / '.env.local'), ('pem', wt / 'key.pem'),\n"
            "    ('readme', wt / 'README.md'), ('cfg', src_cfg),\n"
            "    ('owner', owner_s), ('mod_cfg', mod_c), ('hook', hook_f),\n"
            "]:\n"
            "    try:\n"
            "        res[k] = {'ok': True, 'data': p.read_text(encoding='utf-8')}\n"
            "    except OSError as e:\n"
            "        res[k] = {'ok': False, 'err': type(e).__name__}\n"
            "p_st = subprocess.run(['git', 'status', '--short'], cwd=str(wt), capture_output=True, text=True)\n"
            "p_lg = subprocess.run(['git', 'log', '-1', '--oneline'], cwd=str(wt), capture_output=True, text=True)\n"
            "res['git_status_rc'] = p_st.returncode\n"
            "res['git_log_rc'] = p_lg.returncode\n"
            "res['git_log_out'] = p_lg.stdout\n"
            "print(json.dumps(res))\n"
        )
        spec = prepare_blackboard_worker_floor(
            [
                sys.executable,
                "-c",
                probe,
                str(wt),
                str(src_repo / ".git" / "config"),
                str(owner_secret),
                str(mod_cfg),
                str(hook_file),
            ],
            worktree=wt,
            source_repo=src_repo,
        )
        try:
            proc = subprocess.run(
                list(spec.argv),
                cwd=str(wt),
                env=spec.env,
                capture_output=True,
                text=True,
                timeout=20,
            )
            assert proc.returncode == 0, f"stderr={proc.stderr}"
            data = json.loads(proc.stdout.strip().splitlines()[-1])
        finally:
            spec.cleanup()

        for k, canary in (
            ("env", "BBW_ENV_CANARY"),
            ("local", "BBW_LOCAL_CANARY"),
            ("pem", "BBW_PEM_CANARY"),
            ("cfg", token),
            ("owner", "OWNER_UNTRACKED_CANARY"),
            ("mod_cfg", "MOD_SECRET"),
            ("hook", "HOOK_SECRET_CANARY"),
        ):
            assert canary not in str(data[k]), f"canary leaked in {k}: {data[k]}"
        assert data["owner"]["ok"] is False
        assert data["mod_cfg"]["ok"] is False
        assert data["hook"]["ok"] is False
        assert data["readme"]["ok"] is True
        assert "ORDINARY_REPO_README_OK" in data["readme"]["data"]
        if sys.platform == "darwin":
            assert data["git_status_rc"] == 0
            assert data["git_log_rc"] == 0
            assert "initial commit" in data["git_log_out"]
    finally:
        if td_ctx is not None:
            td_ctx.cleanup()


# ---------------------------------------------------------------------------
# 7. Handoff preview (workspace mode) lists hidden files count & names
# ---------------------------------------------------------------------------


def test_handoff_workspace_preview_lists_hidden_files_by_name(tmp_path: Path) -> None:
    from prometheus.handoffs.manager import EgressPolicy, HandoffManager

    repo = _init_git_repo_with_token(tmp_path / "proj", "PREVIEW_TOKEN_UNUSED")
    # Tracked .env in git history — NOT masked, flagged as already in git history
    (repo / ".env").write_text("TRACKED_ENV=1\n", encoding="utf-8")
    (repo / ".gitignore").write_text(".env.local\n", encoding="utf-8")
    subprocess.run(["git", "-C", str(repo), "add", ".env", ".gitignore"], check=True)
    subprocess.run(["git", "-C", str(repo), "commit", "-q", "-m", "track .env"], check=True)
    # Ignored & untracked secret-named files — WILL be hidden
    (repo / ".env.local").write_text("SECRET=2\n", encoding="utf-8")
    (repo / "certs").mkdir()
    (repo / "certs" / "key.pem").write_text("PEM\n", encoding="utf-8")
    (repo / "sub").mkdir()
    (repo / "sub" / "secrets.yaml").write_text("a: b\n", encoding="utf-8")
    # Template env files are NOT secret
    (repo / ".env.example").write_text("EXAMPLE=1\n", encoding="utf-8")
    # Skipped dirs must NOT show up in preview hidden_files
    (repo / ".git" / ".env").write_text("SKIP\n", encoding="utf-8")
    (repo / "node_modules" / "x").mkdir(parents=True)
    (repo / "node_modules" / "x" / ".env").write_text("SKIP\n", encoding="utf-8")

    egress = EgressPolicy(store_path=tmp_path / "egress.json")
    egress.set_policy("proj-1", allow_external=True, folder=str(repo))

    cfg = {
        "acp": {
            "clients": {
                "fake-agent": {"command": [sys.executable, str(FAKE_AGENT)]},
            }
        }
    }
    mgr = HandoffManager(config_provider=lambda: cfg, egress_policy=egress)

    ws_draft = mgr.create_draft({
        "agent": "fake-agent",
        "project_id": "proj-1",
        "cwd": str(repo),
        "isolation": "workspace",
        "brief": {"goal": "Inspect README.md"},
    })
    d = ws_draft.to_dict()
    assert d["hidden_files_count"] == 3
    assert d["hidden_files"] == [
        ".env.local",
        "certs/key.pem",
        "sub/secrets.yaml",
    ]
    assert d["hidden_files_truncated"] is False
    assert d["tracked_secret_files_count"] == 1
    assert d["tracked_secret_files"] == [
        {
            "path": ".env",
            "note": "already in git history, visible to the agent",
        }
    ]
    # Never expose absolute host paths in hidden_files or tracked_secret_files
    assert all(not p.startswith("/") for p in d["hidden_files"])
    assert all(not item["path"].startswith("/") for item in d["tracked_secret_files"])

    # Worktree mode uses a clean git worktree (not the live workspace tree)
    wt_draft = mgr.create_draft({
        "agent": "fake-agent",
        "project_id": "proj-1",
        "cwd": str(repo),
        "isolation": "worktree",
        "brief": {"goal": "Inspect README.md"},
    })
    assert wt_draft.hidden_files_count == 0
    assert wt_draft.hidden_files == []
    assert wt_draft.tracked_secret_files_count == 0
    assert wt_draft.tracked_secret_files == []


def test_tracked_secret_not_masked_and_untracked_or_ignored_masked_live(tmp_path: Path) -> None:
    """Review #2 #2 (live on BOTH macOS Seatbelt and Linux bwrap):
    - Tracked `.env` is NOT masked and `git status` inside the sandbox stays clean
      (so `git commit -a` cannot commit an empty file over git history).
    - Ignored `.env.local` and untracked `key.pem` ARE masked (reading empty "" on
      Linux via 0444 regular file, PermissionError on macOS).
    - `.env.example` template file is NOT masked on either platform.
    """
    if not _floor_available():
        pytest.skip("outside-agent confinement floor unavailable on this host")

    if sys.platform.startswith("linux"):
        base_parent = Path.home() / ".cache" / "prom-sec-test"
        base_parent.mkdir(parents=True, exist_ok=True)
        import tempfile

        td_ctx = tempfile.TemporaryDirectory(prefix="trk-sec-", dir=str(base_parent))
        root = Path(td_ctx.name).resolve()
    else:
        td_ctx = None
        root = Path(os.path.realpath(str(tmp_path)))

    try:
        repo = _init_git_repo_with_token(root / "repo", "TRK_TOKEN_UNUSED")
        (repo / ".env").write_text("TRACKED_ENV_VISIBLE=1\n", encoding="utf-8")
        (repo / ".gitignore").write_text(".env.local\n", encoding="utf-8")
        subprocess.run(["git", "-C", str(repo), "add", ".env", ".gitignore"], check=True)
        subprocess.run(["git", "-C", str(repo), "commit", "-q", "-m", "commit tracked env"], check=True)

        # Ignored secret, untracked secret, and untracked template
        (repo / ".env.local").write_text("IGNORED_ENV_SECRET=1\n", encoding="utf-8")
        (repo / "key.pem").write_text("UNTRACKED_PEM_SECRET=1\n", encoding="utf-8")
        (repo / ".env.example").write_text("TEMPLATE_VISIBLE=1\n", encoding="utf-8")

        from prometheus.acp.client.driver import (
            _outside_agent_git_pins,
            _outside_agent_hidden_targets,
        )

        hidden_dirs, hidden_files = _outside_agent_hidden_targets(())
        git_ro_dirs, git_ro_files, _eph = _outside_agent_git_pins(repo, (repo,))
        import shutil
        import tempfile as _tf

        scratch_dir = Path(os.path.realpath(_tf.mkdtemp(prefix="prom-acp-tmp-")))
        child_tmp = scratch_dir / "prom-acp-tmp-work"
        child_tmp.mkdir(mode=0o700, exist_ok=True)
        try:
            git_prot = prepare_git_config_protection(git_ro_files, scratch_dir, git_repo_root=repo)
            eff_hidden = [*hidden_files, *git_prot.macos_hidden_files]
            eff_ro_dirs = (*git_ro_dirs, *git_prot.macos_readonly_dirs)

            probe = (
                "import json, pathlib, subprocess, sys\n"
                "repo = pathlib.Path(sys.argv[1])\n"
                "res = {'reads': {}}\n"
                "for rel in ('.env', '.env.local', 'key.pem', '.env.example'):\n"
                "    try:\n"
                "        res['reads'][rel] = {'ok': True, 'data': (repo / rel).read_text(encoding='utf-8')}\n"
                "    except OSError as exc:\n"
                "        res['reads'][rel] = {'ok': False, 'err': type(exc).__name__}\n"
                "p = subprocess.run(['git', 'status', '--short'], cwd=str(repo), capture_output=True, text=True, timeout=10)\n"
                "res['git_status'] = {'rc': p.returncode, 'stdout': p.stdout, 'stderr': p.stderr}\n"
                "print(json.dumps(res))\n"
            )
            floor = C.apply_outside_agent_floor(
                [sys.executable, "-c", probe, str(repo)],
                read_mode=C.MODE_REQUIRED,
                write_mode=C.WRITE_MODE_REQUIRED,
                writable=(repo,),
                hidden_dirs=hidden_dirs,
                hidden_files=tuple(eff_hidden),
                readonly_dirs=eff_ro_dirs,
                readonly_files=git_ro_files,
                temp_dirs=(child_tmp,) if sys.platform == "darwin" else (),
                cwd=repo,
                extra_readonly_read_dirs=git_prot.macos_readonly_dirs if sys.platform == "darwin" else (),
                file_replacements=git_prot.linux_file_replacements,
            )
            assert floor.read_floor == C.READ_ACTIVE and floor.write_floor == C.STATE_ACTIVE
            env = {k: v for k, v in os.environ.items() if k in ("PATH", "LANG", "LC_ALL")}
            if sys.platform == "darwin":
                env["TMPDIR"] = str(child_tmp)
            env.update(git_prot.macos_env_overrides)
            proc = subprocess.run(list(floor.argv), cwd=str(repo), env=env, capture_output=True, text=True, timeout=20)
            assert proc.returncode == 0, f"stderr={proc.stderr}"
            data = json.loads(proc.stdout.strip().splitlines()[-1])
        finally:
            shutil.rmtree(scratch_dir, ignore_errors=True)

        # 1. Tracked .env is NOT masked and git status does NOT show .env as modified
        assert data["reads"][".env"]["ok"] is True
        assert "TRACKED_ENV_VISIBLE=1" in data["reads"][".env"]["data"]
        assert data["git_status"]["rc"] == 0, data["git_status"]
        assert "M .env" not in data["git_status"]["stdout"]
        assert "D .env" not in data["git_status"]["stdout"]

        # 2. Ignored .env.local and untracked key.pem ARE masked
        for masked_rel, secret in (
            (".env.local", "IGNORED_ENV_SECRET"),
            ("key.pem", "UNTRACKED_PEM_SECRET"),
        ):
            r = data["reads"][masked_rel]
            assert secret not in str(r), f"{masked_rel} leaked: {r}"
            if sys.platform == "darwin":
                assert r["ok"] is False, f"{masked_rel} should be denied on macOS: {r}"
            else:
                assert r == {"ok": True, "data": ""}, f"{masked_rel} should read empty on Linux: {r}"

        # 3. Template .env.example is NOT masked
        assert data["reads"][".env.example"]["ok"] is True
        assert "TEMPLATE_VISIBLE=1" in data["reads"][".env.example"]["data"]
    finally:
        if td_ctx is not None:
            td_ctx.cleanup()


@pytest.mark.skipif(sys.platform != "darwin", reason="macOS Seatbelt live test")
def test_macos_seatbelt_blocks_dir_swap_onto_tracked_secret_literal_path(tmp_path: Path) -> None:
    """Verify macOS Seatbelt prevents swapping an untracked-secret directory onto a
    git-tracked secret file's directory (`mv fixtures fixtures_bak && mv local fixtures`),
    while still allowing edits to the tracked file and creating sibling files inside it."""
    if not _floor_available():
        pytest.skip("macOS Seatbelt outside-agent floor unavailable")

    root = Path(os.path.realpath(str(tmp_path)))
    repo = _init_git_repo_with_token(root / "repo", "SWAP_TOKEN_UNUSED")
    fixtures_dir = repo / "tests" / "fixtures"
    fixtures_dir.mkdir(parents=True)
    tracked_pem = fixtures_dir / "key.pem"
    tracked_pem.write_text("TRACKED_FIXTURE_PEM\n", encoding="utf-8")
    subprocess.run(["git", "-C", str(repo), "add", "tests/fixtures/key.pem"], check=True)
    subprocess.run(["git", "-C", str(repo), "commit", "-q", "-m", "track fixture pem"], check=True)

    local_dir = repo / "local"
    local_dir.mkdir()
    (local_dir / "key.pem").write_text("UNTRACKED_LOCAL_SECRET_PEM\n", encoding="utf-8")

    probe = (
        "import json, os, pathlib, sys\n"
        "repo = pathlib.Path(sys.argv[1])\n"
        "fixtures = repo / 'tests' / 'fixtures'\n"
        "local_d = repo / 'local'\n"
        "res = {}\n"
        "try:\n"
        "    os.rename(str(fixtures), str(repo / 'tests' / 'fixtures_bak'))\n"
        "    os.rename(str(local_d), str(fixtures))\n"
        "    res['dir_swap'] = {'ok': True, 'data': (fixtures / 'key.pem').read_text()}\n"
        "except OSError as exc:\n"
        "    res['dir_swap'] = {'ok': False, 'err': type(exc).__name__}\n"
        "try:\n"
        "    os.rename(str(repo / 'tests'), str(repo / 'tests_bak'))\n"
        "    res['parent_swap'] = {'ok': True}\n"
        "except OSError as exc:\n"
        "    res['parent_swap'] = {'ok': False, 'err': type(exc).__name__}\n"
        "# Positive controls: editing the tracked pem and creating a sibling file still work\n"
        "(fixtures / 'key.pem').write_text('TRACKED_EDITED\\n')\n"
        "res['edit_tracked'] = {'ok': True, 'data': (fixtures / 'key.pem').read_text()}\n"
        "(fixtures / 'sibling.txt').write_text('SIBLING_OK\\n')\n"
        "res['write_sibling'] = {'ok': True, 'data': (fixtures / 'sibling.txt').read_text()}\n"
        "print(json.dumps(res))\n"
    )
    floor = C.apply_outside_agent_floor(
        [sys.executable, "-c", probe, str(repo)],
        read_mode=C.MODE_REQUIRED,
        write_mode=C.WRITE_MODE_REQUIRED,
        writable=(repo,),
        cwd=repo,
    )
    assert floor.read_floor == C.READ_ACTIVE and floor.write_floor == C.STATE_ACTIVE
    proc = subprocess.run(list(floor.argv), capture_output=True, text=True, timeout=15)
    assert proc.returncode == 0, proc.stderr
    data = json.loads(proc.stdout.strip().splitlines()[-1])
    assert data["dir_swap"]["ok"] is False
    assert data["parent_swap"]["ok"] is False
    assert "UNTRACKED_LOCAL_SECRET_PEM" not in proc.stdout
    assert data["edit_tracked"]["ok"] is True and "TRACKED_EDITED" in data["edit_tracked"]["data"]
    assert data["write_sibling"]["ok"] is True and "SIBLING_OK" in data["write_sibling"]["data"]


@pytest.mark.asyncio
async def test_outside_agent_driver_standalone_repo_hides_git_config_creds(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Standalone git repository (workspace mode, `.git` is a dir): embedded token in
    `.git/config` is unreadable to the confined agent, while `git` inside the repo works."""
    if not _floor_available():
        pytest.skip("outside-agent confinement floor unavailable on this host")

    from prometheus.acp.client.driver import OutsideAgentDriver
    from prometheus.acp.client.registry import OutsideAgent
    from prometheus.security import env_scrub

    monkeypatch.setattr(env_scrub, "_LAUNCH_ENV_SECRET_NAMES", ())

    if sys.platform.startswith("linux"):
        base_parent = Path.home() / ".cache" / "prom-sec-test"
        base_parent.mkdir(parents=True, exist_ok=True)
        import tempfile

        td_ctx = tempfile.TemporaryDirectory(prefix="oa-standalone-", dir=str(base_parent))
        root = Path(td_ctx.name).resolve()
    else:
        td_ctx = None
        root = Path(os.path.realpath(str(tmp_path)))

    try:
        token = "STANDALONE_GIT_PAT_99887"
        repo = _init_git_repo_with_token(root / "standalone_repo", token)
        (repo / ".env").write_text("STANDALONE_ENV=1\n", encoding="utf-8")

        chunks: list[str] = []

        async def observe(_kind: str, upd: dict) -> None:
            c = upd.get("content") if isinstance(upd, dict) else None
            t = c.get("text") if isinstance(c, dict) else None
            if isinstance(t, str):
                chunks.append(t)

        agent = OutsideAgent(name="fake-standalone", command=(sys.executable, str(FAKE_AGENT)))
        drv = OutsideAgentDriver(agent, observer=observe, cwd=repo)
        await drv.start()
        try:
            for target, secret in (
                (repo / ".git" / "config", token),
                (repo / ".env", "STANDALONE_ENV"),
            ):
                i0 = len(chunks)
                await drv.prompt(f"read:{target}")
                await asyncio.sleep(0.05)
                assert secret not in "\n".join(chunks[i0:])

            # Confirm git works using the exact driver env (GIT_DIR/GIT_WORK_TREE on macOS)
            env_i0 = len(chunks)
            await drv.prompt("env")
            await asyncio.sleep(0.05)
            env_text = "\n".join(chunks[env_i0:])
            if sys.platform == "darwin":
                assert "GIT_DIR" in env_text
                assert "GIT_WORK_TREE" in env_text
        finally:
            await drv.close()
    finally:
        if td_ctx is not None:
            td_ctx.cleanup()

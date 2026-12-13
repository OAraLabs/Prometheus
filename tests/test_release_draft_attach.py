"""Tests for single-draft release attachment and safe publish (v0.10.0 duplicate-draft fix).

Covers ``packaging/attach_draft_release.py`` plus static guards on both
``.github/workflows/release.yml`` and ``.github/workflows/release-macos.yml``.
"""

from __future__ import annotations

import copy
import importlib.util
import json
import subprocess
import sys
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any
from unittest.mock import patch

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "packaging" / "attach_draft_release.py"
RELEASE_WF = ROOT / ".github" / "workflows" / "release.yml"
RELEASE_MACOS_WF = ROOT / ".github" / "workflows" / "release-macos.yml"


def _load_mod():
    spec = importlib.util.spec_from_file_location("attach_draft_release", SCRIPT)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


MOD = _load_mod()
ReleaseError = MOD.ReleaseError


class FakeGitHubClient:
    """In-memory GitHub Releases fake faithfully reproducing GitHub's duplicate-draft behavior."""

    def __init__(self, *, tags: set[str] | None = None, releases: list[dict[str, Any]] | None = None) -> None:
        self.tags: set[str] = {"v0.10.1"} if tags is None else set(tags)
        self._releases: dict[int, dict[str, Any]] = {}
        self._next_release_id = 100
        self._next_asset_id = 1000
        for rel in releases or []:
            rid = int(rel["id"])
            self._releases[rid] = copy.deepcopy(rel)
            self._next_release_id = max(self._next_release_id, rid + 1)
            for asset in rel.get("assets") or []:
                self._next_asset_id = max(self._next_asset_id, int(asset["id"]) + 1)

        self.create_calls = 0
        self.delete_release_calls: list[int] = []
        self.delete_asset_calls: list[int] = []
        self.upload_calls: list[tuple[int, str, int]] = []
        self.publish_calls: list[tuple[int, str, bool]] = []
        self.on_create_hook = None
        self.on_list_hook = None
        self.hidden_from_list: set[int] = set()  # simulate GitHub's list lagging behind a create
        self.get_release_missing: set[int] = set()
        self.corrupt_uploaded_size: dict[str, int] = {}
        self.drop_uploaded_asset: set[str] = set()

    def tag_exists(self, repo: str, tag: str) -> bool:
        return tag in self.tags

    def list_releases(self, repo: str) -> list[dict[str, Any]]:
        if self.on_list_hook is not None:
            self.on_list_hook(self)
        return [copy.deepcopy(r) for rid, r in self._releases.items() if rid not in self.hidden_from_list]

    def get_release(self, repo: str, release_id: int) -> dict[str, Any]:
        if release_id not in self._releases or release_id in self.get_release_missing:
            raise ReleaseError(f"Release {release_id} not found")
        return copy.deepcopy(self._releases[release_id])

    def create_draft(self, repo: str, tag: str, title: str, notes: str) -> dict[str, Any]:
        self.create_calls += 1
        if self.on_create_hook is not None:
            self.on_create_hook(self, tag)
        rid = self._next_release_id
        self._next_release_id += 1
        rel = {
            "id": rid,
            "tag_name": tag,
            "name": title,
            "body": notes,
            "draft": True,
            "prerelease": False,
            "assets": [],
            "html_url": f"https://github.com/{repo}/releases/tag/{tag}",
        }
        self._releases[rid] = rel
        return copy.deepcopy(rel)

    def delete_release(self, repo: str, release_id: int) -> None:
        self.delete_release_calls.append(release_id)
        self._releases.pop(release_id, None)

    def delete_asset(self, repo: str, asset_id: int) -> None:
        self.delete_asset_calls.append(asset_id)
        for rel in self._releases.values():
            rel["assets"] = [a for a in rel.get("assets") or [] if int(a["id"]) != asset_id]

    def upload_asset(self, repo: str, release_id: int, file_path: Path) -> dict[str, Any]:
        size = file_path.stat().st_size
        self.upload_calls.append((release_id, file_path.name, size))
        rel = self._releases[release_id]
        if any(a["name"] == file_path.name for a in rel["assets"]):
            raise ReleaseError(f"Asset already exists: {file_path.name}")
        reported_size = self.corrupt_uploaded_size.get(file_path.name, size)
        asset = {"id": self._next_asset_id, "name": file_path.name, "size": reported_size}
        self._next_asset_id += 1
        if file_path.name not in self.drop_uploaded_asset:
            rel["assets"].append(asset)
        return copy.deepcopy(asset)

    def publish_release(self, repo: str, release_id: int, tag: str, *, prerelease: bool) -> dict[str, Any]:
        self.publish_calls.append((release_id, tag, prerelease))
        rel = self._releases[release_id]
        rel["draft"] = False
        rel["prerelease"] = prerelease
        rel["tag_name"] = tag
        return copy.deepcopy(rel)


def _mkfile(tmp_path: Path, name: str, data: bytes = b"payload") -> Path:
    p = tmp_path / name
    p.write_bytes(data)
    return p


# ── Single-draft attach invariants ───────────────────────────────────────────


def test_creates_single_draft_when_none_exists_and_verifies_assets(tmp_path):
    client = FakeGitHubClient(tags={"v0.10.1"})
    whl = _mkfile(tmp_path, "oara_prometheus-0.10.1-py3-none-any.whl", b"wheel-bytes")
    sdist = _mkfile(tmp_path, "oara_prometheus-0.10.1.tar.gz", b"tarball-bytes-123")

    rel = MOD.attach_assets(client, "OAraLabs/Prometheus", "v0.10.1", [whl, sdist], race_retry_delays=(0.0,))

    assert client.create_calls == 1
    assert rel["draft"] is True
    assert {a["name"]: a["size"] for a in rel["assets"]} == {
        whl.name: len(b"wheel-bytes"),
        sdist.name: len(b"tarball-bytes-123"),
    }


def test_second_workflow_reuses_existing_draft_without_creating_duplicate(tmp_path):
    """Exact reproduction of v0.10.0: release.yml creates the draft, then release-macos.yml attaches."""
    client = FakeGitHubClient(tags={"v0.10.1"})
    whl = _mkfile(tmp_path, "oara_prometheus-0.10.1-py3-none-any.whl", b"wheel")
    mac_zip = _mkfile(tmp_path, "Prometheus-0.10.1-arm64.zip", b"mac-app-zip-bytes")
    mac_alias = _mkfile(tmp_path, "Prometheus-mac-arm64.zip", b"mac-app-zip-bytes")
    mac_json = _mkfile(tmp_path, "prometheus-mac.json", b'{"version":"0.10.1"}')

    first = MOD.attach_assets(client, "OAraLabs/Prometheus", "v0.10.1", [whl], race_retry_delays=(0.0,))
    second = MOD.attach_assets(
        client, "OAraLabs/Prometheus", "v0.10.1", [mac_zip, mac_alias, mac_json], race_retry_delays=(0.0,)
    )

    assert client.create_calls == 1
    assert second["id"] == first["id"]
    assert len(client.list_releases("OAraLabs/Prometheus")) == 1
    assert {a["name"] for a in second["assets"]} == {whl.name, mac_zip.name, mac_alias.name, mac_json.name}


def test_reupload_clobbers_same_name_asset_on_existing_draft_and_keeps_others(tmp_path):
    client = FakeGitHubClient(
        tags={"v0.10.1"},
        releases=[{
            "id": 42,
            "tag_name": "v0.10.1",
            "draft": True,
            "assets": [
                {"id": 501, "name": "oara_prometheus-0.10.1-py3-none-any.whl", "size": 5},
                {"id": 502, "name": "prometheus-mac.json", "size": 10},
            ],
        }],
    )
    new_json = _mkfile(tmp_path, "prometheus-mac.json", b'{"version":"0.10.1","sha256":"abc"}')

    rel = MOD.attach_assets(client, "OAraLabs/Prometheus", "v0.10.1", [new_json], race_retry_delays=(0.0,))

    assert client.create_calls == 0
    assert client.delete_asset_calls == [502]
    assert {a["name"]: a["size"] for a in rel["assets"]} == {
        "oara_prometheus-0.10.1-py3-none-any.whl": 5,
        "prometheus-mac.json": new_json.stat().st_size,
    }


def test_refuses_when_duplicate_drafts_already_exist(tmp_path):
    client = FakeGitHubClient(
        tags={"v0.10.1"},
        releases=[
            {"id": 10, "tag_name": "v0.10.1", "draft": True, "assets": [{"id": 1, "name": "a.whl", "size": 10}]},
            {"id": 11, "tag_name": "v0.10.1", "draft": True, "assets": []},
        ],
    )
    f = _mkfile(tmp_path, "b.zip", b"zip")

    with pytest.raises(ReleaseError, match="already has 2 draft releases"):
        MOD.attach_assets(client, "OAraLabs/Prometheus", "v0.10.1", [f], race_retry_delays=(0.0,))

    assert client.create_calls == 0
    assert client.upload_calls == []


def test_refuses_when_release_is_already_published(tmp_path):
    client = FakeGitHubClient(
        tags={"v0.10.1"},
        releases=[{"id": 10, "tag_name": "v0.10.1", "draft": False, "assets": []}],
    )
    f = _mkfile(tmp_path, "b.zip", b"zip")

    with pytest.raises(ReleaseError, match="already published"):
        MOD.attach_assets(client, "OAraLabs/Prometheus", "v0.10.1", [f], race_retry_delays=(0.0,))

    assert client.create_calls == 0
    assert client.upload_calls == []


def test_concurrent_create_loser_deletes_only_its_own_empty_duplicate_and_uses_canonical(tmp_path):
    """If another workflow wins the create race (lower ID), we delete our own empty draft and upload to theirs."""
    client = FakeGitHubClient(tags={"v0.10.1"})

    def simulate_concurrent_winner(fake: FakeGitHubClient, tag: str) -> None:
        # Inject an earlier-ID draft created milliseconds before ours.
        fake._releases[99] = {"id": 99, "tag_name": tag, "draft": True, "assets": []}

    client.on_create_hook = simulate_concurrent_winner
    f = _mkfile(tmp_path, "Prometheus-mac-arm64.zip", b"mac-zip")

    rel = MOD.attach_assets(client, "OAraLabs/Prometheus", "v0.10.1", [f], race_retry_delays=(0.0,))

    assert client.delete_release_calls == [100]  # deleted ONLY our own newer empty duplicate
    assert rel["id"] == 99
    assert [r["id"] for r in client.list_releases("OAraLabs/Prometheus")] == [99]
    assert {a["name"] for a in rel["assets"]} == {f.name}


def test_concurrent_create_winner_waits_for_loser_to_clean_up_empty_duplicate(tmp_path):
    """If we hold the lowest-ID draft and the other workflow deletes its empty duplicate shortly after, we succeed."""
    client = FakeGitHubClient(tags={"v0.10.1"})
    list_count = {"n": 0}

    def inject_loser_draft(fake: FakeGitHubClient, tag: str) -> None:
        # Our create gets id=100; simulate another workflow creating id=101 right after.
        fake._releases[101] = {"id": 101, "tag_name": tag, "draft": True, "assets": []}

    def loser_deletes_on_next_poll(fake: FakeGitHubClient) -> None:
        list_count["n"] += 1
        # list #1 = initial check; list #2 = post-create check (sees 100 & 101); list #3 = retry poll (101 gone)
        if list_count["n"] == 3:
            fake._releases.pop(101, None)

    client.on_create_hook = inject_loser_draft
    client.on_list_hook = loser_deletes_on_next_poll
    f = _mkfile(tmp_path, "oara_prometheus-0.10.1.tar.gz", b"tarball")

    rel = MOD.attach_assets(client, "OAraLabs/Prometheus", "v0.10.1", [f], race_retry_delays=(0.0, 0.0))

    assert rel["id"] == 100
    assert client.delete_release_calls == []  # winner never deletes someone else's draft
    assert {a["name"] for a in rel["assets"]} == {f.name}


def test_concurrent_create_winner_refuses_if_duplicate_remains(tmp_path):
    client = FakeGitHubClient(tags={"v0.10.1"})

    def inject_persistent_duplicate(fake: FakeGitHubClient, tag: str) -> None:
        fake._releases[101] = {"id": 101, "tag_name": tag, "draft": True, "assets": []}

    client.on_create_hook = inject_persistent_duplicate
    f = _mkfile(tmp_path, "oara_prometheus-0.10.1.tar.gz", b"tarball")

    with pytest.raises(ReleaseError, match="Concurrent duplicate drafts"):
        MOD.attach_assets(client, "OAraLabs/Prometheus", "v0.10.1", [f], race_retry_delays=(0.0,))

    assert client.upload_calls == []


def test_list_lag_after_create_is_waited_out_not_treated_as_loss(tmp_path):
    """The v0.10.1 failure: the list right after our create does not show our draft yet."""
    client = FakeGitHubClient(tags={"v0.10.1"})
    lists = {"n": 0}

    def hide_new_draft_briefly(fake: FakeGitHubClient, tag: str) -> None:
        fake.hidden_from_list.add(100)

    def show_on_third_list(fake: FakeGitHubClient) -> None:
        lists["n"] += 1  # list #1 = initial check; #2 = post-create (lagging); #3 = retry (caught up)
        if lists["n"] == 3:
            fake.hidden_from_list.clear()

    client.on_create_hook = hide_new_draft_briefly
    client.on_list_hook = show_on_third_list
    f = _mkfile(tmp_path, "oara_prometheus-0.10.1.tar.gz", b"tarball")

    rel = MOD.attach_assets(client, "OAraLabs/Prometheus", "v0.10.1", [f], race_retry_delays=(0.0, 0.0))

    assert rel["id"] == 100
    assert client.create_calls == 1
    assert client.delete_release_calls == []
    assert {a["name"] for a in rel["assets"]} == {f.name}


def test_list_that_never_catches_up_uses_the_draft_fetched_by_id(tmp_path, capsys):
    client = FakeGitHubClient(tags={"v0.10.1"})
    client.on_create_hook = lambda fake, tag: fake.hidden_from_list.add(100)
    f = _mkfile(tmp_path, "oara_prometheus-0.10.1.tar.gz", b"tarball")

    draft = MOD.ensure_single_draft(client, "OAraLabs/Prometheus", "v0.10.1", "t", "n", race_retry_delays=(0.0,))

    assert draft["id"] == 100
    assert client.create_calls == 1
    assert client.delete_release_calls == []
    assert "lags behind our create" in capsys.readouterr().err
    assert f.exists()


def test_draft_missing_from_list_and_by_id_is_reported_gone(tmp_path):
    client = FakeGitHubClient(tags={"v0.10.1"})

    def vanish(fake: FakeGitHubClient, tag: str) -> None:
        fake.hidden_from_list.add(100)
        fake.get_release_missing.add(100)

    client.on_create_hook = vanish
    f = _mkfile(tmp_path, "oara_prometheus-0.10.1.tar.gz", b"tarball")

    with pytest.raises(ReleaseError, match=r"disappeared after creation.*fetching it by id fails"):
        MOD.attach_assets(client, "OAraLabs/Prometheus", "v0.10.1", [f], race_retry_delays=(0.0, 0.0))

    assert client.upload_calls == []
    assert client.delete_release_calls == []


def test_refuses_missing_tag_or_empty_or_missing_assets(tmp_path):
    client = FakeGitHubClient(tags=set())
    f = _mkfile(tmp_path, "a.whl", b"whl")
    with pytest.raises(ReleaseError, match="does not exist"):
        MOD.attach_assets(client, "OAraLabs/Prometheus", "v0.10.1", [f])

    client_ok = FakeGitHubClient(tags={"v0.10.1"})
    with pytest.raises(ReleaseError, match="no asset files"):
        MOD.attach_assets(client_ok, "OAraLabs/Prometheus", "v0.10.1", [])

    empty = _mkfile(tmp_path, "empty.whl", b"")
    with pytest.raises(ReleaseError, match="empty \\(0-byte\\)"):
        MOD.attach_assets(client_ok, "OAraLabs/Prometheus", "v0.10.1", [empty])

    with pytest.raises(ReleaseError, match="does not exist"):
        MOD.attach_assets(client_ok, "OAraLabs/Prometheus", "v0.10.1", [tmp_path / "nope.whl"])


def test_fails_post_upload_verification_on_missing_or_mismatched_size(tmp_path):
    f = _mkfile(tmp_path, "a.whl", b"123456")

    client_missing = FakeGitHubClient(tags={"v0.10.1"})
    client_missing.drop_uploaded_asset.add(f.name)
    with pytest.raises(ReleaseError, match="missing from draft"):
        MOD.attach_assets(client_missing, "OAraLabs/Prometheus", "v0.10.1", [f])

    client_bad_size = FakeGitHubClient(tags={"v0.10.1"})
    client_bad_size.corrupt_uploaded_size[f.name] = 3
    with pytest.raises(ReleaseError, match="size mismatch"):
        MOD.attach_assets(client_bad_size, "OAraLabs/Prometheus", "v0.10.1", [f])


# ── Safe publish guard (never publish an empty or incomplete release) ────────


def test_publish_refuses_empty_draft():
    client = FakeGitHubClient(
        releases=[{"id": 77, "tag_name": "v0.10.1", "draft": True, "assets": []}],
    )
    with pytest.raises(ReleaseError, match="0 assets"):
        MOD.publish_verified_draft(client, "OAraLabs/Prometheus", "v0.10.1")
    assert client.publish_calls == []


def test_publish_refuses_zero_byte_asset():
    client = FakeGitHubClient(
        releases=[{
            "id": 77,
            "tag_name": "v0.10.1",
            "draft": True,
            "assets": [{"id": 1, "name": "Prometheus-mac-arm64.zip", "size": 0}],
        }],
    )
    with pytest.raises(ReleaseError, match="zero-byte assets"):
        MOD.publish_verified_draft(client, "OAraLabs/Prometheus", "v0.10.1")
    assert client.publish_calls == []


def test_publish_refuses_duplicate_drafts_even_if_one_has_assets():
    client = FakeGitHubClient(
        releases=[
            {"id": 77, "tag_name": "v0.10.1", "draft": True, "assets": []},
            {"id": 78, "tag_name": "v0.10.1", "draft": True, "assets": [{"id": 1, "name": "a.whl", "size": 10}]},
        ],
    )
    with pytest.raises(ReleaseError, match="has 2 releases"):
        MOD.publish_verified_draft(client, "OAraLabs/Prometheus", "v0.10.1")
    assert client.publish_calls == []


def test_publish_refuses_missing_required_asset_pattern():
    client = FakeGitHubClient(
        releases=[{
            "id": 77,
            "tag_name": "v0.10.1",
            "draft": True,
            "assets": [{"id": 1, "name": "oara_prometheus-0.10.1-py3-none-any.whl", "size": 1234}],
        }],
    )
    with pytest.raises(ReleaseError, match="Prometheus-mac-arm64.zip"):
        MOD.publish_verified_draft(
            client,
            "OAraLabs/Prometheus",
            "v0.10.1",
            require_patterns=["*.whl", "Prometheus-mac-arm64.zip"],
        )
    assert client.publish_calls == []


def test_publish_succeeds_when_single_draft_has_all_verified_non_empty_assets():
    client = FakeGitHubClient(
        releases=[{
            "id": 77,
            "tag_name": "v0.10.1",
            "draft": True,
            "assets": [
                {"id": 1, "name": "oara_prometheus-0.10.1-py3-none-any.whl", "size": 1234},
                {"id": 2, "name": "oara_prometheus-0.10.1.tar.gz", "size": 2345},
                {"id": 3, "name": "Prometheus-0.10.1-arm64.zip", "size": 50_000_000},
                {"id": 4, "name": "Prometheus-mac-arm64.zip", "size": 50_000_000},
                {"id": 5, "name": "prometheus-mac.json", "size": 312},
            ],
        }],
    )
    res = MOD.publish_verified_draft(
        client,
        "OAraLabs/Prometheus",
        "v0.10.1",
        require_patterns=["*.whl", "*.tar.gz", "Prometheus-mac-arm64.zip", "prometheus-mac.json"],
    )
    assert res["draft"] is False
    assert client.publish_calls == [(77, "v0.10.1", False)]


def test_publish_refuses_missing_tag_starter_assets_missing_draft_and_already_published():
    client_no_tag = FakeGitHubClient(
        tags=set(),
        releases=[{"id": 77, "tag_name": "v0.10.1", "draft": True, "assets": [{"id": 1, "name": "a.whl", "size": 10}]}],
    )
    with pytest.raises(ReleaseError, match="git tag v0.10.1 does not exist"):
        MOD.publish_verified_draft(client_no_tag, "OAraLabs/Prometheus", "v0.10.1")

    client_starter = FakeGitHubClient(
        releases=[{
            "id": 77,
            "tag_name": "v0.10.1",
            "draft": True,
            "assets": [{"id": 1, "name": "a.whl", "size": 10, "state": "starter"}],
        }],
    )
    with pytest.raises(ReleaseError, match="incomplete assets"):
        MOD.publish_verified_draft(client_starter, "OAraLabs/Prometheus", "v0.10.1")

    client_none = FakeGitHubClient(releases=[])
    with pytest.raises(ReleaseError, match="No draft release found"):
        MOD.publish_verified_draft(client_none, "OAraLabs/Prometheus", "v0.10.1")

    client_pub = FakeGitHubClient(
        releases=[{"id": 77, "tag_name": "v0.10.1", "draft": False, "assets": [{"id": 1, "name": "a.whl", "size": 10}]}],
    )
    with pytest.raises(ReleaseError, match="already published"):
        MOD.publish_verified_draft(client_pub, "OAraLabs/Prometheus", "v0.10.1")


def test_cli_rejects_incompatible_flag_combinations():
    with pytest.raises(SystemExit) as exc1:
        MOD.main(["--repo", "OAraLabs/Prometheus", "--tag", "v0.10.1", "--publish", "dist/a.whl"])
    assert exc1.value.code == 2

    with pytest.raises(SystemExit) as exc2:
        MOD.main(["--repo", "OAraLabs/Prometheus", "--tag", "v0.10.1", "--require-asset", "*.whl", "dist/a.whl"])
    assert exc2.value.code == 2


def test_gh_cli_client_pagination_tag_exists_and_publish_args():
    client = MOD.GhCliReleaseClient(token="ghs_test")

    # --paginate --slurp returns a list of page arrays (including empty repo [[]])
    with patch.object(
        subprocess,
        "run",
        return_value=subprocess.CompletedProcess(["gh"], 0, stdout=json.dumps([[{"id": 1}], [{"id": 2}]]), stderr=""),
    ) as mock_run:
        rels = client.list_releases("OAraLabs/Prometheus")
        assert [r["id"] for r in rels] == [1, 2]
        assert "--slurp" in mock_run.call_args.args[0]

    # tag_exists handles exact dict, prefix-matched list, and 404
    with patch.object(
        subprocess,
        "run",
        return_value=subprocess.CompletedProcess(
            ["gh"], 0, stdout=json.dumps([{"ref": "refs/tags/v0.10.0"}, {"ref": "refs/tags/v0.10.0-rc1"}]), stderr=""
        ),
    ):
        assert client.tag_exists("OAraLabs/Prometheus", "v0.10.0") is True
        assert client.tag_exists("OAraLabs/Prometheus", "v0.10.1") is False

    with patch.object(
        subprocess,
        "run",
        return_value=subprocess.CompletedProcess(["gh"], 1, stdout="", stderr="gh: Not Found (HTTP 404)"),
    ):
        assert client.tag_exists("OAraLabs/Prometheus", "v0.10.99") is False

    # publish_release uses string -f make_latest=true when not prerelease
    with patch.object(
        subprocess,
        "run",
        return_value=subprocess.CompletedProcess(["gh"], 0, stdout=json.dumps({"id": 77, "draft": False}), stderr=""),
    ) as mock_pub:
        client.publish_release("OAraLabs/Prometheus", 77, "v0.10.1", prerelease=False)
        cmd = mock_pub.call_args.args[0]
        assert "make_latest=true" in cmd and "-f" in cmd


def test_no_redirect_handler_blocks_redirect():
    handler = MOD._NoRedirectHandler()
    req = urllib.request.Request("https://uploads.github.com/repos/OAraLabs/Prometheus/releases/1/assets?name=a.whl")
    with pytest.raises(urllib.error.HTTPError) as exc:
        handler.redirect_request(req, None, 302, "Found", {}, "https://evil.example/steal")
    assert exc.value.code == 302


# ── Static workflow guards (both release.yml and release-macos.yml) ──────────


@pytest.mark.parametrize("wf_path", [RELEASE_WF, RELEASE_MACOS_WF])
def test_release_workflows_use_single_draft_helper_and_never_gh_release_create(wf_path: Path):
    wf = yaml.safe_load(wf_path.read_text(encoding="utf-8"))
    steps = [s for job in wf["jobs"].values() for s in job["steps"]]

    for step in steps:
        run = step.get("run", "")
        assert "gh release create" not in run, f"{wf_path.name}/{step.get('name')} still uses gh release create"
        assert "gh release upload" not in run, f"{wf_path.name}/{step.get('name')} still uses gh release upload"

    attach_steps = [s for s in steps if "packaging/attach_draft_release.py" in s.get("run", "")]
    assert len(attach_steps) == 1, f"{wf_path.name} must have exactly one attach_draft_release.py step"
    attach = attach_steps[0]
    assert "refs/tags/v" in str(attach.get("if", ""))
    assert "--publish" not in attach["run"], f"{wf_path.name} must only attach to a draft, never auto-publish"
    assert "GH_TOKEN" in (attach.get("env") or {})

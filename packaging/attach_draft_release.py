#!/usr/bin/env python3
"""Attach build artifacts to a single draft GitHub Release for a tag, or publish it safely.

Why this exists (v0.10.0 post-mortem):
  Both ``release.yml`` (sdist/wheel) and ``release-macos.yml`` (notarized macOS .app)
  run on ``v*`` tag pushes. Previously both ran ``gh release create "$TAG" --draft || true``,
  assuming GitHub rejects a duplicate draft the way it rejects a duplicate published
  release. It does NOT: GitHub happily creates a second draft with the same ``tag_name``,
  leaving one draft empty while assets land on the other — and publishing the empty one
  ships a release with zero downloadable files.

Invariants enforced here:
  1. Reuse the existing draft when exactly one draft exists for ``tag`` (never create a
     second). Refuse immediately if a published release or >1 drafts already exist.
  2. Verify the git tag exists on the remote before creating a draft (equivalent to
     ``gh release create --verify-tag``).
  3. If a concurrent workflow creates a draft in the brief window between list and create,
     keep the oldest (lowest-ID) draft and delete only our own newly-created empty duplicate.
  4. Upload assets directly to the canonical ``release_id`` (replacing same-name assets
     first), never via ambiguous tag-name lookup.
  5. Read the release back after upload and assert that every uploaded file is present on
     that exact draft with matching non-zero byte size, and still only 1 release exists for
     ``tag``.
  6. In ``--publish`` mode, refuse to publish any draft that has zero assets, zero-byte
     assets, missing required asset names/globs, or duplicate drafts for ``tag``.
"""

from __future__ import annotations

import argparse
import fnmatch
import http.client
import json
import os
import re
import subprocess
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

_REPO_RE = re.compile(r"^[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+$")
_DEFAULT_RACE_RETRY_DELAYS: tuple[float, ...] = (1.0, 2.0, 3.0, 4.0)


class _NoRedirectHandler(urllib.request.HTTPRedirectHandler):
    """Never follow redirects on asset uploads so Authorization headers cannot leak."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        raise urllib.error.HTTPError(req.full_url, code, f"Unexpected redirect to {newurl}", headers, fp)


_NO_REDIRECT_OPENER = urllib.request.build_opener(_NoRedirectHandler)


class ReleaseError(RuntimeError):
    """Raised when a release invariant fails."""


class GitHubReleaseClient(Protocol):
    def tag_exists(self, repo: str, tag: str) -> bool: ...
    def list_releases(self, repo: str) -> list[dict[str, Any]]: ...
    def get_release(self, repo: str, release_id: int) -> dict[str, Any]: ...
    def create_draft(self, repo: str, tag: str, title: str, notes: str) -> dict[str, Any]: ...
    def delete_release(self, repo: str, release_id: int) -> None: ...
    def delete_asset(self, repo: str, asset_id: int) -> None: ...
    def upload_asset(self, repo: str, release_id: int, file_path: Path) -> dict[str, Any]: ...
    def publish_release(self, repo: str, release_id: int, tag: str, *, prerelease: bool) -> dict[str, Any]: ...


@dataclass
class GhCliReleaseClient:
    """GitHub client backed by ``gh api`` + ``GH_TOKEN`` for binary asset uploads."""

    token: str

    def _gh_json(self, args: list[str], *, allow_404: bool = False) -> Any:
        env = {**os.environ, "GH_TOKEN": self.token}
        try:
            proc = subprocess.run(["gh", *args], capture_output=True, text=True, env=env, timeout=120)
        except FileNotFoundError as exc:
            raise ReleaseError("gh CLI is not installed or not on PATH") from exc
        except subprocess.TimeoutExpired as exc:
            raise ReleaseError(f"gh {' '.join(args)} timed out after 120s") from exc
        if proc.returncode != 0:
            err = (proc.stderr or proc.stdout).strip()
            if allow_404 and ("404" in err or "Not Found" in err):
                return None
            raise ReleaseError(f"gh {' '.join(args)} failed: {err}")
        out = proc.stdout.strip()
        return json.loads(out) if out else None

    def tag_exists(self, repo: str, tag: str) -> bool:
        encoded = urllib.parse.quote(tag, safe="")
        res = self._gh_json(["api", f"repos/{repo}/git/ref/tags/{encoded}"], allow_404=True)
        want = f"refs/tags/{tag}"
        if isinstance(res, dict):
            return res.get("ref") == want
        if isinstance(res, list):
            return any(isinstance(item, dict) and item.get("ref") == want for item in res)
        return False

    def list_releases(self, repo: str) -> list[dict[str, Any]]:
        # --slurp collects every page into a list of arrays so pagination always yields valid JSON.
        pages = self._gh_json(["api", f"repos/{repo}/releases?per_page=100", "--paginate", "--slurp"])
        if not isinstance(pages, list):
            return []
        releases: list[dict[str, Any]] = []
        for page in pages:
            if isinstance(page, list):
                releases.extend(page)
            elif isinstance(page, dict):
                releases.append(page)
        return releases

    def get_release(self, repo: str, release_id: int) -> dict[str, Any]:
        res = self._gh_json(["api", f"repos/{repo}/releases/{release_id}"])
        if not isinstance(res, dict):
            raise ReleaseError(f"Unexpected response for release {release_id}")
        return res

    def create_draft(self, repo: str, tag: str, title: str, notes: str) -> dict[str, Any]:
        res = self._gh_json([
            "api",
            "-X",
            "POST",
            f"repos/{repo}/releases",
            "-f",
            f"tag_name={tag}",
            "-f",
            f"name={title}",
            "-f",
            f"body={notes}",
            "-F",
            "draft=true",
            "-F",
            "prerelease=false",
        ])
        if not isinstance(res, dict) or not res.get("id"):
            raise ReleaseError(f"Failed to create draft release for {tag}")
        return res

    def delete_release(self, repo: str, release_id: int) -> None:
        self._gh_json(["api", "-X", "DELETE", f"repos/{repo}/releases/{release_id}"])

    def delete_asset(self, repo: str, asset_id: int) -> None:
        self._gh_json(["api", "-X", "DELETE", f"repos/{repo}/releases/assets/{asset_id}"])

    def upload_asset(self, repo: str, release_id: int, file_path: Path) -> dict[str, Any]:
        name = urllib.parse.quote(file_path.name, safe="")
        url = f"https://uploads.github.com/repos/{repo}/releases/{release_id}/assets?name={name}"
        data = file_path.read_bytes()
        req = urllib.request.Request(
            url,
            data=data,
            method="POST",
            headers={
                "Authorization": f"Bearer {self.token}",
                "Accept": "application/vnd.github+json",
                "Content-Type": "application/octet-stream",
                "Content-Length": str(len(data)),
                "X-GitHub-Api-Version": "2022-11-28",
            },
        )
        try:
            with _NO_REDIRECT_OPENER.open(req, timeout=300) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace")[:400]
            raise ReleaseError(f"Upload failed for {file_path.name} (HTTP {exc.code}): {detail}") from exc
        except (urllib.error.URLError, TimeoutError, http.client.HTTPException, OSError) as exc:
            raise ReleaseError(f"Upload failed for {file_path.name}: {exc}") from exc

    def publish_release(self, repo: str, release_id: int, tag: str, *, prerelease: bool) -> dict[str, Any]:
        args = [
            "api",
            "-X",
            "PATCH",
            f"repos/{repo}/releases/{release_id}",
            "-f",
            f"tag_name={tag}",
            "-F",
            "draft=false",
            "-F",
            f"prerelease={'true' if prerelease else 'false'}",
        ]
        if not prerelease:
            args.extend(["-f", "make_latest=true"])
        res = self._gh_json(args)
        if not isinstance(res, dict):
            raise ReleaseError(f"Unexpected publish response for release {release_id}")
        return res


def _validate_repo_and_tag(repo: str, tag: str) -> None:
    if not _REPO_RE.fullmatch(repo) or ".." in repo:
        raise ReleaseError(f"Invalid repository identifier: {repo!r}")
    if not tag or any(c.isspace() for c in tag) or ".." in tag:
        raise ReleaseError(f"Invalid tag name: {tag!r}")


def _releases_for_tag(releases: list[dict[str, Any]], tag: str) -> list[dict[str, Any]]:
    return sorted((r for r in releases if r.get("tag_name") == tag), key=lambda r: int(r["id"]))


def _describe_releases(releases: list[dict[str, Any]]) -> str:
    return ", ".join(
        f"id={r.get('id')} draft={r.get('draft')} assets={len(r.get('assets') or [])}"
        for r in releases
    )


def _fetch_own_release(client: GitHubReleaseClient, repo: str, tag: str, release_id: int) -> dict[str, Any] | None:
    """Fetch the release we just created by id; ``None`` if GitHub cannot return it for ``tag``."""
    try:
        rel = client.get_release(repo, release_id)
    except ReleaseError:
        return None
    if int(rel.get("id") or -1) != release_id or rel.get("tag_name") != tag:
        return None
    return rel


def _list_after_create(
    client: GitHubReleaseClient,
    repo: str,
    tag: str,
    created_id: int,
    delays: tuple[float, ...],
) -> list[dict[str, Any]]:
    """List the releases for ``tag`` after our create, tolerating GitHub's list lag.

    The create response is the proof that our draft exists. GitHub's list endpoint can lag a few
    seconds behind a create, so a list without our id is lag, not loss: re-list after short waits,
    and re-fetch the draft by id each time. Only a draft that neither the list nor a fetch by id
    returns is treated as gone.
    """
    ours: dict[str, Any] | None = None
    after = _releases_for_tag(client.list_releases(repo), tag)
    for delay in (*delays, None):
        if any(int(r["id"]) == created_id for r in after):
            return after
        fetched = _fetch_own_release(client, repo, tag, created_id)
        if fetched is not None:
            ours = fetched
        if delay is None:
            break
        if delay > 0:
            time.sleep(delay)
        after = _releases_for_tag(client.list_releases(repo), tag)
    if ours is None:
        raise ReleaseError(
            f"Draft for {tag} (id={created_id}) disappeared after creation on {repo}: "
            "the release list does not show it and fetching it by id fails."
        )
    print(
        f"::notice::The release list for {tag} still lags behind our create; using draft id={created_id} "
        "as fetched by id.",
        file=sys.stderr,
    )
    return sorted([*after, ours], key=lambda r: int(r["id"]))


def ensure_single_draft(
    client: GitHubReleaseClient,
    repo: str,
    tag: str,
    title: str,
    notes: str,
    *,
    race_retry_delays: tuple[float, ...] = _DEFAULT_RACE_RETRY_DELAYS,
) -> dict[str, Any]:
    """Return the single draft release for ``tag``, creating it only if none exists.

    Refuses if a published release or duplicate drafts already exist. Resolves a
    concurrent-create race by keeping the oldest (lowest-ID) draft and deleting only
    our own empty duplicate.
    """
    _validate_repo_and_tag(repo, tag)
    existing = _releases_for_tag(client.list_releases(repo), tag)

    published = [r for r in existing if not r.get("draft")]
    if published:
        raise ReleaseError(
            f"{tag} is already published on {repo} ({_describe_releases(published)}); "
            "refusing to modify a published release. Tag a new version."
        )

    if len(existing) > 1:
        raise ReleaseError(
            f"{repo} already has {len(existing)} draft releases for {tag} "
            f"({_describe_releases(existing)}); delete the duplicate draft(s) and re-run."
        )

    if len(existing) == 1:
        return existing[0]

    if not client.tag_exists(repo, tag):
        raise ReleaseError(f"Tag {tag} does not exist on {repo}; refusing to create a draft for a missing tag.")

    created = client.create_draft(repo, tag, title, notes)
    created_id = int(created["id"])

    # Re-check to catch a concurrent workflow (release.yml vs release-macos.yml) creating at the same instant.
    after = _list_after_create(client, repo, tag, created_id, race_retry_delays)
    if any(not r.get("draft") for r in after):
        ours = next((r for r in after if int(r["id"]) == created_id), None)
        if ours is not None and ours.get("draft") and not (ours.get("assets") or []):
            client.delete_release(repo, created_id)
        raise ReleaseError(f"{tag} was published concurrently on {repo}; aborting.")

    if len(after) > 1:
        canonical = after[0]  # lowest ID = oldest draft wins deterministically
        canonical_id = int(canonical["id"])
        if created_id != canonical_id:
            ours = next((r for r in after if int(r["id"]) == created_id), None)
            if ours is not None and ours.get("draft") and not (ours.get("assets") or []):
                client.delete_release(repo, created_id)
                after = _releases_for_tag(client.list_releases(repo), tag)
        else:
            # We hold the lowest-ID draft; give the concurrent workflow a brief window to delete its empty duplicate.
            for delay in race_retry_delays:
                others = [r for r in after if int(r["id"]) != created_id]
                if not all(r.get("draft") and not (r.get("assets") or []) for r in others):
                    break
                if delay > 0:
                    time.sleep(delay)
                after = _releases_for_tag(client.list_releases(repo), tag)
                if len(after) == 1:
                    break
        if len(after) != 1:
            raise ReleaseError(
                f"Concurrent duplicate drafts detected for {tag} on {repo} "
                f"({_describe_releases(after)}); delete the duplicate draft(s) and re-run."
            )
        return after[0]

    if len(after) != 1:
        raise ReleaseError(f"Draft for {tag} disappeared after creation on {repo}.")
    return after[0]


def attach_assets(
    client: GitHubReleaseClient,
    repo: str,
    tag: str,
    files: list[Path],
    *,
    title: str | None = None,
    notes: str | None = None,
    race_retry_delays: tuple[float, ...] = _DEFAULT_RACE_RETRY_DELAYS,
) -> dict[str, Any]:
    """Attach ``files`` to the unique draft release for ``tag`` and verify every asset landed."""
    _validate_repo_and_tag(repo, tag)
    if not files:
        raise ReleaseError("Refusing to attach: no asset files were specified.")

    seen_names: set[str] = set()
    expected_sizes: dict[str, int] = {}
    for fp in files:
        if not fp.is_file():
            raise ReleaseError(f"Asset file does not exist: {fp}")
        size = fp.stat().st_size
        if size <= 0:
            raise ReleaseError(f"Refusing to upload empty (0-byte) asset: {fp}")
        if fp.name in seen_names:
            raise ReleaseError(f"Duplicate asset filename in upload list: {fp.name}")
        seen_names.add(fp.name)
        expected_sizes[fp.name] = size

    draft = ensure_single_draft(
        client,
        repo,
        tag,
        title=title or f"Prometheus {tag}",
        notes=notes or f"Draft release for {tag} — publish manually after review.",
        race_retry_delays=race_retry_delays,
    )
    release_id = int(draft["id"])

    # Replace any existing same-name asset on this exact release ID (--clobber semantics).
    current = client.get_release(repo, release_id)
    if not current.get("draft"):
        raise ReleaseError(f"Release {release_id} for {tag} is no longer a draft; refusing to upload.")
    existing_by_name = {
        str(a.get("name")): int(a["id"])
        for a in (current.get("assets") or [])
        if a.get("name") and a.get("id") is not None
    }
    for fp in files:
        old_id = existing_by_name.get(fp.name)
        if old_id is not None:
            client.delete_asset(repo, old_id)
        uploaded = client.upload_asset(repo, release_id, fp)
        uploaded_name = uploaded.get("name") if isinstance(uploaded, dict) else None
        if uploaded_name is not None and uploaded_name != fp.name:
            raise ReleaseError(
                f"GitHub normalized asset filename {fp.name!r} to {uploaded_name!r} on draft {release_id}."
            )

    # Read back and verify every uploaded asset is present with exact non-zero size, and still 1 release.
    final_matches = _releases_for_tag(client.list_releases(repo), tag)
    if len(final_matches) > 1 and any(int(r["id"]) == release_id for r in final_matches):
        for delay in race_retry_delays:
            others = [r for r in final_matches if int(r["id"]) != release_id]
            if not all(r.get("draft") and not (r.get("assets") or []) for r in others):
                break
            if delay > 0:
                time.sleep(delay)
            final_matches = _releases_for_tag(client.list_releases(repo), tag)
            if len(final_matches) == 1:
                break
    if len(final_matches) != 1 or int(final_matches[0]["id"]) != release_id:
        raise ReleaseError(
            f"Expected exactly 1 draft release (id={release_id}) for {tag} after upload, "
            f"found {_describe_releases(final_matches)}"
        )

    verified = client.get_release(repo, release_id)
    if not verified.get("draft"):
        raise ReleaseError(f"Release {release_id} for {tag} was published mid-upload.")

    verified_assets = verified.get("assets") or []
    incomplete_assets = [
        str(a.get("name"))
        for a in verified_assets
        if a.get("state") not in (None, "uploaded")
    ]
    if incomplete_assets:
        raise ReleaseError(
            f"Verification failed: incomplete asset(s) on draft {release_id} ({tag}): {', '.join(incomplete_assets)}"
        )

    remote_assets = {
        str(a.get("name")): int(a.get("size") or 0)
        for a in verified_assets
        if a.get("name")
    }
    for name, want_size in expected_sizes.items():
        got_size = remote_assets.get(name)
        if got_size is None:
            raise ReleaseError(f"Verification failed: {name} is missing from draft {release_id} ({tag}).")
        if got_size != want_size:
            raise ReleaseError(
                f"Verification failed: {name} size mismatch on draft {release_id} "
                f"(uploaded {want_size} bytes, GitHub reports {got_size})."
            )
    return verified


def publish_verified_draft(
    client: GitHubReleaseClient,
    repo: str,
    tag: str,
    *,
    require_patterns: list[str] | None = None,
    prerelease: bool = False,
) -> dict[str, Any]:
    """Publish the unique draft for ``tag`` ONLY if it holds non-empty verified assets."""
    _validate_repo_and_tag(repo, tag)
    if not client.tag_exists(repo, tag):
        raise ReleaseError(f"Refusing to publish {tag}: git tag {tag} does not exist on {repo}.")

    matches = _releases_for_tag(client.list_releases(repo), tag)
    if len(matches) == 0:
        raise ReleaseError(f"No draft release found for {tag} on {repo}.")
    if len(matches) > 1:
        raise ReleaseError(
            f"Refusing to publish {tag}: {repo} has {len(matches)} releases for {tag} "
            f"({_describe_releases(matches)}). Delete duplicate drafts first."
        )

    target = matches[0]
    if not target.get("draft"):
        raise ReleaseError(f"Release {target.get('id')} for {tag} is already published.")

    release_id = int(target["id"])
    fresh = client.get_release(repo, release_id)
    if not fresh.get("draft"):
        raise ReleaseError(f"Release {release_id} for {tag} is already published.")
    assets = fresh.get("assets") or []
    if not assets:
        raise ReleaseError(f"Refusing to publish {tag} (draft id={release_id}): release has 0 assets.")

    incomplete_assets = [str(a.get("name")) for a in assets if a.get("state") not in (None, "uploaded")]
    if incomplete_assets:
        raise ReleaseError(
            f"Refusing to publish {tag} (draft id={release_id}): incomplete assets found: {', '.join(incomplete_assets)}"
        )

    empty_assets = [str(a.get("name")) for a in assets if int(a.get("size") or 0) <= 0]
    if empty_assets:
        raise ReleaseError(
            f"Refusing to publish {tag} (draft id={release_id}): zero-byte assets found: {', '.join(empty_assets)}"
        )

    asset_names = [str(a.get("name") or "") for a in assets]
    for pat in require_patterns or []:
        if not any(fnmatch.fnmatch(name, pat) for name in asset_names):
            raise ReleaseError(
                f"Refusing to publish {tag} (draft id={release_id}): no asset matches required pattern '{pat}' "
                f"(present: {', '.join(sorted(asset_names))})."
            )

    return client.publish_release(repo, release_id, tag, prerelease=prerelease)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Safely attach assets to or publish a single draft GitHub Release.")
    parser.add_argument("--repo", required=True, help="owner/repo (e.g. OAraLabs/Prometheus)")
    parser.add_argument("--tag", required=True, help="Release tag name (e.g. v0.10.0)")
    parser.add_argument("--title", default=None, help="Draft title if creating a new draft")
    parser.add_argument("--notes", default=None, help="Draft body if creating a new draft")
    parser.add_argument(
        "--publish",
        action="store_true",
        help="Publish the unique draft for --tag only after verifying it has non-empty assets",
    )
    parser.add_argument(
        "--require-asset",
        action="append",
        default=[],
        help="Glob pattern required among draft assets before --publish succeeds (repeatable)",
    )
    parser.add_argument("--prerelease", action="store_true", help="Mark published release as prerelease")
    parser.add_argument("files", nargs="*", help="Local files to upload when attaching to a draft")
    args = parser.parse_args(argv)

    if args.publish and args.files:
        parser.error("positional asset files cannot be combined with --publish")
    if not args.publish and (args.require_asset or args.prerelease):
        parser.error("--require-asset and --prerelease are only valid with --publish")

    token = os.environ.get("GH_TOKEN") or os.environ.get("GITHUB_TOKEN") or ""
    if not token:
        print("::error::GH_TOKEN (or GITHUB_TOKEN) must be set", file=sys.stderr)
        return 1

    client = GhCliReleaseClient(token=token)
    try:
        if args.publish:
            res = publish_verified_draft(
                client,
                args.repo,
                args.tag,
                require_patterns=args.require_asset,
                prerelease=args.prerelease,
            )
            print(
                f"Published {args.tag} (id={res.get('id')}, assets={len(res.get('assets') or [])}, "
                f"url={res.get('html_url')})"
            )
        else:
            files = [Path(p) for p in args.files]
            res = attach_assets(
                client,
                args.repo,
                args.tag,
                files,
                title=args.title,
                notes=args.notes,
            )
            names = sorted(str(a.get("name")) for a in (res.get("assets") or []))
            print(
                f"Attached {len(files)} file(s) to draft {args.tag} (id={res.get('id')}, "
                f"total assets={len(names)}: {', '.join(names)})"
            )
    except ReleaseError as exc:
        print(f"::error::{exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

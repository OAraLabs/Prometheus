"""Static and contract checks for Arch Linux / Omarchy packaging recipes."""

from __future__ import annotations

import importlib.util
import subprocess
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
ARCH_DIR = REPO_ROOT / "packaging" / "arch"
PKGBUILD = ARCH_DIR / "PKGBUILD"
INSTALL_HOOK = ARCH_DIR / "oara-prometheus.install"
RENDER_SCRIPT = ARCH_DIR / "render-pkgbuild.py"


def _load_render_module():
    spec = importlib.util.spec_from_file_location("render_pkgbuild", RENDER_SCRIPT)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_pkgbuild_and_install_hook_have_valid_bash_syntax():
    for path in (PKGBUILD, INSTALL_HOOK):
        proc = subprocess.run(
            ["bash", "-n", str(path)],
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 0, f"bash -n failed for {path}: {proc.stderr}"


def test_pkgbuild_version_matches_pyproject():
    mod = _load_render_module()
    version = mod.read_project_version(REPO_ROOT / "pyproject.toml")
    text = PKGBUILD.read_text(encoding="utf-8")
    assert f"pkgver={version}\n" in text


def test_pkgbuild_invariants_for_arch_and_omarchy():
    text = PKGBUILD.read_text(encoding="utf-8")
    assert "pkgname=oara-prometheus" in text
    assert "license=('MIT')" in text
    # Must install /usr/bin/oara and NEVER /usr/bin/prometheus (CNCF conflict on Arch)
    assert '$pkgdir/usr/bin/oara' in text
    assert '$pkgdir/usr/bin/prometheus' not in text
    # Must ship the systemd user unit
    assert '$pkgdir/usr/lib/systemd/user/prometheus.service' in text
    # Must strip $pkgdir from generated venv shebangs
    assert 'sed -i "1s|^#!$pkgdir|#!|"' in text


def test_render_pkgbuild_updates_version_and_sha256():
    mod = _load_render_module()
    sample = "pkgname=oara-prometheus\npkgver=0.9.1\nsha256sums=('SKIP')\n"
    sha = "a" * 64
    out = mod.update_pkgbuild_text(sample, "0.9.99", sha256=sha)
    assert "pkgver=0.9.99\n" in out
    assert f"sha256sums=('{sha}')\n" in out

    with pytest.raises(ValueError, match="invalid sha256"):
        mod.update_pkgbuild_text(sample, "0.9.99", sha256="not-a-hash")

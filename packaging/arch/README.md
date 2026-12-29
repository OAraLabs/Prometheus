# Arch Linux & Omarchy Packaging

`packaging/arch/` contains the Arch Linux / AUR recipe for `oara-prometheus`.

## Design notes

- **Isolated virtualenv (`/opt/oara-prometheus/venv`):** prevents dependency collisions with Arch system Python packages and keeps Prometheus's security-floored versions intact.
- **Zero conflict with CNCF `prometheus`:** installs `/usr/bin/oara` (never `/usr/bin/prometheus`) and a user-level systemd unit at `/usr/lib/systemd/user/prometheus.service`.

## Local build & install on Arch / Omarchy

```bash
cd packaging/arch
makepkg -si
oara setup --fast
systemctl --user daemon-reload
systemctl --user enable --now prometheus
```

## Lazy install via `mise` (Omarchy default-agent pattern)

Omarchy lazy-installs developer agents on demand with `mise`. Prometheus works with `mise`'s `pipx` backend directly from PyPI:

```bash
mise use -g pipx:oara-prometheus
oara setup --fast
oara install-service
```

## Optional Omarchy Web App

To open Prometheus's built-in web dashboard in a frameless tiling window with zero extra Electron runtime:

```bash
omarchy-webapp-install "Prometheus" "http://127.0.0.1:8005"
```

## Publishing a tagged release to AUR

1. Sync `pkgver` and the GitHub tag tarball checksum:
   ```bash
   python packaging/arch/render-pkgbuild.py --sha256 <tarball_sha256>
   ```
2. On an Arch machine (or `archlinux` container), regenerate `.SRCINFO` and push to AUR:
   ```bash
   makepkg --printsrcinfo > .SRCINFO
   git add PKGBUILD oara-prometheus.install .SRCINFO
   git commit -m "oara-prometheus <version>"
   git push
   ```

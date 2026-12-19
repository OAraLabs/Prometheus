---
name: omarchy
description: Safely inspect, configure, and troubleshoot an Omarchy Linux (Arch + Hyprland) desktop without breaking omarchy updates. Covers user-space overrides in ~/.config/, btrfs snapshot hygiene, omarchy-theme-set and colors.toml theming, pacman/yay packages, omarchy-webapp-install, and local AI inference services.
version: 1.0.0
author: Prometheus
license: MIT
---
<!-- Provenance: Prometheus | skills/omarchy.md | MIT -->

# Omarchy Linux System Customization

Use this skill whenever the user asks to configure, theme, troubleshoot, or install software on an **Omarchy Linux** machine (Arch Linux + Hyprland + Waybar + Walker + Ghostty/Alacritty + Quickshell).

## Detection

Confirm Omarchy is present before applying Omarchy-specific commands:
```bash
test -d "$HOME/.local/share/omarchy" || test -d /etc/omarchy
```

## Golden Safety Rules

1. **Edit `~/.config/` — NEVER modify `~/.local/share/omarchy/` or `/usr/share/omarchy/`.**
   - Files under `~/.local/share/omarchy/` are managed by Omarchy and overwritten on `omarchy update`.
   - User overrides belong in:
     - `~/.config/hypr/` (window rules, keybindings, monitor configs)
     - `~/.config/waybar/` (status bar layout and custom modules)
     - `~/.config/omarchy/extensions/` (menu extensions such as `omarchy-menu.jsonc`)
     - `~/.config/omarchy/themes/` (custom themes with `colors.toml`)
2. **Respect `btrfs` snapshots before invasive changes.**
   - Before major system upgrades, kernel/bootloader changes, or graphics driver tweaks, check snapshot health or remind the user to verify a clean snapshot exists.
3. **Never write untrusted executable hooks into themes.**
   - Omarchy themes are pure palette/style definitions centered on `colors.toml`. Keep custom themes declarative.

## Native Omarchy Workflows

- **Switch theme (propagates across desktop, terminal, editor, and ANSI TUIs):**
  ```bash
  omarchy-theme-set <theme-name>
  ```
  Active palette file: `~/.config/omarchy/current/theme/colors.toml`.
- **Keep theming cohesive:**
  - Prefer 16-color terminal ANSI slots (`Color::Reset` canvas) for CLI/TUI tools, or read `~/.config/omarchy/current/theme/colors.toml` so `Super + Ctrl + T` theme switches stay unified.
- **Install Web Apps (frameless Chromium tiling windows):**
  ```bash
  omarchy-webapp-install "<App Name>" "<URL>"
  ```
- **Packages:**
  - Official Arch repos: `sudo pacman -S <pkg>`
  - AUR packages: `yay -S <pkg>` (or `paru -S <pkg>`)
  - Language runtimes & lazy CLI tools: `mise use -g <tool>`
- **Default AI agent selection:**
  - Stored in `~/.config/omarchy/defaults/agent` (managed by `omarchy-default-agent`).
  - Custom floating terminal agent launchers can reuse `--app-id=org.omarchy.agent` for native Hyprland floating window styling.

## Local-First AI Services

Before suggesting cloud APIs, check what local inference servers are installed or running on the host:
```bash
systemctl status ollama 2>/dev/null || true
ss -tlnp | grep -E ':(11434|8080|1234|8005)\b' || true
```
- Ollama default: `http://127.0.0.1:11434`
- `llama-server` (`llama.cpp`) default: `http://127.0.0.1:8080`
- LM Studio default: `http://127.0.0.1:1234`
- Prometheus daemon user service: `systemctl --user status prometheus` (`:8005` REST / `:8010` WebSocket)

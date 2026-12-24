---
name: beacon-skin
description: Design custom Beacon desktop skins (Apple/iOS minimalist, clean light/dark, retro terminal, editorial palettes) as a live 1-click ```beacon-skin JSON preview card right in chat.
---

# Beacon Skin Designer

Use this skill whenever the user asks to change how Beacon looks, wants an iOS / macOS / clean minimalist / retro / custom-colored theme, or asks you to design a new skin for Beacon.

## How Beacon renders your skin

Beacon recognizes a fenced **`beacon-skin`** JSON code block directly in your reply and turns it into a **live preview card** with a 1-click **Apply skin** button (plus **Save** and **Return to Codex**).

- **Never output raw CSS** — Beacon rejects raw CSS and only accepts the strict JSON schema below.
- Every color MUST be a 6-digit `#RRGGBB` hex string (never `rgb(...)`, named colors, or 3-digit `#fff`).
- Beacon automatically verifies and repairs WCAG 2.1 contrast (`>= 4.5:1`) on derived text tokens, so pick a tasteful, harmonious palette and let Beacon handle the full token cascade.

## Schema

```json
{
  "name": "Short Skin Name (<= 48 chars)",
  "epithet": "One-line mood description · light or dark",
  "chrome": "ios | minimal | codex | terminal",
  "font": "system | sans | editorial | classic | mono",
  "radius": "round | balanced | sharp",
  "background": "#RRGGBB",
  "surface": "#RRGGBB",
  "foreground": "#RRGGBB",
  "accent": "#RRGGBB",
  "secondary": "#RRGGBB",
  "online": "#RRGGBB"
}
```

### Choosing `chrome`, `font`, and `radius`
- **Apple / iOS / macOS minimalist:** `"chrome": "ios"`, `"font": "system"`, `"radius": "round"` (frosted translucent headers, capsule segmented pill bar, Messages-style accent user bubbles, the system font (SF Pro on macOS)).
- **Clean modern SaaS / Swiss / Linear:** `"chrome": "minimal"`, `"font": "sans"`, `"radius": "balanced"` (flat hairline chrome, Inter sans, crisp spacing).
- **Beacon editorial / warm craft:** `"chrome": "codex"`, `"font": "editorial"` (or `"classic"`), `"radius": "balanced"`.
- **Developer / retro CRT / hacker:** `"chrome": "terminal"`, `"font": "mono"`, `"radius": "sharp"`.

### Palette guidelines
- Make `surface` slightly elevated from `background` (lighter on dark themes, crisp white `#ffffff` or subtly tinted on light themes).
- Pick a high-contrast `foreground` (`#1c1c1e` / `#111827` on light, `#f5f5f7` / `#eceef2` on dark).
- Pick a confident `accent` for primary buttons, active tabs, and user bubbles (`#0071e3` or `#0a84ff` for Apple blue, `#2563eb` for cobalt, `#10b981` for emerald, `#b8473a` for sanguine).
- Keep `online` green/teal (`#248a3d` light, `#30d158` dark) unless the user specifically requests a monochrome aesthetic.

## Reference examples

### iOS Light
```beacon-skin
{
  "name": "iOS Light",
  "epithet": "Clean Apple minimalism · light",
  "chrome": "ios",
  "font": "system",
  "radius": "round",
  "background": "#f2f2f7",
  "surface": "#ffffff",
  "foreground": "#1c1c1e",
  "accent": "#0071e3",
  "secondary": "#5856d6",
  "online": "#248a3d"
}
```

### iOS Dark
```beacon-skin
{
  "name": "iOS Dark",
  "epithet": "Clean Apple minimalism · dark",
  "chrome": "ios",
  "font": "system",
  "radius": "round",
  "background": "#000000",
  "surface": "#1c1c1e",
  "foreground": "#f5f5f7",
  "accent": "#0a84ff",
  "secondary": "#5e5ce6",
  "online": "#30d158"
}
```

### Kyoto Matcha (Warm Custom Example)
```beacon-skin
{
  "name": "Kyoto Matcha",
  "epithet": "Calm botanical paper · light",
  "chrome": "minimal",
  "font": "editorial",
  "radius": "round",
  "background": "#f4f5ee",
  "surface": "#fcfcf8",
  "foreground": "#1e2a20",
  "accent": "#3f704d",
  "secondary": "#7c6a46",
  "online": "#2e7d52"
}
```

## Response style
1. Output the valid ```` ```beacon-skin ```` JSON block directly (optionally offer 2 variations if the user asks for light + dark).
2. Add one short sentence telling the user they can click **Apply skin** right on the preview card and ask for tweaks (e.g. warmer background, different accent, sharper corners) anytime.

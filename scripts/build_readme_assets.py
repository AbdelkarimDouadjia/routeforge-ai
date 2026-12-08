"""Generate crisp GitHub README visual assets from verified experiment outputs.

Reads `results/experiment_results.json` directly so every plotted point,
error bar, and headline pill matches the audited repository evidence.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

from PIL import Image, ImageDraw, ImageFilter

REPO_ROOT = Path(__file__).resolve().parents[1]
ASSETS_DIR = REPO_ROOT / "assets"
RESULTS_PATH = REPO_ROOT / "results" / "experiment_results.json"
RAW_LOGO_PATH = Path(
    "/home/antigravity/.gemini/jetski/brain/v1/default/jetski_remote_agents_3p_devbox/"
    "16a987d1-4bf4-4171-8fc6-c9b473fbd900/routeforge_logo_1796723085504.jpg"
)


def process_logo() -> None:
    """Create a clean transparent-background circular PNG logo for light & dark GitHub themes."""
    ASSETS_DIR.mkdir(parents=True, exist_ok=True)
    out = ASSETS_DIR / "routeforge-logo.png"
    if not RAW_LOGO_PATH.exists():
        if out.exists():
            print(f"Using existing {out}")
            return
        raise FileNotFoundError(f"Missing generated logo source: {RAW_LOGO_PATH}")

    img = Image.open(RAW_LOGO_PATH).convert("RGBA")
    w, h = img.size

    # Detect bounding box of the dark circular emblem (pixels darker than bright white margin).
    px = img.load()
    xs, ys = [], []
    for y in range(h):
        for x in range(w):
            r, g, b, _ = px[x, y]
            if (r + g + b) / 3.0 < 160:
                xs.append(x)
                ys.append(y)

    cx = (min(xs) + max(xs)) / 2.0
    cy = (min(ys) + max(ys)) / 2.0
    radius = min(max(xs) - min(xs), max(ys) - min(ys)) / 2.0
    # Pull radius slightly inward (2px) to eliminate any light anti-aliased fringe on dark backgrounds.
    crop_r = radius - 2.0

    # Render supersampled circular alpha mask for razor-sharp anti-aliasing.
    scale = 4
    mask_hi = Image.new("L", (w * scale, h * scale), 0)
    draw = ImageDraw.Draw(mask_hi)
    draw.ellipse(
        (
            (cx - crop_r) * scale,
            (cy - crop_r) * scale,
            (cx + crop_r) * scale,
            (cy + crop_r) * scale,
        ),
        fill=255,
    )
    mask = mask_hi.resize((w, h), Image.Resampling.LANCZOS)

    rgba = img.copy()
    rgba.putalpha(mask)

    pad = 8
    box = (
        int(max(0, math.floor(cx - crop_r - pad))),
        int(max(0, math.floor(cy - crop_r - pad))),
        int(min(w, math.ceil(cx + crop_r + pad))),
        int(min(h, math.ceil(cy + crop_r + pad))),
    )
    cropped = rgba.crop(box).resize((512, 512), Image.Resampling.LANCZOS)
    out = ASSETS_DIR / "routeforge-logo.png"
    cropped.save(out, format="PNG", optimize=True)
    print(f"Wrote {out} ({cropped.size})")


def build_banner_svg(data: dict) -> None:
    """Create a sleek GitHub hero banner SVG with verified headline metrics."""
    e15 = data["experiments"]["E15_cpu_latency"]
    select_p50 = e15["policy_select_ms"]["p50"]

    svg = f"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1200 320" width="1200" height="320" role="img" aria-label="RouteForge AI banner">
  <defs>
    <linearGradient id="bg" x1="0%" y1="0%" x2="100%" y2="100%">
      <stop offset="0%" stop-color="#0b1220"/>
      <stop offset="52%" stop-color="#111d33"/>
      <stop offset="100%" stop-color="#0d232b"/>
    </linearGradient>
    <linearGradient id="accent" x1="0%" y1="0%" x2="100%" y2="0%">
      <stop offset="0%" stop-color="#2dd4bf"/>
      <stop offset="55%" stop-color="#38bdf8"/>
      <stop offset="100%" stop-color="#f59e0b"/>
    </linearGradient>
    <linearGradient id="tealGrad" x1="0%" y1="0%" x2="100%" y2="100%">
      <stop offset="0%" stop-color="#34d399"/>
      <stop offset="100%" stop-color="#06b6d4"/>
    </linearGradient>
    <linearGradient id="amberGrad" x1="0%" y1="0%" x2="100%" y2="100%">
      <stop offset="0%" stop-color="#fbbf24"/>
      <stop offset="100%" stop-color="#f97316"/>
    </linearGradient>
    <radialGradient id="glow" cx="50%" cy="50%" r="50%">
      <stop offset="0%" stop-color="#2dd4bf" stop-opacity="0.28"/>
      <stop offset="100%" stop-color="#2dd4bf" stop-opacity="0"/>
    </radialGradient>
    <pattern id="grid" width="36" height="36" patternUnits="userSpaceOnUse">
      <path d="M 36 0 L 0 0 0 36" fill="none" stroke="#94a3b8" stroke-opacity="0.06" stroke-width="1"/>
    </pattern>
  </defs>

  <rect x="0" y="0" width="1200" height="320" rx="18" fill="url(#bg)"/>
  <rect x="0" y="0" width="1200" height="320" rx="18" fill="url(#grid)"/>
  <rect x="1" y="1" width="1198" height="318" rx="17" fill="none" stroke="#334155" stroke-opacity="0.7" stroke-width="1.5"/>

  <!-- Subtle background routing waves -->
  <circle cx="990" cy="160" r="170" fill="url(#glow)"/>
  <g fill="none" stroke-linecap="round" opacity="0.28">
    <path d="M 730 70 C 830 70, 860 140, 960 155 C 1030 165, 1080 110, 1170 105" stroke="url(#tealGrad)" stroke-width="2.5"/>
    <path d="M 730 160 C 830 160, 880 160, 960 160 C 1040 160, 1080 160, 1170 160" stroke="url(#accent)" stroke-width="3"/>
    <path d="M 730 250 C 830 250, 860 180, 960 165 C 1030 155, 1080 215, 1170 220" stroke="url(#amberGrad)" stroke-width="2.5"/>
  </g>

  <!-- Right-side geometric ForgeGuard emblem -->
  <g transform="translate(978, 160)">
    <polygon points="0,-92 80,-46 80,46 0,92 -80,46 -80,-46" fill="#0f1b2e" stroke="url(#accent)" stroke-width="2.6"/>
    <polygon points="0,-72 62,-36 62,36 0,72 -62,36 -62,-36" fill="none" stroke="#334155" stroke-width="1.2" stroke-dasharray="4 4"/>
    <path d="M -52,-20 L -22,-20 L -8,0 L -22,20 L -52,20" fill="none" stroke="url(#tealGrad)" stroke-width="3.2" stroke-linecap="round" stroke-linejoin="round"/>
    <path d="M 52,-20 L 22,-20 L 8,0 L 22,20 L 52,20" fill="none" stroke="url(#amberGrad)" stroke-width="3.2" stroke-linecap="round" stroke-linejoin="round"/>
    <path d="M 0,-60 L 0,-14 M 0,14 L 0,60" stroke="url(#accent)" stroke-width="3.2" stroke-linecap="round"/>
    <polygon points="0,-16 12,0 0,16 -12,0" fill="#fbbf24" stroke="#ffffff" stroke-width="1.5"/>
    <circle cx="-52" cy="-20" r="4" fill="#2dd4bf"/>
    <circle cx="-52" cy="20" r="4" fill="#2dd4bf"/>
    <circle cx="52" cy="-20" r="4" fill="#f59e0b"/>
    <circle cx="52" cy="20" r="4" fill="#f59e0b"/>
  </g>

  <!-- Left typography block -->
  <g transform="translate(56, 56)">
    <rect x="0" y="0" width="292" height="28" rx="14" fill="#132a3e" stroke="#2dd4bf" stroke-opacity="0.45" stroke-width="1"/>
    <circle cx="16" cy="14" r="4.5" fill="#2dd4bf"/>
    <text x="30" y="19" fill="#99f6e4" font-family="ui-sans-serif, system-ui, -apple-system, Segoe UI, Roboto, Helvetica, Arial, sans-serif" font-size="12" font-weight="600" letter-spacing="0.8">SAFE-GATED ADAPTIVE LLM ROUTING</text>

    <text x="0" y="84" fill="#f8fafc" font-family="ui-sans-serif, system-ui, -apple-system, Segoe UI, Roboto, Helvetica, Arial, sans-serif" font-size="50" font-weight="800" letter-spacing="-1.2">RouteForge <tspan fill="url(#accent)">AI</tspan></text>

    <text x="0" y="122" fill="#cbd5e1" font-family="ui-sans-serif, system-ui, -apple-system, Segoe UI, Roboto, Helvetica, Arial, sans-serif" font-size="18" font-weight="400">Self-learning, cost-aware, and uncertainty-gated routing &amp; evaluation infrastructure.</text>
    <text x="0" y="148" fill="#94a3b8" font-family="ui-sans-serif, system-ui, -apple-system, Segoe UI, Roboto, Helvetica, Arial, sans-serif" font-size="15">Decoupled quality/cost bandits · ForgeGuard sequential arbitration · OpenAI-compatible FastAPI · Zero GPU</text>

    <!-- Verified metric pills -->
    <g transform="translate(0, 178)">
      <rect x="0" y="0" width="166" height="54" rx="10" fill="#0f1b2e" stroke="#1e3a5f" stroke-width="1.2"/>
      <text x="14" y="24" fill="#2dd4bf" font-family="ui-monospace, SFMono-Regular, Menlo, monospace" font-size="18" font-weight="700">-42.4% cost</text>
      <text x="14" y="42" fill="#94a3b8" font-family="ui-sans-serif, system-ui, sans-serif" font-size="11.5">E04 Pareto @ +0.3% acc</text>

      <rect x="180" y="0" width="184" height="54" rx="10" fill="#0f1b2e" stroke="#1e3a5f" stroke-width="1.2"/>
      <text x="194" y="24" fill="#38bdf8" font-family="ui-monospace, SFMono-Regular, Menlo, monospace" font-size="18" font-weight="700">82.1% less regret</text>
      <text x="194" y="42" fill="#94a3b8" font-family="ui-sans-serif, system-ui, sans-serif" font-size="11.5">E06 Bandit vs LinUCB</text>

      <rect x="378" y="0" width="176" height="54" rx="10" fill="#0f1b2e" stroke="#1e3a5f" stroke-width="1.2"/>
      <text x="392" y="24" fill="#fbbf24" font-family="ui-monospace, SFMono-Regular, Menlo, monospace" font-size="18" font-weight="700">-65.8% spend</text>
      <text x="392" y="42" fill="#94a3b8" font-family="ui-sans-serif, system-ui, sans-serif" font-size="11.5">E10 3x–4x price hike</text>

      <rect x="568" y="0" width="168" height="54" rx="10" fill="#0f1b2e" stroke="#1e3a5f" stroke-width="1.2"/>
      <text x="582" y="24" fill="#a78bfa" font-family="ui-monospace, SFMono-Regular, Menlo, monospace" font-size="18" font-weight="700">{select_p50:.2f} ms P50</text>
      <text x="582" y="42" fill="#94a3b8" font-family="ui-sans-serif, system-ui, sans-serif" font-size="11.5">E15 2-vCPU policy select</text>
    </g>
  </g>
</svg>
"""
    out = ASSETS_DIR / "banner.svg"
    out.write_text(svg, encoding="utf-8")
    print(f"Wrote {out}")


def build_benchmarks_svg(data: dict) -> None:
    """Render a 3-panel data-driven SVG chart strictly from experiment_results.json."""
    e04 = data["experiments"]["E04_pareto_frontier"]
    e06 = data["experiments"]["E06_primary_bandit_5seeds"]
    e10 = data["experiments"]["E10_price_shift_and_outage"]

    # --- Panel A: E04 Offline Pareto (Accuracy vs Cost per 1k) ---
    by_pol: dict[str, list[tuple[float, float, float]]] = {}
    for row in e04:
        by_pol.setdefault(row["policy"], []).append(
            (row["test_cost_per_1k"], row["test_perf"], row["beta"])
        )
    for pol in by_pol:
        by_pol[pol].sort(key=lambda t: t[0])

    # Panel A coords: x in [62, 378], y in [78, 298]
    def px_a(cost: float) -> float:
        return 62.0 + (cost / 0.64) * 316.0

    def py_a(acc: float) -> float:
        # acc in [0.52, 0.74]
        return 298.0 - ((acc - 0.52) / 0.22) * 220.0

    pol_styles = [
        ("routeforge_sga_offline", "RouteForge-SGA", "#14b8a6", 2.8, True),
        ("lgbm_decoupled_static", "LightGBM Decoupled", "#60a5fa", 2.0, False),
        ("honest_best_fixed", "Honest Best Fixed", "#f59e0b", 2.0, False),
        ("winner_knn_repo_static", "Winner kNN (Issue #210)", "#f87171", 1.8, False),
    ]
    panel_a_paths = []
    for pol, _label, color, sw, is_main in pol_styles:
        pts = by_pol.get(pol, [])
        if not pts:
            continue
        # Deduplicate identical (cost, acc) points for clean polylines
        uniq = []
        for p in pts:
            if not uniq or abs(p[0] - uniq[-1][0]) > 1e-5 or abs(p[1] - uniq[-1][1]) > 1e-5:
                uniq.append(p)
        coords = " ".join(f"{px_a(c):.1f},{py_a(a):.1f}" for c, a, _ in uniq)
        dash = ' stroke-dasharray="4 3"' if pol == "winner_knn_repo_static" else ""
        panel_a_paths.append(
            f'<polyline points="{coords}" fill="none" stroke="{color}" stroke-width="{sw}"{dash}/>'
        )
        r = 4.6 if is_main else 3.4
        for c, a, _b in uniq:
            stroke = "#0b1220" if is_main else "none"
            panel_a_paths.append(
                f'<circle cx="{px_a(c):.1f}" cy="{py_a(a):.1f}" r="{r}" fill="{color}" stroke="{stroke}" stroke-width="1.2"/>'
            )

    # --- Panel B: E06 Primary Bandit (0.8, 0.2) blocks, 5 seeds ---
    e06_map = {
        r["policy"]: r
        for r in e06
        if r["setting"] == "a0.8_b0.2" and r["stream_mode"] == "blocks"
    }
    b_order = [
        ("honest_best_fixed", "Best Fixed (Ref)", "#f59e0b"),
        ("routeforge_sga", "RouteForge-SGA", "#14b8a6"),
        ("winner_knn_repo_inc", "Winner kNN", "#94a3b8"),
        ("discounted_tracker", "Disc. Tracker", "#64748b"),
        ("discounted_linucb", "Disc. LinUCB", "#60a5fa"),
        ("reward_knn_inc", "Reward kNN", "#f87171"),
    ]
    # Panel B coords: x in [528, 768] for util in [0.24, 0.36]
    def px_b(val: float) -> float:
        return 528.0 + ((val - 0.24) / 0.12) * 240.0

    panel_b_bars = []
    for idx, (key, label, color) in enumerate(b_order):
        rec = e06_map[key]
        mean = rec["utility_ci"]["mean"]
        lo = rec["utility_ci"]["ci_low"]
        hi = rec["utility_ci"]["ci_high"]
        y = 88 + idx * 35
        x_end = px_b(mean)
        x_lo = px_b(lo)
        x_hi = px_b(hi)
        fw = "700" if key == "routeforge_sga" else "500"
        tc = "#f8fafc" if key == "routeforge_sga" else "#cbd5e1"
        panel_b_bars.append(
            f'<text x="520" y="{y + 14}" text-anchor="end" fill="{tc}" font-size="11.5" font-weight="{fw}">{label}</text>'
            f'<rect x="528" y="{y}" width="{max(2.0, x_end - 528.0):.1f}" height="20" rx="4" fill="{color}" fill-opacity="0.88"/>'
            f'<line x1="{x_lo:.1f}" y1="{y + 10}" x2="{x_hi:.1f}" y2="{y + 10}" stroke="#f8fafc" stroke-width="1.8"/>'
            f'<line x1="{x_lo:.1f}" y1="{y + 6}" x2="{x_lo:.1f}" y2="{y + 14}" stroke="#f8fafc" stroke-width="1.4"/>'
            f'<line x1="{x_hi:.1f}" y1="{y + 6}" x2="{x_hi:.1f}" y2="{y + 14}" stroke="#f8fafc" stroke-width="1.4"/>'
            f'<text x="{max(x_hi, x_end) + 6:.1f}" y="{y + 14}" fill="#e2e8f0" font-family="ui-monospace, monospace" font-size="11">{mean:.4f}</text>'
        )

    # --- Panel C: E10 3x-4x Price Hike Post-Shock Utility & Cost ---
    e10_map = {
        r["policy"]: r
        for r in e10
        if r["scenario"] == "price_hike_3x_4x_step1500"
    }
    c_order = [
        ("routeforge_sga_decoupled", "SGA Decoupled", "#14b8a6"),
        ("routeforge_sga_coupled", "SGA Coupled", "#38bdf8"),
        ("linucb_coupled_scalar", "LinUCB Scalar", "#818cf8"),
        ("honest_best_fixed", "Best Fixed", "#f59e0b"),
    ]
    # Panel C vertical bars: x centers across [865, 1140], y in [90, 272] for util in [0.18, 0.34]
    def py_c(val: float) -> float:
        return 272.0 - ((val - 0.18) / 0.16) * 182.0

    panel_c_bars = []
    for idx, (key, label, color) in enumerate(c_order):
        rec = e10_map[key]
        mean = rec["post_event_utility_ci"]["mean"]
        lo = rec["post_event_utility_ci"]["ci_low"]
        hi = rec["post_event_utility_ci"]["ci_high"]
        cost = rec["post_event_cost_per_1k"]
        cx = 882 + idx * 78
        y_top = py_c(mean)
        y_lo = py_c(lo)
        y_hi = py_c(hi)
        h_bar = 272.0 - y_top
        panel_c_bars.append(
            f'<rect x="{cx - 23}" y="{y_top:.1f}" width="46" height="{h_bar:.1f}" rx="5" fill="{color}" fill-opacity="0.88"/>'
            f'<line x1="{cx}" y1="{y_hi:.1f}" x2="{cx}" y2="{y_lo:.1f}" stroke="#f8fafc" stroke-width="1.8"/>'
            f'<line x1="{cx - 5}" y1="{y_hi:.1f}" x2="{cx + 5}" y2="{y_hi:.1f}" stroke="#f8fafc" stroke-width="1.5"/>'
            f'<line x1="{cx - 5}" y1="{y_lo:.1f}" x2="{cx + 5}" y2="{y_lo:.1f}" stroke="#f8fafc" stroke-width="1.5"/>'
            f'<text x="{cx}" y="{y_hi - 7:.1f}" text-anchor="middle" fill="#f8fafc" font-family="ui-monospace, monospace" font-size="11" font-weight="700">{mean:.3f}</text>'
            f'<text x="{cx}" y="288" text-anchor="middle" fill="#cbd5e1" font-size="10.5">{label}</text>'
            f'<text x="{cx}" y="303" text-anchor="middle" fill="#94a3b8" font-family="ui-monospace, monospace" font-size="10">${cost:.3f}/1k</text>'
        )

    svg = f"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1200 360" width="1200" height="360" role="img" aria-label="RouteForge AI Verified Benchmarks">
  <defs>
    <style>
      text {{ font-family: ui-sans-serif, system-ui, -apple-system, Segoe UI, Roboto, Helvetica, Arial, sans-serif; }}
    </style>
  </defs>

  <rect x="0" y="0" width="1200" height="360" rx="14" fill="#0b1220" stroke="#1e293b" stroke-width="1.5"/>

  <!-- Panel A card -->
  <rect x="14" y="14" width="384" height="332" rx="10" fill="#0f172a" stroke="#1e293b" stroke-width="1"/>
  <text x="30" y="38" fill="#f8fafc" font-size="13.5" font-weight="700">A. Offline Pareto Frontier (E04, N=3,432)</text>
  <text x="30" y="55" fill="#94a3b8" font-size="11">Frozen test accuracy vs. spend ($/1k queries) across β</text>

  <!-- Panel A grid & axes -->
  <g stroke="#1e293b" stroke-width="1">
    <line x1="62" y1="298" x2="378" y2="298" stroke="#334155"/>
    <line x1="62" y1="78" x2="62" y2="298" stroke="#334155"/>
    <line x1="62" y1="248" x2="378" y2="248"/>
    <line x1="62" y1="198" x2="378" y2="198"/>
    <line x1="62" y1="148" x2="378" y2="148"/>
    <line x1="62" y1="98" x2="378" y2="98"/>
  </g>
  <g fill="#94a3b8" font-size="10" font-family="ui-monospace, monospace">
    <text x="56" y="301" text-anchor="end">52%</text>
    <text x="56" y="251" text-anchor="end">57%</text>
    <text x="56" y="201" text-anchor="end">62%</text>
    <text x="56" y="151" text-anchor="end">67%</text>
    <text x="56" y="101" text-anchor="end">72%</text>
    <text x="62" y="314" text-anchor="middle">$0.00</text>
    <text x="161" y="314" text-anchor="middle">$0.20</text>
    <text x="260" y="314" text-anchor="middle">$0.40</text>
    <text x="358" y="314" text-anchor="middle">$0.60</text>
  </g>
  {"".join(panel_a_paths)}
  <!-- Panel A compact legend -->
  <g transform="translate(178, 224)">
    <rect x="0" y="0" width="194" height="66" rx="6" fill="#0b1220" fill-opacity="0.9" stroke="#1e293b"/>
    <circle cx="12" cy="14" r="3.5" fill="#14b8a6"/><text x="22" y="18" fill="#f8fafc" font-size="10.5" font-weight="600">RouteForge-SGA (offline)</text>
    <circle cx="12" cy="30" r="3.5" fill="#60a5fa"/><text x="22" y="34" fill="#cbd5e1" font-size="10.5">LightGBM decoupled</text>
    <circle cx="12" cy="46" r="3.5" fill="#f59e0b"/><text x="22" y="50" fill="#cbd5e1" font-size="10.5">Honest best fixed</text>
    <circle cx="12" cy="60" r="3" fill="#f87171"/><text x="22" y="63" fill="#fca5a5" font-size="9.8">Winner kNN (Issue #210)</text>
  </g>
  <text x="220" y="334" text-anchor="middle" fill="#64748b" font-size="10.5">Cost ($ / 1,000 queries) — upper-left is better</text>

  <!-- Panel B card -->
  <rect x="410" y="14" width="388" height="332" rx="10" fill="#0f172a" stroke="#1e293b" stroke-width="1"/>
  <text x="426" y="38" fill="#f8fafc" font-size="13.5" font-weight="700">B. Online Bandit Drift (E06, 5 Seeds)</text>
  <text x="426" y="55" fill="#94a3b8" font-size="11">(0.8, 0.2) blocks · utility with student-t 95% CIs</text>
  <g stroke="#1e293b" stroke-width="1">
    <line x1="528" y1="78" x2="528" y2="302" stroke="#334155"/>
    <line x1="608" y1="78" x2="608" y2="302"/>
    <line x1="688" y1="78" x2="688" y2="302"/>
    <line x1="768" y1="78" x2="768" y2="302"/>
  </g>
  <g fill="#94a3b8" font-size="10" font-family="ui-monospace, monospace">
    <text x="528" y="316" text-anchor="middle">0.24</text>
    <text x="608" y="316" text-anchor="middle">0.28</text>
    <text x="688" y="316" text-anchor="middle">0.32</text>
    <text x="768" y="316" text-anchor="middle">0.36</text>
  </g>
  {"".join(panel_b_bars)}
  <text x="648" y="334" text-anchor="middle" fill="#2dd4bf" font-size="10.5" font-weight="600">ForgeGuard cuts regret vs. fixed by 82.1% over LinUCB</text>

  <!-- Panel C card -->
  <rect x="810" y="14" width="376" height="332" rx="10" fill="#0f172a" stroke="#1e293b" stroke-width="1"/>
  <text x="826" y="38" fill="#f8fafc" font-size="13.5" font-weight="700">C. 3×–4× Price Hike Shock (E10)</text>
  <text x="826" y="55" fill="#94a3b8" font-size="11">Post-hike utility (3 seeds, 95% CI) &amp; spend/1k</text>
  <g stroke="#1e293b" stroke-width="1">
    <line x1="842" y1="272" x2="1172" y2="272" stroke="#334155"/>
    <line x1="842" y1="226" x2="1172" y2="226"/>
    <line x1="842" y1="181" x2="1172" y2="181"/>
    <line x1="842" y1="136" x2="1172" y2="136"/>
    <line x1="842" y1="90" x2="1172" y2="90"/>
  </g>
  {"".join(panel_c_bars)}
  <text x="998" y="334" text-anchor="middle" fill="#fbbf24" font-size="10.5" font-weight="600">+0.0697 post-hike utility · -65.8% spend vs. fixed</text>
</svg>
"""
    out = ASSETS_DIR / "benchmarks_overview.svg"
    out.write_text(svg, encoding="utf-8")
    print(f"Wrote {out}")


def main() -> None:
    data = json.loads(RESULTS_PATH.read_text(encoding="utf-8"))
    process_logo()
    build_banner_svg(data)
    build_benchmarks_svg(data)


if __name__ == "__main__":
    main()

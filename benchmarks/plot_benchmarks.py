"""Generate clean, publication-style SVG benchmark figure for Flashback (zero external deps).

Reads:
  - runs/qwen_convergence.json  (3-seed 200-step Qwen3-0.6B C4 convergence trace)
Writes:
  - docs/flashback_benchmarks.svg

Usage:
    python benchmarks/plot_benchmarks.py
"""
from __future__ import annotations

import json
import math
from pathlib import Path

COL_EXACT = "#475569"   # slate
COL_BLUE = "#2563eb"    # royal blue (exact_fwd)
COL_DARK = "#1d4ed8"    # deep blue
COL_GREEN = "#059669"   # emerald (sparse_fwd HT)
COL_CORAL = "#dc2626"   # coral red (trunc ablation)
COL_GRID = "#e2e8f0"
COL_AXIS = "#334155"
COL_TEXT = "#0f172a"
COL_MUTED = "#64748b"


def _nice_ticks(lo: float, hi: float, n: int = 5) -> list[float]:
    span = max(hi - lo, 1e-9)
    raw = span / max(1, n - 1)
    mag = 10 ** math.floor(math.log10(raw))
    step = mag
    for mult in (1.0, 2.0, 2.5, 5.0, 10.0):
        step = mult * mag
        if span / step <= n + 0.5:
            break
    start = math.floor(lo / step) * step
    ticks = []
    v = start
    while v <= hi + 1e-9 * step:
        if v >= lo - 1e-9 * step:
            ticks.append(round(v, 6))
        v += step
    return ticks


def _convergence_panel(x0: float, y0: float, w: float, h: float, conv: dict) -> str:
    """Clean 3-line convergence panel (post-step-0 trajectory, full vertical range)."""
    pad_l, pad_r, pad_t, pad_b = 54, 18, 44, 42
    px, py, pw, ph = x0 + pad_l, y0 + pad_t, w - pad_l - pad_r, h - pad_t - pad_b

    methods = conv["methods"]
    # Show 3 distinct, non-cluttered curves: Exact baseline, Flashback default (0 bias), and top-k trunc ablation
    series = [
        ("exact", "Exact SDPA + CE", COL_EXACT, "#cbd5e1", "5,3", 2.2, "0.45"),
        ("exact_fwd", "Flashback exact_fwd + ExHT", COL_BLUE, "#93c5fd", "", 2.5, "0.35"),
        ("sparse_trunc", "Top-k trunc (no HT)", COL_CORAL, "#fecaca", "2.5,2.5", 2.0, "0.35"),
    ]

    # Plot post-initial-drop steps (step > 0) so the convergence trajectory uses 100% of the vertical space
    all_x, all_y = [], []
    for key, *_ in series:
        for pt in methods[key]["trace"]:
            if pt["step"] > 0:
                all_x.append(pt["step"])
                all_y.append(pt["val_loss_min"])
                all_y.append(pt["val_loss_max"])

    xmin, xmax = min(all_x), max(all_x)
    xpad = (xmax - xmin) * 0.04
    xmin_p, xmax_p = xmin - xpad, xmax + xpad
    ymin_raw, ymax_raw = min(all_y), max(all_y)
    yspan = max(ymax_raw - ymin_raw, 1e-5)
    ymin = ymin_raw - 0.10 * yspan
    ymax = ymax_raw + 0.12 * yspan

    def sx(v: float) -> float:
        return px + (v - xmin_p) / max(xmax_p - xmin_p, 1e-9) * pw

    def sy(v: float) -> float:
        return py + ph - (v - ymin) / max(ymax - ymin, 1e-9) * ph

    d_ex = methods["exact_fwd"]["final_mean"] - methods["exact"]["final_mean"]
    badge = f"{d_ex:+.4f} nats vs. Exact"
    tok_per_step = conv["seq_len"] * conv.get("accum", 1)

    out = []
    out.append(f'<rect x="{x0}" y="{y0}" width="{w}" height="{h}" rx="8" fill="#ffffff" stroke="#e2e8f0" stroke-width="1"/>')
    out.append(f'<text x="{x0 + 14}" y="{y0 + 21}" font-size="12" font-weight="600" fill="{COL_TEXT}">Qwen3-0.6B Convergence (seq={conv["seq_len"]}, 3 seeds)</text>')
    out.append(f'<text x="{x0 + 14}" y="{y0 + 35}" font-size="9.5" fill="{COL_MUTED}">From step 0 ({conv["val0"]:.3f}) · ~1M tok/seed · 3-seed min–max</text>')

    bw = len(badge) * 5.8 + 16
    bx = x0 + w - bw - 12
    out.append(f'<rect x="{bx:.1f}" y="{y0 + 9}" width="{bw:.1f}" height="20" rx="10" fill="#dbeafe"/>')
    out.append(f'<text x="{bx + bw / 2:.1f}" y="{y0 + 22.5}" text-anchor="middle" font-size="10" font-weight="600" fill="#1d4ed8">{badge}</text>')

    for tv in _nice_ticks(ymin, ymax, 5):
        yy = sy(tv)
        if py - 2 <= yy <= py + ph + 2:
            out.append(f'<line x1="{px}" y1="{yy:.1f}" x2="{px + pw}" y2="{yy:.1f}" stroke="{COL_GRID}" stroke-width="1"/>')
            out.append(f'<text x="{px - 7}" y="{yy + 3.5:.1f}" text-anchor="end" font-size="10" fill="{COL_MUTED}">{tv:.3f}</text>')

    xticks = sorted({p["step"] for p in methods["exact"]["trace"] if p["step"] > 0})
    for xv in xticks:
        xx = sx(xv)
        out.append(f'<line x1="{xx:.1f}" y1="{py}" x2="{xx:.1f}" y2="{py + ph}" stroke="{COL_GRID}" stroke-width="1"/>')
        out.append(f'<text x="{xx:.1f}" y="{py + ph + 15}" text-anchor="middle" font-size="10" fill="{COL_MUTED}">{int(xv)}</text>')

    out.append(f'<line x1="{px}" y1="{py + ph}" x2="{px + pw}" y2="{py + ph}" stroke="{COL_AXIS}" stroke-width="1.2"/>')
    out.append(f'<line x1="{px}" y1="{py}" x2="{px}" y2="{py + ph}" stroke="{COL_AXIS}" stroke-width="1.2"/>')
    out.append(f'<text x="{px + pw / 2:.1f}" y="{y0 + h - 8}" text-anchor="middle" font-size="11" fill="{COL_AXIS}">Optimiser Step ({tok_per_step:,} tok/step)</text>')
    out.append(
        f'<text x="{x0 + 14}" y="{py + ph / 2:.1f}" text-anchor="middle" font-size="11" fill="{COL_AXIS}" '
        f'transform="rotate(-90 {x0 + 14} {py + ph / 2:.1f})">Exact Val Loss (C4)</text>'
    )

    # Shaded min-max range bands + whiskers
    for key, _, stroke_col, fill_col, _, _, op in series:
        tr = [p for p in methods[key]["trace"] if p["step"] > 0]
        pts = [(sx(p["step"]), sy(p["val_loss_max"])) for p in tr] + [(sx(p["step"]), sy(p["val_loss_min"])) for p in reversed(tr)]
        d = "M " + " L ".join(f"{x:.1f} {y:.1f}" for x, y in pts) + " Z"
        out.append(f'<path d="{d}" fill="{fill_col}" fill-opacity="{op}" stroke="none"/>')
        for p in tr:
            xx, ylo, yhi = sx(p["step"]), sy(p["val_loss_min"]), sy(p["val_loss_max"])
            if abs(yhi - ylo) > 0.6:
                out.append(f'<line x1="{xx:.1f}" y1="{ylo:.1f}" x2="{xx:.1f}" y2="{yhi:.1f}" stroke="{stroke_col}" stroke-width="1" stroke-opacity="0.5"/>')

    # Polylines + markers
    for key, _, stroke_col, _, dash, sw, _ in series:
        tr = [p for p in methods[key]["trace"] if p["step"] > 0]
        pts_str = " ".join(f"{sx(p['step']):.1f},{sy(p['val_loss']):.1f}" for p in tr)
        dash_attr = f' stroke-dasharray="{dash}"' if dash else ""
        out.append(f'<polyline fill="none" stroke="{stroke_col}" stroke-width="{sw}"{dash_attr} points="{pts_str}"/>')
        for p in tr:
            out.append(f'<circle cx="{sx(p["step"]):.1f}" cy="{sy(p["val_loss"]):.1f}" r="2.6" fill="{stroke_col}"/>')

    # Clean 3-row legend (top right)
    leg_w, leg_h = 186, 54
    lx, ly = px + pw - leg_w - 6, py + 6
    out.append(f'<rect x="{lx}" y="{ly}" width="{leg_w}" height="{leg_h}" rx="5" fill="#ffffff" fill-opacity="0.95" stroke="#e2e8f0"/>')
    for idx, (_, label, stroke_col, _, dash, sw, _) in enumerate(series):
        yy = ly + 13 + idx * 15
        dash_attr = f' stroke-dasharray="{dash}"' if dash else ""
        out.append(f'<line x1="{lx + 8}" y1="{yy}" x2="{lx + 26}" y2="{yy}" stroke="{stroke_col}" stroke-width="{sw}"{dash_attr}/>')
        out.append(f'<text x="{lx + 32}" y="{yy + 3.5}" font-size="10" fill="{COL_TEXT}">{label}</text>')

    return "\n".join(out)


def _scaling_bar_panel(x0: float, y0: float, w: float, h: float) -> str:
    """Clean grouped vertical bars: Causal Attention total speedup vs. FlashAttention-2 (2k -> 12k)."""
    pad_l, pad_r, pad_t, pad_b = 48, 18, 44, 42
    px, py, pw, ph = x0 + pad_l, y0 + pad_t, w - pad_l - pad_r, h - pad_t - pad_b

    groups = [
        ("2k", 0.95, 0.61),
        ("4k", 1.28, 1.31),
        ("8k", 1.72, 2.08),
        ("12k", 1.87, 2.47),
    ]
    ymax = 2.85

    def sy(v: float) -> float:
        return py + ph - (v / ymax) * ph

    out = []
    out.append(f'<rect x="{x0}" y="{y0}" width="{w}" height="{h}" rx="8" fill="#ffffff" stroke="#e2e8f0" stroke-width="1"/>')
    out.append(f'<text x="{x0 + 14}" y="{y0 + 21}" font-size="12" font-weight="600" fill="{COL_TEXT}">Causal Attention Speedup vs. FA2</text>')
    out.append(f'<text x="{x0 + 14}" y="{y0 + 35}" font-size="9.5" fill="{COL_MUTED}">Real Qwen3-0.6B L14 (Hq=16, Hkv=8, D=128, Fwd+Bwd)</text>')

    badge = "3.36x bwd @ 12k"
    bw = len(badge) * 5.9 + 16
    bx = x0 + w - bw - 12
    out.append(f'<rect x="{bx:.1f}" y="{y0 + 9}" width="{bw:.1f}" height="20" rx="10" fill="#dbeafe"/>')
    out.append(f'<text x="{bx + bw / 2:.1f}" y="{y0 + 22.5}" text-anchor="middle" font-size="10" font-weight="600" fill="#1d4ed8">{badge}</text>')

    # Horizontal gridlines + 1.0x baseline
    for tv in [0.5, 1.0, 1.5, 2.0, 2.5]:
        yy = sy(tv)
        stroke = "#64748b" if tv == 1.0 else COL_GRID
        dash = ' stroke-dasharray="4,3"' if tv == 1.0 else ""
        sw = "1.2" if tv == 1.0 else "1"
        out.append(f'<line x1="{px}" y1="{yy:.1f}" x2="{px + pw}" y2="{yy:.1f}" stroke="{stroke}" stroke-width="{sw}"{dash}/>')
        out.append(f'<text x="{px - 7}" y="{yy + 3.5:.1f}" text-anchor="end" font-size="10" fill="{COL_MUTED}">{tv:.1f}x</text>')

    # Grouped bars
    gw = pw / len(groups)
    bw_bar = min(30.0, gw * 0.30)
    gap = 4.0
    for i, (lbl, v_ex, v_sp) in enumerate(groups):
        cx = px + (i + 0.5) * gw
        x1 = cx - bw_bar - gap / 2
        x2 = cx + gap / 2
        y1, h1 = sy(v_ex), py + ph - sy(v_ex)
        y2, h2 = sy(v_sp), py + ph - sy(v_sp)
        out.append(f'<rect x="{x1:.1f}" y="{y1:.1f}" width="{bw_bar:.1f}" height="{h1:.1f}" rx="3" fill="{COL_BLUE}"/>')
        out.append(f'<rect x="{x1 + bw_bar / 2 - 14:.1f}" y="{y1 - 14:.1f}" width="28" height="11" rx="2" fill="#ffffff" fill-opacity="0.88"/>')
        out.append(f'<text x="{x1 + bw_bar / 2:.1f}" y="{y1 - 5:.1f}" text-anchor="middle" font-size="9.5" font-weight="600" fill="{COL_DARK}">{v_ex:.2f}x</text>')
        out.append(f'<rect x="{x2:.1f}" y="{y2:.1f}" width="{bw_bar:.1f}" height="{h2:.1f}" rx="3" fill="{COL_GREEN}"/>')
        out.append(f'<rect x="{x2 + bw_bar / 2 - 14:.1f}" y="{y2 - 14:.1f}" width="28" height="11" rx="2" fill="#ffffff" fill-opacity="0.88"/>')
        out.append(f'<text x="{x2 + bw_bar / 2:.1f}" y="{y2 - 5:.1f}" text-anchor="middle" font-size="9.5" font-weight="600" fill="{COL_GREEN}">{v_sp:.2f}x</text>')
        out.append(f'<text x="{cx:.1f}" y="{py + ph + 15}" text-anchor="middle" font-size="10.5" fill="{COL_AXIS}">{lbl}</text>')

    out.append(f'<line x1="{px}" y1="{py + ph}" x2="{px + pw}" y2="{py + ph}" stroke="{COL_AXIS}" stroke-width="1.2"/>')
    out.append(f'<line x1="{px}" y1="{py}" x2="{px}" y2="{py + ph}" stroke="{COL_AXIS}" stroke-width="1.2"/>')
    out.append(f'<text x="{px + pw / 2:.1f}" y="{y0 + h - 8}" text-anchor="middle" font-size="11" fill="{COL_AXIS}">Sequence Length (tokens)</text>')
    out.append(
        f'<text x="{x0 + 14}" y="{py + ph / 2:.1f}" text-anchor="middle" font-size="11" fill="{COL_AXIS}" '
        f'transform="rotate(-90 {x0 + 14} {py + ph / 2:.1f})">Total Speedup</text>'
    )

    # Compact legend top left
    lx, ly = px + 8, py + 4
    out.append(f'<rect x="{lx}" y="{ly}" width="142" height="38" rx="5" fill="#ffffff" fill-opacity="0.94" stroke="#e2e8f0"/>')
    out.append(f'<rect x="{lx + 8}" y="{ly + 8}" width="10" height="10" rx="2" fill="{COL_BLUE}"/>')
    out.append(f'<text x="{lx + 23}" y="{ly + 16.5}" font-size="9.8" fill="{COL_TEXT}">exact_fwd (0 bias)</text>')
    out.append(f'<rect x="{lx + 8}" y="{ly + 22}" width="10" height="10" rx="2" fill="{COL_GREEN}"/>')
    out.append(f'<text x="{lx + 23}" y="{ly + 30.5}" font-size="9.8" fill="{COL_TEXT}">sparse_fwd (HT)</text>')

    return "\n".join(out)


def _primitives_bar_panel(x0: float, y0: float, w: float, h: float) -> str:
    """Horizontal bar chart comparing speedups & VRAM wins across all 6 Flashback primitives."""
    pad_l, pad_r, pad_t, pad_b = 216, 128, 38, 30
    px, py, pw, ph = x0 + pad_l, y0 + pad_t, w - pad_l - pad_r, h - pad_t - pad_b

    rows = [
        ("prefix_attention (GRPO 8k, G=16)", 6.82, 11.05, "6.0x less VRAM"),
        ("attention (DiT 12k, non-causal)", 2.20, 9.87, ""),
        ("retrieve (64k memory slots)", 2.11, 6.91, ""),
        ("kl_div Reverse (RLHF/GRPO)", 4.12, None, "8.4x less VRAM"),
        ("cross_entropy (V=152k)", 3.88, None, "2.4x less VRAM"),
        ("kl_div Forward (Distillation)", 2.34, None, "7.4x less VRAM"),
        ("infonce (CLIP 16k; 32k no-OOM)", 1.13, None, "24.8x less VRAM"),
    ]
    vmax = 11.8

    def sx(v: float) -> float:
        return px + (v / vmax) * pw

    out = []
    out.append(f'<rect x="{x0}" y="{y0}" width="{w}" height="{h}" rx="8" fill="#ffffff" stroke="#e2e8f0" stroke-width="1"/>')
    out.append(f'<text x="{x0 + 14}" y="{y0 + 23}" font-size="12" font-weight="600" fill="{COL_TEXT}">Speedup &amp; Peak VRAM Across All 6 Primitives (RTX 4070, BF16)</text>')

    lx = x0 + w - 278
    out.append(f'<rect x="{lx}" y="{y0 + 13}" width="11" height="11" rx="2" fill="{COL_BLUE}"/>')
    out.append(f'<text x="{lx + 15}" y="{y0 + 22}" font-size="10" fill="{COL_TEXT}">exact_fwd (0 bias)</text>')
    out.append(f'<rect x="{lx + 134}" y="{y0 + 13}" width="11" height="11" rx="2" fill="{COL_GREEN}"/>')
    out.append(f'<text x="{lx + 149}" y="{y0 + 22}" font-size="10" fill="{COL_TEXT}">sparse_fwd (HT)</text>')

    for tv in [0, 1, 2, 4, 6, 8, 10]:
        xx = sx(tv)
        stroke = "#94a3b8" if tv == 1 else COL_GRID
        dash = ' stroke-dasharray="3,3"' if tv == 1 else ""
        out.append(f'<line x1="{xx:.1f}" y1="{py}" x2="{xx:.1f}" y2="{py + ph}" stroke="{stroke}" stroke-width="1"{dash}/>')
        out.append(f'<text x="{xx:.1f}" y="{py + ph + 14}" text-anchor="middle" font-size="10" fill="{COL_MUTED}">{tv}x</text>')

    row_h = ph / len(rows)
    for i, (label, sp_ex, sp_sp, vram_note) in enumerate(rows):
        cy = py + (i + 0.5) * row_h
        out.append(f'<text x="{px - 10}" y="{cy + 3.5:.1f}" text-anchor="end" font-size="10.5" font-weight="500" fill="{COL_TEXT}">{label}</text>')

        if sp_sp is not None:
            bh = min(9.5, row_h * 0.34)
            y1 = cy - bh - 1.0
            y2 = cy + 1.0
            w1 = max(2.0, sx(sp_ex) - px)
            w2 = max(2.0, sx(sp_sp) - px)
            out.append(f'<rect x="{px}" y="{y1:.1f}" width="{w1:.1f}" height="{bh:.1f}" rx="2.5" fill="{COL_BLUE}"/>')
            out.append(f'<text x="{px + w1 + 5:.1f}" y="{y1 + bh - 1.2:.1f}" font-size="9.5" font-weight="600" fill="{COL_DARK}">{sp_ex:.2f}x</text>')
            out.append(f'<rect x="{px}" y="{y2:.1f}" width="{w2:.1f}" height="{bh:.1f}" rx="2.5" fill="{COL_GREEN}"/>')
            out.append(f'<text x="{px + w2 + 5:.1f}" y="{y2 + bh - 1.2:.1f}" font-size="9.5" font-weight="600" fill="{COL_GREEN}">{sp_sp:.2f}x</text>')
        else:
            bh = min(13.0, row_h * 0.46)
            y1 = cy - bh / 2
            w1 = max(2.0, sx(sp_ex) - px)
            out.append(f'<rect x="{px}" y="{y1:.1f}" width="{w1:.1f}" height="{bh:.1f}" rx="3" fill="{COL_BLUE}"/>')
            out.append(f'<text x="{px + w1 + 5:.1f}" y="{cy + 3.5:.1f}" font-size="10" font-weight="600" fill="{COL_DARK}">{sp_ex:.2f}x</text>')

        if vram_note:
            pill_x = x0 + w - 114
            out.append(f'<rect x="{pill_x}" y="{cy - 8.5:.1f}" width="102" height="17" rx="8.5" fill="#f1f5f9" stroke="#cbd5e1" stroke-width="0.8"/>')
            out.append(f'<text x="{pill_x + 51}" y="{cy + 3.3:.1f}" text-anchor="middle" font-size="9.3" font-weight="600" fill="{COL_AXIS}">{vram_note}</text>')

    out.append(f'<line x1="{px}" y1="{py}" x2="{px}" y2="{py + ph}" stroke="{COL_AXIS}" stroke-width="1.2"/>')
    return "\n".join(out)


def main():
    root = Path(__file__).resolve().parents[1]
    conv_path = root / "runs" / "qwen_convergence.json"
    conv = json.loads(conv_path.read_text(encoding="utf-8"))

    W, H = 980, 594
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}" '
        f'style="font-family: -apple-system, BlinkMacSystemFont, \'Segoe UI\', Roboto, Helvetica, Arial, sans-serif; background:#f8fafc;">',
        f'<rect width="{W}" height="{H}" fill="#f8fafc"/>',
        f'<text x="16" y="26" font-size="16" font-weight="700" fill="{COL_TEXT}">Flashback Benchmarks</text>',
        f'<text x="16" y="43" font-size="11" fill="{COL_MUTED}">RTX 4070 (sm_89) · BF16 · Triton 3.9 · Qwen3-0.6B (seq=4096, ~1M tok/seed, 3 seeds)</text>',
        _convergence_panel(14, 54, 470, 264, conv),
        _scaling_bar_panel(496, 54, 470, 264),
        _primitives_bar_panel(14, 330, 952, 250),
        "</svg>",
    ]

    out_svg = root / "docs" / "flashback_benchmarks.svg"
    out_svg.parent.mkdir(parents=True, exist_ok=True)
    out_svg.write_text("\n".join(parts), encoding="utf-8")
    print(f"Wrote {out_svg}")


if __name__ == "__main__":
    main()

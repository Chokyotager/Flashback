"""Generate publication-style SVG benchmark figure for Flashback (zero external deps).

Reads:
  - runs/qwen_convergence.json  (3-seed 50-step Qwen3-0.6B C4 convergence trace)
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
COL_DARK = "#1d4ed8"    # deep blue (exact_fwd bwd)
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


def _fmt(v: float) -> str:
    if abs(v - round(v)) < 1e-6:
        return str(int(round(v)))
    if abs(v) >= 10:
        return f"{v:.1f}"
    return f"{v:.2f}"


def _convergence_panel(x0: float, y0: float, w: float, h: float, conv: dict) -> str:
    pad_l, pad_r, pad_t, pad_b = 54, 18, 38, 42
    px, py, pw, ph = x0 + pad_l, y0 + pad_t, w - pad_l - pad_r, h - pad_t - pad_b

    methods = conv["methods"]
    series = [
        ("exact", "Exact SDPA + CE", COL_EXACT, "#cbd5e1", "5,3", 2.1, "0.42"),
        ("exact_fwd", "Flashback exact_fwd + ExHT", COL_BLUE, "#93c5fd", "", 2.4, "0.34"),
        ("sparse_ht", "Flashback sparse_fwd HT + ExHT", COL_GREEN, "#6ee7b7", "", 2.2, "0.28"),
        ("sparse_trunc", "sparse_fwd trunc (no HT)", COL_CORAL, None, "2.5,2.5", 1.8, "0.0"),
    ]

    all_x, all_y = [], []
    for key, *_ in series:
        if key not in methods:
            continue
        for pt in methods[key]["trace"]:
            all_x.append(pt["step"])
            all_y.append(pt["val_loss_min"])
            all_y.append(pt["val_loss_max"])

    xmin, xmax = 0.0, max(all_x) * 1.03
    ymin_raw, ymax_raw = min(all_y), max(all_y)
    yspan = max(ymax_raw - ymin_raw, 1e-6)
    ymin = ymin_raw - 0.08 * yspan
    ymax = ymax_raw + 0.08 * yspan

    def sx(v: float) -> float:
        return px + (v - xmin) / max(xmax - xmin, 1e-9) * pw

    def sy(v: float) -> float:
        return py + ph - (v - ymin) / max(ymax - ymin, 1e-9) * ph

    d_sp = methods["sparse_ht"]["final_mean"] - methods["exact"]["final_mean"]
    badge = f"{d_sp:+.4f} nats (3 seeds)"

    out = []
    out.append(f'<rect x="{x0}" y="{y0}" width="{w}" height="{h}" rx="8" fill="#ffffff" stroke="#e2e8f0" stroke-width="1"/>')
    out.append(f'<text x="{x0 + 14}" y="{y0 + 23}" font-size="12" font-weight="600" fill="{COL_TEXT}">Qwen3-0.6B Convergence (seq={conv["seq_len"]}, 3 seeds)</text>')

    bw = len(badge) * 5.9 + 16
    bx = x0 + w - bw - 12
    out.append(f'<rect x="{bx:.1f}" y="{y0 + 9}" width="{bw:.1f}" height="20" rx="10" fill="#dbeafe"/>')
    out.append(f'<text x="{bx + bw / 2:.1f}" y="{y0 + 22.5}" text-anchor="middle" font-size="10" font-weight="600" fill="#1d4ed8">{badge}</text>')

    for tv in _nice_ticks(ymin, ymax, 5):
        yy = sy(tv)
        if py - 2 <= yy <= py + ph + 2:
            out.append(f'<line x1="{px}" y1="{yy:.1f}" x2="{px + pw}" y2="{yy:.1f}" stroke="{COL_GRID}" stroke-width="1"/>')
            out.append(f'<text x="{px - 7}" y="{yy + 3.5:.1f}" text-anchor="end" font-size="10" fill="{COL_MUTED}">{tv:.2f}</text>')
    for tv in _nice_ticks(xmin, xmax, 6):
        xx = sx(tv)
        if px - 2 <= xx <= px + pw + 2:
            out.append(f'<line x1="{xx:.1f}" y1="{py}" x2="{xx:.1f}" y2="{py + ph}" stroke="{COL_GRID}" stroke-width="1"/>')
            out.append(f'<text x="{xx:.1f}" y="{py + ph + 15}" text-anchor="middle" font-size="10" fill="{COL_MUTED}">{_fmt(tv)}</text>')

    out.append(f'<line x1="{px}" y1="{py + ph}" x2="{px + pw}" y2="{py + ph}" stroke="{COL_AXIS}" stroke-width="1.2"/>')
    out.append(f'<line x1="{px}" y1="{py}" x2="{px}" y2="{py + ph}" stroke="{COL_AXIS}" stroke-width="1.2"/>')
    out.append(f'<text x="{px + pw / 2:.1f}" y="{y0 + h - 8}" text-anchor="middle" font-size="11" fill="{COL_AXIS}">Optimiser Step (4,096 tok/step)</text>')
    out.append(
        f'<text x="{x0 + 15}" y="{py + ph / 2:.1f}" text-anchor="middle" font-size="11" fill="{COL_AXIS}" '
        f'transform="rotate(-90 {x0 + 15} {py + ph / 2:.1f})">Exact Val Loss (C4)</text>'
    )

    # Shaded min-max range bands + whiskers
    for key, _, stroke_col, fill_col, _, _, op in series:
        if key not in methods or fill_col is None:
            continue
        tr = methods[key]["trace"]
        pts = [(sx(p["step"]), sy(p["val_loss_max"])) for p in tr] + [(sx(p["step"]), sy(p["val_loss_min"])) for p in reversed(tr)]
        d = "M " + " L ".join(f"{x:.1f} {y:.1f}" for x, y in pts) + " Z"
        out.append(f'<path d="{d}" fill="{fill_col}" fill-opacity="{op}" stroke="none"/>')
        for p in tr:
            xx, ylo, yhi = sx(p["step"]), sy(p["val_loss_min"]), sy(p["val_loss_max"])
            if abs(yhi - ylo) > 0.5:
                out.append(f'<line x1="{xx:.1f}" y1="{ylo:.1f}" x2="{xx:.1f}" y2="{yhi:.1f}" stroke="{stroke_col}" stroke-width="1" stroke-opacity="0.5"/>')

    # Polylines + dots
    for key, _, stroke_col, _, dash, sw, _ in series:
        if key not in methods:
            continue
        tr = methods[key]["trace"]
        pts_str = " ".join(f"{sx(p['step']):.1f},{sy(p['val_loss']):.1f}" for p in tr)
        dash_attr = f' stroke-dasharray="{dash}"' if dash else ""
        out.append(f'<polyline fill="none" stroke="{stroke_col}" stroke-width="{sw}"{dash_attr} points="{pts_str}"/>')
        for p in tr:
            out.append(f'<circle cx="{sx(p["step"]):.1f}" cy="{sy(p["val_loss"]):.1f}" r="2.3" fill="{stroke_col}"/>')

    # Legend (top right)
    leg_w, leg_h = 202, 66
    lx, ly = px + pw - leg_w - 6, py + 4
    out.append(f'<rect x="{lx}" y="{ly}" width="{leg_w}" height="{leg_h}" rx="5" fill="#ffffff" fill-opacity="0.95" stroke="#e2e8f0"/>')
    for idx, (key, label, stroke_col, _, dash, sw, _) in enumerate(series):
        yy = ly + 12.5 + idx * 15
        dash_attr = f' stroke-dasharray="{dash}"' if dash else ""
        out.append(f'<line x1="{lx + 8}" y1="{yy}" x2="{lx + 26}" y2="{yy}" stroke="{stroke_col}" stroke-width="{sw}"{dash_attr}/>')
        out.append(f'<text x="{lx + 32}" y="{yy + 3.5}" font-size="9.8" fill="{COL_TEXT}">{label}</text>')

    # Zoom inset (snapped to actual eval steps >= 35% of training) to fill inset width cleanly
    max_step = max(all_x)
    avail_steps = sorted({p["step"] for p in methods["exact"]["trace"]})
    z_start = next((s for s in avail_steps if s >= max_step * 0.35), avail_steps[0])
    ix, iy, iw, ih = px + pw - 208, py + 76, 202, 64
    ipx, ipy, ipw, iph = ix + 34, iy + 14, iw - 42, ih - 22
    out.append(f'<rect x="{ix}" y="{iy}" width="{iw}" height="{ih}" rx="5" fill="#f8fafc" stroke="#cbd5e1" stroke-width="0.9"/>')
    out.append(f'<text x="{ix + 6}" y="{iy + 10.5}" font-size="8.5" font-weight="600" fill="{COL_MUTED}">Zoom: Steps {int(z_start)}–{int(max_step)} (3-seed min–max)</text>')

    z_ys = []
    for key, *_ in series:
        for p in methods[key]["trace"]:
            if p["step"] >= z_start:
                z_ys.extend([p["val_loss_min"], p["val_loss_max"]])
    zspan = max(max(z_ys) - min(z_ys), 1e-4)
    zymin, zymax = min(z_ys) - 0.12 * zspan, max(z_ys) + 0.12 * zspan

    def zsx(v: float) -> float:
        return ipx + (v - z_start) / max(max_step - z_start, 1.0) * ipw

    def zsy(v: float) -> float:
        return ipy + iph - (v - zymin) / max(zymax - zymin, 1e-6) * iph

    for zt in _nice_ticks(zymin, zymax, 4):
        if zymin <= zt <= zymax:
            yy = zsy(zt)
            out.append(f'<line x1="{ipx}" y1="{yy:.1f}" x2="{ipx + ipw}" y2="{yy:.1f}" stroke="#e2e8f0" stroke-width="0.8"/>')
            out.append(f'<text x="{ipx - 3}" y="{yy + 2.8:.1f}" text-anchor="end" font-size="8" fill="{COL_MUTED}">{zt:.2f}</text>')
    for key, _, stroke_col, fill_col, _, _, op in series:
        if fill_col is None:
            continue
        tr = [p for p in methods[key]["trace"] if p["step"] >= z_start]
        pts = [(zsx(p["step"]), zsy(p["val_loss_max"])) for p in tr] + [(zsx(p["step"]), zsy(p["val_loss_min"])) for p in reversed(tr)]
        d = "M " + " L ".join(f"{x:.1f} {y:.1f}" for x, y in pts) + " Z"
        out.append(f'<path d="{d}" fill="{fill_col}" fill-opacity="{op}" stroke="none"/>')
    for key, _, stroke_col, _, dash, sw, _ in series:
        tr = [p for p in methods[key]["trace"] if p["step"] >= z_start]
        pts_str = " ".join(f"{zsx(p['step']):.1f},{zsy(p['val_loss']):.1f}" for p in tr)
        dash_attr = f' stroke-dasharray="{dash}"' if dash else ""
        out.append(f'<polyline fill="none" stroke="{stroke_col}" stroke-width="{sw * 0.85:.1f}"{dash_attr} points="{pts_str}"/>')

    return "\n".join(out)


def _scaling_panel(x0: float, y0: float, w: float, h: float) -> str:
    """Real Qwen3-0.6B L14 causal Attention speedup scaling vs PyTorch FA2 (2k -> 12k)."""
    pad_l, pad_r, pad_t, pad_b = 50, 22, 38, 42
    px, py, pw, ph = x0 + pad_l, y0 + pad_t, w - pad_l - pad_r, h - pad_t - pad_b

    xs = [2, 4, 8, 12]
    curves = [
        ("exact_fwd Bwd (0 bias)", [1.21, 2.04, 3.36, 4.30], COL_DARK, ""),
        ("sparse_fwd Total (HT)", [0.84, 1.43, 2.00, 2.40], COL_GREEN, ""),
        ("exact_fwd Total (0 bias)", [1.11, 1.52, 1.87, 2.04], COL_BLUE, "5,3"),
    ]
    xmin, xmax = 1.5, 12.8
    ymin, ymax = 0.4, 4.75

    def sx(v: float) -> float:
        return px + (v - xmin) / (xmax - xmin) * pw

    def sy(v: float) -> float:
        return py + ph - (v - ymin) / (ymax - ymin) * ph

    out = []
    out.append(f'<rect x="{x0}" y="{y0}" width="{w}" height="{h}" rx="8" fill="#ffffff" stroke="#e2e8f0" stroke-width="1"/>')
    out.append(f'<text x="{x0 + 14}" y="{y0 + 23}" font-size="12" font-weight="600" fill="{COL_TEXT}">Causal Attention Scaling vs. FA2 (Qwen3-0.6B)</text>')

    badge = "4.30x bwd · 2.40x tot"
    bw = len(badge) * 5.9 + 16
    bx = x0 + w - bw - 12
    out.append(f'<rect x="{bx:.1f}" y="{y0 + 9}" width="{bw:.1f}" height="20" rx="10" fill="#dcfce7"/>')
    out.append(f'<text x="{bx + bw / 2:.1f}" y="{y0 + 22.5}" text-anchor="middle" font-size="10" font-weight="600" fill="#047857">{badge}</text>')

    for tv in [1.0, 2.0, 3.0, 4.0]:
        yy = sy(tv)
        stroke = "#94a3b8" if tv == 1.0 else COL_GRID
        dash = ' stroke-dasharray="4,3"' if tv == 1.0 else ""
        out.append(f'<line x1="{px}" y1="{yy:.1f}" x2="{px + pw}" y2="{yy:.1f}" stroke="{stroke}" stroke-width="1"{dash}/>')
        out.append(f'<text x="{px - 7}" y="{yy + 3.5:.1f}" text-anchor="end" font-size="10" fill="{COL_MUTED}">{tv:.0f}x</text>')
    out.append(f'<text x="{px + pw - 4:.1f}" y="{sy(1.0) + 12:.1f}" text-anchor="end" font-size="9.5" fill="{COL_MUTED}">PyTorch FA2 baseline (1.0x)</text>')

    for xv in xs:
        xx = sx(xv)
        out.append(f'<line x1="{xx:.1f}" y1="{py}" x2="{xx:.1f}" y2="{py + ph}" stroke="{COL_GRID}" stroke-width="1"/>')
        out.append(f'<text x="{xx:.1f}" y="{py + ph + 15}" text-anchor="middle" font-size="10" fill="{COL_MUTED}">{xv}k</text>')

    out.append(f'<line x1="{px}" y1="{py + ph}" x2="{px + pw}" y2="{py + ph}" stroke="{COL_AXIS}" stroke-width="1.2"/>')
    out.append(f'<line x1="{px}" y1="{py}" x2="{px}" y2="{py + ph}" stroke="{COL_AXIS}" stroke-width="1.2"/>')
    out.append(f'<text x="{px + pw / 2:.1f}" y="{y0 + h - 8}" text-anchor="middle" font-size="11" fill="{COL_AXIS}">Sequence Length (tokens)</text>')
    out.append(
        f'<text x="{x0 + 15}" y="{py + ph / 2:.1f}" text-anchor="middle" font-size="11" fill="{COL_AXIS}" '
        f'transform="rotate(-90 {x0 + 15} {py + ph / 2:.1f})">Speedup vs. FA2</text>'
    )

    for label, ys, col, dash in curves:
        pts_str = " ".join(f"{sx(x):.1f},{sy(y):.1f}" for x, y in zip(xs, ys))
        dash_attr = f' stroke-dasharray="{dash}"' if dash else ""
        out.append(f'<polyline fill="none" stroke="{col}" stroke-width="2.4"{dash_attr} points="{pts_str}"/>')
        for x, y in zip(xs, ys):
            out.append(f'<circle cx="{sx(x):.1f}" cy="{sy(y):.1f}" r="3.0" fill="{col}"/>')
        # End value label at 12k (clean non-overlapping offsets)
        dy = -7 if "Bwd" in label else (-7 if "sparse" in label else 14)
        out.append(f'<text x="{sx(xs[-1]) - 2:.1f}" y="{sy(ys[-1]) + dy:.1f}" text-anchor="end" font-size="9.8" font-weight="600" fill="{col}">{ys[-1]:.2f}x</text>')

    # Legend (top left)
    leg_w, leg_h = 162, 54
    lx, ly = px + 8, py + 6
    out.append(f'<rect x="{lx}" y="{ly}" width="{leg_w}" height="{leg_h}" rx="5" fill="#ffffff" fill-opacity="0.93" stroke="#e2e8f0"/>')
    for idx, (label, _, col, dash) in enumerate(curves):
        yy = ly + 13 + idx * 15
        dash_attr = f' stroke-dasharray="{dash}"' if dash else ""
        out.append(f'<line x1="{lx + 8}" y1="{yy}" x2="{lx + 26}" y2="{yy}" stroke="{col}" stroke-width="2.3"{dash_attr}/>')
        out.append(f'<text x="{lx + 32}" y="{yy + 3.5}" font-size="9.8" fill="{COL_TEXT}">{label}</text>')

    return "\n".join(out)


def _primitives_bar_panel(x0: float, y0: float, w: float, h: float) -> str:
    """Horizontal bar chart comparing speedups & VRAM wins across all 6 Flashback primitives."""
    pad_l, pad_r, pad_t, pad_b = 228, 128, 38, 30
    px, py, pw, ph = x0 + pad_l, y0 + pad_t, w - pad_l - pad_r, h - pad_t - pad_b

    rows = [
        ("prefix_attention (GRPO G=16, P=8k)", 6.73, 10.68, "6.0x less VRAM"),
        ("attention (DiT 12k, non-causal)", 2.18, 9.98, ""),
        ("retrieve (64k memory slots)", 1.95, 6.30, ""),
        ("cross_entropy (V=152k LM-head)", 3.88, None, "2.4x less VRAM"),
        ("kl_div Reverse (RLHF/GRPO, V=152k)", 3.79, None, "8.4x less VRAM"),
        ("kl_div Forward (Distill, V=152k)", 2.24, None, "7.4x less VRAM"),
        ("infonce (CLIP 16k; 32k no-OOM)", 1.13, None, "24.8x less VRAM"),
    ]
    vmax = 11.5

    def sx(v: float) -> float:
        return px + (v / vmax) * pw

    out = []
    out.append(f'<rect x="{x0}" y="{y0}" width="{w}" height="{h}" rx="8" fill="#ffffff" stroke="#e2e8f0" stroke-width="1"/>')
    out.append(f'<text x="{x0 + 14}" y="{y0 + 23}" font-size="12" font-weight="600" fill="{COL_TEXT}">Speedup &amp; VRAM Reduction Across All 6 Primitives (RTX 4070, BF16)</text>')

    # Legend top right
    lx = x0 + w - 282
    out.append(f'<rect x="{lx}" y="{y0 + 13}" width="11" height="11" rx="2" fill="{COL_BLUE}"/>')
    out.append(f'<text x="{lx + 15}" y="{y0 + 22}" font-size="10" fill="{COL_TEXT}">exact_fwd (0.000 bias)</text>')
    out.append(f'<rect x="{lx + 142}" y="{y0 + 13}" width="11" height="11" rx="2" fill="{COL_GREEN}"/>')
    out.append(f'<text x="{lx + 157}" y="{y0 + 22}" font-size="10" fill="{COL_TEXT}">sparse_fwd (HT)</text>')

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

    W, H = 980, 586
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}" '
        f'style="font-family: -apple-system, BlinkMacSystemFont, \'Segoe UI\', Roboto, Helvetica, Arial, sans-serif; background:#f8fafc;">',
        f'<rect width="{W}" height="{H}" fill="#f8fafc"/>',
        f'<text x="16" y="26" font-size="16" font-weight="700" fill="{COL_TEXT}">Flashback Benchmarks</text>',
        f'<text x="16" y="43" font-size="11" fill="{COL_MUTED}">RTX 4070 (sm_89) · BF16 · Triton 3.9 · 3-seed min–max range on Qwen3-0.6B (seq=4096)</text>',
        _convergence_panel(14, 54, 470, 256, conv),
        _scaling_panel(496, 54, 470, 256),
        _primitives_bar_panel(14, 322, 952, 250),
        "</svg>",
    ]

    out_svg = root / "docs" / "flashback_benchmarks.svg"
    out_svg.parent.mkdir(parents=True, exist_ok=True)
    out_svg.write_text("\n".join(parts), encoding="utf-8")
    print(f"Wrote {out_svg}")


if __name__ == "__main__":
    main()

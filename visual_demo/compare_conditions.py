"""Side-by-side 2x2 NatuPy condition comparison GIF (none, bikini, bra, sports) on a shared scale."""
from __future__ import annotations

import csv
import math
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from image_demo import (
    POINT_ORDER,
    REPO_ROOT,
    bilinear_sample,
    build_weight_maps,
    generate_sample_image,
    load_font,
    simulate,
    turbo_like,
)

OUT_DIR = Path(__file__).parent
RESULTS_CSV = REPO_ROOT / "validation" / "results.csv"


def load_fem_ref(volume: float, motion: str, role: str = "unseen") -> dict[str, dict[str, str]]:
    out = {}
    with RESULTS_CSV.open(newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if float(r["volume_ml"]) == volume and r["motion"] == motion and r["role"] == role:
                out[r["condition"]] = r
    return out


def render_tile(
    src_arr: np.ndarray,
    wl: np.ndarray,
    wr: np.ndarray,
    rest_l: dict,
    rest_r: dict,
    state: dict,
    cx: float,
    cy: float,
    scale: float,
    max_mm: float,
    label: str,
    stats_line: str,
    n3_trace: list[float],
    shared_amp: float,
    frame_idx: int,
) -> Image.Image:
    h, w, _ = src_arr.shape
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)

    dl_vec = np.array([[state["L"][k][0] * scale, -state["L"][k][1] * scale] for k in POINT_ORDER], dtype=np.float32)
    dr_vec = np.array([[state["R"][k][0] * scale, -state["R"][k][1] * scale] for k in POINT_ORDER], dtype=np.float32)
    disp = np.tensordot(wl, dl_vec, axes=([2], [0])) + np.tensordot(wr, dr_vec, axes=([2], [0]))

    sx_i = np.clip(np.round(xx - disp[..., 0]).astype(np.int32), 0, w - 1)
    sy_i = np.clip(np.round(yy - disp[..., 1]).astype(np.int32), 0, h - 1)
    disp_ref = disp[sy_i, sx_i]
    warped = bilinear_sample(src_arr, xx - disp_ref[..., 0], yy - disp_ref[..., 1])

    disp_mm = np.sqrt(disp_ref[..., 0] ** 2 + disp_ref[..., 1] ** 2) / scale * 1000.0
    norm = np.clip(disp_mm / max_mm, 0.0, 1.0)
    heat = turbo_like(norm)
    alpha = np.clip((norm - 0.04) / 0.25, 0.0, 1.0) * 0.45
    warped = warped * (1.0 - alpha[..., None]) + heat * alpha[..., None]

    tile_h = h + 82
    tile = Image.new("RGB", (w, tile_h), (10, 15, 26))
    tile.paste(Image.fromarray(np.clip(warped, 0, 255).astype(np.uint8)), (0, 0))
    d = ImageDraw.Draw(tile)

    font_lbl = load_font(15)
    font_sm = load_font(11)

    d.rectangle([(0, 0), (w, 42)], fill=(10, 15, 26))
    d.text((12, 6), label, fill=(242, 246, 255), font=font_lbl)
    d.text((12, 25), stats_line, fill=(160, 184, 214), font=font_sm)

    # 19 points + orange N3 arrow
    for side_rest, side_disp in ((rest_l, state["L"]), (rest_r, state["R"])):
        for k in POINT_ORDER:
            rx = cx + side_rest[k][0] * scale
            ry = cy - side_rest[k][1] * scale
            px = rx + side_disp[k][0] * scale
            py = ry - side_disp[k][1] * scale
            if k == "N3":
                d.line([(rx, ry), (px, py)], fill=(255, 190, 90), width=2)
                d.ellipse([(px - 4, py - 4), (px + 4, py + 4)], fill=(249, 115, 22), outline=(255, 255, 255), width=1)
            else:
                d.ellipse([(px - 2, py - 2), (px + 2, py + 2)], fill=(255, 255, 255))

    # Bottom sparkline strip (shared vertical axis across all 4 conditions)
    y0 = h
    d.line([(0, y0), (w, y0)], fill=(38, 52, 82), width=1)
    nl_mm = state["L"]["N3"][1] * 1000.0
    d.text((12, y0 + 8), f"L N3 y: {nl_mm:+5.1f} mm", fill=(220, 232, 248), font=font_sm)
    d.text((12, y0 + 26), f"range: {max(n3_trace)-min(n3_trace):.1f} mm", fill=(155, 180, 212), font=font_sm)
    d.text((12, y0 + 44), f"t = {state['t']:.3f} s", fill=(135, 160, 192), font=font_sm)

    sp_x, sp_y, sp_w, sp_h = 132, y0 + 12, w - 144, 56
    d.rectangle([(sp_x, sp_y), (sp_x + sp_w, sp_y + sp_h)], fill=(16, 24, 42), outline=(45, 62, 96), width=1)
    mid_y = sp_y + sp_h * 0.5
    d.line([(sp_x, mid_y), (sp_x + sp_w, mid_y)], fill=(45, 62, 96), width=1)
    pts = [
        (sp_x + 3 + (sp_w - 6) * i / (len(n3_trace) - 1), mid_y - (v / shared_amp) * (sp_h * 0.43))
        for i, v in enumerate(n3_trace)
    ]
    d.line(pts, fill=(96, 195, 255), width=2)
    cx_p, cy_p = pts[frame_idx]
    d.ellipse([(cx_p - 3, cy_p - 3), (cx_p + 3, cy_p + 3)], fill=(249, 115, 22), outline=(255, 255, 255), width=1)
    return tile


def main() -> None:
    volume = 400
    motion = "run"
    conditions = ["none", "bikini", "bra", "sports"]
    frames = 36
    tile_size = 380
    scale = 1120.0
    cx, cy = tile_size * 0.5, tile_size * 0.52

    fem_ref = load_fem_ref(volume, motion, "unseen")
    sims = {}
    for cond in conditions:
        rest_l, rest_r, states = simulate(motion, volume, cond, softness=1.0, damping=1.0, target_frames=frames)
        src_img = generate_sample_image(rest_l, rest_r, size=tile_size, scale=scale)
        src_arr = np.asarray(src_img, dtype=np.float32)
        wl, wr = build_weight_maps(tile_size, tile_size, rest_l, rest_r, cx, cy, scale)
        trace = [s["L"]["N3"][1] * 1000.0 for s in states]
        sims[cond] = (rest_l, rest_r, states, src_arr, wl, wr, trace)

    shared_amp = max(max(abs(v) for v in sims[c][6]) for c in conditions) * 1.15
    peak_2d = max(
        math.hypot(s[side][k][0], s[side][k][1]) * 1000.0
        for c in conditions for s in sims[c][2] for side in ("L", "R") for k in POINT_ORDER
    )
    max_mm = max(10.0, math.ceil(peak_2d / 5.0) * 5.0)

    tw, th = tile_size, tile_size + 82
    header_h = 56
    footer_h = 44
    W, H = tw * 2, header_h + th * 2 + footer_h
    font_h = load_font(18)
    font_sub = load_font(12)

    out_frames: list[Image.Image] = []
    for i in range(frames):
        canvas = Image.new("RGB", (W, H), (8, 12, 22))
        d = ImageDraw.Draw(canvas)
        d.text((18, 10), f"NatuPy Condition Comparison  —  {volume} mL / {motion}_unseen (shared 0–{max_mm:.0f} mm scale)", fill=(242, 246, 255), font=font_h)
        d.text((18, 34), "Synthetic wireframe contour grid  |  softness=1.0, damping=1.0, adult=True  |  Orange dot = N3 tip", fill=(160, 184, 214), font=font_sub)

        for idx, cond in enumerate(conditions):
            rest_l, rest_r, states, src_arr, wl, wr, trace = sims[cond]
            ref = fem_ref.get(cond)
            if ref:
                flag = "  [FEM doubtful*]" if ref["fem_quality"] != "ok" else ""
                stats = f"FEM {float(ref['fem_tip_range_mm']):.1f} -> Model {float(ref['model_tip_range_mm']):.1f} mm  |  RMSE {float(ref['rmse_19_points_mm']):.2f} mm{flag}"
            else:
                stats = f"Simulated tip range: {max(trace)-min(trace):.1f} mm"
            tile = render_tile(
                src_arr, wl, wr, rest_l, rest_r, states[i],
                cx, cy, scale, max_mm,
                f"Condition: {cond}", stats, trace, shared_amp, i,
            )
            px = (idx % 2) * tw
            py = header_h + (idx // 2) * th
            canvas.paste(tile, (px, py))

        # Shared colorbar footer
        cb_x, cb_y, cb_w, cb_h = 18, H - footer_h + 10, 320, 12
        grad = turbo_like(np.linspace(0.0, 1.0, cb_w))[None, :, :].repeat(cb_h, axis=0).astype(np.uint8)
        canvas.paste(Image.fromarray(grad), (cb_x, cb_y))
        d.rectangle([(cb_x, cb_y), (cb_x + cb_w, cb_y + cb_h)], outline=(100, 125, 160), width=1)
        d.text((cb_x, cb_y + 15), "0 mm", fill=(150, 170, 200), font=font_sub)
        d.text((cb_x + cb_w - 36, cb_y + 15), f"{max_mm:.0f} mm", fill=(150, 170, 200), font=font_sub)
        d.text((cb_x + cb_w + 20, cb_y - 1), "Shared 2D displacement scale across all 4 conditions", fill=(165, 185, 212), font=font_sub)
        d.text((cb_x + cb_w + 20, cb_y + 15), "*README flags sports-bra running FEM as doubtful", fill=(140, 162, 192), font=font_sub)
        out_frames.append(canvas)

    gif_path = OUT_DIR / "conditions_400ml_run.gif"
    out_frames[0].save(
        gif_path, save_all=True, append_images=out_frames[1:],
        duration=38, loop=0, optimize=True,
    )

    peak_idx = int(np.argmax(sims["none"][6]))
    peak_path = OUT_DIR / "conditions_400ml_peak.png"
    out_frames[peak_idx].save(peak_path)

    print(f"Saved GIF  : {gif_path} ({gif_path.stat().st_size / 1024:.1f} KB, {W}x{H}, {frames} frames)")
    print(f"Saved peak : {peak_path} (frame {peak_idx}, t={sims['none'][2][peak_idx]['t']:.3f} s)")
    for cond in conditions:
        trace = sims[cond][6]
        print(f"  {cond:7s}  L N3 range {max(trace)-min(trace):5.1f} mm  ({min(trace):+5.1f} to {max(trace):+5.1f} mm)")


if __name__ == "__main__":
    main()

"""Visual demo for NatuPy: warp any front-facing image with 19-point breast motion physics.

Usage:
    # Run with auto-generated scientific FEM-style grid image:
    python image_demo.py

    # Run with your own image:
    python image_demo.py --image path/to/character.png --output warped.gif

    # Adjust alignment, physics condition, and motion:
    python image_demo.py --image path/to/character.png --volume 635.07 --condition bra \
        --motion dance --softness 1.3 --damping 0.7 --center-x 0.5 --center-y 0.45 --scale 1800
"""
from __future__ import annotations

import argparse
import csv
import math
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from natupy import SwayModel

REPO_ROOT = Path(__file__).resolve().parent.parent / "NatuPy"
DEFAULT_RUN_CSV = REPO_ROOT / "validation" / "run_unseen.csv"
DEFAULT_DANCE_CSV = REPO_ROOT / "validation" / "dance.csv"

POINT_ORDER = [
    "T1", "T2",
    "U1", "U2", "U3", "U4", "U5",
    "M1", "M2", "M3", "M4", "M5",
    "N1", "N2", "N3", "N4", "N5",
    "B2", "B3",
]


def load_font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    for candidate in ("arial.ttf", "DejaVuSans.ttf", "segoeui.ttf"):
        try:
            return ImageFont.truetype(candidate, size)
        except OSError:
            continue
    return ImageFont.load_default()


def turbo_like(t: np.ndarray) -> np.ndarray:
    """Map [0, 1] scalar array to RGB [0, 255] matching a clean scientific blue->cyan->green->yellow->red ramp."""
    t = np.clip(t, 0.0, 1.0)
    stops = np.array([0.0, 0.2, 0.45, 0.7, 0.88, 1.0])
    colors = np.array([
        [38, 42, 118],
        [38, 130, 210],
        [32, 198, 170],
        [185, 224, 58],
        [245, 130, 32],
        [210, 32, 32],
    ], dtype=np.float32)
    out = np.zeros((*t.shape, 3), dtype=np.float32)
    for c in range(3):
        out[..., c] = np.interp(t, stops, colors[:, c])
    return out


def load_motion_csv(path: Path) -> list[tuple[float, list[float], float]]:
    rows = []
    with path.open(newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for r in reader:
            t = float(r["t"])
            drive = [
                float(r["fx"]), float(r["fy"]), float(r["fz"]),
                float(r["wx"]), float(r["wy"]), float(r["wz"]),
                float(r["ax"]), float(r["ay"]), float(r["az"]),
            ]
            arm = float(r.get("p", 0.0))
            rows.append((t, drive, arm))
    return rows


def generate_bounce_motion(fps: int = 120, hz: float = 2.5) -> list[tuple[float, list[float], float]]:
    from natupy import arm_swing, drive_from_poses
    frames = int(round(fps / hz))
    positions, rotations = [], []
    for i in range(frames):
        a = 2 * math.pi * i / frames
        yaw = 0.14 * math.sin(a)
        positions.append((0.0, 1.19 + 0.045 * math.cos(a), 0.0))
        rotations.append([
            [math.cos(yaw), 0.0, math.sin(yaw)],
            [0.0, 1.0, 0.0],
            [-math.sin(yaw), 0.0, math.cos(yaw)],
        ])
    drives = drive_from_poses(positions, rotations, fps, loop=True)
    return [
        (i / fps, drives[i], arm_swing(25 * math.sin(2 * math.pi * i / frames), -25 * math.sin(2 * math.pi * i / frames)))
        for i in range(frames)
    ]


def simulate(
    motion: str,
    volume: float,
    condition: str,
    softness: float,
    damping: float,
    warmup_laps: int = 3,
    target_frames: int = 36,
) -> tuple[dict[str, tuple[float, float, float]], dict[str, tuple[float, float, float]], list[dict]]:
    if motion == "run":
        rows = load_motion_csv(DEFAULT_RUN_CSV)
        period = rows[-1][0] - rows[0][0] + (rows[1][0] - rows[0][0])
    elif motion == "dance":
        rows = load_motion_csv(DEFAULT_DANCE_CSV)
        warmup_laps = 0
        period = rows[-1][0] - rows[0][0]
    else:
        rows = generate_bounce_motion(fps=120, hz=2.5)
        period = rows[-1][0] - rows[0][0] + (rows[1][0] - rows[0][0])

    left = SwayModel(volume, condition, adult=True, side="L", softness=softness, damping=damping)
    right = SwayModel(volume, condition, adult=True, side="R", softness=softness, damping=damping)

    def run_pass(record: bool) -> list[dict]:
        out = []
        prev_t = rows[0][0]
        # Start dt from first step so we advance consistently on loop wrap
        first_dt = (rows[1][0] - rows[0][0]) if len(rows) > 1 else 1 / 60
        for idx, (t, drive, arm) in enumerate(rows):
            dt = first_dt if idx == 0 else max(1e-4, t - prev_t)
            prev_t = t
            dl = left.step(dt, drive, arm)
            dr = right.step(dt, drive, arm)
            if record:
                out.append({"t": t, "L": dl, "R": dr, "arm": arm})
        return out

    for _ in range(warmup_laps):
        run_pass(record=False)
    full = run_pass(record=True)

    # Subsample evenly to target_frames for compact, smooth GIF output
    if len(full) > target_frames:
        indices = np.linspace(0, len(full) - 1, target_frames, dtype=int)
        sampled = [full[i] for i in indices]
    else:
        sampled = full
    return dict(left.rest), dict(right.rest), sampled


def generate_sample_image(
    rest_l: dict[str, tuple[float, float, float]],
    rest_r: dict[str, tuple[float, float, float]],
    size: int = 560,
    scale: float = 1650.0,
) -> Image.Image:
    """Create a clean, scientific wireframe contour grid image aligned to NatuPy's rest points."""
    cx, cy = size * 0.5, size * 0.52
    img = Image.new("RGB", (size, size), (12, 18, 32))
    draw = ImageDraw.Draw(img)

    # Subtle background reference grid
    step = 28
    for x in range(0, size, step):
        draw.line([(x, 0), (x, size)], fill=(22, 32, 54), width=1)
    for y in range(0, size, step):
        draw.line([(0, y), (size, y)], fill=(22, 32, 54), width=1)

    # Build a smooth shaded heightfield (two symmetric domes centered at N3) so warping is vividly visible
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)
    nl = rest_l["N3"]
    nr = rest_r["N3"]
    pl = (cx + nl[0] * scale, cy - nl[1] * scale)
    pr = (cx + nr[0] * scale, cy - nr[1] * scale)
    sigma = 0.068 * scale

    hl = np.exp(-0.5 * (((xx - pl[0]) / sigma) ** 2 + ((yy - pl[1]) / sigma) ** 2))
    hr = np.exp(-0.5 * (((xx - pr[0]) / sigma) ** 2 + ((yy - pr[1]) / sigma) ** 2))
    torso = np.exp(-0.5 * (((xx - cx) / (size * 0.37)) ** 2 + ((yy - (cy - 10)) / (size * 0.36)) ** 2))
    h = np.clip(0.32 * torso + 0.95 * np.maximum(hl, hr), 0.0, 1.2)

    # Surface shading from height gradient
    gy, gx = np.gradient(h)
    nx, ny, nz = -gx * 16.0, -gy * 16.0, np.ones_like(h)
    inv_norm = 1.0 / np.sqrt(nx * nx + ny * ny + nz * nz)
    nx, ny, nz = nx * inv_norm, ny * inv_norm, nz * inv_norm
    light = np.array([-0.35, -0.45, 0.82], dtype=np.float32)
    light /= np.linalg.norm(light)
    diff = np.clip(nx * light[0] + ny * light[1] + nz * light[2], 0.0, 1.0)

    # Soft mask for torso silhouette
    mask = np.clip((torso - 0.16) / 0.18, 0.0, 1.0)

    base = np.array(img, dtype=np.float32)
    col_low = np.array([32, 54, 96], dtype=np.float32)
    col_hi = np.array([96, 152, 224], dtype=np.float32)
    shade = (0.35 + 0.65 * diff)[..., None] * (col_low + (col_hi - col_low) * np.clip(h, 0, 1)[..., None])

    # Crisp wireframe lines embedded into the texture itself so they deform naturally with the physics
    grid_mask = np.zeros((size, size), dtype=np.float32)
    g_step = 18
    x_dist = np.minimum(xx % g_step, g_step - (xx % g_step))
    y_dist = np.minimum(yy % g_step, g_step - (yy % g_step))
    grid_line = np.clip(1.0 - np.minimum(x_dist, y_dist) / 1.15, 0.0, 1.0)
    # Concentric contour rings around each hemisphere
    ring_phase = (h * 9.0) % 1.0
    ring_line = np.clip(1.0 - np.minimum(ring_phase, 1.0 - ring_phase) / 0.08, 0.0, 1.0) * 0.55
    wire = np.maximum(grid_line * 0.72, ring_line)
    wire_color = np.array([210, 232, 255], dtype=np.float32)
    textured = shade * (1.0 - wire[..., None] * 0.65) + wire_color * (wire[..., None] * 0.65)

    comp = base * (1.0 - mask[..., None]) + textured * mask[..., None]
    out = Image.fromarray(np.clip(comp, 0, 255).astype(np.uint8), mode="RGB")

    d = ImageDraw.Draw(out)
    # Midline axis guide (thorax x = 0)
    d.line([(cx, 54), (cx, size - 16)], fill=(120, 150, 195), width=1)
    font = load_font(12)
    def label_pill(x: float, y: float, text: str, fill: tuple[int, int, int]) -> None:
        bbox = d.textbbox((x, y), text, font=font)
        d.rectangle([(bbox[0] - 4, bbox[1] - 2), (bbox[2] + 4, bbox[3] + 2)], fill=(14, 22, 38))
        d.text((x, y), text, fill=fill, font=font)
    label_pill(cx + 8, 60, "midline (x = 0)", (170, 198, 232))
    label_pill(pl[0] - 34, cy + scale * 0.098, "LEFT (+x)", (180, 212, 248))
    label_pill(pr[0] - 36, cy + scale * 0.098, "RIGHT (-x)", (180, 212, 248))
    return out


def build_weight_maps(
    h: int,
    w: int,
    rest_l: dict[str, tuple[float, float, float]],
    rest_r: dict[str, tuple[float, float, float]],
    cx: float,
    cy: float,
    scale: float,
    spread_m: float = 0.026,
    reach_m: float = 0.060,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute per-pixel Gaussian RBF weight maps for the 19 left and 19 right NatuPy points.

    Mirrors the vertex_weights() formula in examples/character.py.
    """
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)

    def side_weights(rest: dict[str, tuple[float, float, float]]) -> np.ndarray:
        pts_px = np.array([[cx + rest[k][0] * scale, cy - rest[k][1] * scale] for k in POINT_ORDER], dtype=np.float32)
        dx = (xx[..., None] - pts_px[None, None, :, 0]) / scale
        dy = (yy[..., None] - pts_px[None, None, :, 1]) / scale
        dist = np.sqrt(dx * dx + dy * dy)
        w_raw = np.exp(-0.5 * (dist / spread_m) ** 2)
        min_d = np.min(dist, axis=-1)
        q = np.clip(1.0 - min_d / reach_m, 0.0, 1.0)
        fade = q * q * (3.0 - 2.0 * q)
        total = np.sum(w_raw, axis=-1, keepdims=True)
        total = np.where(total > 1e-8, total, 1.0)
        return (w_raw / total) * fade[..., None]

    return side_weights(rest_l), side_weights(rest_r)


def bilinear_sample(img: np.ndarray, sx: np.ndarray, sy: np.ndarray) -> np.ndarray:
    h, w, c = img.shape
    sx = np.clip(sx, 0.0, w - 1.001)
    sy = np.clip(sy, 0.0, h - 1.001)
    x0 = np.floor(sx).astype(np.int32)
    y0 = np.floor(sy).astype(np.int32)
    x1 = np.minimum(x0 + 1, w - 1)
    y1 = np.minimum(y0 + 1, h - 1)
    fx = (sx - x0)[..., None]
    fy = (sy - y0)[..., None]
    top = img[y0, x0] * (1.0 - fx) + img[y0, x1] * fx
    bot = img[y1, x0] * (1.0 - fx) + img[y1, x1] * fx
    return top * (1.0 - fy) + bot * fy


def render_frame(
    src_arr: np.ndarray,
    wl: np.ndarray,
    wr: np.ndarray,
    rest_l: dict[str, tuple[float, float, float]],
    rest_r: dict[str, tuple[float, float, float]],
    state: dict,
    cx: float,
    cy: float,
    scale: float,
    gain: float,
    max_mm: float,
    overlay: bool,
    title: str,
    subtitle: str,
    n3_trace_mm: list[float],
    frame_idx: int,
) -> Image.Image:
    h, w, _ = src_arr.shape
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)

    dl_vec = np.array([[state["L"][k][0] * scale * gain, -state["L"][k][1] * scale * gain] for k in POINT_ORDER], dtype=np.float32)
    dr_vec = np.array([[state["R"][k][0] * scale * gain, -state["R"][k][1] * scale * gain] for k in POINT_ORDER], dtype=np.float32)

    # Forward displacement field in pixels (H, W, 2)
    disp = np.tensordot(wl, dl_vec, axes=([2], [0])) + np.tensordot(wr, dr_vec, axes=([2], [0]))

    # Fixed-point refinement for accurate backward warp: src = dst - disp(src)
    sx = xx - disp[..., 0]
    sy = yy - disp[..., 1]
    sx_i = np.clip(np.round(sx).astype(np.int32), 0, w - 1)
    sy_i = np.clip(np.round(sy).astype(np.int32), 0, h - 1)
    disp_ref = disp[sy_i, sx_i]
    warped = bilinear_sample(src_arr, xx - disp_ref[..., 0], yy - disp_ref[..., 1])

    # Optional translucent displacement magnitude contour overlay (in physical mm, independent of gain)
    disp_mm = np.sqrt(disp_ref[..., 0] ** 2 + disp_ref[..., 1] ** 2) / (scale * gain) * 1000.0
    if overlay:
        norm = np.clip(disp_mm / max_mm, 0.0, 1.0)
        heat = turbo_like(norm)
        alpha = np.clip((norm - 0.04) / 0.25, 0.0, 1.0) * 0.42
        warped = warped * (1.0 - alpha[..., None]) + heat * alpha[..., None]

    # Compose canvas with bottom dashboard panel for sparkline + colorbar
    panel_h = 112
    canvas = Image.new("RGB", (w, h + panel_h), (10, 15, 26))
    canvas.paste(Image.fromarray(np.clip(warped, 0, 255).astype(np.uint8)), (0, 0))
    draw = ImageDraw.Draw(canvas)

    font_title = load_font(17)
    font_sub = load_font(12)
    font_sm = load_font(11)

    # Top HUD text
    draw.rectangle([(0, 0), (w, 50)], fill=(10, 15, 26))
    draw.text((16, 9), title, fill=(242, 246, 255), font=font_title)
    draw.text((16, 30), subtitle, fill=(160, 182, 212), font=font_sub)

    if overlay:
        # Draw the 19 tracked points on both sides (white dots, orange N3 tip + vector arrow)
        for side_rest, side_disp in ((rest_l, state["L"]), (rest_r, state["R"])):
            for k in POINT_ORDER:
                rx = cx + side_rest[k][0] * scale
                ry = cy - side_rest[k][1] * scale
                px = rx + side_disp[k][0] * scale * gain
                py = ry - side_disp[k][1] * scale * gain
                if k == "N3":
                    draw.line([(rx, ry), (px, py)], fill=(255, 190, 90), width=2)
                    draw.ellipse([(px - 5, py - 5), (px + 5, py + 5)], fill=(249, 115, 22), outline=(255, 255, 255), width=2)
                else:
                    draw.ellipse([(px - 3, py - 3), (px + 3, py + 3)], fill=(255, 255, 255), outline=(15, 23, 42), width=1)

    # Bottom dashboard panel: colorbar on left, live N3 vertical displacement sparkline on right
    y0 = h
    draw.line([(0, y0), (w, y0)], fill=(38, 52, 82), width=1)

    # Colorbar
    cb_x, cb_y, cb_w, cb_h = 18, y0 + 28, int(w * 0.42), 12
    grad = turbo_like(np.linspace(0.0, 1.0, cb_w))[None, :, :].repeat(cb_h, axis=0).astype(np.uint8)
    canvas.paste(Image.fromarray(grad), (cb_x, cb_y))
    draw.rectangle([(cb_x, cb_y), (cb_x + cb_w, cb_y + cb_h)], outline=(100, 125, 160), width=1)
    draw.text((cb_x, y0 + 10), "In-plane disp. (mm)", fill=(205, 220, 240), font=font_sm)
    draw.text((cb_x, cb_y + cb_h + 4), "0", fill=(150, 170, 200), font=font_sm)
    draw.text((cb_x + cb_w - 28, cb_y + cb_h + 4), f"{max_mm:.0f} mm", fill=(150, 170, 200), font=font_sm)

    nl_mm = state["L"]["N3"][1] * 1000.0
    nr_mm = state["R"]["N3"][1] * 1000.0
    draw.text((cb_x, y0 + 62), f"t = {state['t']:.3f} s", fill=(185, 204, 232), font=font_sm)
    draw.text((cb_x, y0 + 79), f"N3 y: L {nl_mm:+5.1f}  R {nr_mm:+5.1f} mm", fill=(226, 236, 250), font=font_sm)

    # Sparkline for N3 vertical displacement
    sp_x, sp_y, sp_w, sp_h = int(w * 0.50), y0 + 24, w - int(w * 0.50) - 18, 62
    draw.rectangle([(sp_x, sp_y), (sp_x + sp_w, sp_y + sp_h)], fill=(16, 24, 42), outline=(45, 62, 96), width=1)
    mid_y = sp_y + sp_h * 0.5
    draw.line([(sp_x, mid_y), (sp_x + sp_w, mid_y)], fill=(45, 62, 96), width=1)
    if len(n3_trace_mm) > 1:
        amp = max(10.0, max(abs(v) for v in n3_trace_mm) * 1.15)
        pts = [
            (
                sp_x + 4 + (sp_w - 8) * i / (len(n3_trace_mm) - 1),
                mid_y - (v / amp) * (sp_h * 0.42),
            )
            for i, v in enumerate(n3_trace_mm)
        ]
        draw.line(pts, fill=(96, 195, 255), width=2)
        cx_p, cy_p = pts[frame_idx]
        draw.ellipse([(cx_p - 4, cy_p - 4), (cx_p + 4, cy_p + 4)], fill=(249, 115, 22), outline=(255, 255, 255), width=1)
    draw.text((sp_x, y0 + 8), "Left N3 vertical sway (cycle)", fill=(180, 200, 228), font=font_sm)

    return canvas


def main() -> None:
    parser = argparse.ArgumentParser(description="Warp an image using NatuPy 19-point physics.")
    parser.add_argument("--image", type=Path, default=None, help="Input front-facing image path (optional; generates a FEM-style grid if omitted).")
    parser.add_argument("--output", type=Path, default=Path(__file__).parent / "demo.gif", help="Output animated GIF path.")
    parser.add_argument("--preview", type=Path, default=Path(__file__).parent / "preview_frames.png", help="Output 4-frame keyframe contact sheet PNG.")
    parser.add_argument("--volume", type=float, default=400, help="Breast volume in mL (100, 200, 300, 400, 534.21, 635.07, 743.54, 859.93, 984.55).")
    parser.add_argument("--condition", choices=["none", "bra", "sports", "bikini"], default="none", help="Support condition.")
    parser.add_argument("--motion", choices=["run", "dance", "bounce"], default="run", help="Thorax motion profile.")
    parser.add_argument("--softness", type=float, default=1.0, help="Sway softness (1.0 to 2.0).")
    parser.add_argument("--damping", type=float, default=1.0, help="Damping factor (0.25 to 1.0).")
    parser.add_argument("--scale", type=float, default=None, help="Pixels per metre mapping NatuPy coordinates onto the image.")
    parser.add_argument("--center-x", type=float, default=0.5, help="Horizontal chest midline (0..1 fraction of image width).")
    parser.add_argument("--center-y", type=float, default=0.52, help="Vertical N3 level (0..1 fraction of image height).")
    parser.add_argument("--gain", type=float, default=1.0, help="Visual exaggeration factor for warping (1.0 = physical).")
    parser.add_argument("--frames", type=int, default=36, help="Number of frames in the output GIF.")
    parser.add_argument("--no-overlay", action="store_true", help="Disable heatmap & 19-point overlay (pure image warp).")
    parser.add_argument("--max-size", type=int, default=640, help="Resize longest edge of custom input images to at most this many pixels.")
    args = parser.parse_args()

    rest_l, rest_r, states = simulate(
        motion=args.motion,
        volume=args.volume,
        condition=args.condition,
        softness=args.softness,
        damping=args.damping,
        target_frames=args.frames,
    )

    if args.image is not None:
        raw = Image.open(args.image).convert("RGB")
        if max(raw.size) > args.max_size:
            raw.thumbnail((args.max_size, args.max_size), Image.Resampling.LANCZOS)
        src_img = raw
        src_label = args.image.name
    else:
        size = 560
        scale_default = args.scale if args.scale is not None else 1650.0
        src_img = generate_sample_image(rest_l, rest_r, size=size, scale=scale_default)
        sample_path = Path(__file__).parent / "sample_grid.png"
        src_img.save(sample_path)
        src_label = sample_path.name

    src_arr = np.asarray(src_img, dtype=np.float32)
    h, w, _ = src_arr.shape
    cx = w * args.center_x
    cy = h * args.center_y
    scale = args.scale if args.scale is not None else (w * 2.95)

    wl, wr = build_weight_maps(h, w, rest_l, rest_r, cx, cy, scale)

    n3_trace = [s["L"]["N3"][1] * 1000.0 for s in states]
    # Scale colorbar sensibly to the simulated peak in-plane (x, y) displacement
    peak_mm = max(
        math.hypot(s[side][k][0], s[side][k][1]) * 1000.0
        for s in states for side in ("L", "R") for k in POINT_ORDER
    )
    max_mm = max(10.0, math.ceil(peak_mm / 5.0) * 5.0)

    title = f"NatuPy Image Warp Demo  —  {args.volume:g} mL / {args.condition} / {args.motion}"
    subtitle = f"Source: {src_label}  |  softness={args.softness:g}, damping={args.damping:g}, gain={args.gain:g}x, adult=True"

    rendered: list[Image.Image] = []
    for i, s in enumerate(states):
        rendered.append(render_frame(
            src_arr=src_arr,
            wl=wl,
            wr=wr,
            rest_l=rest_l,
            rest_r=rest_r,
            state=s,
            cx=cx,
            cy=cy,
            scale=scale,
            gain=args.gain,
            max_mm=max_mm,
            overlay=not args.no_overlay,
            title=title,
            subtitle=subtitle,
            n3_trace_mm=n3_trace,
            frame_idx=i,
        ))

    args.output.parent.mkdir(parents=True, exist_ok=True)
    duration_ms = 35 if args.motion == "run" else 55
    rendered[0].save(
        args.output,
        save_all=True,
        append_images=rendered[1:],
        duration=duration_ms,
        loop=0,
        optimize=True,
    )

    # Save a 4-frame contact sheet showing max up, neutral, max down, and rebound
    idx_up = int(np.argmax(n3_trace))
    idx_dn = int(np.argmin(n3_trace))
    picks = sorted({0, idx_up, idx_dn, len(rendered) // 2})
    while len(picks) < 4:
        picks.append((picks[-1] + len(rendered) // 4) % len(rendered))
    picks = picks[:4]
    fw, fh = rendered[0].size
    sheet = Image.new("RGB", (fw * 2, fh * 2), (10, 15, 26))
    for k, pi in enumerate(picks):
        sheet.paste(rendered[pi], ((k % 2) * fw, (k // 2) * fh))
    sheet.thumbnail((1400, 1600), Image.Resampling.LANCZOS)
    sheet.save(args.preview)

    print(f"Input image : {src_label} ({w}x{h})")
    print(f"Frames      : {len(rendered)} ({duration_ms} ms/frame)")
    print(f"Peak disp   : {peak_mm:.1f} mm (N3 y range: {min(n3_trace):+.1f} to {max(n3_trace):+.1f} mm)")
    print(f"Saved GIF   : {args.output}")
    print(f"Saved sheet : {args.preview}")


if __name__ == "__main__":
    main()

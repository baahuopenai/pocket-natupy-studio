"""Pocket NatuPy Studio — Local web GUI combining NatuPy + Pocket Avatar.

- Physics Motion Lab (default, 0 MB downloads, 60 fps WebGL):
    NatuPy 19-point FEM-fitted secondary motion + Pocket Avatar Stand
    breathing/weight-shift kinematics + GROUNDS studio backdrops + GIF/PNG/CSV export.
- Live Talking Avatar tab (served from ../pocket-avatar/dist/pocket-avatar.js):
    Real Pocket Avatar web component (characters, half/whole body, 41 voices,
    31 languages, MP4 filming) bridged to NatuPy live telemetry.

Run:
    python c:\\Users\\karti\\Downloads\\natphy\\gui_app\\app.py --open
"""
from __future__ import annotations

import argparse
import base64
import csv
import io
import json
import math
import mimetypes
import sys
import threading
import webbrowser
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw

APP_DIR = Path(__file__).resolve().parent
STATIC_DIR = APP_DIR / "static"
ROOT_DIR = APP_DIR.parent
VISUAL_DEMO_DIR = ROOT_DIR / "visual_demo"
NATUPY_REPO = ROOT_DIR / "NatuPy"
VALIDATION_DIR = NATUPY_REPO / "validation"
POCKET_DIST_DIR = (ROOT_DIR / "pocket-avatar" / "dist").resolve()
NATUPY_DATA_DIR = (ROOT_DIR / "pocket-avatar" / "src" / "photo" / "natupy-data").resolve()
MEDIAPIPE_DIR = (ROOT_DIR / "pocket-avatar" / "node_modules" / "@mediapipe" / "tasks-vision").resolve()
MODELS_DIR = (APP_DIR / "models").resolve()
CONTINUUM_DIR = (ROOT_DIR / "continuum-grasp").resolve()

sys.path.insert(0, str(VISUAL_DEMO_DIR))
from image_demo import (  # noqa: E402
    POINT_ORDER,
    bilinear_sample,
    build_weight_maps,
    generate_bounce_motion,
    load_font,
    load_motion_csv,
    turbo_like,
)
from natupy import SwayModel, arm_swing, drive_from_poses  # noqa: E402

VOLUMES = [
    {"ml": 100, "mass_g": 94, "cup_70": "≤ A", "cup_65": "AA–A"},
    {"ml": 200, "mass_g": 187, "cup_70": "A", "cup_65": "A–B"},
    {"ml": 300, "mass_g": 281, "cup_70": "B", "cup_65": "C"},
    {"ml": 400, "mass_g": 374, "cup_70": "C", "cup_65": "D"},
    {"ml": 534.21, "mass_g": 499, "cup_70": "D–E", "cup_65": "E–F"},
    {"ml": 635.07, "mass_g": 594, "cup_70": "E", "cup_65": "F"},
    {"ml": 743.54, "mass_g": 695, "cup_70": "F", "cup_65": "G"},
    {"ml": 859.93, "mass_g": 804, "cup_70": "G", "cup_65": "H"},
    {"ml": 984.55, "mass_g": 921, "cup_70": "H", "cup_65": "I"},
]

CONDITIONS = ["none", "bra", "sports", "bikini"]

# Backdrops adapted directly from pocket-avatar/src/scene.ts (Apache 2.0)
GROUNDS = [
    {"id": "photo", "name": "From the photo"},
    {"id": "off", "name": "Transparent"},
    {"id": "white", "name": "White", "inner": "#ffffff", "outer": "#f1f2f4"},
    {"id": "grey", "name": "Studio", "inner": "#d9dbe0", "outer": "#8d929c"},
    {"id": "night", "name": "Night", "inner": "#33528f", "outer": "#0c1330"},
    {"id": "warm", "name": "Sunset", "inner": "#ffc48a", "outer": "#d9586b"},
    {"id": "mint", "name": "Mint", "inner": "#c9f2de", "outer": "#57a58c"},
    {"id": "green", "name": "Green screen", "inner": "#00b140", "outer": "#00b140"},
]

MOTIONS = [
    {"id": "run_unseen", "label": "Run (unseen)", "desc": "Validation running cycle (166.5 fps)"},
    {"id": "run_fitted", "label": "Run (fitted)", "desc": "Training running cycle (166.5 fps)"},
    {"id": "walk_sway", "label": "Walk + Body Sway", "desc": "Coupled Pocket Avatar torso + NatuPy physics (1.8 Hz)"},
    {"id": "idle_stand", "label": "Stand Breathing", "desc": "Pocket Avatar Stand breathing & weight shift"},
    {"id": "talking", "label": "Talking Gesture", "desc": "Conversational breathing, nods & gentle sway"},
    {"id": "dance", "label": "Dance", "desc": "Gentle dance sequence (166 fps)"},
    {"id": "bounce", "label": "Bounce (procedural)", "desc": "Synthetic 2.5 Hz vertical bounce + twist"},
    {"id": "custom", "label": "Custom CSV", "desc": "Upload your own thorax drive CSV"},
]

PRESETS = {
    "cg_mannequin": {
        "label": "3D CG Mannequin (fictional)",
        "file": VISUAL_DEMO_DIR / "fictional_avatar.jpg",
        "cx": 0.5,
        "cy": 0.505,
        "scale_rel": 1.065,
    },
    "contour_grid": {
        "label": "Contour Grid (FEM style)",
        "file": VISUAL_DEMO_DIR / "sample_grid.png",
        "cx": 0.5,
        "cy": 0.52,
        "scale_rel": 2.95,
    },
}

MIME_OVERRIDES = {
    ".js": "text/javascript; charset=utf-8",
    ".mjs": "text/javascript; charset=utf-8",
    ".wasm": "application/wasm",
    ".json": "application/json; charset=utf-8",
    ".css": "text/css; charset=utf-8",
    ".svg": "image/svg+xml",
    ".webp": "image/webp",
}


def load_results_table() -> dict[tuple[float, str, str, str], dict[str, str]]:
    out = {}
    p = VALIDATION_DIR / "results.csv"
    if not p.exists():
        return out
    with p.open(newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            out[(float(r["volume_ml"]), r["condition"], r["motion"], r["role"])] = r
    return out


RESULTS_TABLE = load_results_table()


def lookup_benchmark(volume: float, condition: str, motion_id: str) -> dict[str, Any] | None:
    key_map = {
        "run_unseen": (float(volume), condition, "run", "unseen"),
        "run_fitted": (float(volume), condition, "run", "fitted"),
    }
    if motion_id in key_map and key_map[motion_id] in RESULTS_TABLE:
        r = RESULTS_TABLE[key_map[motion_id]]
    elif motion_id == "dance":
        r = None
        for role in ("unseen", "fitted", "development"):
            k = (float(volume), condition, "dance", role)
            if k in RESULTS_TABLE:
                r = RESULTS_TABLE[k]
                break
    else:
        r = None
    if not r:
        return None
    return {
        "role": r["role"],
        "fem_tip_range_mm": float(r["fem_tip_range_mm"]),
        "model_tip_range_mm": float(r["model_tip_range_mm"]),
        "rmse_19_points_mm": float(r["rmse_19_points_mm"]),
        "fem_quality": r["fem_quality"],
    }


def _rot_z(ang: float) -> list[list[float]]:
    c, s = math.cos(ang), math.sin(ang)
    return [[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]]


def _rot_yz(yaw: float, roll: float) -> list[list[float]]:
    cy, sy = math.cos(yaw), math.sin(yaw)
    cr, sr = math.cos(roll), math.sin(roll)
    return [
        [cy * cr, -cy * sr, sy],
        [sr, cr, 0.0],
        [-sy * cr, sy * sr, cy],
    ]


def generate_stand_motion(fps: int = 60, period_s: float = 8.0) -> tuple[list[tuple[float, list[float], float]], list[dict[str, float]]]:
    """Pocket Avatar Stand breathing + weight-shift thorax kinematics -> NatuPy drives.

    Mirrors the spring/breathing equations in pocket-avatar/src/photo/stand.ts
    made smoothly periodic so animation loops seamlessly.
    """
    frames = int(round(fps * period_s))
    wide, tall = 0.34, 0.48
    omega = 2.0 * math.pi / period_s
    positions, rotations, body = [], [], []
    arms = []
    for i in range(frames):
        t = i / fps
        # Breathing (2 full breaths per 8 s) + smooth weight shift + counter-tilt
        air = 0.5 - 0.5 * math.cos(2.0 * omega * t)
        s = 0.58 * math.sin(omega * t) + 0.16 * math.sin(2.0 * omega * t + 0.6)
        late = 0.58 * math.sin(omega * t - 0.35) + 0.12 * math.sin(2.0 * omega * t + 0.25)

        h2_x = 0.085 * wide * s
        h2_y = 0.012 * wide * abs(s)
        bow = (-0.05 * wide * s + 0.02 * wide * late) / tall
        c2_x = h2_x - tall * math.sin(bow)
        c2_y = 1.19 + h2_y + tall * (math.cos(bow) - 1.0) - 0.013 * wide * air
        back = -0.026 * late + 0.004 * math.sin(omega * t)
        yaw = 0.025 * math.sin(omega * t + 0.4)
        breath = 1.0 + 0.009 * air

        positions.append((c2_x, c2_y, 0.0))
        rotations.append(_rot_yz(yaw, -back))
        arms.append(arm_swing(5.0 * s, -5.0 * s))
        body.append({
            "tx": round(c2_x, 6),
            "ty": round(c2_y - 1.19, 6),
            "rot": round(-back, 6),
            "breath": round(breath, 6),
        })

    drives = drive_from_poses(positions, rotations, fps, loop=True)
    rows = [(i / fps, drives[i], arms[i]) for i in range(frames)]
    return rows, body


def generate_talking_motion(fps: int = 60, period_s: float = 6.0) -> tuple[list[tuple[float, list[float], float]], list[dict[str, float]]]:
    """Conversational breathing, emphasis bounces, gentle shoulder sway -> NatuPy drives."""
    frames = int(round(fps * period_s))
    omega = 2.0 * math.pi / period_s
    positions, rotations, body, arms = [], [], [], []
    for i in range(frames):
        t = i / fps
        air = 0.5 - 0.5 * math.cos(2.0 * omega * t)
        emphasis = 0.5 + 0.5 * math.sin(5.0 * omega * t)
        tx = 0.011 * math.sin(omega * t) + 0.004 * math.sin(3.0 * omega * t + 0.4)
        ty = -0.005 * air + 0.006 * emphasis * math.sin(7.0 * omega * t)
        roll = 0.022 * math.sin(omega * t + 0.3) + 0.009 * math.sin(4.0 * omega * t)
        yaw = 0.055 * math.sin(2.0 * omega * t + 0.5)
        breath = 1.0 + 0.014 * air + 0.005 * emphasis
        positions.append((tx, 1.19 + ty, 0.0))
        rotations.append(_rot_yz(yaw, roll))
        arms.append(arm_swing(10.0 * math.sin(2.0 * omega * t), -10.0 * math.sin(2.0 * omega * t + 0.4)))
        body.append({"tx": round(tx, 6), "ty": round(ty, 6), "rot": round(roll, 6), "breath": round(breath, 6)})
    drives = drive_from_poses(positions, rotations, fps, loop=True)
    return [(i / fps, drives[i], arms[i]) for i in range(frames)], body


def generate_walk_sway_motion(fps: int = 120, hz: float = 1.8) -> tuple[list[tuple[float, list[float], float]], list[dict[str, float]]]:
    """Energetic coupled walking cycle: whole-body bounce/sway/counter-twist + NatuPy secondary motion."""
    period_s = 1.0 / (hz * 0.5)  # 2 steps per full left-right cycle
    frames = int(round(fps * period_s))
    positions, rotations, body, arms = [], [], [], []
    for i in range(frames):
        a = 2.0 * math.pi * i / frames
        # Vertical bounce twice per full L-R stride; lateral sway & yaw once per stride
        tx = 0.016 * math.sin(a)
        ty = 0.028 * math.cos(2.0 * a)
        roll = 0.032 * math.sin(a - 0.25)
        yaw = 0.13 * math.sin(a)
        breath = 1.0 + 0.008 * (0.5 + 0.5 * math.sin(a * 0.5))
        positions.append((tx, 1.19 + ty, 0.0))
        rotations.append(_rot_yz(yaw, roll))
        arms.append(arm_swing(24.0 * math.sin(a), -24.0 * math.sin(a)))
        body.append({
            "tx": round(tx, 6),
            "ty": round(ty, 6),
            "rot": round(roll, 6),
            "breath": round(breath, 6),
        })
    drives = drive_from_poses(positions, rotations, fps, loop=True)
    rows = [(i / fps, drives[i], arms[i]) for i in range(frames)]
    return rows, body


def parse_custom_csv(text: str) -> list[tuple[float, list[float], float]]:
    rows = []
    reader = csv.DictReader(io.StringIO(text.strip()))
    required = {"t", "fx", "fy", "fz", "wx", "wy", "wz", "ax", "ay", "az"}
    if not reader.fieldnames or not required.issubset({c.strip() for c in reader.fieldnames}):
        raise ValueError(f"CSV must contain columns: {', '.join(sorted(required))} (optional: p)")
    for r in reader:
        t = float(r["t"])
        drive = [
            float(r["fx"]), float(r["fy"]), float(r["fz"]),
            float(r["wx"]), float(r["wy"]), float(r["wz"]),
            float(r["ax"]), float(r["ay"]), float(r["az"]),
        ]
        arm = float(r.get("p") or 0.0)
        rows.append((t, drive, arm))
    if len(rows) < 2:
        raise ValueError("Custom CSV must have at least 2 rows.")
    return rows


def run_simulation(params: dict[str, Any]) -> dict[str, Any]:
    if not params.get("adult"):
        raise ValueError("adult=True confirmation is required by NatuPy.")

    volume = float(params.get("volume", 400))
    condition = str(params.get("condition", "bra"))
    motion_id = str(params.get("motion", "run_unseen"))
    softness = max(1.0, min(2.0, float(params.get("softness", 1.0))))
    damping = max(0.25, min(1.0, float(params.get("damping", 1.0))))
    arm_mode = str(params.get("arm_mode", "motion"))
    arm_fixed = max(-1.0, min(1.0, float(params.get("arm_fixed", 0.0))))
    target_frames = int(params.get("frames", 48))
    full_rate = bool(params.get("full_rate", False))
    if not full_rate:
        target_frames = max(8, min(180, target_frames))
    warmup_laps = 3
    body_track: list[dict[str, float]] | None = None

    if motion_id == "run_unseen":
        rows = load_motion_csv(VALIDATION_DIR / "run_unseen.csv")
    elif motion_id == "run_fitted":
        rows = load_motion_csv(VALIDATION_DIR / "run_fitted.csv")
    elif motion_id == "walk_sway":
        rows, body_track = generate_walk_sway_motion(fps=120, hz=1.8)
    elif motion_id == "idle_stand":
        rows, body_track = generate_stand_motion(fps=60, period_s=8.0)
        warmup_laps = 2
    elif motion_id == "talking":
        rows, body_track = generate_talking_motion(fps=60, period_s=6.0)
        warmup_laps = 2
    elif motion_id == "dance":
        rows = load_motion_csv(VALIDATION_DIR / "dance.csv")
        warmup_laps = 0
    elif motion_id == "bounce":
        rows = generate_bounce_motion(fps=120, hz=2.5)
        body_track = [
            {
                "tx": 0.0,
                "ty": round(0.022 * math.cos(2.0 * math.pi * i / len(rows)), 6),
                "rot": 0.0,
                "breath": 1.0,
            }
            for i in range(len(rows))
        ]
    elif motion_id == "custom":
        csv_text = str(params.get("custom_csv", ""))
        if not csv_text.strip():
            raise ValueError("Please upload a valid motion CSV file.")
        rows = parse_custom_csv(csv_text)
        warmup_laps = 0
    else:
        raise ValueError(f"Unknown motion: {motion_id}")

    # Subtle default breathing body motion when Pocket Avatar's Stand coupling is toggled on for CSV motions
    if body_track is None:
        n = len(rows)
        t_span = max(0.2, rows[-1][0] - rows[0][0])
        body_track = []
        for i in range(n):
            a = 2.0 * math.pi * i / n
            # Running gets subtle vertical bob + gentle chest lean; dance gets soft breathing sway
            if motion_id.startswith("run"):
                body_track.append({
                    "tx": round(0.004 * math.sin(a), 6),
                    "ty": round(0.011 * math.cos(2.0 * a), 6),
                    "rot": round(0.012 * math.sin(a), 6),
                    "breath": round(1.0 + 0.006 * (0.5 - 0.5 * math.cos(a)), 6),
                })
            else:
                breath = 0.5 - 0.5 * math.cos(2.0 * math.pi * (i / max(1, n)) * max(1, round(t_span / 3.0)))
                body_track.append({
                    "tx": round(0.006 * math.sin(a), 6),
                    "ty": round(-0.003 * breath, 6),
                    "rot": round(0.010 * math.sin(a), 6),
                    "breath": round(1.0 + 0.009 * breath, 6),
                })

    left = SwayModel(volume, condition, adult=True, side="L", softness=softness, damping=damping)
    right = SwayModel(volume, condition, adult=True, side="R", softness=softness, damping=damping)
    first_dt = (rows[1][0] - rows[0][0]) if len(rows) > 1 else 1 / 60

    def run_pass(record: bool) -> list[dict[str, Any]]:
        out = []
        prev_t = rows[0][0]
        for idx, (t, drive, arm) in enumerate(rows):
            dt = first_dt if idx == 0 else max(1e-4, t - prev_t)
            prev_t = t
            use_arm = arm_fixed if arm_mode == "fixed" else arm
            dl = left.step(dt, drive, use_arm)
            dr = right.step(dt, drive, use_arm)
            if record:
                out.append({
                    "t": round(t, 6),
                    "arm": round(use_arm, 5),
                    "body": body_track[idx],
                    "L": [[round(dl[k][0], 6), round(dl[k][1], 6), round(dl[k][2], 6)] for k in POINT_ORDER],
                    "R": [[round(dr[k][0], 6), round(dr[k][1], 6), round(dr[k][2], 6)] for k in POINT_ORDER],
                })
        return out

    for _ in range(warmup_laps):
        run_pass(record=False)
    full = run_pass(record=True)

    n3_i = POINT_ORDER.index("N3")
    ly_full = [f["L"][n3_i][1] * 1000.0 for f in full]
    ry_full = [f["R"][n3_i][1] * 1000.0 for f in full]
    peak_2d = max(
        math.hypot(p[0], p[1]) * 1000.0
        for f in full for side in ("L", "R") for p in f[side]
    )
    peak_3d = max(
        math.sqrt(p[0] * p[0] + p[1] * p[1] + p[2] * p[2]) * 1000.0
        for f in full for side in ("L", "R") for p in f[side]
    )

    if not full_rate and len(full) > target_frames:
        idxs = np.linspace(0, len(full) - 1, target_frames, dtype=int)
        sampled = [full[i] for i in idxs]
    else:
        sampled = full

    return {
        "volume": volume,
        "condition": condition,
        "motion": motion_id,
        "softness": softness,
        "damping": damping,
        "point_order": POINT_ORDER,
        "restL": [[left.rest[k][0], left.rest[k][1], left.rest[k][2]] for k in POINT_ORDER],
        "restR": [[right.rest[k][0], right.rest[k][1], right.rest[k][2]] for k in POINT_ORDER],
        "frames": sampled,
        "full_count": len(full),
        "duration_s": round(full[-1]["t"] - full[0]["t"], 4),
        "stats": {
            "left_n3_min_mm": round(min(ly_full), 2),
            "left_n3_max_mm": round(max(ly_full), 2),
            "left_n3_range_mm": round(max(ly_full) - min(ly_full), 2),
            "right_n3_min_mm": round(min(ry_full), 2),
            "right_n3_max_mm": round(max(ry_full), 2),
            "right_n3_range_mm": round(max(ry_full) - min(ry_full), 2),
            "peak_2d_mm": round(peak_2d, 2),
            "peak_3d_mm": round(peak_3d, 2),
            "benchmark": lookup_benchmark(volume, condition, motion_id),
        },
    }


FAVICON_SVG = (
    b'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 32 32">'
    b'<rect width="32" height="32" rx="7" fill="#0f1729"/>'
    b'<path d="M7 22 Q12 8 16 16 T25 10" fill="none" stroke="#38bdf8" stroke-width="2.6" stroke-linecap="round"/>'
    b'<circle cx="25" cy="10" r="3" fill="#f97316"/>'
    b'</svg>'
)


def decode_data_url(data_url: str) -> Image.Image:
    _, b64 = data_url.split(",", 1) if "," in data_url else ("", data_url)
    return Image.open(io.BytesIO(base64.b64decode(b64))).convert("RGBA")


def _hex_to_rgb(hx: str) -> tuple[float, float, float]:
    hx = hx.lstrip("#")
    return (int(hx[0:2], 16), int(hx[2:4], 16), int(hx[4:6], 16))


def render_ground_bg(w: int, h: int, ground_id: str) -> np.ndarray:
    """Render a Pocket Avatar GROUNDS radial gradient backdrop as float32 RGB (H, W, 3)."""
    g = next((x for x in GROUNDS if x["id"] == ground_id), None)
    if not g or ground_id in ("photo", "off"):
        return np.full((h, w, 3), (10.0, 16.0, 29.0), dtype=np.float32)
    c_in = np.array(_hex_to_rgb(g["inner"]), dtype=np.float32)
    c_out = np.array(_hex_to_rgb(g["outer"]), dtype=np.float32)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    rx = xx - w * 0.5
    ry = yy - h * 0.36
    dist = np.sqrt(rx * rx + ry * ry)
    max_r = max(1.0, 0.78 * max(w, h))
    t = np.clip(dist / max_r, 0.0, 1.0)[..., None]
    return c_in * (1.0 - t) + c_out * t


def _box_blur_1d(arr: np.ndarray, r: int, axis: int) -> np.ndarray:
    if r <= 0:
        return arr
    pad_w = [(0, 0)] * arr.ndim
    pad_w[axis] = (r, r)
    padded = np.pad(arr, pad_w, mode="edge")
    cs = np.cumsum(padded, axis=axis, dtype=np.float32)
    zero_pad = [(0, 0)] * arr.ndim
    zero_pad[axis] = (1, 0)
    cs = np.pad(cs, zero_pad, mode="constant", constant_values=0.0)
    k = 2 * r + 1
    sl_hi = [slice(None)] * arr.ndim
    sl_lo = [slice(None)] * arr.ndim
    sl_hi[axis] = slice(k, None)
    sl_lo[axis] = slice(None, -k)
    return (cs[tuple(sl_hi)] - cs[tuple(sl_lo)]) / float(k)


def _blur2d(arr: np.ndarray, r: int, passes: int = 2) -> np.ndarray:
    out = arr
    for _ in range(passes):
        out = _box_blur_1d(_box_blur_1d(out, r, 1), r, 0)
    return out


def segment_studio_mask(img_rgba: Image.Image, threshold: float = 28.0) -> np.ndarray:
    """Fast foreground person mask (float32 HxW in [0,1]).

    Uses exact alpha if image is transparent; otherwise uses border-seeded color-distance
    flood-fill (BFS on a downsampled mask) + smooth edge feathering. Ideal for studio/CG backdrops.
    """
    arr = np.asarray(img_rgba, dtype=np.float32)
    h, w, _ = arr.shape
    alpha_ch = arr[..., 3]
    if float(np.min(alpha_ch)) < 250.0 and float(np.mean(alpha_ch < 128.0)) > 0.02:
        return np.clip(alpha_ch / 255.0, 0.0, 1.0)

    rgb = arr[..., :3]
    # Downsample for instant flood-fill (~5 ms)
    ds = max(1, int(round(max(h, w) / 220)))
    sh, sw = max(8, h // ds), max(8, w // ds)
    small = np.asarray(img_rgba.convert("RGB").resize((sw, sh), Image.Resampling.BILINEAR), dtype=np.float32)

    # Estimate border background reference color from outer 2 px ring (robust median)
    border = np.concatenate([
        small[:2, :, :].reshape(-1, 3),
        small[-2:, :, :].reshape(-1, 3),
        small[:, :2, :].reshape(-1, 3),
        small[:, -2:, :].reshape(-1, 3),
    ], axis=0)
    bg_med = np.median(border, axis=0)
    dist_global = np.linalg.norm(small - bg_med[None, None, :], axis=-1)

    # Connected BFS from borders matching local neighbor OR global background color
    bg = np.zeros((sh, sw), dtype=bool)
    stack: list[tuple[int, int]] = []
    for x in range(sw):
        for y in (0, sh - 1):
            if dist_global[y, x] < threshold * 1.45 and not bg[y, x]:
                bg[y, x] = True
                stack.append((y, x))
    for y in range(sh):
        for x in (0, sw - 1):
            if dist_global[y, x] < threshold * 1.45 and not bg[y, x]:
                bg[y, x] = True
                stack.append((y, x))

    edge_tol = threshold * 0.52
    while stack:
        cy, cx = stack.pop()
        c_col = small[cy, cx]
        for ny, nx in ((cy - 1, cx), (cy + 1, cx), (cy, cx - 1), (cy, cx + 1)):
            if 0 <= ny < sh and 0 <= nx < sw and not bg[ny, nx]:
                d_g = dist_global[ny, nx]
                d_l = float(np.linalg.norm(small[ny, nx] - c_col))
                if d_g < threshold or (d_g < threshold * 1.85 and d_l < edge_tol):
                    bg[ny, nx] = True
                    stack.append((ny, nx))

    fg_small = (~bg).astype(np.float32)
    # Feather slightly to soften cutout boundary
    fg_small = _blur2d(fg_small, 1, passes=1)
    fg = np.asarray(
        Image.fromarray(np.clip(fg_small * 255.0, 0, 255).astype(np.uint8), mode="L").resize((w, h), Image.Resampling.BILINEAR),
        dtype=np.float32,
    ) / 255.0
    # Slight smoothstep tighten to eliminate faint halo
    fg = np.clip((fg - 0.12) / 0.76, 0.0, 1.0)
    return fg * fg * (3.0 - 2.0 * fg)


def inpaint_background(rgb: np.ndarray, fg_mask: np.ndarray) -> np.ndarray:
    """Multi-scale hole-filling background inpainter adapted from pocket-avatar/src/scene.ts room().

    Fills pixels under the person mask smoothly from surrounding background pixels so shifting
    the foreground silhouette never reveals black holes or tears.
    """
    h, w, _ = rgb.shape
    # Dilate foreground exclusion slightly (equivalent to R=w/90 in scene.ts)
    dil_r = max(2, w // 90)
    fg_dil = _blur2d((fg_mask > 0.05).astype(np.float32), dil_r, passes=1) > 0.02
    share = (~fg_dil).astype(np.float32)

    # Work at <= 480 px wide for speed (~25 ms)
    k = min(1.0, 480.0 / max(h, w))
    sw, sh = max(16, int(round(w * k))), max(16, int(round(h * k)))
    small_rgb = np.asarray(Image.fromarray(np.clip(rgb, 0, 255).astype(np.uint8)).resize((sw, sh), Image.Resampling.BILINEAR), dtype=np.float32)
    small_share = np.asarray(Image.fromarray((share * 255.0).astype(np.uint8), mode="L").resize((sw, sh), Image.Resampling.BILINEAR), dtype=np.float32) / 255.0

    # If nearly the whole image is background or foreground, handle gracefully
    if float(np.mean(small_share)) < 0.01:
        return rgb.copy()

    weighted_rgb = small_rgb * small_share[..., None]
    out_rgb = np.zeros_like(small_rgb)
    left = np.ones((sh, sw), dtype=np.float32)

    for part in (0.012, 0.035, 0.09, 0.22, 0.50):
        r = max(1, int(round(part * sw)))
        bs = _blur2d(small_share, r, passes=2)
        bc = _blur2d(weighted_rgb, r, passes=2)
        valid = bs > 1e-3
        gain = 1.0 if part < 0.015 else 3.0
        a = left * np.clip(bs * gain, 0.0, 1.0)
        a = np.where(valid, a, 0.0)
        safe_bs = np.where(valid, bs, 1.0)[..., None]
        out_rgb += (a[..., None] * bc) / safe_bs
        left -= a

    fill_col = np.median(small_rgb[small_share > 0.5], axis=0) if np.any(small_share > 0.5) else np.array([12.0, 18.0, 32.0], dtype=np.float32)
    covered = 1.0 - left
    out_rgb = np.where(covered[..., None] > 0.02, out_rgb / np.maximum(covered[..., None], 1e-3), fill_col[None, None, :])
    # Softly blend unmasked original background back in so real room details stay razor-sharp
    out_small = small_rgb * small_share[..., None] + _blur2d(out_rgb, max(1, int(round(0.012 * sw))), passes=1) * (1.0 - small_share[..., None])
    out_full = np.asarray(Image.fromarray(np.clip(out_small, 0, 255).astype(np.uint8)).resize((w, h), Image.Resampling.BILINEAR), dtype=np.float32)
    keep = (fg_mask < 0.02)[..., None]
    return np.where(keep, rgb, out_full)


def _encode_png_data_url(arr: np.ndarray, mode: str) -> str:
    buf = io.BytesIO()
    Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8), mode=mode).save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def segment_and_inpaint(payload: dict[str, Any]) -> dict[str, Any]:
    img = decode_data_url(str(payload["image_data"]))
    max_size = max(256, min(960, int(payload.get("max_size", 768))))
    if max(img.size) > max_size:
        img.thumbnail((max_size, max_size), Image.Resampling.LANCZOS)
    w, h = img.size

    if payload.get("mask_data"):
        # External AI mask provided by MediaPipe Selfie Segmenter in the browser
        mask_img = decode_data_url(str(payload["mask_data"])).convert("L").resize((w, h), Image.Resampling.BILINEAR)
        fg = np.asarray(mask_img, dtype=np.float32) / 255.0
        fg = np.clip((fg - 0.12) / 0.76, 0.0, 1.0)
        fg = fg * fg * (3.0 - 2.0 * fg)
    else:
        thr = max(8.0, min(80.0, float(payload.get("threshold", 28.0))))
        fg = segment_studio_mask(img, threshold=thr)

    rgb = np.asarray(img, dtype=np.float32)[..., :3]
    bg = inpaint_background(rgb, fg)
    return {
        "width": w,
        "height": h,
        "fg_fraction": round(float(np.mean(fg > 0.5)), 4),
        "mask_data": _encode_png_data_url(fg * 255.0, "L"),
        "bg_data": _encode_png_data_url(bg, "RGB"),
    }


def _articulated_body_inv(
    xx: np.ndarray,
    yy: np.ndarray,
    cx: float,
    cy: float,
    scale: float,
    btx: float,
    bty: float,
    brot: float,
    bbr: float,
    env_mask: np.ndarray | None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Anatomically articulated inverse warp: background stays locked, waist anchored,
    ribcage breathes anisotropically (wider laterally, lifts gently), head counter-stabilizes."""
    pivot_x, pivot_y = cx, cy + 0.25 * scale
    cb, sb = math.cos(brot), math.sin(brot)

    if env_mask is not None:
        # True segmented foreground: apply smooth articulated bone field inside silhouette
        dy_rel = (yy - cy) / max(1.0, scale)  # -0.25 at head/neck, 0 at chest, +0.25 at waist
        waist_fade = np.clip((0.48 - dy_rel) / 0.34, 0.0, 1.0)
        waist_fade = waist_fade * waist_fade * (3.0 - 2.0 * waist_fade)
        head_blend = np.clip((-0.10 - dy_rel) / 0.22, 0.0, 1.0)  # 1 at head, 0 at chest
        local_tx = btx * waist_fade * (1.0 - 0.55 * head_blend)
        local_ty = bty * waist_fade * (1.0 - 0.25 * head_blend)
        local_rot = brot * waist_fade * (1.0 - 1.25 * head_blend)
        breath_w = np.exp(-0.5 * ((dy_rel / 0.14) ** 2)) * np.exp(-0.5 * (((xx - cx) / (0.20 * scale)) ** 2))
        sx = 1.0 + (bbr - 1.0) * 1.65 * breath_w
        sy = 1.0 + (bbr - 1.0) * 0.55 * breath_w
    else:
        # No cutout mask: strict localized Gaussian torso envelope so background/walls stay 0 px!
        dx_env = (xx - cx) / (0.26 * scale)
        dy_env = (yy - (cy - 0.01 * scale)) / (0.28 * scale)
        env = np.exp(-0.5 * (dx_env * dx_env + dy_env * dy_env))
        env = np.clip((env - 0.06) / 0.80, 0.0, 1.0)
        env = env * env * (3.0 - 2.0 * env)
        dy_rel = (yy - cy) / max(1.0, scale)
        head_blend = np.clip((-0.10 - dy_rel) / 0.22, 0.0, 1.0)
        local_tx = btx * env * (1.0 - 0.55 * head_blend)
        local_ty = bty * env * (1.0 - 0.20 * head_blend)
        local_rot = brot * env * (1.0 - 1.15 * head_blend)
        breath_w = env * np.exp(-0.5 * ((dy_rel / 0.14) ** 2))
        sx = 1.0 + (bbr - 1.0) * 1.65 * breath_w
        sy = 1.0 + (bbr - 1.0) * 0.55 * breath_w

    c_l = np.cos(local_rot)
    s_l = np.sin(local_rot)
    qx = xx - pivot_x - local_tx
    qy = yy - pivot_y - local_ty
    rx = pivot_x + (c_l * qx + s_l * qy) / np.maximum(0.92, sx)
    ry = pivot_y + (-s_l * qx + c_l * qy) / np.maximum(0.92, sy)
    return rx, ry, local_rot


def render_export_frames(payload: dict[str, Any], sim: dict[str, Any] | None = None) -> tuple[list[Image.Image], int, dict[str, Any]]:
    if sim is None:
        sim = run_simulation(payload)
    img = decode_data_url(str(payload["image_data"]))
    max_size = max(240, min(900, int(payload.get("max_size", 560))))
    if max(img.size) > max_size:
        img.thumbnail((max_size, max_size), Image.Resampling.LANCZOS)

    src_arr = np.asarray(img, dtype=np.float32)  # RGBA
    h, w, _ = src_arr.shape
    cx = float(payload.get("center_x", 0.5)) * w
    cy = float(payload.get("center_y", 0.5)) * h
    scale = float(payload.get("scale_rel", 1.5)) * w
    gain = float(payload.get("gain", 1.0))
    body_gain = max(0.0, min(2.5, float(payload.get("body_gain", 1.0))))
    shading_gain = max(0.0, min(1.0, float(payload.get("shading_gain", 0.45))))
    ground_id = str(payload.get("ground", "photo"))
    bg_rgb = render_ground_bg(w, h, ground_id)
    spread_m = max(0.008, min(0.08, float(payload.get("spread_m", 0.026))))
    reach_m = max(0.02, min(0.14, float(payload.get("reach_m", 0.060))))
    show_heatmap = bool(payload.get("show_heatmap", True))
    show_points = bool(payload.get("show_points", True))
    show_labels = bool(payload.get("show_labels", False))
    show_arrow = bool(payload.get("show_arrow", True))
    show_hud = bool(payload.get("show_hud", True))
    enable_l = bool(payload.get("enable_l", True))
    enable_r = bool(payload.get("enable_r", True))
    body_motion = bool(payload.get("body_motion", True)) and body_gain > 0.0
    speed = max(0.25, min(2.0, float(payload.get("speed", 1.0))))

    # Optional two-layer foreground mask + locked inpainted background plate
    fg_mask: np.ndarray | None = None
    bg_plate: np.ndarray = bg_rgb
    if payload.get("mask_data"):
        m_img = decode_data_url(str(payload["mask_data"])).convert("L").resize((w, h), Image.Resampling.BILINEAR)
        fg_mask = np.asarray(m_img, dtype=np.float32) / 255.0
        if payload.get("bg_data") and ground_id == "photo":
            b_img = decode_data_url(str(payload["bg_data"])).convert("RGB").resize((w, h), Image.Resampling.BILINEAR)
            bg_plate = np.asarray(b_img, dtype=np.float32)
        elif ground_id == "photo":
            bg_plate = inpaint_background(src_arr[..., :3], fg_mask)

    rest_l = {k: tuple(sim["restL"][i]) for i, k in enumerate(POINT_ORDER)}
    rest_r = {k: tuple(sim["restR"][i]) for i, k in enumerate(POINT_ORDER)}
    wl, wr = build_weight_maps(h, w, rest_l, rest_r, cx, cy, scale, spread_m=spread_m, reach_m=reach_m)
    if not enable_l:
        wl = np.zeros_like(wl)
    if not enable_r:
        wr = np.zeros_like(wr)

    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    pivot_x, pivot_y = cx, cy + 0.25 * scale
    n3_i = POINT_ORDER.index("N3")
    trace = [f["L"][n3_i][1] * 1000.0 for f in sim["frames"]]
    max_mm = max(10.0, math.ceil(sim["stats"]["peak_2d_mm"] / 5.0) * 5.0)

    font_title = load_font(15)
    font_sm = load_font(11)
    font_tiny = load_font(10)

    out_frames: list[Image.Image] = []
    for i, f in enumerate(sim["frames"]):
        b = f["body"] if body_motion else {"tx": 0.0, "ty": 0.0, "rot": 0.0, "breath": 1.0}
        btx = b["tx"] * scale * body_gain
        bty = -b["ty"] * scale * body_gain
        brot = -b["rot"] * body_gain
        bbr = max(0.92, 1.0 + (float(b["breath"]) - 1.0) * body_gain)
        cb, sb = math.cos(brot), math.sin(brot)

        rx_grid, ry_grid, _ = _articulated_body_inv(xx, yy, cx, cy, scale, btx, bty, brot, bbr, fg_mask)

        dl_vec = np.array([[f["L"][j][0] * scale * gain, -f["L"][j][1] * scale * gain] for j in range(19)], dtype=np.float32)
        dr_vec = np.array([[f["R"][j][0] * scale * gain, -f["R"][j][1] * scale * gain] for j in range(19)], dtype=np.float32)
        disp = np.tensordot(wl, dl_vec, axes=([2], [0])) + np.tensordot(wr, dr_vec, axes=([2], [0]))

        ri_x = np.clip(np.round(rx_grid).astype(np.int32), 0, w - 1)
        ri_y = np.clip(np.round(ry_grid).astype(np.int32), 0, h - 1)
        d0 = disp[ri_y, ri_x]
        ri2_x = np.clip(np.round(rx_grid - d0[..., 0]).astype(np.int32), 0, w - 1)
        ri2_y = np.clip(np.round(ry_grid - d0[..., 1]).astype(np.int32), 0, h - 1)
        d1 = disp[ri2_y, ri2_x]
        sx_final = rx_grid - d1[..., 0]
        sy_final = ry_grid - d1[..., 1]

        sampled_rgba = bilinear_sample(src_arr, sx_final, sy_final)
        fg_rgb = sampled_rgba[..., :3]
        if shading_gain > 0.0:
            # Subtle surface-normal micro-shading driven by vertical displacement gradient
            dy_disp = np.gradient(d1[..., 1], axis=0)
            shade = np.clip(1.0 + dy_disp * 0.22 * shading_gain, 0.90, 1.10)[..., None]
            fg_rgb = fg_rgb * shade

        if fg_mask is not None:
            m_sample = bilinear_sample(fg_mask[..., None], sx_final, sy_final)
            warped = fg_rgb * m_sample + bg_plate * (1.0 - m_sample)
        else:
            src_a = np.clip(sampled_rgba[..., 3:4] / 255.0, 0.0, 1.0)
            warped = fg_rgb * src_a + bg_plate * (1.0 - src_a)

        if show_heatmap:
            disp_mm = np.sqrt(d1[..., 0] ** 2 + d1[..., 1] ** 2) / max(1e-5, scale * gain) * 1000.0
            norm = np.clip(disp_mm / max_mm, 0.0, 1.0)
            heat = turbo_like(norm)
            alpha = np.clip((norm - 0.04) / 0.25, 0.0, 1.0) * 0.44
            warped = warped * (1.0 - alpha[..., None]) + heat * alpha[..., None]

        if show_hud:
            panel_h = 98
            canvas = Image.new("RGB", (w, h + panel_h), (10, 15, 26))
            canvas.paste(Image.fromarray(np.clip(warped, 0, 255).astype(np.uint8)), (0, 0))
            d = ImageDraw.Draw(canvas)
            d.rectangle([(0, 0), (w, 42)], fill=(10, 15, 26))
            d.text((12, 6), f"Pocket NatuPy — {sim['volume']:g} mL / {sim['condition']} / {sim['motion']}", fill=(242, 246, 255), font=font_title)
            d.text((12, 24), f"softness={sim['softness']:g}, damping={sim['damping']:g}, gain={gain:g}x, body={'on' if body_motion else 'off'}", fill=(160, 182, 212), font=font_sm)
        else:
            canvas = Image.fromarray(np.clip(warped, 0, 255).astype(np.uint8))
            d = ImageDraw.Draw(canvas)

        def fwd_body(px: float, py: float) -> tuple[float, float]:
            ux = (px - pivot_x) * bbr
            uy = (py - pivot_y) * bbr
            return pivot_x + btx + cb * ux - sb * uy, pivot_y + bty + sb * ux + cb * uy

        for enabled, side_rest, side_disp in ((enable_l, rest_l, f["L"]), (enable_r, rest_r, f["R"])):
            if not enabled:
                continue
            for j, k in enumerate(POINT_ORDER):
                rx = cx + side_rest[k][0] * scale
                ry = cy - side_rest[k][1] * scale
                px, py = fwd_body(rx + side_disp[j][0] * scale * gain, ry - side_disp[j][1] * scale * gain)
                rrx, rry = fwd_body(rx, ry)
                if show_arrow and k == "N3":
                    d.line([(rrx, rry), (px, py)], fill=(255, 190, 90), width=2)
                if show_points:
                    if k == "N3":
                        d.ellipse([(px - 5, py - 5), (px + 5, py + 5)], fill=(249, 115, 22), outline=(255, 255, 255), width=2)
                    else:
                        d.ellipse([(px - 2.5, py - 2.5), (px + 2.5, py + 2.5)], fill=(255, 255, 255), outline=(15, 23, 42))
                if show_labels:
                    d.text((px + 4, py - 8), k, fill=(240, 245, 255), font=font_tiny)

        if show_hud:
            y0 = h
            d.line([(0, y0), (w, y0)], fill=(38, 52, 82), width=1)
            cb_x, cb_y, cb_w, cb_h = 14, y0 + 24, int(w * 0.42), 11
            grad = turbo_like(np.linspace(0.0, 1.0, cb_w))[None, :, :].repeat(cb_h, axis=0).astype(np.uint8)
            canvas.paste(Image.fromarray(grad), (cb_x, cb_y))
            d.rectangle([(cb_x, cb_y), (cb_x + cb_w, cb_y + cb_h)], outline=(100, 125, 160), width=1)
            d.text((cb_x, y0 + 8), f"In-plane disp. (0–{max_mm:.0f} mm)", fill=(195, 212, 235), font=font_sm)
            d.text((cb_x, y0 + 46), f"t = {f['t']:.3f} s", fill=(175, 196, 224), font=font_sm)
            d.text((cb_x, y0 + 64), f"N3 y: L {f['L'][n3_i][1]*1000:+5.1f}  R {f['R'][n3_i][1]*1000:+5.1f} mm", fill=(228, 236, 250), font=font_sm)

            sp_x, sp_y, sp_w, sp_h = int(w * 0.50), y0 + 22, w - int(w * 0.50) - 14, 58
            d.rectangle([(sp_x, sp_y), (sp_x + sp_w, sp_y + sp_h)], fill=(16, 24, 42), outline=(45, 62, 96), width=1)
            mid_y = sp_y + sp_h * 0.5
            d.line([(sp_x, mid_y), (sp_x + sp_w, mid_y)], fill=(45, 62, 96), width=1)
            amp = max(8.0, max(abs(v) for v in trace) * 1.15)
            pts = [
                (sp_x + 3 + (sp_w - 6) * idx / max(1, len(trace) - 1), mid_y - (v / amp) * (sp_h * 0.42))
                for idx, v in enumerate(trace)
            ]
            if len(pts) > 1:
                d.line(pts, fill=(96, 195, 255), width=2)
            cx_p, cy_p = pts[i]
            d.ellipse([(cx_p - 3, cy_p - 3), (cx_p + 3, cy_p + 3)], fill=(249, 115, 22), outline=(255, 255, 255), width=1)
            d.text((sp_x, y0 + 6), "Left N3 vertical sway", fill=(180, 200, 228), font=font_sm)

        out_frames.append(canvas)

    base_dur = 35 if sim["motion"].startswith("run") else (80 if sim["motion"] == "idle_stand" else 50)
    duration_ms = max(20, int(round(base_dur / speed)))
    return out_frames, duration_ms, sim


def render_matrix_gif(payload: dict[str, Any]) -> tuple[bytes, str]:
    """Render a shared-scale 2x2 comparison GIF (none, bikini, bra, sports) for the loaded image."""
    order = ["none", "bikini", "bra", "sports"]
    base = dict(payload)
    base["frames"] = max(12, min(36, int(payload.get("frames", 28))))
    base["max_size"] = min(340, max(220, int(payload.get("max_size", 320))))
    base["show_hud"] = False

    sims = {}
    tiles_by_cond = {}
    dur = 45
    for cond in order:
        p_c = dict(base)
        p_c["condition"] = cond
        sim_c = run_simulation(p_c)
        frames_c, dur, _ = render_export_frames(p_c, sim=sim_c)
        sims[cond] = sim_c
        tiles_by_cond[cond] = frames_c

    tw, th = tiles_by_cond[order[0]][0].size
    header_h, strip_h, footer_h = 46, 26, 26
    W, H = tw * 2, header_h + (th + strip_h) * 2 + footer_h
    font_h = load_font(15)
    font_s = load_font(11)
    n_fr = len(tiles_by_cond[order[0]])
    n3_i = POINT_ORDER.index("N3")

    out = []
    for i in range(n_fr):
        canvas = Image.new("RGB", (W, H), (8, 12, 22))
        d = ImageDraw.Draw(canvas)
        d.text((12, 8), f"Pocket NatuPy 4-Condition Compare — {base.get('volume', 400):g} mL / {base.get('motion', 'run_unseen')}", fill=(242, 246, 255), font=font_h)
        d.text((12, 27), f"softness={base.get('softness', 1):g}, damping={base.get('damping', 1):g}, gain={base.get('gain', 1):g}x", fill=(160, 184, 214), font=font_s)
        for idx, cond in enumerate(order):
            px = (idx % 2) * tw
            py = header_h + (idx // 2) * (th + strip_h)
            canvas.paste(tiles_by_cond[cond][i], (px, py + strip_h))
            st = sims[cond]["stats"]
            y_mm = sims[cond]["frames"][i]["L"][n3_i][1] * 1000.0
            d.rectangle([(px, py), (px + tw, py + strip_h)], fill=(15, 23, 42))
            d.text((px + 8, py + 6), f"{cond.upper()}  |  range {st['left_n3_range_mm']:.1f} mm  |  L N3 {y_mm:+5.1f} mm", fill=(228, 238, 252), font=font_s)
        d.text((12, H - footer_h + 6), "NatuPy (MIT) + Pocket Avatar (Apache 2.0 / CC BY 4.0)  ·  adult=True", fill=(140, 162, 195), font=font_s)
        out.append(canvas)

    buf = io.BytesIO()
    out[0].save(buf, format="GIF", save_all=True, append_images=out[1:], duration=dur, loop=0, optimize=True)
    fname = f"pocket_natupy_matrix_{base.get('volume', 400)}_{base.get('motion', 'run')}.gif"
    return buf.getvalue(), fname


def build_csv(sim: dict[str, Any], side: str = "L") -> str:
    buf = io.StringIO()
    writer = csv.writer(buf)
    header = ["t"]
    for k in POINT_ORDER:
        header.extend([f"{k}_x_mm", f"{k}_y_mm", f"{k}_z_mm"])
    writer.writerow(header)
    for f in sim["frames"]:
        row = [f"{f['t']:.6f}"]
        for p in f[side]:
            row.extend([f"{p[0]*1000:.6f}", f"{p[1]*1000:.6f}", f"{p[2]*1000:.6f}"])
        writer.writerow(row)
    return buf.getvalue()


class Handler(BaseHTTPRequestHandler):
    def log_message(self, format: str, *args: Any) -> None:
        sys.stderr.write(f"[Pocket NatuPy] {self.address_string()} - {format % args}\n")

    def _send_bytes(self, body: bytes, content_type: str, status: int = 200, extra_headers: dict[str, str] | None = None) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        if extra_headers:
            for k, v in extra_headers.items():
                self.send_header(k, v)
        self.end_headers()
        self.wfile.write(body)

    def _send_json(self, obj: Any, status: int = 200) -> None:
        self._send_bytes(json.dumps(obj).encode("utf-8"), "application/json; charset=utf-8", status=status)

    def _read_json(self) -> dict[str, Any]:
        length = int(self.headers.get("Content-Length", "0"))
        if length > 30 * 1024 * 1024:
            raise ValueError("Request payload too large (max 30 MB).")
        return json.loads(self.rfile.read(length).decode("utf-8"))

    def do_HEAD(self) -> None:
        self.send_response(200)
        self.send_header("Cache-Control", "no-store")
        self.end_headers()

    def do_GET(self) -> None:
        path = self.path.split("?", 1)[0]
        if path in ("/api/health", "/api/health/"):
            self._send_json({"ok": True, "service": "pocket-natupy-studio"})
            return
        if path == "/favicon.ico":
            self._send_bytes(FAVICON_SVG, "image/svg+xml")
            return
        if path in ("/", "/index.html"):
            self._send_bytes((STATIC_DIR / "index.html").read_bytes(), "text/html; charset=utf-8")
            return
        if path == "/stand_rig.js":
            self._send_bytes((STATIC_DIR / "stand_rig.js").read_bytes(), "text/javascript; charset=utf-8")
            return
        if path == "/continuum_bridge.js":
            self._send_bytes((STATIC_DIR / "continuum_bridge.js").read_bytes(), "text/javascript; charset=utf-8")
            return
        if path == "/realistic_hand_gl.js":
            self._send_bytes((STATIC_DIR / "realistic_hand_gl.js").read_bytes(), "text/javascript; charset=utf-8")
            return
        if path == "/continuum-grasp" or path == "/continuum-grasp/":
            idx = CONTINUUM_DIR / "index.html"
            if not idx.is_file():
                self._send_json({"error": "continuum-grasp not found"}, HTTPStatus.NOT_FOUND)
                return
            self._send_bytes(idx.read_bytes(), "text/html; charset=utf-8")
            return
        if path.startswith("/continuum-grasp/"):
            rel = path[len("/continuum-grasp/"):].lstrip("/")
            if not rel:
                self._send_json({"error": "Not found"}, HTTPStatus.NOT_FOUND)
                return
            target = (CONTINUUM_DIR / rel).resolve()
            try:
                target.relative_to(CONTINUUM_DIR)
            except ValueError:
                self._send_json({"error": "Forbidden"}, HTTPStatus.FORBIDDEN)
                return
            if not target.is_file():
                self._send_json({"error": "Asset not found"}, HTTPStatus.NOT_FOUND)
                return
            mime = MIME_OVERRIDES.get(target.suffix.lower()) or mimetypes.guess_type(target.name)[0] or "application/octet-stream"
            self._send_bytes(target.read_bytes(), mime)
            return
        if path == "/api/meta":
            presets_meta = [
                {"id": pid, "label": info["label"], "cx": info["cx"], "cy": info["cy"], "scale_rel": info["scale_rel"], "url": f"/api/preset/{pid}"}
                for pid, info in PRESETS.items()
                if info["file"].exists()
            ]
            self._send_json({
                "volumes": VOLUMES,
                "conditions": CONDITIONS,
                "grounds": GROUNDS,
                "motions": MOTIONS,
                "presets": presets_meta,
                "point_order": POINT_ORDER,
                "pocket_avatar_available": (POCKET_DIST_DIR / "pocket-avatar.js").exists(),
                "continuum_grasp_available": (CONTINUUM_DIR / "src" / "index.js").exists(),
            })
            return
        if path.startswith("/api/preset/"):
            pid = path[len("/api/preset/"):]
            info = PRESETS.get(pid)
            if not info or not info["file"].exists():
                self._send_json({"error": "Preset not found"}, HTTPStatus.NOT_FOUND)
                return
            mime = mimetypes.guess_type(info["file"].name)[0] or "application/octet-stream"
            self._send_bytes(info["file"].read_bytes(), mime)
            return
        if path.startswith("/natupy-data/"):
            rel = path[len("/natupy-data/"):].lstrip("/")
            if not rel:
                self._send_json({"error": "Not found"}, HTTPStatus.NOT_FOUND)
                return
            target = (NATUPY_DATA_DIR / rel).resolve()
            try:
                target.relative_to(NATUPY_DATA_DIR)
            except ValueError:
                self._send_json({"error": "Forbidden"}, HTTPStatus.FORBIDDEN)
                return
            if not target.is_file() or target.suffix.lower() != ".json":
                self._send_json({"error": "Data file not found"}, HTTPStatus.NOT_FOUND)
                return
            self._send_bytes(target.read_bytes(), "application/json; charset=utf-8")
            return
        if path.startswith("/models/"):
            rel = path[len("/models/"):].lstrip("/")
            if not rel:
                self._send_json({"error": "Not found"}, HTTPStatus.NOT_FOUND)
                return
            target = (MODELS_DIR / rel).resolve()
            try:
                target.relative_to(MODELS_DIR)
            except ValueError:
                self._send_json({"error": "Forbidden"}, HTTPStatus.FORBIDDEN)
                return
            if not target.is_file():
                self._send_json({"error": "Model not found"}, HTTPStatus.NOT_FOUND)
                return
            self._send_bytes(target.read_bytes(), "application/octet-stream")
            return
        if path.startswith("/mediapipe/"):
            rel = path[len("/mediapipe/"):].lstrip("/")
            if not rel:
                self._send_json({"error": "Not found"}, HTTPStatus.NOT_FOUND)
                return
            target = (MEDIAPIPE_DIR / rel).resolve()
            try:
                target.relative_to(MEDIAPIPE_DIR)
            except ValueError:
                self._send_json({"error": "Forbidden"}, HTTPStatus.FORBIDDEN)
                return
            if not target.is_file():
                self._send_json({"error": "Asset not found"}, HTTPStatus.NOT_FOUND)
                return
            mime = MIME_OVERRIDES.get(target.suffix.lower()) or mimetypes.guess_type(target.name)[0] or "application/octet-stream"
            self._send_bytes(target.read_bytes(), mime)
            return
        if path.startswith("/pocket-avatar/"):
            rel = path[len("/pocket-avatar/"):].lstrip("/")
            if not rel:
                self._send_json({"error": "Not found"}, HTTPStatus.NOT_FOUND)
                return
            target = (POCKET_DIST_DIR / rel).resolve()
            try:
                target.relative_to(POCKET_DIST_DIR)
            except ValueError:
                self._send_json({"error": "Forbidden"}, HTTPStatus.FORBIDDEN)
                return
            if not target.is_file():
                self._send_json({"error": "Asset not found"}, HTTPStatus.NOT_FOUND)
                return
            mime = MIME_OVERRIDES.get(target.suffix.lower()) or mimetypes.guess_type(target.name)[0] or "application/octet-stream"
            self._send_bytes(target.read_bytes(), mime)
            return
        self._send_json({"error": "Not found"}, HTTPStatus.NOT_FOUND)

    def do_POST(self) -> None:
        path = self.path.split("?", 1)[0]
        try:
            payload = self._read_json()
            if path == "/api/simulate":
                self._send_json(run_simulation(payload))
                return
            if path == "/api/segment":
                self._send_json(segment_and_inpaint(payload))
                return
            if path == "/api/export_gif":
                frames, dur, _ = render_export_frames(payload)
                buf = io.BytesIO()
                frames[0].save(buf, format="GIF", save_all=True, append_images=frames[1:], duration=dur, loop=0, optimize=True)
                fname = f"pocket_natupy_{payload.get('volume', 400)}_{payload.get('condition', 'bra')}_{payload.get('motion', 'run')}.gif"
                self._send_bytes(buf.getvalue(), "image/gif", extra_headers={"Content-Disposition": f'attachment; filename="{fname}"'})
                return
            if path == "/api/export_matrix_gif":
                data, fname = render_matrix_gif(payload)
                self._send_bytes(data, "image/gif", extra_headers={"Content-Disposition": f'attachment; filename="{fname}"'})
                return
            if path == "/api/export_sheet":
                frames, _, sim = render_export_frames(payload)
                n3_i = POINT_ORDER.index("N3")
                trace = [f["L"][n3_i][1] for f in sim["frames"]]
                picks = sorted({0, int(np.argmax(trace)), int(np.argmin(trace)), len(frames) // 2})
                while len(picks) < 4:
                    picks.append((picks[-1] + max(1, len(frames) // 4)) % len(frames))
                picks = picks[:4]
                fw, fh = frames[0].size
                sheet = Image.new("RGB", (fw * 2, fh * 2), (10, 15, 26))
                for k, pi in enumerate(picks):
                    sheet.paste(frames[pi], ((k % 2) * fw, (k // 2) * fh))
                buf = io.BytesIO()
                sheet.save(buf, format="PNG")
                fname = f"pocket_natupy_{payload.get('volume', 400)}_{payload.get('condition', 'bra')}_sheet.png"
                self._send_bytes(buf.getvalue(), "image/png", extra_headers={"Content-Disposition": f'attachment; filename="{fname}"'})
                return
            if path == "/api/export_csv":
                side = "R" if payload.get("side") == "R" else "L"
                payload_full = dict(payload)
                payload_full["full_rate"] = True
                sim = run_simulation(payload_full)
                data = build_csv(sim, side=side).encode("utf-8")
                fname = f"pocket_natupy_{payload.get('volume', 400)}_{payload.get('condition', 'bra')}_{side}.csv"
                self._send_bytes(data, "text/csv; charset=utf-8", extra_headers={"Content-Disposition": f'attachment; filename="{fname}"'})
                return
            self._send_json({"error": "Not found"}, HTTPStatus.NOT_FOUND)
        except Exception as exc:
            self._send_json({"error": str(exc)}, HTTPStatus.BAD_REQUEST)


def main() -> None:
    parser = argparse.ArgumentParser(description="Launch Pocket NatuPy Studio.")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--open", action="store_true", help="Open browser automatically.")
    args = parser.parse_args()

    server = None
    port = args.port
    for _ in range(10):
        try:
            server = ThreadingHTTPServer((args.host, port), Handler)
            break
        except OSError:
            port += 1
    if server is None:
        raise RuntimeError("Could not bind a local port for Pocket NatuPy Studio.")

    url = f"http://{args.host}:{port}"
    print(f"Pocket NatuPy Studio running at {url}")
    print("Press Ctrl+C to stop.")
    if args.open:
        threading.Timer(0.6, lambda: webbrowser.open(url)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopped.")


if __name__ == "__main__":
    main()

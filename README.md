# Pocket NatuPy Studio

Unified local web app combining **[Pocket Avatar](https://github.com/kerpopule/pocket-avatar)** (live talking AI avatar running fully in-browser) with **[NatuPy](https://github.com/mino-minomushi/NatuPy)** (FEM-fitted 19-point, 5-DOF secondary chest physics for adult avatars).

## Features

- **Live AI Talking Avatar (`pocket-avatar/`)**
  - Adult invented characters (`21` ready-made) or your own uploaded photo (`half` / `whole` / `bust` framing).
  - Real-time blinking, eye gaze, neural lip-sync, `41` English voices + `31` languages, voice blending, MP4 export, and optional local LLM voice conversation (Ollama / OpenAI-compatible).
  - Studio backdrops (`Transparent`, `White`, `Studio`, `Night`, `Sunset`, `Mint`, `Green screen`).
- **Deep NatuPy 5-DOF Physics Integration (`pocket-avatar/src/photo/natupy.ts`)**
  - Pure TypeScript port of NatuPy's 5-DOF ODE solver, history lag regression, and `400 mL` bra readout terms (`36` JSON packs in `pocket-avatar/src/photo/natupy-data/`).
  - Motion profiles: `idle_stand`, `talking`, `walk_sway`, `run_unseen`, `run_fitted`, `bounce`, and `dance`, plus live Web Audio `AnalyserNode` syllable RMS driving chest impulse and breathing.
  - Real-time worker telemetry (`Left N3 y`, `Right N3 y`, `N3 Vertical Range`, `Peak 2D / 3D`, sparkline, 3D orbit, and FEM reference benchmark).
- **Auto & Manual Chest Positioning / Sizing (`gui_app/`)**
  - Automatic alignment using local MediaPipe `pose_landmarker_lite.task` (`5.5 MB`, bundled in `gui_app/models/`).
  - Live manual calibration via **Adjust Rig** (drag chest box to move, drag corner handle or scroll wheel to resize, double-click to re-auto-align) or sliders (`Offset X`, `Offset Y`, `Chest Size`, `L/R Spacing`).
- **Live Overlays**
  - `Show 33-joint skeleton`, `Contour heatmap`, `19 surface points`, `N3 tip arrow`, `Point labels`, `Chest guide frame`, `Left/Right side`, `Clean View` (`C`), and `Made with AI` label.
- **Visual Demos (`visual_demo/`)**
  - CLI image-warping demo scripts (`image_demo.py`, `compare_conditions.py`) and sample outputs on stylized assets (`fictional_avatar.jpg`, `sample_grid.png`).

## Project Layout

```text
gui_app/          Local Python HTTP server (app.py), single-screen UI (static/index.html), local MediaPipe models
pocket-avatar/    Pocket Avatar fork with deep NatuPy TypeScript integration and rebuilt dist/
NatuPy/           NatuPy physics package and validation dataset
visual_demo/      Standalone Python image-warping demos and stylized sample renders
```

## Quick Start

```powershell
# 1. Install NatuPy in editable mode
pip install -e .\NatuPy

# 2. (Optional) Rebuild Pocket Avatar after editing TypeScript sources
cd pocket-avatar
npm install
npm run build
cd ..

# 3. Launch Pocket NatuPy Studio
python gui_app\app.py --open
```

Then open `http://127.0.0.1:8765/`. On first use, Pocket Avatar downloads and caches character/voice weights in your browser from Hugging Face.

## Notes & Safety

- NatuPy requires explicit adult confirmation (`adult=True`) and is intended only for adult characters/avatars.
- Demo images in `visual_demo/` use a stylized fictional 3D CG mannequin (`fictional_avatar.jpg`) and a synthetic contour grid (`sample_grid.png`).

## Credits & Licenses

- **NatuPy** (MIT License) by るー (`@ru__ru__ru__ru`) — https://github.com/mino-minomushi/NatuPy
- **Pocket Avatar** (Apache 2.0 / CC BY 4.0) by Steve Darlow — https://github.com/kerpopule/pocket-avatar
- **continuum-grasp** (MIT License) by NWYLZW — https://github.com/NWYLZW/continuum-grasp

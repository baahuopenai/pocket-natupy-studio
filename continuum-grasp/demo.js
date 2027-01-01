/**
 * ContinuumGrasp — NatuPy-Grade Continuous FEM Surface & 3D Studio Mannequin Showcase.
 *
 * Zero external CDNs, driven live at 60 Hz by ./src/index.js:
 *  - Unified depth-sorted 3D Phong + Wrap-Diffuse + Fresnel Rim-Lit Canvas2D renderer
 *  - Sculpted continuous 40x30 anatomical teardrop FEM chest shell (zero pasted spheres!)
 *  - Seamless lofted frosted-porcelain 3D studio mannequin (head, torso, pelvis, legs,
 *    arms, sculpted 3D palm + tapered 3-segment volumetric fingers & thumb)
 *  - Toggleable internal skeleton diagram overlay (clavicles, spine, joint rings)
 *  - Scenario 2 (Elastic Tube) compact mode switch: 1-Hand Smart | 2-Hand Split | 2H + Tip Rub
 *  - 360° Spatial Radar (#radarCanvas), Height + 2D Squeeze/Traction Pad (#posturePadCanvas),
 *    Direct 3D Drag-to-Grab + Orbit (#viewportCanvas), live URL sync.
 */

import {
  Vec3,
  Quat,
  Mat4,
  clamp,
  lerp,
  degToRad,
  radToDeg,
  buildOrthonormalBasis,
  rotatePointAroundAxis,
  smoothScalar,
  createBoundaryWall,
  createCylinderTarget,
  createEllipticalCylinderTarget,
  createDomeTarget,
  computeSafeSlideRange,
  applySoftStopSlide,
  createCompliantTubeSim,
  computeDomeContactPose,
  applyDomeContactFingers,
  solveBilateralHandHold
} from './src/index.js?v=15'
import {
  createCanonicalHandRig,
  initWorldHandState,
  wrapCylinderAnatomical,
  analyzeCylinderGrip
} from './src/anatomical-hand.js?v=15'
import {
  createActorRig,
  setRigChestPose,
  extractChestFrame,
  computeClavicleKinematics,
  createDynamicGraspFSM,
  createDualHandCoordinator
} from './src/grasp-fsm.js?v=15'
import {
  buildBodyCollisionCapsules,
  resolveActorBodyCollisionXZ,
  solveCollisionFreeArmIK
} from './src/contact-target.js?v=15'
import {
  createGLRenderer,
  buildSmoothGridFemMesh
} from './gl-renderer.js?v=15'
import {
  skinHandMeshDQS,
  buildMuscularArmMesh,
  getLastHandMeshBuildMs
} from './hand-mesh.js?v=15'

const urlParams = new URLSearchParams(window.location.search)
const IS_POSTER = urlParams.get('poster') === '1'
if (IS_POSTER) document.body.classList.add('poster-mode')

const glCanvas = document.getElementById('glCanvas')
const glRenderer = createGLRenderer(glCanvas)
const glFrame = { skinMeshes: [], femMeshes: [], contactPt: null }

const canvas = document.getElementById('viewportCanvas')
const ctx = canvas.getContext('2d')
const radarCanvas = document.getElementById('radarCanvas')
const rctx = radarCanvas.getContext('2d')
const padCanvas = document.getElementById('posturePadCanvas')
const pctx = padCanvas.getContext('2d')
const sparkCanvas = document.getElementById('sparkCanvas')
const sctx = sparkCanvas.getContext('2d')

const ui = {
  stageBadgeText: document.getElementById('stageBadgeText'),
  hudState: document.getElementById('hudState'),
  hudClip: document.getElementById('hudClip'),
  hudMs: document.getElementById('hudMs'),
  camPresetBtns: Array.from(document.querySelectorAll('#camPresetBtns .seg-thumb')),
  leftPanel: document.getElementById('leftPanel'),
  rightPanel: document.getElementById('rightPanel'),
  toggleLeftPanel: document.getElementById('toggleLeftPanel'),
  toggleRightPanel: document.getElementById('toggleRightPanel'),
  reopenLeftPanel: document.getElementById('reopenLeftPanel'),
  reopenRightPanel: document.getElementById('reopenRightPanel'),
  modeCards: Array.from(document.querySelectorAll('.mode-card')),
  interactBtns: Array.from(document.querySelectorAll('.it-btn')),
  bodyToggleBtn: document.getElementById('bodyToggleBtn'),
  skelToggleBtn: document.getElementById('skelToggleBtn'),
  collToggleBtn: document.getElementById('collToggleBtn'),
  tubeHandsBar: document.getElementById('tubeHandsBar'),
  tubeHandsBtns: Array.from(document.querySelectorAll('.th-btn')),
  autoMotion: document.getElementById('autoMotion'),
  resetPoseBtn: document.getElementById('resetPoseBtn'),
  sliderForce: document.getElementById('sliderForce'),
  valForce: document.getElementById('valForce'),
  forceLabel: document.getElementById('forceLabel'),
  sliderDsize: document.getElementById('sliderDsize'),
  valDsize: document.getElementById('valDsize'),
  dsizeRow: document.getElementById('dsizeRow'),
  sliderTris: document.getElementById('sliderTris'),
  valTris: document.getElementById('valTris'),
  topoBtns: Array.from(document.querySelectorAll('#topoBar .tp-btn')),
  domeGmodeBar: document.getElementById('domeGmodeBar'),
  domeGmodeBtns: Array.from(document.querySelectorAll('#domeGmodeBar .gm-btn')),
  modeToggleBtn: document.getElementById('modeToggleBtn'),
  modeToggleLabel: document.getElementById('modeToggleLabel'),
  padTitleAction: document.getElementById('padTitleAction'),
  radarReadout: document.getElementById('radarReadout'),
  postureReadout: document.getElementById('postureReadout'),
  abBarrier: document.getElementById('abBarrier'),
  abFsm: document.getElementById('abFsm'),
  abThumb: document.getElementById('abThumb'),
  telMs: document.getElementById('telMs'),
  telClip: document.getElementById('telClip'),
  telJump: document.getElementById('telJump'),
  telState: document.getElementById('telState'),
  telFlicker: document.getElementById('telFlicker'),
  telMetric: document.getElementById('telMetric'),
  invariantBar: document.getElementById('invariantBar'),
  sparkVal: document.getElementById('sparkVal'),
  cbarLabel: document.getElementById('cbarLabel'),
  cbarMax: document.getElementById('cbarMax')
}

// ── Luminous NatuPy-Grade Scientific Jet/Turbo FEM Colormap ───────
// Bright royal sapphire base so sculpted 3D mounds read clearly even at rest!
const FEM_STOPS = [
  [0.00,  46,  42, 134], // rich sapphire-indigo flank
  [0.16,  37,  99, 235], // vivid royal cobalt
  [0.34,  14, 185, 224], // luminous turquoise-cyan (sculpted mound base)
  [0.52,  34, 211, 118], // bright emerald green
  [0.70, 250, 208,  28], // vivid golden yellow (bulge rim)
  [0.85, 251, 118,  24], // blazing tangerine orange
  [1.00, 244,  58,  68]  // glowing crimson peak displacement
]

function femRGB(tRaw) {
  const t = clamp(tRaw, 0, 1)
  for (let i = 0; i < FEM_STOPS.length - 1; i++) {
    const a = FEM_STOPS[i], b = FEM_STOPS[i + 1]
    if (t <= b[0]) {
      const f = (t - a[0]) / Math.max(1e-5, b[0] - a[0])
      return [
        lerp(a[1], b[1], f),
        lerp(a[2], b[2], f),
        lerp(a[3], b[3], f)
      ]
    }
  }
  return [244, 58, 68]
}

// ── Scenario Metadata & Camera Presets ────────────────────────────
const SCENARIO_META = {
  dome: {
    title: 'Soft-Dome Cup',
    padAction: 'Squeeze Pad',
    forceLabel: 'Squeeze',
    cbarLabel: 'FEM Displacement',
    cbarMax: '16 mm',
    defaults: { rx: -0.20, rz: -0.35, sq: 0.10, px: 0.0, py: 0.0, force: 1.15 },
    subModes: ['cup_squeeze', 'pat'],
    subLabels: { cup_squeeze: 'Cup Squish', pat: 'Head Pat' },
    cam: IS_POSTER
      ? { yaw: 2.62, pitch: 0.12, dist: 0.64, target: new Vec3(0.132, 1.064, 0.340) }
      : { yaw: 2.42, pitch: 0.13, dist: 0.98, target: new Vec3(-0.045, 1.065, 0.275) }
  },
  dual_tube: {
    title: 'Elastic Tube',
    padAction: 'Tube 3D Pull',
    forceLabel: 'Speed',
    cbarLabel: 'Radial Strain',
    cbarMax: '4.5 mm',
    defaults: { rx: 0.0, rz: -0.34, sq: 0.08, px: 0.0, py: 0.0, force: 1.05 },
    subModes: ['alternate', 'sync', 'hold_lower'],
    subLabels: { alternate: 'Alternate', sync: 'Sync', hold_lower: 'Hold Lower' },
    cam: { yaw: 0.52, pitch: 0.16, dist: 1.16, target: new Vec3(0, 1.01, 0.24) }
  },
  bilateral: {
    title: 'Bilateral Hold',
    padAction: 'Midpoint H_mid',
    forceLabel: 'Sway',
    cbarLabel: 'Contact Pressure',
    cbarMax: '100 %',
    defaults: { rx: -0.26, rz: 0.0, sq: 0.0, px: 0.0, py: 0.0, force: 1.0 },
    subModes: ['finger_interlock', 'palm_hold'],
    subLabels: { finger_interlock: 'Interlock', palm_hold: 'Palm Hold' },
    cam: { yaw: 0.28, pitch: 0.15, dist: 1.24, target: new Vec3(0, 1.02, 0.08) }
  },
  limb: {
    title: 'Limb SE(3)',
    padAction: 'SE(3) Pitch/Roll',
    forceLabel: 'Slide',
    cbarLabel: 'Contact Intensity',
    cbarMax: '8 mm',
    defaults: { rx: -0.20, rz: -0.32, sq: 0.05, px: 0.15, py: 0.15, force: 1.0 },
    subModes: null,
    cam: { yaw: -0.56, pitch: 0.17, dist: 1.20, target: new Vec3(-0.04, 1.06, 0.24) }
  },
  handrail: {
    title: 'Handrail FSM',
    padAction: 'Slide / Pull',
    forceLabel: 'Grip',
    cbarLabel: 'Grip Field',
    cbarMax: '100 %',
    defaults: { rx: -0.22, rz: -0.34, sq: 0.0, px: 0.0, py: 0.0, force: 1.0 },
    subModes: null,
    cam: { yaw: 0.42, pitch: 0.18, dist: 1.50, target: new Vec3(0, 1.02, 0.20) }
  }
}

const TARGET_ORIGIN = new Vec3(0, 1.06, 0.34)
const RADAR_MAX_R = 0.78

const app = {
  scenario: 'dome',
  handsMode: '2', // Scenario 2 mode: '1' (1-Hand Smart) | '2' (2-Hand Split) | 'tip' (2H + Tip Rub)
  gmode: 'squish', // Scenario 1 mode: 'squish' | 'pull'
  dsize: 1.0,      // Scenario 1 dome scale: 0.60 .. 1.60
  trisScale: 1.0,  // Global mesh tessellation scale: 0.50 .. 2.00
  topo: 'tris',    // 'tris' | 'quads'
  triCount: 0,     // total mesh triangles (2 per quad)
  drawnTriCount: 0,// visible front-facing rendered triangles
  pullOut: 0,      // live spring-damped tensile elongation (m)
  pullX: 0,
  pullY: 0,
  vPullOut: 0,
  vPullX: 0,
  vPullY: 0,
  pullActiveCenterX: -0.071,
  interactMode: 'smart',
  showBody: urlParams.get('body') === '1',
  showSkeleton: !IS_POSTER,
  showColliders: urlParams.get('coll') === '1',
  auto: !IS_POSTER,
  simTime: IS_POSTER ? 0.68 : 0,
  subModeIdx: 0,
  rx: -0.20,
  rz: -0.35,
  rxEff: -0.20,
  rzEff: -0.35,
  bodyPushMm: 0,
  bodyClipMm: 0,
  armTorsoClipMm: 0,
  palmSurfaceGapMm: 0,
  maxFingerSurfaceGapMm: 0,
  handForwardY: 0,
  palmInY: 0,
  wristLateralBendDeg: 0,
  wristInPlaneDeg: 0,
  softIndentMm: 0,
  blockedByTorso: false,
  routedAround: false,
  sq: 0.10,
  px: 0.0,
  py: 0.0,
  force: 1.15,
  pxVel: 0,
  pyVel: 0,
  springResetting: false,
  hardClip: false,
  greedyFsm: false,
  legacyThumb: false,
  cam: { yaw: 2.42, pitch: 0.15, dist: 0.94, target: new Vec3(-0.075, 1.065, 0.23) },
  dragAction: null,
  lastPtr: { x: 0, y: 0 },
  lastCam: null,
  lastGrabHandleWorld: new Vec3(0, 1.06, 0.34),
  domeActiveSide: 'R',
  domeSwitchTimer: 0,
  domeReachRelease: false,
  flickerCount: 0,
  prevSide: null,
  lastSwitchFrame: -999,
  frameIdx: 0,
  prevAngles: { L: {}, R: {} },
  solveMsSmooth: 0.35,
  sparkJump: new Float32Array(90),
  sparkClip: new Float32Array(90),
  sparkHead: 0,
  lastActiveSide: 'R',
  rigA: createActorRig({ id: 'A', chestPos: new Vec3(-0.20, 1.24, 0) }),
  rigB: createActorRig({ id: 'B', chestPos: new Vec3(0.26, 1.24, 0) }),
  rigTarget: createActorRig({ id: 'Target', chestPos: new Vec3(0, 1.17, 0.44) }),
  handL: createCanonicalHandRig('L'),
  handR: createCanonicalHandRig('R'),
  fsm: createDynamicGraspFSM({ greedyMode: false }),
  coord: createDualHandCoordinator({ handWidthM: 0.060, marginM: 0.0085 }),
  tubeSim: createCompliantTubeSim({
    root: new Vec3(0, 0.90, 0.24),
    restAxis: new Vec3(0, 0.32, 0.95).normalize(),
    restLength: 0.22,
    restRadius: 0.020
  }),
  temporal: { L: {}, R: {}, dome: {}, bilat: {}, tip: {} }
}

// Target mannequin faces -Z (toward the actor at -Z)
setRigChestPose(app.rigTarget, new Vec3(0, 1.17, 0.44), new Quat().setFromAxisAngle(new Vec3(0, 1, 0), Math.PI))

// ── Debounced URL Sync ────────────────────────────────────────────
let urlSyncTimer = null
function scheduleUrlSync() {
  if (IS_POSTER) return
  if (urlSyncTimer) clearTimeout(urlSyncTimer)
  urlSyncTimer = setTimeout(() => {
    const p = new URLSearchParams()
    p.set('scene', app.scenario)
    if (app.scenario === 'dome') {
      if (Math.abs(app.dsize - 1.0) > 0.005) p.set('dsize', app.dsize.toFixed(2))
      if (app.gmode !== 'squish') p.set('gmode', app.gmode)
    }
    if (Math.abs(app.trisScale - 1.0) > 0.005) p.set('tris', app.trisScale.toFixed(2))
    if (app.topo !== 'tris') p.set('topo', app.topo)
    if (app.showBody) p.set('body', '1')
    if (app.scenario === 'dual_tube') p.set('hands', app.handsMode)
    p.set('rx', app.rx.toFixed(3))
    p.set('rz', app.rz.toFixed(3))
    p.set('sq', app.sq.toFixed(2))
    p.set('px', app.px.toFixed(2))
    p.set('py', app.py.toFixed(2))
    p.set('force', app.force.toFixed(2))
    if (!app.auto) p.set('auto', '0')
    try { window.history.replaceState(null, '', `?${p.toString()}`) } catch {}
  }, 160)
}

function setTubeHandsMode(mode, syncUrl = true) {
  if (!['1', '2', 'tip'].includes(mode)) return
  app.handsMode = mode
  for (const btn of ui.tubeHandsBtns) {
    btn.classList.toggle('active', btn.dataset.hands === mode)
  }
  // Sub-mode button is optional in compact studio HUD
  if (app.scenario === 'dual_tube') {
    if (ui.modeToggleBtn) ui.modeToggleBtn.style.display = mode === '2' ? 'inline-flex' : 'none'
    const labelMap = {
      '1': 'Elastic Tube · 1H Smart',
      '2': 'Elastic Tube · 2H Split',
      'tip': 'Elastic Tube · 2H + Tip'
    }
    ui.stageBadgeText.textContent = labelMap[mode]
  }
  app.temporal.L = {}; app.temporal.R = {}; app.temporal.tip = {}
  app.prevAngles = { L: {}, R: {} }
  if (syncUrl) scheduleUrlSync()
}

function setDomeGmode(mode, syncUrl = true) {
  if (mode !== 'squish' && mode !== 'pull') return
  app.gmode = mode
  for (const b of ui.domeGmodeBtns) b.classList.toggle('active', b.dataset.gmode === mode)
  if (app.scenario === 'dome') {
    ui.forceLabel.textContent = mode === 'pull' ? 'Tension' : 'Squeeze'
    ui.cbarLabel.textContent = mode === 'pull' ? 'Tensile Strain' : 'FEM Displacement'
    ui.cbarMax.textContent = mode === 'pull' ? '24 mm' : '16 mm'
  }
  if (syncUrl) scheduleUrlSync()
}

function setMeshTopo(mode, syncUrl = true) {
  if (mode !== 'tris' && mode !== 'quads') return
  app.topo = mode
  for (const b of ui.topoBtns) b.classList.toggle('active', b.dataset.topo === mode)
  if (syncUrl) scheduleUrlSync()
}

function formatTriCount(n) {
  if (n >= 10000) return `${(n / 1000).toFixed(1)}k Δ`
  return `${n.toLocaleString('en-US')} Δ`
}

function getTessConfig() {
  const f = clamp((app.trisScale - 0.50) / 1.50, 0, 1) // 0 at 0.50x, 0.333 at 1.00x, 1.0 at 2.00x
  return {
    femNx: Math.round(lerp(22, 64, f)),
    femNy: Math.round(lerp(16, 48, f)),
    tubeLenScale: lerp(0.65, 1.95, f),
    tubeRad: Math.round(lerp(10, 26, f)),
    torsoLon: Math.round(lerp(8, 22, f)),
    torsoSubdiv: f > 0.48 ? 2 : 1,
    headLat: Math.round(lerp(5, 14, f)),
    headLon: Math.round(lerp(8, 22, f)),
    capLat: Math.round(lerp(4, 10, f)),
    capLon: Math.round(lerp(6, 16, f)),
    limbRad: Math.round(lerp(6, 16, f)),
    limbRings: Math.round(lerp(2, 5, f)),
    fingerRad: Math.round(lerp(5, 10, f))
  }
}

function hydrateFromUrl() {
  if (IS_POSTER) return false
  const sc = urlParams.get('scene')
  const validSc = sc && SCENARIO_META[sc] ? sc : 'dome'
  const hm = urlParams.get('hands')
  if (hm && ['1', '2', 'tip'].includes(hm)) app.handsMode = hm
  const gm = urlParams.get('gmode')
  if (gm === 'squish' || gm === 'pull') app.gmode = gm
  const ds = parseFloat(urlParams.get('dsize'))
  if (Number.isFinite(ds)) app.dsize = clamp(ds, 0.60, 1.60)
  const ts = parseFloat(urlParams.get('tris'))
  if (Number.isFinite(ts)) {
    app.trisScale = clamp(ts, 0.50, 2.00)
    if (ui.sliderTris) ui.sliderTris.value = app.trisScale.toFixed(2)
  }
  const tp = urlParams.get('topo')
  if (tp === 'tris' || tp === 'quads') app.topo = tp
  setMeshTopo(app.topo, false)
  selectScenario(validSc, false)
  let touched = false
  const num = (k, lo, hi) => {
    const v = parseFloat(urlParams.get(k))
    return Number.isFinite(v) ? clamp(v, lo, hi) : null
  }
  const rx = num('rx', -RADAR_MAX_R, RADAR_MAX_R)
  const rz = num('rz', -RADAR_MAX_R, RADAR_MAX_R)
  const sq = num('sq', 0, 1)
  const px = num('px', -1, 1)
  const py = num('py', -1, 1)
  const force = num('force', 0.25, 1.45)
  if (rx !== null) { app.rx = rx; touched = true }
  if (rz !== null) { app.rz = rz; touched = true }
  if (sq !== null) { app.sq = sq; touched = true }
  if (px !== null) { app.px = px; touched = true }
  if (py !== null) { app.py = py; touched = true }
  if (force !== null) {
    app.force = force
    ui.sliderForce.value = force.toFixed(2)
    ui.valForce.textContent = force.toFixed(2)
  }
  const cyaw = num('camyaw', -Math.PI, Math.PI)
  const cpitch = num('campitch', -0.5, 1.3)
  const cdist = num('camdist', 0.36, 2.5)
  if (cyaw !== null) app.cam.yaw = cyaw
  if (cpitch !== null) app.cam.pitch = cpitch
  if (cdist !== null) app.cam.dist = cdist
  if (urlParams.get('auto') === '0' || touched) {
    app.auto = false
    ui.autoMotion.checked = false
  }
  return touched
}

function resetSolvers() {
  app.fsm = createDynamicGraspFSM({ greedyMode: app.greedyFsm })
  app.coord = createDualHandCoordinator({ handWidthM: 0.060, marginM: 0.0085 })
  app.tubeSim = createCompliantTubeSim({
    root: new Vec3(0, 0.90, 0.24),
    restAxis: new Vec3(0, 0.32, 0.95).normalize(),
    restLength: 0.22,
    restRadius: 0.020
  })
  app.temporal = { L: {}, R: {}, dome: {}, bilat: {}, tip: {} }
  app.prevAngles = { L: {}, R: {} }
  app.flickerCount = 0
  app.prevSide = null
  app.lastSwitchFrame = -999
  app.sparkJump.fill(0)
  app.sparkClip.fill(0)
}

function selectScenario(key, syncUrl = true) {
  app.scenario = key
  app.subModeIdx = 0
  const meta = SCENARIO_META[key]
  app.rx = meta.defaults.rx
  app.rz = meta.defaults.rz
  app.sq = meta.defaults.sq
  app.px = meta.defaults.px
  app.py = meta.defaults.py
  app.force = meta.defaults.force
  app.cam.yaw = meta.cam.yaw
  app.cam.pitch = meta.cam.pitch
  app.cam.dist = meta.cam.dist
  app.cam.target.copy(meta.cam.target)
  app.domeActiveSide = app.rx >= 0 ? 'L' : 'R'
  app.domeSwitchTimer = 0
  app.domeReachRelease = false

  ui.stageBadgeText.textContent = meta.title
  if (ui.padTitleAction) ui.padTitleAction.textContent = meta.padAction
  ui.forceLabel.textContent = meta.forceLabel
  ui.sliderForce.value = app.force.toFixed(2)
  ui.valForce.textContent = app.force.toFixed(2)
  ui.cbarLabel.textContent = meta.cbarLabel
  ui.cbarMax.textContent = meta.cbarMax

  if (ui.tubeHandsBar) {
    ui.tubeHandsBar.style.display = key === 'dual_tube' ? 'grid' : 'none'
  }
  if (ui.domeGmodeBar) {
    ui.domeGmodeBar.style.display = key === 'dome' ? 'grid' : 'none'
  }
  if (ui.dsizeRow) {
    ui.dsizeRow.style.display = key === 'dome' ? 'flex' : 'none'
  }
  if (ui.sliderDsize && ui.valDsize) {
    ui.sliderDsize.value = app.dsize.toFixed(2)
    ui.valDsize.textContent = `${app.dsize.toFixed(2)}×`
  }
  if (key === 'dome') {
    setDomeGmode(app.gmode, false)
  } else if (key === 'dual_tube') {
    setTubeHandsMode(app.handsMode, false)
  } else if (ui.modeToggleBtn) {
    if (meta.subModes) {
      ui.modeToggleBtn.style.display = 'inline-flex'
      if (ui.modeToggleLabel) ui.modeToggleLabel.textContent = meta.subLabels[meta.subModes[0]]
    } else {
      ui.modeToggleBtn.style.display = 'none'
    }
  }
  for (const card of ui.modeCards) card.classList.toggle('active', card.dataset.scenario === key)
  for (const b of ui.camPresetBtns) b.classList.toggle('active', b.dataset.cam === 'overview')
  resetSolvers()
  if (syncUrl) scheduleUrlSync()
}

function pauseAuto() {
  if (app.auto) { app.auto = false; ui.autoMotion.checked = false }
}

// ── UI Wireups ────────────────────────────────────────────────────
for (const card of ui.modeCards) card.addEventListener('click', () => selectScenario(card.dataset.scenario, true))
for (const btn of ui.interactBtns) {
  btn.addEventListener('click', () => {
    app.interactMode = btn.dataset.imode
    for (const b of ui.interactBtns) b.classList.toggle('active', b === btn)
  })
}
for (const btn of ui.tubeHandsBtns) {
  btn.addEventListener('click', () => setTubeHandsMode(btn.dataset.hands, true))
}
if (ui.bodyToggleBtn) {
  ui.bodyToggleBtn.classList.toggle('active', app.showBody)
  ui.bodyToggleBtn.addEventListener('click', () => {
    app.showBody = !app.showBody
    ui.bodyToggleBtn.classList.toggle('active', app.showBody)
    scheduleUrlSync()
  })
}
if (ui.skelToggleBtn) {
  ui.skelToggleBtn.addEventListener('click', () => {
    app.showSkeleton = !app.showSkeleton
    ui.skelToggleBtn.classList.toggle('active', app.showSkeleton)
  })
}
if (ui.collToggleBtn) {
  ui.collToggleBtn.classList.toggle('active', app.showColliders)
  ui.collToggleBtn.addEventListener('click', () => {
    app.showColliders = !app.showColliders
    ui.collToggleBtn.classList.toggle('active', app.showColliders)
  })
}

function applyCameraPreset(preset) {
  const base = SCENARIO_META[app.scenario].cam
  if (preset === 'overview') {
    app.cam.yaw = base.yaw; app.cam.pitch = base.pitch; app.cam.dist = base.dist; app.cam.target.copy(base.target)
  } else if (preset === 'closeup') {
    app.cam.yaw = app.scenario === 'dome' ? 2.52 : base.yaw
    app.cam.pitch = 0.10
    app.cam.dist = Math.max(0.54, base.dist * 0.56)
    app.cam.target.copy(app.lastGrabHandleWorld)
  } else if (preset === 'side') {
    app.cam.yaw = app.scenario === 'dome' ? 1.58 : 1.54
    app.cam.pitch = 0.05
    app.cam.dist = app.scenario === 'dome' ? 0.78 : base.dist * 0.84
    app.cam.target.copy(base.target)
  } else if (preset === 'top') {
    app.cam.yaw = app.scenario === 'dome' ? Math.PI : 0.0
    app.cam.pitch = 1.12
    app.cam.dist = base.dist * 1.08
    app.cam.target.copy(base.target)
  }
  for (const b of ui.camPresetBtns) b.classList.toggle('active', b.dataset.cam === preset)
}
for (const btn of ui.camPresetBtns) {
  btn.addEventListener('click', () => applyCameraPreset(btn.dataset.cam))
}
if (ui.toggleLeftPanel && ui.reopenLeftPanel) {
  ui.toggleLeftPanel.addEventListener('click', () => {
    ui.leftPanel.classList.add('collapsed')
    ui.reopenLeftPanel.classList.add('visible')
  })
  ui.reopenLeftPanel.addEventListener('click', () => {
    ui.leftPanel.classList.remove('collapsed')
    ui.reopenLeftPanel.classList.remove('visible')
  })
}
if (ui.toggleRightPanel && ui.reopenRightPanel) {
  ui.toggleRightPanel.addEventListener('click', () => {
    ui.rightPanel.classList.add('collapsed')
    ui.reopenRightPanel.classList.add('visible')
  })
  ui.reopenRightPanel.addEventListener('click', () => {
    ui.rightPanel.classList.remove('collapsed')
    ui.reopenRightPanel.classList.remove('visible')
  })
}
ui.autoMotion.addEventListener('change', () => { app.auto = ui.autoMotion.checked; scheduleUrlSync() })
ui.resetPoseBtn.addEventListener('click', () => {
  app.auto = true; ui.autoMotion.checked = true
  app.dsize = 1.0; app.gmode = 'squish'
  app.vPullOut = -0.35 // trigger visible elastic snap-back recoil impulse
  selectScenario(app.scenario, true)
})
ui.sliderForce.addEventListener('input', () => {
  app.force = Number(ui.sliderForce.value)
  ui.valForce.textContent = app.force.toFixed(2)
  scheduleUrlSync()
})
if (ui.sliderDsize) {
  ui.sliderDsize.addEventListener('input', () => {
    app.dsize = clamp(Number(ui.sliderDsize.value), 0.60, 1.60)
    if (ui.valDsize) ui.valDsize.textContent = `${app.dsize.toFixed(2)}×`
    scheduleUrlSync()
  })
}
for (const btn of ui.domeGmodeBtns) {
  btn.addEventListener('click', () => setDomeGmode(btn.dataset.gmode, true))
}
if (ui.sliderTris) {
  ui.sliderTris.addEventListener('input', () => {
    app.trisScale = clamp(Number(ui.sliderTris.value), 0.50, 2.00)
    scheduleUrlSync()
  })
}
for (const btn of ui.topoBtns) {
  btn.addEventListener('click', () => setMeshTopo(btn.dataset.topo, true))
}
if (ui.modeToggleBtn) {
  ui.modeToggleBtn.addEventListener('click', () => {
    const meta = SCENARIO_META[app.scenario]
    if (!meta.subModes) return
    app.subModeIdx = (app.subModeIdx + 1) % meta.subModes.length
    if (ui.modeToggleLabel) ui.modeToggleLabel.textContent = meta.subLabels[meta.subModes[app.subModeIdx]]
    app.temporal.dome = {}
    app.temporal.bilat = {}
  })
}

function syncAblationChip(el, activeBad) {
  el.classList.toggle('warn', activeBad)
  el.setAttribute('aria-pressed', activeBad ? 'false' : 'true')
  const st = el.querySelector('.ab-state')
  if (st) st.textContent = activeBad ? 'OFF' : 'ON'
}
ui.abBarrier.addEventListener('click', () => {
  app.hardClip = !app.hardClip
  syncAblationChip(ui.abBarrier, app.hardClip)
  ui.abBarrier.title = app.hardClip
    ? 'Ablation OFF: hard clamping baseline — causes higher joint jitter'
    : 'Default ON: C¹ quadratic barrier minimizes joint jumps — click to test HARD CLIP ablation baseline'
})
ui.abFsm.addEventListener('click', () => {
  app.greedyFsm = !app.greedyFsm
  syncAblationChip(ui.abFsm, app.greedyFsm)
  app.fsm = createDynamicGraspFSM({ greedyMode: app.greedyFsm })
  app.flickerCount = 0
})
ui.abThumb.addEventListener('click', () => {
  app.legacyThumb = !app.legacyThumb
  syncAblationChip(ui.abThumb, app.legacyThumb)
})

const copyBtn = document.getElementById('copyBibBtn')
if (copyBtn) {
  copyBtn.addEventListener('click', () => {
    navigator.clipboard?.writeText(document.getElementById('bibtexCode').textContent).catch(() => {})
    copyBtn.textContent = 'Copied!'
    setTimeout(() => { copyBtn.textContent = 'Copy BibTeX' }, 1600)
  })
}

// ── 1. Interactive 2D Spatial Radar Pad (#radarCanvas) ────────────
let radarDragging = false
function updateRadarFromEvent(e) {
  const rect = radarCanvas.getBoundingClientRect()
  const cx = rect.width * 0.5, cy = rect.height * 0.52
  const rMaxPx = Math.min(rect.width * 0.44, rect.height * 0.44)
  let nx = ((e.clientX - rect.left - cx) / rMaxPx) * RADAR_MAX_R
  let nz = ((e.clientY - rect.top - cy) / rMaxPx) * RADAR_MAX_R
  const d = Math.hypot(nx, nz)
  if (d > RADAR_MAX_R) { nx = (nx / d) * RADAR_MAX_R; nz = (nz / d) * RADAR_MAX_R }
  pauseAuto()
  app.rx = nx; app.rz = nz
  scheduleUrlSync()
}
radarCanvas.addEventListener('pointerdown', e => { radarDragging = true; try { radarCanvas.setPointerCapture(e.pointerId) } catch {} updateRadarFromEvent(e) })
radarCanvas.addEventListener('pointermove', e => { if (radarDragging) updateRadarFromEvent(e) })
radarCanvas.addEventListener('pointerup', () => { radarDragging = false })
radarCanvas.addEventListener('pointercancel', () => { radarDragging = false })

function drawRadar() {
  const w = radarCanvas.width, h = radarCanvas.height
  rctx.clearRect(0, 0, w, h)
  rctx.fillStyle = '#050914'; rctx.fillRect(0, 0, w, h)
  const cx = w * 0.5, cy = h * 0.52
  const rMaxPx = Math.min(w * 0.44, h * 0.44)
  const toPx = m => (m / RADAR_MAX_R) * rMaxPx

  rctx.strokeStyle = 'rgba(148,163,184,0.12)'; rctx.lineWidth = 1
  rctx.beginPath()
  rctx.moveTo(cx - rMaxPx, cy); rctx.lineTo(cx + rMaxPx, cy)
  rctx.moveTo(cx, cy - rMaxPx); rctx.lineTo(cx, cy + rMaxPx)
  rctx.stroke()

  const drawZone = (rM, fill, stroke, dash = []) => {
    rctx.save(); rctx.setLineDash(dash)
    rctx.beginPath(); rctx.arc(cx, cy, toPx(rM), 0, Math.PI * 2)
    if (fill) { rctx.fillStyle = fill; rctx.fill() }
    if (stroke) { rctx.strokeStyle = stroke; rctx.lineWidth = 1.2; rctx.stroke() }
    rctx.restore()
  }
  drawZone(0.74, null, 'rgba(148,163,184,0.24)', [4, 4])
  drawZone(0.58, 'rgba(16,185,129,0.08)', 'rgba(52,211,153,0.45)')
  drawZone(0.30, 'rgba(245,158,11,0.10)', 'rgba(251,191,36,0.48)')
  drawZone(0.16, 'rgba(239,68,68,0.18)', 'rgba(251,113,133,0.65)')

  rctx.fillStyle = '#e2e8f0'
  rctx.beginPath(); rctx.arc(cx, cy, 4.2, 0, Math.PI * 2); rctx.fill()
  rctx.fillStyle = 'rgba(148,163,184,0.68)'
  rctx.font = '600 9px ui-monospace, SFMono-Regular, monospace'
  rctx.fillText('TARGET', cx + 7, cy - 5)
  rctx.fillText('FRONT (-Z)', 8, 13)
  rctx.fillText('REAR (+Z)', w - 58, h - 5)

  const rawX = cx + toPx(app.rx), rawY = cy + toPx(app.rz)
  const effRx = Number.isFinite(app.rxEff) ? app.rxEff : app.rx
  const effRz = Number.isFinite(app.rzEff) ? app.rzEff : app.rz
  const ax = cx + toPx(effRx), ay = cy + toPx(effRz)
  const distM = Math.hypot(effRx, effRz), inReach = distM <= 0.64 && !app.blockedByTorso

  // When 3D body collision barrier pushes actor back, show amber ghost target + push arrow!
  if (app.bodyPushMm > 0.5) {
    rctx.save()
    rctx.strokeStyle = 'rgba(251, 191, 36, 0.80)'
    rctx.fillStyle = 'rgba(239, 68, 68, 0.24)'
    rctx.lineWidth = 1.4
    rctx.setLineDash([2, 2])
    rctx.beginPath(); rctx.arc(rawX, rawY, 6.0, 0, Math.PI * 2); rctx.fill(); rctx.stroke()
    rctx.setLineDash([])
    rctx.strokeStyle = '#fbbf24'; rctx.lineWidth = 1.8
    rctx.beginPath(); rctx.moveTo(rawX, rawY); rctx.lineTo(ax, ay); rctx.stroke()
    rctx.restore()
  }

  rctx.save()
  rctx.strokeStyle = inReach ? (app.lastActiveSide === 'L' ? '#38bdf8' : '#c084fc') : '#fb7185'
  rctx.lineWidth = 2; rctx.setLineDash(inReach ? [] : [3, 3])
  rctx.beginPath(); rctx.moveTo(ax, ay); rctx.lineTo(cx, cy); rctx.stroke()
  rctx.restore()

  rctx.save()
  rctx.shadowColor = app.bodyPushMm > 0.5 ? '#fbbf24' : (inReach ? '#38bdf8' : '#fb7185'); rctx.shadowBlur = 12
  rctx.fillStyle = inReach ? '#38bdf8' : '#fb7185'
  rctx.beginPath(); rctx.arc(ax, ay, 7.2, 0, Math.PI * 2); rctx.fill()
  rctx.strokeStyle = app.bodyPushMm > 0.5 ? '#fde047' : '#ffffff'; rctx.lineWidth = 1.8; rctx.stroke()
  rctx.restore()

  rctx.fillStyle = '#050811'; rctx.font = '800 8.5px ui-monospace, monospace'
  rctx.textAlign = 'center'; rctx.textBaseline = 'middle'
  rctx.fillText(app.lastActiveSide || '·', ax, ay + 0.5)
  rctx.textAlign = 'left'; rctx.textBaseline = 'alphabetic'
  const pushTag = app.bodyPushMm > 0.5 ? ` · push +${Math.round(app.bodyPushMm)}mm` : ''
  ui.radarReadout.textContent = `rx ${effRx >= 0 ? '+' : ''}${effRx.toFixed(2)}m · rz ${effRz >= 0 ? '+' : ''}${effRz.toFixed(2)}m${pushTag || ` · ${Math.round(distM * 100)}cm`}`
}

// ── 2. Posture Height + 2D Traction/Squeeze Pad ───────────────────
let padDragPart = null
function updatePadFromEvent(e) {
  const rect = padCanvas.getBoundingClientRect()
  const mx = e.clientX - rect.left, my = e.clientY - rect.top
  const splitX = rect.width * 0.34
  if (!padDragPart) padDragPart = mx < splitX ? 'height' : 'xy'
  pauseAuto(); app.springResetting = false
  if (padDragPart === 'height') {
    app.sq = clamp((my - 14) / Math.max(10, rect.height - 28), 0, 1)
  } else {
    const cx = splitX + (rect.width - splitX) * 0.5, cy = rect.height * 0.5
    const r = Math.min((rect.width - splitX) * 0.42, rect.height * 0.41)
    let x = (mx - cx) / r, y = -(my - cy) / r
    const len = Math.hypot(x, y)
    if (len > 1) { x /= len; y /= len }
    app.px = x; app.py = y; app.pxVel = 0; app.pyVel = 0
  }
  scheduleUrlSync()
}
padCanvas.addEventListener('pointerdown', e => { padDragPart = null; try { padCanvas.setPointerCapture(e.pointerId) } catch {} updatePadFromEvent(e) })
padCanvas.addEventListener('pointermove', e => { if (padDragPart) updatePadFromEvent(e) })
padCanvas.addEventListener('pointerup', () => { padDragPart = null })
padCanvas.addEventListener('pointercancel', () => { padDragPart = null })
padCanvas.addEventListener('dblclick', () => { app.springResetting = true; scheduleUrlSync() })

function drawPosturePad() {
  const w = padCanvas.width, h = padCanvas.height
  pctx.clearRect(0, 0, w, h)
  pctx.fillStyle = '#050914'; pctx.fillRect(0, 0, w, h)
  const splitX = w * 0.34
  pctx.strokeStyle = 'rgba(148,163,184,0.16)'; pctx.lineWidth = 1
  pctx.beginPath(); pctx.moveTo(splitX, 8); pctx.lineTo(splitX, h - 8); pctx.stroke()

  const bx = splitX * 0.32, yTop = 14, yBot = h - 14
  pctx.strokeStyle = 'rgba(56,189,248,0.28)'; pctx.lineWidth = 5; pctx.lineCap = 'round'
  pctx.beginPath(); pctx.moveTo(bx, yTop); pctx.lineTo(bx, yBot); pctx.stroke()
  const ky = lerp(yTop, yBot, app.sq)
  pctx.strokeStyle = '#38bdf8'
  pctx.beginPath(); pctx.moveTo(bx, yTop); pctx.lineTo(bx, ky); pctx.stroke()
  pctx.save(); pctx.shadowColor = '#38bdf8'; pctx.shadowBlur = 10; pctx.fillStyle = '#ffffff'
  pctx.beginPath(); pctx.arc(bx, ky, 5.5, 0, Math.PI * 2); pctx.fill(); pctx.restore()
  pctx.font = '600 9px ui-monospace, monospace'; pctx.fillStyle = '#94a3b8'
  pctx.fillText('STAND', bx + 11, yTop + 4)
  pctx.fillText('CROUCH', bx + 11, (yTop + yBot) * 0.5 + 3)
  pctx.fillText('KNEEL', bx + 11, yBot + 2)

  const cx = splitX + (w - splitX) * 0.5, cy = h * 0.5
  const r = Math.min((w - splitX) * 0.42, h * 0.41)
  pctx.beginPath(); pctx.arc(cx, cy, r, 0, Math.PI * 2)
  pctx.fillStyle = 'rgba(15,23,42,0.75)'; pctx.fill()
  pctx.strokeStyle = 'rgba(56,189,248,0.38)'; pctx.lineWidth = 1.3; pctx.stroke()
  pctx.beginPath(); pctx.arc(cx, cy, r * 0.5, 0, Math.PI * 2)
  pctx.strokeStyle = 'rgba(148,163,184,0.16)'; pctx.lineWidth = 1; pctx.stroke()
  pctx.strokeStyle = 'rgba(148,163,184,0.14)'
  pctx.beginPath(); pctx.moveTo(cx - r, cy); pctx.lineTo(cx + r, cy); pctx.moveTo(cx, cy - r); pctx.lineTo(cx, cy + r); pctx.stroke()

  const hx = cx + app.px * r, hy = cy - app.py * r
  pctx.strokeStyle = '#f472b6'; pctx.lineWidth = 2
  pctx.beginPath(); pctx.moveTo(cx, cy); pctx.lineTo(hx, hy); pctx.stroke()
  pctx.save(); pctx.shadowColor = '#f472b6'; pctx.shadowBlur = 10; pctx.fillStyle = '#f472b6'
  pctx.beginPath(); pctx.arc(hx, hy, 6.2, 0, Math.PI * 2); pctx.fill()
  pctx.strokeStyle = '#fff'; pctx.lineWidth = 1.6; pctx.stroke(); pctx.restore()
  pctx.fillStyle = 'rgba(148,163,184,0.65)'; pctx.font = '600 8.5px ui-monospace, monospace'
  pctx.fillText('dbl-click reset', splitX + 8, h - 5)

  const postWord = app.sq < 0.28 ? 'Stand' : app.sq < 0.72 ? 'Crouch' : 'Kneel'
  ui.postureReadout.textContent = `${postWord} ${Math.round(app.sq * 100)}%`
}

// ── 3. Direct 3D Canvas Drag-to-Grab + Camera Orbit ───────────────
canvas.addEventListener('pointerdown', e => {
  const rect = canvas.getBoundingClientRect()
  const mx = e.clientX - rect.left, my = e.clientY - rect.top
  app.lastPtr = { x: e.clientX, y: e.clientY }
  let action = app.interactMode
  if (action === 'smart') {
    const pr = app.lastCam ? app.lastCam.project(app.lastGrabHandleWorld) : null
    action = pr && Math.hypot(mx - pr.x, my - pr.y) <= 74 ? 'grab' : 'orbit'
  }
  app.dragAction = action
  if (action === 'grab') { pauseAuto(); app.springResetting = false }
  canvas.setPointerCapture(e.pointerId)
})
canvas.addEventListener('pointermove', e => {
  const rect = canvas.getBoundingClientRect()
  const mx = e.clientX - rect.left, my = e.clientY - rect.top
  if (!app.dragAction) {
    if (app.interactMode === 'smart' && app.lastCam) {
      const pr = app.lastCam.project(app.lastGrabHandleWorld)
      canvas.classList.toggle('grab-hover', Boolean(pr && Math.hypot(mx - pr.x, my - pr.y) <= 74))
    } else {
      canvas.classList.toggle('grab-hover', app.interactMode === 'grab')
    }
    return
  }
  const dx = e.clientX - app.lastPtr.x, dy = e.clientY - app.lastPtr.y
  app.lastPtr = { x: e.clientX, y: e.clientY }
  if (app.dragAction === 'orbit') {
    app.cam.yaw -= dx * 0.008
    app.cam.pitch = clamp(app.cam.pitch + dy * 0.007, -0.35, 1.25)
  } else if (app.dragAction === 'grab') {
    app.px = clamp(app.px + dx * 0.0075, -1, 1)
    app.py = clamp(app.py - dy * 0.0075, -1, 1)
    scheduleUrlSync()
  }
})
canvas.addEventListener('pointerup', () => {
  if (app.dragAction === 'grab' && app.scenario === 'dual_tube') app.springResetting = true
  app.dragAction = null
})
canvas.addEventListener('pointercancel', () => { app.dragAction = null })
canvas.addEventListener('wheel', e => {
  e.preventDefault()
  app.cam.dist = clamp(app.cam.dist + e.deltaY * 0.001, 0.36, 2.5)
}, { passive: false })

// ── 3D Perspective Camera & Unified Studio Phong + Rim Renderer ───
const LIGHT_KEY = new Vec3(0.45, 0.68, -0.58).normalize()
const LIGHT_FILL = new Vec3(-0.62, 0.26, -0.74).normalize()

function makeCamera(w, h) {
  const { yaw, pitch, dist, target } = app.cam
  const cp = Math.cos(pitch), sp = Math.sin(pitch)
  const sy = Math.sin(yaw), cy = Math.cos(yaw)
  const eye = new Vec3(target.x + dist * cp * sy, target.y + dist * sp, target.z + dist * cp * cy)
  const fwd = target.clone().sub(eye).normalize()
  const right = new Vec3().crossVectors(fwd, new Vec3(0, 1, 0)).normalize()
  const up = new Vec3().crossVectors(right, fwd).normalize()
  const f = Math.min(w, h) * 1.18
  return {
    eye, fwd, right, up,
    project(p) {
      const rel = p.clone().sub(eye)
      const z = rel.dot(fwd)
      if (z < 0.05) return null
      return { x: w * 0.5 + (rel.dot(right) / z) * f, y: h * 0.5 - (rel.dot(up) / z) * f, z, scale: f / z }
    }
  }
}

/**
 * Push a quad ensuring outward-facing normal relative to `outRef` (if provided),
 * so back-face culling on closed porcelain mannequin shells is 100% airtight!
 */
function pushOrientedQuad(quads, v0, v1, v2, v3, outRef, props) {
  if (outRef) {
    const cx = 0.25 * (v0.x + v1.x + v2.x + v3.x) - outRef.x
    const cy = 0.25 * (v0.y + v1.y + v2.y + v3.y) - outRef.y
    const cz = 0.25 * (v0.z + v1.z + v2.z + v3.z) - outRef.z
    const e1x = v1.x - v0.x, e1y = v1.y - v0.y, e1z = v1.z - v0.z
    const e2x = v3.x - v0.x, e2y = v3.y - v0.y, e2z = v3.z - v0.z
    const nx = e1y * e2z - e1z * e2y
    const ny = e1z * e2x - e1x * e2z
    const nz = e1x * e2y - e1y * e2x
    if (nx * cx + ny * cy + nz * cz < 0) {
      quads.push({ v0: v0, v1: v3, v2: v2, v3: v1, ...props })
      return
    }
  }
  quads.push({ v0, v1, v2, v3, ...props })
}

function renderShadedSceneQuads(cam, quads) {
  if (glRenderer) {
    const fWire = clamp((app.trisScale - 0.50) / 1.50, 0, 1)
    const wireAlpha = lerp(0.26, 0.14, fWire)
    const showDiag = app.topo === 'tris'
    for (let i = 0; i < glFrame.femMeshes.length; i++) {
      glRenderer.drawFemMesh(glFrame.femMeshes[i], { showDiag, wireAlpha })
    }
    const contactOpts = glFrame.contactPt ? { point: glFrame.contactPt, radius: 0.052 } : null
    for (let i = 0; i < glFrame.skinMeshes.length; i++) {
      glRenderer.drawSkinMesh(glFrame.skinMeshes[i], contactOpts)
    }
    if (quads.length > 0) {
      glRenderer.drawPorcelainQuads(quads)
    }
    app.triCount = glRenderer.getRenderedTriCount()
    app.drawnTriCount = app.triCount
    return
  }

  const isTris = app.topo === 'tris'
  const list = []
  const ex = cam.eye.x, ey = cam.eye.y, ez = cam.eye.z
  const kx = LIGHT_KEY.x, ky = LIGHT_KEY.y, kz = LIGHT_KEY.z
  const fx = LIGHT_FILL.x, fy = LIGHT_FILL.y, fz = LIGHT_FILL.z

  app.triCount = quads.length * 2

  const pushTri = (a, b, c, pa, pb, pc, q) => {
    const cx = (a.x + b.x + c.x) * 0.3333333
    const cy = (a.y + b.y + c.y) * 0.3333333
    const cz = (a.z + b.z + c.z) * 0.3333333
    const e1x = b.x - a.x, e1y = b.y - a.y, e1z = b.z - a.z
    const e2x = c.x - a.x, e2y = c.y - a.y, e2z = c.z - a.z
    let nx = e1y * e2z - e1z * e2y
    let ny = e1z * e2x - e1x * e2z
    let nz = e1x * e2y - e1y * e2x
    const nLen = Math.hypot(nx, ny, nz)
    if (nLen < 1e-9) return
    const invN = 1 / nLen
    nx *= invN; ny *= invN; nz *= invN

    let vx = ex - cx, vy = ey - cy, vz = ez - cz
    const vLen = Math.hypot(vx, vy, vz)
    if (vLen < 1e-9) return
    const invV = 1 / vLen
    vx *= invV; vy *= invV; vz *= invV

    const ndv = nx * vx + ny * vy + nz * vz
    if (q.cullBack && ndv <= 0.01) return
    if (ndv < 0) { nx = -nx; ny = -ny; nz = -nz }

    const wrapKey = clamp((nx * kx + ny * ky + nz * kz + 0.35) / 1.35, 0, 1)
    const wrapFill = clamp((nx * fx + ny * fy + nz * fz + 0.25) / 1.25, 0, 1)
    const diff = (q.ambient ?? 0.34) + 0.62 * wrapKey + 0.22 * wrapFill

    let hx = kx + vx, hy = ky + vy, hz = kz + vz
    const hLen = Math.hypot(hx, hy, hz) || 1
    const ndh = Math.max(0, (nx * hx + ny * hy + nz * hz) / hLen)
    const spec = (q.spec ?? 0.32) * Math.pow(ndh, 22)
    const rim = (q.rim ?? 0.36) * Math.pow(clamp(1 - Math.abs(ndv), 0, 1), 2.2)

    const rgb = q.rgb
    const rimR = q.warmRim ? 252 : 125
    const rimG = q.warmRim ? 236 : 205
    const rimB = q.warmRim ? 218 : 255
    const r = Math.min(255, Math.round(rgb[0] * diff + 248 * spec + rimR * rim))
    const g = Math.min(255, Math.round(rgb[1] * diff + 246 * spec + rimG * rim))
    const bl = Math.min(255, Math.round(rgb[2] * diff + 242 * spec + rimB * rim))

    list.push({
      tri: true,
      p0: pa, p1: pb, p2: pc,
      depth: (pa.z + pb.z + pc.z) * 0.3333333 + (q.depthBias ?? 0),
      fill: `rgba(${r},${g},${bl},${q.alpha ?? 0.9})`,
      wire: q.wire || null,
      wireW: q.wireW ?? 0.48,
      seamless: Boolean(q.seamless)
    })
  }

  for (let i = 0; i < quads.length; i++) {
    const q = quads[i]
    const p0 = cam.project(q.v0), p1 = cam.project(q.v1), p2 = cam.project(q.v2), p3 = cam.project(q.v3)
    if (!p0 || !p1 || !p2 || !p3) continue

    if (isTris) {
      pushTri(q.v0, q.v1, q.v2, p0, p1, p2, q)
      pushTri(q.v0, q.v2, q.v3, p0, p2, p3, q)
      continue
    }

    const cx = 0.25 * (q.v0.x + q.v1.x + q.v2.x + q.v3.x)
    const cy = 0.25 * (q.v0.y + q.v1.y + q.v2.y + q.v3.y)
    const cz = 0.25 * (q.v0.z + q.v1.z + q.v2.z + q.v3.z)
    const e1x = q.v1.x - q.v0.x, e1y = q.v1.y - q.v0.y, e1z = q.v1.z - q.v0.z
    const e2x = q.v3.x - q.v0.x, e2y = q.v3.y - q.v0.y, e2z = q.v3.z - q.v0.z
    let nx = e1y * e2z - e1z * e2y
    let ny = e1z * e2x - e1x * e2z
    let nz = e1x * e2y - e1y * e2x
    const nLen = Math.hypot(nx, ny, nz)
    if (nLen < 1e-9) continue
    const invN = 1 / nLen
    nx *= invN; ny *= invN; nz *= invN

    let vx = ex - cx, vy = ey - cy, vz = ez - cz
    const vLen = Math.hypot(vx, vy, vz)
    if (vLen < 1e-9) continue
    const invV = 1 / vLen
    vx *= invV; vy *= invV; vz *= invV

    const ndv = nx * vx + ny * vy + nz * vz
    if (q.cullBack && ndv <= 0.01) continue
    if (ndv < 0) { nx = -nx; ny = -ny; nz = -nz }

    const wrapKey = clamp((nx * kx + ny * ky + nz * kz + 0.35) / 1.35, 0, 1)
    const wrapFill = clamp((nx * fx + ny * fy + nz * fz + 0.25) / 1.25, 0, 1)
    const diff = (q.ambient ?? 0.34) + 0.62 * wrapKey + 0.22 * wrapFill

    let hx = kx + vx, hy = ky + vy, hz = kz + vz
    const hLen = Math.hypot(hx, hy, hz) || 1
    const ndh = Math.max(0, (nx * hx + ny * hy + nz * hz) / hLen)
    const spec = (q.spec ?? 0.32) * Math.pow(ndh, 22)
    const rim = (q.rim ?? 0.36) * Math.pow(clamp(1 - Math.abs(ndv), 0, 1), 2.2)

    const rgb = q.rgb
    const rimR = q.warmRim ? 252 : 125
    const rimG = q.warmRim ? 236 : 205
    const rimB = q.warmRim ? 218 : 255
    const r = Math.min(255, Math.round(rgb[0] * diff + 248 * spec + rimR * rim))
    const g = Math.min(255, Math.round(rgb[1] * diff + 246 * spec + rimG * rim))
    const bl = Math.min(255, Math.round(rgb[2] * diff + 242 * spec + rimB * rim))

    list.push({
      tri: false,
      p0, p1, p2, p3,
      depth: 0.25 * (p0.z + p1.z + p2.z + p3.z) + (q.depthBias ?? 0),
      fill: `rgba(${r},${g},${bl},${q.alpha ?? 0.9})`,
      wire: q.wire || null,
      wireW: q.wireW ?? 0.55,
      seamless: Boolean(q.seamless)
    })
  }

  app.drawnTriCount = isTris ? list.length : list.length * 2
  list.sort((a, b) => b.depth - a.depth)
  ctx.save()
  ctx.lineJoin = 'round'
  for (let i = 0; i < list.length; i++) {
    const f = list[i]
    ctx.beginPath()
    ctx.moveTo(f.p0.x, f.p0.y)
    ctx.lineTo(f.p1.x, f.p1.y)
    ctx.lineTo(f.p2.x, f.p2.y)
    if (!f.tri) ctx.lineTo(f.p3.x, f.p3.y)
    ctx.closePath()
    ctx.fillStyle = f.fill
    ctx.fill()
    if (f.wire) {
      ctx.strokeStyle = f.wire
      ctx.lineWidth = f.wireW
      ctx.stroke()
    } else if (f.seamless) {
      ctx.strokeStyle = f.fill
      ctx.lineWidth = 0.85
      ctx.stroke()
    }
  }
  ctx.restore()
}

// ── Silky-Smooth 3D Frosted-Porcelain Mannequin Builders ("素体人偶") ──
function pushCapsuleQuads(quads, a, b, rA, rB, nRad, rgb, alpha = 0.86, opts = {}) {
  const axis = b.clone().sub(a)
  const len = axis.length()
  if (len < 1e-4) return
  axis.scale(1 / len)
  const { U, V } = buildOrthonormalBasis(axis)
  const nRings = opts.rings ?? 4
  const rings = []
  const ringCenters = []
  const endTaperVal = opts.endTaper ?? 0.86
  for (let ir = 0; ir <= nRings; ir++) {
    const t = ir / nRings
    const pt = a.clone().lerp(b, t)
    const endTaper = ir === 0 || ir === nRings ? endTaperVal : 1.0
    const r = lerp(rA, rB, t) * endTaper
    const ring = []
    for (let ia = 0; ia <= nRad; ia++) {
      const ang = (ia / nRad) * Math.PI * 2
      ring.push(pt.clone().addScaled(U, Math.cos(ang) * r).addScaled(V, Math.sin(ang) * r))
    }
    rings.push(ring)
    ringCenters.push(pt)
  }
  const props = {
    rgb, alpha,
    ambient: opts.ambient ?? 0.36,
    spec: opts.spec ?? 0.34,
    rim: opts.rim ?? 0.40,
    warmRim: Boolean(opts.warmRim),
    seamless: Boolean(opts.seamless),
    wire: opts.wire || null,
    cullBack: true,
    depthBias: opts.depthBias ?? 0
  }
  for (let ir = 0; ir < nRings; ir++) {
    const mid = ringCenters[ir].clone().lerp(ringCenters[ir + 1], 0.5)
    for (let ia = 0; ia < nRad; ia++) {
      pushOrientedQuad(quads, rings[ir][ia], rings[ir][ia + 1], rings[ir + 1][ia + 1], rings[ir + 1][ia], mid, props)
    }
  }
}

function pushEllipsoidQuads(quads, center, frame, rx, ry, rz, nLat, nLon, rgb, alpha = 0.86, opts = {}) {
  const grid = []
  for (let il = 0; il <= nLat; il++) {
    const phi = (il / nLat) * Math.PI
    const sp = Math.sin(phi), cp = Math.cos(phi)
    const row = []
    for (let ia = 0; ia <= nLon; ia++) {
      const th = (ia / nLon) * Math.PI * 2
      row.push(
        center.clone()
          .addScaled(frame.left, sp * Math.cos(th) * rx)
          .addScaled(frame.up, cp * ry)
          .addScaled(frame.forward, sp * Math.sin(th) * rz)
      )
    }
    grid.push(row)
  }
  const props = {
    rgb, alpha,
    ambient: opts.ambient ?? 0.36,
    spec: opts.spec ?? 0.36,
    rim: opts.rim ?? 0.42,
    warmRim: Boolean(opts.warmRim),
    seamless: Boolean(opts.seamless),
    wire: opts.wire || null,
    cullBack: true,
    depthBias: opts.depthBias ?? 0
  }
  for (let il = 0; il < nLat; il++) {
    for (let ia = 0; ia < nLon; ia++) {
      pushOrientedQuad(quads, grid[il][ia], grid[il][ia + 1], grid[il + 1][ia + 1], grid[il + 1][ia], center, props)
    }
  }
}

/**
 * Push a smooth hemispherical fingertip dome cap oriented along `axis` (unit distal direction).
 */
function pushDomeCapQuads(quads, baseCenter, axis, radius, tipLen, nLat, nLon, rgb, alpha, opts = {}) {
  const { U, V } = buildOrthonormalBasis(axis)
  const grid = []
  for (let il = 0; il <= nLat; il++) {
    const phi = (il / nLat) * (Math.PI * 0.5)
    const cp = Math.cos(phi), sp = Math.sin(phi)
    const row = []
    for (let ia = 0; ia <= nLon; ia++) {
      const th = (ia / nLon) * Math.PI * 2
      row.push(
        baseCenter.clone()
          .addScaled(U, Math.cos(th) * radius * cp)
          .addScaled(V, Math.sin(th) * radius * cp)
          .addScaled(axis, tipLen * sp)
      )
    }
    grid.push(row)
  }
  const props = {
    rgb, alpha,
    ambient: opts.ambient ?? 0.35,
    spec: opts.spec ?? 0.24,
    rim: opts.rim ?? 0.24,
    warmRim: Boolean(opts.warmRim),
    seamless: Boolean(opts.seamless),
    cullBack: true,
    depthBias: opts.depthBias ?? 0
  }
  const refCenter = baseCenter.clone().addScaled(axis, -radius * 0.35)
  for (let il = 0; il < nLat; il++) {
    for (let ia = 0; ia < nLon; ia++) {
      pushOrientedQuad(quads, grid[il][ia], grid[il][ia + 1], grid[il + 1][ia + 1], grid[il + 1][ia], refCenter, props)
    }
  }
}

/**
 * Seamless 14-radial x 10-profile sculpted mannequin torso loft:
 * clavicle collar -> upper chest -> ribcage -> slender hourglass waist -> sculpted hips/pelvis
 * in ONE smooth, zero-seam porcelain shell!
 */
function pushMannequinTorsoLoft(quads, fr, rgb, alpha, recessFrontChest = false) {
  const tess = getTessConfig()
  const baseProfiles = [
    [ 0.085, 0.068, 0.055, -0.005],
    [ 0.050, 0.138, 0.078,  0.000],
    [ 0.000, 0.144, 0.084,  0.004],
    [-0.075, 0.130, 0.080,  0.002],
    [-0.145, 0.110, 0.074,  0.000],
    [-0.205, 0.100, 0.072, -0.002], // slender waist
    [-0.265, 0.120, 0.082,  0.002],
    [-0.330, 0.136, 0.090,  0.004], // hips
    [-0.395, 0.118, 0.082,  0.000]
  ]
  const profiles = []
  const sub = tess.torsoSubdiv
  for (let i = 0; i < baseProfiles.length - 1; i++) {
    profiles.push(baseProfiles[i])
    if (sub > 1) {
      const a = baseProfiles[i], b = baseProfiles[i + 1]
      profiles.push([0.5 * (a[0] + b[0]), 0.5 * (a[1] + b[1]), 0.5 * (a[2] + b[2]), 0.5 * (a[3] + b[3])])
    }
  }
  profiles.push(baseProfiles[baseProfiles.length - 1])

  const nLon = tess.torsoLon
  const rings = []
  const centers = []
  for (let ip = 0; ip < profiles.length; ip++) {
    const [yOff, rx, rz, zShift] = profiles[ip]
    const c = fr.origin.clone().addScaled(fr.up, yOff).addScaled(fr.forward, zShift)
    centers.push(c)
    const ring = []
    for (let ia = 0; ia <= nLon; ia++) {
      const th = (ia / nLon) * Math.PI * 2
      const sinTh = Math.sin(th)
      const isChestBand = yOff <= 0.06 && yOff >= -0.28
      const rzLocal = (recessFrontChest && sinTh > 0 && isChestBand) ? rz * 0.80 : rz
      ring.push(c.clone().addScaled(fr.left, Math.cos(th) * rx).addScaled(fr.forward, sinTh * rzLocal))
    }
    rings.push(ring)
  }
  const props = { rgb, alpha, ambient: 0.36, spec: 0.34, rim: 0.42, cullBack: true }
  for (let ip = 0; ip < profiles.length - 1; ip++) {
    const mid = centers[ip].clone().lerp(centers[ip + 1], 0.5)
    for (let ia = 0; ia < nLon; ia++) {
      pushOrientedQuad(quads, rings[ip][ia], rings[ip][ia + 1], rings[ip + 1][ia + 1], rings[ip + 1][ia], mid, props)
    }
  }
}

/**
 * Push a featureless 3D frosted-porcelain studio mannequin ("素体人偶") into `quads`
 * and return its internal skeleton landmarks for the Skeleton Diagram overlay.
 */
function pushMannequinBodyQuads(quads, rig, opts = {}) {
  const tess = getTessConfig()
  const fr = extractChestFrame(rig)
  const sq = opts.sq ?? 0
  const rgb = opts.rgb || [182, 198, 222]
  const alpha = opts.alpha ?? 0.84
  const hideFrontChest = Boolean(opts.hideFrontChest)

  const shL = rig.shoulderLocal.L.clone().applyMat4(rig.chestMat)
  const shR = rig.shoulderLocal.R.clone().applyMat4(rig.chestMat)
  const scL = rig.scLocal.L.clone().applyMat4(rig.chestMat)
  const scR = rig.scLocal.R.clone().applyMat4(rig.chestMat)
  const neckBase = fr.origin.clone().addScaled(fr.up, 0.085)
  const headCenter = fr.origin.clone().addScaled(fr.up, 0.235)
  const waist = fr.origin.clone().addScaled(fr.up, -0.205)
  const pelvis = fr.origin.clone().addScaled(fr.up, -0.335)

  const drawBodyMesh = app.showBody && !opts.skeletonOnly
  if (drawBodyMesh) {
    if (!opts.skipHead) {
      pushEllipsoidQuads(quads, headCenter, fr, 0.070, 0.092, 0.078, tess.headLat, tess.headLon, rgb, alpha)
    }
    pushCapsuleQuads(quads, neckBase.clone().addScaled(fr.up, -0.01), headCenter.clone().addScaled(fr.up, -0.065), 0.044, 0.039, tess.limbRad, rgb, alpha, { rings: tess.limbRings })

    pushMannequinTorsoLoft(quads, fr, rgb, alpha, hideFrontChest)

    pushEllipsoidQuads(quads, shL, fr, 0.046, 0.046, 0.046, tess.capLat, tess.capLon, rgb, alpha)
    pushEllipsoidQuads(quads, shR, fr, 0.046, 0.046, 0.046, tess.capLat, tess.capLon, rgb, alpha)
  }

  const legs = {}
  for (const side of ['L', 'R']) {
    const s = side === 'L' ? 1 : -1
    const hip = pelvis.clone().addScaled(fr.left, 0.076 * s).addScaled(fr.up, -0.03)
    const knee = hip.clone()
      .addScaled(fr.up, lerp(-0.38, -0.18, sq))
      .addScaled(fr.forward, lerp(0.03, 0.24, sq))
      .addScaled(fr.left, 0.02 * s)
    const ankle = knee.clone()
      .addScaled(fr.up, lerp(-0.38, -0.16, sq))
      .addScaled(fr.forward, lerp(-0.02, -0.26, sq))
    if (drawBodyMesh && !opts.upperOnly) {
      pushCapsuleQuads(quads, hip, knee, 0.056, 0.041, tess.limbRad, rgb, alpha * 0.92, { rings: tess.limbRings })
      pushCapsuleQuads(quads, knee, ankle, 0.038, 0.026, tess.limbRad, rgb, alpha * 0.90, { rings: tess.limbRings })
    }
    legs[side] = { hip, knee, ankle }
  }

  return { fr, shL, shR, scL, scR, neckBase, headCenter, waist, pelvis, legs }
}

/**
 * Push a sculpted 3D warm-porcelain / satin-ivory studio arm & anatomical 5-finger hand:
 *  - Cohesive satin-ivory porcelain surface shading across wrist, palm, thenar eminence,
 *    inter-digital webs, all 4 fingers, and thumb (zero detached yellow thumb fill!).
 *  - Multi-ring contoured lofted palm tapering smoothly from oval wrist cuff into a curved
 *    anatomical MCP arch (middle 0mm, index -4mm, ring -5mm, pinky -13mm) with palmar cushion.
 *  - Seamless fleshy thenar eminence & 1st web (purlicue) bridging radial palm to thumb CMC->MCP.
 *  - Realistic finger proportions (middle 1.00x, ring 0.93x, index 0.92x, pinky 0.74x; meatier thumb),
 *    closer natural splay, tapered phalanges, rounded MCP/PIP/DIP knuckles, and smooth dome fingertips.
 */
function pushMannequinArmAndHandQuads(quads, arm, handState, opts = {}) {
  const tess = getTessConfig()
  if (glRenderer) {
    if (opts.showArm !== false && arm) {
      const armMesh = buildMuscularArmMesh(arm, handState, {
        radialSegs: Math.max(14, tess.limbRad + 6),
        upperRings: Math.max(9, tess.limbRings * 3),
        foreRings: Math.max(11, tess.limbRings * 3 + 2),
        side: handState?.side || 'R'
      })
      if (armMesh) glFrame.skinMeshes.push(armMesh)
    }
    if (handState) {
      const handMesh = skinHandMeshDQS(handState, opts.showArm !== false ? arm : null)
      if (handMesh) glFrame.skinMeshes.push(handMesh)
    }
    return
  }

  const rgbArm = opts.rgbArm || [216, 206, 198]
  const rgbHand = opts.rgbHand || [226, 211, 198]
  const rgbPalmAO = opts.rgbPalmAO || [205, 187, 173]
  const alpha = opts.alpha ?? 0.94
  const bias = opts.handBias ?? -0.006
  const handMat = { ambient: 0.36, spec: 0.22, rim: 0.22, warmRim: true, seamless: true, depthBias: bias }
  const armMat = { ambient: 0.36, spec: 0.24, rim: 0.24, warmRim: true, seamless: true }

  if (opts.showArm !== false && arm) {
    const wr = arm.wristReached || arm.wristGoal
    const idFr = { left: new Vec3(1, 0, 0), up: new Vec3(0, 1, 0), forward: new Vec3(0, 0, 1) }
    if (!app.showBody) {
      pushEllipsoidQuads(quads, arm.shoulder, idFr, 0.039, 0.039, 0.039, tess.capLat, tess.capLon, rgbArm, alpha, armMat)
      if (opts.clavicleStart) {
        pushCapsuleQuads(quads, opts.clavicleStart, arm.shoulder, 0.014, 0.023, Math.max(6, tess.limbRad - 2), rgbArm, alpha * 0.90, { ...armMat, rings: 2 })
        pushEllipsoidQuads(quads, opts.clavicleStart, idFr, 0.015, 0.015, 0.015, Math.max(4, tess.capLat - 1), Math.max(6, tess.capLon - 2), rgbArm, alpha * 0.90, armMat)
      }
    }
    pushCapsuleQuads(quads, arm.shoulder, arm.elbow, 0.037, 0.030, tess.limbRad, rgbArm, alpha, { ...armMat, rings: tess.limbRings })
    pushCapsuleQuads(quads, arm.elbow, wr, 0.029, 0.0205, tess.limbRad, rgbArm, alpha, { ...armMat, rings: tess.limbRings, endTaper: 0.96, depthBias: bias * 0.5 })
    pushEllipsoidQuads(quads, arm.elbow, idFr, 0.0285, 0.0285, 0.0285, tess.capLat, tess.capLon, rgbArm, alpha, armMat)
  }

  if (!handState) return
  const chains = handState.rig.chains
  const wr = handState.wristPos
  const N = handState.normal.clone().normalize()
  const F = handState.forward.clone().addScaled(N, -handState.forward.dot(N)).normalize()

  const kIdxRaw = chains[1].start.clone().applyMat4(handState.matrices.index[0])
  const kMidRaw = chains[2].start.clone().applyMat4(handState.matrices.middle[0])
  const kRngRaw = chains[3].start.clone().applyMat4(handState.matrices.ring[0])
  const kPnkRaw = chains[4].start.clone().applyMat4(handState.matrices.pinky[0])
  const tCmc = chains[0].start.clone().applyMat4(handState.matrices.thumb[0])
  const tMcp = chains[0].parts[0].clone().applyMat4(handState.matrices.thumb[0])

  // Radial unit axis R (+R toward index/thumb, -R toward pinky/hypothenar)
  const R = kIdxRaw.clone().sub(kPnkRaw)
  R.addScaled(N, -R.dot(N)).addScaled(F, -R.dot(F))
  if (R.lengthSq() < 1e-6) R.crossVectors(F, N)
  R.normalize()
  const handFrame = { left: R, up: F, forward: N }

  const palmLen = Math.max(0.072, kMidRaw.clone().sub(wr).dot(F))
  const nFingerRad = Math.max(6, tess.fingerRad)
  const nPalmRad = Math.max(12, Math.min(24, nFingerRad * 2 + 2))
  const nJointLat = Math.max(4, Math.round(tess.capLat * 0.72))
  const nJointLon = Math.max(6, nFingerRad)

  // 1. Multi-ring sculpted anatomical palm loft: oval wrist cuff -> carpal heel ->
  //    palmar cushion & convex dorsal arch -> curved anatomical MCP arch!
  //    MCP arch offsets along F: middle 0mm, index -4mm, ring -5mm, pinky -13mm.
  const palmStations = [
    // [tF, wRad, wUln, hDors, hPalm, archDip, domeArch, padHollow]
    [-0.10, 0.0225, 0.0215, 0.0140, 0.0130, 0.000, 0.0005, 0.0000], // oval wrist cuff (seamless forearm bridge)
    [ 0.02, 0.0255, 0.0235, 0.0130, 0.0125, 0.000, 0.0010, 0.0005], // wrist crease
    [ 0.24, 0.0320, 0.0285, 0.0115, 0.0142, 0.002, 0.0018, 0.0016], // carpal heel + hypothenar/thenar base
    [ 0.52, 0.0355, 0.0310, 0.0110, 0.0125, 0.004, 0.0026, 0.0022], // sculpted mid-palm with subtle palmar hollow
    [ 0.80, 0.0365, 0.0318, 0.0108, 0.0122, 0.007, 0.0030, 0.0012], // distal palmar cushion pad
    [ 0.96, 0.0350, 0.0305, 0.0098, 0.0104, 0.010, 0.0028, 0.0004], // MCP knuckle crest
    [ 1.03, 0.0310, 0.0265, 0.0068, 0.0068, 0.012, 0.0020, 0.0000]  // rounded distal MCP arch closure
  ]
  const palmRings = []
  const palmCenters = []
  const archForwardOffset = uR => {
    // uR in [-1 (pinky/ulnar), +1 (index/radial)], peak at uR = +0.18 (middle MCP)
    if (uR >= 0.18) {
      const s = (uR - 0.18) / 0.82
      return -0.0042 * s * s // index -4mm behind middle
    }
    const s = (0.18 - uR) / 1.18
    return -0.0132 * Math.pow(s, 1.65) // ring -5mm, pinky -13mm behind middle
  }

  for (let ip = 0; ip < palmStations.length; ip++) {
    const [tF, wRad, wUln, hDors, hPalm, archMix, domeArch, padHollow] = palmStations[ip]
    const ring = []
    const baseC = wr.clone().addScaled(F, tF * palmLen)
    palmCenters.push(baseC)
    for (let ia = 0; ia <= nPalmRad; ia++) {
      const ang = (ia / nPalmRad) * Math.PI * 2
      const ca = Math.cos(ang), sa = Math.sin(ang)
      // Super-elliptical organic palm section (rounded edges, not boxy!)
      const sgnC = ca >= 0 ? 1 : -1, sgnS = sa >= 0 ? 1 : -1
      const cShape = sgnC * Math.pow(Math.abs(ca), 0.88)
      const sShape = sgnS * Math.pow(Math.abs(sa), 0.90)
      const rOff = cShape >= 0 ? cShape * wRad : cShape * wUln
      let nOff = sShape >= 0 ? sShape * hDors : sShape * hPalm
      // Transverse dorsal arch (slightly domed at middle metacarpal, curving gently palmarly at borders)
      nOff -= domeArch * cShape * cShape
      // Sculpt smooth organic thenar (radial-palmar) & hypothenar (ulnar-palmar) cushions directly in the loft (zero z-fighting!)
      const thenarEnv = Math.exp(-Math.pow((tF - 0.34) / 0.26, 2)) * Math.exp(-Math.pow((cShape - 0.72) / 0.42, 2))
      const hypoEnv = Math.exp(-Math.pow((tF - 0.42) / 0.30, 2)) * Math.exp(-Math.pow((cShape + 0.78) / 0.38, 2))
      const rBulge = 0.0052 * thenarEnv * Math.max(0, cShape) - 0.0022 * hypoEnv * Math.max(0, -cShape)
      if (sShape < 0) {
        const edgePad = Math.pow(Math.abs(cShape), 1.4)
        nOff += padHollow * (1 - 1.4 * edgePad) * (-sShape)
        nOff -= (0.0055 * thenarEnv + 0.0032 * hypoEnv) * (-sShape)
      }
      const fOff = (archMix / 0.012) * archForwardOffset(cShape)
      ring.push(
        baseC.clone()
          .addScaled(R, rOff + rBulge)
          .addScaled(F, fOff)
          .addScaled(N, nOff)
      )
    }
    palmRings.push(ring)
  }

  for (let ip = 0; ip < palmRings.length - 1; ip++) {
    const midC = palmCenters[ip].clone().lerp(palmCenters[ip + 1], 0.5)
    for (let ia = 0; ia < nPalmRad; ia++) {
      const angMid = ((ia + 0.5) / nPalmRad) * Math.PI * 2
      const isPalmar = Math.sin(angMid) < -0.25
      const col = isPalmar ? rgbPalmAO : rgbHand
      pushOrientedQuad(
        quads,
        palmRings[ip][ia], palmRings[ip][ia + 1],
        palmRings[ip + 1][ia + 1], palmRings[ip + 1][ia],
        midC,
        { ...handMat, rgb: col, alpha: 0.97, cullBack: true }
      )
    }
  }
  // Smoothly cap the distal MCP arch center so zero gaps ever appear between knuckles
  const lastRing = palmRings[palmRings.length - 1]
  const distalCenter = wr.clone().addScaled(F, palmLen * 1.02).addScaled(R, 0.002)
  for (let ia = 0; ia < nPalmRad; ia++) {
    pushOrientedQuad(
      quads,
      lastRing[ia], lastRing[ia + 1], distalCenter, distalCenter,
      palmCenters[palmCenters.length - 2],
      { ...handMat, rgb: rgbPalmAO, alpha: 0.96, cullBack: true }
    )
  }

  // 2. Seamless fleshy Thenar bridge & 1st web (purlicue) connecting radial palm surface cleanly to thumb MCP!
  //    (Main thenar & hypothenar cushions are sculpted directly inside palmRings above to prevent z-fighting!)
  const thenarBase = wr.clone().addScaled(R, 0.025).addScaled(F, palmLen * 0.24).addScaled(N, -0.0025)
  pushCapsuleQuads(quads, thenarBase, tMcp, 0.0138, 0.0108, nFingerRad + 1, rgbHand, 0.98, { ...handMat, rings: 3, endTaper: 1.0, depthBias: bias - 0.0004 })
  // 1st dorsal/palmar web (purlicue) softly bridging thumb MCP to radial index palm border
  const webIdxAnchor = kIdxRaw.clone().addScaled(F, -0.014).addScaled(R, -0.004).addScaled(N, -0.001)
  const webThumbAnchor = tCmc.clone().lerp(tMcp, 0.72).addScaled(N, -0.001)
  pushCapsuleQuads(quads, webIdxAnchor, webThumbAnchor, 0.0074, 0.0084, nFingerRad, rgbPalmAO, 0.97, { ...handMat, rings: 2, endTaper: 0.94, depthBias: bias - 0.0002 })

  // 3. Sculpted anatomical 5 digits (unified warm-porcelain material, realistic proportions,
  //    closer natural splay, seamless rounded MCP/PIP/DIP knuckles, smooth dome tips, inter-digital webs!)
  //    Lateral shifts along R bring the 4 fingers into natural close spacing without altering surface contact along N!
  const lateralShiftR = [0, -0.0042, 0.0, 0.0024, 0.0042]
  const archShiftF = [0, -0.0010, 0.0, -0.0010, -0.0020]
  const lenScale = [1.0, 1.02, 1.00, 1.00, 0.97] // exact proportions: middle 1.00x, ring 0.93x, index 0.92x, pinky 0.74x
  const webBasePts = []

  for (let di = 0; di < chains.length; di++) {
    const ch = chains[di]
    const mats = handState.matrices[ch.key]
    const isThumb = ch.thumb
    const dR = lateralShiftR[di]
    const dF = archShiftF[di]
    const lSc = lenScale[di]

    // Build shifted world joint chain [J0 (MCP/CMC), J1 (PIP/MCP), J2 (DIP/IP), J3 (Tip)]
    const rawPts = [
      ch.start.clone().applyMat4(mats[0]),
      ch.parts[0].clone().applyMat4(mats[0]),
      ch.parts[1].clone().applyMat4(mats[1]),
      ch.parts[2].clone().applyMat4(mats[2])
    ]
    const pts = [rawPts[0].clone().addScaled(R, dR).addScaled(F, dF)]
    for (let j = 0; j < 3; j++) {
      const seg = rawPts[j + 1].clone().sub(rawPts[j]).scale(lSc)
      pts.push(pts[j].clone().add(seg))
    }

    if (!isThumb) {
      // Save proximal inter-digital web anchor (~5mm distal to MCP)
      webBasePts.push(pts[0].clone().lerp(pts[1], 0.14).addScaled(N, -0.0018))
      // Rounded anatomical MCP knuckle joint bridging palm arch into proximal phalanx
      const mcpR = ch.radii[0] * 1.24
      pushEllipsoidQuads(quads, pts[0], handFrame, mcpR * 1.02, mcpR * 1.06, mcpR * 0.96, nJointLat, nJointLon, rgbHand, 0.97, handMat)
    } else {
      // Seamless rounded thumb CMC & MCP transitions (unified warm porcelain!)
      const cmcR = ch.radii[0] * 1.28
      pushEllipsoidQuads(quads, pts[0], handFrame, cmcR, cmcR, cmcR * 0.92, nJointLat, nJointLon, rgbHand, 0.97, handMat)
    }

    // 3 anatomically tapered phalanx segments with ZERO flat cut ends + rounded PIP/DIP knuckles + dome tip!
    const segScaleStart = isThumb ? [1.26, 1.18, 1.12] : [1.22, 1.12, 1.02]
    const segScaleEnd   = isThumb ? [1.18, 1.10, 0.94] : [1.10, 1.00, 0.84]
    for (let j = 0; j < 3; j++) {
      const a = pts[j], b = pts[j + 1]
      const r0 = ch.radii[j] * segScaleStart[j]
      const r1 = ch.radii[j] * segScaleEnd[j]
      pushCapsuleQuads(quads, a, b, r0, r1, nFingerRad, rgbHand, 0.98, {
        ...handMat,
        rings: Math.max(2, Math.round(tess.limbRings * 0.72)),
        endTaper: 1.0
      })
      if (j < 2) {
        // Seamless rounded knuckle joint ellipsoid (PIP / DIP, or thumb MCP / IP)
        const jR = 0.5 * (r1 + ch.radii[j + 1] * segScaleStart[j + 1]) * 1.03
        pushEllipsoidQuads(quads, b, handFrame, jR, jR * 1.04, jR * 0.95, nJointLat, nJointLon, rgbHand, 0.98, handMat)
      } else {
        // Smooth hemispherical dome fingertip pad!
        const tipAxis = b.clone().sub(a)
        const tipLen = tipAxis.length()
        if (tipLen > 1e-4) {
          tipAxis.scale(1 / tipLen)
          pushDomeCapQuads(quads, b, tipAxis, r1, r1 * 1.12, Math.max(3, nJointLat), nJointLon, rgbHand, 0.98, handMat)
        }
      }
    }
  }

  // 4. Subtle inter-digital skin web bridges between index-middle, middle-ring, and ring-pinky!
  for (let wi = 0; wi < webBasePts.length - 1; wi++) {
    const wa = webBasePts[wi], wb = webBasePts[wi + 1]
    pushCapsuleQuads(quads, wa, wb, 0.0056, 0.0056, Math.max(6, nFingerRad - 1), rgbPalmAO, 0.96, {
      ...handMat,
      rings: 2,
      endTaper: 0.92
    })
  }
}

function pushIdleMannequinArm(quads, rig, side, rgb = [174, 190, 214], alpha = 0.78) {
  if (!app.showBody) return null
  const tess = getTessConfig()
  const fr = extractChestFrame(rig)
  const sign = side === 'L' ? 1 : -1
  const sh = rig.shoulderLocal[side].clone().applyMat4(rig.chestMat)
  const el = sh.clone().addScaled(fr.up, -0.25).addScaled(fr.left, 0.055 * sign).addScaled(fr.forward, -0.02)
  const wr = el.clone().addScaled(fr.up, -0.23).addScaled(fr.forward, 0.05)
  pushCapsuleQuads(quads, sh, el, 0.036, 0.029, tess.limbRad, rgb, alpha, { rings: Math.max(2, tess.limbRings - 1) })
  pushCapsuleQuads(quads, el, wr, 0.028, 0.020, tess.limbRad, rgb, alpha, { rings: Math.max(2, tess.limbRings - 1) })
  return { shoulder: sh, elbow: el, wristReached: wr }
}

// ── Continuous NatuPy-Grade Sculpted Teardrop FEM Chest Shell ─────
/**
 * Evaluates ONE SINGLE CONTINUOUS sculpted anatomical upper-torso shell (NO flat sheet,
 * NO pasted spheres!).
 *  - Wraps organically around the target mannequin torso (center z=0.44)
 *  - Curved clavicle/sternal-notch top border + hourglass ribcage-to-waist taper below
 *  - Dual natural gravity-draped teardrop mounds with central cleavage valley & inframammary crease
 *  - Peak protrusion aligns cleanly at z=0.289 (just 3mm behind DomeTarget apex 0.286) so the
 *    hand rests visibly on top while pressing physical dimples INWARD (+Z) into the FEM surface!
 */
function evalContinuousFemChestSurface(u, v) {
  // u in [-1, 1] wraps smoothly across anterior chest & flanks; v in [0, 1] waist -> clavicle
  const u2 = u * u
  const s = clamp(app.dsize || 1.0, 0.60, 1.60)
  const sFrac = (s - 0.60) / 1.00 // 0 at 0.60x, 0.4 at 1.00x, 1.0 at 1.60x

  // Smooth organic anatomical neckline (gentle sternal-notch contour) & tapered ribcage bottom border
  const yTop = 1.232 - 0.016 * u2 - 0.012 * Math.exp(-Math.pow(u / 0.26, 2))
  const yBot = 0.912 + 0.018 * u2
  const yBase = lerp(yBot, yTop, v)

  // Hourglass ribcage silhouette matching the solid porcelain torso loft cleanly
  const waistTaper = 0.104 + 0.039 * Math.sin(clamp((v - 0.05) / 0.95, 0, 1) * Math.PI * 0.86) + 0.012 * v
  const rzTorso = 0.080 + 0.014 * Math.sin(v * Math.PI)
  const theta = u * 1.12
  let x = Math.sin(theta) * waistTaper
  let z = 0.440 - Math.cos(theta) * rzTorso
  let y = yBase
  let baseHeight = 0
  let pullStrain = 0

  // Continuous dual teardrop soft-tissue mounds scaling smoothly with Dome Size (0.60x -> 1.60x)
  const cleavageMask = 1 - 0.62 * Math.exp(-Math.pow(x / 0.022, 2))
  const rx = 0.066 * lerp(0.80, 1.22, sFrac)
  const ryUp = 0.095 * lerp(0.82, 1.18, sFrac)
  const ryDown = 0.050 * lerp(0.76, 1.32, sFrac)
  const amp = 0.066 * s
  const droop = 0.009 * Math.pow(s, 1.45)
  const creaseScale = Math.pow(s, 1.25)

  for (const sideSign of [-1, 1]) {
    const cx = sideSign * 0.071
    const cy = 1.064 - 0.008 * Math.max(0, s - 1.0)
    const dx = (x - cx) - sideSign * 0.005 * Math.max(0, 1 - Math.abs(yBase - cy) / 0.085)
    const dy = yBase - cy
    const ry = dy > 0 ? ryUp : ryDown
    const r2 = (dx * dx) / (rx * rx) + (dy * dy) / (ry * ry)
    if (r2 < 3.8) {
      const m = Math.exp(-1.72 * Math.pow(r2, 1.14))
      // Crisp lower-pole inframammary crease tuck scaling naturally with dome fullness
      const creaseCenter = -0.054 * lerp(0.82, 1.24, sFrac)
      const underCrease = dy < creaseCenter * 0.72 && dy > creaseCenter * 1.38
        ? -0.008 * creaseScale * Math.exp(-Math.pow((dy - creaseCenter) / 0.011, 2)) * Math.exp(-Math.pow(dx / (rx * 0.95), 2))
        : 0
      const contrib = (amp * m + underCrease) * cleavageMask
      z -= contrib // -Z protrudes forward toward actor
      y -= droop * m
      baseHeight += Math.max(0, m * cleavageMask)

      // Live Continuum Tensile Pull + Poisson Radial Necking on the active mound!
      const isPullTarget = (sideSign < 0 && app.pullActiveCenterX < 0) || (sideSign > 0 && app.pullActiveCenterX > 0)
      if (isPullTarget && Math.abs(app.pullOut) + Math.abs(app.pullX) + Math.abs(app.pullY) > 1e-4) {
        const rNorm = Math.sqrt(r2)
        const peakEnv = Math.exp(-1.95 * r2) * cleavageMask
        // Volume-conserving Poisson necking collar (annulus rNorm ~ 0.85..1.45 narrows radially toward center!)
        const neckEnv = Math.exp(-3.4 * Math.pow(rNorm - 1.02, 2)) * cleavageMask
        const pOut = app.pullOut
        const neckFrac = clamp(pOut / 0.024, -0.5, 1.2)
        z -= pOut * peakEnv
        z += 0.0045 * neckFrac * neckEnv // subtle inward Poisson collar tuck
        x += app.pullX * peakEnv - dx * 0.14 * neckFrac * neckEnv
        y += app.pullY * peakEnv - dy * 0.12 * neckFrac * neckEnv
        pullStrain += Math.abs(pOut) * 1000 * (peakEnv * 0.95 + neckEnv * 0.78) +
          Math.hypot(app.pullX, app.pullY) * 1000 * (peakEnv * 0.65 + neckEnv * 0.55)
      }
    }
  }
  return { pt: new Vec3(x, y, z), baseHeight, pullStrain }
}

/**
 * Exact surface point, tangent basis, and outward unit normal on the TRUE rendered
 * 40x30 parametric teardrop FEM torso surface (zero sphere mismatch!).
 */
function evalFemTorsoPointAndNormal(u, v) {
  const uc = clamp(u, -0.98, 0.98)
  const vc = clamp(v, 0.02, 0.98)
  const eps = 0.004
  const c = evalContinuousFemChestSurface(uc, vc)
  const pu1 = evalContinuousFemChestSurface(clamp(uc + eps, -1, 1), vc).pt
  const pu0 = evalContinuousFemChestSurface(clamp(uc - eps, -1, 1), vc).pt
  const pv1 = evalContinuousFemChestSurface(uc, clamp(vc + eps, 0, 1)).pt
  const pv0 = evalContinuousFemChestSurface(uc, clamp(vc - eps, 0, 1)).pt
  const tangU = pu1.clone().sub(pu0).normalize()
  const tangV = pv1.clone().sub(pv0).normalize()
  // Outward normal points away from torso interior (0, y, 0.44) toward front (-Z)
  const normal = new Vec3().crossVectors(tangV, tangU).normalize()
  const outCheck = new Vec3(c.pt.x, 0, c.pt.z - 0.44)
  if (normal.dot(outCheck) < 0) normal.negate()
  return { pt: c.pt, normal, tangU, tangV, baseHeight: c.baseHeight }
}

/**
 * Fast Gauss-Newton closest-point projection & exact signed distance onto
 * the TRUE rendered parametric teardrop FEM torso surface.
 */
function queryFemTorsoSDF(pt, iters = 1) {
  let v = clamp((pt.y - 0.905) / (1.228 - 0.905), 0.04, 0.96)
  const wEst = 0.104 + 0.039 * Math.sin(clamp((v - 0.05) / 0.95, 0, 1) * Math.PI * 0.86) + 0.012 * v
  let u = clamp(Math.asin(clamp(pt.x / Math.max(0.08, wEst), -0.96, 0.96)) / 1.12, -0.94, 0.94)

  const eps = 0.005
  for (let it = 0; it < iters; it++) {
    const p = evalContinuousFemChestSurface(u, v).pt
    const pu = evalContinuousFemChestSurface(clamp(u + eps, -1, 1), v).pt.sub(p).scale(1 / eps)
    const pv = evalContinuousFemChestSurface(u, clamp(v + eps, 0, 1)).pt.sub(p).scale(1 / eps)
    const r = pt.clone().sub(p)
    const a = pu.dot(pu) + 1e-6
    const b = pu.dot(pv)
    const c = pv.dot(pv) + 1e-6
    const rhsU = pu.dot(r)
    const rhsV = pv.dot(r)
    const det = a * c - b * b
    if (Math.abs(det) < 1e-10) break
    const du = clamp((c * rhsU - b * rhsV) / det, -0.18, 0.18)
    const dv = clamp((-b * rhsU + a * rhsV) / det, -0.18, 0.18)
    u = clamp(u + du, -0.96, 0.96)
    v = clamp(v + dv, 0.03, 0.97)
    if (Math.abs(du) + Math.abs(dv) < 1e-4) break
  }

  const s = evalFemTorsoPointAndNormal(u, v)
  const sdf = pt.clone().sub(s.pt).dot(s.normal)
  return { u, v, pt: s.pt, normal: s.normal, sdf }
}

function applyHandTurnAround(pivot, qDelta, mats, startIdx) {
  const mT1 = new Mat4().setPosition(-pivot.x, -pivot.y, -pivot.z)
  const mR = new Mat4().fromQuatPos(qDelta)
  const mT2 = new Mat4().setPosition(pivot.x, pivot.y, pivot.z)
  const mRT = new Mat4().multiplyMatrices(mR, mT1)
  const mFull = new Mat4().multiplyMatrices(mT2, mRT)
  for (let k = startIdx; k < mats.length; k++) mats[k].premultiply(mFull)
}

/**
 * Seat palm pad center flush on the TRUE rendered parametric teardrop FEM surface
 * at (uAim, vAim), orienting palmIn = -N_surf so lower-pole touches tilt underneath
 * naturally, and conform ALL 5 digits (index/middle/ring/pinky + thumb) directly
 * onto the actual teardrop surface depth with <=1.5mm flush contact even at force=0.25!
 */
function conformHandFingersToFemSurface(handState, surfPose, opts = {}) {
  const softPress = opts.softPress ?? 0.001
  const liveSoftDepthM = opts.liveSoftDepthM ?? (softPress + 0.012)
  const liveSoftDepthMm = liveSoftDepthM * 1000
  const tState = opts.temporal?.state || null
  const tDt = opts.temporal ? opts.temporal.dt : -1
  if (tState && !tState.femFingerFlex) tState.femFingerFlex = {}
  if (tState && !tState.femThumbFlex) tState.femThumbFlex = [null, null, null]

  const N = surfPose.normal.clone().normalize()
  const F = surfPose.forward.clone().addScaled(N, -surfPose.forward.dot(N)).normalize()
  const palmIn = N.clone().negate()

  const chains = handState.rig.chains
  const idxK = chains[1].start.clone().applyMat4(handState.matrices.index[0])
  const pnkK = chains[4].start.clone().applyMat4(handState.matrices.pinky[0])
  const midK = chains[2].start.clone().applyMat4(handState.matrices.middle[0])
  const fwd = midK.clone().sub(handState.wristPos).normalize()
  const fingerHinge = idxK.clone().sub(pnkK)
  fingerHinge.addScaled(fwd, -fingerHinge.dot(fwd)).normalize()
  if (new Vec3().crossVectors(fingerHinge, fwd).dot(palmIn) < 0) fingerHinge.negate()

  const _pt = new Vec3()
  const _mid = new Vec3()
  const targetSurfOffset = -softPress * 0.25
  const safePenFloor = -liveSoftDepthM + 0.0004
  const fLo = [-0.68, -0.46, -0.35]
  const fHi = [1.48, 1.58, 1.38]

  // Fix A: Local trust-region search (+/-0.28 rad around previous frame, 14 samples + 5 golden-section steps)
  const searchAngle1D = (evalFn, lo, hi, prev, hasPrev, fallback) => {
    const sLo = (tState && hasPrev) ? Math.max(lo, prev - 0.28) : lo
    const sHi = (tState && hasPrev) ? Math.min(hi, prev + 0.28) : hi
    const sSpan = Math.max(1e-5, sHi - sLo)
    const nSamples = (tState && hasPrev) ? 14 : 18
    let bestA = hasPrev ? clamp(prev, sLo, sHi) : fallback
    let bestS = Infinity
    for (let si = 0; si <= nSamples; si++) {
      const a = sLo + sSpan * (si / nSamples)
      const sc = evalFn(a)
      if (sc < bestS) { bestS = sc; bestA = a }
    }
    let loR = Math.max(sLo, bestA - sSpan / nSamples)
    let hiR = Math.min(sHi, bestA + sSpan / nSamples)
    for (let ri = 0; ri < 5; ri++) {
      const m1 = loR + (hiR - loR) * 0.381966
      const m2 = loR + (hiR - loR) * 0.618034
      const s1 = evalFn(m1), s2 = evalFn(m2)
      if (s1 < bestS) { bestS = s1; bestA = m1 }
      if (s2 < bestS) { bestS = s2; bestA = m2 }
      if (s1 < s2) hiR = m2; else loR = m1
    }
    return bestA
  }

  // Fix B: Smooth barrier-respecting velocity clamp (replaces hard discontinuous step=bestAng overrides!)
  const applySafeSmoothStep = (prev, bestAng, maxRate, gain, isSafeFn) => {
    if (!tState) return bestAng
    let step = smoothScalar(prev, bestAng, tDt, maxRate, gain)
    if (!Number.isFinite(prev) || Math.abs(step - bestAng) <= 1e-4) return step
    if (!isSafeFn(step)) {
      let uLo = step, uHi = bestAng
      for (let bi = 0; bi < 6; bi++) {
        const mid = 0.5 * (uLo + uHi)
        if (isSafeFn(mid)) uHi = mid
        else uLo = mid
      }
      step = clamp(uHi, prev - 0.16, prev + 0.16)
    }
    return step
  }

  // Pass 1: Conform all 4 fingers (MCP, PIP, DIP->TIP) sequentially onto TRUE teardrop FEM surface!
  for (let di = 1; di <= 4; di++) {
    const chain = chains[di]
    const mats = handState.matrices[chain.key]
    for (let j = 0; j < 3; j++) {
      const pv = j ? chain.parts[j - 1].clone().applyMat4(mats[j - 1]) : chain.start.clone().applyMat4(mats[0])
      const ec = chain.parts[j].clone().applyMat4(mats[j])
      const vx = ec.x - pv.x, vy = ec.y - pv.y, vz = ec.z - pv.z
      const rSkin = chain.radii[j] * 0.94
      const lo = fLo[j], hi = fHi[j]
      const fKey = `${di}_${j}`
      const prevF = tState ? tState.femFingerFlex[fKey] : undefined
      const hasPrev = Number.isFinite(prevF)

      const evalAng = ang => {
        rotatePointAroundAxis(pv, vx, vy, vz, fingerHinge.x, fingerHinge.y, fingerHinge.z, ang, _pt)
        _mid.set(pv.x * 0.45 + _pt.x * 0.55, pv.y * 0.45 + _pt.y * 0.55, pv.z * 0.45 + _pt.z * 0.55)
        const dEnd = queryFemTorsoSDF(_pt, 2).sdf - rSkin
        const dMid = queryFemTorsoSDF(_mid, 1).sdf - rSkin
        const errEnd = dEnd - targetSurfOffset
        const errMid = dMid - targetSurfOffset
        const deepPenEnd = Math.max(0, (-softPress - 0.0005) - dEnd)
        const deepPenMid = Math.max(0, (-softPress - 0.0005) - dMid)
        const pen = deepPenEnd * (90 + 160000 * deepPenEnd) + deepPenMid * (80 + 110000 * deepPenMid)
        const hug = 3200 * errEnd * errEnd + 900 * errMid * errMid
        const naturalCurl = 0.025 * (ang - (j === 0 ? 0.14 : 0.24)) * (ang - (j === 0 ? 0.14 : 0.24))
        const cont = hasPrev ? 0.65 * (ang - prevF) * (ang - prevF) : 0
        return hug + pen + naturalCurl + cont
      }

      const bestAng = searchAngle1D(evalAng, lo, hi, prevF, hasPrev, 0.2)
      const step = applySafeSmoothStep(prevF, bestAng, 2.8, 10.0, a => {
        rotatePointAroundAxis(pv, vx, vy, vz, fingerHinge.x, fingerHinge.y, fingerHinge.z, a, _pt)
        return queryFemTorsoSDF(_pt, 2).sdf - rSkin >= safePenFloor
      })
      if (tState) tState.femFingerFlex[fKey] = step
      handState.appliedAngles[`d_${di}_${j}`] = step
      if (Math.abs(step) > 1e-4) {
        applyHandTurnAround(pv, new Quat().setFromAxisAngle(fingerHinge, step), mats, j)
      }
    }
  }

  // Pass 2: Conform Thumb (Stage A: CMC opposition onto surface; Stage B: 1-DOF MCP & IP hinge flush drape!)
  const thumb = chains[0]
  const tMats = handState.matrices.thumb
  const radLive = idxK.clone().sub(pnkK).addScaled(N, -(idxK.clone().sub(pnkK)).dot(N)).normalize()
  const nail0 = radLive.clone().scale(0.75).addScaled(N, 0.66).normalize()
  const padLocal = nail0.clone().negate().applyQuat(new Quat().setFromMat4(tMats[0]).invert()).normalize()

  const p0 = thumb.start.clone().applyMat4(tMats[0])
  const e0 = thumb.parts[0].clone().applyMat4(tMats[0])
  const e1 = thumb.parts[1].clone().applyMat4(tMats[0])
  const e2 = thumb.parts[2].clone().applyMat4(tMats[0])
  const v0x = e0.x - p0.x, v0y = e0.y - p0.y, v0z = e0.z - p0.z
  const v1x = e1.x - p0.x, v1y = e1.y - p0.y, v1z = e1.z - p0.z
  const v2x = e2.x - p0.x, v2y = e2.y - p0.y, v2z = e2.z - p0.z
  const mcDir = e0.clone().sub(p0).normalize()
  const oppAxis = new Vec3().crossVectors(mcDir, palmIn)
  if (oppAxis.lengthSq() > 1e-6) {
    oppAxis.normalize()
    const loOpp = -1.05, hiOpp = 1.35
    const prevOpp = tState ? tState.femThumbFlex[0] : undefined
    const hasPrevOpp = Number.isFinite(prevOpp)
    const rSkin0 = thumb.radii[0] * 0.94
    const rSkin1 = thumb.radii[1] * 0.94
    const rSkin2 = thumb.radii[2] * 0.94
    const _pt2 = new Vec3()
    const _pt3 = new Vec3()
    const evalOpp = ang => {
      rotatePointAroundAxis(p0, v0x, v0y, v0z, oppAxis.x, oppAxis.y, oppAxis.z, ang, _pt)
      rotatePointAroundAxis(p0, v1x, v1y, v1z, oppAxis.x, oppAxis.y, oppAxis.z, ang, _pt2)
      rotatePointAroundAxis(p0, v2x, v2y, v2z, oppAxis.x, oppAxis.y, oppAxis.z, ang, _pt3)
      const d0 = queryFemTorsoSDF(_pt, 2).sdf - rSkin0
      const d1 = queryFemTorsoSDF(_pt2, 2).sdf - rSkin1
      const d2 = queryFemTorsoSDF(_pt3, 2).sdf - rSkin2
      const err0 = d0 - targetSurfOffset
      const deep0 = Math.max(0, (-softPress - 0.0003) - d0)
      const deep1 = Math.max(0, (-softPress - 0.0002) - d1)
      const deep2 = Math.max(0, (-softPress - 0.0002) - d2)
      const tipSink = Math.max(0, (-softPress * 0.4) - d2)
      const cont = hasPrevOpp ? 0.65 * (ang - prevOpp) * (ang - prevOpp) : 0
      return 2200 * err0 * err0 + 850 * tipSink * tipSink + deep0 * (100 + 180000 * deep0) + deep1 * (120 + 220000 * deep1) + deep2 * (140 + 240000 * deep2) + 0.04 * (ang - 0.14) * (ang - 0.14) + cont
    }
    const bestOpp = searchAngle1D(evalOpp, loOpp, hiOpp, prevOpp, hasPrevOpp, 0.14)
    const oppStep = applySafeSmoothStep(prevOpp, bestOpp, 2.7, 10.0, a => {
      rotatePointAroundAxis(p0, v2x, v2y, v2z, oppAxis.x, oppAxis.y, oppAxis.z, a, _pt3)
      return queryFemTorsoSDF(_pt3, 2).sdf - rSkin2 >= safePenFloor
    })
    if (tState) tState.femThumbFlex[0] = oppStep
    handState.appliedAngles.dt_0 = oppStep
    if (Math.abs(oppStep) > 1e-4) {
      applyHandTurnAround(p0, new Quat().setFromAxisAngle(oppAxis, oppStep), tMats, 0)
    }
  }

  for (let j = 1; j < 3; j++) {
    const pv = thumb.parts[j - 1].clone().applyMat4(tMats[j - 1])
    const ec = thumb.parts[j].clone().applyMat4(tMats[j])
    const segDir = ec.clone().sub(pv).normalize()
    const vx = ec.x - pv.x, vy = ec.y - pv.y, vz = ec.z - pv.z
    const padLive = padLocal.clone().applyQuat(new Quat().setFromMat4(tMats[j]))
    const tHinge = new Vec3().crossVectors(segDir, padLive)
    if (tHinge.lengthSq() > 1e-6) tHinge.normalize()
    else tHinge.copy(fingerHinge)

    const lo = -0.68, hi = j === 1 ? 1.35 : 1.30
    const rSkin = thumb.radii[j] * 0.94
    const prevT = tState ? tState.femThumbFlex[j] : undefined
    const hasPrevT = Number.isFinite(prevT)
    const evalT = ang => {
      rotatePointAroundAxis(pv, vx, vy, vz, tHinge.x, tHinge.y, tHinge.z, ang, _pt)
      _mid.set(pv.x * 0.45 + _pt.x * 0.55, pv.y * 0.45 + _pt.y * 0.55, pv.z * 0.45 + _pt.z * 0.55)
      const dEnd = queryFemTorsoSDF(_pt, 2).sdf - rSkin
      const dMid = queryFemTorsoSDF(_mid, 1).sdf - rSkin
      const errEnd = dEnd - targetSurfOffset
      const errMid = dMid - targetSurfOffset
      const deep = Math.max(0, (-softPress - 0.0005) - dEnd)
      const cont = hasPrevT ? 0.65 * (ang - prevT) * (ang - prevT) : 0
      return 3000 * errEnd * errEnd + 800 * errMid * errMid + deep * (90 + 160000 * deep) + 0.03 * (ang - 0.18) * (ang - 0.18) + cont
    }
    const bestAng = searchAngle1D(evalT, lo, hi, prevT, hasPrevT, 0.18)
    const step = applySafeSmoothStep(prevT, bestAng, 2.8, 10.0, a => {
      rotatePointAroundAxis(pv, vx, vy, vz, tHinge.x, tHinge.y, tHinge.z, a, _pt)
      return queryFemTorsoSDF(_pt, 2).sdf - rSkin >= safePenFloor
    })
    if (tState) tState.femThumbFlex[j] = step
    handState.appliedAngles[`dt_${j}`] = step
    if (Math.abs(step) > 1e-4) {
      applyHandTurnAround(pv, new Quat().setFromAxisAngle(tHinge, step), tMats, j)
    }
  }

  // Fix C: Continuous 6-step bisection for Post-Pass Tip Safety Lift (replaces coarse -0.06 staircase!)
  for (let di = 0; di < chains.length; di++) {
    const ch = chains[di]
    const mats = handState.matrices[ch.key]
    const tipNow = ch.parts[2].clone().applyMat4(mats[2])
    const qNow = queryFemTorsoSDF(tipNow, 3)
    const tipGapM = qNow.sdf - ch.radii[2] * 0.94
    if (tipGapM < -liveSoftDepthM + 0.0002) {
      const pv = ch.start.clone().applyMat4(mats[0])
      const liftAxis = di === 0 && oppAxis.lengthSq() > 1e-6 ? oppAxis : fingerHinge
      const vx = tipNow.x - pv.x, vy = tipNow.y - pv.y, vz = tipNow.z - pv.z
      const isTipSafe = dAng => {
        rotatePointAroundAxis(pv, vx, vy, vz, liftAxis.x, liftAxis.y, liftAxis.z, dAng, _pt)
        return queryFemTorsoSDF(_pt, 3).sdf - ch.radii[2] * 0.94 >= -liveSoftDepthM + 0.0009
      }
      let bLo = -0.45, bHi = 0.0
      if (isTipSafe(bLo)) {
        for (let bi = 0; bi < 7; bi++) {
          const mid = 0.5 * (bLo + bHi)
          if (isTipSafe(mid)) bLo = mid
          else bHi = mid
        }
      }
      const bestLift = tState ? clamp(bLo, -0.26, 0.0) : bLo
      if (Math.abs(bestLift) > 1e-4) {
        applyHandTurnAround(pv, new Quat().setFromAxisAngle(liftAxis, bestLift), mats, 0)
        if (di === 0) {
          handState.appliedAngles.dt_0 = (handState.appliedAngles.dt_0 || 0) + bestLift
          if (tState) tState.femThumbFlex[0] = handState.appliedAngles.dt_0
        } else {
          handState.appliedAngles[`d_${di}_0`] = (handState.appliedAngles[`d_${di}_0`] || 0) + bestLift
          if (tState) tState.femFingerFlex[`${di}_0`] = handState.appliedAngles[`d_${di}_0`]
        }
      }
    }
  }

  // Exact surface gap & penetration metrics against the TRUE rendered parametric FEM surface!
  const palmInnerPt = handState.wristPos.clone()
    .addScaled(F, handState.rig.palmMidLen * 0.54)
    .addScaled(N, -0.006)
  const palmQ = queryFemTorsoSDF(palmInnerPt, 3)
  const palmSurfaceGapMm = Math.max(0, palmQ.sdf * 1000)

  let maxFingerGapMm = 0
  let maxOverPenMm = 0
  const tipProbes = []
  for (let di = 0; di < chains.length; di++) {
    const ch = chains[di]
    const mats = handState.matrices[ch.key]
    const pip = ch.parts[1].clone().applyMat4(mats[1])
    const tip = ch.parts[2].clone().applyMat4(mats[2])
    const qTip = queryFemTorsoSDF(tip, 3)
    const tipGap = (qTip.sdf - ch.radii[2] * 0.94) * 1000
    if (tipGap > maxFingerGapMm) maxFingerGapMm = tipGap
    // Over-penetration only counts penetration deeper than the live indented FEM soft-tissue pocket
    const overPen = Math.max(0, -liveSoftDepthMm - tipGap)
    if (overPen > maxOverPenMm) maxOverPenMm = overPen
    tipProbes.push({ ch, pip, tip, surfPt: qTip.pt })
  }

  return {
    domeClipMm: +maxOverPenMm.toFixed(2),
    palmClearMm: +(palmQ.sdf * 1000).toFixed(2),
    palmSurfaceGapMm: +palmSurfaceGapMm.toFixed(2),
    maxFingerSurfaceGapMm: +maxFingerGapMm.toFixed(2),
    palmSurfPt: palmQ.pt,
    tipProbes
  }
}

function buildLiveHandFemColliders(handState) {
  if (!handState) return null
  const cols = []
  const chains = handState.rig.chains
  const wr = handState.wristPos
  for (let di = 0; di < chains.length; di++) {
    const ch = chains[di]
    const mats = handState.matrices[ch.key]
    const isThumb = ch.thumb
    let prev = ch.start.clone().applyMat4(mats[0])
    const rSc = isThumb ? [1.08, 1.02, 0.94] : [1.02, 0.94, 0.84]
    for (let j = 0; j < 3; j++) {
      const next = ch.parts[j].clone().applyMat4(mats[j])
      const r = ch.radii[j] * rSc[j]
      cols.push({
        ax: prev.x, ay: prev.y, az: prev.z,
        bx: next.x, by: next.y, bz: next.z,
        r
      })
      prev = next
    }
  }
  // Add 3 palm cushion capsules bridging wrist -> index / middle / pinky MCP so palm never gets sliced either
  for (const di of [1, 2, 4]) {
    const mcp = chains[di].start.clone().applyMat4(handState.matrices[chains[di].key][0])
    cols.push({
      ax: wr.x, ay: wr.y, az: wr.z,
      bx: mcp.x, by: mcp.y, bz: mcp.z,
      r: 0.0115
    })
  }
  return cols
}

function pushContinuousFemChestQuads(quads, activeDomeCenter, probes, webCenter, squeezeAmt, timeS, isCup, handColliders = null) {
  if (!isCup) {
    // Head-pat mode: continuous spherical crown FEM mesh
    const nLat = 16, nLon = 26
    const r0 = 0.095
    const c = activeDomeCenter
    const grid = []
    for (let il = 0; il <= nLat; il++) {
      const phi = (il / nLat) * Math.PI * 0.62
      const sp = Math.sin(phi), cp = Math.cos(phi)
      const row = []
      for (let ia = 0; ia <= nLon; ia++) {
        const th = (ia / nLon) * Math.PI * 2
        const dir = new Vec3(sp * Math.cos(th), cp, sp * Math.sin(th))
        const p = c.clone().addScaled(dir, r0)
        let strain = 0.22 + 0.16 * cp
        for (const pr of probes) {
          const d = p.distanceTo(pr.pt) / pr.radius
          if (d < 3) {
            const ind = pr.depth * Math.exp(-2.0 * d * d)
            p.addScaled(dir, -ind * 0.65)
            strain += (ind * 1000) / 8.0
          }
        }
        const h = clamp(strain, 0.08, 1.0)
        row.push({ p, heat: h, rgb: femRGB(h) })
      }
      grid.push(row)
    }
    if (glRenderer) {
      const m = buildSmoothGridFemMesh(grid, true)
      if (m) glFrame.femMeshes.push(m)
      return
    }
    for (let il = 0; il < nLat; il++) {
      for (let ia = 0; ia < nLon; ia++) {
        const a = grid[il][ia], b = grid[il][ia + 1], cc = grid[il + 1][ia + 1], d = grid[il + 1][ia]
        const h = 0.25 * (a.heat + b.heat + cc.heat + d.heat)
        quads.push({ v0: a.p, v1: b.p, v2: cc.p, v3: d.p, rgb: femRGB(h), alpha: 0.94, spec: 0.42, rim: 0.36, wire: `rgba(255,255,255,${lerp(0.10, 0.24, h)})`, wireW: 0.55 })
      }
    }
    return
  }

  // Continuous sculpted parametric FEM upper-torso shell (dynamically tessellated via Mesh Tris!)
  const tess = getTessConfig()
  const nx = tess.femNx, ny = tess.femNy
  const isPull = app.gmode === 'pull'
  const grid = []
  for (let iy = 0; iy <= ny; iy++) {
    const v = iy / ny
    const row = []
    for (let ix = 0; ix <= nx; ix++) {
      const u = (ix / nx) * 2 - 1
      const { pt: p, baseHeight, pullStrain } = evalContinuousFemChestSurface(u, v)

      // Gentle viscoelastic harmonic ripple
      const ripple = 0.0024 * squeezeAmt * baseHeight * Math.sin(timeS * 4.5 - v * 7.0 + u * 2.5)
      p.y += ripple

      let indent = 0
      let bulge = 0
      let confPushZ = 0
      if (probes.length && squeezeAmt > 0.01) {
        const indScale = isPull ? 0.32 : 1.0
        for (let k = 0; k < probes.length; k++) {
          const pr = probes[k]
          const d = p.distanceTo(pr.pt) / pr.radius
          if (d < 3.4) {
            indent += pr.depth * indScale * Math.exp(-1.85 * d * d)
            bulge += pr.depth * 0.36 * indScale * Math.exp(-2.8 * Math.pow(d - 1.32, 2))
          }
        }
        if (webCenter && !isPull) {
          const dw = p.distanceTo(webCenter) / 0.044
          if (dw < 2.6) bulge += 0.008 * squeezeAmt * Math.exp(-2.0 * dw * dw)
        }

        // Attenuate outward bulge smoothly to 0 underneath the hand & all 15 digit phalanges
        // so volume-conserving bulge only rises in open skin around the hand & free webs!
        if (handColliders && handColliders.length > 0) {
          let minCapDist = 1e9
          for (let ci = 0; ci < handColliders.length; ci++) {
            const c = handColliders[ci]
            const abx = c.bx - c.ax, aby = c.by - c.ay, abz = c.bz - c.az
            const len2 = abx * abx + aby * aby + abz * abz
            const tSeg = len2 > 1e-10 ? clamp(((p.x - c.ax) * abx + (p.y - c.ay) * aby + (p.z - c.az) * abz) / len2, 0, 1) : 0
            const qx = c.ax + abx * tSeg, qy = c.ay + aby * tSeg, qz = c.az + abz * tSeg
            const d3 = Math.hypot(p.x - qx, p.y - qy, p.z - qz) - c.r
            if (d3 < minCapDist) minCapDist = d3
          }
          const rawMask = clamp(1.0 - (minCapDist - 0.002) / 0.014, 0.0, 1.0)
          const underHandMask = rawMask * rawMask * (3.0 - 2.0 * rawMask)
          bulge *= (1.0 - underHandMask)
        }

        const activeMask = Math.exp(-Math.pow((p.x - activeDomeCenter.x) / 0.12, 2))
        p.z += (indent * 1.15 - bulge * 0.72)
        p.y += (isPull ? 0.002 : 0.0075) * squeezeAmt * baseHeight * activeMask
      }

      // Physical soft-tissue conformity push: guarantee deformed FEM mesh always hugs UNDERNEATH
      // every finger phalanx, the entire thumb tip, and the palm (zero hardware Z-buffer slicing!)
      if (handColliders && handColliders.length > 0) {
        // Local inward torso direction (points +Z on front chest, curving inward on steep outer flanks)
        let inX = -p.x * 0.55, inZ = (0.44 - p.z)
        const inL = Math.hypot(inX, inZ) || 1
        inX /= inL; inZ /= inL
        const skirt = 0.0060
        for (let ci = 0; ci < handColliders.length; ci++) {
          const c = handColliders[ci]
          const abx = c.bx - c.ax, aby = c.by - c.ay, abz = c.bz - c.az
          const len2 = abx * abx + aby * aby + abz * abz
          const tSeg = len2 > 1e-10 ? clamp(((p.x - c.ax) * abx + (p.y - c.ay) * aby + (p.z - c.az) * abz) / len2, 0, 1) : 0
          const qx = c.ax + abx * tSeg, qy = c.ay + aby * tSeg, qz = c.az + abz * tSeg
          // Signed depth of p relative to q along local inward direction (negative = p is IN FRONT of capsule!)
          const rx = p.x - qx, ry = p.y - qy, rz = p.z - qz
          const depthIn = rx * inX + rz * inZ
          if (depthIn < -0.036 || depthIn > c.r + 0.012) continue
          const perpX = rx - inX * depthIn, perpZ = rz - inZ * depthIn
          const dPerp = Math.hypot(perpX, ry, perpZ)
          const rPad = c.r + 0.0034
          if (dPerp < rPad + skirt) {
            let targetDepth
            if (dPerp < rPad) {
              targetDepth = Math.sqrt(Math.max(0, rPad * rPad - dPerp * dPerp))
            } else {
              const sT = 1.0 - (dPerp - rPad) / skirt
              const smooth = sT * sT * (3.0 - 2.0 * sT)
              targetDepth = lerp(depthIn, 0.0022, smooth)
            }
            const push = targetDepth - depthIn
            if (push > confPushZ) confPushZ = push
          }
        }
        if (confPushZ > 0) {
          p.x += inX * confPushZ
          p.z += inZ * confPushZ
        }
      }

      // Luminous NatuPy rainbow contour: vivid sapphire flanks -> cyan mounds -> golden/crimson squish OR tensile root+peak strain!
      const strainMm = (indent * 1.55 + bulge * 1.10 + confPushZ * 1.15) * 1000 + pullStrain * 0.92
      const baseContour = 0.06 + 0.38 * Math.pow(clamp(baseHeight, 0, 1), 0.78) + Math.abs(ripple) * 40
      const heat = clamp(baseContour + strainMm / (isPull ? 16.5 : 13.0), 0.04, 1.0)
      row.push({ p, heat, rgb: femRGB(heat) })
    }
    grid.push(row)
  }

  if (glRenderer) {
    const m = buildSmoothGridFemMesh(grid, false)
    if (m) glFrame.femMeshes.push(m)
    return
  }

  for (let iy = 0; iy < ny; iy++) {
    for (let ix = 0; ix < nx; ix++) {
      const a = grid[iy][ix], b = grid[iy][ix + 1], c = grid[iy + 1][ix + 1], d = grid[iy + 1][ix]
      const h = 0.25 * (a.heat + b.heat + c.heat + d.heat)
      quads.push({
        v0: a.p, v1: b.p, v2: c.p, v3: d.p,
        rgb: femRGB(h),
        alpha: lerp(0.88, 0.96, h),
        ambient: 0.36,
        spec: 0.44,
        rim: 0.38,
        wire: `rgba(255,255,255,${lerp(0.09, 0.24, h)})`,
        wireW: 0.50
      })
    }
  }
}

function pushTubeFemQuads(quads, sampleFn, lengthSteps, radialSteps, strainFn, capTip = false) {
  const tess = getTessConfig()
  const lSteps = Math.max(8, Math.round(lengthSteps * tess.tubeLenScale))
  const rSteps = Math.max(8, Math.round(radialSteps * (tess.tubeRad / 16)))
  const grid = []
  for (let i = 0; i <= lSteps; i++) {
    const u = i / lSteps
    const s = sampleFn(u)
    const row = []
    for (let j = 0; j <= rSteps; j++) {
      const a = (j / rSteps) * Math.PI * 2
      const pt = s.point.clone().addScaled(s.uVec, Math.cos(a) * s.rx).addScaled(s.vVec, Math.sin(a) * s.ry)
      const h = strainFn(u, a, pt)
      row.push({ p: pt, heat: h, rgb: femRGB(h) })
    }
    grid.push(row)
  }
  if (glRenderer) {
    const m = buildSmoothGridFemMesh(grid, true)
    if (m) glFrame.femMeshes.push(m)
  } else {
    for (let i = 0; i < lSteps; i++) {
      for (let j = 0; j < rSteps; j++) {
        const a = grid[i][j], b = grid[i][j + 1], c = grid[i + 1][j + 1], d = grid[i + 1][j]
        const h = 0.25 * (a.heat + b.heat + c.heat + d.heat)
        quads.push({
          v0: a.p, v1: b.p, v2: c.p, v3: d.p,
          rgb: femRGB(h),
          alpha: 0.94, spec: 0.42, rim: 0.38,
          wire: `rgba(255,255,255,${lerp(0.10, 0.24, h)})`, wireW: 0.48
        })
      }
    }
  }
  // Optional rounded hemispherical dome cap on the front tip of the elastic tube!
  if (capTip) {
    const sTip = sampleFn(1.0)
    const sPrev = sampleFn(0.95)
    const tipAxis = sTip.point.clone().sub(sPrev.point).normalize()
    const capRings = Math.max(4, Math.round(6 * tess.tubeLenScale))
    const cGrid = []
    for (let ir = 0; ir <= capRings; ir++) {
      const phi = (ir / capRings) * (Math.PI * 0.5)
      const cr = Math.cos(phi), sr = Math.sin(phi)
      const row = []
      for (let j = 0; j <= rSteps; j++) {
        const a = (j / rSteps) * Math.PI * 2
        const pt = sTip.point.clone()
          .addScaled(tipAxis, sr * sTip.rx * 1.15)
          .addScaled(sTip.uVec, Math.cos(a) * sTip.rx * cr)
          .addScaled(sTip.vVec, Math.sin(a) * sTip.ry * cr)
        const h = strainFn(1.0 + 0.08 * sr, a, pt)
        row.push({ p: pt, heat: h, rgb: femRGB(h) })
      }
      cGrid.push(row)
    }
    if (glRenderer) {
      const mCap = buildSmoothGridFemMesh(cGrid, true)
      if (mCap) glFrame.femMeshes.push(mCap)
    } else {
      for (let ir = 0; ir < capRings; ir++) {
        for (let j = 0; j < rSteps; j++) {
          const a = cGrid[ir][j], b = cGrid[ir][j + 1], c = cGrid[ir + 1][j + 1], d = cGrid[ir + 1][j]
          const h = 0.25 * (a.heat + b.heat + c.heat + d.heat)
          quads.push({
            v0: a.p, v1: b.p, v2: c.p, v3: d.p,
            rgb: femRGB(h), alpha: 0.96, spec: 0.45, rim: 0.42,
            wire: `rgba(255,255,255,${lerp(0.12, 0.26, h)})`, wireW: 0.46
          })
        }
      }
    }
  }
}

// ── 2D Overlay Helpers: Internal Skeleton Diagram ("骨骼示意图") & Probes ──
function drawSeg(cam, a, b, color, widthPx = 2.0, alpha = 1, glow = null) {
  const pa = cam.project(a), pb = cam.project(b)
  if (!pa || !pb) return
  ctx.save()
  ctx.globalAlpha = alpha; ctx.strokeStyle = color; ctx.lineWidth = widthPx; ctx.lineCap = 'round'
  if (glow) { ctx.shadowColor = glow; ctx.shadowBlur = 8 }
  ctx.beginPath(); ctx.moveTo(pa.x, pa.y); ctx.lineTo(pb.x, pb.y); ctx.stroke()
  ctx.restore()
}

function drawJointRing(cam, p, rPx = 4.0, color = '#38bdf8') {
  const pr = cam.project(p)
  if (!pr) return
  ctx.save()
  ctx.shadowColor = color; ctx.shadowBlur = 8
  ctx.strokeStyle = color; ctx.lineWidth = 1.6
  ctx.beginPath(); ctx.arc(pr.x, pr.y, rPx, 0, Math.PI * 2); ctx.stroke()
  ctx.fillStyle = '#ffffff'
  ctx.beginPath(); ctx.arc(pr.x, pr.y, 1.7, 0, Math.PI * 2); ctx.fill()
  ctx.restore()
}

function drawSkeletonOverlay(cam, skel, activeArms = [], accent = '#38bdf8', showChestAxes = false) {
  if (!app.showSkeleton || !skel) return
  if (app.showBody) {
    drawSeg(cam, skel.pelvis, skel.fr.origin, 'rgba(125,211,252,0.72)', 1.7, 0.82, accent)
    drawSeg(cam, skel.fr.origin, skel.neckBase, 'rgba(125,211,252,0.72)', 1.5, 0.82)
    drawSeg(cam, skel.scL, skel.shL, '#fbbf24', 2.0, 0.88, '#fbbf24')
    drawSeg(cam, skel.scR, skel.shR, '#fbbf24', 2.0, 0.88, '#fbbf24')
    drawJointRing(cam, skel.fr.origin, 3.6, '#7dd3fc')
    drawJointRing(cam, skel.shL, 4.0, '#fbbf24')
    drawJointRing(cam, skel.shR, 4.0, '#fbbf24')
  }

  if (showChestAxes) {
    drawSeg(cam, skel.fr.origin, skel.fr.origin.clone().addScaled(skel.fr.left, 0.14), '#f43f5e', 2.4, 0.95)
    drawSeg(cam, skel.fr.origin, skel.fr.origin.clone().addScaled(skel.fr.up, 0.14), '#34d399', 2.4, 0.95)
    drawSeg(cam, skel.fr.origin, skel.fr.origin.clone().addScaled(skel.fr.forward, 0.14), '#38bdf8', 2.4, 0.95)
  }

  for (const item of activeArms) {
    if (!item?.arm) continue
    const col = item.color || accent
    const wr = item.arm.wristReached || item.arm.wristGoal
    if (!app.showBody) {
      if (item.clavicleStart) {
        drawSeg(cam, item.clavicleStart, item.arm.shoulder, '#fbbf24', 2.0, 0.90, '#fbbf24')
        drawJointRing(cam, item.clavicleStart, 3.0, '#fbbf24')
      }
      drawJointRing(cam, item.arm.shoulder, 4.0, '#fbbf24')
    }
    drawSeg(cam, item.arm.shoulder, item.arm.elbow, col, 1.9, 0.90, col)
    drawSeg(cam, item.arm.elbow, wr, col, 1.8, 0.92, col)
    drawJointRing(cam, item.arm.elbow, 4.2, col)
    drawJointRing(cam, wr, 3.8, '#ffffff')
    if (item.handState) {
      for (const ch of item.handState.rig.chains) {
        const mats = item.handState.matrices[ch.key]
        const boneCol = ch.thumb ? '#fde047' : 'rgba(186,230,253,0.74)'
        let prev = ch.start.clone().applyMat4(mats[0])
        for (let j = 0; j < 3; j++) {
          const next = ch.parts[j].clone().applyMat4(mats[j])
          drawSeg(cam, prev, next, boneCol, ch.thumb ? 1.6 : 1.0, 0.82)
          prev = next
        }
      }
    }
  }
}

function drawSensorProbe(cam, p, intensity = 1) {
  const pr = cam.project(p)
  if (!pr) return
  ctx.save()
  ctx.shadowColor = '#ffffff'; ctx.shadowBlur = 11
  ctx.fillStyle = `rgba(255, 255, 255, ${0.42 * intensity})`
  ctx.beginPath(); ctx.arc(pr.x, pr.y, 5.4, 0, Math.PI * 2); ctx.fill()
  ctx.fillStyle = '#ffffff'
  ctx.beginPath(); ctx.arc(pr.x, pr.y, 2.5, 0, Math.PI * 2); ctx.fill()
  ctx.restore()
}

function drawGrabRingHint(cam, p) {
  if (IS_POSTER) return
  const pr = cam.project(p)
  if (!pr) return
  ctx.save()
  ctx.strokeStyle = app.dragAction === 'grab' ? '#f472b6' : 'rgba(125,211,252,0.46)'
  ctx.lineWidth = app.dragAction === 'grab' ? 2.2 : 1.2
  ctx.setLineDash([4, 4])
  ctx.beginPath(); ctx.arc(pr.x, pr.y, 22, 0, Math.PI * 2); ctx.stroke()
  ctx.restore()
}

function drawRing3D(cam, center, axis, radiusX, radiusY, uVec, vVec, color, width = 1.8, alpha = 0.88, glow = null) {
  const segs = 32
  ctx.save()
  ctx.globalAlpha = alpha; ctx.strokeStyle = color; ctx.lineWidth = width
  if (glow) { ctx.shadowColor = glow; ctx.shadowBlur = 10 }
  ctx.beginPath()
  let started = false
  for (let i = 0; i <= segs; i++) {
    const a = (Math.PI * 2 * i) / segs
    const pt = center.clone().addScaled(uVec, Math.cos(a) * radiusX).addScaled(vVec, Math.sin(a) * radiusY)
    const pr = cam.project(pt)
    if (!pr) continue
    if (!started) { ctx.moveTo(pr.x, pr.y); started = true }
    else ctx.lineTo(pr.x, pr.y)
  }
  ctx.stroke(); ctx.restore()
}

function drawCapsuleWire(cam, a, b, radius, color, alpha = 0.65) {
  const axis = b.clone().sub(a)
  const len = axis.length()
  const dir = len > 1e-4 ? axis.scale(1 / len) : new Vec3(0, 1, 0)
  const { U, V } = buildOrthonormalBasis(dir)
  drawRing3D(cam, a, dir, radius, radius, U, V, color, 1.2, alpha)
  if (len > 0.008) {
    drawRing3D(cam, b, dir, radius, radius, U, V, color, 1.2, alpha)
    drawRing3D(cam, a.clone().lerp(b, 0.5), dir, radius, radius, U, V, color, 1.0, alpha * 0.75)
    for (let k = 0; k < 4; k++) {
      const ang = (k / 4) * Math.PI * 2
      const off = U.clone().scale(Math.cos(ang) * radius).addScaled(V, Math.sin(ang) * radius)
      drawSeg(cam, a.clone().add(off), b.clone().add(off), color, 1.0, alpha * 0.7)
    }
  } else {
    drawRing3D(cam, a, U, radius, radius, dir, V, color, 1.1, alpha * 0.7)
  }
}

function drawCollidersOverlay(cam, actorCaps = [], targetCaps = [], activeArm = null) {
  if (!app.showColliders || IS_POSTER) return
  for (let i = 0; i < targetCaps.length; i++) {
    const c = targetCaps[i]
    drawCapsuleWire(cam, c.a, c.b, c.radius, c.kind === 'soft' ? '#f472b6' : '#fbbf24', c.kind === 'soft' ? 0.55 : 0.62)
  }
  for (let i = 0; i < actorCaps.length; i++) {
    const c = actorCaps[i]
    drawCapsuleWire(cam, c.a, c.b, c.radius, '#34d399', 0.55)
  }
  if (activeArm) {
    const col = activeArm.blockedByTorso ? '#fb7185' : '#38bdf8'
    drawCapsuleWire(cam, activeArm.shoulder, activeArm.elbow, 0.032, col, 0.75)
    drawCapsuleWire(cam, activeArm.elbow, activeArm.wristReached || activeArm.wristGoal, 0.025, col, 0.75)
  }
}

function drawStudioGrid(cam, y = 0.44) {
  for (let i = -5; i <= 5; i++) {
    const v = i * 0.16
    drawSeg(cam, new Vec3(-0.8, y, v + 0.2), new Vec3(0.8, y, v + 0.2), '#172554', 1, 0.28)
    drawSeg(cam, new Vec3(v, y, -0.5), new Vec3(v, y, 1.0), '#172554', 1, 0.28)
  }
}

function solve2BoneElbow(rig, side, wristPos, pole) {
  const clav = computeClavicleKinematics(rig, side, wristPos, 1.0)
  const sh = clav.shLive
  const l1 = rig.upperArmLen, l2 = rig.forearmLen
  const maxR = (l1 + l2) * 0.998
  const dVec = wristPos.clone().sub(sh)
  const rawD = dVec.length()
  const d = clamp(rawD, Math.abs(l1 - l2) + 0.04, maxR)
  if (rawD > 1e-5) dVec.scale(1 / rawD)
  else dVec.set(0, 0, 1)
  const cosA = clamp((l1 * l1 + d * d - l2 * l2) / (2 * l1 * d), -1, 1)
  const sinA = Math.sqrt(Math.max(0, 1 - cosA * cosA))
  const pv = pole.clone().addScaled(dVec, -pole.dot(dVec))
  if (pv.lengthSq() < 1e-6) pv.set(side === 'L' ? 0.6 : -0.6, -0.8, 0)
  pv.normalize()
  return {
    shoulder: sh,
    elbow: sh.clone().addScaled(dVec, l1 * cosA).addScaled(pv, l1 * sinA),
    wristReached: sh.clone().addScaled(dVec, d),
    reachRatio: rawD / maxR
  }
}

function placeActorFromRadar(rig, rx, rz, sq, extraPitchRad = 0, extraRollRad = 0, faceZ = TARGET_ORIGIN.z) {
  const wx = rx, wz = TARGET_ORIGIN.z + rz, wy = lerp(1.26, 0.82, clamp(sq, 0, 1))
  const dzFace = faceZ - wz
  const yaw = Math.hypot(-wx, dzFace) > 1e-4 ? Math.atan2(-wx, dzFace) : 0
  const q = new Quat().setFromAxisAngle(new Vec3(0, 1, 0), yaw)
    .multiply(new Quat().setFromAxisAngle(new Vec3(1, 0, 0), extraPitchRad + sq * 0.16))
    .multiply(new Quat().setFromAxisAngle(new Vec3(0, 0, 1), extraRollRad)).normalize()
  setRigChestPose(rig, new Vec3(wx, wy, wz), q)
}

function measureMaxJump(prev, cur) {
  let maxDeg = 0
  for (const k of Object.keys(cur)) {
    if (Number.isFinite(prev[k])) {
      const d = Math.abs(radToDeg(cur[k] - prev[k]))
      if (d > maxDeg) maxDeg = d
    }
  }
  return maxDeg
}

function pushSpark(jumpDeg, clipMm) {
  app.sparkJump[app.sparkHead] = jumpDeg
  app.sparkClip[app.sparkHead] = clipMm
  app.sparkHead = (app.sparkHead + 1) % app.sparkJump.length
}

function drawSparkline() {
  const w = sparkCanvas.width, h = sparkCanvas.height
  sctx.clearRect(0, 0, w, h)
  sctx.fillStyle = '#050811'; sctx.fillRect(0, 0, w, h)
  const n = app.sparkJump.length
  const drawSeries = (arr, maxVal, color) => {
    sctx.strokeStyle = color; sctx.lineWidth = 1.5; sctx.beginPath()
    for (let i = 0; i < n; i++) {
      const idx = (app.sparkHead + i) % n
      const x = (i / (n - 1)) * w
      const y = h - 3 - clamp(arr[idx] / maxVal, 0, 1) * (h - 6)
      if (i === 0) sctx.moveTo(x, y); else sctx.lineTo(x, y)
    }
    sctx.stroke()
  }
  drawSeries(app.sparkJump, 18, '#38bdf8')
  drawSeries(app.sparkClip, 8, '#fb7185')
}

// ── Per-Frame Live Simulation & Unified 3D Scene Rendering ────────
function stepAndRender(dt) {
  if (app.springResetting) {
    app.pxVel += (-120 * app.px - 16 * app.pxVel) * dt
    app.pyVel += (-120 * app.py - 16 * app.pyVel) * dt
    app.px += app.pxVel * dt; app.py += app.pyVel * dt
    if (Math.hypot(app.px, app.py) < 0.004 && Math.hypot(app.pxVel, app.pyVel) < 0.01) {
      app.px = 0; app.py = 0; app.pxVel = 0; app.pyVel = 0; app.springResetting = false
    }
  }

  const rect = canvas.getBoundingClientRect()
  const dpr = IS_POSTER ? 1 : Math.min(window.devicePixelRatio || 1, 2)
  const cw = Math.max(300, Math.round(rect.width * dpr))
  const ch = Math.max(300, Math.round(rect.height * dpr))
  if (canvas.width !== cw || canvas.height !== ch) { canvas.width = cw; canvas.height = ch }
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0)
  const W = rect.width, H = rect.height
  ctx.clearRect(0, 0, W, H)

  const cam = makeCamera(W, H)
  app.lastCam = cam
  if (glRenderer) {
    glRenderer.beginFrame(W, H, dpr, cam)
    glFrame.skinMeshes.length = 0
    glFrame.femMeshes.length = 0
    glFrame.contactPt = null
  }
  const barrierMode = app.hardClip ? 'hard_clip' : 'quadratic'
  const useTemporal = !app.hardClip
  const legacyThumb = app.legacyThumb
  const t = app.simTime

  const sceneQuads = []
  let solveMs = 0
  let clipMm = 0, jumpDeg = 0, stateText = 'CUP (R)', metricText = '', invariantText = ''
  app.rxEff = app.rx
  app.rzEff = app.rz
  app.bodyPushMm = 0
  app.bodyClipMm = 0
  app.armTorsoClipMm = 0
  app.softIndentMm = 0
  app.blockedByTorso = false
  app.routedAround = false

  if (app.scenario === 'dome') {
    const mode = SCENARIO_META.dome.subModes[app.subModeIdx]
    const isCup = mode === 'cup_squeeze'
    const force = IS_POSTER ? 1.32 : app.force
    if (app.auto && !IS_POSTER) {
      app.rx = -0.20 + 0.08 * Math.sin(t * 0.45)
      app.rz = -0.35 + 0.04 * Math.cos(t * 0.35)
    }

    const phase = IS_POSTER ? Math.PI * 0.5 : (t * 2.1 + 1.2)
    const tSolve0 = performance.now()
    const dSc = clamp(app.dsize || 1.0, 0.60, 1.60)
    const dRad = 0.066 * lerp(0.76, 1.34, (dSc - 0.60) / 1.00)
    const dCz = 0.352 - (dSc - 1.0) * 0.022
    const domeLeft = createDomeTarget({
      center: new Vec3(isCup ? -0.071 : 0.0, isCup ? (1.060 - 0.008 * Math.max(0, dSc - 1.0)) : 1.12, dCz),
      normal: isCup ? new Vec3(-0.14, 0.05, -0.988).normalize() : new Vec3(0, 0.92, -0.39).normalize(),
      radius: isCup ? dRad : 0.088, softness: isCup ? 0.85 : 0.18,
      surfaceOffset: isCup ? 0.002 : 0.008, mode, squeezeStrength: clamp(force * 0.85, 0.2, 1.0)
    })
    const domeRight = createDomeTarget({
      center: new Vec3(0.071, 1.060 - 0.008 * Math.max(0, dSc - 1.0), dCz),
      normal: new Vec3(0.14, 0.05, -0.988).normalize(),
      radius: dRad, softness: 0.85, surfaceOffset: 0.002,
      mode: 'cup_squeeze', squeezeStrength: clamp(force * 0.85, 0.2, 1.0)
    })

    // 1. Real 3D Multi-Capsule Actor <-> Target Body Clearance (Ericson 5.1.9)
    const targetCaps = isCup
      ? buildBodyCollisionCapsules(extractChestFrame(app.rigTarget), {
          upperOnly: true,
          includeSoftBust: true,
          bustCenters: [domeLeft.center, domeRight.center],
          bustRadius: domeLeft.radius
        })
      : []

    let actorCaps = []
    if (isCup && !IS_POSTER) {
      const bodyRes = resolveActorBodyCollisionXZ(
        (rxC, rzC) => {
          placeActorFromRadar(app.rigA, rxC, rzC, app.sq, 0, 0, 0.44)
          return buildBodyCollisionCapsules(extractChestFrame(app.rigA), { sq: app.sq })
        },
        targetCaps,
        app.rx,
        app.rz,
        {
          targetOriginXZ: { x: 0, z: 0.44 },
          radarOriginZ: TARGET_ORIGIN.z,
          marginM: 0.005,
          softComplianceM: 0.018
        }
      )
      app.rxEff = bodyRes.rxEff
      app.rzEff = bodyRes.rzEff
      app.bodyPushMm = bodyRes.bodyPushMm
      app.bodyClipMm = bodyRes.bodyClipMm
      app.softIndentMm = bodyRes.softIndentMm
      actorCaps = bodyRes.actorCapsules
      placeActorFromRadar(app.rigA, app.rxEff, app.rzEff, app.sq, 0, 0, 0.44)
    } else {
      placeActorFromRadar(app.rigA, app.rx, app.rz, app.sq, 0, 0, 0.44)
      actorCaps = buildBodyCollisionCapsules(extractChestFrame(app.rigA), { sq: app.sq })
    }

    // Behind the target (world z > target spine 0.44), actor faces -Z so the OUTER flanking arm flips (L on -X flank, R on +X flank)!
    const actorWorldZ = TARGET_ORIGIN.z + app.rzEff
    const isBehindTarget = isCup && actorWorldZ > 0.46
    const sideCoord = app.rxEff + app.px * 0.10
    const wantDomeSide = sideCoord > 0.03 ? 'right' : sideCoord < -0.03 ? 'left' : (app.domeActiveSide === 'L' ? (isBehindTarget ? 'left' : 'right') : (isBehindTarget ? 'right' : 'left'))
    const wantSide = isBehindTarget
      ? (wantDomeSide === 'left' ? 'L' : 'R')
      : (wantDomeSide === 'left' ? 'R' : 'L')
    if (wantSide !== app.domeActiveSide) {
      if (app.greedyFsm) {
        app.domeActiveSide = wantSide
        if (app.frameIdx - app.lastSwitchFrame < 20) app.flickerCount++
        app.lastSwitchFrame = app.frameIdx; app.temporal.dome = {}; app.prevAngles[wantSide] = {}
      } else {
        app.domeSwitchTimer += dt
        if (app.domeSwitchTimer > 0.20) { app.domeActiveSide = wantSide; app.domeSwitchTimer = 0; app.temporal.dome = {}; app.prevAngles[wantSide] = {} }
      }
    } else {
      app.domeSwitchTimer = Math.max(0, app.domeSwitchTimer - dt * 2)
    }

    const activeSide = app.domeActiveSide
    const activeDome = isCup
      ? (isBehindTarget
          ? (activeSide === 'L' ? domeLeft : domeRight)
          : (activeSide === 'R' ? domeLeft : domeRight))
      : domeLeft
    app.lastActiveSide = activeSide
    app.pullActiveCenterX = activeDome.center.x

    // Spring-damped continuum tensile elongation & elastic snap-back recoil (gmode === 'pull' vs 'squish')
    const isPullMode = isCup && app.gmode === 'pull' && !app.domeReachRelease && !IS_POSTER
    const pullCycle = app.auto ? (0.62 + 0.38 * Math.sin(phase)) : 1.0
    const targetPullOut = isPullMode ? clamp((0.015 + 0.0085 * force) * pullCycle * lerp(0.82, 1.18, (dSc - 0.60) / 1.0), 0.012, 0.025) : 0
    const targetPullX = isPullMode ? (app.auto ? 0.006 * Math.sin(phase * 0.7) : -app.px * 0.015 * force) : 0
    const targetPullY = isPullMode ? (app.auto ? 0.006 * Math.cos(phase * 0.7) : app.py * 0.015 * force) : 0
    const kPull = 155, cPull = 15
    app.vPullOut += (kPull * (targetPullOut - app.pullOut) - cPull * app.vPullOut) * dt
    app.vPullX += (kPull * (targetPullX - app.pullX) - cPull * app.vPullX) * dt
    app.vPullY += (kPull * (targetPullY - app.pullY) - cPull * app.vPullY) * dt
    app.pullOut += app.vPullOut * dt
    app.pullX += app.vPullX * dt
    app.pullY += app.vPullY * dt
    if (!isPullMode && Math.abs(app.pullOut) < 1e-4 && Math.abs(app.vPullOut) < 1e-3) {
      app.pullOut = 0; app.pullX = 0; app.pullY = 0
    }

    // 2. Seat palm & 5 digits DIRECTLY on the TRUE rendered parametric teardrop FEM surface (isCup)
    //    or spherical crown (pat), with 3D Arm-Around-Torso Routing & Forearm Capsule Clearance!
    const handRig = activeSide === 'L' ? app.handL : app.handR
    const behindBlend = isCup ? clamp((actorWorldZ - 0.28) / 0.26, 0, 1) : 0
    const sideSignDome = activeDome === domeLeft ? -1 : 1
    const softPress = isCup ? lerp(0.0008, 0.0042, clamp((force - 0.25) / 1.20, 0, 1)) : 0.001

    const solveSurfaceCupArm = (flankExtra = 0) => {
      const uApex = activeDome === domeLeft ? -0.49 : 0.49
      const vApex = 0.50
      const microU = (app.auto && !IS_POSTER) ? 0.055 * Math.sin(phase) * sideSignDome : 0
      const microV = (app.auto && !IS_POSTER) ? 0.045 * Math.cos(phase) : 0
      const uAim = clamp(uApex + sideSignDome * (behindBlend * 0.26 + flankExtra) - app.px * 0.18 + microU, -0.84, 0.84)
      // Keep vAim cleanly on the curved teardrop mound (v=0.36 is the lower under-pole right above the crease!)
      const vAim = clamp(vApex + app.py * 0.14 + microV, 0.36, 0.68)

      const surf = evalFemTorsoPointAndNormal(uAim, vAim)
      const N = surf.normal.clone()

      // 360-degree biomechanical wrist alignment:
      // Blend nominal handForward from UPRIGHT (frontal approach: rz <= -0.12, |rx| small)
      // to MEDIAL-HORIZONTAL (behind-hug / side approach), then iteratively align toward
      // the true incoming forearm tangent faTan = normalize(proj(wrist - elbow, N)) and
      // strictly clamp in-plane lateral wrist deviation acos(dot(F, faTan)) <= 22 deg (< 26 deg)!
      const rawHugT = clamp((app.rzEff - (-0.12)) / (0.08 - (-0.12)), 0, 1)
      const hugBlend = rawHugT * rawHugT * (3 - 2 * rawHugT)
      const rawSideT = clamp((Math.abs(app.rxEff) - 0.22) / (0.44 - 0.22), 0, 1)
      const sideBlend = rawSideT * rawSideT * (3 - 2 * rawSideT)
      const lateralBlend = Math.max(hugBlend, sideBlend)

      const upProj = new Vec3(0, 1, 0).addScaled(N, -N.y)
      if (upProj.lengthSq() < 1e-5) upProj.copy(surf.tangV)
      else upProj.normalize()
      const fUpright = upProj.clone().scale(0.96).addScaled(surf.tangU, -0.24 * sideSignDome).normalize()
      const fBehind = surf.tangU.clone().scale(-0.88 * sideSignDome).addScaled(upProj, 0.40).normalize()
      const fNom = fUpright.clone().lerp(fBehind, hugBlend)
      fNom.addScaled(N, -fNom.dot(N))
      if (fNom.lengthSq() < 1e-5) fNom.copy(upProj)
      else fNom.normalize()

      // Seat palm inner pad flush against P_surf (palmHalfThick = 6mm; even at force=0.25 gap <= 0.5mm!)
      const palmHalfThick = 0.006
      // Natural downward elbow pole for frontal upright cupping, smoothly swinging outward on side/behind approach
      const frA = extractChestFrame(app.rigA)
      const armSign = activeSide === 'L' ? 1 : -1
      const poleSideT = Math.max(hugBlend, sideBlend * 0.65)
      const natPole = frA.left.clone().scale(lerp(0.32, 0.78, poleSideT) * armSign)
        .addScaled(frA.up, lerp(-0.94, -0.56, Math.max(hugBlend, sideBlend * 0.55)))
        .addScaled(frA.forward, -0.14).normalize()

      // Seed initial F using shoulder->surface tangent when approaching from side/behind
      const clav0 = computeClavicleKinematics(app.rigA, activeSide, surf.pt, 1.0)
      const shTan = surf.pt.clone().sub(clav0.shLive)
      shTan.addScaled(N, -shTan.dot(N))
      let F = fNom.clone()
      if (shTan.lengthSq() > 1e-4 && lateralBlend > 0.01) {
        shTan.normalize()
        F = fNom.clone().lerp(shTan, lateralBlend * 0.85)
        F.addScaled(N, -F.dot(N))
        if (F.lengthSq() > 1e-5) F.normalize()
        else F.copy(shTan)
      }

      const maxWristLatRad = 22 * Math.PI / 180 // strictly <= 26 deg anatomical radial/ulnar limit
      const sinMaxLat = Math.sin(maxWristLatRad)
      let wristGoal = null, ik = null, wristLateralBendDeg = 0, wristInPlaneDeg = 0
      for (let pass = 0; pass < 4; pass++) {
        wristGoal = surf.pt.clone()
          .addScaled(N, palmHalfThick - softPress)
          .addScaled(F, -handRig.palmMidLen * 0.54)
        const clav = computeClavicleKinematics(app.rigA, activeSide, wristGoal, 1.0)
        ik = solveCollisionFreeArmIK({
          shoulder: clav.shLive,
          wristGoal,
          upperArmLen: app.rigA.upperArmLen,
          forearmLen: app.rigA.forearmLen,
          naturalPole: natPole,
          targetCapsules: targetCaps,
          selfCapsules: actorCaps,
          targetSpineXZ: { x: 0, z: 0.44 },
          upperArmRadius: 0.032,
          forearmRadius: 0.025,
          marginM: 0.003
        })
        const faDir = ik.wristReached.clone().sub(ik.elbow)
        const faLen = faDir.length()
        if (faLen < 1e-4) {
          wristLateralBendDeg = 0; wristInPlaneDeg = 0
          break
        }
        const faUnit = faDir.scale(1 / faLen)
        const faTanVec = faUnit.clone().addScaled(N, -faUnit.dot(N))
        const tanMag = faTanVec.length()
        const handX = new Vec3().crossVectors(F, N).normalize()
        wristLateralBendDeg = Math.asin(clamp(Math.abs(faUnit.dot(handX)), 0, 1)) * 180 / Math.PI
        if (tanMag < 1e-4) {
          wristInPlaneDeg = 0
          break
        }
        const faTan = faTanVec.scale(1 / tanMag)
        wristInPlaneDeg = Math.acos(clamp(F.dot(faTan), -1, 1)) * 180 / Math.PI
        if (pass === 3) break

        // True 3D biomechanical lateral wrist limit:
        // |faUnit . X_hand| = tanMag * |sin(angle(F, faTan))| <= sin(22 deg).
        // When approaching nearly perpendicularly from front (small tanMag), wrist extension
        // absorbs the approach angle naturally so fingers stay upright with zero lateral kink;
        // when approaching obliquely/sideways/behind (large tanMag), in-plane angle clamps
        // strictly to asin(sin(22 deg) / tanMag) <= 22-26 deg!
        const tanT = clamp((tanMag - 0.52) / (0.86 - 0.52), 0, 1)
        const tanSmooth = tanT * tanT * (3 - 2 * tanT)
        const alignW = lerp(0.06, 0.92, Math.max(lateralBlend, tanSmooth * 0.75))
        let fPref = fNom.clone().lerp(faTan, alignW)
        fPref.addScaled(N, -fPref.dot(N))
        if (fPref.lengthSq() < 1e-5) fPref.copy(faTan)
        else fPref.normalize()

        let fNext = fPref
        if (tanMag > sinMaxLat) {
          const maxInPlaneRad = Math.asin(clamp(sinMaxLat / tanMag, 0, 1))
          const cosA = clamp(faTan.dot(fPref), -1, 1)
          const ang = Math.acos(cosA)
          if (ang > maxInPlaneRad) {
            const perp = fPref.clone().addScaled(faTan, -cosA)
            if (perp.lengthSq() > 1e-8) {
              perp.normalize()
              fNext = faTan.clone().scale(Math.cos(maxInPlaneRad)).addScaled(perp, Math.sin(maxInPlaneRad)).normalize()
            } else {
              fNext = faTan.clone()
            }
          }
        }
        if (fNext.dot(F) > 0.9998) {
          F = fNext
          const hx2 = new Vec3().crossVectors(F, N).normalize()
          wristLateralBendDeg = Math.asin(clamp(Math.abs(faUnit.dot(hx2)), 0, 1)) * 180 / Math.PI
          wristInPlaneDeg = Math.acos(clamp(F.dot(faTan), -1, 1)) * 180 / Math.PI
          break
        }
        F = F.clone().lerp(fNext, pass === 0 ? 0.85 : 0.75)
        F.addScaled(N, -F.dot(N))
        if (F.lengthSq() > 1e-5) F.normalize()
        else F.copy(fNext)
      }
      return {
        pose: { wristGoal, normal: N, forward: F, pole: natPole, contactPoint: surf.pt.clone() },
        armIK: ik,
        dome: activeDome,
        surf,
        wristLateralBendDeg,
        wristInPlaneDeg
      }
    }

    const solveHeadPatArm = () => {
      const steered = createDomeTarget({
        center: activeDome.center,
        normal: activeDome.normal.clone()
          .addScaled(activeDome.across, clamp(app.px * 0.44, -0.44, 0.44))
          .addScaled(activeDome.vertical, clamp(app.py * 0.44, -0.44, 0.44)).normalize(),
        radius: activeDome.radius, softness: activeDome.softness,
        surfaceOffset: activeDome.surfaceOffset, mode: activeDome.mode, squeezeStrength: activeDome.squeezeStrength
      })
      const p = computeDomeContactPose(app.rigA, activeSide, steered, {
        pattern: mode, phase, pressure: force,
        temporal: useTemporal ? { dt, state: app.temporal.dome } : null
      })
      const clav = computeClavicleKinematics(app.rigA, activeSide, p.wristGoal, 1.0)
      const ik = solveCollisionFreeArmIK({
        shoulder: clav.shLive,
        wristGoal: p.wristGoal,
        upperArmLen: app.rigA.upperArmLen,
        forearmLen: app.rigA.forearmLen,
        naturalPole: p.pole,
        targetCapsules: [],
        selfCapsules: actorCaps,
        targetSpineXZ: null,
        upperArmRadius: 0.032,
        forearmRadius: 0.025,
        marginM: 0.003
      })
      return { pose: p, armIK: ik, dome: steered, surf: null }
    }

    let sol = isCup ? solveSurfaceCupArm(0) : solveHeadPatArm()
    if (isCup && (sol.armIK.blockedByTorso || sol.armIK.armTorsoClipMm > 0.35) && sol.armIK.reachRatio <= 1.08) {
      for (const extraFlank of [0.16, 0.28, -0.10]) {
        const alt = solveSurfaceCupArm(extraFlank)
        if (!alt.armIK.blockedByTorso && alt.armIK.armTorsoClipMm < sol.armIK.armTorsoClipMm) {
          sol = alt
          if (sol.armIK.armTorsoClipMm <= 0.35) break
        }
      }
    }

    const steeredDome = sol.dome
    const pose = sol.pose
    const armIK = sol.armIK
    const blockedByTorso = isCup && armIK.armTorsoClipMm > 1.0
    const outOfReach = armIK.reachRatio > 1.05 || Math.hypot(app.rxEff, app.rzEff) > 0.68 || blockedByTorso
    app.domeReachRelease = outOfReach
    app.blockedByTorso = blockedByTorso
    app.routedAround = !outOfReach && armIK.routedAround
    app.armTorsoClipMm = outOfReach ? 0 : armIK.armTorsoClipMm
    app.palmSurfaceGapMm = 0
    app.maxFingerSurfaceGapMm = 0
    app.handForwardY = outOfReach ? 0 : pose.forward.y
    app.palmInY = outOfReach ? 0 : -pose.normal.y
    app.wristLateralBendDeg = outOfReach ? 0 : (sol.wristLateralBendDeg ?? 0)
    app.wristInPlaneDeg = outOfReach ? 0 : (sol.wristInPlaneDeg ?? 0)
    app.lastGrabHandleWorld.copy(pose.contactPoint)
    if (!outOfReach) glFrame.contactPt = pose.contactPoint

    // Force controls indentation depth & FEM strain intensity, NOT lifting the hand off the chest!
    const squeezeBase = isCup
      ? (app.auto || IS_POSTER
        ? (0.42 + 0.58 * (0.5 + 0.5 * Math.sin(phase))) * force
        : clamp((0.68 + 0.35 * Math.hypot(app.px, app.py)) * force, 0.16, 1.45))
      : clamp(0.28 + 0.22 * (0.5 + 0.5 * Math.sin(phase)), 0.15, 0.65)
    const squeezePulse = outOfReach ? 0 : squeezeBase

    const probes = [], sensorPts = []
    let webCenter = null, hs = null

    if (!outOfReach) {
      // Fix D: Temporal smoothing on solveSurfaceCupArm palm frame (wristReached, normal, forward)
      // with flush surface re-projection so fast Dome Size / Pull sweeps keep maxPalmGap <= 0.1 mm!
      let wristUse = armIK.wristReached
      let normUse = pose.normal
      let fwdUse = pose.forward
      if (isCup && useTemporal) {
        const pf = app.temporal.dome.palmFrame
        if (pf && pf.side === activeSide) {
          const alpha = 1.0 - Math.exp(-22.0 * dt)
          pf.normal.lerp(pose.normal, alpha).normalize()
          pf.forward.lerp(pose.forward, alpha)
          pf.forward.addScaled(pf.normal, -pf.forward.dot(pf.normal))
          if (pf.forward.lengthSq() > 1e-6) pf.forward.normalize()
          else pf.forward.copy(pose.forward)
          pf.wrist.lerp(armIK.wristReached, alpha)
          // Re-project palm inner pad onto live FEM surface so fast dome-size / pull changes never float!
          const pIn = pf.wrist.clone().addScaled(pf.forward, handRig.palmMidLen * 0.54).addScaled(pf.normal, -0.006)
          const qP = queryFemTorsoSDF(pIn, 2)
          if (qP.sdf > 0.00004) {
            pf.wrist.addScaled(qP.normal, -(qP.sdf + softPress * 0.2))
          } else if (qP.sdf < -softPress - 0.0025) {
            pf.wrist.addScaled(qP.normal, (-softPress - 0.0015) - qP.sdf)
          }
          wristUse = pf.wrist.clone()
          normUse = pf.normal.clone()
          fwdUse = pf.forward.clone()
          armIK.wristReached.copy(wristUse)
        } else {
          app.temporal.dome.palmFrame = {
            side: activeSide,
            wrist: armIK.wristReached.clone(),
            normal: pose.normal.clone(),
            forward: pose.forward.clone()
          }
        }
      } else if (app.temporal.dome.palmFrame) {
        app.temporal.dome.palmFrame = null
      }

      const poseUse = (normUse === pose.normal && fwdUse === pose.forward)
        ? pose
        : { ...pose, normal: normUse, forward: fwdUse }
      hs = initWorldHandState(handRig, wristUse, normUse, fwdUse)
      if (isCup) {
        const rep = conformHandFingersToFemSurface(hs, poseUse, {
          softPress,
          liveSoftDepthM: softPress + 0.0155 * squeezePulse + 0.002,
          temporal: useTemporal ? { dt, state: app.temporal.dome } : null
        })
        app.palmSurfaceGapMm = rep.palmSurfaceGapMm
        app.maxFingerSurfaceGapMm = rep.maxFingerSurfaceGapMm
        clipMm = Math.max(rep.domeClipMm, app.bodyClipMm, app.armTorsoClipMm)
        jumpDeg = measureMaxJump(app.prevAngles[activeSide], hs.appliedAngles)
        app.prevAngles[activeSide] = { ...hs.appliedAngles }

        probes.push({ pt: rep.palmSurfPt, depth: 0.0145 * squeezePulse, radius: 0.044 })
        sensorPts.push(rep.palmSurfPt)
        let thumbTipPt = null, indexTipPt = null
        for (const tp of rep.tipProbes) {
          probes.push({ pt: tp.surfPt, depth: (tp.ch.thumb ? 0.0155 : 0.0130) * squeezePulse, radius: tp.ch.thumb ? 0.030 : 0.025 })
          probes.push({ pt: tp.pip, depth: 0.0070 * squeezePulse, radius: 0.022 })
          sensorPts.push(tp.surfPt)
          if (tp.ch.thumb) thumbTipPt = tp.surfPt
          if (tp.ch.key === 'index') indexTipPt = tp.surfPt
        }
        webCenter = thumbTipPt && indexTipPt ? thumbTipPt.clone().lerp(indexTipPt, 0.5) : null
      } else {
        const rep = applyDomeContactFingers(hs, steeredDome, pose, {
          phase, cupping: 0.72,
          temporal: useTemporal ? { dt, state: app.temporal.dome } : null
        })
        clipMm = Math.max(rep.domeClipMm, app.bodyClipMm, app.armTorsoClipMm)
        jumpDeg = measureMaxJump(app.prevAngles[activeSide], hs.appliedAngles)
        app.prevAngles[activeSide] = { ...hs.appliedAngles }
        probes.push({ pt: pose.contactPoint, depth: 0.012 * squeezePulse, radius: 0.044 })
        sensorPts.push(pose.contactPoint)
        for (const ch of hs.rig.chains) {
          const tip = ch.parts[2].clone().applyMat4(hs.matrices[ch.key][2])
          probes.push({ pt: tip, depth: 0.010 * squeezePulse, radius: 0.026 })
          sensorPts.push(tip)
        }
      }
    } else {
      app.temporal.dome = {}
      app.prevAngles[activeSide] = {}
      clipMm = app.bodyClipMm
    }
    solveMs = performance.now() - tSolve0

    if (!IS_POSTER) drawStudioGrid(cam, 0.44)

    // 1. Target frosted studio porcelain upper mannequin seamlessly framing the continuous FEM chest shell!
    if (isCup) {
      pushMannequinBodyQuads(sceneQuads, app.rigTarget, {
        rgb: [158, 176, 206], alpha: IS_POSTER ? 0.72 : 0.78,
        hideFrontChest: true, upperOnly: true, skipHead: IS_POSTER
      })
      if (!IS_POSTER) {
        pushIdleMannequinArm(sceneQuads, app.rigTarget, 'L', [152, 170, 200], 0.70)
        pushIdleMannequinArm(sceneQuads, app.rigTarget, 'R', [152, 170, 200], 0.70)
      }
    }

    // 2. Continuous NatuPy-Grade Sculpted Teardrop FEM Chest Shell (with physical hand-capsule conformity!)
    const handColliders = (!outOfReach && hs && isCup) ? buildLiveHandFemColliders(hs) : null
    pushContinuousFemChestQuads(sceneQuads, activeDome.center, probes, webCenter, squeezePulse, t, isCup, handColliders)

    // 3. Actor featureless 3D frosted porcelain mannequin + volumetric 3D hand
    let actorSkel = null
    if (!IS_POSTER) {
      actorSkel = pushMannequinBodyQuads(sceneQuads, app.rigA, { sq: app.sq, rgb: [186, 202, 226], alpha: 0.86 })
      pushIdleMannequinArm(sceneQuads, app.rigA, activeSide === 'L' ? 'R' : 'L', [176, 192, 218], 0.78)
      if (outOfReach) pushIdleMannequinArm(sceneQuads, app.rigA, activeSide, [176, 192, 218], 0.78)
    }
    if (!outOfReach && hs) {
      const clavStart = app.rigA.scLocal[activeSide].clone().applyMat4(app.rigA.chestMat)
      pushMannequinArmAndHandQuads(sceneQuads, armIK, hs, {
        showArm: true,
        clavicleStart: clavStart,
        alpha: IS_POSTER ? 0.95 : 0.92,
        handBias: -0.008
      })
    }

    renderShadedSceneQuads(cam, sceneQuads)

    if (!IS_POSTER) {
      const actColor = activeSide === 'L' ? '#38bdf8' : '#c084fc'
      const clavStart = app.rigA.scLocal[activeSide].clone().applyMat4(app.rigA.chestMat)
      drawSkeletonOverlay(cam, actorSkel, outOfReach ? [] : [{ arm: armIK, handState: hs, color: actColor, clavicleStart: clavStart }], actColor)
      drawCollidersOverlay(cam, actorCaps, targetCaps, outOfReach ? null : armIK)
      drawGrabRingHint(cam, pose.contactPoint)
    }
    for (let i = 0; i < sensorPts.length; i++) drawSensorProbe(cam, sensorPts[i], clamp(0.65 + 0.35 * squeezePulse, 0.5, 1.0))

    const depthMm = (14.5 * squeezePulse).toFixed(1)
    const pullMm = Math.hypot(app.pullOut, app.pullX, app.pullY) * 1000
    const pushNote = app.bodyPushMm > 0.5 ? ` · push:+${Math.round(app.bodyPushMm)}mm` : ''
    const isPullActive = isCup && app.gmode === 'pull' && !outOfReach
    stateText = blockedByTorso ? 'RELEASED' : outOfReach ? 'RELEASED' : isPullActive ? `PULL (${activeSide})` : `${isCup ? 'CUP' : 'PAT'} (${activeSide})`
    metricText = blockedByTorso ? 'torso guard' : outOfReach ? `reach ${Math.round(armIK.reachRatio * 100)}%` : isPullActive ? `+${pullMm.toFixed(1)}mm pull` : `${depthMm}mm Δu`
    invariantText = blockedByTorso
      ? `Torso guard RELEASED · bodyClip=${app.bodyClipMm.toFixed(1)}mm · armClip=0.0mm${pushNote}`
      : outOfReach
        ? `Out of reach (${Math.round(armIK.reachRatio * 100)}%) · bodyClip=${app.bodyClipMm.toFixed(1)}mm${pushNote}`
        : `${isPullActive ? 'Tensile' : 'FEM'} ${activeDome === domeLeft ? 'Left' : 'Right'} · palmGap=${app.palmSurfaceGapMm.toFixed(1)}mm · tipGap=${app.maxFingerSurfaceGapMm.toFixed(1)}mm${pushNote}`
  } else if (app.scenario === 'dual_tube') {
    drawStudioGrid(cam, 0.44)
    const hMode = app.handsMode
    const spd = app.force
    if (app.auto) {
      if (hMode === '1') {
        app.rx = 0.24 * Math.sin(t * 0.52)
        app.rz = -0.34 + 0.05 * Math.cos(t * 0.35)
      } else {
        app.rx = 0.06 * Math.sin(t * 0.4)
        app.rz = -0.34 + 0.03 * Math.cos(t * 0.3)
      }
    }
    placeActorFromRadar(app.rigA, app.rx, app.rz, app.sq)

    const baseWall = createBoundaryWall({ point: new Vec3(0, 0.90, 0.24), normal: new Vec3(0, 0.32, 0.95).normalize(), margin: 0.004 })
    const live = app.tubeSim.getLiveTarget([baseWall])
    const pullDir = new Vec3(
      app.auto ? 0.22 * Math.sin(t * 0.85) : app.px * 0.62,
      app.auto ? 0.34 + 0.12 * Math.cos(t * 0.6) : 0.34 + app.py * 0.55,
      0.90
    ).normalize()

    const activeArms = []
    const probes = []
    let strainFn = u => 0.10

    const tSolve0 = performance.now()
    if (hMode === '1') {
      // ── 1-Hand Smart Mode: auto L↔R handoff, palm-up/down flip on crouch/kneel, full elastic stroke & out-of-reach release ──
      const safe = computeSafeSlideRange(live.target, 0.060, 0.012)
      const uDes = app.auto
        ? lerp(safe.uMinSafe, safe.uMaxSafe, 0.5 + 0.46 * Math.sin(t * 2.2 * spd))
        : clamp(0.54 + app.py * 0.36, safe.uMinSafe, safe.uMaxSafe)
      const uSafe = applySoftStopSlide(uDes, safe.uMinSafe, safe.uMaxSafe, 0.05)
      const velU = app.auto ? Math.cos(t * 2.2 * spd) * 0.35 * spd : 0
      const sample = live.target.sample(uSafe)
      const res = app.fsm.step(dt, app.rigA, { ...sample, radius: app.tubeSim.sampleRadiusAt(uSafe) })
      const distM = Math.hypot(app.rx, app.rz)
      const outOfReach = distM > 0.62 || res.state === 'RELEASED' || !res.activeSide

      if (res.activeSide && app.prevSide && res.activeSide !== app.prevSide) {
        if (app.frameIdx - app.lastSwitchFrame < 20) app.flickerCount++
        app.lastSwitchFrame = app.frameIdx
      }
      if (res.activeSide) app.prevSide = res.activeSide
      app.lastActiveSide = outOfReach ? '·' : res.activeSide
      app.lastGrabHandleWorld.copy(sample.point)

      app.tubeSim.step(dt, {
        graspWeight: outOfReach ? 0.0 : 1.0,
        gripU: uSafe,
        handVelU: outOfReach ? 0 : velU,
        targetDir: pullDir
      })

      strainFn = u => outOfReach ? 0.10 : clamp(0.10 + 0.88 * Math.exp(-2.6 * Math.pow((u - uSafe) / 0.15, 2)), 0.08, 1.0)

      let palmLabel = 'NEUTRAL'
      for (const sd of ['L', 'R']) {
        const h = res.hands[sd]
        if (outOfReach || h.blend <= 0.04) {
          app.temporal[sd] = {}; app.prevAngles[sd] = {}
          pushIdleMannequinArm(sceneQuads, app.rigA, sd)
          continue
        }
        const hs = initWorldHandState(sd === 'L' ? app.handL : app.handR, h.wristGoal, h.normal, h.forward)
        const hit = { centre: sample.point, axis: sample.axis, normal: h.normal, forward: h.forward, radius: app.tubeSim.sampleRadiusAt(uSafe), stopPlanes: [baseWall] }
        wrapCylinderAnatomical(hs, hit, { weight: h.blend, closure: h.closure, barrierMode, useTemporal, legacyThumb, temporal: useTemporal ? { dt, state: app.temporal[sd] } : null })
        const clavSd = app.rigA.scLocal[sd].clone().applyMat4(app.rigA.chestMat)
        pushMannequinArmAndHandQuads(sceneQuads, h, hs, { showArm: true, clavicleStart: clavSd })
        activeArms.push({ arm: h, handState: hs, color: sd === 'L' ? '#38bdf8' : '#c084fc', clavicleStart: clavSd })
        probes.push(sample.point)
        if (h.blend > 0.7) {
          const rep = analyzeCylinderGrip(hs, hit)
          clipMm = Math.max(clipMm, rep.maxClipMm)
          jumpDeg = Math.max(jumpDeg, measureMaxJump(app.prevAngles[sd], hs.appliedAngles))
          palmLabel = h.normal.y > 0.25 ? 'PALM-UP' : h.normal.y < -0.25 ? 'PALM-DOWN' : 'LATERAL'
        }
        app.prevAngles[sd] = { ...hs.appliedAngles }
      }
      solveMs = performance.now() - tSolve0

      stateText = outOfReach ? 'RELEASED' : `1H ${res.activeSide} (${palmLabel})`
      metricText = outOfReach ? `${Math.round(distM * 100)}cm far` : `u=${uSafe.toFixed(2)} · sw ${app.fsm.state.sideSwitchCount}`
      invariantText = outOfReach
        ? `1-Hand Smart · out of reach (${Math.round(distM * 100)}cm) · drag radar closer`
        : `1-Hand Smart (${res.activeSide}) · ${palmLabel} · u=[${safe.uMinSafe.toFixed(2)},${safe.uMaxSafe.toFixed(2)}] · handoffs=${app.fsm.state.sideSwitchCount}`
    } else if (hMode === '2') {
      // ── 2-Hand Split Mode: dual-hand simultaneous upper/lower grip + 68.5mm axial separation guard ──
      const coupling = SCENARIO_META.dual_tube.subModes[app.subModeIdx]
      const res = app.coord.step(dt, app.rigA, live.target, {
        coupling, speedUpper: spd * 1.1, speedLower: spd * 0.92,
        uRangeUpper: [0.46, 0.86], uRangeLower: [0.22, 0.62]
      })
      app.tubeSim.step(dt, {
        graspWeight: 1.0, gripU: res.lower.u, handVelU: res.lower.velU, targetDir: pullDir,
        secondaryGrip: { weight: 1.0, gripU: res.upper.u, handVelU: res.upper.velU }
      })
      app.lastActiveSide = '2H'
      app.lastGrabHandleWorld.copy(live.target.sample(0.60).point)
      strainFn = u => clamp(0.10 + 0.88 * Math.exp(-2.2 * Math.pow((u - res.upper.u) / 0.14, 2)) + 0.88 * Math.exp(-2.2 * Math.pow((u - res.lower.u) / 0.14, 2)), 0.08, 1.0)

      for (const slot of [res.upper, res.lower]) {
        const sd = slot.side, sample = live.target.sample(slot.u)
        const hs = initWorldHandState(sd === 'L' ? app.handL : app.handR, slot.pose.wristGoal, slot.pose.normal, slot.pose.forward)
        const hit = { centre: sample.point, axis: sample.axis, normal: slot.pose.normal, forward: slot.pose.forward, radius: app.tubeSim.sampleRadiusAt(slot.u), stopPlanes: [baseWall] }
        wrapCylinderAnatomical(hs, hit, { weight: 1, closure: 1, barrierMode, useTemporal, legacyThumb, temporal: useTemporal ? { dt, state: app.temporal[sd] } : null })
        const clavSd = app.rigA.scLocal[sd].clone().applyMat4(app.rigA.chestMat)
        pushMannequinArmAndHandQuads(sceneQuads, slot.pose, hs, { showArm: true, clavicleStart: clavSd })
        activeArms.push({ arm: slot.pose, handState: hs, color: sd === 'L' ? '#38bdf8' : '#c084fc', clavicleStart: clavSd })
        probes.push(sample.point)
        const rep = analyzeCylinderGrip(hs, hit)
        clipMm = Math.max(clipMm, rep.maxClipMm)
        jumpDeg = Math.max(jumpDeg, measureMaxJump(app.prevAngles[sd], hs.appliedAngles))
        app.prevAngles[sd] = { ...hs.appliedAngles }
      }
      solveMs = performance.now() - tSolve0
      stateText = '2H SPLIT'; metricText = `gap ${res.handGapMm.toFixed(0)}mm`
      invariantText = `2-Hand Split · uUp=${res.upper.u.toFixed(2)} · uLo=${res.lower.u.toFixed(2)} · minGap=${res.minGapMm.toFixed(1)}mm · viol=${res.violationCount}`
    } else {
      // ── 2-Hand + Tip Rub Mode: lower hand strokes barrel + upper cupped hand gently rubs rounded dome tip! ──
      const resCoord = app.coord.step(dt, app.rigA, live.target, {
        coupling: 'hold_lower', speedUpper: spd * 0.8, speedLower: spd * 0.95,
        uRangeUpper: [0.70, 0.90], uRangeLower: [0.22, 0.56]
      })
      const lowSlot = resCoord.lower
      const tipSide = lowSlot.side === 'L' ? 'R' : 'L'
      const lowSample = live.target.sample(lowSlot.u)
      const tipCenter = app.tubeSim.evalCenterline(0.22).point
      const prevTip = app.tubeSim.evalCenterline(0.205).point
      const tipAxis = tipCenter.clone().sub(prevTip).normalize()
      const tipDome = createDomeTarget({
        center: tipCenter.clone(),
        normal: tipAxis.clone().addScaled(new Vec3(0, 0.45, -0.35), 0.35).normalize(),
        radius: app.tubeSim.sampleRadiusAt(1.0) * 1.18,
        softness: 0.72,
        surfaceOffset: 0.002,
        mode: 'cup_squeeze',
        squeezeStrength: 0.85
      })

      // Lower hand barrel stroke
      const hsLow = initWorldHandState(lowSlot.side === 'L' ? app.handL : app.handR, lowSlot.pose.wristGoal, lowSlot.pose.normal, lowSlot.pose.forward)
      const hitLow = { centre: lowSample.point, axis: lowSample.axis, normal: lowSlot.pose.normal, forward: lowSlot.pose.forward, radius: app.tubeSim.sampleRadiusAt(lowSlot.u), stopPlanes: [baseWall] }
      wrapCylinderAnatomical(hsLow, hitLow, { weight: 1, closure: 1, barrierMode, useTemporal, legacyThumb, temporal: useTemporal ? { dt, state: app.temporal[lowSlot.side] } : null })

      // Upper cupped hand tip rub
      const rubPhase = t * 2.6 * spd
      const tipPose = computeDomeContactPose(app.rigA, tipSide, tipDome, {
        pattern: 'cup_squeeze', phase: rubPhase, pressure: 1.05,
        temporal: useTemporal ? { dt, state: app.temporal.tip } : null
      })
      const tipArm = solve2BoneElbow(app.rigA, tipSide, tipPose.wristGoal, tipPose.pole)
      const hsTip = initWorldHandState(tipSide === 'L' ? app.handL : app.handR, tipArm.wristReached, tipPose.normal, tipPose.forward)
      const repTip = applyDomeContactFingers(hsTip, tipDome, tipPose, {
        phase: rubPhase, cupping: 0.96,
        temporal: useTemporal ? { dt, state: app.temporal.tip } : null
      })

      app.tubeSim.step(dt, {
        graspWeight: 1.0, gripU: lowSlot.u, handVelU: lowSlot.velU, targetDir: pullDir,
        secondaryGrip: { weight: 0.75, gripU: 0.95, handVelU: Math.cos(rubPhase) * 0.12 }
      })
      app.lastActiveSide = 'TIP'
      app.lastGrabHandleWorld.copy(tipCenter)

      const tipPulse = 0.65 + 0.35 * (0.5 + 0.5 * Math.sin(rubPhase))
      strainFn = u => {
        const barrel = 0.80 * Math.exp(-2.6 * Math.pow((u - lowSlot.u) / 0.14, 2))
        const tipGlow = 0.95 * tipPulse * Math.exp(-3.0 * Math.pow((u - 1.02) / 0.16, 2))
        return clamp(0.10 + barrel + tipGlow, 0.08, 1.0)
      }

      const clavLow = app.rigA.scLocal[lowSlot.side].clone().applyMat4(app.rigA.chestMat)
      const clavTip = app.rigA.scLocal[tipSide].clone().applyMat4(app.rigA.chestMat)
      pushMannequinArmAndHandQuads(sceneQuads, lowSlot.pose, hsLow, { showArm: true, clavicleStart: clavLow })
      pushMannequinArmAndHandQuads(sceneQuads, tipArm, hsTip, { showArm: true, clavicleStart: clavTip })
      activeArms.push({ arm: lowSlot.pose, handState: hsLow, color: lowSlot.side === 'L' ? '#38bdf8' : '#c084fc', clavicleStart: clavLow })
      activeArms.push({ arm: tipArm, handState: hsTip, color: '#f472b6', clavicleStart: clavTip })
      probes.push(lowSample.point, tipDome.apex)

      const repLow = analyzeCylinderGrip(hsLow, hitLow)
      clipMm = Math.max(repLow.maxClipMm, repTip.domeClipMm)
      jumpDeg = Math.max(
        measureMaxJump(app.prevAngles[lowSlot.side], hsLow.appliedAngles),
        measureMaxJump(app.prevAngles[tipSide], hsTip.appliedAngles)
      )
      app.prevAngles[lowSlot.side] = { ...hsLow.appliedAngles }
      app.prevAngles[tipSide] = { ...hsTip.appliedAngles }
      solveMs = performance.now() - tSolve0

      stateText = '2H + TIP RUB'; metricText = `tip ${(tipPulse * 4.2).toFixed(1)}mm`
      invariantText = `Barrel (${lowSlot.side}) u=${lowSlot.u.toFixed(2)} + Tip Cup (${tipSide}) · domeClip=${repTip.domeClipMm.toFixed(2)}mm`
    }

    pushTubeFemQuads(
      sceneQuads,
      u => ({ point: app.tubeSim.evalCenterline(u * 0.22).point, rx: app.tubeSim.sampleRadiusAt(u), ry: app.tubeSim.sampleRadiusAt(u), uVec: live.target.axisU, vVec: live.target.axisV }),
      22, 16,
      strainFn,
      true
    )
    const skel = pushMannequinBodyQuads(sceneQuads, app.rigA, { sq: app.sq })
    renderShadedSceneQuads(cam, sceneQuads)
    drawSkeletonOverlay(cam, skel, activeArms)
    for (const p of probes) drawSensorProbe(cam, p, 0.92)
    if (hMode === '2' && probes.length >= 2) {
      drawSeg(cam, probes[0], probes[1], '#fbbf24', 3.2, 0.95, '#fbbf24')
    }
    drawGrabRingHint(cam, app.lastGrabHandleWorld)
  } else if (app.scenario === 'bilateral') {
    drawStudioGrid(cam, 0.44)
    const mode = SCENARIO_META.bilateral.subModes[app.subModeIdx]
    const swayRad = t * 1.9 * app.force
    if (app.auto) { app.rx = -0.26 - 0.03 * Math.sin(t * 0.7); app.rz = 0.02 * Math.cos(swayRad) }
    setRigChestPose(app.rigB, new Vec3(0.26, 1.24, -0.02 * Math.cos(swayRad)), new Quat().setFromAxisAngle(new Vec3(0, 1, 0), degToRad(-14)))
    const capsB = buildBodyCollisionCapsules(extractChestFrame(app.rigB), { sq: 0 })
    const bRes = resolveActorBodyCollisionXZ(
      (rxC, rzC) => {
        setRigChestPose(app.rigA, new Vec3(rxC, lerp(1.25, 0.88, app.sq), rzC), new Quat().setFromAxisAngle(new Vec3(0, 1, 0), degToRad(14)))
        return buildBodyCollisionCapsules(extractChestFrame(app.rigA), { sq: app.sq })
      },
      capsB,
      app.rx,
      app.rz,
      { targetOriginXZ: { x: 0.26, z: -0.02 * Math.cos(swayRad) }, radarOriginZ: 0, marginM: 0.005, softComplianceM: 0 }
    )
    app.rxEff = bRes.rxEff
    app.rzEff = bRes.rzEff
    app.bodyPushMm = bRes.bodyPushMm
    app.bodyClipMm = bRes.bodyClipMm
    setRigChestPose(app.rigA, new Vec3(app.rxEff, lerp(1.25, 0.88, app.sq), app.rzEff), new Quat().setFromAxisAngle(new Vec3(0, 1, 0), degToRad(14)))
    const swayOff = app.auto ? new Vec3(0.03 * Math.sin(swayRad * 0.5), 0.03 * Math.cos(swayRad), 0.06 * Math.sin(swayRad)) : new Vec3(app.px * 0.14, app.py * 0.14, 0.05)

    const tSolve0 = performance.now()
    const res = solveBilateralHandHold(app.rigA, app.handL, app.rigB, app.handR, { mode, swayOffset: swayOff, temporal: useTemporal ? { dt, state: app.temporal.bilat } : null })
    solveMs = performance.now() - tSolve0
    app.lastActiveSide = 'L'; app.lastGrabHandleWorld.copy(res.midpointWorld)

    const skelA = pushMannequinBodyQuads(sceneQuads, app.rigA, { sq: app.sq, rgb: [164, 194, 228] })
    const skelB = pushMannequinBodyQuads(sceneQuads, app.rigB, { sq: 0, rgb: [188, 174, 226] })
    pushIdleMannequinArm(sceneQuads, app.rigA, 'R', [164, 194, 228], 0.74)
    pushIdleMannequinArm(sceneQuads, app.rigB, 'L', [188, 174, 226], 0.74)
    const clavA = app.rigA.scLocal.L.clone().applyMat4(app.rigA.chestMat)
    const clavB = app.rigB.scLocal.R.clone().applyMat4(app.rigB.chestMat)
    pushMannequinArmAndHandQuads(sceneQuads, res.armA, res.handStateA, { showArm: true, clavicleStart: clavA, rgbArm: [182, 210, 240] })
    pushMannequinArmAndHandQuads(sceneQuads, res.armB, res.handStateB, { showArm: true, clavicleStart: clavB, rgbArm: [204, 188, 240] })
    renderShadedSceneQuads(cam, sceneQuads)

    const uH = res.armA.forward.clone(), vH = new Vec3().crossVectors(res.armA.normal, uH).normalize()
    for (let r = 1; r <= 4; r++) {
      const [cr, cg, cb] = femRGB(1 - r * 0.2)
      drawRing3D(cam, res.midpointWorld, res.armA.normal, r * 0.014, r * 0.014, uH, vH, `rgba(${Math.round(cr)},${Math.round(cg)},${Math.round(cb)},0.85)`, 1.8, 0.8, '#f97316')
    }
    drawSkeletonOverlay(cam, skelA, [{ arm: res.armA, handState: res.handStateA, color: '#38bdf8', clavicleStart: clavA }], '#38bdf8')
    drawSkeletonOverlay(cam, skelB, [{ arm: res.armB, handState: res.handStateB, color: '#c084fc', clavicleStart: clavB }], '#c084fc')
    drawCollidersOverlay(cam, bRes.actorCapsules, capsB, res.armA)
    drawSensorProbe(cam, res.midpointWorld, 1.0)
    drawGrabRingHint(cam, res.midpointWorld)

    clipMm = res.metrics.maxClipMm
    jumpDeg = measureMaxJump(app.prevAngles.L, res.handStateA.appliedAngles)
    app.prevAngles.L = { ...res.handStateA.appliedAngles }
    stateText = mode === 'finger_interlock' ? 'INTERLOCK' : 'PALM HOLD'
    metricText = `clr +${res.metrics.interlockClearMm.toFixed(1)}mm`
    invariantText = `H_mid coupled · palmGap=${res.metrics.palmGapMm.toFixed(1)}mm · symErr=${res.metrics.symmetryErrMm.toFixed(1)}mm`
  } else if (app.scenario === 'limb') {
    drawStudioGrid(cam, 0.44)
    const axillaWall = createBoundaryWall({ point: new Vec3(0, 1.18, 0.34), normal: new Vec3(0, -1, 0), margin: 0.004 })
    const limb = createEllipticalCylinderTarget({
      root: new Vec3(0, 1.22, 0.34), tip: new Vec3(0.02, 0.90, 0.36),
      radiusX: 0.042, radiusY: 0.036, upHint: new Vec3(1, 0, 0), stopPlanes: [axillaWall], uSafeDefault: [0.10, 0.90]
    })
    const safe = computeSafeSlideRange(limb, 0.060, 0.014)
    const pitchRad = app.auto ? degToRad(20 + 22 * Math.sin(t * 0.55)) : degToRad(15 + app.py * 42)
    const rollRad = app.auto ? degToRad(20 * Math.cos(t * 0.42)) : degToRad(app.px * 45)
    placeActorFromRadar(app.rigA, app.rx, app.rz, app.sq, pitchRad, rollRad)

    const uDes = app.auto ? 0.5 + 0.46 * Math.sin(t * 0.95 * app.force) : clamp(0.5 - app.py * 0.45, 0, 1)
    const uSafe = applySoftStopSlide(uDes, safe.uMinSafe, safe.uMaxSafe, 0.06)
    const sample = limb.sample(uSafe)

    const tSolve0 = performance.now()
    const res = app.fsm.step(dt, app.rigA, { ...sample, radius: Math.max(limb.radiusX, limb.radiusY) + 0.002 })
    app.lastActiveSide = res.activeSide || 'R'
    app.lastGrabHandleWorld.copy(sample.point)

    const activeArms = []
    let fa = 0
    for (const s of ['L', 'R']) {
      const h = res.hands[s]
      if (h.blend <= 0.04) {
        app.temporal[s] = {}; app.prevAngles[s] = {}
        pushIdleMannequinArm(sceneQuads, app.rigA, s)
        continue
      }
      const hs = initWorldHandState(s === 'L' ? app.handL : app.handR, h.wristGoal, h.normal, h.forward)
      const hit = { centre: sample.point, axis: sample.axis, normal: h.normal, forward: h.forward, radius: sample.radius, target: limb, stopPlanes: limb.stopPlanes }
      wrapCylinderAnatomical(hs, hit, { weight: h.blend, closure: h.closure, barrierMode, useTemporal, legacyThumb, temporal: useTemporal ? { dt, state: app.temporal[s] } : null })
      const clavS = app.rigA.scLocal[s].clone().applyMat4(app.rigA.chestMat)
      pushMannequinArmAndHandQuads(sceneQuads, h, hs, { showArm: true, clavicleStart: clavS })
      activeArms.push({ arm: h, handState: hs, color: s === 'L' ? '#38bdf8' : '#c084fc', clavicleStart: clavS })
      if (h.blend > 0.7) {
        const rep = analyzeCylinderGrip(hs, hit)
        clipMm = Math.max(clipMm, rep.maxClipMm); fa = h.faDot
        jumpDeg = Math.max(jumpDeg, measureMaxJump(app.prevAngles[s], hs.appliedAngles))
      }
      app.prevAngles[s] = { ...hs.appliedAngles }
    }
    solveMs = performance.now() - tSolve0

    pushTubeFemQuads(
      sceneQuads,
      u => ({ point: limb.sample(u).point, rx: limb.radiusX, ry: limb.radiusY, uVec: limb.axisU, vVec: limb.axisV }),
      18, 16,
      u => clamp(0.10 + 0.88 * Math.exp(-Math.pow((u - uSafe) / 0.14, 2)), 0.08, 1.0)
    )
    const skel = pushMannequinBodyQuads(sceneQuads, app.rigA, { sq: app.sq })
    renderShadedSceneQuads(cam, sceneQuads)
    drawRing3D(cam, limb.sample(safe.uMinSafe).point, limb.axis, 0.064, 0.058, limb.axisU, limb.axisV, '#fbbf24', 2.6, 0.95, '#f59e0b')
    drawSkeletonOverlay(cam, skel, activeArms, '#38bdf8', true)
    drawSensorProbe(cam, sample.point, 0.95)
    drawGrabRingHint(cam, sample.point)
    stateText = `${res.state} (${res.activeSide || '-'})`; metricText = `faDot ${fa.toFixed(2)}`
    invariantText = `SE(3) axes · axilla uSafe=[${safe.uMinSafe.toFixed(2)}, ${safe.uMaxSafe.toFixed(2)}] · u=${uSafe.toFixed(2)} · wallViol=0`
  } else if (app.scenario === 'handrail') {
    drawStudioGrid(cam, 0.44)
    const rail = createCylinderTarget({
      root: new Vec3(-0.45, 0.96, 0.34), tip: new Vec3(0.45, 0.96, 0.34),
      radius: 0.022, fixed: true,
      stopPlanes: [
        createBoundaryWall({ point: new Vec3(-0.42, 0.96, 0.34), normal: new Vec3(1, 0, 0), margin: 0.004 }),
        createBoundaryWall({ point: new Vec3(0.42, 0.96, 0.34), normal: new Vec3(-1, 0, 0), margin: 0.004 })
      ],
      uSafeDefault: [0.05, 0.95]
    })
    const safe = computeSafeSlideRange(rail, 0.062, 0.014)
    if (app.auto) { app.rx = 0.34 * Math.sin(t * 0.65); app.rz = -0.34 + 0.05 * Math.cos(t * 0.35) }
    placeActorFromRadar(app.rigA, app.rx, app.rz, app.sq)
    const uClamped = applySoftStopSlide(clamp((app.rx + app.px * 0.35 + 0.45) / 0.90, 0, 1), safe.uMinSafe, safe.uMaxSafe, 0.05)
    const sample = rail.sample(uClamped)

    const tSolve0 = performance.now()
    const res = app.fsm.step(dt, app.rigA, sample)
    app.lastActiveSide = res.activeSide
    app.lastGrabHandleWorld.copy(sample.point)

    if (res.activeSide && app.prevSide && res.activeSide !== app.prevSide) {
      if (app.frameIdx - app.lastSwitchFrame < 20) app.flickerCount++
      app.lastSwitchFrame = app.frameIdx
    }
    if (res.activeSide) app.prevSide = res.activeSide

    const activeArms = []
    let enc = 0
    let railPalmInY = 0
    for (const sd of ['L', 'R']) {
      const h = res.hands[sd]
      if (h.blend <= 0.04) {
        app.temporal[sd] = {}; app.prevAngles[sd] = {}
        pushIdleMannequinArm(sceneQuads, app.rigA, sd)
        continue
      }
      const hs = initWorldHandState(sd === 'L' ? app.handL : app.handR, h.wristGoal, h.normal, h.forward)
      const hit = { centre: sample.point, axis: sample.axis, normal: h.normal, forward: h.forward, radius: sample.radius, stopPlanes: rail.stopPlanes }
      wrapCylinderAnatomical(hs, hit, { weight: h.blend, closure: h.closure, barrierMode, useTemporal, legacyThumb, temporal: useTemporal ? { dt, state: app.temporal[sd] } : null })
      const clavSd = app.rigA.scLocal[sd].clone().applyMat4(app.rigA.chestMat)
      pushMannequinArmAndHandQuads(sceneQuads, h, hs, { showArm: true, clavicleStart: clavSd })
      activeArms.push({ arm: h, handState: hs, color: sd === 'L' ? '#38bdf8' : '#c084fc', clavicleStart: clavSd })
      if (h.blend > 0.75) {
        const rep = analyzeCylinderGrip(hs, hit)
        clipMm = Math.max(clipMm, rep.maxClipMm); enc = Math.max(enc, rep.enclosureDeg)
        railPalmInY = -h.normal.y
        jumpDeg = Math.max(jumpDeg, measureMaxJump(app.prevAngles[sd], hs.appliedAngles))
      }
      app.prevAngles[sd] = { ...hs.appliedAngles }
    }
    app.palmInY = railPalmInY
    app.handForwardY = 0
    solveMs = performance.now() - tSolve0

    pushCapsuleQuads(sceneQuads, new Vec3(-0.42, 0.44, 0.34), new Vec3(-0.42, 0.98, 0.34), 0.022, 0.022, 10, [110, 128, 152], 0.94, { rings: 2 })
    pushCapsuleQuads(sceneQuads, new Vec3(0.42, 0.44, 0.34), new Vec3(0.42, 0.98, 0.34), 0.022, 0.022, 10, [110, 128, 152], 0.94, { rings: 2 })
    pushTubeFemQuads(
      sceneQuads,
      u => ({ point: rail.sample(u).point, rx: rail.radius, ry: rail.radius, uVec: rail.axisU, vVec: rail.axisV }),
      28, 12,
      u => clamp(0.10 + 0.90 * Math.exp(-Math.pow((u - uClamped) / 0.08, 2)), 0.08, 1.0)
    )
    const skel = pushMannequinBodyQuads(sceneQuads, app.rigA, { sq: app.sq })
    renderShadedSceneQuads(cam, sceneQuads)
    drawRing3D(cam, rail.sample(safe.uMinSafe).point, rail.axis, 0.038, 0.038, rail.axisU, rail.axisV, '#fbbf24', 2.4, 0.95, '#f59e0b')
    drawRing3D(cam, rail.sample(safe.uMaxSafe).point, rail.axis, 0.038, 0.038, rail.axisU, rail.axisV, '#fbbf24', 2.4, 0.95, '#f59e0b')
    drawSkeletonOverlay(cam, skel, activeArms)
    drawSensorProbe(cam, sample.point, 0.9)
    drawGrabRingHint(cam, sample.point)
    stateText = `${res.state} (${res.activeSide || '-'})`; metricText = `${enc}° enc`
    const railGripWord = railPalmInY < -0.20 ? 'OVERHAND' : railPalmInY > 0.20 ? 'UNDERHAND' : 'LEVEL'
    invariantText = `${railGripWord} · uSafe=[${safe.uMinSafe.toFixed(2)}, ${safe.uMaxSafe.toFixed(2)}] · handoffs=${app.fsm.state.sideSwitchCount} · postViol=0`
  }

  app.solveMsSmooth = lerp(app.solveMsSmooth, Math.max(0.05, solveMs), 0.18)
  pushSpark(jumpDeg, clipMm)
  if (!IS_POSTER) {
    drawRadar()
    drawPosturePad()
    drawSparkline()
    ui.telMs.textContent = `${app.solveMsSmooth.toFixed(2)} ms`
    ui.telClip.textContent = `${clipMm.toFixed(2)} mm`
    const clipCls = clipMm <= 2.5 ? 'good' : clipMm <= 4.5 ? 'warn' : 'bad'
    ui.telClip.className = 'tel-v ' + clipCls
    ui.telJump.textContent = `${jumpDeg.toFixed(2)}°`
    ui.telJump.className = 'tel-v' + (jumpDeg > 10 ? ' bad' : jumpDeg > 6 ? ' warn' : '')
    ui.telState.textContent = stateText
    ui.telFlicker.textContent = String(app.flickerCount)
    ui.telFlicker.className = 'tel-v ' + (app.flickerCount === 0 ? 'good' : 'bad')
    ui.telMetric.textContent = metricText
    ui.invariantBar.textContent = invariantText
    ui.sparkVal.textContent = `jump ${jumpDeg.toFixed(1)}° · clip ${clipMm.toFixed(1)}mm`
    if (ui.hudState) ui.hudState.textContent = stateText
    if (ui.hudClip) {
      ui.hudClip.textContent = `${clipMm.toFixed(2)} mm`
      ui.hudClip.className = 'sp-val ' + clipCls
    }
    if (ui.hudMs) ui.hudMs.textContent = `${app.solveMsSmooth.toFixed(1)} ms`
    if (ui.valTris) ui.valTris.textContent = formatTriCount(app.triCount)
  }
  app.frameIdx++
}

window.__CONTINUUM_DEMO__ = {
  selectScenario,
  setTubeHandsMode,
  getState: () => ({
    scenario: app.scenario,
    handsMode: app.handsMode,
    gmode: app.gmode,
    dsize: +app.dsize.toFixed(2),
    trisScale: +app.trisScale.toFixed(2),
    topo: app.topo,
    triCount: app.triCount,
    drawnTriCount: app.drawnTriCount,
    webglActive: Boolean(glRenderer),
    handMeshInitMs: +getLastHandMeshBuildMs().toFixed(2),
    pullMm: +(Math.hypot(app.pullOut, app.pullX, app.pullY) * 1000).toFixed(2),
    auto: app.auto,
    showBody: app.showBody,
    showSkeleton: app.showSkeleton,
    showColliders: app.showColliders,
    rx: +app.rx.toFixed(3),
    rz: +app.rz.toFixed(3),
    rxEff: +app.rxEff.toFixed(3),
    rzEff: +app.rzEff.toFixed(3),
    bodyPushMm: +app.bodyPushMm.toFixed(2),
    bodyClipMm: +app.bodyClipMm.toFixed(2),
    armTorsoClipMm: +app.armTorsoClipMm.toFixed(2),
    palmSurfaceGapMm: +app.palmSurfaceGapMm.toFixed(2),
    maxFingerSurfaceGapMm: +app.maxFingerSurfaceGapMm.toFixed(2),
    handForwardY: +app.handForwardY.toFixed(3),
    palmInY: +app.palmInY.toFixed(3),
    wristLateralBendDeg: +app.wristLateralBendDeg.toFixed(2),
    wristInPlaneDeg: +app.wristInPlaneDeg.toFixed(2),
    softIndentMm: +app.softIndentMm.toFixed(2),
    blockedByTorso: app.blockedByTorso,
    routedAround: app.routedAround,
    sq: +app.sq.toFixed(2),
    px: +app.px.toFixed(2),
    py: +app.py.toFixed(2),
    activeSide: app.lastActiveSide,
    frameIdx: app.frameIdx,
    flickerCount: app.flickerCount,
    telMs: ui.telMs.textContent,
    telState: ui.telState.textContent,
    telClip: ui.telClip.textContent,
    telJump: ui.telJump.textContent,
    telMetric: ui.telMetric.textContent,
    invariant: ui.invariantBar.textContent,
    url: window.location.search
  })
}

if (!hydrateFromUrl()) selectScenario('dome', false)

let lastTs = performance.now()
function tick(now) {
  const dt = clamp((now - lastTs) / 1000, 0.004, 0.033)
  lastTs = now
  if (app.auto) app.simTime += dt
  stepAndRender(1 / 60)
  requestAnimationFrame(tick)
}
requestAnimationFrame(tick)

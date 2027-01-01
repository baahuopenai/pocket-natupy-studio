// ContinuumGrasp bridge for Pocket NatuPy Studio (MIT License, https://github.com/NWYLZW/continuum-grasp)
// Couples zero-dependency SE(3) clavicle-arm IK, hysteresis grasp FSM, dome soft-contact,
// bilateral hand-holding/interlocking, and compliant-tube soft-tissue solvers to the live avatar:
//   1. Solid 3D WebGL watertight DQS hand + muscular arm + deformable target primitive renderer
//   2. Live ContactReaction packets feeding head lean/nod, torso sway, arm IK, & NatuPy 5-DOF impulse
//   3. Pixel-matched 2D wireframe IK + telemetry overlay (exact same pinhole camera projection)

import {
  Vec3,
  Quat,
  clamp,
  lerp,
  buildOrthonormalBasis,
  createActorRig,
  setRigChestPose,
  createCanonicalHandRig,
  initWorldHandState,
  createBoundaryWall,
  createCylinderTarget,
  createDomeTarget,
  computeSafeSlideRange,
  applySoftStopSlide,
  createCompliantTubeSim,
  createDynamicGraspFSM,
  wrapCylinderAnatomical,
  analyzeCylinderGrip,
  computeDomeContactPose,
  applyDomeContactFingers,
  solveBilateralHandHold,
  DOME_PATTERNS,
  BILATERAL_MODES,
} from "/continuum-grasp/src/index.js";

export { DOME_PATTERNS, BILATERAL_MODES };
export { SKIN_TONES, toneFromHexOrRgb, analyzePhotoLightingAndTone } from "/realistic_hand_gl.js";
import {
  SKIN_TONES,
  createRealisticHandGL,
  computeHandDetailAttrs,
  computeArmFadeAttrs,
} from "/realistic_hand_gl.js";

const FEM_STOPS = [
  [0.00,  46,  42, 134],
  [0.16,  37,  99, 235],
  [0.34,  14, 185, 224],
  [0.52,  34, 211, 118],
  [0.70, 250, 208,  28],
  [0.85, 251, 118,  24],
  [1.00, 244,  58,  68],
];

function femRGB(tRaw) {
  const t = clamp(tRaw, 0, 1);
  for (let i = 0; i < FEM_STOPS.length - 1; i++) {
    const a = FEM_STOPS[i], b = FEM_STOPS[i + 1];
    if (t <= b[0]) {
      const f = (t - a[0]) / Math.max(1e-5, b[0] - a[0]);
      return [lerp(a[1], b[1], f), lerp(a[2], b[2], f), lerp(a[3], b[3], f)];
    }
  }
  return [244, 58, 68];
}

function extractFingerChains(handState) {
  const out = [];
  const w = handState.wristPos;
  for (const ch of handState.rig.chains) {
    const mats = handState.matrices[ch.key];
    const k0 = ch.start.clone().applyMat4(mats[0]);
    const pts = [w, k0];
    for (let j = 0; j < 3; j++) {
      pts.push(ch.parts[j].clone().applyMat4(mats[j]));
    }
    out.push({ key: ch.key, thumb: ch.thumb, pts });
  }
  return out;
}

function solveElbow(sh, wr, pole, l1 = 0.275, l2 = 0.255) {
  const dVec = wr.clone().sub(sh);
  const raw = dVec.length();
  const d = clamp(raw, Math.abs(l1 - l2) + 0.04, (l1 + l2) * 0.998);
  if (raw > 1e-5) dVec.scale(1 / raw);
  else dVec.set(0, -1, 0);
  const cosA = clamp((l1 * l1 + d * d - l2 * l2) / (2 * l1 * d), -1, 1);
  const sinA = Math.sqrt(Math.max(0, 1 - cosA * cosA));
  const pv = (pole ? pole.clone() : new Vec3(0, -0.6, -0.6)).addScaled(dVec, -(pole ? pole.dot(dVec) : 0));
  if (pv.lengthSq() < 1e-6) pv.set(0.4, -0.7, -0.5);
  pv.normalize();
  return sh.clone().addScaled(dVec, l1 * cosA).addScaled(pv, l1 * sinA);
}

/** Build a smooth closed cylinder/compliant-tube grid with rounded hemispherical end-caps for WebGL. */
function buildTubeGrid(root, tip, baseRadius, squishPt = null, squishMm = 0, isCompliant = false) {
  const axis = tip.clone().sub(root);
  const len = axis.length() || 0.001;
  const dir = axis.clone().scale(1 / len);
  const { U, V } = buildOrthonormalBasis(dir);
  const nx = 24;
  const bodySegs = 20;
  const capSegs = 4;
  const ny = bodySegs + capSegs * 2;
  const grid = Array.from({ length: ny + 1 }, () => new Array(nx + 1));
  const indentM = Math.max(0, squishMm * 0.001);

  for (let iy = 0; iy <= ny; iy++) {
    let center, ringScale, isCap;
    if (iy < capSegs) {
      isCap = true;
      const phi = (iy / capSegs) * (Math.PI * 0.5);
      ringScale = Math.max(0.03, Math.sin(phi));
      center = root.clone().addScaled(dir, -Math.cos(phi) * baseRadius * 0.92);
    } else if (iy > capSegs + bodySegs) {
      isCap = true;
      const k = ny - iy;
      const phi = (k / capSegs) * (Math.PI * 0.5);
      ringScale = Math.max(0.03, Math.sin(phi));
      center = tip.clone().addScaled(dir, Math.cos(phi) * baseRadius * 0.92);
    } else {
      isCap = false;
      const v = (iy - capSegs) / bodySegs;
      ringScale = 1.0;
      center = root.clone().lerp(tip, v);
    }

    const dAlong = squishPt ? center.distanceTo(squishPt) : 99;
    const contactEnv = squishPt ? Math.exp(-(dAlong * dAlong) / (2 * 0.058 * 0.058)) : 0;

    for (let ix = 0; ix <= nx; ix++) {
      const ang = (ix / nx) * Math.PI * 2;
      const ca = Math.cos(ang), sa = Math.sin(ang);
      const radDir = U.clone().scale(ca).addScaled(V, sa);
      let r = baseRadius * ringScale;
      let heat = 0.22;
      if (isCompliant && !isCap) {
        const pressBias = Math.max(0, radDir.y * 0.65 + radDir.z * 0.75);
        const bulgeBias = 1.0 - pressBias;
        const delta = indentM * contactEnv * (pressBias * 1.15 - bulgeBias * 0.42);
        r = Math.max(baseRadius * 0.45, r - delta);
        heat = clamp(0.20 + contactEnv * (0.28 + clamp(squishMm / 5.0, 0, 0.56) * (0.45 + 0.55 * pressBias)), 0, 1);
      }
      const p = center.clone().addScaled(radDir, r);
      let rgb;
      if (isCompliant) {
        rgb = femRGB(heat);
      } else {
        const ringHi = contactEnv * 0.68;
        rgb = [
          lerp(136, 248, ringHi),
          lerp(154, 202, ringHi),
          lerp(182, 108, ringHi),
        ];
      }
      grid[iy][ix] = { p, rgb, heat: isCompliant ? heat : 0.75 };
    }
  }
  return grid;
}

/** Build a smooth upper spherical dome cap (head-pat / crown cushion) for WebGL rendering. */
function buildDomeGrid(center, radius, contactPt = null) {
  const nPhi = 14;
  const nTheta = 24;
  const grid = Array.from({ length: nPhi + 1 }, () => new Array(nTheta + 1));
  for (let ip = 0; ip <= nPhi; ip++) {
    // Upper hemisphere + slight skirt below equator
    const v = ip / nPhi;
    const phi = lerp(0.06, Math.PI * 0.56, v);
    const sp = Math.sin(phi), cp = Math.cos(phi);
    for (let it = 0; it <= nTheta; it++) {
      const th = (it / nTheta) * Math.PI * 2;
      const p = new Vec3(
        center.x + radius * sp * Math.cos(th),
        center.y + radius * cp,
        center.z + radius * sp * Math.sin(th),
      );
      let prox = 0;
      if (contactPt) {
        const d = p.distanceTo(contactPt);
        prox = Math.exp(-(d * d) / (2 * 0.052 * 0.052));
      }
      const rgb = [
        lerp(156, 250, prox * 0.78),
        lerp(146, 210, prox * 0.72),
        lerp(222, 138, prox * 0.45),
      ];
      grid[ip][it] = { p, rgb, heat: clamp(0.18 + prox * 0.75, 0, 1) };
    }
  }
  return grid;
}

/** Compute pixel-exact pinhole camera matching both #cgGlCanvas and #aiOverlayCanvas. */
function buildCamera(cssW, cssH, chestOrigin, anchor) {
  const f = Math.min(cssW, cssH) * 1.18;
  const dist = Math.max(0.35, f / Math.max(40, anchor.pxPerM));
  const eye = new Vec3(
    chestOrigin.x - (anchor.cx - cssW * 0.5) / anchor.pxPerM,
    chestOrigin.y + (anchor.cy - cssH * 0.5) / anchor.pxPerM,
    chestOrigin.z + dist,
  );
  return {
    eye,
    right: new Vec3(1, 0, 0),
    up: new Vec3(0, 1, 0),
    fwd: new Vec3(0, 0, -1),
    f,
    dist,
  };
}

/** Transparent WebGL 3D hand + sculpted forearm + deformable target renderer over the live avatar. */
export class ContinuumGLOverlay {
  constructor(canvas, glRenderer, realisticGL, handMeshMod, buildSmoothGridFemMesh) {
    this.canvas = canvas;
    this.glr = glRenderer;
    this.real = realisticGL;
    this.skinHandMeshDQS = handMeshMod.skinHandMeshDQS;
    this.buildMuscularArmMesh = handMeshMod.buildMuscularArmMesh;
    this.buildSmoothGridFemMesh = buildSmoothGridFemMesh;
    this.available = !!glRenderer;
    this.lastTris = 0;
  }

  static async create(canvas) {
    if (!canvas) return null;
    const [glMod, meshMod] = await Promise.all([
      import("/continuum-grasp/gl-renderer.js"),
      import("/continuum-grasp/hand-mesh.js"),
    ]);
    const glr = glMod.createGLRenderer(canvas);
    if (!glr) return null;
    let real = null;
    try {
      real = createRealisticHandGL(glr.gl, glr.isWebGL2);
    } catch (err) {
      console.warn("Realistic SSS skin shader fallback to Anime Cel:", err);
    }
    return new ContinuumGLOverlay(canvas, glr, real, meshMod, glMod.buildSmoothGridFemMesh);
  }

  clear() {
    if (!this.available) return;
    const gl = this.glr.gl;
    gl.clearColor(0, 0, 0, 0);
    gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
    this.lastTris = 0;
  }

  render(out, anchor, cssW, cssH, dpr = 1, opts = {}) {
    if (!this.available || !out || !anchor || cssW < 10 || cssH < 10) return false;
    const cam = buildCamera(cssW, cssH, out.chestOrigin, anchor);
    const useReal = (opts.shader !== "anime") && !!this.real;
    const tone = opts.customTone || SKIN_TONES[opts.toneKey] || SKIN_TONES.natural;
    const lighting = opts.lighting || null;
    const featherArm = opts.featherArm !== false;

    if (useReal) {
      this.real.beginFrame(cssW, cssH, dpr, cam);

      // 1. Photorealistic translucent dome / brushed metal rail / matte-satin elastic silicone tube
      for (const tg of out.targets) {
        if (tg.type === "dome") {
          const contactPt = out.hands[0]?.contactPoint || out.hands[0]?.wrist || null;
          const grid = buildDomeGrid(tg.center, tg.radius * 0.99, contactPt);
          const mesh = this.buildSmoothGridFemMesh(grid, true);
          if (mesh) this.real.drawProp(mesh, 0.0);
        } else if (tg.type === "cylinder" || tg.type === "tube") {
          const isComp = tg.type === "tube";
          const grid = buildTubeGrid(tg.root, tg.end, tg.radius, tg.point, tg.squishMm || 0, isComp);
          const mesh = this.buildSmoothGridFemMesh(grid, true);
          if (mesh) this.real.drawProp(mesh, isComp ? 2.0 : 1.0);
        }
      }

      // 2. Opaque watertight DQS-skinned hands with glossy nails, capillary flush & SSS
      const contactPt = out.targets[0]?.point || out.hands[0]?.contactPoint || null;
      const contactOpts = contactPt ? { point: contactPt, radius: 0.068 } : null;

      for (const h of out.hands) {
        if (h.handState) {
          const handMesh = this.skinHandMeshDQS(h.handState, h.armObj);
          if (handMesh) {
            const attrs = computeHandDetailAttrs(handMesh, h.handState);
            this.real.drawSkin(handMesh, attrs, tone, contactOpts, false, lighting);
          }
        }
      }
      // 3. Sculpted muscular arms with smooth proximal shoulder alpha-feathering
      for (const h of out.hands) {
        if (h.armObj) {
          const armMesh = this.buildMuscularArmMesh(h.armObj, h.handState, {
            side: h.isPartner ? (h.handState?.side || "L") : h.side,
            radialSegs: 20,
            upperRings: 11,
            foreRings: 13,
          });
          if (armMesh) {
            const attrs = computeArmFadeAttrs(armMesh, h.armObj, featherArm);
            // Subtle warm-tinted differentiation for partner arm when holding hands
            const armTone = h.isPartner
              ? {
                  ...tone,
                  base: [Math.min(1, tone.base[0] * 0.96), Math.min(1, tone.base[1] * 0.96), Math.min(1, tone.base[2] * 0.99)],
                }
              : tone;
            this.real.drawSkin(armMesh, attrs, armTone, null, featherArm, lighting);
          }
        }
      }
      this.lastTris = this.real.getRenderedTriCount();
      return true;
    }

    // Legacy Anime Cel shader path (selectable via Shader Style)
    this.glr.beginFrame(cssW, cssH, dpr, cam);
    for (const tg of out.targets) {
      if (tg.type === "dome") {
        const contactPt = out.hands[0]?.contactPoint || out.hands[0]?.wrist || null;
        const grid = buildDomeGrid(tg.center, tg.radius * 0.99, contactPt);
        const mesh = this.buildSmoothGridFemMesh(grid, true);
        if (mesh) this.glr.drawFemMesh(mesh, { showDiag: false, wireAlpha: 0.18 });
      } else if (tg.type === "cylinder" || tg.type === "tube") {
        const isComp = tg.type === "tube";
        const grid = buildTubeGrid(tg.root, tg.end, tg.radius, tg.point, tg.squishMm || 0, isComp);
        const mesh = this.buildSmoothGridFemMesh(grid, true);
        if (mesh) this.glr.drawFemMesh(mesh, { showDiag: false, wireAlpha: isComp ? 0.24 : 0.10 });
      }
    }
    const contactPt = out.targets[0]?.point || out.hands[0]?.contactPoint || null;
    const contactOpts = contactPt ? { point: contactPt, radius: 0.065 } : null;
    for (const h of out.hands) {
      if (h.handState) {
        const handMesh = this.skinHandMeshDQS(h.handState, h.armObj);
        if (handMesh) this.glr.drawSkinMesh(handMesh, contactOpts);
      }
      if (h.armObj) {
        const armMesh = this.buildMuscularArmMesh(h.armObj, h.handState, {
          side: h.isPartner ? (h.handState?.side || "L") : h.side,
          radialSegs: 16,
          upperRings: 9,
          foreRings: 11,
        });
        if (armMesh) this.glr.drawSkinMesh(armMesh, null);
      }
    }
    this.lastTris = this.glr.getRenderedTriCount();
    return true;
  }
}

export class ContinuumController {
  constructor() {
    this.rig = createActorRig({ id: "avatar", chestPos: new Vec3(0, 1.24, 0) });
    this.partnerRig = createActorRig({
      id: "partner",
      chestPos: new Vec3(-0.56, 1.24, 0.08),
      chestQuat: new Quat().setFromAxisAngle(new Vec3(0, 1, 0), Math.PI * 0.12),
    });
    this.handRigs = {
      L: createCanonicalHandRig("L", 1.0),
      R: createCanonicalHandRig("R", 1.0),
    };
    this.partnerHand = createCanonicalHandRig("L", 1.0);
    this.fsm = createDynamicGraspFSM();
    this.rail = createCylinderTarget({
      id: "handrail_mic",
      root: new Vec3(-0.38, 1.20, 0.30),
      tip: new Vec3(0.38, 1.20, 0.30),
      radius: 0.022,
      fixed: true,
      stopPlanes: [
        createBoundaryWall({ point: new Vec3(-0.38, 1.20, 0.30), normal: new Vec3(1, 0, 0), label: "left_stop" }),
        createBoundaryWall({ point: new Vec3(0.38, 1.20, 0.30), normal: new Vec3(-1, 0, 0), label: "right_stop" }),
      ],
    });
    this.safeSlide = computeSafeSlideRange(this.rail, 0.062, 0.014);
    this.tube = createCompliantTubeSim({
      root: new Vec3(-0.28, 1.18, 0.30),
      restAxis: new Vec3(1, 0, 0),
      restLength: 0.56,
      restRadius: 0.028,
      stiffness: 1.0,
    });
    this.lastU = 0.5;
    this.lastSquishMm = 0;
    this.dome = createDomeTarget({
      id: "head_dome",
      center: new Vec3(0, 1.54, 0.02),
      radius: 0.105,
    });
    this.temporal = { L: {}, R: {}, dome: {}, bilat: {}, tube: {} };
    this.lastMetrics = null;
    this.phase = 0;
  }

  reset() {
    this.fsm.reset();
    this.temporal = { L: {}, R: {}, dome: {}, bilat: {}, tube: {} };
    this.lastMetrics = null;
    this.lastSquishMm = 0;
  }

  /**
   * Step the chosen soft-contact/grasp solver and return full 3D drawables + avatar ContactReaction.
   */
  step(dt, {
    mode = "dome",
    side = "R",
    closure = 0.85,
    slideU = 0.5,
    autoAnim = true,
    domePattern = "pat",
    bilatMode = "finger_interlock",
    barrierMode = "quadratic",
    liveTiltRad = 0,
    driveStrength = 0.85,
  } = {}) {
    const safeDt = Math.min(0.05, Math.max(1 / 120, dt || 1 / 60));
    if (autoAnim) this.phase += safeDt * 1.4;
    const t0 = performance.now();

    // Sync actor SE(3) chest frame with live avatar shoulder roll & subtle breathing
    const chestY = 1.24 + 0.008 * Math.sin(this.phase * 0.9);
    const chestPos = new Vec3(0, chestY, 0);
    const chestQuat = new Quat().setFromAxisAngle(new Vec3(0, 0, 1), clamp(liveTiltRad, -0.25, 0.25));
    setRigChestPose(this.rig, chestPos, chestQuat);

    const effU = autoAnim ? (0.5 + 0.42 * Math.sin(this.phase * 0.85)) : slideU;
    const hands = [];
    const targets = [];
    let metrics = {
      mode,
      stateLabel: "ACTIVE",
      activeSide: side,
      primaryLabel: "Clearance",
      primaryVal: "0.0 mm",
      secondaryLabel: "Enclosure",
      secondaryVal: "—",
      solveMs: 0,
    };
    const contact = {
      active: true,
      mode,
      driveStrength: clamp(driveStrength, 0, 1),
      headTiltRad: 0,
      headNodFrac: 0,
      torsoRollRad: 0,
      torsoShiftX: 0,
      torsoShiftY: 0,
      chestImpulseX: 0,
      chestImpulseY: 0,
      arms: {},
    };

    if (mode === "dome") {
      const domePose = computeDomeContactPose(this.rig, side, this.dome, {
        pattern: domePattern,
        phase: autoAnim ? this.phase * 1.8 : slideU * Math.PI * 2,
        pressure: closure,
        temporal: { dt: safeDt, state: this.temporal.dome },
      });
      const hs = initWorldHandState(this.handRigs[side], domePose.wristGoal, domePose.normal, domePose.forward);
      const dm = applyDomeContactFingers(hs, this.dome, domePose, {
        weight: clamp(closure, 0.1, 1.0),
        pressure: closure,
        temporal: { dt: safeDt, state: this.temporal.dome },
      });
      const shDome = this.rig.shoulderLocal[side].clone().applyMat4(this.rig.chestMat);
      const elDome = solveElbow(shDome, domePose.wristGoal, domePose.pole, this.rig.upperArmLen, this.rig.forearmLen);
      const armObj = { shoulder: shDome, elbow: elDome, wristReached: domePose.wristGoal, wristGoal: domePose.wristGoal };
      hands.push({
        side,
        isPartner: false,
        shoulder: shDome,
        elbow: elDome,
        wrist: domePose.wristGoal,
        pole: domePose.pole,
        contactPoint: domePose.contactPoint,
        handState: hs,
        armObj,
        fingers: extractFingerChains(hs),
      });
      targets.push({ type: "dome", center: this.dome.center.clone(), radius: this.dome.radius, point: domePose.contactPoint });

      // Gentle ergonomic head-pat reaction: avatar leans softly into the hand & breathes
      const press = clamp(domePose.squeezePressure ?? closure, 0, 1);
      const latSign = side === "R" ? -1 : 1;
      contact.headTiltRad = clamp((domePose.contactPoint.x * 0.45 + latSign * 0.04) * press, -0.14, 0.14);
      contact.headNodFrac = 0.032 * press * (0.55 + 0.45 * Math.sin(this.phase * 1.8));
      contact.torsoRollRad = contact.headTiltRad * 0.35;
      contact.torsoShiftX = domePose.contactPoint.x * 0.08 * press;
      contact.chestImpulseX = clamp(Math.sin(this.phase * 1.8) * 0.18 * press, -0.5, 0.5);
      contact.chestImpulseY = clamp(-0.22 * press * (0.5 + 0.5 * Math.sin(this.phase * 1.8)), -0.5, 0.5);
      contact.arms[side] = {
        elbow: [elDome.x - chestPos.x, elDome.y - chestPos.y],
        wrist: [domePose.wristGoal.x - chestPos.x, domePose.wristGoal.y - chestPos.y],
        handDir: [domePose.forward.x, domePose.forward.y],
        curl: clamp(0.28 + press * 0.45, 0, 0.85),
      };

      metrics = {
        ...metrics,
        stateLabel: `DOME:${domePattern.toUpperCase()}`,
        primaryLabel: "Palm Clr",
        primaryVal: `${dm.palmClearMm.toFixed(1)} mm`,
        secondaryLabel: "Max Clip",
        secondaryVal: `${dm.domeClipMm.toFixed(2)} mm`,
      };
    } else if (mode === "cylinder" || mode === "tube") {
      const isTube = mode === "tube";
      const uSafe = applySoftStopSlide(effU, this.safeSlide.uMinSafe, this.safeSlide.uMaxSafe, 0.05);
      let activeTarget = this.rail;
      let sample = this.rail.sample(uSafe);
      let squishMm = 0;
      const handVelU = (uSafe - this.lastU) / safeDt;
      this.lastU = uSafe;
      if (isTube) {
        this.tube.step(safeDt, { graspWeight: clamp(closure, 0, 1), squishGain: 1.2, handVelU, gripU: uSafe, squishGoal: closure });
        const live = this.tube.getLiveTarget(this.rail.stopPlanes);
        activeTarget = live.target;
        sample = activeTarget.sample(uSafe);
        squishMm = live.squishMm;
      }
      const fsmRes = this.fsm.step(safeDt, this.rig, sample);
      let bestGrip = null;
      for (const s of ["L", "R"]) {
        const h = fsmRes.hands[s];
        if (!h || h.blend <= 0.02) {
          this.temporal[s] = {};
          continue;
        }
        const hs = initWorldHandState(this.handRigs[s], h.wristGoal, h.normal, h.forward);
        wrapCylinderAnatomical(hs, {
          centre: sample.point,
          axis: sample.axis,
          normal: h.normal,
          forward: h.forward,
          radius: sample.radius,
          stopPlanes: this.rail.stopPlanes,
        }, {
          weight: h.blend,
          closure: clamp(h.closure * closure, 0.05, 1.0),
          barrierMode,
          temporal: { dt: safeDt, state: this.temporal[s] },
        });
        const g = analyzeCylinderGrip(hs, {
          centre: sample.point,
          axis: sample.axis,
          normal: h.normal,
          forward: h.forward,
          radius: sample.radius,
        });
        if (!bestGrip || s === fsmRes.activeSide) bestGrip = g;
        const armObj = { shoulder: h.shoulder, elbow: h.elbow, wristReached: h.wristGoal, wristGoal: h.wristGoal };
        hands.push({
          side: s,
          isPartner: false,
          shoulder: h.shoulder,
          elbow: h.elbow,
          wrist: h.wristGoal,
          pole: h.pole,
          blend: h.blend,
          contactPoint: sample.point,
          handState: hs,
          armObj,
          fingers: extractFingerChains(hs),
        });
        contact.arms[s] = {
          elbow: [h.elbow.x - chestPos.x, h.elbow.y - chestPos.y],
          wrist: [h.wristGoal.x - chestPos.x, h.wristGoal.y - chestPos.y],
          handDir: [h.forward.x, h.forward.y],
          curl: clamp(h.closure * closure, 0, 1),
        };
      }
      const dSquish = (squishMm - this.lastSquishMm) / safeDt;
      this.lastSquishMm = squishMm;
      contact.torsoShiftX = clamp((uSafe - 0.5) * 0.09, -0.06, 0.06);
      contact.torsoRollRad = clamp(-(uSafe - 0.5) * 0.08, -0.06, 0.06);
      contact.headTiltRad = contact.torsoRollRad * -0.5;
      contact.chestImpulseX = clamp(handVelU * 0.35, -0.75, 0.75);
      contact.chestImpulseY = clamp(isTube ? dSquish * 0.06 : -Math.abs(handVelU) * 0.14, -0.65, 0.65);

      targets.push({
        type: isTube ? "tube" : "cylinder",
        root: activeTarget.root.clone(),
        end: activeTarget.tip.clone(),
        point: sample.point.clone(),
        radius: sample.radius,
        squishMm,
      });
      metrics = {
        ...metrics,
        stateLabel: fsmRes.state,
        activeSide: fsmRes.activeSide || side,
        primaryLabel: isTube ? "Squish / Clip" : "Max Clip",
        primaryVal: isTube ? `${squishMm.toFixed(1)} / ${(bestGrip?.maxClipMm ?? 0).toFixed(1)} mm` : `${(bestGrip?.maxClipMm ?? 0).toFixed(2)} mm`,
        secondaryLabel: "Enclosure",
        secondaryVal: `${bestGrip?.enclosureDeg ?? 0}°`,
      };
    } else if (mode === "bilateral") {
      const swayX = autoAnim ? 0.03 * Math.sin(this.phase * 1.1) : (slideU - 0.5) * 0.08;
      const swayY = autoAnim ? 0.02 * Math.sin(this.phase * 1.7) : 0;
      const hold = solveBilateralHandHold(this.rig, this.handRigs[side], this.partnerRig, this.partnerHand, {
        mode: bilatMode,
        sideA: side,
        sideB: side === "R" ? "L" : "R",
        swayOffset: new Vec3(swayX, swayY, 0),
        temporal: { dt: safeDt, state: this.temporal.bilat },
      });
      hands.push({
        side,
        isPartner: false,
        shoulder: hold.armA.shoulder,
        elbow: hold.armA.elbow,
        wrist: hold.armA.wristReached,
        pole: hold.armA.pole,
        contactPoint: hold.midpointWorld,
        handState: hold.handStateA,
        armObj: hold.armA,
        fingers: extractFingerChains(hold.handStateA),
      });
      hands.push({
        side: "partner",
        isPartner: true,
        shoulder: hold.armB.shoulder,
        elbow: hold.armB.elbow,
        wrist: hold.armB.wristReached,
        pole: hold.armB.pole,
        contactPoint: hold.midpointWorld,
        handState: hold.handStateB,
        armObj: hold.armB,
        fingers: extractFingerChains(hold.handStateB),
      });
      targets.push({ type: "midpoint", point: hold.midpointWorld.clone() });

      contact.torsoShiftX = clamp(swayX * 0.9, -0.05, 0.05);
      contact.torsoShiftY = clamp(swayY * 0.7, -0.03, 0.03);
      contact.torsoRollRad = clamp(-swayX * 1.4, -0.06, 0.06);
      contact.headTiltRad = clamp(swayX * 0.85, -0.07, 0.07);
      contact.chestImpulseX = clamp(swayX * 9.0, -0.45, 0.45);
      contact.chestImpulseY = clamp(swayY * 12.0, -0.45, 0.45);
      // For the avatar's own hands in bilateral mode, bring BOTH real hands (L & R) softly toward midline!
      const midX = swayX * 0.65;
      const midY = -0.14 + swayY * 0.9;
      contact.arms.L = {
        elbow: [0.22 + midX * 0.35, -0.19 + swayY * 0.4],
        wrist: [midX + 0.032, midY],
        handDir: [-0.45, 0.85],
        curl: bilatMode === "finger_interlock" ? 0.68 : 0.42,
      };
      contact.arms.R = {
        elbow: [-0.22 + midX * 0.35, -0.19 + swayY * 0.4],
        wrist: [midX - 0.032, midY],
        handDir: [0.45, 0.85],
        curl: bilatMode === "finger_interlock" ? 0.68 : 0.42,
      };

      metrics = {
        ...metrics,
        stateLabel: bilatMode === "finger_interlock" ? "INTERLOCK" : "PALM_HOLD",
        primaryLabel: "Palm Gap",
        primaryVal: `${hold.metrics.palmGapMm.toFixed(1)} mm`,
        secondaryLabel: "Finger Clr",
        secondaryVal: `${hold.metrics.interlockClearMm.toFixed(1)} mm`,
      };
    }

    metrics.solveMs = +(performance.now() - t0).toFixed(2);
    this.lastMetrics = metrics;
    return { chestOrigin: chestPos, hands, targets, metrics, contact };
  }

  /**
   * Project 3D world metres using the EXACT SAME pinhole camera as ContinuumGLOverlay
   * so wireframe bones & 3D solid hand meshes align pixel-for-pixel with zero parallax drift.
   */
  drawOverlay(ctx, out, anchor, cssW = ctx.canvas.width, cssH = ctx.canvas.height) {
    if (!out || !anchor) return;
    const cam = buildCamera(cssW, cssH, out.chestOrigin, anchor);
    const proj = (v) => {
      const rx = v.x - cam.eye.x;
      const ry = v.y - cam.eye.y;
      const rz = v.z - cam.eye.z;
      const cw = Math.max(0.08, -rz);
      return [cssW * 0.5 + (rx / cw) * cam.f, cssH * 0.5 - (ry / cw) * cam.f];
    };

    ctx.save();
    // 1. Target primitive markers
    for (const tg of out.targets) {
      if (tg.type === "dome") {
        const [dx, dy] = proj(tg.center);
        const rr = tg.radius * (cam.f / cam.dist);
        ctx.strokeStyle = "rgba(167, 139, 250, 0.78)";
        ctx.lineWidth = 2;
        ctx.setLineDash([4, 4]);
        ctx.beginPath();
        ctx.arc(dx, dy, rr, Math.PI * 1.05, Math.PI * 1.95);
        ctx.stroke();
        ctx.setLineDash([]);
      } else if (tg.type === "cylinder" || tg.type === "tube") {
        const [ax, ay] = proj(tg.root);
        const [bx, by] = proj(tg.end);
        const [px, py] = proj(tg.point);
        const w = Math.max(4, tg.radius * anchor.pxPerM * 1.45);
        ctx.lineCap = "round";
        ctx.strokeStyle = tg.type === "tube" ? "rgba(52, 211, 153, 0.30)" : "rgba(148, 163, 184, 0.34)";
        ctx.lineWidth = w;
        ctx.beginPath(); ctx.moveTo(ax, ay); ctx.lineTo(bx, by); ctx.stroke();
        ctx.strokeStyle = tg.type === "tube" ? "rgba(52, 211, 153, 0.85)" : "rgba(226, 232, 240, 0.85)";
        ctx.lineWidth = 1.6;
        ctx.beginPath(); ctx.moveTo(ax, ay); ctx.lineTo(bx, by); ctx.stroke();
        ctx.fillStyle = "#fbbf24";
        ctx.beginPath(); ctx.arc(px, py, 4.5, 0, Math.PI * 2); ctx.fill();
      } else if (tg.type === "midpoint") {
        const [mx, my] = proj(tg.point);
        ctx.strokeStyle = "#22c55e";
        ctx.lineWidth = 2;
        ctx.beginPath(); ctx.arc(mx, my, 8, 0, Math.PI * 2); ctx.stroke();
      }
    }

    // 2. SE(3) Clavicle-Arm IK + 21-joint articulated hands
    for (const h of out.hands) {
      const isPartner = h.side === "partner";
      const armCol = isPartner ? "rgba(167, 139, 250, 0.85)" : "rgba(34, 197, 94, 0.90)";
      const fingerCol = isPartner ? "rgba(196, 181, 253, 0.92)" : "rgba(253, 186, 116, 0.95)";
      const [sx, sy] = proj(h.shoulder);
      const [ex, ey] = proj(h.elbow);
      const [wx, wy] = proj(h.wrist);

      ctx.strokeStyle = armCol;
      ctx.lineWidth = 2.8;
      ctx.lineJoin = "round";
      ctx.beginPath(); ctx.moveTo(sx, sy); ctx.lineTo(ex, ey); ctx.lineTo(wx, wy); ctx.stroke();

      if (h.pole) {
        const polePt = h.elbow.clone().addScaled(h.pole, 0.09);
        const [plx, ply] = proj(polePt);
        ctx.strokeStyle = "rgba(56, 189, 248, 0.48)";
        ctx.lineWidth = 1.4;
        ctx.setLineDash([3, 3]);
        ctx.beginPath(); ctx.moveTo(ex, ey); ctx.lineTo(plx, ply); ctx.stroke();
        ctx.setLineDash([]);
      }

      for (const [jx, jy, r, col] of [[sx, sy, 4.5, "#38bdf8"], [ex, ey, 4.2, armCol], [wx, wy, 4.2, "#fbbf24"]]) {
        ctx.fillStyle = col;
        ctx.beginPath(); ctx.arc(jx, jy, r, 0, Math.PI * 2); ctx.fill();
      }

      for (const f of h.fingers) {
        ctx.strokeStyle = f.thumb ? "#fb7185" : fingerCol;
        ctx.lineWidth = f.thumb ? 2.1 : 1.7;
        ctx.beginPath();
        f.pts.forEach((p, idx) => {
          const [fx, fy] = proj(p);
          if (idx === 0) ctx.moveTo(fx, fy); else ctx.lineTo(fx, fy);
        });
        ctx.stroke();
        const tip = proj(f.pts[f.pts.length - 1]);
        ctx.fillStyle = f.thumb ? "#fda4af" : "#fef08a";
        ctx.beginPath(); ctx.arc(tip[0], tip[1], 2.2, 0, Math.PI * 2); ctx.fill();
      }
    }
    ctx.restore();
  }
}

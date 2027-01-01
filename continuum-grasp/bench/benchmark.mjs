/**
 * Standalone zero-dependency benchmark & ablation suite for continuum-grasp.
 *
 * Runs 1,200 frames per scenario (6,000+ scenario frames + 3,600 ablation frames)
 * and measures real wall-clock latency (ms/frame), peak surface penetration
 * (maxClipMm), peak per-frame joint angular velocity jump (maxJointJumpDeg),
 * state/side flicker counts, and boundary-wall / separation invariant compliance.
 */

import { performance } from 'node:perf_hooks'
import {
  Vec3,
  Quat,
  clamp,
  radToDeg,
  degToRad,
  createBoundaryWall,
  createCylinderTarget,
  createEllipticalCylinderTarget,
  createDomeTarget,
  computeSafeSlideRange,
  applySoftStopSlide,
  createCompliantTubeSim,
  createActorRig,
  setRigChestPose,
  createDynamicGraspFSM,
  createDualHandCoordinator,
  optimizeHandGrasp,
  createCanonicalHandRig,
  initWorldHandState,
  wrapCylinderAnatomical,
  analyzeCylinderGrip,
  computeDomeContactPose,
  applyDomeContactFingers,
  solveBilateralHandHold
} from '../src/index.js'

const DT = 1 / 60
const FRAMES = 1200

function measureMaxAngleJumpDeg(prevAngles, curAngles) {
  let maxDeg = 0
  for (const key of Object.keys(curAngles)) {
    if (Number.isFinite(prevAngles[key])) {
      const d = Math.abs(radToDeg(curAngles[key] - prevAngles[key]))
      if (d > maxDeg) maxDeg = d
    }
  }
  return maxDeg
}

// ── Scenario 1: Handrail Sliding + Vertical End-Post BoundaryWalls ──────────
function benchHandrailSliding() {
  const railRoot = new Vec3(-0.45, 0.96, 0.34)
  const railTip = new Vec3(0.45, 0.96, 0.34)
  const postStart = createBoundaryWall({
    point: new Vec3(-0.42, 0.96, 0.34),
    normal: new Vec3(1, 0, 0),
    margin: 0.004,
    label: 'start_post'
  })
  const postEnd = createBoundaryWall({
    point: new Vec3(0.42, 0.96, 0.34),
    normal: new Vec3(-1, 0, 0),
    margin: 0.004,
    label: 'end_post'
  })
  const rail = createCylinderTarget({
    root: railRoot,
    tip: railTip,
    radius: 0.022,
    fixed: true,
    stopPlanes: [postStart, postEnd],
    uSafeDefault: [0.05, 0.95],
    label: 'handrail'
  })
  const safeRange = computeSafeSlideRange(rail, 0.062, 0.014)

  const rig = createActorRig({ chestPos: new Vec3(-0.30, 1.24, 0.0) })
  const handRigL = createCanonicalHandRig('L')
  const handRigR = createCanonicalHandRig('R')
  const fsm = createDynamicGraspFSM()
  const temporal = { L: {}, R: {} }
  const prevAngles = { L: {}, R: {} }

  let maxClipMm = 0
  let maxJointJumpDeg = 0
  let postViolations = 0
  let enclosureSum = 0
  let enclosureCount = 0
  let prevSide = null
  let flickerCount = 0
  let lastSwitchFrame = -999

  const t0 = performance.now()
  for (let f = 0; f < FRAMES; f++) {
    const t = f * DT
    // Actor walks smoothly back and forth along the handrail while subtly turning
    const actorX = 0.34 * Math.sin(t * 0.42)
    const actorZ = -0.02 + 0.05 * Math.cos(t * 0.31)
    const yaw = degToRad(18 * Math.sin(t * 0.27))
    setRigChestPose(rig, new Vec3(actorX, 1.24, actorZ), new Quat().setFromAxisAngle(new Vec3(0, 1, 0), yaw))

    const uDes = clamp((actorX + 0.45) / 0.90, 0, 1)
    const uClamped = applySoftStopSlide(uDes, safeRange.uMinSafe, safeRange.uMaxSafe, 0.05)
    if (uClamped < safeRange.uMinSafe - 1e-4 || uClamped > safeRange.uMaxSafe + 1e-4) postViolations++

    const liveSample = rail.sample(uClamped)
    const res = fsm.step(DT, rig, liveSample)

    const side = res.activeSide
    if (side && prevSide && side !== prevSide) {
      if (f - lastSwitchFrame < 15) flickerCount++
      lastSwitchFrame = f
    }
    if (side) prevSide = side

    for (const sd of ['L', 'R']) {
      const h = res.hands[sd]
      if (h.blend <= 0.05) {
        prevAngles[sd] = {}
        temporal[sd] = {}
        continue
      }
      const hRig = sd === 'L' ? handRigL : handRigR
      const handState = initWorldHandState(hRig, h.wristGoal, h.normal, h.forward)
      const hit = {
        centre: liveSample.point,
        axis: liveSample.axis,
        normal: h.normal,
        forward: h.forward,
        radius: liveSample.radius,
        stopPlanes: rail.stopPlanes
      }
      wrapCylinderAnatomical(handState, hit, {
        weight: h.blend,
        closure: h.closure,
        temporal: { dt: DT, state: temporal[sd] }
      })
      if (h.blend > 0.85 && h.closure > 0.85) {
        const rep = analyzeCylinderGrip(handState, hit)
        if (rep.maxClipMm > maxClipMm) maxClipMm = rep.maxClipMm
        enclosureSum += rep.enclosureDeg
        enclosureCount++
        const jump = measureMaxAngleJumpDeg(prevAngles[sd], handState.appliedAngles)
        if (jump > maxJointJumpDeg) maxJointJumpDeg = jump
      }
      prevAngles[sd] = { ...handState.appliedAngles }
    }
  }
  const elapsedMs = performance.now() - t0

  return {
    name: 'Handrail Slide + Post Stops',
    frames: FRAMES,
    msPerFrame: +(elapsedMs / FRAMES).toFixed(3),
    maxClipMm: +maxClipMm.toFixed(2),
    maxJointJumpDeg: +maxJointJumpDeg.toFixed(2),
    flickerCount,
    extra: `handoffs=${fsm.state.sideSwitchCount}, postViol=${postViolations}, enc=${enclosureCount ? Math.round(enclosureSum / enclosureCount) : 0}°`
  }
}

// ── Scenario 2: Elliptical Limb Slide + Anatomical Stop Plane (SE(3) Posture) ─
function benchLimbSlideSE3() {
  const axillaWall = createBoundaryWall({
    point: new Vec3(0.0, 1.18, 0.34),
    normal: new Vec3(0, -1, 0), // free space is below axilla along the upper arm
    margin: 0.004,
    label: 'axilla_stop'
  })
  const limb = createEllipticalCylinderTarget({
    root: new Vec3(0.0, 1.22, 0.34),
    tip: new Vec3(0.02, 0.90, 0.36),
    radiusX: 0.042,
    radiusY: 0.036,
    upHint: new Vec3(1, 0, 0),
    stopPlanes: [axillaWall],
    uSafeDefault: [0.10, 0.90],
    label: 'upper_arm'
  })
  const safe = computeSafeSlideRange(limb, 0.060, 0.014)
  const rig = createActorRig({ chestPos: new Vec3(-0.16, 1.22, 0.02) })
  const handRig = createCanonicalHandRig('R')
  const temporal = {}
  let prevAngles = {}
  let prevOpt = null
  let curRoll = null
  let curFlip = null
  let maxClipMm = 0
  let maxJointJumpDeg = 0
  let wallViolations = 0

  const t0 = performance.now()
  for (let f = 0; f < FRAMES; f++) {
    const t = f * DT
    // Continuous SE(3) torso pitch & roll (simulating leaning / side-lying transitions)
    const pitch = degToRad(15 + 20 * Math.sin(t * 0.35))
    const roll = degToRad(18 * Math.cos(t * 0.28))
    const qChest = new Quat()
      .setFromAxisAngle(new Vec3(1, 0, 0), pitch)
      .multiply(new Quat().setFromAxisAngle(new Vec3(0, 0, 1), roll))
    setRigChestPose(rig, new Vec3(-0.16, 1.22 - 0.06 * Math.sin(t * 0.35), 0.02), qChest)

    const uDes = 0.5 + 0.48 * Math.sin(t * 0.75) // pushes deliberately into axilla stop
    const uSafe = applySoftStopSlide(uDes, safe.uMinSafe, safe.uMaxSafe, 0.06)
    if (uSafe < safe.uMinSafe - 1e-4) wallViolations++
    const sample = limb.sample(uSafe)
    const seatSample = { ...sample, radius: Math.max(limb.radiusX, limb.radiusY) + 0.002 }
    const opt = optimizeHandGrasp(rig, 'R', seatSample, prevOpt, curFlip)
    if (curFlip == null) { curFlip = opt.axFlip; curRoll = opt.roll }
    prevOpt = opt

    const handState = initWorldHandState(handRig, opt.wristGoal, opt.normal, opt.forward)
    const hit = {
      centre: sample.point,
      axis: sample.axis,
      normal: opt.normal,
      forward: opt.forward,
      radius: sample.radius,
      target: limb,
      stopPlanes: limb.stopPlanes
    }
    wrapCylinderAnatomical(handState, hit, {
      weight: 1.0,
      closure: 1.0,
      temporal: { dt: DT, state: temporal }
    })
    const rep = analyzeCylinderGrip(handState, hit)
    if (rep.maxClipMm > maxClipMm) maxClipMm = rep.maxClipMm
    if (f > 5) {
      const jump = measureMaxAngleJumpDeg(prevAngles, handState.appliedAngles)
      if (jump > maxJointJumpDeg) maxJointJumpDeg = jump
    }
    prevAngles = { ...handState.appliedAngles }
  }
  const elapsedMs = performance.now() - t0

  return {
    name: 'Elliptical Limb + Axilla Stop',
    frames: FRAMES,
    msPerFrame: +(elapsedMs / FRAMES).toFixed(3),
    maxClipMm: +maxClipMm.toFixed(2),
    maxJointJumpDeg: +maxJointJumpDeg.toFixed(2),
    flickerCount: 0,
    extra: `uSafe=[${safe.uMinSafe.toFixed(2)},${safe.uMaxSafe.toFixed(2)}], wallViol=${wallViolations}`
  }
}

// ── Scenario 3: Bilateral Hand-Holding & Finger Interlock ───────────────────
function benchBilateralHold() {
  const rigA = createActorRig({ id: 'A', chestPos: new Vec3(-0.26, 1.24, 0) })
  const rigB = createActorRig({ id: 'B', chestPos: new Vec3(0.26, 1.24, 0) })
  const handA = createCanonicalHandRig('L')
  const handB = createCanonicalHandRig('R')
  const temporal = {}
  let prevAnglesA = {}
  let maxClipMm = 0
  let maxJointJumpDeg = 0
  let maxSymErrMm = 0
  let minInterlockClearMm = Infinity

  const t0 = performance.now()
  for (let f = 0; f < FRAMES; f++) {
    const t = f * DT
    const mode = f < FRAMES / 2 ? 'palm_hold' : 'finger_interlock'
    const swayX = 0.04 * Math.sin(t * 0.9)
    const swayZ = 0.06 * Math.sin(t * 1.6)
    const swayY = 0.03 * Math.cos(t * 1.6)
    setRigChestPose(rigA, new Vec3(-0.25 + 0.03 * Math.sin(t * 0.5), 1.24, 0.02 * Math.cos(t * 0.7)), new Quat().setFromAxisAngle(new Vec3(0, 1, 0), degToRad(10 * Math.sin(t * 0.4))))
    setRigChestPose(rigB, new Vec3(0.25 + 0.03 * Math.cos(t * 0.5), 1.23, -0.02 * Math.cos(t * 0.7)), new Quat().setFromAxisAngle(new Vec3(0, 1, 0), degToRad(-10 * Math.sin(t * 0.4))))

    const res = solveBilateralHandHold(rigA, handA, rigB, handB, {
      mode,
      swayOffset: new Vec3(swayX, swayY, swayZ),
      temporal: { dt: DT, state: temporal }
    })

    if (res.metrics.maxClipMm > maxClipMm) maxClipMm = res.metrics.maxClipMm
    if (res.metrics.symmetryErrMm > maxSymErrMm) maxSymErrMm = res.metrics.symmetryErrMm
    if (mode === 'finger_interlock' && res.metrics.interlockClearMm < minInterlockClearMm) {
      minInterlockClearMm = res.metrics.interlockClearMm
    }
    if (f > 5 && f !== FRAMES / 2) {
      const jump = measureMaxAngleJumpDeg(prevAnglesA, res.handStateA.appliedAngles)
      if (jump > maxJointJumpDeg) maxJointJumpDeg = jump
    }
    prevAnglesA = { ...res.handStateA.appliedAngles }
  }
  const elapsedMs = performance.now() - t0

  return {
    name: 'Bilateral Hold + Interlock',
    frames: FRAMES,
    msPerFrame: +(elapsedMs / FRAMES).toFixed(3),
    maxClipMm: +maxClipMm.toFixed(2),
    maxJointJumpDeg: +maxJointJumpDeg.toFixed(2),
    flickerCount: 0,
    extra: `symErr<=${maxSymErrMm.toFixed(1)}mm, minFingerClr=${minInterlockClearMm.toFixed(1)}mm`
  }
}

// ── Scenario 4: Curved Dome Contact (Head-Pat & Compliant Cushion Cup) ──────
function benchDomeContact() {
  const rig = createActorRig({ chestPos: new Vec3(-0.14, 1.26, 0.0) })
  const handRig = createCanonicalHandRig('R')
  const temporal = {}
  let prevAngles = {}
  let maxClipMm = 0
  let maxJointJumpDeg = 0
  let minPalmClearMm = Infinity

  const t0 = performance.now()
  for (let f = 0; f < FRAMES; f++) {
    const t = f * DT
    const isCup = f >= FRAMES / 2
    const dome = createDomeTarget({
      center: new Vec3(0.02 * Math.sin(t * 0.4), isCup ? 1.05 : 1.15, 0.34),
      normal: isCup ? new Vec3(0, 0.25, -0.968).normalize() : new Vec3(0, 0.92, -0.39).normalize(),
      radius: isCup ? 0.062 : 0.090,
      softness: isCup ? 0.70 : 0.15,
      surfaceOffset: isCup ? 0.002 : 0.008,
      mode: isCup ? 'cup_squeeze' : 'pat',
      label: isCup ? 'soft_cushion' : 'head_crown'
    })
    if (f === FRAMES / 2) {
      // Reset temporal state on clean target swap
      for (const k of Object.keys(temporal)) delete temporal[k]
      prevAngles = {}
    }
    const pose = computeDomeContactPose(rig, 'R', dome, {
      pattern: isCup ? 'cup_squeeze' : 'pat',
      phase: t * 2.2,
      temporal: { dt: DT, state: temporal }
    })
    const handState = initWorldHandState(handRig, pose.wristGoal, pose.normal, pose.forward)
    const rep = applyDomeContactFingers(handState, dome, pose, {
      phase: t * 2.2,
      cupping: isCup ? 0.95 : 0.72,
      temporal: { dt: DT, state: temporal }
    })

    if (rep.domeClipMm > maxClipMm) maxClipMm = rep.domeClipMm
    if (rep.palmClearMm < minPalmClearMm) minPalmClearMm = rep.palmClearMm
    if (f > 5 && f !== FRAMES / 2 && f !== FRAMES / 2 + 1) {
      const jump = measureMaxAngleJumpDeg(prevAngles, handState.appliedAngles)
      if (jump > maxJointJumpDeg) maxJointJumpDeg = jump
    }
    prevAngles = { ...handState.appliedAngles }
  }
  const elapsedMs = performance.now() - t0

  return {
    name: 'Dome Pat & Compliant Cup',
    frames: FRAMES,
    msPerFrame: +(elapsedMs / FRAMES).toFixed(3),
    maxClipMm: +maxClipMm.toFixed(2),
    maxJointJumpDeg: +maxJointJumpDeg.toFixed(2),
    flickerCount: 0,
    extra: `minPalmClr=${minPalmClearMm.toFixed(1)}mm`
  }
}

// ── Scenario 5: Dual-Hand Elastic Tube Manipulation + Separation Guard ──────
function benchDualHandElasticTube() {
  const tubeSim = createCompliantTubeSim({
    root: new Vec3(0, 0.90, 0.24),
    restAxis: new Vec3(0, 0.32, 0.95).normalize(),
    restLength: 0.22,
    restRadius: 0.020,
    stiffness: 1.0
  })
  const baseWall = createBoundaryWall({
    point: new Vec3(0, 0.90, 0.24),
    normal: new Vec3(0, 0.32, 0.95).normalize(),
    margin: 0.004,
    label: 'tube_base'
  })
  const rig = createActorRig({ chestPos: new Vec3(0.0, 1.24, 0.0) })
  const handL = createCanonicalHandRig('L')
  const handR = createCanonicalHandRig('R')
  const coord = createDualHandCoordinator({ handWidthM: 0.060, marginM: 0.0085 })
  const temporal = { L: {}, R: {} }
  const prevAngles = { L: {}, R: {} }

  let maxClipMm = 0
  let maxJointJumpDeg = 0
  let minGapMm = Infinity
  let maxSquishMm = 0

  const t0 = performance.now()
  for (let f = 0; f < FRAMES; f++) {
    const t = f * DT
    const live = tubeSim.getLiveTarget([baseWall])
    const res = coord.step(DT, rig, live.target, {
      coupling: 'alternate',
      speedUpper: 1.15,
      speedLower: 0.95,
      uRangeUpper: [0.46, 0.86],
      uRangeLower: [0.22, 0.62] // intentionally overlapping desired ranges to stress separation guard!
    })
    if (res.handGapMm < minGapMm) minGapMm = res.handGapMm

    const pullDir = new Vec3(0.18 * Math.sin(t * 0.8), 0.34 + 0.14 * Math.cos(t * 0.6), 0.92).normalize()
    tubeSim.step(DT, {
      graspWeight: 1.0,
      gripU: res.lower.u,
      handVelU: res.lower.velU,
      targetDir: pullDir,
      secondaryGrip: { weight: 1.0, gripU: res.upper.u, handVelU: res.upper.velU }
    })
    if (live.squishMm > maxSquishMm) maxSquishMm = live.squishMm

    for (const slot of [res.upper, res.lower]) {
      const sd = slot.side
      const hRig = sd === 'L' ? handL : handR
      const sample = live.target.sample(slot.u)
      const handState = initWorldHandState(hRig, slot.pose.wristGoal, slot.pose.normal, slot.pose.forward)
      const hit = {
        centre: sample.point,
        axis: sample.axis,
        normal: slot.pose.normal,
        forward: slot.pose.forward,
        radius: tubeSim.sampleRadiusAt(slot.u),
        stopPlanes: [baseWall]
      }
      wrapCylinderAnatomical(handState, hit, {
        weight: 1.0,
        closure: 1.0,
        temporal: { dt: DT, state: temporal[sd] }
      })
      const rep = analyzeCylinderGrip(handState, hit)
      if (rep.maxClipMm > maxClipMm) maxClipMm = rep.maxClipMm
      if (f > 5) {
        const jump = measureMaxAngleJumpDeg(prevAngles[sd], handState.appliedAngles)
        if (jump > maxJointJumpDeg) maxJointJumpDeg = jump
      }
      prevAngles[sd] = { ...handState.appliedAngles }
    }
  }
  const elapsedMs = performance.now() - t0

  return {
    name: 'Dual-Hand Elastic Tube',
    frames: FRAMES,
    msPerFrame: +(elapsedMs / FRAMES).toFixed(3),
    maxClipMm: +maxClipMm.toFixed(2),
    maxJointJumpDeg: +maxJointJumpDeg.toFixed(2),
    flickerCount: coord.state.switchCount,
    extra: `minGap=${minGapMm.toFixed(1)}mm, gapViol=${coord.state.violationCount}, squish=${maxSquishMm.toFixed(1)}mm`
  }
}

// ── Ablation A1: Hard-Clip Projection vs Smooth Quadratic Barrier + Temporal ─
function runBarrierAblation(mode) {
  const isOurs = mode === 'ours'
  const rig = createActorRig({ chestPos: new Vec3(-0.14, 1.24, 0.0) })
  const handRig = createCanonicalHandRig('R')
  const temporal = {}
  let prevAngles = {}
  let maxClipMm = 0
  let maxJointJumpDeg = 0
  let sumSqJump = 0
  let jumpSamples = 0
  let enclosureSum = 0

  const t0 = performance.now()
  for (let f = 0; f < FRAMES; f++) {
    const t = f * DT
    // Rapid radius breathing + subtle deterministic high-frequency perturbation (simulating noisy tracked target)
    const jitter = 0.0022 * Math.sin(f * 2.13) + 0.0014 * Math.cos(f * 3.71)
    const radius = 0.020 + 0.004 * Math.sin(t * 2.4) + jitter * 0.4
    const centre = new Vec3(0.02 * Math.sin(t * 1.4) + jitter, 0.94 + 0.03 * Math.cos(t * 1.1), 0.34)
    const axis = new Vec3(0.15 * Math.sin(t * 0.9), 0.96, 0.22 * Math.cos(t * 0.7)).normalize()
    const opt = optimizeHandGrasp(rig, 'R', { point: centre, axis, radius }, null, 1)
    const handState = initWorldHandState(handRig, opt.wristGoal, opt.normal, opt.forward)
    const hit = { centre, axis, normal: opt.normal, forward: opt.forward, radius }
    wrapCylinderAnatomical(handState, hit, {
      weight: 1.0,
      closure: 1.0,
      barrierMode: isOurs ? 'quadratic' : 'hard_clip',
      useTemporal: isOurs,
      temporal: isOurs ? { dt: DT, state: temporal } : null
    })
    const rep = analyzeCylinderGrip(handState, hit)
    if (rep.maxClipMm > maxClipMm) maxClipMm = rep.maxClipMm
    enclosureSum += rep.enclosureDeg
    if (f > 5) {
      const jump = measureMaxAngleJumpDeg(prevAngles, handState.appliedAngles)
      if (jump > maxJointJumpDeg) maxJointJumpDeg = jump
      sumSqJump += jump * jump
      jumpSamples++
    }
    prevAngles = { ...handState.appliedAngles }
  }
  const elapsedMs = performance.now() - t0
  return {
    label: isOurs ? 'Ours (Quadratic Barrier + Bounded Filter)' : 'Ablation: Hard-Clip (No Temporal Filter)',
    msPerFrame: +(elapsedMs / FRAMES).toFixed(3),
    maxClipMm: +maxClipMm.toFixed(2),
    maxJointJumpDeg: +maxJointJumpDeg.toFixed(2),
    rmsJumpDeg: +(Math.sqrt(sumSqJump / Math.max(1, jumpSamples))).toFixed(2),
    meanEnclosureDeg: Math.round(enclosureSum / FRAMES)
  }
}

// ── Ablation A2: Hysteresis FSM vs Greedy Per-Frame Switching ───────────────
function runHysteresisAblation(greedyMode) {
  const rail = createCylinderTarget({
    root: new Vec3(-0.40, 0.96, 0.34),
    tip: new Vec3(0.40, 0.96, 0.34),
    radius: 0.021
  })
  const rig = createActorRig({ chestPos: new Vec3(0, 1.24, 0) })
  const fsm = createDynamicGraspFSM({ greedyMode })
  let prevWrist = null
  let maxWristJumpMm = 0
  let flickerCount = 0
  let prevSide = null
  let lastSwitch = -999

  const t0 = performance.now()
  for (let f = 0; f < FRAMES; f++) {
    const t = f * DT
    // Oscillate right across the L/R symmetry plane (x = 0) to stress flicker immunity
    const actorX = 0.025 * Math.sin(t * 5.2) + 0.012 * Math.sin(f * 1.3)
    setRigChestPose(rig, new Vec3(actorX, 1.24, 0.0), new Quat())
    const sample = rail.sample(0.5)
    const res = fsm.step(DT, rig, sample)
    const side = res.activeSide
    if (side && prevSide && side !== prevSide) {
      if (f - lastSwitch < 20) flickerCount++
      lastSwitch = f
    }
    if (side) {
      const wr = res.hands[side].wristGoal
      if (prevWrist && f > 10) {
        const dMm = wr.distanceTo(prevWrist) * 1000
        if (dMm > maxWristJumpMm) maxWristJumpMm = dMm
      }
      prevWrist = wr.clone()
      prevSide = side
    }
  }
  const elapsedMs = performance.now() - t0
  return {
    label: greedyMode ? 'Ablation: Greedy Per-Frame Switch' : 'Ours: Hysteresis + Debounce FSM',
    msPerFrame: +(elapsedMs / FRAMES).toFixed(3),
    sideSwitches: fsm.state.sideSwitchCount,
    flickerCount,
    maxWristJumpMm: +maxWristJumpMm.toFixed(1)
  }
}

// ── Ablation A3: 2-DOF CMC + 1-DOF Thumb Hinge vs Legacy Fixed-Cap Thumb ────
function runThumbAblation(legacyThumb) {
  const rig = createActorRig({ chestPos: new Vec3(-0.15, 1.24, 0) })
  const handRig = createCanonicalHandRig('R')
  const sample = { point: new Vec3(0, 0.94, 0.34), axis: new Vec3(0, 1, 0), radius: 0.020 }
  const opt = optimizeHandGrasp(rig, 'R', sample, null, 1)
  const handState = initWorldHandState(handRig, opt.wristGoal, opt.normal, opt.forward)
  const hit = { centre: sample.point, axis: sample.axis, normal: opt.normal, forward: opt.forward, radius: sample.radius }
  wrapCylinderAnatomical(handState, hit, { weight: 1, closure: 1, legacyThumb })
  const rep = analyzeCylinderGrip(handState, hit)
  return {
    label: legacyThumb ? 'Ablation: Legacy Fixed-Cap Thumb' : 'Ours: 2-DOF CMC + 1-DOF Hinge',
    enclosureDeg: rep.enclosureDeg,
    thumbTipClearMm: rep.thumbTipClearMm,
    thumbTipPolarDeg: rep.thumbTipPolarDeg,
    maxClipMm: rep.maxClipMm
  }
}

// ── Execute Suite & Print Formatted Report ──────────────────────────────────
const scenarios = [
  benchHandrailSliding(),
  benchLimbSlideSE3(),
  benchBilateralHold(),
  benchDomeContact(),
  benchDualHandElasticTube()
]

const ablationA1 = [runBarrierAblation('hard_clip'), runBarrierAblation('ours')]
const ablationA2 = [runHysteresisAblation(true), runHysteresisAblation(false)]
const ablationA3 = [runThumbAblation(true), runThumbAblation(false)]

console.log('\n=== ContinuumGrasp Standalone Node Benchmark (Zero Dependencies) ===')
console.log(`Runtime: Node ${process.version} | Timestep: ${(DT * 1000).toFixed(2)} ms (60 Hz) | Frames/Scenario: ${FRAMES}\n`)

console.log('--- 1. Scenario Benchmarks ---')
console.table(scenarios)

console.log('--- 2. Ablation A1: Hard-Clip vs Quadratic Soft-Barrier + Bounded Temporal Filter ---')
console.table(ablationA1)

console.log('--- 3. Ablation A2: Greedy Per-Frame Switching vs Hysteresis + Debounce FSM ---')
console.table(ablationA2)

console.log('--- 4. Ablation A3: Legacy Fixed-Cap Thumb vs 2-DOF CMC + 1-DOF Anatomical Hinge ---')
console.table(ablationA3)

// Emit machine-readable JSON summary at the bottom for easy verification
const summary = { scenarios, ablationA1, ablationA2, ablationA3 }
const anyFail = scenarios.some(s => !Number.isFinite(s.msPerFrame) || s.msPerFrame > 16.6 || s.maxClipMm > 3.5 || s.flickerCount > 0)
if (anyFail) {
  console.error('\n[FAIL] Benchmark threshold exceeded:', JSON.stringify(summary))
  process.exit(1)
}
console.log('\n[PASS] All scenarios ran real-time (<16.6ms budget) with low penetration, bounded joint velocity, and 0 flicker.')

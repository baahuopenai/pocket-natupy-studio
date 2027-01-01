/**
 * SE(3) Chest-Frame Ergonomic Clavicle-Arm IK, Hysteresis Transition FSM,
 * and Dual-Hand / Multi-Actor Separation Guard.
 *
 * Posture-agnostic: elbow pole, forearm comfort, cross-body penalties, and
 * palm-orientation preferences are computed in the actor's live SE(3) chest
 * frame rather than assuming an upright world +Y axis.
 */

import {
  Vec3,
  Quat,
  Mat4,
  clamp,
  lerp,
  degToRad,
  radToDeg,
  smootherstep,
  wrapAngle,
  angleDiff,
  lerpAngle,
  buildOrthonormalBasis,
  closestPointsSegments3D,
  segsIntersectXZ
} from './math.js'
import { computeSafeSlideRange } from './contact-target.js'

export const GRASP_STATES = Object.freeze({
  RELEASED: 'RELEASED',
  APPROACH: 'APPROACH',
  GRASPED: 'GRASPED',
  HANDOFF: 'HANDOFF',
  REGRASP_FLIP: 'REGRASP_FLIP'
})

export const COUPLING_MODES = Object.freeze([
  'sync',
  'alternate',
  'hold_lower',
  'hold_upper'
])

/**
 * Create a lightweight zero-asset humanoid upper-body rig descriptor.
 * Coordinates are in actor-local space (+X left, +Y up, +Z forward) at bind pose;
 * `chestMat` places the chest in arbitrary SE(3) posture (standing, seated,
 * supine, side-lying, or prone).
 */
export function createActorRig({
  id = 'actor',
  chestPos = new Vec3(0, 1.24, 0),
  chestQuat = new Quat(),
  shoulderOffsetX = 0.145,
  shoulderOffsetY = 0.04,
  upperArmLen = 0.275,
  forearmLen = 0.255,
  palmMidLen = 0.084,
  torsoCapsule = null
} = {}) {
  const chestMat = new Mat4().fromQuatPos(chestQuat, chestPos)
  const rig = {
    id,
    chestMat,
    upperArmLen,
    forearmLen,
    palmMidLen,
    shoulderLocal: {
      L: new Vec3(shoulderOffsetX, shoulderOffsetY, 0),
      R: new Vec3(-shoulderOffsetX, shoulderOffsetY, 0)
    },
    scLocal: {
      L: new Vec3(shoulderOffsetX * 0.28, shoulderOffsetY - 0.01, 0.02),
      R: new Vec3(-shoulderOffsetX * 0.28, shoulderOffsetY - 0.01, 0.02)
    },
    torsoCapsule
  }
  return rig
}

/**
 * Update a rig's SE(3) chest transform (for locomotion, bending, supine/prone rotation).
 */
export function setRigChestPose(rig, chestPos, chestQuat) {
  rig.chestMat.fromQuatPos(chestQuat, chestPos)
  return rig
}

/**
 * Extract orthonormal SE(3) chest frame { origin, right, up, forward, quat, invMat }.
 */
export function extractChestFrame(rig) {
  const m = rig.chestMat
  const e = m.e
  const origin = m.getPosition(new Vec3())
  const left = new Vec3(e[0], e[1], e[2]).normalize()
  const up = new Vec3(e[4], e[5], e[6]).normalize()
  const forward = new Vec3(e[8], e[9], e[10]).normalize()
  const quat = new Quat().setFromMat4(m)
  const invMat = m.clone().invertRigid()
  return { origin, left, right: left.clone().negate(), up, forward, quat, invMat }
}

/**
 * Adaptive palmar seating offsets placing a cylinder of radius R into the
 * distal palmar crease & thumb web so MCP knuckles sit flush at ~(R + 2mm).
 */
export function computePalmOffsets(radius, palmMidLen = 0.084) {
  const r = clamp(radius ?? 0.020, 0.010, 0.075)
  const slope = r > 0.019 ? 0.48 : 0.34
  const pLen = clamp(palmMidLen ?? 0.084, 0.060, 0.110)
  return {
    normOff: clamp(0.0076 + (r - 0.018) * slope, 0.0066, 0.022),
    fwdPad: clamp(1 - (r + 0.009) / pLen, 0.48, 0.80)
  }
}

/**
 * Active clavicle kinematics (scapulohumeral rhythm) anchored at the
 * sternoclavicular (SC) pivot in the actor's live SE(3) chest frame.
 */
export function computeClavicleKinematics(rig, side, targetWorld, activeWeight = 1.0) {
  const sign = side === 'L' ? 1 : -1
  const frame = extractChestFrame(rig)
  const scWorld = rig.scLocal[side].clone().applyMat4(rig.chestMat)
  const ghWorld = rig.shoulderLocal[side].clone().applyMat4(rig.chestMat)
  const clavVec = ghWorld.clone().sub(scWorld)

  const maxArmLen = Math.max(0.20, rig.upperArmLen + rig.forearmLen)
  const dirLocal = targetWorld.clone().sub(ghWorld)
  const dist = dirLocal.length()
  const reachFrac = clamp(dist / maxArmLen, 0, 1.15)
  const qChestInv = frame.quat.clone().invert()
  if (dist > 1e-5) dirLocal.scale(1 / dist).applyQuat(qChestInv)
  else dirLocal.set(0.15 * sign, -0.45, 0.85).normalize()

  const w = clamp(activeWeight, 0, 1)
  const armUp = clamp(dirLocal.y + 0.55, 0, 1.55)
  const highBoost = clamp(dirLocal.y, 0, 1) * (0.5 + 0.5 * reachFrac)
  const lowDip = clamp((-0.45 - dirLocal.y) * 0.22, 0, 0.16)
  const elevDeg = clamp(armUp * 7.5 + highBoost * 10.5 - lowDip * 57.3, -9.5, 22.0) * w

  const fwd = clamp(dirLocal.z, -0.5, 1.0)
  const cross = clamp(-dirLocal.x * sign, -0.4, 0.8)
  const protDeg = clamp((fwd * 17.0 + cross * 12.0) * (0.45 + 0.55 * reachFrac), -8.0, 29.0) * w

  const qElev = new Quat().setFromAxisAngle(new Vec3(0, 0, 1), degToRad(elevDeg) * sign)
  const qProt = new Quat().setFromAxisAngle(new Vec3(0, 1, 0), -degToRad(protDeg) * sign)
  const qClavLocal = new Quat().multiplyQuats(qProt, qElev).normalize()
  const qDelta = frame.quat.clone().multiply(qClavLocal).multiply(qChestInv).normalize()

  const shLive = scWorld.clone().add(clavVec.clone().applyQuat(qDelta))
  const qCollar = frame.quat.clone().multiply(qClavLocal).normalize()

  return {
    shLive,
    shDelta: shLive.clone().sub(ghWorld),
    scWorld,
    qCollar,
    elevDeg,
    protDeg
  }
}

/**
 * Posture-agnostic elbow pole computed inside the actor's live SE(3) chest frame
 * and rotated back to world space so lying/prone actors never invert elbows.
 */
export function computeChestLocalizedElbowPole(frame, sign, palmFwdWorld) {
  const qInv = frame.quat.clone().invert()
  const pf = palmFwdWorld.clone().applyQuat(qInv)
  const px = 0.56 * sign - pf.x * 0.32
  const py = -0.46 - pf.y * 0.32
  const pz = -0.32 - pf.z * 0.28
  const poleLocal = new Vec3(
    sign > 0 ? clamp(px, 0.34, 0.92) : clamp(px, -0.92, -0.34),
    clamp(py, -0.82, -0.14),
    clamp(pz, -0.75, 0.12)
  ).normalize()
  return poleLocal.applyQuat(frame.quat).normalize()
}

/**
 * 2-pass oblique handshake arm IK solver with true 3D torso capsule clearance.
 */
export function solveObliqueArmIK(
  rig,
  side,
  centre,
  radius,
  effAxis,
  normal,
  opts = {}
) {
  const sign = side === 'L' ? 1 : -1
  const radialPad = opts.radialPad ?? 0
  const axialOff = opts.axialOff ?? 0
  const axialAxis = opts.axialAxis || effAxis
  const torsoObstacle = opts.torsoObstacle || null
  const frame = opts.chestFrame || extractChestFrame(rig)
  const sh = opts.shLive || computeClavicleKinematics(rig, side, centre, 1.0).shLive

  const l1 = rig.upperArmLen
  const l2 = rig.forearmLen
  const maxReach = (l1 + l2) * 0.998
  const palmMidLen = rig.palmMidLen

  const perpFwd = new Vec3().crossVectors(normal, effAxis).scale(sign)
  if (perpFwd.lengthSq() < 1e-6) return null
  perpFwd.normalize()

  const { normOff, fwdPad } = computePalmOffsets(radius, palmMidLen)
  const effR = radius + normOff + radialPad
  const cPt = centre.clone()
  if (axialAxis && axialOff) cPt.addScaled(axialAxis, axialOff)

  // Pass 0: perpendicular handshake estimate to recover incoming forearm vector
  const wr0 = cPt.clone().addScaled(normal, effR).addScaled(perpFwd, -palmMidLen * fwdPad)
  const dVec0 = wr0.clone().sub(sh)
  const raw0 = dVec0.length()
  const d0 = clamp(raw0, Math.abs(l1 - l2) + 0.04, maxReach)
  if (raw0 > 1e-5) dVec0.scale(1 / raw0)
  else dVec0.copy(frame.forward)

  const cosA0 = clamp((l1 * l1 + d0 * d0 - l2 * l2) / (2 * l1 * d0), -1, 1)
  const sinA0 = Math.sqrt(Math.max(0, 1 - cosA0 * cosA0))
  const pole0 = computeChestLocalizedElbowPole(frame, sign, perpFwd)
  const pv0 = pole0.clone().addScaled(dVec0, -pole0.dot(dVec0))
  if (pv0.lengthSq() < 1e-6) pv0.copy(frame.left).scale(0.6 * sign).addScaled(frame.up, -0.8)
  pv0.normalize()
  const el0 = sh.clone().addScaled(dVec0, l1 * cosA0).addScaled(pv0, l1 * sinA0)
  const faDir0 = sh.clone().addScaled(dVec0, d0).sub(el0).normalize()

  // Pass 1: anatomically asymmetric oblique handshake tilt [-8 deg, +27.5 deg]
  const rawTilt = Math.atan2(faDir0.dot(effAxis), Math.max(0.25, faDir0.dot(perpFwd)))
  const obliqueRad = clamp(rawTilt * 0.88, -0.14, 0.48)
  const fwd = perpFwd.clone().scale(Math.cos(obliqueRad))
    .addScaled(effAxis, Math.sin(obliqueRad)).normalize()

  const obliqFwdBoost = clamp(-obliqueRad * 0.40, 0, 0.07)
  const wristGoal = cPt.clone()
    .addScaled(normal, effR)
    .addScaled(fwd, -palmMidLen * clamp(fwdPad + obliqFwdBoost, 0.48, 0.84))

  const dVec = wristGoal.clone().sub(sh)
  const rawDist = dVec.length()
  const reachRatio = rawDist / maxReach
  const d = clamp(rawDist, Math.abs(l1 - l2) + 0.04, maxReach)
  if (rawDist > 1e-5) dVec.scale(1 / rawDist)
  else dVec.copy(frame.forward)

  const cosA = clamp((l1 * l1 + d * d - l2 * l2) / (2 * l1 * d), -1, 1)
  const sinA = Math.sqrt(Math.max(0, 1 - cosA * cosA))
  const pole = computeChestLocalizedElbowPole(frame, sign, fwd)
  const pv = pole.clone().addScaled(dVec, -pole.dot(dVec))
  if (pv.lengthSq() < 1e-6) pv.copy(frame.left).scale(0.6 * sign).addScaled(frame.up, -0.8)
  pv.normalize()
  let elbow = sh.clone().addScaled(dVec, l1 * cosA).addScaled(pv, l1 * sinA)

  // True 3D segment-to-capsule torso obstacle clearance flare
  let minObstacleClear = Infinity
  if (torsoObstacle && torsoObstacle.a && torsoObstacle.b) {
    const rObs = torsoObstacle.radius ?? 0.135
    const cUp = closestPointsSegments3D(sh, elbow, torsoObstacle.a, torsoObstacle.b)
    const cFo = closestPointsSegments3D(elbow, wristGoal, torsoObstacle.a, torsoObstacle.b)
    minObstacleClear = Math.min(cUp.dist, cFo.dist) - rObs
    if (minObstacleClear < 0.045) {
      const flareW = clamp((0.045 - minObstacleClear) / 0.065, 0, 1)
      const away = elbow.clone().sub(cUp.pB)
      if (away.lengthSq() < 1e-6) away.copy(frame.left).scale(sign)
      else away.normalize()
      pole.addScaled(away, 1.55 * flareW).normalize()
      pv.copy(pole).addScaled(dVec, -pole.dot(dVec))
      if (pv.lengthSq() > 1e-6) pv.normalize()
      elbow = sh.clone().addScaled(dVec, l1 * cosA).addScaled(pv, l1 * sinA)
      const cUp2 = closestPointsSegments3D(sh, elbow, torsoObstacle.a, torsoObstacle.b)
      const cFo2 = closestPointsSegments3D(elbow, wristGoal, torsoObstacle.a, torsoObstacle.b)
      minObstacleClear = Math.min(cUp2.dist, cFo2.dist) - rObs
    }
  }

  const wristReached = sh.clone().addScaled(dVec, d)
  const faDir = wristReached.clone().sub(elbow)
  if (faDir.lengthSq() > 1e-6) faDir.normalize()
  else faDir.copy(fwd)

  return {
    shoulder: sh,
    elbow,
    wristGoal,
    wristReached,
    pole,
    forward: fwd,
    normal: normal.clone(),
    effAxis: effAxis.clone(),
    faDir,
    reachRatio,
    faDot: faDir.dot(fwd),
    normBend: Math.abs(faDir.dot(normal)),
    obliqueRad,
    minObstacleClear
  }
}

/**
 * Evaluate a single (side, axFlip, roll) grip candidate in the actor's SE(3) chest frame.
 */
function evalGripCandidate(ctx, axFlip, roll, prevOpt) {
  const { rig, side, sign, frame, shLive, centre, A, U, V, radius, torsoObstacle } = ctx
  const effAxis = A.clone().scale(axFlip)
  const c = Math.cos(roll)
  const s = Math.sin(roll)
  const normal = new Vec3(
    U.x * c + V.x * s,
    U.y * c + V.y * s,
    U.z * c + V.z * s
  ).normalize()

  const kin = solveObliqueArmIK(rig, side, centre, radius, effAxis, normal, {
    chestFrame: frame,
    shLive,
    torsoObstacle
  })
  if (!kin) return -9

  let score = 1.0

  // 0. 3D torso obstacle clearance
  if (torsoObstacle && kin.minObstacleClear < 0.025) {
    if (kin.minObstacleClear < 0) score -= 4.5 * Math.min(1, -kin.minObstacleClear / 0.08)
    else score -= 0.35 * (0.025 - kin.minObstacleClear) / 0.025
  }

  // 1. Forearm-to-hand smooth wrist alignment
  if (kin.faDot < 0.35) score -= 2.6 + (0.35 - kin.faDot) * 2.4
  else if (kin.faDot < 0.80) score -= 1.25 * (0.80 - kin.faDot)
  else score += 0.45 * (kin.faDot - 0.80)
  if (kin.normBend > 0.42) score -= 0.75 * (kin.normBend - 0.42)

  // 2. Reach envelope
  score -= 0.25 * kin.reachRatio
  if (kin.reachRatio > 0.93) {
    score -= 0.75 * (kin.reachRatio - 0.93)
    if (kin.reachRatio > 1.01) score -= 5.0 * (kin.reachRatio - 1.01)
  } else if (kin.reachRatio < 0.38) {
    score -= 0.75 * (0.38 - kin.reachRatio)
  }

  // 3. SE(3) chest-frame same-side preference & cross-body avoidance
  const targetChest = centre.clone().applyMat4(frame.invMat)
  const wrC = kin.wristGoal.clone().applyMat4(frame.invMat)
  const elC = kin.elbow.clone().applyMat4(frame.invMat)
  const foreMidC = kin.elbow.clone().add(kin.wristGoal).scale(0.5).applyMat4(frame.invMat)

  const sameSide = targetChest.x * sign
  score += clamp(sameSide * 1.45, -0.35, 0.28)
  if (sameSide < -0.02) score -= 2.4 * (-0.02 - sameSide)
  if (foreMidC.x * sign < -0.02) score -= 2.2 * (-0.02 - foreMidC.x * sign)
  if (wrC.x * sign < -0.04) score -= 2.0 * (-0.04 - wrC.x * sign)
  if (elC.x * sign < 0.04) score -= 1.6 * (0.04 - elC.x * sign)
  score += clamp(wrC.x * sign * 0.45, -0.10, 0.10)

  // 4. Natural forearm pronation/supination comfort in chest frame
  const qChest = frame.quat
  const natOut = new Vec3(0.65 * sign, 0.25, -0.35).applyQuat(qChest)
  natOut.addScaled(kin.faDir, -natOut.dot(kin.faDir))
  if (natOut.lengthSq() > 1e-6) {
    natOut.normalize()
    const twistDot = clamp(normal.dot(natOut), -1, 1)
    if (twistDot < -0.35) score -= 0.38 * (-0.35 - twistDot)
  }

  // 5. Transverse bar vs sagittal cylinder overhand/underhand ergonomics:
  //    sagittalness ~ 0 for left-right handrails/bars; ~ 1 for forward-pointing cylinders.
  const approachXZ = new Vec3(centre.x - frame.origin.x, 0, centre.z - frame.origin.z)
  if (approachXZ.lengthSq() > 1e-6) approachXZ.normalize()
  else approachXZ.set(frame.forward.x, 0, frame.forward.z).normalize()
  const axisXZ = new Vec3(A.x, 0, A.z)
  const axisHoriz = axisXZ.length()
  const sagittalness = axisHoriz > 1e-4
    ? Math.abs((axisXZ.x * approachXZ.x + axisXZ.z * approachXZ.z) / axisHoriz)
    : 1.0
  const shC = shLive.clone().applyMat4(frame.invMat)
  const palmInUp = -normal.dot(frame.up) // > 0 = palm-up (underhand); < 0 = palm-down (overhand)

  if (axisHoriz > 0.55 && sagittalness < 0.50) {
    // Transverse horizontal bar (handrail / pull-up bar):
    // Waist / chest / eye level (barY <= shoulderY + 0.15): strongly prefer natural OVERHAND (palm-down, from above)
    // High overhead bar (barY > shoulderY + 0.15): transition smoothly to underhand/supinated grip
    const barMinusShY = centre.y - shLive.y
    if (barMinusShY <= 0.15) {
      const overhandWeight = clamp((0.20 - barMinusShY) / 0.35, 0.35, 1.0)
      score += 0.52 * overhandWeight * clamp(-palmInUp, -0.6, 1.0)
    } else {
      const overheadWeight = clamp((barMinusShY - 0.15) / 0.25, 0, 1)
      score += 0.34 * overheadWeight * clamp(palmInUp, -0.5, 1.0)
    }
  } else {
    // Sagittal / vertical cylinder (elastic tube, limb): preserve supinated support when reaching down
    const above = clamp((shC.y - wrC.y - 0.08) / 0.26, 0, 1)
    if (above > 0) score += 0.26 * above * clamp(palmInUp, -0.5, 1.0)
  }

  // 6. Continuity hysteresis bias
  if (prevOpt) {
    if (prevOpt.axFlip === axFlip) score += 0.04
    score -= 0.03 * (angleDiff(roll, prevOpt.roll) / Math.PI)
  }

  return score
}

/**
 * Globally optimize continuous polar roll and axial polarity for one hand
 * via 36-step coarse sweep + 6-iteration golden-section refinement.
 */
export function optimizeHandGrasp(
  rig,
  side,
  cylinderSample,
  prevOpt = null,
  forceAxFlip = null,
  torsoObstacle = null
) {
  const sign = side === 'L' ? 1 : -1
  const frame = extractChestFrame(rig)
  const centre = cylinderSample.point || cylinderSample.centre
  const clav = computeClavicleKinematics(rig, side, centre, 1.0)
  const { A, U, V } = buildOrthonormalBasis(cylinderSample.axis)
  const radius = cylinderSample.radius ?? 0.020

  const ctx = {
    rig,
    side,
    sign,
    frame,
    shLive: clav.shLive,
    centre: centre.clone(),
    A,
    U,
    V,
    radius,
    torsoObstacle
  }

  const flips = forceAxFlip != null ? [forceAxFlip] : [1, -1]
  const steps = 36
  let bestScore = -Infinity
  let bestFlip = 1
  let bestRoll = 0

  for (let fi = 0; fi < flips.length; fi++) {
    const axFlip = flips[fi]
    for (let i = 0; i < steps; i++) {
      const roll = -Math.PI + (Math.PI * 2 * i) / steps
      const sc = evalGripCandidate(ctx, axFlip, roll, prevOpt)
      if (sc > bestScore) {
        bestScore = sc
        bestFlip = axFlip
        bestRoll = roll
      }
    }
  }

  let lo = bestRoll - Math.PI / steps
  let hi = bestRoll + Math.PI / steps
  for (let r = 0; r < 6; r++) {
    const m1 = lo + (hi - lo) * 0.381966
    const m2 = lo + (hi - lo) * 0.618034
    const s1 = evalGripCandidate(ctx, bestFlip, m1, prevOpt)
    const s2 = evalGripCandidate(ctx, bestFlip, m2, prevOpt)
    if (s1 > bestScore) { bestScore = s1; bestRoll = m1 }
    if (s2 > bestScore) { bestScore = s2; bestRoll = m2 }
    if (s1 > s2) hi = m2
    else lo = m1
  }

  const effAxis = A.clone().scale(bestFlip)
  const normal = U.clone().scale(Math.cos(bestRoll)).addScaled(V, Math.sin(bestRoll)).normalize()
  const kin = solveObliqueArmIK(rig, side, centre, radius, effAxis, normal, {
    chestFrame: frame,
    shLive: clav.shLive,
    torsoObstacle
  })

  return {
    side,
    score: bestScore,
    reachRatio: kin ? kin.reachRatio : 1.5,
    faDot: kin ? kin.faDot : 0,
    obliqueRad: kin ? kin.obliqueRad : 0,
    roll: bestRoll,
    axFlip: bestFlip,
    normal,
    forward: kin ? kin.forward : new Vec3(0, 0, 1),
    effAxis,
    wristGoal: kin ? kin.wristGoal : centre.clone(),
    elbow: kin ? kin.elbow : clav.shLive.clone(),
    shoulder: clav.shLive,
    pole: kin ? kin.pole : new Vec3(sign, -1, 0).normalize(),
    clavicle: clav
  }
}

function buildPoseFromRoll(rig, side, sample, axFlip, roll, radialPad = 0, axialOff = 0, torsoObstacle = null) {
  const frame = extractChestFrame(rig)
  const centre = sample.point || sample.centre
  const clav = computeClavicleKinematics(rig, side, centre, 1.0)
  const { A, U, V } = buildOrthonormalBasis(sample.axis)
  const effAxis = A.clone().scale(axFlip)
  const normal = U.clone().scale(Math.cos(roll)).addScaled(V, Math.sin(roll)).normalize()
  const kin = solveObliqueArmIK(rig, side, centre, sample.radius ?? 0.020, effAxis, normal, {
    chestFrame: frame,
    shLive: clav.shLive,
    radialPad,
    axialOff,
    axialAxis: A,
    torsoObstacle
  })
  return {
    side,
    axFlip,
    roll,
    normal,
    forward: kin.forward,
    effAxis,
    wristGoal: kin.wristGoal,
    elbow: kin.elbow,
    shoulder: clav.shLive,
    pole: kin.pole,
    reachRatio: kin.reachRatio,
    faDot: kin.faDot,
    obliqueRad: kin.obliqueRad
  }
}

/**
 * Hysteresis-driven persistent grasp FSM supporting:
 *   RELEASED <-> APPROACH <-> GRASPED <-> HANDOFF (L <-> R) / REGRASP_FLIP.
 * Also supports `greedyMode: true` for ablation benchmarking (zero hysteresis/debounce).
 */
export function createDynamicGraspFSM(config = {}) {
  const greedyMode = Boolean(config.greedyMode)
  const fsm = {
    state: GRASP_STATES.RELEASED,
    activeSide: null,
    incomingSide: null,
    phase: 0,
    handoffTimer: 0,
    flipTimer: 0,
    releaseTimer: 0,
    reengageCooldown: 0,
    curRoll: { L: 0, R: 0 },
    curFlip: { L: 1, R: 1 },
    blend: { L: 0, R: 0 },
    closure: { L: 0, R: 0 },
    flipGoal: { startFlip: 1, startRoll: 0, axFlip: 1, roll: 0 },
    lastOpt: { L: null, R: null },
    graspWeight: 0,
    transitionCount: 0,
    sideSwitchCount: 0,
    flipCount: 0
  }

  function reset() {
    fsm.state = GRASP_STATES.RELEASED
    fsm.activeSide = null
    fsm.incomingSide = null
    fsm.phase = 0
    fsm.handoffTimer = 0
    fsm.flipTimer = 0
    fsm.releaseTimer = 0
    fsm.reengageCooldown = 0
    fsm.blend.L = 0
    fsm.blend.R = 0
    fsm.closure.L = 0
    fsm.closure.R = 0
    fsm.lastOpt.L = null
    fsm.lastOpt.R = null
    fsm.graspWeight = 0
    fsm.transitionCount = 0
    fsm.sideSwitchCount = 0
    fsm.flipCount = 0
  }

  function step(dtRaw, rig, liveSample, opts = {}) {
    const dt = clamp(Number.isFinite(dtRaw) ? dtRaw : 0.016, 0.004, 0.033)
    const allowSwitch = opts.allowSwitch !== false
    const staticSample = opts.staticSample || liveSample
    const torsoObstacle = opts.torsoObstacle || null

    if (fsm.reengageCooldown > 0) fsm.reengageCooldown = Math.max(0, fsm.reengageCooldown - dt)

    const optL = optimizeHandGrasp(rig, 'L', liveSample, greedyMode ? null : fsm.lastOpt.L, null, torsoObstacle)
    const optR = optimizeHandGrasp(rig, 'R', liveSample, greedyMode ? null : fsm.lastOpt.R, null, torsoObstacle)
    const bySide = { L: optL, R: optR }
    const best = optR.score >= optL.score ? optR : optL

    const stL = staticSample === liveSample ? optL : optimizeHandGrasp(rig, 'L', staticSample, greedyMode ? null : fsm.lastOpt.L, null, torsoObstacle)
    const stR = staticSample === liveSample ? optR : optimizeHandGrasp(rig, 'R', staticSample, greedyMode ? null : fsm.lastOpt.R, null, torsoObstacle)
    const stBySide = { L: stL, R: stR }
    const stBest = stR.score >= stL.score ? stR : stL

    // Greedy ablation mode: pick best side & polarity immediately with zero hysteresis/debounce
    if (greedyMode) {
      const prevSide = fsm.activeSide
      const prevFlip = prevSide ? fsm.curFlip[prevSide] : null
      if (best.score > 0.20 && stBest.reachRatio < 1.02) {
        if (prevSide && prevSide !== best.side) {
          fsm.sideSwitchCount++
          fsm.transitionCount++
        } else if (prevSide && prevFlip !== best.axFlip) {
          fsm.flipCount++
          fsm.transitionCount++
        }
        fsm.state = GRASP_STATES.GRASPED
        fsm.activeSide = best.side
        fsm.curRoll[best.side] = best.roll
        fsm.curFlip[best.side] = best.axFlip
        fsm.blend[best.side] = 1
        fsm.closure[best.side] = 1
        const oth = best.side === 'R' ? 'L' : 'R'
        fsm.blend[oth] = 0
        fsm.closure[oth] = 0
        fsm.graspWeight = 1
      } else {
        if (fsm.state !== GRASP_STATES.RELEASED) fsm.transitionCount++
        fsm.state = GRASP_STATES.RELEASED
        fsm.activeSide = null
        fsm.blend.L = fsm.blend.R = 0
        fsm.closure.L = fsm.closure.R = 0
        fsm.graspWeight = 0
      }
      const hands = {
        L: { ...buildPoseFromRoll(rig, 'L', liveSample, fsm.curFlip.L, fsm.curRoll.L, 0, 0, torsoObstacle), blend: fsm.blend.L, closure: fsm.closure.L, opt: optL },
        R: { ...buildPoseFromRoll(rig, 'R', liveSample, fsm.curFlip.R, fsm.curRoll.R, 0, 0, torsoObstacle), blend: fsm.blend.R, closure: fsm.closure.R, opt: optR }
      }
      return { state: fsm.state, activeSide: fsm.activeSide, graspWeight: fsm.graspWeight, hands, phase: 1 }
    }

    const prevState = fsm.state

    if (fsm.state === GRASP_STATES.RELEASED) {
      fsm.releaseTimer = 0
      if (fsm.reengageCooldown <= 0 && best.score > 0.22 && stBest.reachRatio < 1.005) {
        fsm.state = GRASP_STATES.APPROACH
        fsm.activeSide = best.side
        fsm.incomingSide = null
        fsm.phase = 0
        fsm.curRoll[best.side] = best.roll
        fsm.curFlip[best.side] = best.axFlip
      }
    } else if (fsm.state === GRASP_STATES.APPROACH) {
      const act = bySide[fsm.activeSide]
      const stAct = stBySide[fsm.activeSide]
      if (stAct.reachRatio > 1.045 || act.score < 0.04) {
        fsm.state = GRASP_STATES.RELEASED
        fsm.activeSide = null
        fsm.phase = 0
        fsm.reengageCooldown = 0.50
      } else {
        fsm.phase = Math.min(1, fsm.phase + dt / 0.56)
        fsm.curRoll[fsm.activeSide] = lerpAngle(fsm.curRoll[fsm.activeSide], act.roll, clamp(dt * 5.0, 0, 1))
        fsm.curFlip[fsm.activeSide] = act.axFlip
        if (fsm.phase >= 1) {
          fsm.state = GRASP_STATES.GRASPED
          fsm.phase = 1
        }
      }
    } else if (fsm.state === GRASP_STATES.GRASPED) {
      const actSide = fsm.activeSide
      const othSide = actSide === 'R' ? 'L' : 'R'
      const act = bySide[actSide]
      const oth = bySide[othSide]
      const stAct = stBySide[actSide]
      const stOth = stBySide[othSide]

      if (stAct.reachRatio > 1.045 || act.reachRatio > 1.07 || act.score < 0.04) {
        fsm.releaseTimer += dt
        if (fsm.releaseTimer > 0.22) {
          if (allowSwitch && oth.score > 0.35 && stOth.reachRatio < 0.97) {
            fsm.state = GRASP_STATES.HANDOFF
            fsm.incomingSide = othSide
            fsm.phase = 0
            fsm.curRoll[othSide] = oth.roll
            fsm.curFlip[othSide] = oth.axFlip
            fsm.sideSwitchCount++
          } else {
            fsm.state = GRASP_STATES.RELEASED
            fsm.activeSide = null
            fsm.phase = 0
            fsm.reengageCooldown = 0.50
          }
          fsm.releaseTimer = 0
          fsm.handoffTimer = 0
          fsm.flipTimer = 0
        }
      } else {
        fsm.releaseTimer = 0
        if (allowSwitch && oth.score > act.score + 0.13 && oth.score > 0.35 && oth.reachRatio < 0.97) {
          fsm.handoffTimer += dt
          if (fsm.handoffTimer > 0.22) {
            fsm.state = GRASP_STATES.HANDOFF
            fsm.incomingSide = othSide
            fsm.phase = 0
            fsm.curRoll[othSide] = oth.roll
            fsm.curFlip[othSide] = oth.axFlip
            fsm.handoffTimer = 0
            fsm.flipTimer = 0
            fsm.sideSwitchCount++
          }
        } else {
          fsm.handoffTimer = Math.max(0, fsm.handoffTimer - dt * 2)
        }

        if (fsm.state === GRASP_STATES.GRASPED) {
          const stayOpt = optimizeHandGrasp(rig, actSide, liveSample, fsm.lastOpt[actSide], fsm.curFlip[actSide], torsoObstacle)
          const needsFlip = (act.axFlip !== fsm.curFlip[actSide] && act.score > stayOpt.score + 0.14) ||
            angleDiff(act.roll, fsm.curRoll[actSide]) > 1.92
          if (needsFlip && act.score > 0.36) {
            fsm.flipTimer += dt
            if (fsm.flipTimer > 0.24) {
              fsm.state = GRASP_STATES.REGRASP_FLIP
              fsm.phase = 0
              fsm.flipGoal = {
                startFlip: fsm.curFlip[actSide],
                startRoll: fsm.curRoll[actSide],
                axFlip: act.axFlip,
                roll: act.roll
              }
              fsm.flipTimer = 0
              fsm.flipCount++
            }
          } else {
            fsm.flipTimer = Math.max(0, fsm.flipTimer - dt * 2)
            fsm.curRoll[actSide] = lerpAngle(fsm.curRoll[actSide], stayOpt.roll, clamp(dt * 4.5, 0, 1))
          }
        }
      }
    } else if (fsm.state === GRASP_STATES.HANDOFF) {
      const inSide = fsm.incomingSide
      const stIn = stBySide[inSide]
      if (stIn.reachRatio > 1.12) {
        fsm.state = GRASP_STATES.RELEASED
        fsm.activeSide = null
        fsm.incomingSide = null
        fsm.phase = 0
        fsm.reengageCooldown = 0.50
      } else {
        fsm.phase = Math.min(1, fsm.phase + dt / 1.15)
        fsm.curRoll[inSide] = lerpAngle(fsm.curRoll[inSide], bySide[inSide].roll, clamp(dt * 5.5, 0, 1))
        fsm.curFlip[inSide] = bySide[inSide].axFlip
        if (fsm.phase >= 1) {
          fsm.activeSide = inSide
          fsm.incomingSide = null
          fsm.state = GRASP_STATES.GRASPED
          fsm.phase = 1
        }
      }
    } else if (fsm.state === GRASP_STATES.REGRASP_FLIP) {
      fsm.phase = Math.min(1, fsm.phase + dt / 1.05)
      const actSide = fsm.activeSide
      if (fsm.phase >= 0.32 && fsm.phase < 0.70) {
        const t = smootherstep(fsm.phase, 0.32, 0.70)
        fsm.curRoll[actSide] = lerpAngle(fsm.flipGoal.startRoll, fsm.flipGoal.roll, t)
        if (t >= 0.5) fsm.curFlip[actSide] = fsm.flipGoal.axFlip
      } else if (fsm.phase >= 0.70) {
        fsm.curFlip[actSide] = fsm.flipGoal.axFlip
        fsm.curRoll[actSide] = lerpAngle(fsm.curRoll[actSide], bySide[actSide].roll, clamp(dt * 5.5, 0, 1))
      }
      if (fsm.phase >= 1) {
        fsm.state = GRASP_STATES.GRASPED
        fsm.phase = 1
      }
    }

    if (fsm.state !== prevState) fsm.transitionCount++
    fsm.lastOpt.L = optL
    fsm.lastOpt.R = optR

    const radialPad = { L: 0, R: 0 }
    const axialOff = { L: 0, R: 0 }
    let graspWeight = 0

    if (fsm.state === GRASP_STATES.RELEASED) {
      for (const sd of ['L', 'R']) {
        fsm.blend[sd] = Math.max(0, fsm.blend[sd] - dt * 2.2)
        fsm.closure[sd] = Math.max(0, fsm.closure[sd] - dt * 3.8)
        radialPad[sd] = 0.045
      }
    } else if (fsm.state === GRASP_STATES.APPROACH) {
      const s = fsm.activeSide
      const o = s === 'R' ? 'L' : 'R'
      const p = fsm.phase
      fsm.blend[s] = Math.max(fsm.blend[s], smootherstep(p, 0, 0.82))
      fsm.closure[s] = smootherstep(p, 0.45, 1.0)
      radialPad[s] = 0.040 * (1 - smootherstep(p, 0, 0.86))
      fsm.blend[o] = Math.max(0, fsm.blend[o] - dt * 2.4)
      fsm.closure[o] = Math.max(0, fsm.closure[o] - dt * 3.6)
      graspWeight = smootherstep(p, 0.58, 1.0)
    } else if (fsm.state === GRASP_STATES.GRASPED) {
      const s = fsm.activeSide
      const o = s === 'R' ? 'L' : 'R'
      fsm.blend[s] = Math.min(1, fsm.blend[s] + dt * 3.5)
      fsm.closure[s] = Math.min(1, fsm.closure[s] + dt * 4.0)
      fsm.blend[o] = Math.max(0, fsm.blend[o] - dt * 2.4)
      fsm.closure[o] = Math.max(0, fsm.closure[o] - dt * 3.6)
      graspWeight = 1
    } else if (fsm.state === GRASP_STATES.HANDOFF) {
      const outS = fsm.activeSide
      const inS = fsm.incomingSide
      const p = fsm.phase
      const inApproach = smootherstep(p, 0.0, 0.52)
      const inCenter = smootherstep(p, 0.58, 0.96)
      fsm.blend[inS] = inApproach
      fsm.closure[inS] = smootherstep(p, 0.34, 0.62)
      radialPad[inS] = 0.042 * (1 - inApproach)
      axialOff[inS] = 0.024 * (1 - inCenter)

      const outRetract = smootherstep(p, 0.52, 0.88)
      fsm.blend[outS] = 1 - smootherstep(p, 0.58, 1.0)
      fsm.closure[outS] = 1 - smootherstep(p, 0.50, 0.72)
      radialPad[outS] = 0.046 * outRetract
      axialOff[outS] = -0.014 * outRetract
      graspWeight = 0.94
    } else if (fsm.state === GRASP_STATES.REGRASP_FLIP) {
      const s = fsm.activeSide
      const o = s === 'R' ? 'L' : 'R'
      const p = fsm.phase
      fsm.blend[s] = 1
      fsm.blend[o] = Math.max(0, fsm.blend[o] - dt * 2.4)
      fsm.closure[o] = Math.max(0, fsm.closure[o] - dt * 3.6)
      if (p < 0.32) {
        const t = smootherstep(p, 0, 0.32)
        fsm.closure[s] = 1 - t
        radialPad[s] = 0.048 * t
        graspWeight = 1 - t
      } else if (p < 0.70) {
        fsm.closure[s] = 0.05
        radialPad[s] = 0.048
        graspWeight = 0
      } else {
        const t = smootherstep(p, 0.70, 1.0)
        fsm.closure[s] = t
        radialPad[s] = 0.048 * (1 - t)
        graspWeight = t
      }
    }

    fsm.graspWeight = graspWeight

    const hands = {}
    for (const sd of ['L', 'R']) {
      const pose = buildPoseFromRoll(rig, sd, liveSample, fsm.curFlip[sd], fsm.curRoll[sd], radialPad[sd], axialOff[sd], torsoObstacle)
      hands[sd] = {
        ...pose,
        blend: fsm.blend[sd],
        closure: fsm.closure[sd],
        opt: bySide[sd]
      }
    }

    return {
      state: fsm.state,
      activeSide: fsm.activeSide,
      incomingSide: fsm.incomingSide,
      graspWeight,
      phase: fsm.phase,
      hands,
      transitionCount: fsm.transitionCount,
      sideSwitchCount: fsm.sideSwitchCount,
      flipCount: fsm.flipCount
    }
  }

  return { state: fsm, step, reset }
}

/**
 * Compute minimum non-colliding axial hand-center separation (uUpper - uLower)
 * in normalized target parameter u in [0, 1].
 */
export function computeMinHandGapU(targetLengthM, handWidthM = 0.060, marginM = 0.0085) {
  const L = Math.max(0.08, targetLengthM)
  return clamp((handWidthM + marginM) / L, 0.14, 0.56)
}

/**
 * Dual-hand / multi-actor axial coordinator with non-crossing ergonomic L/R
 * assignment and a hard non-colliding separation guard (quadratic deceleration
 * cushion + non-negotiable invariant uUpper - uLower >= minGapU).
 */
export function createDualHandCoordinator({
  handWidthM = 0.060,
  marginM = 0.0085
} = {}) {
  const state = {
    assignment: null, // 'RL' (upper=R, lower=L) | 'LR' (upper=L, lower=R)
    assignSwitchTimer: 0,
    upper: { u: 0.72, velU: 0, phase: 0, roll: 0, flip: 1, opt: null },
    lower: { u: 0.28, velU: 0, phase: Math.PI, roll: 0, flip: 1, opt: null },
    violationCount: 0,
    switchCount: 0
  }

  function step(dtRaw, rigUpper, target, opts = {}) {
    const dt = clamp(Number.isFinite(dtRaw) ? dtRaw : 0.016, 0.004, 0.033)
    const rigLower = opts.rigLower || rigUpper
    const isSingleActor = rigLower === rigUpper
    const coupling = COUPLING_MODES.includes(opts.coupling) ? opts.coupling : 'alternate'
    const speedU = clamp(opts.speedUpper ?? 1.0, 0.1, 3.0)
    const speedL = clamp(opts.speedLower ?? 1.0, 0.1, 3.0)
    const friction = clamp(opts.friction ?? 0.8, 0, 2.0)

    const safe = computeSafeSlideRange(target, handWidthM, 0.012)
    const uMinBody = safe.uMinSafe
    const uCapUpper = safe.uMaxSafe
    const rawMinGap = computeMinHandGapU(target.length, handWidthM, marginM)
    const minGapU = Math.min(rawMinGap, Math.max(0.14, (uCapUpper - uMinBody) - 0.04))

    const uRangeU = opts.uRangeUpper || [Math.min(uCapUpper, uMinBody + minGapU + 0.04), uCapUpper]
    const uRangeL = opts.uRangeLower || [uMinBody, Math.max(uMinBody, uCapUpper - minGapU - 0.04)]
    const refU = 0.5 * (uRangeU[0] + uRangeU[1])
    const refL = 0.5 * (uRangeL[0] + uRangeL[1])

    // 1. Ergonomic non-crossing assignment
    let sideU = 'R'
    let sideL = 'L'
    if (isSingleActor) {
      const sU = target.sample(refU)
      const sL = target.sample(refL)
      const upR = optimizeHandGrasp(rigUpper, 'R', sU)
      const upL = optimizeHandGrasp(rigUpper, 'L', sU)
      const loR = optimizeHandGrasp(rigUpper, 'R', sL)
      const loL = optimizeHandGrasp(rigUpper, 'L', sL)
      const rlCross = segsIntersectXZ(upR.shoulder.x, upR.shoulder.z, upR.wristGoal.x, upR.wristGoal.z, loL.shoulder.x, loL.shoulder.z, loL.wristGoal.x, loL.wristGoal.z)
      const lrCross = segsIntersectXZ(upL.shoulder.x, upL.shoulder.z, upL.wristGoal.x, upL.wristGoal.z, loR.shoulder.x, loR.shoulder.z, loR.wristGoal.x, loR.wristGoal.z)
      const scoreRL = upR.score + loL.score - (rlCross ? 0.45 : 0) + 0.04
      const scoreLR = upL.score + loR.score - (lrCross ? 0.45 : 0)
      const want = scoreRL >= scoreLR ? 'RL' : 'LR'
      if (!state.assignment) {
        state.assignment = want
      } else if (want !== state.assignment && Math.abs(scoreRL - scoreLR) > 0.14) {
        state.assignSwitchTimer += dt
        if (state.assignSwitchTimer > 0.32) {
          state.assignment = want
          state.assignSwitchTimer = 0
          state.switchCount++
        }
      } else {
        state.assignSwitchTimer = Math.max(0, state.assignSwitchTimer - dt * 2)
      }
      sideU = state.assignment === 'RL' ? 'R' : 'L'
      sideL = state.assignment === 'RL' ? 'L' : 'R'
    } else {
      const upR = optimizeHandGrasp(rigUpper, 'R', target.sample(refU))
      const upL = optimizeHandGrasp(rigUpper, 'L', target.sample(refU))
      const loR = optimizeHandGrasp(rigLower, 'R', target.sample(refL))
      const loL = optimizeHandGrasp(rigLower, 'L', target.sample(refL))
      sideU = upR.score >= upL.score ? 'R' : 'L'
      sideL = loR.score >= loL.score ? 'R' : 'L'
    }

    // 2. Advance slot phases & desired stations
    const holdU = coupling === 'hold_upper'
    const holdL = coupling === 'hold_lower'
    if (!holdU) state.upper.phase += speedU * 3.4 * dt
    if (!holdL) state.lower.phase += speedL * 3.4 * dt

    const desU = holdU
      ? refU
      : lerp(uRangeU[0], uRangeU[1], 0.5 + 0.5 * Math.sin(state.upper.phase))
    const desL = holdL
      ? refL
      : lerp(uRangeL[0], uRangeL[1], 0.5 + 0.5 * Math.sin(state.lower.phase))

    const prevU = state.upper.u
    const prevL = state.lower.u
    const trackRate = lerp(20, 11, clamp(friction * 0.5, 0, 1))
    let nextU = clamp(prevU + (desU - prevU) * clamp(dt * trackRate, 0, 1), uMinBody, uCapUpper)
    let nextL = clamp(prevL + (desL - prevL) * clamp(dt * trackRate, 0, 1), uMinBody, uCapUpper)

    // 3. Hard non-colliding separation guard (soft quadratic cushion + invariant clamp)
    const cushion = 0.025
    const rawGap = nextU - nextL
    if (rawGap < minGapU + cushion) {
      const wPushU = holdL && !holdU ? 0.85 : holdU && !holdL ? 0.15 : 0.5
      if (rawGap > minGapU) {
        const pen = (minGapU + cushion - rawGap) / cushion
        const softPush = 0.35 * cushion * pen * pen
        nextU = Math.min(uCapUpper, nextU + softPush * wPushU)
        nextL = Math.max(uMinBody, nextL - softPush * (1 - wPushU))
      }
      const hardDeficit = minGapU - (nextU - nextL)
      if (hardDeficit > 0) {
        nextU += hardDeficit * wPushU
        nextL -= hardDeficit * (1 - wPushU)
        if (nextU > uCapUpper) {
          const over = nextU - uCapUpper
          nextU = uCapUpper
          nextL = Math.max(uMinBody, nextL - over)
        }
        if (nextL < uMinBody) {
          const under = uMinBody - nextL
          nextL = uMinBody
          nextU = Math.min(uCapUpper, nextU + under)
        }
        if (nextU - nextL < minGapU) {
          nextL = Math.max(uMinBody, nextU - minGapU)
          if (nextU - nextL < minGapU) nextU = Math.min(uCapUpper, nextL + minGapU)
        }
      }
    }

    if (nextU - nextL < minGapU - 1e-4) state.violationCount++

    state.upper.u = nextU
    state.lower.u = nextL
    state.upper.velU = (nextU - prevU) / dt
    state.lower.velU = (nextL - prevL) / dt

    const trackSlotPose = (slot, rig, side, sample) => {
      if (!slot.opt) {
        const initOpt = optimizeHandGrasp(rig, side, sample, null, null)
        slot.flip = initOpt.axFlip
        slot.roll = initOpt.roll
        slot.opt = initOpt
      } else {
        const stayOpt = optimizeHandGrasp(rig, side, sample, slot.opt, slot.flip)
        slot.roll = lerpAngle(slot.roll, stayOpt.roll, clamp(dt * 5.0, 0, 1))
        slot.opt = stayOpt
      }
      return buildPoseFromRoll(rig, side, sample, slot.flip, slot.roll, 0, 0, null)
    }

    const poseU = trackSlotPose(state.upper, rigUpper, sideU, target.sample(nextU))
    const poseL = trackSlotPose(state.lower, rigLower, sideL, target.sample(nextL))

    const handGapU = nextU - nextL
    return {
      handGapU,
      handGapMm: +(handGapU * target.length * 1000).toFixed(2),
      minGapMm: +(minGapU * target.length * 1000).toFixed(2),
      violationCount: state.violationCount,
      switchCount: state.switchCount,
      upper: { side: sideU, u: nextU, velU: state.upper.velU, pose: poseU },
      lower: { side: sideL, u: nextL, velU: state.lower.velU, pose: poseL }
    }
  }

  return { state, step }
}

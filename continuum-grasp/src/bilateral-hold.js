/**
 * Bilateral Hand-Holding & Finger-Interlocking Coupling Solver.
 *
 * Computes a dynamic symmetric midpoint anchor H_mid between Actor A and Actor B
 * so both arms and clavicles share the reach naturally during walking, turning,
 * or swaying. Supports:
 *   - 'palm_hold': opposing palm-to-palm clasp with fingers wrapping around the
 *     partner's dorsal palm edge.
 *   - 'finger_interlock': staggered inter-digital finger clasp with alternating
 *     half-pitch lateral offset (+0.5 / -0.5 * fingerPitchM) so opposing fingers
 *     weave cleanly between knuckles with zero inter-finger collision.
 */

import {
  Vec3,
  Quat,
  Mat4,
  clamp,
  lerp,
  smoothScalar,
  smoothVec3,
  smoothUnitVec3,
  closestPointsSegments3D,
  buildOrthonormalBasis
} from './math.js'
import { computeClavicleKinematics, extractChestFrame, computeChestLocalizedElbowPole } from './grasp-fsm.js'
import { initWorldHandState } from './anatomical-hand.js'

export const BILATERAL_MODES = Object.freeze(['palm_hold', 'finger_interlock'])

/**
 * Compute dynamic reach-weighted midpoint anchor H_mid between two actors'
 * shoulders, along with opposing palm normals and shared hold axis.
 */
export function computeBilateralMidpoint(rigA, sideA, rigB, sideB, opts = {}) {
  const frameA = extractChestFrame(rigA)
  const frameB = extractChestFrame(rigB)
  const shA = rigA.shoulderLocal[sideA].clone().applyMat4(rigA.chestMat)
  const shB = rigB.shoulderLocal[sideB].clone().applyMat4(rigB.chestMat)

  const maxReachA = (rigA.upperArmLen + rigA.forearmLen) * 0.99
  const maxReachB = (rigB.upperArmLen + rigB.forearmLen) * 0.99
  const reachWeightA = maxReachA / Math.max(0.1, maxReachA + maxReachB)

  // Resting hand drop below each shoulder in world space
  const dropM = clamp(opts.hangDropM ?? 0.34, 0.12, 0.48)
  const fwdLeadM = clamp(opts.forwardLeadM ?? 0.10, -0.05, 0.25)
  const natA = shA.clone().addScaled(frameA.up, -dropM).addScaled(frameA.forward, fwdLeadM)
  const natB = shB.clone().addScaled(frameB.up, -dropM).addScaled(frameB.forward, fwdLeadM)

  const sway = opts.swayOffset || new Vec3(0, 0, 0)
  const hMid = natA.clone().lerp(natB, reachWeightA).add(sway)

  // Clamp H_mid within mutual reachable intersection sphere if actors step slightly apart
  const dA = hMid.distanceTo(shA)
  const dB = hMid.distanceTo(shB)
  const limA = maxReachA * 0.94
  const limB = maxReachB * 0.94
  if (dA > limA) {
    hMid.copy(shA).addScaled(hMid.clone().sub(shA).normalize(), limA)
  }
  const dB2 = hMid.distanceTo(shB)
  if (dB2 > limB) {
    hMid.lerp(shB.clone().addScaled(hMid.clone().sub(shB).normalize(), limB), 0.5)
  }

  // Opposing palm normal: Actor A's back-of-hand points away from Actor B
  const aToB = shB.clone().sub(shA)
  if (aToB.lengthSq() < 1e-6) aToB.set(1, 0, 0)
  aToB.normalize()
  const palmNormalA = aToB.clone().negate() // A palm faces +aToB (toward B)
  const palmNormalB = aToB.clone()          // B palm faces -aToB (toward A)

  const avgFwd = frameA.forward.clone().add(frameB.forward)
  if (avgFwd.lengthSq() < 1e-4) avgFwd.set(0, 0, 1)
  avgFwd.addScaled(aToB, -avgFwd.dot(aToB))
  if (avgFwd.lengthSq() < 1e-5) avgFwd.copy(buildOrthonormalBasis(aToB).U)
  else avgFwd.normalize()

  const holdAxis = new Vec3().crossVectors(aToB, avgFwd).normalize()
  if (holdAxis.y < 0) holdAxis.negate()

  return {
    midpointWorld: hMid,
    holdAxis,
    sharedForward: avgFwd,
    palmNormalA,
    palmNormalB,
    shoulderDistM: shA.distanceTo(shB)
  }
}

function applyTurnAround(pivot, q, mats, fromIdx) {
  const mTurn = new Mat4().fromQuatPos(q)
  const vOff = pivot.clone().applyQuat(q)
  mTurn.setPosition(pivot.x - vOff.x, pivot.y - vOff.y, pivot.z - vOff.z)
  for (let k = fromIdx; k < 3; k++) mats[k].premultiply(mTurn)
}

function solveBilateralArm(rig, side, wristGoal, normal, forward) {
  const sign = side === 'L' ? 1 : -1
  const frame = extractChestFrame(rig)
  const clav = computeClavicleKinematics(rig, side, wristGoal, 1.0)
  const sh = clav.shLive
  const l1 = rig.upperArmLen
  const l2 = rig.forearmLen
  const maxReach = (l1 + l2) * 0.998

  const dVec = wristGoal.clone().sub(sh)
  const rawDist = dVec.length()
  const reachRatio = rawDist / maxReach
  const d = clamp(rawDist, Math.abs(l1 - l2) + 0.04, maxReach)
  if (rawDist > 1e-5) dVec.scale(1 / rawDist)
  else dVec.copy(frame.forward)

  const cosA = clamp((l1 * l1 + d * d - l2 * l2) / (2 * l1 * d), -1, 1)
  const sinA = Math.sqrt(Math.max(0, 1 - cosA * cosA))
  const pole = computeChestLocalizedElbowPole(frame, sign, forward)
  const pv = pole.clone().addScaled(dVec, -pole.dot(dVec))
  if (pv.lengthSq() < 1e-6) pv.copy(frame.left).scale(0.6 * sign).addScaled(frame.up, -0.8)
  pv.normalize()
  const elbow = sh.clone().addScaled(dVec, l1 * cosA).addScaled(pv, l1 * sinA)
  const wristReached = sh.clone().addScaled(dVec, d)
  const faDir = wristReached.clone().sub(elbow).normalize()

  return {
    shoulder: sh,
    elbow,
    wristGoal: wristGoal.clone(),
    wristReached,
    pole,
    normal: normal.clone(),
    forward: forward.clone(),
    reachRatio,
    faDot: faDir.dot(forward),
    clavicle: clav
  }
}

function poseBilateralFingers(handState, interlock, interlockSign, fingerPitchM, palmThickness, temporal, sideTag) {
  const chains = handState.rig.chains
  const N = handState.normal
  const F = handState.forward
  const palmIn = N.clone().negate()
  const tDt = temporal ? temporal.dt : -1
  const tState = temporal?.state || null
  if (tState && !tState[sideTag]) tState[sideTag] = {}
  const cache = tState ? tState[sideTag] : null

  const idxK = chains[1].start.clone().applyMat4(handState.matrices.index[0])
  const pnkK = chains[4].start.clone().applyMat4(handState.matrices.pinky[0])
  const midK = chains[2].start.clone().applyMat4(handState.matrices.middle[0])
  const fwd = midK.clone().sub(handState.wristPos).normalize()
  const hinge = idxK.clone().sub(pnkK)
  hinge.addScaled(fwd, -hinge.dot(fwd)).normalize()
  if (new Vec3().crossVectors(hinge, fwd).dot(palmIn) < 0) hinge.negate()

  // Base wrap curls calibrated to palm thickness so fingers curl cleanly over the partner's dorsal palm
  const thickScale = clamp(0.022 / Math.max(0.014, palmThickness), 0.78, 1.15)
  const curlBase = interlock
    ? [0.48 * thickScale, 0.86 * thickScale, 0.62 * thickScale]
    : [0.36 * thickScale, 0.78 * thickScale, 0.68 * thickScale]

  for (let di = 1; di <= 4; di++) {
    const ch = chains[di]
    const mats = handState.matrices[ch.key]

    // In finger_interlock mode, fan MCPs cleanly so opposing fingers weave with positive lateral clearance
    if (interlock) {
      const p0 = ch.start.clone().applyMat4(mats[0])
      const splayAng = ((2.5 - di) * 0.11 + interlockSign * 0.025)
      const spKey = `sp_${di}`
      const spStep = cache ? smoothScalar(cache[spKey], splayAng, tDt, 3.0, 12.0) : splayAng
      if (cache) cache[spKey] = spStep
      applyTurnAround(p0, new Quat().setFromAxisAngle(N, spStep), mats, 0)
    }

    for (let j = 0; j < 3; j++) {
      const pv = j ? ch.parts[j - 1].clone().applyMat4(mats[j - 1]) : ch.start.clone().applyMat4(mats[0])
      const rawAng = clamp(curlBase[j] * (1 + (di - 2) * 0.04), 0.15, 1.48)
      const fKey = `f_${di}_${j}`
      const step = cache ? smoothScalar(cache[fKey], rawAng, tDt, 5.5, 16.0) : rawAng
      if (cache) cache[fKey] = step
      handState.appliedAngles[fKey] = step
      applyTurnAround(pv, new Quat().setFromAxisAngle(hinge, step), mats, j)
    }
  }

  // Relaxed opposing thumb draping cleanly over partner's radial/dorsal web
  const thumb = chains[0]
  const tMats = handState.matrices.thumb
  const thumbAngles = interlock ? [0.42, 0.36, 0.28] : [0.34, 0.44, 0.34]
  for (let j = 0; j < 3; j++) {
    const pv = j ? thumb.parts[j - 1].clone().applyMat4(tMats[j - 1]) : thumb.start.clone().applyMat4(tMats[0])
    const tKey = `t_${j}`
    const step = cache ? smoothScalar(cache[tKey], thumbAngles[j], tDt, 2.2, 10.0) : thumbAngles[j]
    if (cache) cache[tKey] = step
    handState.appliedAngles[tKey] = step
    applyTurnAround(pv, new Quat().setFromAxisAngle(hinge, step), tMats, j)
  }
}

/**
 * Solve synchronized bilateral hand-holding or finger-interlocking for Actor A & Actor B.
 * Returns both arm poses, posed hand states, and exact palm/inter-finger clearance metrics.
 */
export function solveBilateralHandHold(rigA, handRigA, rigB, handRigB, opts = {}) {
  const sideA = handRigA.side
  const sideB = handRigB.side
  const interlock = opts.mode === 'finger_interlock' || Boolean(opts.interlock)
  const palmThickness = clamp(opts.palmThickness ?? 0.022, 0.015, 0.034)
  const fingerPitchM = clamp(opts.fingerPitchM ?? 0.0185, 0.014, 0.024)
  const temporal = opts.temporal || null
  const tDt = temporal ? temporal.dt : -1
  const tState = temporal?.state || null

  const mid = computeBilateralMidpoint(rigA, sideA, rigB, sideB, opts)
  let hMid = mid.midpointWorld
  let nA = mid.palmNormalA
  let holdAxis = mid.holdAxis

  if (tState && Number.isFinite(tDt) && tDt > 0) {
    if (!tState.hMid) tState.hMid = hMid.clone()
    else hMid = smoothVec3(tState.hMid, hMid, tDt, 1.4, 20.0)
    if (!tState.nA) tState.nA = nA.clone()
    else nA = smoothUnitVec3(tState.nA, nA, tDt, 4.5, 16.0)
    if (!tState.holdAxis) tState.holdAxis = holdAxis.clone()
    else {
      holdAxis = smoothUnitVec3(tState.holdAxis, holdAxis, tDt, 4.5, 16.0)
      holdAxis.addScaled(nA, -holdAxis.dot(nA)).normalize()
      tState.holdAxis.copy(holdAxis)
    }
  }

  const nB = nA.clone().negate()
  const sharedFwd = new Vec3().crossVectors(holdAxis, nA).normalize()
  const palmHalfSep = 0.5 * palmThickness + 0.0025

  // Natural bilateral hand geometry:
  // - palm_hold: palms press together with subtle forward/dorsal lead so A's fingers wrap cleanly
  //   around B's dorsal palm and B's fingers wrap around A's dorsal palm (zero finger collision).
  // - finger_interlock: opposing hands pitch slightly toward each other around the inter-digital
  //   web with half-pitch total stagger (+0.25 / -0.25 * fingerPitchM along radial-ulnar holdAxis).
  const staggerM = interlock ? 0.25 * fingerPitchM : 0.0
  const fwdA = interlock
    ? sharedFwd.clone().scale(0.84).addScaled(holdAxis, -0.54).normalize()
    : sharedFwd.clone().scale(0.92).addScaled(holdAxis, -0.39).normalize()
  fwdA.addScaled(nA, -fwdA.dot(nA)).normalize()
  const fwdB = interlock
    ? sharedFwd.clone().scale(-0.84).addScaled(holdAxis, -0.54).normalize()
    : sharedFwd.clone().scale(-0.92).addScaled(holdAxis, -0.39).normalize()
  fwdB.addScaled(nB, -fwdB.dot(nB)).normalize()

  const webShift = interlock ? 0.014 : 0.018
  const palmCenterA = hMid.clone()
    .addScaled(nA, palmHalfSep)
    .addScaled(holdAxis, staggerM)
    .addScaled(fwdA, -webShift)
  const palmCenterB = hMid.clone()
    .addScaled(nB, palmHalfSep)
    .addScaled(holdAxis, -staggerM)
    .addScaled(fwdB, -webShift)

  const wristGoalA = palmCenterA.clone().addScaled(fwdA, -rigA.palmMidLen * 0.54)
  const wristGoalB = palmCenterB.clone().addScaled(fwdB, -rigB.palmMidLen * 0.54)

  const armA = solveBilateralArm(rigA, sideA, wristGoalA, nA, fwdA)
  const armB = solveBilateralArm(rigB, sideB, wristGoalB, nB, fwdB)

  const handStateA = initWorldHandState(handRigA, armA.wristReached, nA, fwdA)
  const handStateB = initWorldHandState(handRigB, armB.wristReached, nB, fwdB)

  poseBilateralFingers(handStateA, interlock, +0.5, fingerPitchM, palmThickness, temporal, 'bilatA')
  poseBilateralFingers(handStateB, interlock, -0.5, fingerPitchM, palmThickness, temporal, 'bilatB')

  // Measure mutual palm gap and minimum inter-finger segment clearance
  const pA = armA.wristReached.clone().addScaled(fwdA, rigA.palmMidLen * 0.54)
  const pB = armB.wristReached.clone().addScaled(fwdB, rigB.palmMidLen * 0.54)
  const palmNormalSepM = Math.abs(pA.clone().sub(pB).dot(nA))
  const palmGapMm = +((palmNormalSepM - palmThickness) * 1000).toFixed(2)

  let minInterFingerClearM = Infinity
  for (let i = 1; i <= 4; i++) {
    const chA = handRigA.chains[i]
    const mA = handStateA.matrices[chA.key]
    const a0 = chA.start.clone().applyMat4(mA[0])
    const a1 = chA.parts[1].clone().applyMat4(mA[1])
    for (let k = 1; k <= 4; k++) {
      const chB = handRigB.chains[k]
      const mB = handStateB.matrices[chB.key]
      const b0 = chB.start.clone().applyMat4(mB[0])
      const b1 = chB.parts[1].clone().applyMat4(mB[1])
      const d = closestPointsSegments3D(a0, a1, b0, b1).dist - (chA.radii[0] + chB.radii[0])
      if (d < minInterFingerClearM) minInterFingerClearM = d
    }
  }

  const maxClipMm = +Math.max(0, -palmGapMm, -minInterFingerClearM * 1000).toFixed(2)

  return {
    mode: interlock ? 'finger_interlock' : 'palm_hold',
    midpointWorld: hMid,
    armA,
    armB,
    handStateA,
    handStateB,
    metrics: {
      palmGapMm,
      interlockClearMm: +(minInterFingerClearM * 1000).toFixed(2),
      maxClipMm,
      reachRatioA: +armA.reachRatio.toFixed(3),
      reachRatioB: +armB.reachRatio.toFixed(3),
      symmetryErrMm: +(Math.abs(armA.wristReached.distanceTo(hMid) - armB.wristReached.distanceTo(hMid)) * 1000).toFixed(2)
    }
  }
}

/**
 * Unified Curved-Surface Dome Contact Solver.
 *
 * Powers head-patting, compliant cushion cupping/squeezing, and curved knob/handle
 * contact from one continuous mathematical core:
 *   1. Boltzmann softmin anchor selection over spherical patch (elev, az, poleZ)
 *      minimizing wrist swing, forearm twist, reach stretch, and off-apex drift
 *      (C-infinity smooth, zero discrete grid hops!).
 *   2. Tangent-plane trajectory (circle, figure-8, glide, pat, cup_squeeze)
 *      with 13-point palm-pad + knuckle-ridge + heel SDF clearance guard.
 *   3. Natural draped fingers and relaxed 1-DOF thumb resting along the dome rim
 *      with quadratic soft-barrier clearance and bounded temporal smoothing.
 */

import {
  Vec3,
  Quat,
  Mat4,
  TWO_PI,
  clamp,
  lerp,
  degToRad,
  radToDeg,
  smootherstep,
  decomposeSwingTwist,
  rotatePointAroundAxis,
  smoothScalar,
  smoothVec3,
  smoothUnitVec3,
  buildOrthonormalBasis
} from './math.js'
import { domeSDF } from './contact-target.js'
import { computeClavicleKinematics, extractChestFrame } from './grasp-fsm.js'

export const DOME_PATTERNS = Object.freeze([
  'circle',
  'figure8',
  'glide',
  'pat',
  'cup_squeeze'
])

const softDomeBarrier = def => (def > 0 ? def * (28 + def * 42000) : 0)

function normalizePhase(ph) {
  const v = Number.isFinite(ph) ? ph % TWO_PI : 0
  return v < 0 ? v + TWO_PI : v
}

function evalArmDomeIK(rig, side, sh, frame, wrGoal, pole, normal, fwd) {
  const sign = side === 'L' ? 1 : -1
  const l1 = rig.upperArmLen
  const l2 = rig.forearmLen
  const maxReach = (l1 + l2) * 0.998

  const dVec = wrGoal.clone().sub(sh)
  const rawDist = dVec.length()
  const reachRatio = rawDist / maxReach
  const d = clamp(rawDist, Math.abs(l1 - l2) + 0.04, maxReach)
  if (rawDist > 1e-5) dVec.scale(1 / rawDist)
  else dVec.copy(frame.forward)

  const cosA = clamp((l1 * l1 + d * d - l2 * l2) / (2 * l1 * d), -1, 1)
  const sinA = Math.sqrt(Math.max(0, 1 - cosA * cosA))
  const pv = pole.clone().addScaled(dVec, -pole.dot(dVec))
  if (pv.lengthSq() < 1e-6) pv.copy(frame.left).scale(0.6 * sign).addScaled(frame.up, -0.8)
  pv.normalize()
  const elbow = sh.clone().addScaled(dVec, l1 * cosA).addScaled(pv, l1 * sinA)
  const wristReached = sh.clone().addScaled(dVec, d)
  const faDir = wristReached.clone().sub(elbow)
  if (faDir.lengthSq() > 1e-6) faDir.normalize()
  else faDir.copy(fwd)

  // Compute approximate wrist swing & forearm twist via swing-twist decomposition
  const tZ = normal.clone().normalize()
  const tY = fwd.clone().addScaled(tZ, -fwd.dot(tZ))
  if (tY.lengthSq() < 1e-6) tY.copy(buildOrthonormalBasis(tZ).U)
  else tY.normalize()
  const tX = new Vec3().crossVectors(tY, tZ).normalize()
  const qGoal = new Quat().setFromBasis(tX, tY, tZ)

  const upHint = frame.up.clone()
  const fX = new Vec3().crossVectors(faDir, upHint)
  if (fX.lengthSq() < 1e-5) fX.copy(frame.left).scale(sign)
  else fX.normalize()
  const fZ = new Vec3().crossVectors(fX, faDir).normalize()
  const qFore = new Quat().setFromBasis(fX, faDir, fZ)
  const qRel = qFore.clone().invert().premultiply(qGoal).normalize()
  const { twist, swing } = decomposeSwingTwist(qRel, faDir)

  const twistDeg = radToDeg(2 * Math.acos(clamp(Math.abs(twist.w), 0, 1)))
  const swingDeg = radToDeg(2 * Math.acos(clamp(Math.abs(swing.w), 0, 1)))

  return {
    elbow,
    faDir,
    reachRatio,
    faDot: faDir.dot(tY),
    normBend: Math.abs(faDir.dot(tZ)),
    swingDeg,
    twistDeg
  }
}

/**
 * Sample 13 points across the fleshy palm center pad, distal MCP knuckle ridge,
 * and palm heel, returning the minimum signed distance to the dome SDF.
 */
export function minPalmPatchDomeClearance(wristPos, N, F, palmMidLen, dome, palmSkinThickness = 0.0080) {
  const pcx = wristPos.x + F.x * (palmMidLen * 0.54) - N.x * palmSkinThickness
  const pcy = wristPos.y + F.y * (palmMidLen * 0.54) - N.y * palmSkinThickness
  const pcz = wristPos.z + F.z * (palmMidLen * 0.54) - N.z * palmSkinThickness
  const sx = F.y * N.z - F.z * N.y
  const sy = F.z * N.x - F.x * N.z
  const sz = F.x * N.y - F.y * N.x

  const padF = palmMidLen * 0.24
  const padS = 0.017
  let minD = domeSDF(pcx, pcy, pcz, dome)
  const offsets = [
    [padF, 0], [-padF, 0], [0, padS], [0, -padS],
    [padF * 0.72, padS * 0.72], [padF * 0.72, -padS * 0.72],
    [-padF * 0.72, padS * 0.72], [-padF * 0.72, -padS * 0.72],
    [palmMidLen * 0.44, 0.022], [palmMidLen * 0.44, 0], [palmMidLen * 0.44, -0.022],
    [-palmMidLen * 0.46, 0.012], [-palmMidLen * 0.46, -0.012]
  ]
  for (let i = 0; i < offsets.length; i++) {
    const df = offsets[i][0], ds = offsets[i][1]
    const d = domeSDF(
      pcx + F.x * df + sx * ds,
      pcy + F.y * df + sy * ds,
      pcz + F.z * df + sz * ds,
      dome
    )
    if (d < minD) minD = d
  }
  return minD
}

function evalDomeTrajectory(pattern, phase, sign, domeRadius, amp) {
  const ampEff = clamp(Number.isFinite(amp) ? amp : 1.0, 0.15, 1.8)
  const rBase = clamp(domeRadius, 0.015, 0.120)
  const lagPh = phase - 0.28
  if (pattern === 'figure8') {
    return {
      uX: Math.sin(phase) * sign,
      uY: 0.72 * Math.sin(2 * phase),
      uZ: 0.25 * Math.cos(phase),
      ampX: clamp(rBase * 0.42, 0.012, 0.032) * ampEff,
      ampY: clamp(rBase * 0.30, 0.010, 0.024) * ampEff,
      ampZ: clamp(rBase * 0.08, 0.002, 0.006) * ampEff,
      swayX: Math.sin(lagPh) * sign,
      swayY: 0.68 * Math.sin(2 * lagPh),
      swayZ: -0.14,
      squeezeWave: 0.5
    }
  }
  if (pattern === 'pat') {
    // Gentle rhythmic arc across crown/top of dome (e.g. head pat)
    return {
      uX: 0.35 * Math.sin(phase) * sign,
      uY: Math.sin(phase),
      uZ: 0.30 * Math.cos(2 * phase),
      ampX: clamp(rBase * 0.22, 0.008, 0.020) * ampEff,
      ampY: clamp(rBase * 0.38, 0.014, 0.036) * ampEff,
      ampZ: clamp(rBase * 0.06, 0.002, 0.006) * ampEff,
      swayX: 0.28 * Math.sin(lagPh) * sign,
      swayY: 0.85 * Math.sin(lagPh),
      swayZ: -0.18,
      squeezeWave: 0.25 + 0.15 * Math.sin(phase)
    }
  }
  if (pattern === 'cup_squeeze') {
    // Gentle compliant cupping & rhythmic squeezing modulation
    const sq = 0.5 + 0.5 * Math.sin(phase)
    return {
      uX: 0.45 * Math.sin(phase) * sign,
      uY: 0.45 * Math.cos(phase),
      uZ: -0.35 * sq,
      ampX: clamp(rBase * 0.20, 0.008, 0.018) * ampEff,
      ampY: clamp(rBase * 0.18, 0.007, 0.016) * ampEff,
      ampZ: clamp(rBase * 0.10, 0.003, 0.008) * ampEff,
      swayX: 0.5 * Math.sin(lagPh) * sign,
      swayY: 0.5 * Math.cos(lagPh),
      swayZ: -0.30 * sq,
      squeezeWave: sq
    }
  }
  if (pattern === 'glide') {
    return {
      uX: 0.36 * Math.sin(phase) * sign,
      uY: (Math.sin(phase) + 0.12 * Math.sin(2 * phase - 0.35)) / 1.08,
      uZ: -0.42 * Math.cos(phase),
      ampX: clamp(rBase * 0.28, 0.008, 0.022) * ampEff,
      ampY: clamp(rBase * 0.45, 0.014, 0.032) * ampEff,
      ampZ: clamp(rBase * 0.12, 0.003, 0.009) * ampEff,
      swayX: 0.32 * Math.sin(lagPh) * sign,
      swayY: Math.sin(lagPh),
      swayZ: -0.18,
      squeezeWave: 0.45
    }
  }
  // Default: 'circle'
  return {
    uX: ((Math.sin(phase) + 0.07 * Math.sin(2 * phase + 0.4)) / 1.05) * sign,
    uY: (Math.cos(phase) + 0.06 * Math.cos(2 * phase - 0.3)) / 1.04,
    uZ: 0.20 * Math.sin(phase - 0.55),
    ampX: clamp(rBase * 0.36, 0.010, 0.026) * ampEff,
    ampY: clamp(rBase * 0.30, 0.009, 0.022) * ampEff,
    ampZ: clamp(rBase * 0.08, 0.002, 0.005) * ampEff,
    swayX: Math.sin(lagPh) * sign,
    swayY: Math.cos(lagPh),
    swayZ: -0.15,
    squeezeWave: 0.40
  }
}

/**
 * Boltzmann softmin anchor solver over the dome surface patch (elev, az, poleZ),
 * producing a C-infinity smooth base contact normal and elbow pole.
 */
function solveSoftminDomeAnchor(rig, side, sh, frame, dome, palmPadThick) {
  const sign = side === 'L' ? 1 : -1
  const palmAnchorFrac = 0.54
  const rEff = dome.radius + dome.surfaceOffset
  const elevs = [10, 22, 34]
  const azs = [-38, -20, -4, 12, 28]
  const poleZs = [-0.15, 0.24]

  let bestCost = Infinity
  const cands = []

  for (let pi = 0; pi < poleZs.length; pi++) {
    const pz = poleZs[pi]
    const candPole = new Vec3(0.75 * sign, -0.58, pz).applyQuat(frame.quat).normalize()
    for (let ei = 0; ei < elevs.length; ei++) {
      const elRad = degToRad(elevs[ei])
      const cosE = Math.cos(elRad), sinE = Math.sin(elRad)
      for (let ai = 0; ai < azs.length; ai++) {
        const azRad = degToRad(azs[ai])
        const cosA = Math.cos(azRad), sinA = Math.sin(azRad)
        const candN = dome.normal.clone().scale(cosE * cosA)
          .addScaled(dome.vertical, sinE)
          .addScaled(dome.across, cosE * sinA * sign)
          .normalize()
        const nDotAxis = candN.dot(dome.normal)
        if (nDotAxis < 0.60) continue

        const candPalmC = dome.center.clone().addScaled(candN, rEff + palmPadThick)
        let candF = dome.across.clone().scale(-sign).addScaled(dome.vertical, 0.18)
        candF.addScaled(candN, -candF.dot(candN))
        if (candF.lengthSq() < 1e-5) candF = dome.vertical.clone().addScaled(candN, -dome.vertical.dot(candN))
        candF.normalize()

        let ik = null
        for (let pass = 0; pass < 2; pass++) {
          const wr = candPalmC.clone().addScaled(candF, -rig.palmMidLen * palmAnchorFrac)
          ik = evalArmDomeIK(rig, side, sh, frame, wr, candPole, candN, candF)
          const faProj = ik.faDir.clone().addScaled(candN, -ik.faDir.dot(candN))
          if (faProj.lengthSq() > 0.03) candF = faProj.normalize()
        }
        const wrFinal = candPalmC.clone().addScaled(candF, -rig.palmMidLen * palmAnchorFrac)
        ik = evalArmDomeIK(rig, side, sh, frame, wrFinal, candPole, candN, candF)

        const swingPen = Math.max(0, ik.swingDeg - 28) * 2.2 + Math.max(0, ik.swingDeg - 46) * 5.0
        const twistPen = Math.max(0, ik.twistDeg - 115) * 2.8 + Math.max(0, ik.twistDeg - 138) * 8.0
        const frontPen = Math.max(0, 0.85 - nDotAxis) * 22.0 + Math.max(0, elevs[ei] - 28) * 0.65
        const reachPen = Math.max(0, ik.reachRatio - 0.92) * 80.0
        const cost = swingPen + twistPen + frontPen + reachPen + (1 - ik.faDot) * 24.0

        if (cost < bestCost) bestCost = cost
        cands.push({ cost, el: elevs[ei], az: azs[ai], pz })
      }
    }
  }

  let wSum = 0, elAvg = 0, azAvg = 0, pzAvg = 0
  const temp = 5.5
  for (let i = 0; i < cands.length; i++) {
    const c = cands[i]
    const w = Math.exp(-(c.cost - bestCost) / temp)
    wSum += w
    elAvg += w * c.el
    azAvg += w * c.az
    pzAvg += w * c.pz
  }
  const optEl = wSum > 1e-8 ? elAvg / wSum : 18
  const optAz = wSum > 1e-8 ? azAvg / wSum : 0
  const optPz = wSum > 1e-8 ? pzAvg / wSum : 0

  const elRad = degToRad(optEl)
  const azRad = degToRad(optAz)
  const baseNormal = dome.normal.clone().scale(Math.cos(elRad) * Math.cos(azRad))
    .addScaled(dome.vertical, Math.sin(elRad))
    .addScaled(dome.across, Math.cos(elRad) * Math.sin(azRad) * sign)
    .normalize()
  const basePole = new Vec3(0.75 * sign, -0.58, optPz).applyQuat(frame.quat).normalize()
  return { baseNormal, basePole, optEl, optAz }
}

/**
 * Compute ergonomic wrist target, palm frame, elbow pole, soft-tissue squeeze
 * pressure, and tangential sway deflection for curved dome surface contact.
 */
export function computeDomeContactPose(rig, side, dome, opts = {}) {
  const sign = side === 'L' ? 1 : -1
  const pattern = DOME_PATTERNS.includes(opts.pattern) ? opts.pattern : (dome.mode || 'circle')
  const rawPhase = Number.isFinite(opts.phase) ? opts.phase : 0
  const phase = normalizePhase(rawPhase)
  const blend = clamp(opts.blend ?? 1.0, 0, 1)
  const radialPad = Math.max(0, opts.radialPad ?? 0)
  const pressure = clamp(opts.pressure ?? 0.75, 0, 1.5)
  const temporal = opts.temporal || null
  const tDt = temporal ? temporal.dt : -1
  const tState = temporal?.state || null

  const frame = extractChestFrame(rig)
  const sh = computeClavicleKinematics(rig, side, dome.apex, Math.max(0.25, blend)).shLive
  const palmPadThick = lerp(0.0112, 0.0094, clamp(pressure / 1.5, 0, 1))
  const rEff = dome.radius + dome.surfaceOffset

  const { baseNormal, basePole } = solveSoftminDomeAnchor(rig, side, sh, frame, dome, palmPadThick)
  const pat = evalDomeTrajectory(pattern, rawPhase, sign, rEff, opts.amp)

  const tiltScale = clamp(0.14 * (0.04 / Math.max(0.025, rEff)), 0.06, 0.16)
  const domeNormal = baseNormal.clone()
    .addScaled(dome.across, clamp(pat.uX * tiltScale, -0.22, 0.22))
    .addScaled(dome.vertical, clamp(pat.uY * tiltScale * 0.85, -0.18, 0.22))
    .normalize()

  const frontDot = domeNormal.dot(dome.normal)
  if (frontDot < 0.58) domeNormal.addScaled(dome.normal, (0.58 - frontDot) * 1.8).normalize()

  const contactPoint = dome.center.clone().addScaled(domeNormal, rEff)
  const tX = dome.across.clone().addScaled(domeNormal, -dome.across.dot(domeNormal))
  if (tX.lengthSq() < 1e-5) tX.copy(buildOrthonormalBasis(domeNormal).U)
  else tX.normalize()
  const tY = new Vec3().crossVectors(domeNormal, tX).normalize()
  if (tY.dot(dome.vertical) < 0) tY.negate()

  const softIndent = dome.softness * dome.squeezeStrength * pat.squeezeWave * 0.005 * clamp(pressure, 0, 1.2)
  const palmCenter = contactPoint.clone()
    .addScaled(domeNormal, palmPadThick + radialPad + Math.max(0, pat.uZ * pat.ampZ * 0.18) - softIndent)
    .addScaled(tX, pat.uX * pat.ampX * 0.42)
    .addScaled(tY, pat.uY * pat.ampY * 0.42)

  // Hard sphere clearance guard on palm center
  const fromC = palmCenter.clone().sub(dome.center)
  const distC = fromC.length()
  const minPalmR = rEff + palmPadThick + radialPad - softIndent
  if (distC < minPalmR) {
    if (distC > 1e-6) fromC.scale(1 / distC)
    else fromC.copy(domeNormal)
    palmCenter.copy(dome.center).addScaled(fromC, minPalmR)
  }

  const palmAnchorFrac = 0.54
  let fwd = dome.across.clone().scale(-sign).addScaled(dome.vertical, 0.18)
  fwd.addScaled(domeNormal, -fwd.dot(domeNormal))
  if (fwd.lengthSq() < 1e-5) fwd = dome.vertical.clone().addScaled(domeNormal, -dome.vertical.dot(domeNormal))
  fwd.normalize()

  let wristGoal = palmCenter.clone().addScaled(fwd, -rig.palmMidLen * palmAnchorFrac)
  for (let pass = 0; pass < 2; pass++) {
    wristGoal = palmCenter.clone().addScaled(fwd, -rig.palmMidLen * palmAnchorFrac)
    const ik = evalArmDomeIK(rig, side, sh, frame, wristGoal, basePole, domeNormal, fwd)
    const faProj = ik.faDir.clone().addScaled(domeNormal, -ik.faDir.dot(domeNormal))
    const l = faProj.length()
    if (l > 0.14) {
      faProj.scale(1 / l)
      fwd.lerp(faProj, 0.90 * smootherstep(l, 0.14, 0.45))
      fwd.addScaled(domeNormal, -fwd.dot(domeNormal)).normalize()
    }
  }
  wristGoal = palmCenter.clone().addScaled(fwd, -rig.palmMidLen * palmAnchorFrac)

  let outNormal = domeNormal.clone()
  let outForward = fwd.clone()
  let outWrist = wristGoal.clone()
  let outPole = basePole.clone()

  if (tState && Number.isFinite(tDt) && tDt > 0) {
    if (!tState.domeNormal) tState.domeNormal = outNormal.clone()
    else outNormal = smoothUnitVec3(tState.domeNormal, outNormal, tDt, 5.2, 18.0)

    outForward.addScaled(outNormal, -outForward.dot(outNormal)).normalize()
    if (!tState.domeForward) tState.domeForward = outForward.clone()
    else {
      outForward = smoothUnitVec3(tState.domeForward, outForward, tDt, 5.5, 18.0)
      outForward.addScaled(outNormal, -outForward.dot(outNormal)).normalize()
      tState.domeForward.copy(outForward)
    }

    if (!tState.domeWrist) tState.domeWrist = outWrist.clone()
    else outWrist = smoothVec3(tState.domeWrist, outWrist, tDt, 1.25, 28.0)

    if (!tState.domePole) tState.domePole = outPole.clone()
    else outPole = smoothUnitVec3(tState.domePole, outPole, tDt, 5.2, 16.0)
  }

  // Post-smoothing 13-point palm-patch SDF clearance guard (zero negative palmClearMm!)
  const reqPalmClear = 0.0014 + radialPad
  const curClear = minPalmPatchDomeClearance(outWrist, outNormal, outForward, rig.palmMidLen, dome, 0.0080)
  if (curClear < reqPalmClear) {
    const push = Math.min(0.036, (reqPalmClear - curClear) + 0.0008)
    outWrist.addScaled(outNormal, push)
    if (tState?.domeWrist) tState.domeWrist.copy(outWrist)
  }

  const finalIK = evalArmDomeIK(rig, side, sh, frame, outWrist, outPole, outNormal, outForward)
  const swayAmp = clamp(0.0145 * clamp(pressure, 0.35, 1.35), 0.006, 0.022) * blend
  const surfacePull = dome.across.clone().scale(pat.swayX * swayAmp)
    .addScaled(dome.vertical, pat.swayY * swayAmp * 0.85)
    .addScaled(dome.normal, pat.swayZ * swayAmp * 0.35)

  return {
    side,
    wristGoal: outWrist,
    normal: outNormal,
    forward: outForward,
    pole: outPole,
    contactPoint,
    surfacePull,
    squeezePressure: +(dome.softness * dome.squeezeStrength * pat.squeezeWave * blend).toFixed(3),
    reachRatio: +finalIK.reachRatio.toFixed(4),
    faDot: +finalIK.faDot.toFixed(4),
    swingDeg: +finalIK.swingDeg.toFixed(1),
    twistDeg: +finalIK.twistDeg.toFixed(1),
    phase
  }
}

function applyTurnAround(pivot, q, mats, fromIdx) {
  const mTurn = new Mat4().fromQuatPos(q)
  const vOff = pivot.clone().applyQuat(q)
  mTurn.setPosition(pivot.x - vOff.x, pivot.y - vOff.y, pivot.z - vOff.z)
  for (let k = fromIdx; k < 3; k++) mats[k].premultiply(mTurn)
}

/**
 * Pose naturally cupped/draped fingers and relaxed 1-DOF thumb over a curved dome
 * with explicit dome SDF quadratic soft-barrier and bounded temporal smoothing.
 */
export function applyDomeContactFingers(handState, dome, domePose, opts = {}) {
  const weight = clamp(opts.weight ?? 1.0, 0, 1)
  const cupping = clamp(opts.cupping ?? 0.85, 0, 1.3)
  const rawPhase = Number.isFinite(opts.phase) ? opts.phase : (domePose?.phase ?? 0)
  const temporal = opts.temporal || null
  const tDt = temporal ? temporal.dt : -1
  const tState = temporal?.state || null
  if (tState && !tState.domeFingerFlex) tState.domeFingerFlex = {}
  if (tState && !tState.domeThumbFlex) tState.domeThumbFlex = [0, null, null]

  const N = domePose.normal.clone().normalize()
  const F = domePose.forward.clone().addScaled(N, -domePose.forward.dot(N)).normalize()
  const palmIn = N.clone().negate()

  const chains = handState.rig.chains
  const idxK = chains[1].start.clone().applyMat4(handState.matrices.index[0])
  const pnkK = chains[4].start.clone().applyMat4(handState.matrices.pinky[0])
  const midK = chains[2].start.clone().applyMat4(handState.matrices.middle[0])
  const fwd = midK.clone().sub(handState.wristPos).normalize()
  const fingerHinge = idxK.clone().sub(pnkK)
  fingerHinge.addScaled(fwd, -fingerHinge.dot(fwd)).normalize()
  if (new Vec3().crossVectors(fingerHinge, fwd).dot(palmIn) < 0) fingerHinge.negate()

  const digitBaseCurl = {
    1: [0.22, 0.34, 0.22],
    2: [0.26, 0.40, 0.26],
    3: [0.30, 0.44, 0.28],
    4: [0.34, 0.48, 0.30]
  }
  const fMaxFlex = [1.05, 1.28, 0.92]
  const _pt = new Vec3()

  // Pass 1: 4 draped fingers
  for (let di = 1; di <= 4; di++) {
    const chain = chains[di]
    const mats = handState.matrices[chain.key]
    const baseArr = digitBaseCurl[di]
    const ripple = 0.055 * Math.sin(rawPhase - (di - 1) * 0.48)

    for (let j = 0; j < 3; j++) {
      const pv = j ? chain.parts[j - 1].clone().applyMat4(mats[j - 1]) : chain.start.clone().applyMat4(mats[0])
      const ec = chain.parts[j].clone().applyMat4(mats[j])
      const vx = ec.x - pv.x, vy = ec.y - pv.y, vz = ec.z - pv.z
      const rPad = chain.radii[j] + 0.0022
      const goalAng = clamp((baseArr[j] + ripple * (j === 0 ? 0.5 : 1.0)) * cupping, 0.04, fMaxFlex[j] * 0.88)
      const lo = j === 0 ? -0.22 : 0.0
      const hi = fMaxFlex[j]
      const span = hi - lo
      const fKey = `${di}_${j}`
      const prevF = tState ? tState.domeFingerFlex[fKey] : undefined
      const hasPrevF = Number.isFinite(prevF)

      const evalAng = ang => {
        rotatePointAroundAxis(pv, vx, vy, vz, fingerHinge.x, fingerHinge.y, fingerHinge.z, ang, _pt)
        const sdfEnd = domeSDF(_pt.x, _pt.y, _pt.z, dome)
        const sdfMid = domeSDF(pv.x * 0.42 + _pt.x * 0.58, pv.y * 0.42 + _pt.y * 0.58, pv.z * 0.42 + _pt.z * 0.58, dome)
        const pen = softDomeBarrier(rPad - sdfEnd) + softDomeBarrier(rPad - sdfMid)
        const clearEnd = sdfEnd - rPad
        const drapePull = (j >= 1 && clearEnd > 0.002 && clearEnd < 0.032) ? 0.28 * (clearEnd - 0.0025) : 0
        const dG = ang - goalAng
        const cont = hasPrevF ? 0.045 * (ang - prevF) * (ang - prevF) : 0
        return 0.42 * dG * dG + drapePull + pen + cont
      }

      let bestAng = clamp(goalAng, lo, hi), bestSc = Infinity
      for (let si = 0; si <= 18; si++) {
        const ang = lo + span * (si / 18)
        const sc = evalAng(ang)
        if (sc < bestSc) { bestSc = sc; bestAng = ang }
      }
      let loR = Math.max(lo, bestAng - span / 18), hiR = Math.min(hi, bestAng + span / 18)
      for (let ri = 0; ri < 4; ri++) {
        const m1 = loR + (hiR - loR) * 0.381966, m2 = loR + (hiR - loR) * 0.618034
        const s1 = evalAng(m1), s2 = evalAng(m2)
        if (s1 < bestSc) { bestSc = s1; bestAng = m1 }
        if (s2 < bestSc) { bestSc = s2; bestAng = m2 }
        if (s1 < s2) hiR = m2; else loR = m1
      }

      const rawStep = bestAng * weight
      const step = tState ? smoothScalar(prevF, rawStep, tDt, 5.2, 15.0) : rawStep
      if (tState) tState.domeFingerFlex[fKey] = step
      handState.appliedAngles[`d_${di}_${j}`] = step
      if (Math.abs(step) > 1e-4) {
        applyTurnAround(pv, new Quat().setFromAxisAngle(fingerHinge, step), mats, j)
      }
    }
  }

  // Pass 2: Relaxed thumb resting along the dome rim (Stage A: CMC clearance, Stage B: 1-DOF MCP/IP)
  const thumb = chains[0]
  const tMats = handState.matrices.thumb
  const radLive = idxK.clone().sub(pnkK).addScaled(N, -(idxK.clone().sub(pnkK)).dot(N)).normalize()
  const nail0 = radLive.clone().scale(0.85).addScaled(N, 0.52).normalize()
  const padLocal = nail0.clone().negate().applyQuat(new Quat().setFromMat4(tMats[0]).invert()).normalize()

  // Stage A: Gentle CMC dome clearance & palmar cupping
  const p0 = thumb.start.clone().applyMat4(tMats[0])
  const e0 = thumb.parts[0].clone().applyMat4(tMats[0])
  const e1 = thumb.parts[1].clone().applyMat4(tMats[0])
  const v0x = e0.x - p0.x, v0y = e0.y - p0.y, v0z = e0.z - p0.z
  const v1x = e1.x - p0.x, v1y = e1.y - p0.y, v1z = e1.z - p0.z
  const mcDir = e0.clone().sub(p0).normalize()
  const goalMc = radLive.clone().scale(0.62).addScaled(F, 0.58).addScaled(palmIn, 0.22 * cupping).normalize()
  const oppAxis = new Vec3().crossVectors(mcDir, goalMc)
  if (oppAxis.lengthSq() > 1e-6) {
    oppAxis.normalize()
    const goalOpp = clamp(Math.acos(clamp(mcDir.dot(goalMc), -1, 1)) * 0.70, 0.04, 0.48)
    const loOpp = -0.35, hiOpp = 0.62, spanOpp = hiOpp - loOpp
    const prevOpp = tState ? tState.domeThumbOpp : undefined
    const hasPrevOpp = Number.isFinite(prevOpp)
    const rPad0 = thumb.radii[0] + 0.0025
    const rPad1 = thumb.radii[1] + 0.0025
    const _pt2 = new Vec3()
    const evalOpp = ang => {
      rotatePointAroundAxis(p0, v0x, v0y, v0z, oppAxis.x, oppAxis.y, oppAxis.z, ang, _pt)
      const sdf0 = domeSDF(_pt.x, _pt.y, _pt.z, dome)
      rotatePointAroundAxis(p0, v1x, v1y, v1z, oppAxis.x, oppAxis.y, oppAxis.z, ang, _pt2)
      const sdf1 = domeSDF(_pt2.x, _pt2.y, _pt2.z, dome)
      const pen = softDomeBarrier(rPad0 - sdf0) + softDomeBarrier(rPad1 - sdf1) * 0.85
      const cont = hasPrevOpp ? 0.06 * (ang - prevOpp) * (ang - prevOpp) : 0
      return 0.55 * (ang - goalOpp) * (ang - goalOpp) + pen + cont
    }
    let bestOpp = goalOpp, bestOppSc = Infinity
    for (let si = 0; si <= 20; si++) {
      const ang = loOpp + spanOpp * (si / 20)
      const sc = evalOpp(ang)
      if (sc < bestOppSc) { bestOppSc = sc; bestOpp = ang }
    }
    const rawOppStep = bestOpp * weight
    const oppStep = tState ? smoothScalar(prevOpp, rawOppStep, tDt, 2.2, 10.0) : rawOppStep
    if (tState) tState.domeThumbOpp = oppStep
    handState.appliedAngles.dt_0 = oppStep
    if (Math.abs(oppStep) > 1e-4) {
      applyTurnAround(p0, new Quat().setFromAxisAngle(oppAxis, oppStep), tMats, 0)
    }
  }

  const thumbGoalBase = [0, 0.22, 0.18]
  const thumbMax = [0, 0.72, 0.68]

  for (let j = 1; j < 3; j++) {
    const pv = thumb.parts[j - 1].clone().applyMat4(tMats[j - 1])
    const ec = thumb.parts[j].clone().applyMat4(tMats[j])
    const segDir = ec.clone().sub(pv).normalize()
    const vx = ec.x - pv.x, vy = ec.y - pv.y, vz = ec.z - pv.z
    const padLive = padLocal.clone().applyQuat(new Quat().setFromMat4(tMats[j]))
    const tHinge = new Vec3().crossVectors(segDir, padLive)
    if (tHinge.lengthSq() > 1e-6) tHinge.normalize()
    else tHinge.copy(fingerHinge)

    const goalT = clamp((thumbGoalBase[j] + 0.035 * Math.sin(rawPhase + 0.8 * j)) * cupping, 0.03, thumbMax[j] * 0.85)
    const lo = j === 1 ? -0.12 : 0.0
    const hi = thumbMax[j]
    const span = hi - lo
    const rPad = thumb.radii[j] + 0.0022
    const prevT = tState ? tState.domeThumbFlex[j] : undefined
    const hasPrevT = Number.isFinite(prevT)

    const evalT = ang => {
      rotatePointAroundAxis(pv, vx, vy, vz, tHinge.x, tHinge.y, tHinge.z, ang, _pt)
      const sdfEnd = domeSDF(_pt.x, _pt.y, _pt.z, dome)
      const sdfMid = domeSDF(pv.x * 0.4 + _pt.x * 0.6, pv.y * 0.4 + _pt.y * 0.6, pv.z * 0.4 + _pt.z * 0.6, dome)
      const pen = softDomeBarrier(rPad - sdfEnd) + softDomeBarrier(rPad - sdfMid)
      const cont = hasPrevT ? 0.06 * (ang - prevT) * (ang - prevT) : 0
      return 0.50 * (ang - goalT) * (ang - goalT) + pen + cont
    }

    let bestAng = goalT, bestSc = Infinity
    for (let si = 0; si <= 18; si++) {
      const ang = lo + span * (si / 18)
      const sc = evalT(ang)
      if (sc < bestSc) { bestSc = sc; bestAng = ang }
    }
    const rawStep = bestAng * weight
    const step = tState ? smoothScalar(prevT, rawStep, tDt, j === 1 ? 2.0 : 2.2, 10.0) : rawStep
    if (tState) tState.domeThumbFlex[j] = step
    handState.appliedAngles[`dt_${j}`] = step
    if (Math.abs(step) > 1e-4) {
      applyTurnAround(pv, new Quat().setFromAxisAngle(tHinge, step), tMats, j)
    }
  }

  return analyzeDomeContact(handState, dome, domePose)
}

/**
 * Measure exact dome-contact clearances across the 13-point palm patch and all 15 digit joints.
 */
export function analyzeDomeContact(handState, dome, domePose) {
  const palmClearMm = +(minPalmPatchDomeClearance(
    handState.wristPos,
    domePose.normal,
    domePose.forward,
    handState.rig.palmMidLen,
    dome,
    0.0080
  ) * 1000).toFixed(2)

  let maxClipMm = palmClearMm < 0 ? -palmClearMm : 0
  let fingerSum = 0, fingerCount = 0
  let thumbClearMm = 0

  for (const chain of handState.rig.chains) {
    const mats = handState.matrices[chain.key]
    for (let j = 0; j < 3; j++) {
      const p = chain.parts[j].clone().applyMat4(mats[j])
      const clearMm = (domeSDF(p.x, p.y, p.z, dome) - chain.radii[j]) * 1000
      if (clearMm < -maxClipMm) maxClipMm = -clearMm
      if (j === 2) {
        if (chain.thumb) thumbClearMm = clearMm
        else { fingerSum += clearMm; fingerCount++ }
      }
    }
  }

  return {
    domeClipMm: +maxClipMm.toFixed(2),
    palmClearMm,
    fingerClearMm: +(fingerCount ? fingerSum / fingerCount : 0).toFixed(2),
    thumbClearMm: +thumbClearMm.toFixed(2)
  }
}

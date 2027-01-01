/**
 * Anatomical Hand Solver:
 * - Pass 1: Four-finger sequential circle-chord polygon ring closure around
 *   circular or elliptical cylinders with per-digit anatomical hinges, pinky
 *   palmar adduction, look-ahead distal collision guard, and optional finger
 *   staggering for bilateral interlocking.
 * - Pass 2: Handedness-invariant thumb solver:
 *     Stage A: 2-DOF CMC opposition (palmar abduction + pronation roll about
 *              live metacarpal axis) advancing toward the live wrapped index.
 *     Stage B: Strictly 1-DOF anatomical flexion hinge on MCP & IP
 *              (tHinge = normalize(segDir x padLive)), eliminating Z-kinks
 *              and hyperextension.
 *     Stage C: Subtle adaptive oblique distal pad roll polish (<= 12.5 deg).
 * - Temporal stability: Quadratic soft-barrier penetration penalty + bounded
 *   angular-velocity exponential smoother (with hard-clip & legacy-hinge
 *   ablation switches for quantitative paper evaluation).
 */

import {
  Vec3,
  Quat,
  Mat4,
  clamp,
  radToDeg,
  smootherstep,
  buildOrthonormalBasis,
  rotatePointAroundAxis,
  smoothScalar
} from './math.js'
import {
  cylinderRadial,
  ellipticalEffectiveRadius,
  wallBarrierPenalty,
  signedHeightAboveWall
} from './contact-target.js'

/**
 * Smooth quadratic skin-contact barrier penalty vs hard-clip ablation step.
 */
export function softSkinBarrier(def, mode = 'quadratic') {
  if (def <= 0) return 0
  if (mode === 'hard_clip') return 1e6 * def
  return def * (35 + def * 48000)
}

/**
 * Create a self-contained canonical 5-digit anatomical hand skeleton in
 * palm-local space:
 *   +Y = forward (wrist -> middle MCP)
 *   +Z = dorsal outward normal (palm faces -Z)
 *   +X = radial direction for L (+X toward thumb), ulnar for R (-X toward thumb)
 */
export function createCanonicalHandRig(side = 'R', scale = 1.0) {
  const sign = side === 'L' ? 1 : -1
  const s = clamp(scale, 0.75, 1.35)
  const makeChain = (key, thumb, start, lens, radii, baseDir) => {
    const dir = baseDir.clone().normalize()
    const parts = []
    let acc = start.clone()
    for (let j = 0; j < 3; j++) {
      acc = acc.clone().addScaled(dir, lens[j] * s)
      parts.push(acc)
    }
    return {
      key,
      thumb,
      start: start.clone().scale(s),
      parts: parts.map(p => p.clone()),
      radii: radii.map(r => r * s),
      lengths: lens.map(l => l * s)
    }
  }

  const chains = [
    makeChain(
      'thumb',
      true,
      new Vec3(0.024 * sign, 0.026, 0.004),
      [0.036, 0.028, 0.022],
      [0.0095, 0.0082, 0.0070],
      new Vec3(0.76 * sign, 0.52, 0.38)
    ),
    makeChain(
      'index',
      false,
      new Vec3(0.026 * sign, 0.083, 0.0),
      [0.038, 0.023, 0.018],
      [0.0080, 0.0072, 0.0062],
      new Vec3(0.04 * sign, 1.0, 0.0)
    ),
    makeChain(
      'middle',
      false,
      new Vec3(0.006 * sign, 0.086, 0.0),
      [0.043, 0.026, 0.019],
      [0.0082, 0.0074, 0.0064],
      new Vec3(0.0, 1.0, 0.0)
    ),
    makeChain(
      'ring',
      false,
      new Vec3(-0.012 * sign, 0.082, 0.0),
      [0.040, 0.024, 0.018],
      [0.0078, 0.0070, 0.0060],
      new Vec3(-0.03 * sign, 1.0, 0.0)
    ),
    makeChain(
      'pinky',
      false,
      new Vec3(-0.027 * sign, 0.075, 0.0),
      [0.032, 0.019, 0.016],
      [0.0070, 0.0062, 0.0054],
      new Vec3(-0.07 * sign, 1.0, 0.0)
    )
  ]

  return {
    side,
    palmMidLen: 0.086 * s,
    idxToPnk: 0.053 * s,
    chains
  }
}

/**
 * Instantiate a world-space hand state from a canonical hand rig positioned at
 * (wristPos, normal, forward). All 15 phalanx transforms start at the palm
 * matrix before finger wrapping is applied.
 */
export function initWorldHandState(handRig, wristPos, normal, forward) {
  const N = normal.clone().normalize()
  const F = forward.clone().addScaled(N, -forward.dot(N))
  if (F.lengthSq() < 1e-6) F.copy(buildOrthonormalBasis(N).U)
  else F.normalize()
  const X = new Vec3().crossVectors(F, N).normalize()
  const palmMat = new Mat4().makeBasis(X, F, N, wristPos)

  const matrices = {}
  for (const ch of handRig.chains) {
    matrices[ch.key] = [palmMat.clone(), palmMat.clone(), palmMat.clone()]
  }
  return {
    side: handRig.side,
    rig: handRig,
    wristPos: wristPos.clone(),
    normal: N,
    forward: F,
    palmMat,
    matrices,
    appliedAngles: {}
  }
}

function applyTurnAround(pivot, q, mats, fromIdx) {
  const mTurn = new Mat4().fromQuatPos(q)
  const vOff = pivot.clone().applyQuat(q)
  mTurn.setPosition(pivot.x - vOff.x, pivot.y - vOff.y, pivot.z - vOff.z)
  for (let k = fromIdx; k < 3; k++) {
    mats[k].premultiply(mTurn)
  }
}

function buildCylinderFrame(hit) {
  const A = hit.axis.clone().normalize()
  const N = hit.normal.clone().addScaled(A, -hit.normal.dot(A))
  if (N.lengthSq() < 1e-6) N.set(1, 0, 0).addScaled(A, -A.x)
  N.normalize()
  let F
  if (hit.forward && hit.forward.lengthSq() > 1e-6) {
    F = hit.forward.clone().addScaled(A, -hit.forward.dot(A)).addScaled(N, -hit.forward.dot(N))
    if (F.lengthSq() < 1e-6) F = new Vec3().crossVectors(A, N)
  } else {
    F = new Vec3().crossVectors(A, N)
  }
  F.normalize()
  return { A, N, F, palmIn: N.clone().negate() }
}

function computeFingerHinge(handState, palmIn) {
  const chains = handState.rig.chains
  const idxK = chains[1].start.clone().applyMat4(handState.matrices.index[0])
  const pnkK = chains[4].start.clone().applyMat4(handState.matrices.pinky[0])
  const midK = chains[2].start.clone().applyMat4(handState.matrices.middle[0])
  const fwd = midK.clone().sub(handState.wristPos).normalize()
  const across = idxK.clone().sub(pnkK)
  across.addScaled(fwd, -across.dot(fwd))
  if (across.lengthSq() < 1e-6) return new Vec3(handState.side === 'L' ? 1 : -1, 0, 0)
  across.normalize()
  const bentDir = new Vec3().crossVectors(across, fwd)
  if (bentDir.dot(palmIn) < 0) across.negate()
  return across
}

/**
 * Unified 2-DOF CMC Thumb Opposition + 1-DOF Anatomical Hinge Cylinder Solver.
 * Supports circular and elliptical cross-sections, multiple BoundaryWalls,
 * bounded angular-velocity temporal smoothing, and ablation toggles:
 *   - opts.barrierMode: 'quadratic' (default) | 'hard_clip'
 *   - opts.useTemporal: true (default) | false
 *   - opts.legacyThumb: false (default) | true (ablation: 1-DOF fixed thumb cap)
 */
export function wrapCylinderAnatomical(handState, targetHit, opts = {}) {
  const weight = clamp(opts.weight ?? 1, 0, 1)
  if (weight <= 1e-4) return handState
  const closure = clamp(opts.closure ?? 1, 0, 1.35)
  const thumbOpp = clamp(opts.thumbOpp ?? 1, 0, 1.4)
  const thumbCurl = clamp(opts.thumbCurl ?? 1, 0, 1.45)
  const fingerCurl = clamp(opts.fingerCurl ?? 1, 0, 1.45)
  const barrierMode = opts.barrierMode || 'quadratic'
  const useTemporal = opts.useTemporal !== false
  const legacyThumb = Boolean(opts.legacyThumb)
  const temporal = useTemporal ? opts.temporal || null : null
  const tDt = temporal ? temporal.dt : -1
  const tState = temporal?.state || null
  if (tState && !tState.fingerFlex) tState.fingerFlex = {}
  if (tState && !tState.thumbFlex) tState.thumbFlex = [0, null, null]

  const centre = targetHit.centre || targetHit.point
  const { A, N, F, palmIn } = buildCylinderFrame(targetHit)
  const stopPlanes = targetHit.stopPlanes || (targetHit.rootPlane ? [targetHit.rootPlane] : [])
  const wallsPen = (pt, rPad) => {
    let sum = 0
    for (let i = 0; i < stopPlanes.length; i++) {
      sum += wallBarrierPenalty(pt, stopPlanes[i], rPad)
    }
    return sum
  }
  const clampAxByWalls = (axVal, rPad) => {
    let out = axVal
    for (let i = 0; i < stopPlanes.length; i++) {
      const w = stopPlanes[i]
      const aDot = A.dot(w.normal)
      if (Math.abs(aDot) < 0.25) continue
      const cH = signedHeightAboveWall(centre, w)
      const minDelta = (rPad + 0.001) - cH
      out = aDot > 0 ? Math.max(out, minDelta / aDot) : Math.min(out, minDelta / aDot)
    }
    return out
  }

  const baseRadius = clamp(targetHit.radius ?? 0.020, 0.010, 0.095)
  const targetObj = targetHit.target || null
  const effRadiusAt = pt => targetObj ? ellipticalEffectiveRadius(targetObj, pt.x, pt.y, pt.z, centre) : baseRadius
  const cx = centre.x, cy = centre.y, cz = centre.z
  const ax = A.x, ay = A.y, az = A.z

  const fingerHinge = computeFingerHinge(handState, palmIn)
  const aAligned = A.clone()
  if (aAligned.dot(fingerHinge) < 0) aAligned.negate()

  const chains = handState.rig.chains
  const fMaxFlex = [1.48, 1.76, 1.32]
  const ulnarMaxFlex = [1.56, 1.82, 1.38]
  const rRatio = clamp(0.020 / Math.max(baseRadius, 0.012), 0.62, 1.32)
  const _pt = new Vec3()
  const _pt2 = new Vec3()
  const _mid = new Vec3()

  // Pass 1: 4 fingers sequential circle-chord polygon wrap
  for (let di = 1; di <= 4; di++) {
    const chain = chains[di]
    const mats = handState.matrices[chain.key]
    const { parts, radii } = chain

    // Gentle pinky palmar adduction toward ring knuckle
    if (di === 4) {
      const p0 = chain.start.clone().applyMat4(mats[0])
      const e0 = parts[0].clone().applyMat4(mats[0])
      const r0 = chains[3].start.clone().applyMat4(handState.matrices.ring[0])
      const pDir = e0.clone().sub(p0).normalize()
      const toRing = r0.clone().sub(p0).normalize()
      const refSign = new Vec3().crossVectors(pDir, toRing).dot(N) >= 0 ? 1 : -1
      const adAng = refSign * 0.14 * weight * clamp(closure, 0, 1)
      if (Math.abs(adAng) > 1e-4) {
        applyTurnAround(p0, new Quat().setFromAxisAngle(N, adAng), mats, 0)
      }
    }

    const aBlend = [0, 0.45, 0.38, 0.55, 0.78][di]
    const dHinge = fingerHinge.clone().scale(1 - aBlend).addScaled(aAligned, aBlend).normalize()
    const rawArcScale = [1.0, 1.00, 1.03, 1.10, 1.24][di]
    const largeBlend = clamp((baseRadius - 0.026) / 0.016, 0, 1)
    const digitArcScale = rawArcScale * (1 - largeBlend) + 1.0 * largeBlend
    // Large-radius C-clamp adaptation: reduce wrap arc slightly for thick limbs (R > 32mm)
    const cClampScale = baseRadius > 0.032 ? clamp(1 - (baseRadius - 0.032) * 4.5, 0.65, 1.0) : 1.0
    const curlScale = clamp(fingerCurl * closure * digitArcScale * cClampScale, 0.42, 1.18)
    const padMult = di === 4 ? 1.00 : 1.02
    const maxArr = di >= 3 ? ulnarMaxFlex : fMaxFlex
    let prevAng = null

    for (let j = 0; j < 3; j++) {
      const pv = j ? parts[j - 1].clone().applyMat4(mats[j - 1]) : chain.start.clone().applyMat4(mats[0])
      const ec = parts[j].clone().applyMat4(mats[j])
      const v0x = ec.x - pv.x, v0y = ec.y - pv.y, v0z = ec.z - pv.z
      const segLen = Math.hypot(v0x, v0y, v0z)
      const localR = effRadiusAt(ec)
      const rMidFloor = localR + radii[j] * (padMult * 1.00)
      const rEndGoal = Math.hypot(rMidFloor, segLen * 0.36)
      const rEndMin = localR + radii[j] * Math.max(1.02, padMult)

      const rel = pv.clone().sub(centre)
      const pvN = rel.dot(N)
      const pvF = rel.dot(F)
      const pvDist = Math.hypot(pvN, pvF)
      const rGoalW = (j === 1 && pvDist > rEndGoal + 0.012) ? 1.35 : 2.0
      const pvAngRaw = Math.atan2(pvF, pvN)
      const pvAng = pvAngRaw < -0.5 ? pvAngRaw + Math.PI * 2 : pvAngRaw
      const chordStep = 2 * Math.asin(clamp(segLen / (2 * rEndGoal), 0.14, 0.96))

      let targetAng
      if (j === 0) {
        const startAng = clamp(pvAng, -0.35, 1.35)
        targetAng = clamp(Math.max(0.50, startAng) + chordStep * curlScale, 0.95, 1.85)
      } else if (j === 1) {
        targetAng = clamp(Math.max(pvAng, prevAng - 0.35) + chordStep * curlScale, 1.65, 2.68)
      } else {
        targetAng = clamp(Math.max(pvAng, prevAng - 0.30) + chordStep * curlScale, 2.25, 3.35)
      }
      prevAng = targetAng

      const axOff = ec.clone().sub(centre).dot(A)
      const target = centre.clone()
        .addScaled(N, rEndGoal * Math.cos(targetAng))
        .addScaled(F, rEndGoal * Math.sin(targetAng))
        .addScaled(A, axOff)

      const midA = j === 0 ? 0.24 : 0.38
      const midB = 1 - midA
      const lo = j === 0 && baseRadius > 0.028 ? -0.24 : 0.0
      const hi = maxArr[j]
      const span = hi - lo
      const fKey = `${di}_${j}`
      const prevF = tState ? tState.fingerFlex[fKey] : undefined
      const hasPrevF = Number.isFinite(prevF)

      const evalFinger = ang => {
        rotatePointAroundAxis(pv, v0x, v0y, v0z, dHinge.x, dHinge.y, dHinge.z, ang, _pt)
        const rLoc = effRadiusAt(_pt)
        const rMinLoc = rLoc + radii[j] * Math.max(1.02, padMult)
        const rMidLoc = rLoc + radii[j] * (padMult * 1.00)
        const dist = cylinderRadial(_pt.x, _pt.y, _pt.z, cx, cy, cz, ax, ay, az).dist
        _mid.set(pv.x * midA + _pt.x * midB, pv.y * midA + _pt.y * midB, pv.z * midA + _pt.z * midB)
        const midDist = cylinderRadial(_mid.x, _mid.y, _mid.z, cx, cy, cz, ax, ay, az).dist
        const pen = softSkinBarrier(rMinLoc - dist, barrierMode) +
          softSkinBarrier(rMidLoc - midDist, barrierMode) +
          wallsPen(_pt, radii[j]) * 0.25
        let lookAhead = 0
        if (j === 0) {
          for (const lf of [0.65, 1.25]) {
            const lx = _pt.x + (_pt.x - pv.x) * lf
            const ly = _pt.y + (_pt.y - pv.y) * lf
            const lz = _pt.z + (_pt.z - pv.z) * lf
            const ld = cylinderRadial(lx, ly, lz, cx, cy, cz, ax, ay, az).dist
            const req = effRadiusAt(_pt) + radii[1] * 1.02
            if (ld < req) lookAhead += softSkinBarrier(req - ld, barrierMode) * 0.65
          }
        } else if (j === 1) {
          const lx = _pt.x + (_pt.x - pv.x) * 0.78
          const ly = _pt.y + (_pt.y - pv.y) * 0.78
          const lz = _pt.z + (_pt.z - pv.z) * 0.78
          const ld = cylinderRadial(lx, ly, lz, cx, cy, cz, ax, ay, az).dist
          if (ld < rMidLoc) lookAhead = softSkinBarrier(rMidLoc - ld, barrierMode) * 0.65
        }
        const cont = hasPrevF ? 0.008 * (ang - prevF) * (ang - prevF) : 0
        return _pt.distanceTo(target) * 1.15 + Math.abs(dist - rEndGoal) * rGoalW + pen + lookAhead + cont
      }

      let bestAng = hasPrevF ? clamp(prevF, lo, hi) : 0
      let bestScore = Infinity
      const sLoF = hasPrevF ? Math.max(lo, prevF - 0.40) : lo
      const sHiF = hasPrevF ? Math.min(hi, prevF + 0.40) : hi
      const sSpanF = Math.max(1e-4, sHiF - sLoF)
      const nStepsF = hasPrevF ? 12 : 18
      for (let si = 0; si <= nStepsF; si++) {
        const ang = sLoF + sSpanF * (si / nStepsF)
        const sc = evalFinger(ang)
        if (sc < bestScore) { bestScore = sc; bestAng = ang }
      }
      let loR = Math.max(sLoF, bestAng - sSpanF / nStepsF)
      let hiR = Math.min(sHiF, bestAng + sSpanF / nStepsF)
      for (let ri = 0; ri < 4; ri++) {
        const m1 = loR + (hiR - loR) * 0.381966
        const m2 = loR + (hiR - loR) * 0.618034
        const s1 = evalFinger(m1)
        const s2 = evalFinger(m2)
        if (s1 < bestScore) { bestScore = s1; bestAng = m1 }
        if (s2 < bestScore) { bestScore = s2; bestAng = m2 }
        if (s1 < s2) hiR = m2
        else loR = m1
      }

      const rawStep = bestAng * weight
      const fRate = closure < 0.98 ? 8.5 : 6.5
      const step = tState ? smoothScalar(prevF, rawStep, tDt, fRate, 24.0) : rawStep
      if (tState) tState.fingerFlex[fKey] = step
      handState.appliedAngles[`f_${di}_${j}`] = step
      if (Math.abs(step) > 1e-4) {
        applyTurnAround(pv, new Quat().setFromAxisAngle(dHinge, step), mats, j)
      }
    }
  }

  // Pass 2: Handedness-invariant Thumb Solver (Stage A: 2-DOF CMC, Stage B: 1-DOF MCP/IP, Stage C: pad roll)
  const thumbChain = chains[0]
  const tMats = handState.matrices.thumb
  const { parts, radii } = thumbChain

  if (legacyThumb) {
    // Legacy ablation baseline: fixed 1-DOF CMC cap at 0.18 rad (~10 deg), no CMC pronation
    const p0 = thumbChain.start.clone().applyMat4(tMats[0])
    const step0 = 0.18 * weight
    applyTurnAround(p0, new Quat().setFromAxisAngle(fingerHinge, step0), tMats, 0)
    handState.appliedAngles.t_opp = step0
    handState.appliedAngles.t_pron = 0
    for (let j = 1; j < 3; j++) {
      const pv = parts[j - 1].clone().applyMat4(tMats[j - 1])
      const step = 0.25 * weight
      applyTurnAround(pv, new Quat().setFromAxisAngle(fingerHinge, step), tMats, j)
      handState.appliedAngles[`t_${j}`] = step
    }
    return handState
  }

  const idxCh = chains[1]
  const pnkCh = chains[4]
  const idxKAx = idxCh.start.clone().applyMat4(handState.matrices.index[0]).sub(centre).dot(A)
  const pnkKAx = pnkCh.start.clone().applyMat4(handState.matrices.pinky[0]).sub(centre).dot(A)
  const radialAxSign = idxKAx >= pnkKAx ? 1 : -1
  const idxPipAx = idxCh.parts[0].clone().applyMat4(handState.matrices.index[0]).sub(centre).dot(A)
  const idxTipAx = idxCh.parts[2].clone().applyMat4(handState.matrices.index[2]).sub(centre).dot(A)

  const idxKLive = idxCh.start.clone().applyMat4(handState.palmMat)
  const pnkKLive = pnkCh.start.clone().applyMat4(handState.palmMat)
  const radLive = idxKLive.clone().sub(pnkKLive)
  radLive.addScaled(N, -radLive.dot(N))
  if (radLive.lengthSq() < 1e-8) radLive.copy(A).scale(radialAxSign)
  radLive.normalize()
  const nail0 = radLive.clone().scale(0.85).addScaled(N, 0.52).normalize()
  const pad0 = nail0.clone().negate()
  const qThumb0Inv = new Quat().setFromMat4(tMats[0]).invert()
  const padLocal = pad0.clone().applyQuat(qThumb0Inv).normalize()
  const nailLocal = nail0.clone().applyQuat(qThumb0Inv).normalize()

  // Stage A: 2-DOF CMC Opposition (abduction + pronation roll)
  const p0 = thumbChain.start.clone().applyMat4(tMats[0])
  const e0 = parts[0].clone().applyMat4(tMats[0])
  const e1 = parts[1].clone().applyMat4(tMats[0])
  const v0xA = e0.x - p0.x, v0yA = e0.y - p0.y, v0zA = e0.z - p0.z
  const v1xA = e1.x - p0.x, v1yA = e1.y - p0.y, v1zA = e1.z - p0.z
  const segLen0 = Math.hypot(v0xA, v0yA, v0zA)
  const thumbR0 = targetObj ? Math.max(targetObj.radiusX, targetObj.radiusY) : baseRadius
  const thumbCClamp = thumbR0 > 0.028 ? clamp(0.026 / thumbR0, 0.50, 1.0) : 1.0
  const rMid0 = thumbR0 + radii[0] * 1.00
  const rEnd0 = Math.hypot(rMid0, segLen0 * 0.36)
  const rEndMin0 = thumbR0 + radii[0] * 1.02
  const rEndMin1 = thumbR0 + radii[1] * 1.00
  const thetaCmc = clamp(1.24 * thumbOpp * clamp(rRatio, 0.88, 1.12) * thumbCClamp, 0.52, 1.44)
  const p0Ax = p0.clone().sub(centre).dot(A)
  const dAxToIdx = (idxPipAx - p0Ax) * radialAxSign
  const axSpan = clamp(dAxToIdx * 0.72 + 0.004, 0.008, 0.036)
  const axCmc = clampAxByWalls(clamp(p0Ax + radialAxSign * axSpan, -0.052, 0.052), radii[0])
  const cmcTarget = centre.clone()
    .addScaled(N, rEnd0 * Math.cos(thetaCmc))
    .addScaled(F, -rEnd0 * Math.sin(thetaCmc))
    .addScaled(A, axCmc)

  const mcDir = e0.clone().sub(p0).normalize()
  const goalDir = cmcTarget.clone().sub(p0).normalize()
  const oppAxis = new Vec3().crossVectors(mcDir, goalDir)
  if (oppAxis.lengthSq() > 1e-6) {
    oppAxis.normalize()
    const rawOppAng = Math.acos(clamp(mcDir.dot(goalDir), -1, 1))
    const hi = Math.min(rawOppAng * 1.10, clamp(1.85 * thumbOpp, 0.45, 2.05)) * clamp(closure, 0.15, 1.10)
    const prevOpp = tState ? tState.thumbOpp : undefined
    const hasPrevOpp = Number.isFinite(prevOpp)

    const evalOpp = ang => {
      rotatePointAroundAxis(p0, v0xA, v0yA, v0zA, oppAxis.x, oppAxis.y, oppAxis.z, ang, _pt)
      const r0Loc = effRadiusAt(_pt)
      const dist = cylinderRadial(_pt.x, _pt.y, _pt.z, cx, cy, cz, ax, ay, az).dist
      const fSide = (_pt.x - cx) * F.x + (_pt.y - cy) * F.y + (_pt.z - cz) * F.z
      _mid.set(p0.x * 0.25 + _pt.x * 0.75, p0.y * 0.25 + _pt.y * 0.75, p0.z * 0.25 + _pt.z * 0.75)
      const midDist = cylinderRadial(_mid.x, _mid.y, _mid.z, cx, cy, cz, ax, ay, az).dist
      rotatePointAroundAxis(p0, v1xA, v1yA, v1zA, oppAxis.x, oppAxis.y, oppAxis.z, ang, _pt2)
      const r1Loc = effRadiusAt(_pt2)
      const e1Dist = cylinderRadial(_pt2.x, _pt2.y, _pt2.z, cx, cy, cz, ax, ay, az).dist
      const pen = softSkinBarrier((r0Loc + radii[0] * 1.02) - dist, barrierMode) +
        softSkinBarrier((r0Loc + radii[0] * 1.00) - midDist, barrierMode) +
        softSkinBarrier((r1Loc + radii[1] * 1.00) - e1Dist, barrierMode) * 0.85 +
        wallsPen(_pt, radii[0]) * 0.25 +
        wallsPen(_pt2, radii[1]) * 0.20
      const wrongSide = fSide > 0.002 ? fSide * 18 : 0
      const cont = hasPrevOpp ? 0.065 * (ang - prevOpp) * (ang - prevOpp) : 0
      return _pt.distanceTo(cmcTarget) * 2.2 + Math.abs(dist - rEnd0) * 1.2 + pen + wrongSide + cont
    }

    let bestAng = hasPrevOpp ? clamp(prevOpp, 0, hi) : 0
    let bestScore = Infinity
    const sLoO = hasPrevOpp ? Math.max(0, prevOpp - 0.35) : 0
    const sHiO = hasPrevOpp ? Math.min(hi, prevOpp + 0.35) : hi
    const sSpanO = Math.max(1e-4, sHiO - sLoO)
    const nStepsO = hasPrevOpp ? 14 : 24
    for (let si = 0; si <= nStepsO; si++) {
      const ang = sLoO + sSpanO * (si / nStepsO)
      const sc = evalOpp(ang)
      if (sc < bestScore) { bestScore = sc; bestAng = ang }
    }
    let loO = Math.max(sLoO, bestAng - sSpanO / nStepsO)
    let hiO = Math.min(sHiO, bestAng + sSpanO / nStepsO)
    for (let ri = 0; ri < 4; ri++) {
      const m1 = loO + (hiO - loO) * 0.381966
      const m2 = loO + (hiO - loO) * 0.618034
      const s1 = evalOpp(m1), s2 = evalOpp(m2)
      if (s1 < bestScore) { bestScore = s1; bestAng = m1 }
      if (s2 < bestScore) { bestScore = s2; bestAng = m2 }
      if (s1 < s2) hiO = m2
      else loO = m1
    }

    const rawStepOpp = bestAng * weight
    const stepOpp = tState ? smoothScalar(prevOpp, rawStepOpp, tDt, 4.2, 24.0) : rawStepOpp
    if (tState) tState.thumbOpp = stepOpp
    handState.appliedAngles.t_opp = stepOpp
    if (Math.abs(stepOpp) > 1e-4) {
      applyTurnAround(p0, new Quat().setFromAxisAngle(oppAxis, stepOpp), tMats, 0)
    }
  }

  // CMC pronation roll about live metacarpal axis
  const e0Live = parts[0].clone().applyMat4(tMats[0])
  const mcLive = e0Live.clone().sub(p0).normalize()
  const qM0 = new Quat().setFromMat4(tMats[0])
  const padPerp = padLocal.clone().applyQuat(qM0)
  padPerp.addScaled(mcLive, -padPerp.dot(mcLive))
  const e0Ax = e0Live.clone().sub(centre).dot(A)
  const toAxis = centre.clone().addScaled(A, e0Ax + radialAxSign * 0.006).sub(e0Live)
  if (toAxis.lengthSq() > 1e-8) toAxis.normalize()
  const padGoal = palmIn.clone().scale(0.85).addScaled(toAxis, 0.35).normalize()
  padGoal.addScaled(mcLive, -padGoal.dot(mcLive))
  let rawPron = 0
  if (padPerp.lengthSq() > 1e-8 && padGoal.lengthSq() > 1e-8) {
    padPerp.normalize()
    padGoal.normalize()
    const ang = Math.atan2(
      new Vec3().crossVectors(padPerp, padGoal).dot(mcLive),
      clamp(padPerp.dot(padGoal), -1, 1)
    )
    rawPron = clamp(ang, -0.85, 0.85) * thumbOpp * weight * clamp(closure, 0, 1)
  }
  const pronStep = tState ? smoothScalar(tState.thumbPron, rawPron, tDt, 1.8, 8.0) : rawPron
  if (tState) tState.thumbPron = pronStep
  handState.appliedAngles.t_pron = pronStep
  if (Math.abs(pronStep) > 1e-4) {
    applyTurnAround(p0, new Quat().setFromAxisAngle(mcLive, pronStep), tMats, 0)
  }

  // Stage B: 1-DOF Anatomical Flexion Hinge on MCP (j=1) & IP (j=2)
  const thumbMax = [1.85, 1.05, 1.12]
  let prevThumbNeg = null
  for (let j = 1; j < 3; j++) {
    const pv = parts[j - 1].clone().applyMat4(tMats[j - 1])
    const ec = parts[j].clone().applyMat4(tMats[j])
    const segDir = ec.clone().sub(pv).normalize()
    const v0x = ec.x - pv.x, v0y = ec.y - pv.y, v0z = ec.z - pv.z
    const segLen = Math.hypot(v0x, v0y, v0z)
    const rMidFloor = thumbR0 + radii[j] * 0.98
    const rEndGoal = Math.hypot(rMidFloor, segLen * 0.36)
    const rEndMin = thumbR0 + radii[j] * 1.02
    const rel = pv.clone().sub(centre)
    const pvAx = rel.dot(A), pvN = rel.dot(N), pvF = rel.dot(F)
    const chordStep = 2 * Math.asin(clamp(segLen / (2 * rEndGoal), 0.14, 0.96))

    let targetNeg
    const cScale = clamp(closure, 0, 1)
    if (j === 1) {
      const pvNegRaw = Math.atan2(-pvF, pvN)
      const baseNeg = clamp(pvNegRaw < 0 ? (pvN < 0 ? Math.PI : 0.65) : pvNegRaw, 0.30, 2.25)
      targetNeg = clamp(baseNeg + chordStep * clamp(thumbCurl * cScale * 0.96 * thumbCClamp, 0.05, 1.18), 0.35 + 0.55 * cScale, 2.48)
    } else {
      targetNeg = clamp(prevThumbNeg + chordStep * clamp(thumbCurl * cScale * 1.00 * thumbCClamp, 0.05, 1.18), 0.45 + 0.85 * cScale, 3.15)
    }
    prevThumbNeg = targetNeg
    const natAx = pvAx + segDir.dot(A) * segLen * 0.85
    const guideAx = clamp(idxTipAx + radialAxSign * 0.004, -0.060, 0.060)
    const axGoal = clampAxByWalls(clamp(natAx * 0.75 + guideAx * 0.25, -0.060, 0.060), radii[j])
    const tGoal = centre.clone()
      .addScaled(N, rEndGoal * Math.cos(targetNeg))
      .addScaled(F, -rEndGoal * Math.sin(targetNeg))
      .addScaled(A, axGoal)

    const toTarget = tGoal.clone().sub(pv).normalize()
    const qJ = new Quat().setFromMat4(tMats[j])
    const padLive = padLocal.clone().applyQuat(qJ)
    const anatHinge = new Vec3().crossVectors(segDir, padLive)
    if (anatHinge.lengthSq() > 1e-6) anatHinge.normalize()
    else anatHinge.copy(A)
    const geoHinge = new Vec3().crossVectors(segDir, toTarget)
    if (geoHinge.lengthSq() > 1e-6) geoHinge.normalize()
    else geoHinge.copy(anatHinge)
    const tHinge = anatHinge.clone()
    if (j === 1) {
      const gBlend = 0.12 * smootherstep(anatHinge.dot(geoHinge), 0.35, 0.75)
      if (gBlend > 1e-4) tHinge.scale(1 - gBlend).addScaled(geoHinge, gBlend).normalize()
    }

    const loSearch = j === 1 ? -0.32 : -0.28
    const hi = thumbMax[j]
    const span = hi - loSearch
    const prevT = tState ? tState.thumbFlex[j] : undefined
    const hasPrevT = Number.isFinite(prevT)

    const evalThumb = ang => {
      rotatePointAroundAxis(pv, v0x, v0y, v0z, tHinge.x, tHinge.y, tHinge.z, ang, _pt)
      const rLoc = effRadiusAt(_pt)
      const dist = cylinderRadial(_pt.x, _pt.y, _pt.z, cx, cy, cz, ax, ay, az).dist
      const fSide = (_pt.x - cx) * F.x + (_pt.y - cy) * F.y + (_pt.z - cz) * F.z
      _mid.set(pv.x * 0.35 + _pt.x * 0.65, pv.y * 0.35 + _pt.y * 0.65, pv.z * 0.35 + _pt.z * 0.65)
      const midDist = cylinderRadial(_mid.x, _mid.y, _mid.z, cx, cy, cz, ax, ay, az).dist
      const pen = softSkinBarrier((rLoc + radii[j] * 1.04) - dist, barrierMode) +
        softSkinBarrier((rLoc + radii[j] * 1.00) - midDist, barrierMode) +
        wallsPen(_pt, radii[j]) * 0.25
      let lookAhead = 0
      if (j === 1) {
        const lx = _pt.x + (_pt.x - pv.x) * 0.72
        const ly = _pt.y + (_pt.y - pv.y) * 0.72
        const lz = _pt.z + (_pt.z - pv.z) * 0.72
        const ld = cylinderRadial(lx, ly, lz, cx, cy, cz, ax, ay, az).dist
        const req = rLoc + radii[2] * 1.02
        if (ld < req) lookAhead = (req - ld) * 180
      }
      const wrongSide = j === 1 ? (fSide > 0.001 ? fSide * 24 : 0) : (fSide > 0.012 ? fSide * 24 : 0)
      const cont = hasPrevT ? 0.065 * (ang - prevT) * (ang - prevT) : 0
      return _pt.distanceTo(tGoal) * 2.0 + Math.abs(dist - rEndGoal) * 1.6 + pen + lookAhead + wrongSide + cont
    }

    let bestAng = hasPrevT ? clamp(prevT, loSearch, hi) : 0
    let bestScore = Infinity
    const sLoT = hasPrevT ? Math.max(loSearch, prevT - 0.38) : loSearch
    const sHiT = hasPrevT ? Math.min(hi, prevT + 0.38) : hi
    const sSpanT = Math.max(1e-4, sHiT - sLoT)
    const nStepsT = hasPrevT ? 14 : 20
    for (let si = 0; si <= nStepsT; si++) {
      const ang = sLoT + sSpanT * (si / nStepsT)
      const sc = evalThumb(ang)
      if (sc < bestScore) { bestScore = sc; bestAng = ang }
    }
    // Escape hatch: if fast APPROACH closure pushed the thumb inside the cylinder outside the
    // local trust window, widen immediately to the full anatomical flexion span!
    if (hasPrevT && bestScore > 2.5) {
      for (let si = 0; si <= 20; si++) {
        const ang = loSearch + span * (si / 20)
        const sc = evalThumb(ang)
        if (sc < bestScore) { bestScore = sc; bestAng = ang }
      }
    }
    let loR = Math.max(sLoT, bestAng - sSpanT / nStepsT)
    let hiR = Math.min(sHiT, bestAng + sSpanT / nStepsT)
    for (let ri = 0; ri < 4; ri++) {
      const m1 = loR + (hiR - loR) * 0.381966
      const m2 = loR + (hiR - loR) * 0.618034
      const s1 = evalThumb(m1), s2 = evalThumb(m2)
      if (s1 < bestScore) { bestScore = s1; bestAng = m1 }
      if (s2 < bestScore) { bestScore = s2; bestAng = m2 }
      if (s1 < s2) hiR = m2
      else loR = m1
    }

    const rawStep = bestAng * weight * clamp(closure, 0.0, 1.0)
    const rateLim = closure < 0.98 ? 6.5 : (j === 1 ? 4.4 : 4.8)
    const step = tState ? smoothScalar(prevT, rawStep, tDt, rateLim, 26.0) : rawStep
    if (tState) tState.thumbFlex[j] = step
    handState.appliedAngles[`t_${j}`] = step
    if (Math.abs(step) > 1e-4) {
      applyTurnAround(pv, new Quat().setFromAxisAngle(tHinge, step), tMats, j)
    }
  }

  // Stage C: Oblique distal thumb pad polish (<= 12.5 deg, zero position shift)
  const pDip = parts[1].clone().applyMat4(tMats[1])
  const pTip = parts[2].clone().applyMat4(tMats[2])
  const seg2 = pTip.clone().sub(pDip)
  if (seg2.lengthSq() > 1e-8) {
    seg2.normalize()
    const outDir = pTip.clone().sub(centre)
    outDir.addScaled(A, -outDir.dot(A)).addScaled(seg2, -outDir.dot(seg2))
    const radAxDir = A.clone().scale(radialAxSign)
    radAxDir.addScaled(seg2, -radAxDir.dot(seg2))
    if (outDir.lengthSq() > 1e-8 && radAxDir.lengthSq() > 1e-8) {
      outDir.normalize()
      radAxDir.normalize()
      const obliq = clamp((38 + (baseRadius - 0.018) * 900 + (1 - clamp(closure, 0, 1)) * 12) * Math.PI / 180, 32 * Math.PI / 180, 52 * Math.PI / 180)
      const goalNail = outDir.scale(Math.cos(obliq)).addScaled(radAxDir, Math.sin(obliq)).normalize()
      const qTip = new Quat().setFromMat4(tMats[2])
      const curNail = nailLocal.clone().applyQuat(qTip)
      curNail.addScaled(seg2, -curNail.dot(seg2))
      if (curNail.lengthSq() > 1e-8) {
        curNail.normalize()
        const rollErr = Math.atan2(
          new Vec3().crossVectors(curNail, goalNail).dot(seg2),
          clamp(curNail.dot(goalNail), -1, 1)
        )
        const rawFix = clamp(rollErr * 0.55, -0.22, 0.22) * weight * clamp(closure, 0, 1)
        const fixRoll = tState ? smoothScalar(tState.thumbRoll, rawFix, tDt, 2.0, 8.0) : rawFix
        if (tState) tState.thumbRoll = fixRoll
        handState.appliedAngles.t_roll = fixRoll
        if (Math.abs(fixRoll) > 1e-4) {
          applyTurnAround(pDip, new Quat().setFromAxisAngle(seg2, fixRoll), tMats, 2)
        }
      }
    }
  }

  return handState
}

/**
 * Measure exact per-digit radial clearance, penetration depth, and 360-degree
 * cross-section enclosure coverage.
 */
export function analyzeCylinderGrip(handState, targetHit) {
  const centre = targetHit.centre || targetHit.point
  const { A, N, F } = buildCylinderFrame(targetHit)
  const baseR = targetHit.radius ?? 0.020
  const targetObj = targetHit.target || null
  const polarAngles = [0]
  let maxClipMm = 0
  let gapSum = 0
  let gapCount = 0
  let thumbTipClearMm = 0
  let thumbTipPolarDeg = 0

  for (const chain of handState.rig.chains) {
    const mats = handState.matrices[chain.key]
    for (let j = 0; j < 3; j++) {
      const p = chain.parts[j].clone().applyMat4(mats[j])
      const rel = p.clone().sub(centre)
      const axM = rel.dot(A)
      const perp = rel.clone().addScaled(A, -axM)
      const rM = perp.length()
      const R = targetObj ? ellipticalEffectiveRadius(targetObj, p.x, p.y, p.z, centre) : baseR
      const clearMm = (rM - (R + chain.radii[j])) * 1000
      const polarDeg = radToDeg(Math.atan2(perp.dot(F), perp.dot(N)))
      if (clearMm < -maxClipMm) maxClipMm = -clearMm
      polarAngles.push(polarDeg)
      if (j === 2) {
        gapSum += Math.abs(clearMm)
        gapCount++
        if (chain.thumb) {
          thumbTipClearMm = clearMm
          thumbTipPolarDeg = polarDeg
        }
      }
    }
  }

  const sorted = polarAngles.map(a => (a + 360) % 360).sort((a, b) => a - b)
  let largestGap = 0
  for (let i = 0; i < sorted.length; i++) {
    const next = i + 1 < sorted.length ? sorted[i + 1] : sorted[0] + 360
    largestGap = Math.max(largestGap, next - sorted[i])
  }
  const enclosureDeg = Math.max(0, 360 - largestGap)

  return {
    enclosureDeg: Math.round(enclosureDeg),
    maxClipMm: +maxClipMm.toFixed(2),
    meanGapMm: +(gapCount ? gapSum / gapCount : 0).toFixed(2),
    thumbTipClearMm: +thumbTipClearMm.toFixed(2),
    thumbTipPolarDeg: +thumbTipPolarDeg.toFixed(1)
  }
}

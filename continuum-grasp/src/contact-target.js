/**
 * Universal ContactTarget & BoundaryWall geometry primitives, dynamic safe
 * slide-range computation, and a zero-asset compliant elastic tube simulator.
 *
 * Covers rigid handrails with post stops, anatomical limbs (forearm, upper arm
 * with axilla stop, calf, thigh, neck with chin/clavicle stops), curved dome
 * surfaces (head pat, soft cushion cupping), and bilateral hand-holding anchors.
 */

import {
  Vec3,
  Quat,
  clamp,
  lerp,
  smootherstep,
  softClamp,
  degToRad,
  radToDeg,
  buildOrthonormalBasis,
  closestPointsSegments3D
} from './math.js'

export const CONTACT_PRIMITIVES = Object.freeze({
  CYLINDER: 'cylinder',
  ELLIPTICAL_CYLINDER: 'elliptical_cylinder',
  DOME: 'dome',
  BILATERAL_HAND: 'bilateral_hand'
})

/**
 * Create a half-space stop plane (e.g., handrail post, shoulder/axilla wall,
 * chin/clavicle plane, or support surface). Valid free space satisfies:
 *   (p - point) . normal >= 0
 */
export function createBoundaryWall({
  point,
  normal,
  stiffness = 1.0,
  margin = 0.003,
  label = 'wall'
}) {
  return {
    point: point.clone(),
    normal: normal.clone().normalize(),
    stiffness: clamp(stiffness, 0.1, 4.0),
    margin: Math.max(0, margin),
    label
  }
}

export function signedHeightAboveWall(pt, wall) {
  return (
    (pt.x - wall.point.x) * wall.normal.x +
    (pt.y - wall.point.y) * wall.normal.y +
    (pt.z - wall.point.z) * wall.normal.z
  )
}

/**
 * Smooth quadratic barrier penalty against penetrating a BoundaryWall.
 * Matches the continuous skin-contact penalty: def * (45 + 48000 * def).
 */
export function wallBarrierPenalty(pt, wall, rPad = 0.007) {
  if (!wall) return 0
  const h = signedHeightAboveWall(pt, wall)
  const def = (rPad - wall.margin) - h
  return def > 0 ? wall.stiffness * def * (45 + def * 48000) : 0
}

/**
 * Cylindrical ContactTarget (handrail, pole, elastic rod, tool handle).
 */
export function createCylinderTarget({
  root,
  tip,
  radius = 0.020,
  stiffness = 1.0,
  fixed = true,
  stopPlanes = [],
  uSafeDefault = [0.12, 0.88],
  label = 'cylinder'
}) {
  const axis = tip.clone().sub(root)
  const length = Math.max(0.04, axis.length())
  axis.scale(1 / length)
  const { U, V } = buildOrthonormalBasis(axis)
  return {
    primitive: CONTACT_PRIMITIVES.CYLINDER,
    label,
    root: root.clone(),
    tip: tip.clone(),
    axis,
    axisU: U,
    axisV: V,
    length,
    radius: clamp(radius, 0.008, 0.095),
    radiusX: clamp(radius, 0.008, 0.095),
    radiusY: clamp(radius, 0.008, 0.095),
    stiffness: clamp(stiffness, 0.1, 4.0),
    fixed: Boolean(fixed),
    stopPlanes: stopPlanes.map(w => createBoundaryWall(w)),
    uSafeDefault: [clamp(uSafeDefault[0], 0, 1), clamp(uSafeDefault[1], 0, 1)],
    sample(u) {
      const uc = clamp(u, 0, 1)
      return {
        point: root.clone().lerp(tip, uc),
        axis: axis.clone(),
        radius: clamp(radius, 0.008, 0.095),
        radiusX: clamp(radius, 0.008, 0.095),
        radiusY: clamp(radius, 0.008, 0.095)
      }
    }
  }
}

/**
 * Elliptical-cylinder ContactTarget (wrist, forearm, upper arm, calf, thigh, neck).
 */
export function createEllipticalCylinderTarget({
  root,
  tip,
  radiusX = 0.032,
  radiusY = 0.026,
  upHint = new Vec3(0, 1, 0),
  stiffness = 0.85,
  fixed = false,
  stopPlanes = [],
  uSafeDefault = [0.15, 0.85],
  label = 'elliptical_limb'
}) {
  const axis = tip.clone().sub(root)
  const length = Math.max(0.04, axis.length())
  axis.scale(1 / length)
  const U = upHint.clone().addScaled(axis, -upHint.dot(axis))
  if (U.lengthSq() < 1e-6) U.copy(buildOrthonormalBasis(axis).U)
  else U.normalize()
  const V = new Vec3().crossVectors(axis, U).normalize()
  const rX = clamp(radiusX, 0.010, 0.110)
  const rY = clamp(radiusY, 0.010, 0.110)
  const rMean = 0.5 * (rX + rY)
  return {
    primitive: CONTACT_PRIMITIVES.ELLIPTICAL_CYLINDER,
    label,
    root: root.clone(),
    tip: tip.clone(),
    axis,
    axisU: U,
    axisV: V,
    length,
    radius: rMean,
    radiusX: rX,
    radiusY: rY,
    stiffness: clamp(stiffness, 0.1, 4.0),
    fixed: Boolean(fixed),
    stopPlanes: stopPlanes.map(w => createBoundaryWall(w)),
    uSafeDefault: [clamp(uSafeDefault[0], 0, 1), clamp(uSafeDefault[1], 0, 1)],
    sample(u) {
      const uc = clamp(u, 0, 1)
      return {
        point: root.clone().lerp(tip, uc),
        axis: axis.clone(),
        radius: rMean,
        radiusX: rX,
        radiusY: rY
      }
    }
  }
}

/**
 * Curved Dome ContactTarget (head pat, spherical cushion cupping, rounded handle).
 * Supports optional attached barrel/neck segment for combined capsule+barrel SDF.
 */
export function createDomeTarget({
  center,
  apex = null,
  normal = new Vec3(0, 1, 0),
  radius = 0.085,
  softness = 0.25,
  surfaceOffset = 0.004,
  mode = 'pat',
  squeezeStrength = 0.35,
  barrelRoot = null,
  barrelRadius = null,
  upHint = new Vec3(0, 1, 0),
  label = 'dome'
}) {
  const nrm = normal.clone().normalize()
  const r = clamp(radius, 0.014, 0.180)
  const apx = apex ? apex.clone() : center.clone().addScaled(nrm, r)
  const across = new Vec3().crossVectors(upHint, nrm)
  if (across.lengthSq() < 1e-4) across.set(1, 0, 0).addScaled(nrm, -nrm.x)
  across.normalize()
  const vertical = new Vec3().crossVectors(nrm, across).normalize()
  return {
    primitive: CONTACT_PRIMITIVES.DOME,
    label,
    center: center.clone(),
    apex: apx,
    normal: nrm,
    axis: nrm.clone(),
    across,
    vertical,
    radius: r,
    softness: clamp(softness, 0, 1),
    surfaceOffset: Math.max(0, surfaceOffset),
    mode,
    squeezeStrength: clamp(squeezeStrength, 0, 1),
    barrelRoot: barrelRoot ? barrelRoot.clone() : null,
    barrelRadius: barrelRadius ? clamp(barrelRadius, 0.010, r) : r * 0.88
  }
}

/**
 * Bilateral Hand ContactTarget descriptor for symmetric two-actor hand-holding
 * and finger interlocking.
 */
export function createBilateralHandTarget({
  midpointWorld,
  holdAxis = new Vec3(0, 1, 0),
  palmNormalA = new Vec3(1, 0, 0),
  palmWidth = 0.078,
  palmThickness = 0.024,
  interlock = false,
  staggerStepM = 0.011,
  pullStiffness = 0.65,
  label = 'bilateral_hand'
}) {
  const nA = palmNormalA.clone().normalize()
  const ax = holdAxis.clone().addScaled(nA, -holdAxis.dot(nA))
  if (ax.lengthSq() < 1e-6) ax.copy(buildOrthonormalBasis(nA).U)
  else ax.normalize()
  return {
    primitive: CONTACT_PRIMITIVES.BILATERAL_HAND,
    label,
    midpointWorld: midpointWorld.clone(),
    holdAxis: ax,
    palmNormalA: nA,
    palmNormalB: nA.clone().negate(),
    palmWidth: clamp(palmWidth, 0.055, 0.110),
    palmThickness: clamp(palmThickness, 0.014, 0.036),
    interlock: Boolean(interlock),
    staggerStepM: clamp(staggerStepM, 0.006, 0.018),
    pullStiffness: clamp(pullStiffness, 0.1, 1.5)
  }
}

/**
 * Radial distance from point p to an infinite cylinder centerline (centre, axis).
 */
export function cylinderRadial(px, py, pz, cx, cy, cz, ax, ay, az) {
  const dx = px - cx
  const dy = py - cy
  const dz = pz - cz
  const proj = dx * ax + dy * ay + dz * az
  const rx = dx - ax * proj
  const ry = dy - ay * proj
  const rz = dz - az * proj
  return { dist: Math.hypot(rx, ry, rz), proj }
}

/**
 * Effective radial radius along cross-section direction (rx, ry) for elliptical cylinders.
 */
export function ellipticalEffectiveRadius(target, px, py, pz, centre = target.root) {
  if (target.primitive !== CONTACT_PRIMITIVES.ELLIPTICAL_CYLINDER) {
    return target.radius
  }
  const dx = px - centre.x
  const dy = py - centre.y
  const dz = pz - centre.z
  const u = dx * target.axisU.x + dy * target.axisU.y + dz * target.axisU.z
  const v = dx * target.axisV.x + dy * target.axisV.y + dz * target.axisV.z
  const mag = Math.hypot(u, v)
  if (mag < 1e-8) return target.radius
  const cu = u / mag
  const cv = v / mag
  const invR = Math.hypot(cu / target.radiusX, cv / target.radiusY)
  return invR > 1e-8 ? 1 / invR : target.radius
}

/**
 * Signed distance from point (px, py, pz) to a Dome (plus optional attached support barrel).
 */
export function domeSDF(px, py, pz, dome) {
  const rEff = dome.radius + dome.surfaceOffset
  const dSphere = Math.hypot(
    px - dome.center.x,
    py - dome.center.y,
    pz - dome.center.z
  ) - rEff

  if (!dome.barrelRoot) return dSphere

  const ca = dome.barrelRoot
  const cb = dome.center
  const abx = cb.x - ca.x, aby = cb.y - ca.y, abz = cb.z - ca.z
  const abL2 = abx * abx + aby * aby + abz * abz
  const t = abL2 > 1e-8
    ? clamp(((px - ca.x) * abx + (py - ca.y) * aby + (pz - ca.z) * abz) / abL2, 0, 1)
    : 0
  const rLocal = lerp(dome.barrelRadius, rEff * 0.96, smootherstep(t, 0.72, 1.0))
  const dBarrel = Math.hypot(
    px - (ca.x + abx * t),
    py - (ca.y + aby * t),
    pz - (ca.z + abz * t)
  ) - rLocal
  return Math.min(dSphere, dBarrel)
}

/**
 * Dynamically project all BoundaryWalls onto a cylindrical/elliptical target centerline
 * to compute the guaranteed non-clipping slide interval [uMinSafe, uMaxSafe].
 *
 * Generalizes root/post/axilla/chin end-stops with hand span and thumb overhang clearances.
 */
export function computeSafeSlideRange(target, handSpanM = 0.062, thumbOverhangM = 0.014) {
  const L = Math.max(0.04, target.length || 0.15)
  const halfHand = 0.5 * handSpanM + thumbOverhangM
  let uLo = clamp(target.uSafeDefault?.[0] ?? 0.05, 0, 0.95)
  let uHi = clamp(target.uSafeDefault?.[1] ?? 0.95, 0.05, 1)

  const walls = target.stopPlanes || []
  for (let i = 0; i < walls.length; i++) {
    const w = walls[i]
    const aDot = target.axis.dot(w.normal)
    if (Math.abs(aDot) < 0.20) continue
    const hRoot = signedHeightAboveWall(target.root, w)
    // Free space requires: hRoot + (u * L) * aDot >= halfHand + w.margin
    const reqS = (halfHand + w.margin - hRoot) / aDot
    const uBound = reqS / L
    if (aDot > 0) {
      uLo = Math.max(uLo, uBound)
    } else {
      uHi = Math.min(uHi, uBound)
    }
  }

  if (uLo > uHi) {
    const mid = clamp(0.5 * (uLo + uHi), 0.05, 0.95)
    return { uMinSafe: mid, uMaxSafe: mid, spanM: 0, constrained: true }
  }
  return {
    uMinSafe: clamp(uLo, 0, 1),
    uMaxSafe: clamp(uHi, 0, 1),
    spanM: (uHi - uLo) * L,
    constrained: walls.length > 0
  }
}

/**
 * Smooth C1 soft-stop deceleration when sliding near [uMinSafe, uMaxSafe].
 */
export function applySoftStopSlide(uDesired, uMinSafe, uMaxSafe, softMarginU = 0.06) {
  const span = Math.max(0, uMaxSafe - uMinSafe)
  if (span <= 1e-4) return 0.5 * (uMinSafe + uMaxSafe)
  const knee = Math.min(softMarginU, span * 0.35)
  return clamp(softClamp(uDesired, uMinSafe, uMaxSafe, knee), uMinSafe, uMaxSafe)
}

/**
 * Zero-asset compliant elastic tube / rod simulator.
 * Distills the 80% base-pivot + 20% distributed constant-curvature arc model,
 * localized Gaussian radial compression rings (primary + optional secondary hand),
 * and Coulomb + viscous longitudinal surface traction.
 */
export function createCompliantTubeSim({
  root = new Vec3(0, 0.90, 0.08),
  restAxis = new Vec3(0, 0.28, 0.96).normalize(),
  restLength = 0.22,
  restRadius = 0.020,
  stiffness = 1.0,
  pitchMinDeg = -70,
  pitchMaxDeg = 75,
  yawLimitDeg = 65,
  pivotFrac = 0.80
} = {}) {
  const rAxis = restAxis.clone().normalize()
  const { U: axisU, V: axisV } = buildOrthonormalBasis(rAxis)
  const pMin = degToRad(pitchMinDeg)
  const pMax = degToRad(pitchMaxDeg)
  const yLim = degToRad(yawLimitDeg)
  const arcLen = 0.72 * restLength

  const state = {
    pitch: 0,
    yaw: 0,
    vPitch: 0,
    vYaw: 0,
    gripU: 0.5,
    squish: 0,
    vSquish: 0,
    traction: 0,
    vTraction: 0,
    gripU2: 0.75,
    squish2: 0,
    vSquish2: 0,
    traction2: 0,
    vTraction2: 0
  }

  function evalCenterline(s) {
    const theta = Math.hypot(state.pitch, state.yaw)
    if (theta < 1e-5) {
      return { point: root.clone().addScaled(rAxis, s), quat: new Quat() }
    }
    const k = new Vec3(
      state.yaw * axisV.x - state.pitch * axisU.x,
      state.yaw * axisV.y - state.pitch * axisU.y,
      state.yaw * axisV.z - state.pitch * axisU.z
    ).scale(1 / theta)
    const thetaPivot = theta * pivotFrac
    const thetaArc = theta - thetaPivot
    const e2 = new Vec3().crossVectors(k, rAxis)
    const sinP = Math.sin(thetaPivot)
    const cosP = Math.cos(thetaPivot)
    const baseAxis = rAxis.clone().scale(cosP).addScaled(e2, sinP)
    const baseE2 = rAxis.clone().scale(-sinP).addScaled(e2, cosP)

    const d = Math.min(s, arcLen)
    const tail = s - d
    const beta = thetaArc * (d / arcLen)
    let point
    if (thetaArc > 1e-5) {
      const kappa = thetaArc / arcLen
      const sinB = Math.sin(beta)
      const cosB = Math.cos(beta)
      point = root.clone()
        .addScaled(baseAxis, sinB / kappa + tail * cosB)
        .addScaled(baseE2, (1 - cosB) / kappa + tail * sinB)
    } else {
      point = root.clone().addScaled(baseAxis, s)
    }
    const quat = new Quat().setFromAxisAngle(k, thetaPivot + beta)
    return { point, quat }
  }

  function step(dtRaw, input = {}) {
    const dt = clamp(Number.isFinite(dtRaw) ? dtRaw : 0.016, 0.004, 0.033)
    const graspWeight = clamp(input.graspWeight ?? 0, 0, 1)
    const stiff = clamp(input.stiffness ?? stiffness, 0.4, 2.5)
    const squishGain = clamp(input.squishGain ?? 1.0, 0, 2.0)
    const friction = clamp(input.friction ?? 1.0, 0, 2.0)
    const handVelU = clamp(input.handVelU ?? 0, -4.0, 4.0)

    // Primary grip traction (Coulomb + viscous)
    const rawTr = 0.72 * Math.tanh(handVelU * 2.2) + 0.28 * clamp(handVelU, -2.5, 2.5)
    const effGrip = graspWeight * clamp(0.45 + 0.55 * state.squish, 0.2, 1.8) * friction
    const dragTarget = clamp(rawTr * effGrip * 0.0068, -0.011, 0.011)
    state.vTraction += (155 * (dragTarget - state.traction) - 20 * state.vTraction) * dt
    state.traction = clamp(state.traction + state.vTraction * dt, -0.011, 0.011)

    let desPitch = 0
    let desYaw = 0
    if (input.targetDir && graspWeight > 0.01 && input.targetDir.lengthSq() > 1e-6) {
      const dir = input.targetDir.clone().normalize()
      const dU = dir.dot(axisU)
      const dV = dir.dot(axisV)
      const dA = clamp(dir.dot(rAxis), -0.999, 1.0)
      const s = Math.hypot(dU, dV)
      const theta = Math.atan2(s, dA)
      const rawP = s > 1e-5 ? theta * (dV / s) : 0
      const rawY = s > 1e-5 ? theta * (dU / s) : 0
      const dragLoad = clamp(state.traction / 0.0065, -1.8, 1.8)
      desPitch = softClamp(rawP + dragLoad * 0.065 * graspWeight / Math.max(0.55, stiff), pMin, pMax, 0.06)
      desYaw = softClamp(rawY + dragLoad * 0.018 * Math.sin(state.gripU * 5) * graspWeight, -yLim, yLim, 0.08)
    }

    const kRest = 52 * stiff
    const cRest = 8.8 * Math.sqrt(stiff)
    const kHand = 640 * graspWeight
    const cHand = 34 * graspWeight
    state.vPitch += (-kRest * state.pitch - cRest * state.vPitch + kHand * (desPitch - state.pitch) - cHand * state.vPitch) * dt
    state.vYaw += (-kRest * state.yaw - cRest * state.vYaw + kHand * (desYaw - state.yaw) - cHand * state.vYaw) * dt
    state.pitch = clamp(state.pitch + state.vPitch * dt, pMin - 0.05, pMax + 0.05)
    state.yaw = clamp(state.yaw + state.vYaw * dt, -yLim - 0.06, yLim + 0.06)

    if (Number.isFinite(input.gripU)) {
      state.gripU += (clamp(input.gripU, 0.12, 0.88) - state.gripU) * clamp(dt * 12, 0, 1)
    }
    const squishGoal = clamp(input.squishGoal ?? 1.0, 0, 1) * graspWeight * squishGain
    state.vSquish += (140 * (squishGoal - state.squish) - 18 * state.vSquish) * dt
    state.squish = clamp(state.squish + state.vSquish * dt, 0, 2.0)

    const sec = input.secondaryGrip
    if (sec && (sec.weight ?? 0) > 0.01) {
      const sw = clamp(sec.weight, 0, 1)
      if (Number.isFinite(sec.gripU)) {
        state.gripU2 += (clamp(sec.gripU, 0.12, 0.92) - state.gripU2) * clamp(dt * 12, 0, 1)
      }
      const sq2Goal = clamp(sec.squishGoal ?? 0.9, 0, 1.3) * sw * squishGain
      state.vSquish2 += (140 * (sq2Goal - state.squish2) - 18 * state.vSquish2) * dt
      state.squish2 = clamp(state.squish2 + state.vSquish2 * dt, 0, 2.0)
      const v2 = clamp(sec.handVelU ?? 0, -4, 4)
      const tr2 = (0.72 * Math.tanh(v2 * 2.2) + 0.28 * clamp(v2, -2.5, 2.5)) * sw * friction * 0.0058
      state.vTraction2 += (155 * (tr2 - state.traction2) - 20 * state.vTraction2) * dt
      state.traction2 = clamp(state.traction2 + state.vTraction2 * dt, -0.009, 0.009)
    } else {
      state.vSquish2 += (-140 * state.squish2 - 18 * state.vSquish2) * dt
      state.squish2 = clamp(state.squish2 + state.vSquish2 * dt, 0, 2.0)
      state.vTraction2 += (-155 * state.traction2 - 20 * state.vTraction2) * dt
      state.traction2 = clamp(state.traction2 + state.vTraction2 * dt, -0.009, 0.009)
    }
  }

  /**
   * Query localized radial deformation (indentation + peripheral bulge) at normalized station u.
   */
  function sampleRadiusAt(u) {
    const d1 = (u - state.gripU) / 0.19
    let delta = -0.0028 * state.squish * Math.exp(-2.3 * d1 * d1) +
      0.0011 * state.squish * Math.exp(-3.8 * Math.pow(Math.abs(d1) - 1.22, 2))
    if (state.squish2 > 1e-4) {
      const d2 = (u - state.gripU2) / 0.17
      delta += -0.0024 * state.squish2 * Math.exp(-2.5 * d2 * d2) +
        0.0009 * state.squish2 * Math.exp(-4.0 * Math.pow(Math.abs(d2) - 1.22, 2))
    }
    return Math.max(0.010, restRadius + delta)
  }

  function getLiveTarget(stopPlanes = []) {
    const rootPt = evalCenterline(0).point
    const tipPt = evalCenterline(restLength).point
    const liveRadius = sampleRadiusAt(state.gripU)
    const target = createCylinderTarget({
      root: rootPt,
      tip: tipPt,
      radius: liveRadius,
      stiffness,
      fixed: false,
      stopPlanes,
      uSafeDefault: [0.16, 0.88],
      label: 'compliant_tube'
    })
    return {
      target,
      pitchDeg: +radToDeg(state.pitch).toFixed(2),
      yawDeg: +radToDeg(state.yaw).toFixed(2),
      squishMm: +(0.0028 * state.squish * 1000).toFixed(2),
      tractionMm: +(state.traction * 1000).toFixed(2),
      liveRadiusMm: +(liveRadius * 1000).toFixed(2)
    }
  }

  return {
    state,
    step,
    evalCenterline,
    sampleRadiusAt,
    getLiveTarget
  }
}

// ── 3D Multi-Capsule Body & Arm Collision Engine (Ericson 5.1.9) ──

/**
 * Build anatomical 3D collision capsules from a character's SE(3) chest frame
 * `{ origin, left, up, forward }`.
 * Dual lateral ribcage capsules match the elliptical torso width (0.145m) and
 * anterior-posterior depth (0.090m) without over-inflating front/rear clearance.
 */
export function buildBodyCollisionCapsules(fr, {
  sq = 0,
  upperOnly = false,
  includeLegs = true,
  includeSoftBust = false,
  bustCenters = null,
  bustRadius = 0.066
} = {}) {
  const capsules = []
  const pt = (lx, ly, lz) => fr.origin.clone()
    .addScaled(fr.left, lx)
    .addScaled(fr.up, ly)
    .addScaled(fr.forward, lz)

  // 1. Head capsule (rigid)
  capsules.push({
    a: pt(0, 0.205, 0),
    b: pt(0, 0.265, 0),
    radius: 0.082,
    kind: 'rigid',
    part: 'head'
  })

  // 2. Dual lateral ribcage / chest capsules (rigid elliptical approximation: rx=0.145, rz=0.090)
  for (const s of [-1, 1]) {
    capsules.push({
      a: pt(0.056 * s, -0.13, 0.002),
      b: pt(0.056 * s, 0.045, 0.002),
      radius: 0.090,
      kind: 'rigid',
      part: 'chest'
    })
  }

  // 3. Shoulder / clavicle crossbar capsule (rigid)
  capsules.push({
    a: pt(-0.155, 0.055, -0.006),
    b: pt(0.155, 0.055, -0.006),
    radius: 0.054,
    kind: 'rigid',
    part: 'shoulders'
  })

  // 4. Pelvis / hip dual capsules (rigid)
  for (const s of [-1, 1]) {
    capsules.push({
      a: pt(0.046 * s, -0.355, 0.002),
      b: pt(0.046 * s, -0.215, 0.002),
      radius: 0.090,
      kind: 'rigid',
      part: 'pelvis'
    })
  }

  // 5. Legs (thighs & calves adapting to stand/crouch/kneel sq)
  if (includeLegs && !upperOnly) {
    const pelvis = pt(0, -0.335, 0)
    for (const s of [-1, 1]) {
      const hip = pelvis.clone().addScaled(fr.left, 0.076 * s).addScaled(fr.up, -0.03)
      const knee = hip.clone()
        .addScaled(fr.up, lerp(-0.38, -0.18, sq))
        .addScaled(fr.forward, lerp(0.03, 0.24, sq))
        .addScaled(fr.left, 0.02 * s)
      const ankle = knee.clone()
        .addScaled(fr.up, lerp(-0.38, -0.16, sq))
        .addScaled(fr.forward, lerp(-0.02, -0.26, sq))
      capsules.push({ a: hip, b: knee, radius: 0.058, kind: 'rigid', part: 'thigh' })
      capsules.push({ a: knee, b: ankle, radius: 0.040, kind: 'rigid', part: 'calf' })
    }
  }

  // 6. Optional frontal soft FEM domes (compliant up to ~18mm, never blocking rigid core audit)
  if (includeSoftBust) {
    const centers = bustCenters || [pt(-0.071, -0.110, 0.088), pt(0.071, -0.110, 0.088)]
    for (let i = 0; i < centers.length; i++) {
      capsules.push({
        a: centers[i].clone(),
        b: centers[i].clone().addScaled(fr.up, 0.002),
        radius: bustRadius,
        kind: 'soft',
        part: 'soft_front'
      })
    }
  }

  return capsules
}

/**
 * Measure exact 3D capsule-to-capsule penetration between two capsule arrays.
 */
export function measureCapsuleSetPenetration(capsA, capsB, { marginM = 0.003 } = {}) {
  let maxRigidPenM = 0
  let maxSoftPenM = 0
  let worstPair = null

  for (let i = 0; i < capsA.length; i++) {
    const ca = capsA[i]
    for (let j = 0; j < capsB.length; j++) {
      const cb = capsB[j]
      const cp = closestPointsSegments3D(ca.a, ca.b, cb.a, cb.b)
      const isSoft = ca.kind === 'soft' || cb.kind === 'soft'
      const rawPen = (ca.radius + cb.radius + (isSoft ? 0 : marginM)) - cp.dist
      if (rawPen <= 0) continue
      if (isSoft) {
        if (rawPen > maxSoftPenM) maxSoftPenM = rawPen
      } else if (rawPen > maxRigidPenM) {
        maxRigidPenM = rawPen
        worstPair = { ca, cb, cp, pen: rawPen }
      }
    }
  }
  return { maxRigidPenM, maxSoftPenM, worstPair }
}

/**
 * Resolve Actor <-> Target 3D multi-capsule penetration in the XZ ground plane
 * using iterative Gauss-Seidel projection. Guarantees 0.0mm rigid core overlap
 * even under direct center-on-center drag `(rx=0, rz=0)`, while permitting up to
 * `softComplianceM` (~18mm) soft frontal FEM compliance when facing a soft dome.
 */
export function resolveActorBodyCollisionXZ(buildActorCapsAtXZ, targetCapsules, rx, rz, {
  targetOriginXZ = { x: 0, z: 0.44 },
  radarOriginZ = 0.34,
  marginM = 0.004,
  softComplianceM = 0.018,
  maxIters = 10
} = {}) {
  let rxCur = rx
  let rzCur = rz
  let maxSoftIndentM = 0

  // Fallback separation direction when actor is dragged squarely onto target spine
  const rawDx = rx - targetOriginXZ.x
  const rawDz = (radarOriginZ + rz) - targetOriginXZ.z
  const rawLen = Math.hypot(rawDx, rawDz)
  const fallbackNx = rawLen > 1e-4 ? rawDx / rawLen : 0
  const fallbackNz = rawLen > 1e-4 ? rawDz / rawLen : -1 // default push toward front (-Z)

  for (let iter = 0; iter < maxIters; iter++) {
    const actorCaps = buildActorCapsAtXZ(rxCur, rzCur)
    let bestPen = 0
    let pushX = 0
    let pushZ = 0

    // Macro body-center separation vector prevents sub-capsule local-minimum flip (e.g. pushing backward from side)
    const bodyDx = rxCur - targetOriginXZ.x
    const bodyDz = (radarOriginZ + rzCur) - targetOriginXZ.z
    const bodyLen = Math.hypot(bodyDx, bodyDz)
    const macroNx = bodyLen > 1e-4 ? bodyDx / bodyLen : fallbackNx
    const macroNz = bodyLen > 1e-4 ? bodyDz / bodyLen : fallbackNz

    for (let i = 0; i < actorCaps.length; i++) {
      const ca = actorCaps[i]
      for (let j = 0; j < targetCapsules.length; j++) {
        const cb = targetCapsules[j]
        const cp = closestPointsSegments3D(ca.a, ca.b, cb.a, cb.b)
        const isSoft = ca.kind === 'soft' || cb.kind === 'soft'
        const allow = isSoft ? softComplianceM : 0
        const minDist = ca.radius + cb.radius - allow + marginM
        const pen = minDist - cp.dist
        if (isSoft) {
          const rawSoft = (ca.radius + cb.radius) - cp.dist
          if (rawSoft > maxSoftIndentM) maxSoftIndentM = Math.min(softComplianceM, rawSoft)
        }
        if (pen > bestPen) {
          bestPen = pen
          let dx = cp.pA.x - cp.pB.x
          let dz = cp.pA.z - cp.pB.z
          const dXZ = Math.hypot(dx, dz)
          if (dXZ > 0.05 && (dx * macroNx + dz * macroNz) > 0.15 * dXZ) {
            dx /= dXZ
            dz /= dXZ
          } else {
            dx = macroNx
            dz = macroNz
          }
          pushX = dx
          pushZ = dz
        }
      }
    }

    if (bestPen <= 1e-4) break
    rxCur += pushX * (bestPen + 0.0008)
    rzCur += pushZ * (bestPen + 0.0008)
  }

  const finalActorCaps = buildActorCapsAtXZ(rxCur, rzCur)
  const audit = measureCapsuleSetPenetration(finalActorCaps, targetCapsules, { marginM: 0 })
  const bodyPushMm = Math.hypot(rxCur - rx, rzCur - rz) * 1000
  return {
    rxEff: rxCur,
    rzEff: rzCur,
    bodyPushMm,
    bodyClipMm: audit.maxRigidPenM * 1000,
    softIndentMm: Math.min(softComplianceM * 1000, Math.max(maxSoftIndentM, audit.maxSoftPenM) * 1000),
    colliding: bodyPushMm > 0.5,
    actorCapsules: finalActorCaps
  }
}

/**
 * Solve 2-bone arm IK with exact 3D capsule-collision avoidance on BOTH the upper arm
 * (shoulder -> elbow) and forearm (elbow -> wrist).
 *
 * Uses a fast 1D exact-length swivel-angle search around the (shoulder -> wrist) chord
 * to route the elbow naturally AROUND the target's torso flank (e.g. behind-hug or
 * side-reach) without stretching bone lengths or slicing through the ribcage.
 * If no collision-free swivel angle exists, reports `blockedByTorso = true` so the
 * caller can cleanly transition to RELEASED instead of stabbing through the torso.
 */
export function solveCollisionFreeArmIK({
  shoulder,
  wristGoal,
  upperArmLen,
  forearmLen,
  naturalPole,
  targetCapsules = [],
  selfCapsules = [],
  targetSpineXZ = null,
  upperArmRadius = 0.032,
  forearmRadius = 0.025,
  marginM = 0.003
}) {
  const l1 = upperArmLen
  const l2 = forearmLen
  const maxR = (l1 + l2) * 0.998
  const dVec = wristGoal.clone().sub(shoulder)
  const rawD = dVec.length()
  const reachRatio = rawD / maxR
  const d = clamp(rawD, Math.abs(l1 - l2) + 0.035, maxR)
  if (rawD > 1e-5) dVec.scale(1 / rawD)
  else dVec.set(0, 0, 1)

  const wristReached = shoulder.clone().addScaled(dVec, d)
  const cosA = clamp((l1 * l1 + d * d - l2 * l2) / (2 * l1 * d), -1, 1)
  const sinA = Math.sqrt(Math.max(0, 1 - cosA * cosA))

  // Orthonormal plane perpendicular to chord (shoulder -> wristReached)
  let poleRef = naturalPole.clone().addScaled(dVec, -naturalPole.dot(dVec))
  if (poleRef.lengthSq() < 1e-6) {
    poleRef = buildOrthonormalBasis(dVec).U
  } else {
    poleRef.normalize()
  }

  // Bias preferred pole laterally outward away from target torso spine when beside/behind
  if (targetSpineXZ) {
    const outX = shoulder.x - targetSpineXZ.x
    const outZ = shoulder.z - targetSpineXZ.z
    const outLen = Math.hypot(outX, outZ)
    if (outLen > 0.05) {
      const outDir = new Vec3(outX / outLen, -0.35, outZ / outLen).normalize()
      const outProj = outDir.addScaled(dVec, -outDir.dot(dVec))
      if (outProj.lengthSq() > 1e-4) {
        outProj.normalize()
        poleRef.lerp(outProj, 0.45).normalize()
      }
    }
  }

  const poleOrtho = new Vec3().crossVectors(dVec, poleRef).normalize()
  const rigidTargets = targetCapsules.filter(c => c.kind !== 'soft')
  const rigidSelf = selfCapsules.filter(c => c.kind !== 'soft' && c.part !== 'shoulders')

  function evalSwivel(phi) {
    const c = Math.cos(phi), s = Math.sin(phi)
    const pv = poleRef.clone().scale(c).addScaled(poleOrtho, s)
    const elbow = shoulder.clone().addScaled(dVec, l1 * cosA).addScaled(pv, l1 * sinA)

    let targetPen = 0
    let selfPen = 0
    for (let i = 0; i < rigidTargets.length; i++) {
      const obs = rigidTargets[i]
      const cpUp = closestPointsSegments3D(shoulder, elbow, obs.a, obs.b)
      const pUp = (obs.radius + upperArmRadius + marginM) - cpUp.dist
      if (pUp > targetPen) targetPen = pUp

      // Exclude the distal wrist cuff (last 22%) legitimately resting on the front chest surface
      const foreEnd = elbow.clone().lerp(wristReached, 0.78)
      const cpFo = closestPointsSegments3D(elbow, foreEnd, obs.a, obs.b)
      const pFo = (obs.radius + forearmRadius + marginM) - cpFo.dist
      if (pFo > targetPen) targetPen = pFo
    }

    for (let i = 0; i < rigidSelf.length; i++) {
      const obs = rigidSelf[i]
      // Start upper-arm check 22% away from shoulder socket so anatomical shoulder joint stays free
      const upStart = shoulder.clone().lerp(elbow, 0.22)
      const cpUp = closestPointsSegments3D(upStart, elbow, obs.a, obs.b)
      const pUp = (obs.radius + upperArmRadius) - cpUp.dist
      if (pUp > selfPen) selfPen = pUp

      const cpFo = closestPointsSegments3D(elbow, wristReached, obs.a, obs.b)
      const pFo = (obs.radius + forearmRadius) - cpFo.dist
      if (pFo > selfPen) selfPen = pFo
    }

    // Penalize unnatural upward-pointing elbow slightly when collision-free
    const upBias = Math.max(0, elbow.y - shoulder.y + 0.04) * 0.45
    const cost = targetPen * 1200 + selfPen * 450 + Math.abs(phi) * 0.06 + upBias
    return { elbow, targetPen, selfPen, cost, phi }
  }

  // Fast global 1D swivel search (24 coarse + 12 local refinement around best)
  let best = evalSwivel(0)
  if (best.targetPen > 1e-4 || best.selfPen > 1e-4) {
    const N = 24
    for (let k = 1; k < N; k++) {
      const phi = ((k / N) * 2 - 1) * Math.PI
      const cand = evalSwivel(phi)
      if (cand.cost < best.cost) best = cand
    }
    const step = (2 * Math.PI) / N
    const basePhi = best.phi
    for (let k = -6; k <= 6; k++) {
      const cand = evalSwivel(basePhi + (k / 6) * step)
      if (cand.cost < best.cost) best = cand
    }
  }

  // Re-measure true zero-margin target torso clip in mm
  let trueTargetClipM = 0
  for (let i = 0; i < rigidTargets.length; i++) {
    const obs = rigidTargets[i]
    const cpUp = closestPointsSegments3D(shoulder, best.elbow, obs.a, obs.b)
    const pUp = (obs.radius + upperArmRadius) - cpUp.dist
    if (pUp > trueTargetClipM) trueTargetClipM = pUp
    const foreEnd = best.elbow.clone().lerp(wristReached, 0.78)
    const cpFo = closestPointsSegments3D(best.elbow, foreEnd, obs.a, obs.b)
    const pFo = (obs.radius + forearmRadius) - cpFo.dist
    if (pFo > trueTargetClipM) trueTargetClipM = pFo
  }

  const armTorsoClipMm = trueTargetClipM * 1000
  const blockedByTorso = armTorsoClipMm > 1.0 || reachRatio > 1.05
  return {
    shoulder: shoulder.clone(),
    elbow: best.elbow,
    wristReached,
    reachRatio,
    armTorsoClipMm,
    selfClipMm: best.selfPen * 1000,
    blockedByTorso,
    routedAround: Math.abs(best.phi) > 0.12
  }
}

/**
 * Minimal self-contained 3D math primitives (Vec3, Quat, Mat4) and temporal
 * smoothing utilities for continuum-grasp. Zero external dependencies.
 */

export const TWO_PI = Math.PI * 2
export const DEG2RAD = Math.PI / 180
export const RAD2DEG = 180 / Math.PI

export function clamp(x, lo, hi) {
  return x < lo ? lo : x > hi ? hi : x
}

export function lerp(a, b, t) {
  return a + (b - a) * t
}

export function degToRad(d) {
  return d * DEG2RAD
}

export function radToDeg(r) {
  return r * RAD2DEG
}

export function smootherstep(x, edge0, edge1) {
  if (edge1 === edge0) return x < edge0 ? 0 : 1
  const t = clamp((x - edge0) / (edge1 - edge0), 0, 1)
  return t * t * t * (t * (t * 6 - 15) + 10)
}

export function wrapAngle(a) {
  let r = a
  while (r > Math.PI) r -= TWO_PI
  while (r < -Math.PI) r += TWO_PI
  return r
}

export function angleDiff(a, b) {
  return Math.abs(wrapAngle(a - b))
}

export function lerpAngle(a, b, t) {
  return wrapAngle(a + wrapAngle(b - a) * t)
}

export function softClamp(v, lo, hi, knee = 0.12) {
  if (v < lo + knee) {
    const t = clamp((lo + knee - v) / (knee * 2.5), 0, 1)
    return lo + knee * (1 - Math.tanh(t * 2.2))
  }
  if (v > hi - knee) {
    const t = clamp((v - (hi - knee)) / (knee * 2.5), 0, 1)
    return hi - knee * (1 - Math.tanh(t * 2.2))
  }
  return v
}

export class Vec3 {
  constructor(x = 0, y = 0, z = 0) {
    this.x = x
    this.y = y
    this.z = z
  }

  clone() {
    return new Vec3(this.x, this.y, this.z)
  }

  set(x, y, z) {
    this.x = x
    this.y = y
    this.z = z
    return this
  }

  copy(v) {
    this.x = v.x
    this.y = v.y
    this.z = v.z
    return this
  }

  add(v) {
    this.x += v.x
    this.y += v.y
    this.z += v.z
    return this
  }

  addVectors(a, b) {
    this.x = a.x + b.x
    this.y = a.y + b.y
    this.z = a.z + b.z
    return this
  }

  sub(v) {
    this.x -= v.x
    this.y -= v.y
    this.z -= v.z
    return this
  }

  subVectors(a, b) {
    this.x = a.x - b.x
    this.y = a.y - b.y
    this.z = a.z - b.z
    return this
  }

  addScaled(v, s) {
    this.x += v.x * s
    this.y += v.y * s
    this.z += v.z * s
    return this
  }

  scale(s) {
    this.x *= s
    this.y *= s
    this.z *= s
    return this
  }

  negate() {
    this.x = -this.x
    this.y = -this.y
    this.z = -this.z
    return this
  }

  dot(v) {
    return this.x * v.x + this.y * v.y + this.z * v.z
  }

  crossVectors(a, b) {
    const ax = a.x, ay = a.y, az = a.z
    const bx = b.x, by = b.y, bz = b.z
    this.x = ay * bz - az * by
    this.y = az * bx - ax * bz
    this.z = ax * by - ay * bx
    return this
  }

  lengthSq() {
    return this.x * this.x + this.y * this.y + this.z * this.z
  }

  length() {
    return Math.hypot(this.x, this.y, this.z)
  }

  distanceTo(v) {
    return Math.hypot(this.x - v.x, this.y - v.y, this.z - v.z)
  }

  normalize() {
    const l = this.length()
    if (l > 1e-12) {
      this.x /= l
      this.y /= l
      this.z /= l
    }
    return this
  }

  lerp(v, t) {
    this.x += (v.x - this.x) * t
    this.y += (v.y - this.y) * t
    this.z += (v.z - this.z) * t
    return this
  }

  lerpVectors(a, b, t) {
    this.x = a.x + (b.x - a.x) * t
    this.y = a.y + (b.y - a.y) * t
    this.z = a.z + (b.z - a.z) * t
    return this
  }

  applyQuat(q) {
    const vx = this.x, vy = this.y, vz = this.z
    const qx = q.x, qy = q.y, qz = q.z, qw = q.w
    const tx = 2 * (qy * vz - qz * vy)
    const ty = 2 * (qz * vx - qx * vz)
    const tz = 2 * (qx * vy - qy * vx)
    this.x = vx + qw * tx + (qy * tz - qz * ty)
    this.y = vy + qw * ty + (qz * tx - qx * tz)
    this.z = vz + qw * tz + (qx * ty - qy * tx)
    return this
  }

  applyMat4(m) {
    const e = m.e
    const x = this.x, y = this.y, z = this.z
    this.x = e[0] * x + e[4] * y + e[8] * z + e[12]
    this.y = e[1] * x + e[5] * y + e[9] * z + e[13]
    this.z = e[2] * x + e[6] * y + e[10] * z + e[14]
    return this
  }

  transformDir(m) {
    const e = m.e
    const x = this.x, y = this.y, z = this.z
    this.x = e[0] * x + e[4] * y + e[8] * z
    this.y = e[1] * x + e[5] * y + e[9] * z
    this.z = e[2] * x + e[6] * y + e[10] * z
    return this.normalize()
  }
}

export class Quat {
  constructor(x = 0, y = 0, z = 0, w = 1) {
    this.x = x
    this.y = y
    this.z = z
    this.w = w
  }

  clone() {
    return new Quat(this.x, this.y, this.z, this.w)
  }

  identity() {
    this.x = 0
    this.y = 0
    this.z = 0
    this.w = 1
    return this
  }

  set(x, y, z, w) {
    this.x = x
    this.y = y
    this.z = z
    this.w = w
    return this
  }

  copy(q) {
    this.x = q.x
    this.y = q.y
    this.z = q.z
    this.w = q.w
    return this
  }

  lengthSq() {
    return this.x * this.x + this.y * this.y + this.z * this.z + this.w * this.w
  }

  normalize() {
    const l = Math.sqrt(this.lengthSq())
    if (l < 1e-12) return this.identity()
    const inv = 1 / l
    this.x *= inv
    this.y *= inv
    this.z *= inv
    this.w *= inv
    return this
  }

  invert() {
    const l2 = this.lengthSq()
    if (l2 < 1e-12) return this.identity()
    const inv = 1 / l2
    this.x = -this.x * inv
    this.y = -this.y * inv
    this.z = -this.z * inv
    this.w = this.w * inv
    return this
  }

  multiply(q) {
    return this.multiplyQuats(this, q)
  }

  premultiply(q) {
    return this.multiplyQuats(q, this)
  }

  multiplyQuats(a, b) {
    const ax = a.x, ay = a.y, az = a.z, aw = a.w
    const bx = b.x, by = b.y, bz = b.z, bw = b.w
    this.x = aw * bx + ax * bw + ay * bz - az * by
    this.y = aw * by - ax * bz + ay * bw + az * bx
    this.z = aw * bz + ax * by - ay * bx + az * bw
    this.w = aw * bw - ax * bx - ay * by - az * bz
    return this
  }

  setFromAxisAngle(axis, angle) {
    const half = angle * 0.5
    const s = Math.sin(half)
    this.x = axis.x * s
    this.y = axis.y * s
    this.z = axis.z * s
    this.w = Math.cos(half)
    return this.normalize()
  }

  setFromUnitVectors(from, to) {
    let r = from.dot(to) + 1
    if (r < 1e-6) {
      r = 0
      if (Math.abs(from.x) > Math.abs(from.z)) {
        this.x = -from.y
        this.y = from.x
        this.z = 0
      } else {
        this.x = 0
        this.y = -from.z
        this.z = from.y
      }
      this.w = 0
    } else {
      this.x = from.y * to.z - from.z * to.y
      this.y = from.z * to.x - from.x * to.z
      this.z = from.x * to.y - from.y * to.x
      this.w = r
    }
    return this.normalize()
  }

  setFromBasis(xAxis, yAxis, zAxis) {
    const m00 = xAxis.x, m01 = yAxis.x, m02 = zAxis.x
    const m10 = xAxis.y, m11 = yAxis.y, m12 = zAxis.y
    const m20 = xAxis.z, m21 = yAxis.z, m22 = zAxis.z
    const trace = m00 + m11 + m22
    if (trace > 0) {
      const s = 0.5 / Math.sqrt(trace + 1.0)
      this.w = 0.25 / s
      this.x = (m21 - m12) * s
      this.y = (m02 - m20) * s
      this.z = (m10 - m01) * s
    } else if (m00 > m11 && m00 > m22) {
      const s = 2.0 * Math.sqrt(1.0 + m00 - m11 - m22)
      this.w = (m21 - m12) / s
      this.x = 0.25 * s
      this.y = (m01 + m10) / s
      this.z = (m02 + m20) / s
    } else if (m11 > m22) {
      const s = 2.0 * Math.sqrt(1.0 + m11 - m00 - m22)
      this.w = (m02 - m20) / s
      this.x = (m01 + m10) / s
      this.y = 0.25 * s
      this.z = (m12 + m21) / s
    } else {
      const s = 2.0 * Math.sqrt(1.0 + m22 - m00 - m11)
      this.w = (m10 - m01) / s
      this.x = (m02 + m20) / s
      this.y = (m12 + m21) / s
      this.z = 0.25 * s
    }
    return this.normalize()
  }

  setFromMat4(m) {
    const e = m.e
    const sx = Math.hypot(e[0], e[1], e[2]) || 1
    const sy = Math.hypot(e[4], e[5], e[6]) || 1
    const sz = Math.hypot(e[8], e[9], e[10]) || 1
    return this.setFromBasis(
      new Vec3(e[0] / sx, e[1] / sx, e[2] / sx),
      new Vec3(e[4] / sy, e[5] / sy, e[6] / sy),
      new Vec3(e[8] / sz, e[9] / sz, e[10] / sz)
    )
  }

  slerp(qb, t) {
    if (t <= 0) return this
    if (t >= 1) return this.copy(qb)
    let x = qb.x, y = qb.y, z = qb.z, w = qb.w
    let dot = this.x * x + this.y * y + this.z * z + this.w * w
    if (dot < 0) {
      dot = -dot
      x = -x
      y = -y
      z = -z
      w = -w
    }
    if (dot > 0.9995) {
      this.x += (x - this.x) * t
      this.y += (y - this.y) * t
      this.z += (z - this.z) * t
      this.w += (w - this.w) * t
      return this.normalize()
    }
    const theta0 = Math.acos(clamp(dot, -1, 1))
    const sin0 = Math.sin(theta0)
    const s0 = Math.sin((1 - t) * theta0) / sin0
    const s1 = Math.sin(t * theta0) / sin0
    this.x = this.x * s0 + x * s1
    this.y = this.y * s0 + y * s1
    this.z = this.z * s0 + z * s1
    this.w = this.w * s0 + w * s1
    return this.normalize()
  }
}

export class Mat4 {
  constructor() {
    // Column-major 4x4 matrix (OpenGL / Three.js / WebGPU convention)
    this.e = new Float64Array([
      1, 0, 0, 0,
      0, 1, 0, 0,
      0, 0, 1, 0,
      0, 0, 0, 1
    ])
  }

  clone() {
    const m = new Mat4()
    m.e.set(this.e)
    return m
  }

  copy(m) {
    this.e.set(m.e)
    return this
  }

  identity() {
    const e = this.e
    e.fill(0)
    e[0] = e[5] = e[10] = e[15] = 1
    return this
  }

  setPosition(x, y, z) {
    this.e[12] = x
    this.e[13] = y
    this.e[14] = z
    return this
  }

  getPosition(out = new Vec3()) {
    return out.set(this.e[12], this.e[13], this.e[14])
  }

  fromQuatPos(q, pos = null) {
    const x = q.x, y = q.y, z = q.z, w = q.w
    const x2 = x + x, y2 = y + y, z2 = z + z
    const xx = x * x2, xy = x * y2, xz = x * z2
    const yy = y * y2, yz = y * z2, zz = z * z2
    const wx = w * x2, wy = w * y2, wz = w * z2
    const e = this.e
    e[0] = 1 - (yy + zz)
    e[1] = xy + wz
    e[2] = xz - wy
    e[3] = 0
    e[4] = xy - wz
    e[5] = 1 - (xx + zz)
    e[6] = yz + wx
    e[7] = 0
    e[8] = xz + wy
    e[9] = yz - wx
    e[10] = 1 - (xx + yy)
    e[11] = 0
    e[12] = pos ? pos.x : 0
    e[13] = pos ? pos.y : 0
    e[14] = pos ? pos.z : 0
    e[15] = 1
    return this
  }

  makeBasis(xAxis, yAxis, zAxis, pos = null) {
    const e = this.e
    e[0] = xAxis.x; e[1] = xAxis.y; e[2] = xAxis.z; e[3] = 0
    e[4] = yAxis.x; e[5] = yAxis.y; e[6] = yAxis.z; e[7] = 0
    e[8] = zAxis.x; e[9] = zAxis.y; e[10] = zAxis.z; e[11] = 0
    e[12] = pos ? pos.x : 0
    e[13] = pos ? pos.y : 0
    e[14] = pos ? pos.z : 0
    e[15] = 1
    return this
  }

  multiplyMatrices(a, b) {
    const ae = a.e, be = b.e
    const out = new Float64Array(16)
    for (let col = 0; col < 4; col++) {
      const c = col * 4
      const b0 = be[c], b1 = be[c + 1], b2 = be[c + 2], b3 = be[c + 3]
      out[c]     = ae[0] * b0 + ae[4] * b1 + ae[8] * b2  + ae[12] * b3
      out[c + 1] = ae[1] * b0 + ae[5] * b1 + ae[9] * b2  + ae[13] * b3
      out[c + 2] = ae[2] * b0 + ae[6] * b1 + ae[10] * b2 + ae[14] * b3
      out[c + 3] = ae[3] * b0 + ae[7] * b1 + ae[11] * b2 + ae[15] * b3
    }
    this.e.set(out)
    return this
  }

  premultiply(m) {
    return this.multiplyMatrices(m, this)
  }

  // Exact SE(3) rigid inverse (orthonormal rotation + translation)
  invertRigid() {
    const e = this.e
    const r00 = e[0], r01 = e[4], r02 = e[8]
    const r10 = e[1], r11 = e[5], r12 = e[9]
    const r20 = e[2], r21 = e[6], r22 = e[10]
    const tx = e[12], ty = e[13], tz = e[14]
    e[0] = r00; e[1] = r01; e[2] = r02; e[3] = 0
    e[4] = r10; e[5] = r11; e[6] = r12; e[7] = 0
    e[8] = r20; e[9] = r21; e[10] = r22; e[11] = 0
    e[12] = -(r00 * tx + r10 * ty + r20 * tz)
    e[13] = -(r01 * tx + r11 * ty + r21 * tz)
    e[14] = -(r02 * tx + r12 * ty + r22 * tz)
    e[15] = 1
    return this
  }
}

export function buildOrthonormalBasis(axis) {
  const A = axis.clone().normalize()
  const U = new Vec3(1, 0, 0).addScaled(A, -A.x)
  if (U.lengthSq() < 1e-6) U.set(0, 1, 0).addScaled(A, -A.y)
  U.normalize()
  const V = new Vec3().crossVectors(A, U).normalize()
  return { A, U, V }
}

export function rotatePointAroundAxis(pivot, vx, vy, vz, ax, ay, az, ang, out = new Vec3()) {
  const c = Math.cos(ang)
  const s = Math.sin(ang)
  const omc = (ax * vx + ay * vy + az * vz) * (1 - c)
  return out.set(
    vx * c + (ay * vz - az * vy) * s + ax * omc + pivot.x,
    vy * c + (az * vx - ax * vz) * s + ay * omc + pivot.y,
    vz * c + (ax * vy - ay * vx) * s + az * omc + pivot.z
  )
}

export function decomposeSwingTwist(q, axis) {
  const d = q.x * axis.x + q.y * axis.y + q.z * axis.z
  const twist = new Quat(axis.x * d, axis.y * d, axis.z * d, q.w)
  if (twist.lengthSq() < 1e-8) twist.identity()
  else twist.normalize()
  if (twist.w < 0) twist.set(-twist.x, -twist.y, -twist.z, -twist.w)
  const swing = twist.clone().invert().premultiply(q).normalize()
  if (swing.w < 0) swing.set(-swing.x, -swing.y, -swing.z, -swing.w)
  return { twist, swing }
}

export function smoothScalar(cur, target, dt, maxRate, gain) {
  if (!Number.isFinite(cur)) return target
  if (!Number.isFinite(dt) || dt <= 0) return cur
  if (dt > 0.25) return target
  const alpha = 1 - Math.exp(-gain * dt)
  const maxStep = maxRate * dt
  const delta = clamp((target - cur) * alpha, -maxStep, maxStep)
  return cur + delta
}

export function smoothVec3(cur, target, dt, maxSpeed, gain) {
  if (!cur) return target.clone()
  if (!Number.isFinite(dt) || dt <= 0) return cur.clone()
  if (dt > 0.25) {
    cur.copy(target)
    return cur.clone()
  }
  const alpha = 1 - Math.exp(-gain * dt)
  const delta = target.clone().sub(cur).scale(alpha)
  const len = delta.length()
  const maxStep = maxSpeed * dt
  if (len > maxStep && len > 1e-8) delta.scale(maxStep / len)
  cur.add(delta)
  return cur.clone()
}

export function smoothUnitVec3(cur, target, dt, maxAngRate, gain) {
  if (!cur || cur.lengthSq() < 1e-8) return target.clone().normalize()
  if (!Number.isFinite(dt) || dt <= 0) return cur.clone().normalize()
  if (dt > 0.25) {
    cur.copy(target).normalize()
    return cur.clone()
  }
  const dot = clamp(cur.dot(target), -1, 1)
  const ang = Math.acos(dot)
  if (ang < 1e-5) {
    cur.copy(target).normalize()
    return cur.clone()
  }
  const alpha = 1 - Math.exp(-gain * dt)
  const stepAng = Math.min(ang * alpha, maxAngRate * dt)
  const qFull = new Quat().setFromUnitVectors(cur, target)
  const qStep = new Quat().slerp(qFull, clamp(stepAng / ang, 0, 1))
  cur.applyQuat(qStep).normalize()
  return cur.clone()
}

export function segDistXZ(ax, az, bx, bz, cx, cz) {
  const abx = bx - ax
  const abz = bz - az
  const l2 = abx * abx + abz * abz
  const t = l2 > 1e-8 ? clamp(((cx - ax) * abx + (cz - az) * abz) / l2, 0, 1) : 0
  return Math.hypot(ax + abx * t - cx, az + abz * t - cz)
}

export function segsIntersectXZ(ax, az, bx, bz, cx, cz, dx, dz) {
  const ccw = (p1x, p1z, p2x, p2z, p3x, p3z) => (p3z - p1z) * (p2x - p1x) - (p2z - p1z) * (p3x - p1x)
  const d1 = ccw(ax, az, cx, cz, dx, dz)
  const d2 = ccw(bx, bz, cx, cz, dx, dz)
  const d3 = ccw(ax, az, bx, bz, cx, cz)
  const d4 = ccw(ax, az, bx, bz, dx, dz)
  return ((d1 > 1e-6 && d2 < -1e-6) || (d1 < -1e-6 && d2 > 1e-6)) &&
    ((d3 > 1e-6 && d4 < -1e-6) || (d3 < -1e-6 && d4 > 1e-6))
}

/**
 * Exact 3D segment-to-segment closest points (Ericson, Real-Time Collision Detection 5.1.9).
 */
export function closestPointsSegments3D(p1, q1, p2, q2) {
  const d1 = q1.clone().sub(p1)
  const d2 = q2.clone().sub(p2)
  const r = p1.clone().sub(p2)
  const a = d1.dot(d1)
  const e = d2.dot(d2)
  const f = d2.dot(r)
  const EPS = 1e-8
  let s = 0
  let t = 0
  if (a <= EPS && e <= EPS) {
    return { pA: p1.clone(), pB: p2.clone(), dist: p1.distanceTo(p2), s: 0, t: 0 }
  }
  if (a <= EPS) {
    t = clamp(f / e, 0, 1)
  } else {
    const c = d1.dot(r)
    if (e <= EPS) {
      s = clamp(-c / a, 0, 1)
    } else {
      const b = d1.dot(d2)
      const denom = a * e - b * b
      s = denom > EPS ? clamp((b * f - c * e) / denom, 0, 1) : 0
      t = (b * s + f) / e
      if (t < 0) {
        t = 0
        s = clamp(-c / a, 0, 1)
      } else if (t > 1) {
        t = 1
        s = clamp((b - c) / a, 0, 1)
      }
    }
  }
  const pA = p1.clone().addScaled(d1, s)
  const pB = p2.clone().addScaled(d2, t)
  return { pA, pB, dist: pA.distanceTo(pB), s, t }
}

// Pocket Avatar Stand skeleton rig (adapted from pocket-avatar/src/photo/stand.ts, Apache 2.0)
// Extended with live speaking prosody, walk/run/dance coupling, and MediaPipe 33-landmark support.
// Renders a deformable triangle mesh whose bones articulate naturally while keeping the background locked.

const mid = (a, b) => [(a[0] + b[0]) * 0.5, (a[1] + b[1]) * 0.5];
const far = (a, b) => Math.hypot(a[0] - b[0], a[1] - b[1]);
const ease = (t) => (t <= 0 ? 0 : t >= 1 ? 1 : t * t * t * (t * (6 * t - 15) + 10));

function turned(p, about, by, to) {
  const c = Math.cos(by), s = Math.sin(by);
  const x = p[0] - about[0], y = p[1] - about[1];
  return [to[0] + c * x - s * y, to[1] + s * x + c * y];
}

function setRigid(m, about, by, to) {
  const c = Math.cos(by), s = Math.sin(by);
  m[0] = c; m[1] = -s; m[2] = s; m[3] = c;
  m[4] = to[0] - c * about[0] + s * about[1];
  m[5] = to[1] - s * about[0] - c * about[1];
}

function setLine(m, a, b, a2, b2) {
  const x = b[0] - a[0], y = b[1] - a[1];
  const u = b2[0] - a2[0], v = b2[1] - a2[1];
  const d = x * x + y * y || 1;
  const c = (x * u + y * v) / d;
  const s = (x * v - y * u) / d;
  m[0] = c; m[1] = -s; m[2] = s; m[3] = c;
  m[4] = a2[0] - c * a[0] + s * a[1];
  m[5] = a2[1] - s * a[0] - c * a[1];
}

class Spring {
  constructor(pull, brake) {
    this.pull = pull;
    this.brake = brake;
    this.x = 0;
    this.v = 0;
  }
  to(goal, dt) {
    this.v += ((goal - this.x) * this.pull - this.v * this.brake) * dt;
    this.x += this.v * dt;
    return this.x;
  }
}

export const POSE_BONE_PAIRS = [
  [11, 12], [11, 23], [12, 24], [23, 24],
  [11, 13], [13, 15], [12, 14], [14, 16],
  [23, 25], [25, 27], [24, 26], [26, 28],
  [27, 31], [28, 32],
];

/**
 * Fallback 33-point landmarks derived from chest center (cx, cy) and NatuPy scale (px/m)
 * when PoseLandmarker hasn't detected a full pose yet.
 */
export function buildDefaultJoints(w, h, cx, cy, scale) {
  const j = new Float32Array(33 * 3);
  const put = (idx, x, y, v = 0.85) => { j[idx * 3] = x; j[idx * 3 + 1] = y; j[idx * 3 + 2] = v; };
  const sw = Math.min(w * 0.22, 0.175 * scale);
  const shY = cy - 0.105 * scale;
  const hipY = cy + 0.30 * scale;
  put(0, cx, shY - 0.19 * scale); // nose
  put(9, cx + 0.025 * scale, shY - 0.135 * scale); // mouth L
  put(10, cx - 0.025 * scale, shY - 0.135 * scale); // mouth R
  put(11, cx + sw, shY); // shoulder L
  put(12, cx - sw, shY); // shoulder R
  put(13, cx + sw * 1.28, shY + 0.25 * scale, 0.3); // low confidence so arm stays gentle
  put(14, cx - sw * 1.28, shY + 0.25 * scale, 0.3);
  put(23, cx + sw * 0.72, hipY, hipY < h ? 0.85 : 0.2);
  put(24, cx - sw * 0.72, hipY, hipY < h ? 0.85 : 0.2);
  return j;
}

/**
 * Compute optimal NatuPy chest rig alignment (center_x, center_y, scale_rel) directly from
 * MediaPipe 33-point pose landmarks (11/12 shoulders, 23/24 hips).
 */
export function chestRigFromJoints(joints, w, h) {
  const pt = (i) => [joints[i * 3], joints[i * 3 + 1]];
  const vis = (i) => joints[i * 3 + 2];
  if (vis(11) < 0.45 || vis(12) < 0.45) return null;
  const sl = pt(11), sr = pt(12);
  const shoulderW = Math.hypot(sl[0] - sr[0], sl[1] - sr[1]);
  if (shoulderW < w * 0.06) return null;
  const midS = mid(sl, sr);
  // Biacromial adult shoulder breadth ≈ 0.35 m -> px/m
  const pxPerM = shoulderW / 0.35;
  // N3 / breast apex sits ~0.125 m below the shoulder line on an adult standing torso
  const hasHips = vis(23) > 0.45 && vis(24) > 0.45;
  let apexY = midS[1] + 0.135 * pxPerM;
  if (hasHips) {
    const midH = mid(pt(23), pt(24));
    const torsoH = midH[1] - midS[1];
    if (torsoH > shoulderW * 0.7) {
      apexY = midS[1] + torsoH * 0.30;
    }
  }
  return {
    cx: Math.max(0.12, Math.min(0.88, midS[0] / w)),
    cy: Math.max(0.12, Math.min(0.88, apexY / h)),
    scaleRel: Math.max(0.35, Math.min(4.2, pxPerM / w)),
    shoulderW,
  };
}

export class StandRig {
  constructor(w, h, joints, hasPose = false, cols = 34, rows = 44) {
    this.w = w;
    this.h = h;
    this.joints = joints;
    this.hasPose = hasPose;
    this.cols = cols;
    this.rows = rows;
    this.bones = [];
    this.liveJoints = [];

    // Build regular triangle mesh across the image
    const nv = (cols + 1) * (rows + 1);
    this.rest = new Float32Array(nv * 2);
    this.uv = new Float32Array(nv * 2);
    this.to = new Float32Array(nv * 2);
    let p = 0;
    for (let j = 0; j <= rows; j++) {
      const v = j / rows;
      for (let i = 0; i <= cols; i++) {
        const u = i / cols;
        this.rest[p] = u * w;
        this.rest[p + 1] = v * h;
        this.uv[p] = u;
        this.uv[p + 1] = v;
        this.to[p] = u * w;
        this.to[p + 1] = v * h;
        p += 2;
      }
    }
    const idx = [];
    for (let j = 0; j < rows; j++) {
      for (let i = 0; i < cols; i++) {
        const a = j * (cols + 1) + i;
        const b = a + 1;
        const c = a + (cols + 1);
        const d = c + 1;
        idx.push(a, b, c, b, d, c);
      }
    }
    this.indices = new Uint16Array(idx);
    this.buildBones(joints, w, h);

    // Precompute Pocket Avatar's exact inverse-distance-5 bone weights
    const B = this.bones.length;
    this.weights = new Float32Array(nv * B);
    for (let i = 0; i < nv; i++) {
      const x = this.rest[2 * i];
      const y = this.rest[2 * i + 1];
      let sum = 0;
      for (let b = 0; b < B; b++) {
        const { a, b: end, r } = this.bones[b];
        const u = end[0] - a[0], v = end[1] - a[1];
        const t = Math.min(1, Math.max(0, ((x - a[0]) * u + (y - a[1]) * v) / (u * u + v * v || 1)));
        const d = Math.hypot(x - a[0] - t * u, y - a[1] - t * v) / r;
        const q = 1 / (0.02 + Math.pow(d, 5));
        this.weights[i * B + b] = q;
        sum += q;
      }
      for (let b = 0; b < B; b++) this.weights[i * B + b] /= sum;
    }

    this.resetMotion();
  }

  addBone(name, a, b, r) {
    const m = Float32Array.of(1, 0, 0, 1, 0, 0);
    this.bones.push({ name, a, b, r, m });
    return m;
  }

  buildBones(j, w, h) {
    const pt = (i) => [j[i * 3], j[i * 3 + 1]];
    const sure = (...ls) => ls.every((i) => j[i * 3 + 2] > 0.55);

    const trunk = sure(11, 12) && Math.abs(pt(11)[0] - pt(12)[0]) > w * 0.05;
    const sl = trunk ? pt(11) : [w * 0.62, h * 0.36];
    const sr = trunk ? pt(12) : [w * 0.38, h * 0.36];
    const C = mid(sl, sr);
    const wide = Math.max(far(sl, sr), w * 0.14);
    const side = wide * 0.95;

    const hips = trunk && sure(23, 24) && pt(23)[1] > C[1] + 0.5 * wide && pt(23)[1] < h * 1.08;
    const hl = hips ? pt(23) : [C[0] + 0.32 * wide, C[1] + 1.38 * wide];
    const hr = hips ? pt(24) : [C[0] - 0.32 * wide, C[1] + 1.38 * wide];
    const H = mid(hl, hr);
    const tall = Math.max(40, far(C, H));

    const face = sure(0) ? [pt(0)[0], pt(0)[1] - 0.04 * side] : [C[0], C[1] - 0.62 * side];
    const mouth = sure(9, 10) ? mid(pt(9), pt(10)) : [face[0], face[1] + 0.19 * side];
    const legsOk = hips && sure(25, 26, 27, 28) &&
      pt(25)[1] > H[1] + 0.45 * tall && pt(26)[1] > H[1] + 0.45 * tall &&
      pt(27)[1] > pt(25)[1] + 0.35 * tall && pt(28)[1] > pt(26)[1] + 0.35 * tall &&
      pt(27)[1] < h * 1.06;
    const seatOk = hips && !legsOk && sure(25, 26) && pt(25)[1] < h && pt(25)[1] < H[1] + 0.55 * tall;

    const J = [face[0], Math.min(face[1] + 0.34 * side, C[1] - 0.08 * side)];
    const limb = 0.18 * wide;

    this.meta = { sl, sr, C, hl, hr, H, face, mouth, J, wide, tall, side, legsOk, seatOk };
    this.headM = this.addBone('head', [face[0], face[1] - 0.25 * side], [face[0], face[1] + 0.28 * side], 0.38 * side);
    this.neckM = this.addBone('neck', [face[0] + 0.4 * (C[0] - face[0]), J[1] + 0.4 * (C[1] - J[1])], [C[0], C[1] - 0.4 * (C[1] - J[1])], 0.22 * side);
    this.chestM = this.addBone('chest', [C[0], C[1] + 0.10 * side], mid(C, H), 0.44 * wide);
    this.hipM = this.addBone('hip', [H[0], H[1] - 0.12 * tall], H, 0.44 * wide);

    this.arms = [];
    if (trunk) {
      for (const [s, e, wr, f, out] of [[11, 13, 15, 19, 1], [12, 14, 16, 20, -1]]) {
        if (!sure(s, e) || pt(e)[1] > h + 0.35 * side) continue;
        const A = pt(s), E = pt(e);
        const W = sure(wr) ? pt(wr) : [E[0], E[1] + 0.8 * far(A, E)];
        const F = sure(wr, f) ? pt(f) : [W[0] + 0.3 * (W[0] - E[0]), W[1] + 0.3 * (W[1] - E[1])];
        const hangs = W[1] > E[1] + 0.3 * far(E, W) && (W[0] - (out > 0 ? hl : hr)[0]) * Math.sign(sl[0] - sr[0]) * out > -0.05 * wide;
        this.arms.push({
          sIdx: s, eIdx: e, wIdx: wr,
          s: A, e: E, w: W, f: F,
          up: this.addBone(`armUp${out}`, A, E, limb),
          low: this.addBone(`armLow${out}`, E, F, limb * 0.92),
          out: out * Math.sign(sl[0] - sr[0]),
          free: hangs ? 1.0 : 0.18,
          spA: new Spring(26, 4.2),
          spB: new Spring(34, 4.6),
        });
      }
    }

    this.legs = [];
    if (legsOk) {
      for (const [hp, kn, ak, toe, out] of [[23, 25, 27, 31, 1], [24, 26, 28, 32, -1]]) {
        const up = this.addBone(`legUp${out}`, pt(hp), pt(kn), limb * 1.5);
        const low = this.addBone(`legLow${out}`, pt(kn), pt(ak), limb * 1.2);
        const foot = this.addBone(`foot${out}`, pt(ak), sure(toe) ? pt(toe) : [pt(ak)[0], pt(ak)[1] + 0.2 * wide], limb * 1.25);
        this.legs.push({ hpIdx: hp, knIdx: kn, akIdx: ak, toeIdx: toe, h: pt(hp), k: pt(kn), a: pt(ak), up, low, foot, out: out * Math.sign(hl[0] - hr[0]) });
      }
    } else if (seatOk) {
      this.addBone('thighL', pt(23), pt(25), limb * 1.6);
      this.addBone('thighR', pt(24), pt(26), limb * 1.6);
    }
  }

  resetMotion() {
    this.weightFrom = 0;
    this.weightTo = 0.45;
    this.weightAt = -1;
    this.weightLong = 1.4;
    this.weightNext = 0;
    this.leanSpring = new Spring(9, 5.5);
    this.headFollow = new Spring(30, 9);
    this.nodSpring = new Spring(48, 7.5);
    this.speechSmooth = 0;
    this.arms.forEach((a) => { a.spA.x = a.spA.v = 0; a.spB.x = a.spB.v = 0; });
  }

  /**
   * Advance the full articulated skeleton rig by dt seconds.
   * mode: 'idle_stand' | 'talking' | 'walk_sway' | 'run_unseen' | 'run_fitted' | 'dance' | 'bounce' | 'custom'
   * bodySample: optional { tx, ty, rot, breath } from NatuPy/Python simulation (metres & radians)
   */
  step(t, dt, { mode = 'idle_stand', bodyGain = 1.0, speechLevel = 0.0, bodySample = null, pxPerM = null } = {}) {
    const safeDt = Math.min(0.05, Math.max(1 / 240, dt || 1 / 60));
    const { sl, sr, C, H, J, wide, tall, side, legsOk, seatOk, mouth } = this.meta;
    const scalePx = pxPerM || (wide / 0.35);

    this.speechSmooth += (speechLevel - this.speechSmooth) * Math.min(1, safeDt * 14);
    const sp = this.speechSmooth;

    // Weight shifting smoothly between feet (Pocket Avatar exact schedule)
    if (t > this.weightNext) {
      this.weightFrom = this.weightFrom + (this.weightTo - this.weightFrom) * ease((t - this.weightAt) / this.weightLong);
      const other = Math.random() < 0.72;
      this.weightTo = (other ? -Math.sign(this.weightTo || 1) : Math.sign(this.weightTo || 1)) * (0.4 + 0.6 * Math.random());
      this.weightAt = t;
      this.weightLong = 1.4 + 1.3 * Math.random();
      this.weightNext = t + this.weightLong + 1.4 + 3.8 * Math.random();
    }

    const weight = this.weightFrom + (this.weightTo - this.weightFrom) * ease((t - this.weightAt) / this.weightLong);
    const drift = 0.14 * Math.sin(t * 0.61) + 0.09 * Math.sin(t * 1.13 + 1);
    const small = (legsOk ? 1.0 : seatOk ? 0.25 : 0.65) * bodyGain;

    let s = 0, air = 0, bobY = 0, extraRoll = 0, headNod = 0, headTilt = 0, armEnergy = 0.0;
    if (mode === 'idle_stand' || mode === 'talking') {
      s = (weight + drift) * small;
      const breathRate = mode === 'talking' ? 2.05 : 1.45;
      air = (0.5 - 0.5 * Math.cos(t * breathRate)) * bodyGain + sp * 0.45 * (0.5 + 0.5 * Math.sin(t * 7.2));
      if (mode === 'talking' || sp > 0.02) {
        const talkBoost = mode === 'talking' ? Math.max(0.45, sp) : sp;
        headTilt = (0.048 * Math.sin(t * 1.9 + 0.4) + 0.022 * Math.sin(t * 3.1)) * talkBoost * bodyGain;
        headNod = (4.5 * Math.sin(t * 4.3) + 2.2 * Math.sin(t * 2.1 + 1.0)) * talkBoost * (wide / 140) * bodyGain;
        bobY = -0.008 * wide * Math.abs(Math.sin(t * 3.6)) * talkBoost * bodyGain;
        armEnergy = 0.9 * talkBoost * bodyGain;
      }
    } else if (mode === 'walk_sway') {
      const a = t * Math.PI * 1.8; // 1.8 Hz steps
      s = 0.92 * Math.sin(a * 0.5) * small;
      bobY = -0.038 * wide * Math.cos(a) * bodyGain;
      extraRoll = 0.038 * Math.sin(a * 0.5 - 0.2) * bodyGain;
      air = (0.5 - 0.5 * Math.cos(t * 2.1)) * bodyGain;
      armEnergy = 1.65 * bodyGain;
    } else if (bodySample) {
      // Coupled NatuPy CSV / procedural bounce motion
      s = (bodySample.tx * scalePx / (0.085 * wide)) * bodyGain * 0.55;
      bobY = -bodySample.ty * scalePx * bodyGain * 0.72;
      extraRoll = -bodySample.rot * bodyGain;
      air = ((bodySample.breath - 1.0) / 0.009) * bodyGain;
      armEnergy = (mode.startsWith('run') ? 1.8 : 0.7) * bodyGain;
    }

    const late = this.leanSpring.to(s, safeDt);
    const tilt = 0.034 * s;
    const H2 = [H[0] + 0.085 * wide * s, H[1] + 0.012 * wide * Math.abs(s) + bobY * 0.42];
    const ownHead = headTilt + (mode === 'idle_stand' ? 0.016 * Math.sin(t * 0.85) * bodyGain : 0);
    const go = this.headFollow.to(0.14 * ownHead, safeDt);
    const bow = (-0.05 * wide * s + 0.02 * wide * late) / tall + go + extraRoll;
    const C2 = turned(C, H, bow, H2);
    C2[1] -= 0.014 * wide * air;
    C2[1] += bobY * 0.58;
    const back = -0.028 * late + 0.005 * Math.sin(t * 0.47) * bodyGain - extraRoll * 0.5;

    setRigid(this.hipM, H, -tilt, H2);
    setRigid(this.chestM, C, go - back, C2);

    // Anisotropic breathing expansion right on the chest bone (NOT global image zoom!)
    const bw = 1 + 0.016 * air;
    const bh = 1 + 0.006 * air;
    this.chestM[0] *= bw; this.chestM[1] *= bw;
    this.chestM[2] *= bh; this.chestM[3] *= bh;
    this.chestM[4] = this.chestM[4] * bw + C2[0] * (1 - bw);
    this.chestM[5] = this.chestM[5] * bh + C2[1] * (1 - bh);

    // Stabilized head & neck (counter-rotates against shoulder tilt like real gaze stabilization!)
    const nod = this.nodSpring.to(headNod, safeDt);
    const up = -back * 0.35 + 0.007 * Math.sin(t * 0.71 + 2) * bodyGain + ownHead;
    const bend = -back * 0.7 + ownHead * 0.6;
    const J2 = turned(J, C, bend, C2);
    J2[1] += nod;
    setRigid(this.neckM, C, bend, [C2[0], C2[1] + 0.5 * nod]);
    setRigid(this.headM, J, up, J2);

    // Legs: feet remain 100% PLANTED while unloaded knee bends subtly!
    const live = new Map();
    live.set(11, turned(sl, C, -back, C2));
    live.set(12, turned(sr, C, -back, C2));
    live.set(23, turned(this.meta.hl, H, -tilt, H2));
    live.set(24, turned(this.meta.hr, H, -tilt, H2));
    for (const l of this.legs) {
      const h2 = turned(l.h, H, -tilt, H2);
      const load = Math.max(0, -s * l.out);
      const k2 = [l.k[0] + 0.55 * (h2[0] - l.h[0]) + l.out * 0.024 * wide * load, l.k[1] + 0.5 * (h2[1] - l.h[1])];
      setLine(l.up, l.h, l.k, h2, k2);
      setLine(l.low, l.k, l.a, k2, l.a);
      live.set(l.knIdx, k2);
      live.set(l.akIdx, l.a);
    }

    // Hanging arms swing naturally with delayed spring lag!
    let armSwingVal = 0;
    for (const [i, a] of this.arms.entries()) {
      const s2 = turned(a.s, C, -back, C2);
      s2[1] -= 0.007 * wide * air;
      const swayPhase = mode === 'walk_sway' ? Math.sin(t * Math.PI * 0.9 + Math.PI * i) : Math.sin(t * (0.58 + 0.11 * i) + 2 * i);
      const talkArm = armEnergy * 0.052 * swayPhase;
      const gAng = a.free * (0.022 * Math.sin(t * (0.53 + 0.11 * i) + 2 * i) * bodyGain + 0.013 * a.out * air + talkArm);
      const one = a.spA.to(a.free * (0.5 * back + (0.05 * (s2[0] - a.s[0])) / wide) + gAng, safeDt);
      const two = a.spB.to(one * 1.38 + a.free * 0.018 * Math.sin(t * 0.77 + i) * (bodyGain + armEnergy * 0.6), safeDt);
      const e2 = turned(a.e, a.s, -one, s2);
      const f2 = turned(a.f, a.e, -two, e2);
      setLine(a.up, a.s, a.e, s2, e2);
      setLine(a.low, a.e, a.f, e2, f2);
      live.set(a.eIdx, e2);
      live.set(a.wIdx, f2);
      armSwingVal += (i === 0 ? 1 : -1) * one;
    }

    // Linear blend skinning across all mesh vertices
    const B = this.bones.length;
    const { rest, to, weights } = this;
    for (let i = 0, k = 0; i < rest.length; i += 2) {
      const x = rest[i], y = rest[i + 1];
      let u = 0, v = 0;
      for (let b = 0; b < B; b++, k++) {
        const w = weights[k];
        if (w < 1e-4) continue;
        const m = this.bones[b].m;
        u += w * (m[0] * x + m[1] * y + m[4]);
        v += w * (m[2] * x + m[3] * y + m[5]);
      }
      to[i] = u;
      to[i + 1] = v;
    }

    this.liveJoints = live;
    const mouthNow = turned(mouth, J, up, J2);
    return {
      C2,
      angle: go - back,
      air,
      arm: Math.max(-1, Math.min(1, armSwingVal * 2.5)),
      mouthNow,
      headScale: side,
      headAngle: up,
      live,
    };
  }
}

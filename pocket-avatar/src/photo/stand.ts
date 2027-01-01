// Somebody who stands there: the photo of a body on a net of triangles that hangs on their bones. They breathe, put their weight on one
// foot and then on the other, hips and shoulders tilt against each other, the arms hang and follow a little late, the feet stay where they are.
// Nothing is drawn anew, so everything keeps the sharpness of the photo. Movements are small: what a person does while they stand and talk.
import type { Alone } from './alone';
import type { NatuPyCoeff, NatuPyConfig, NatuPyCoupler, NatuPyTelemetry } from './natupy';
import { NatuPyCoupler as Coupler } from './natupy';
/** Where the joints are in the photo (Google's pose finder, 33 points): x, y in pixels and how surely it is seen. */
export type Joints = Float32Array;
type P = [number, number];
/** How the head is held at this moment, against the photo: tilted (radians, clockwise) and moved (pixels of the photo). */
export type Held = { turn: number; x: number; y: number };
/** Live external soft-contact / IK reaction driven by continuum-grasp (safe ergonomic interactions). */
export type ContactReaction = {
  active: boolean;
  mode?: 'dome' | 'cylinder' | 'tube' | 'bilateral';
  /** How strongly continuum-grasp drives the character's own real arms & hands (0..1, default 0.85). */
  driveStrength?: number;
  /** Gentle head lean/tilt (radians) into dome pat/rest or balanced posture. */
  headTiltRad?: number;
  /** Gentle head nod offset (fraction of shoulder width, + = down). */
  headNodFrac?: number;
  /** Torso balance roll (radians) & shift (fraction of shoulder width). */
  torsoRollRad?: number;
  torsoShiftX?: number;
  torsoShiftY?: number;
  /** External soft-contact impulse fed directly into NatuPy 5-DOF dynamics (-1..1). */
  chestImpulseX?: number;
  chestImpulseY?: number;
  /** Optional chest-relative arm targets (metres: +X right, +Y up) for avatar's own arms & hands. */
  arms?: Partial<
    Record<
      'L' | 'R',
      {
        elbow: [number, number];
        wrist: [number, number];
        /** Optional unit palm-to-finger direction in chest frame (+X right, +Y up). */
        handDir?: [number, number];
        /** Live finger curl 0 (open) .. 1 (grasped/cupped) driving MediaPipe 21-pt hand warp. */
        curl?: number;
      }
    >
  >;
};
/** Normalized (0..1) 21-keypoint MediaPipe HandLandmarker points per subject side. */
export type HandLandmarkSet = Partial<Record<'L' | 'R', [number, number][]>>;
/** A bone: from where to where, how thick, and what it does to a spot. */
type Bone = { a: P; b: P; r: number; m: Float32Array };
const mid = (a: P, b: P): P => [(a[0] + b[0]) / 2, (a[1] + b[1]) / 2],
  far = (a: P, b: P) => Math.hypot(a[0] - b[0], a[1] - b[1]),
  turned = (p: P, about: P, by: number, to: P): P => {
    const c = Math.cos(by),
      s = Math.sin(by),
      x = p[0] - about[0],
      y = p[1] - about[1];
    return [to[0] + c * x - s * y, to[1] + s * x + c * y];
  };
/** Turn by an angle about a spot that itself goes elsewhere. */
function rigid(m: Float32Array, about: P, by: number, to: P) {
  const c = Math.cos(by),
    s = Math.sin(by);
  m.set([c, -s, s, c, to[0] - c * about[0] + s * about[1], to[1] - s * about[0] - c * about[1]]);
}
/** From one piece of a line to another. */
function line(m: Float32Array, a: P, b: P, a2: P, b2: P) {
  const x = b[0] - a[0],
    y = b[1] - a[1],
    u = b2[0] - a2[0],
    v = b2[1] - a2[1],
    d = x * x + y * y || 1,
    c = (x * u + y * v) / d,
    s = (x * v - y * u) / d;
  m.set([c, -s, s, c, a2[0] - c * a[0] + s * a[1], a2[1] - s * a[0] - c * a[1]]);
}
/** Goes after what it is told like a thing on a spring: a little late and a little too far. */
class Spring {
  x = 0;
  v = 0;
  constructor(
    private pull: number,
    private brake: number,
  ) {}
  to(goal: number, dt: number) {
    this.v += ((goal - this.x) * this.pull - this.v * this.brake) * dt;
    return (this.x += this.v * dt);
  }
}
const ease = (t: number) => (t <= 0 ? 0 : t >= 1 ? 1 : t * t * t * (t * (6 * t - 15) + 10));

export class Stand {
  /** The net: spots in the photo, x and y one after the other, and its triangles. */
  readonly rest: Float32Array<ArrayBuffer>;
  readonly faces: Uint32Array<ArrayBuffer>;
  private to: Float32Array<ArrayBuffer>;
  private weights: Float32Array;
  private bones: Bone[] = [];
  private chestOrigin: P = [0, 0];
  private shoulderWidth = 100;
  private viewBox: [number, number, number, number] = [0, 0, 1, 1];
  private liveJoints: Record<number, P> = {};
  private thorax = { x: 0, y: 0, angle: 0, arm: 0 };
  private natupy?: NatuPyCoupler;
  private speechLevel = 0;
  private speechSmooth = 0;
  private motionMode = 'idle_stand';
  private bodyGain = 1.0;
  private contactTarget: ContactReaction | null = null;
  private handLandmarks: HandLandmarkSet | null = null;
  private contactBlend = 0;
  private cHeadTilt = 0;
  private cHeadNod = 0;
  private cTorsoRoll = 0;
  private cTorsoX = 0;
  private cTorsoY = 0;
  private cImpX = 0;
  private cImpY = 0;
  private cArmBlend: Record<'L' | 'R', number> = { L: 0, R: 0 };
  private cCurl: Record<'L' | 'R', number> = { L: 0, R: 0 };
  private set!: (t: number, dt: number, held?: Held) => void;
  constructor({ rgba, w, h, lower = 0 }: Alone, joints: Joints | undefined, [x0, y0, bw, bh]: number[], side: number, face: P) {
    this.viewBox = [x0, y0, bw, bh];
    const step = Math.max(6, side / 22),
      nx = Math.ceil(bw / step),
      ny = Math.ceil(bh / step),
      at = new Int32Array((nx + 1) * (ny + 1)).fill(-1),
      rest: number[] = [],
      faces: number[] = [];
    const spot = (i: number, j: number) => {
      const k = j * (nx + 1) + i;
      if (at[k] < 0) {
        at[k] = rest.length / 2;
        rest.push(x0 + (i * bw) / nx, y0 + (j * bh) / ny);
      }
      return at[k];
    };
    const full = new Uint8Array(nx * ny);
    for (let j = 0; j < ny; j++)
      for (let i = 0; i < nx; i++) {
        let any = false;
        const xa = Math.max(0, Math.floor(x0 + (i * bw) / nx) - 1),
          xb = Math.min(w, Math.ceil(x0 + ((i + 1) * bw) / nx) + 1),
          ya = Math.max(0, Math.floor(y0 + (j * bh) / ny) - 1),
          yb = Math.min(h, Math.ceil(y0 + ((j + 1) * bh) / ny) + 1);
        for (let y = ya; y < yb && !any; y++) for (let x = xa; x < xb; x++) if (rgba[4 * (y * w + x) + 3]) any = true;
        full[j * nx + i] = +any;
      }
    // the head turns out of its own outline, so there is some empty net around it
    const neck = Math.min(ny, Math.ceil(((face[1] + 0.55 * side - y0) * ny) / bh));
    const near = (i: number, j: number) => {
      for (let y = Math.max(0, j - 3); y <= Math.min(ny - 1, j + 3); y++)
        for (let x = Math.max(0, i - 3); x <= Math.min(nx - 1, i + 3); x++) if (full[y * nx + x]) return true;
      return false;
    };
    for (let j = 0; j < ny; j++)
      for (let i = 0; i < nx; i++) {
        if (!full[j * nx + i] && !(j < neck && near(i, j))) continue;
        const a = spot(i, j),
          b = spot(i + 1, j),
          c = spot(i, j + 1),
          d = spot(i + 1, j + 1);
        faces.push(a, b, c, b, d, c);
      }
    this.rest = Float32Array.from(rest);
    this.to = this.rest.slice();
    this.faces = Uint32Array.from(faces);
    this.build(joints, side, face, y0 + bh, lower);
    if (joints && joints[3 * 11 + 2] > 0.6 && joints[3 * 12 + 2] > 0.6) {
      this.chestOrigin = [(joints[3 * 11] + joints[3 * 12]) / 2, (joints[3 * 11 + 1] + joints[3 * 12 + 1]) / 2];
      this.shoulderWidth = Math.max(Math.hypot(joints[3 * 11] - joints[3 * 12], joints[3 * 11 + 1] - joints[3 * 12 + 1]), 0.4 * side);
    } else {
      this.chestOrigin = [face[0], face[1] + 0.6 * side];
      this.shoulderWidth = 0.84 * side;
    }
    const n = rest.length / 2,
      B = this.bones.length;
    this.weights = new Float32Array(n * B);
    for (let i = 0; i < n; i++) {
      const x = rest[2 * i],
        y = rest[2 * i + 1];
      let sum = 0;
      this.bones.forEach(({ a, b, r }, k) => {
        const u = b[0] - a[0],
          v = b[1] - a[1],
          t = Math.min(1, Math.max(0, ((x - a[0]) * u + (y - a[1]) * v) / (u * u + v * v || 1))),
          d = Math.hypot(x - a[0] - t * u, y - a[1] - t * v) / r,
          q = 1 / (0.02 + d ** 5);
        this.weights[i * B + k] = q;
        sum += q;
      });
      for (let k = 0; k < B; k++) this.weights[i * B + k] /= sum;
    }
  }
  private bone(a: P, b: P, r: number) {
    const m = Float32Array.of(1, 0, 0, 1, 0, 0);
    this.bones.push({ a, b, r, m });
    return m;
  }
  private build(j: Joints | undefined, side: number, face: P, floor: number, lower: number) {
    const p = (i: number): P => [j![3 * i], j![3 * i + 1]],
      sure = (...l: number[]) => !!j && l.every(i => j[3 * i + 2] > 0.6),
      trunk = sure(11, 12) && Math.abs(p(11)[0] - p(12)[0]) > 0.25 * side,
      sl: P = trunk ? p(11) : [face[0] + 0.42 * side, face[1] + 0.6 * side],
      sr: P = trunk ? p(12) : [face[0] - 0.42 * side, face[1] + 0.6 * side],
      C = mid(sl, sr),
      wide = Math.max(far(sl, sr), 0.4 * side),
      hips = trunk && sure(23, 24) && p(23)[1] > C[1] + 0.5 * wide && p(23)[1] < floor,
      hl: P = hips ? p(23) : [C[0] + 0.3 * wide, C[1] + 1.45 * wide],
      hr: P = hips ? p(24) : [C[0] - 0.3 * wide, C[1] + 1.45 * wide],
      H = mid(hl, hr),
      // on their feet: knees and ankles well below the hips, one under the other. Who sits keeps the legs still.
      tall = far(C, H),
      legs =
        hips &&
        sure(25, 26, 27, 28) &&
        p(25)[1] > H[1] + 0.5 * tall &&
        p(26)[1] > H[1] + 0.5 * tall &&
        p(27)[1] > p(25)[1] + 0.4 * tall &&
        p(28)[1] > p(26)[1] + 0.4 * tall &&
        p(27)[1] < floor,
      seat = hips && !legs && sure(25, 26) && p(25)[1] < floor && p(25)[1] < H[1] + 0.5 * tall,
      head = this.bone([face[0], face[1] - 0.25 * side], [face[0], face[1] + 0.28 * side], 0.36 * side),
      // the neck: from between the shoulders to just below the chin. It bends half as far as the head, so that nothing breaks off anywhere.
      J: P = [face[0], Math.min(face[1] + 0.34 * side, C[1] - 0.08 * side)],
      neck = this.bone([face[0] + 0.4 * (C[0] - face[0]), J[1] + 0.4 * (C[1] - J[1])], [C[0], C[1] - 0.4 * (C[1] - J[1])], 0.2 * side),
      long_ = Math.max(far(J, C), 0.2 * side),
      chest = this.bone([C[0], C[1] + 0.12 * side], mid(C, H), 0.42 * wide),
      hip = this.bone([H[0], H[1] - 0.12 * tall], H, 0.42 * wide),
      limb = 0.17 * wide;
    type Arm = {
      s: P;
      e: P;
      w: P;
      f: P;
      up: Float32Array;
      low: Float32Array;
      hand: Float32Array;
      out: number;
      free: number;
      a: Spring;
      b: Spring;
    };
    const arms: Arm[] = [];
    if (trunk)
      for (const [s, e, w, f, out] of [
        [11, 13, 15, 19, 1],
        [12, 14, 16, 20, -1],
      ]) {
        if (!sure(s, e) || p(e)[1] > floor + 0.3 * side) continue;
        const A = p(s),
          E = p(e),
          W: P = sure(w) ? p(w) : [E[0], E[1] + 0.8 * far(A, E)],
          F: P = sure(w, f) ? p(f) : [W[0] + 0.3 * (W[0] - E[0]), W[1] + 0.3 * (W[1] - E[1])],
          hangs = W[1] > E[1] + 0.3 * far(E, W) && (W[0] - (out > 0 ? hl : hr)[0]) * Math.sign(sl[0] - sr[0]) * out > -0.05 * wide; // hands in front of the body, on the hips or in pockets stay where they are
        arms.push({
          s: A,
          e: E,
          w: W,
          f: F,
          up: this.bone(A, E, limb * 0.88),
          low: this.bone(E, W, limb * 0.78),
          hand: this.bone(W, F, limb * 0.68),
          out: out * Math.sign(sl[0] - sr[0]),
          free: hangs ? 1 : 0.15,
          a: new Spring(26, 4.2),
          b: new Spring(34, 4.6),
        });
      }
    type Leg = { h: P; k: P; a: P; up: Float32Array; low: Float32Array; out: number };
    const legs_: Leg[] = [];
    if (legs)
      for (const [h, k, a, toe, out] of [
        [23, 25, 27, 31, 1],
        [24, 26, 28, 32, -1],
      ]) {
        legs_.push({
          h: p(h),
          k: p(k),
          a: p(a),
          up: this.bone(p(h), p(k), limb * 1.5),
          low: this.bone(p(k), p(a), limb * 1.2),
          out: out * Math.sign(hl[0] - hr[0]),
        });
        this.bone(p(a), sure(toe) ? p(toe) : [p(a)[0], p(a)[1] + 0.2 * wide], limb * 1.25);
      }
    else if (seat) {
      this.bone(p(23), p(25), limb * 1.6);
      this.bone(p(24), p(26), limb * 1.6);
    }
    // the weight: on one foot for some seconds, then over to the other, never the same twice
    let from = 0,
      to = 0.5,
      at = -1,
      long = 1,
      next = 0;
    const lean = new Spring(9, 5.5),
      small = legs ? 1 : seat ? 0 : 0.45;
    const follow = new Spring(30, 9);
    this.set = (t, dt, held) => {
      if (t > next) {
        from = from + (to - from) * ease((t - at) / long);
        const other = Math.random() < 0.7;
        to = (other ? -Math.sign(to || 1) : Math.sign(to || 1)) * (0.35 + 0.65 * Math.random());
        at = t;
        long = 1.5 + 1.3 * Math.random();
        next = t + long + 1.5 + 5 * Math.random();
      }
      // the shoulders go along with the head a little, and a little later
      const safeDt = Math.max(1 / 240, dt || 1 / 60);
      this.speechSmooth += (this.speechLevel - this.speechSmooth) * Math.min(1, safeDt * 14);
      const sp = this.speechSmooth;
      const g = Math.max(0, Math.min(2.5, this.bodyGain));
      const mode = this.motionMode;
      const own = held ? Math.max(-0.14, Math.min(0.14, 0.5 * held.turn + (0.5 * held.x) / long_)) : 0,
        go = follow.to(0.12 * own, safeDt);
      const weight = from + (to - from) * ease((t - at) / long),
        drift = 0.1 * Math.sin(t * 0.61) + 0.07 * Math.sin(t * 1.13 + 1);
      // Smoothly blend continuum-grasp soft-contact reaction (head lean/nod, torso balance, chest impulse, arm IK)
      const cOn = this.contactTarget?.active ? 1 : 0;
      const cRate = Math.min(1, safeDt * 7.5);
      this.contactBlend += (cOn - this.contactBlend) * cRate;
      const ct = this.contactTarget;
      const clampNum = (v: number | undefined, lo: number, hi: number) => Math.max(lo, Math.min(hi, v ?? 0));
      this.cHeadTilt += ((cOn ? clampNum(ct?.headTiltRad, -0.22, 0.22) : 0) - this.cHeadTilt) * cRate;
      this.cHeadNod += ((cOn ? clampNum(ct?.headNodFrac, -0.08, 0.10) : 0) - this.cHeadNod) * cRate;
      this.cTorsoRoll += ((cOn ? clampNum(ct?.torsoRollRad, -0.14, 0.14) : 0) - this.cTorsoRoll) * cRate;
      this.cTorsoX += ((cOn ? clampNum(ct?.torsoShiftX, -0.10, 0.10) : 0) - this.cTorsoX) * cRate;
      this.cTorsoY += ((cOn ? clampNum(ct?.torsoShiftY, -0.06, 0.06) : 0) - this.cTorsoY) * cRate;
      this.cImpX += ((cOn ? clampNum(ct?.chestImpulseX, -1.0, 1.0) : 0) - this.cImpX) * cRate;
      this.cImpY += ((cOn ? clampNum(ct?.chestImpulseY, -1.0, 1.0) : 0) - this.cImpY) * cRate;
      let s = (weight + drift) * small * g,
        air = (0.5 - 0.5 * Math.cos(t * 1.45)) * g + sp * 0.48 * (0.5 + 0.5 * Math.sin(t * 7.2)),
        bobY = 0,
        extraRoll = 0,
        armBoost = 0;
      if (mode === 'talking' || sp > 0.03) {
        const boost = mode === 'talking' ? Math.max(0.45, sp) : sp;
        bobY -= 0.008 * wide * Math.abs(Math.sin(t * 3.6)) * boost * g;
        extraRoll += 0.014 * Math.sin(t * 1.9 + 0.4) * boost * g;
        armBoost = 0.75 * boost * g;
      }
      if (mode === 'walk_sway') {
        const a = t * Math.PI * 1.8;
        s = 0.85 * Math.sin(a * 0.5) * Math.max(0.35, small) * g;
        bobY = -0.032 * wide * Math.cos(a) * g;
        extraRoll = 0.032 * Math.sin(a * 0.5 - 0.2) * g;
        armBoost = 1.45 * g;
      } else if (mode === 'run_unseen' || mode === 'run_fitted') {
        const a = t * Math.PI * 2.8;
        s = 0.62 * Math.sin(a * 0.5) * Math.max(0.35, small) * g;
        bobY = -0.045 * wide * Math.cos(a) * g;
        extraRoll = 0.028 * Math.sin(a * 0.5) * g;
        armBoost = 1.7 * g;
      } else if (mode === 'bounce') {
        const a = t * Math.PI * 5.0;
        bobY = -0.036 * wide * Math.cos(a) * g;
        armBoost = 0.6 * g;
      } else if (mode === 'dance') {
        const a = t * Math.PI * 1.5;
        s = 0.9 * Math.sin(a * 0.5) * Math.max(0.35, small) * g;
        bobY = -0.022 * wide * Math.cos(a) * g;
        extraRoll = 0.042 * Math.sin(a * 0.5 + 0.3) * g;
        armBoost = 1.2 * g;
      }
      const late = lean.to(s, safeDt),
        tilt = 0.034 * s, // the hip over the standing leg is the higher one
        H2: P = [
          H[0] + 0.085 * wide * s + this.cTorsoX * wide * 0.45,
          H[1] + 0.012 * wide * Math.abs(s) + bobY * 0.42 + this.cTorsoY * wide * 0.35,
        ],
        bow = (-0.05 * wide * s + 0.02 * wide * late) / tall + go + extraRoll + this.cTorsoRoll * 0.55, // the chest comes back over the feet
        C2 = turned(C, H, bow, H2);
      C2[0] += this.cTorsoX * wide * 0.55;
      C2[1] -= 0.013 * wide * air;
      C2[1] += bobY * 0.58 + this.cTorsoY * wide * 0.65;
      const back = -0.026 * late + 0.004 * Math.sin(t * 0.47) * g - extraRoll * 0.45 - this.cTorsoRoll;
      rigid(hip, H, -tilt, H2);
      rigid(chest, C, go - back, C2);
      this.chestOrigin = C;
      this.shoulderWidth = wide;
      let armSwingSum = 0;
      for (const [i, a] of arms.entries()) armSwingSum += (i === 0 ? 1 : -1) * a.a.x;
      this.thorax = { x: C2[0], y: C2[1], angle: go - back, arm: Math.max(-1, Math.min(1, armSwingSum * 2.5)) };
      // breathing in makes the chest wider (anisotropic, coupled to live speech)
      const w = 1 + 0.014 * air;
      const bh = 1 + 0.005 * air;
      chest[0] *= w;
      chest[1] *= w;
      chest[2] *= bh;
      chest[3] *= bh;
      chest[4] = chest[4] * w + C2[0] * (1 - w);
      chest[5] = chest[5] * bh + C2[1] * (1 - bh);
      const up = -back * 0.35 + 0.006 * Math.sin(t * 0.71 + 2) * g + (held?.turn ?? 0) + this.cHeadTilt,
        bend = -back * 0.7 + own + this.cHeadTilt * 0.42,
        J2 = turned(J, C, bend, C2);
      const down = (held?.y ?? 0) + lower + sp * 2.2 * Math.sin(t * 5.4) * (wide / 140) * g + this.cHeadNod * wide;
      J2[1] += down;
      rigid(neck, C, bend, [C2[0], C2[1] + 0.5 * down]);
      rigid(head, J, up, J2);
      const lj: Record<number, P> = {
        11: turned(sl, C, go - back, C2),
        12: turned(sr, C, go - back, C2),
        23: turned(hl, H, -tilt, H2),
        24: turned(hr, H, -tilt, H2),
      };
      for (const l of legs_) {
        const h2 = turned(l.h, H, -tilt, H2),
          load = Math.max(0, -s * l.out), // the leg without weight bends a little
          k2: P = [l.k[0] + 0.55 * (h2[0] - l.h[0]) + l.out * 0.02 * wide * load, l.k[1] + 0.5 * (h2[1] - l.h[1])];
        line(l.up, l.h, l.k, h2, k2);
        line(l.low, l.k, l.a, k2, l.a);
        const sideIdx = l.out * Math.sign(hl[0] - hr[0]) > 0 ? 0 : 1;
        lj[sideIdx === 0 ? 25 : 26] = k2;
        lj[sideIdx === 0 ? 27 : 28] = l.a;
      }
      for (const [i, a] of arms.entries()) {
        const s2 = turned(a.s, C, -back, C2);
        s2[1] -= 0.006 * wide * air;
        const swayPhase = mode === 'walk_sway' || mode.startsWith('run')
            ? Math.sin(t * Math.PI * (mode === 'walk_sway' ? 0.9 : 1.4) + Math.PI * i)
            : Math.sin(t * (0.58 + 0.11 * i) + 2 * i),
          go = a.free * (0.02 * Math.sin(t * (0.53 + 0.11 * i) + 2 * i) * g + 0.012 * a.out * air + armBoost * 0.048 * swayPhase),
          one = a.a.to(a.free * (0.5 * back + (0.05 * (s2[0] - a.s[0])) / wide) + go, safeDt),
          two = a.b.to(one * 1.35 + a.free * 0.015 * Math.sin(t * 0.77 + i) * (g + armBoost * 0.5), safeDt),
          e2 = turned(a.e, a.s, -one, s2),
          w2 = turned(a.w, a.e, -two, e2),
          f2 = turned(a.f, a.e, -two, e2);
        // Continuum-grasp IK drives the avatar's OWN real arms, wrists & hands smoothly!
        const sideKey: 'L' | 'R' = i === 0 ? 'L' : 'R';
        const strength = Math.max(0, Math.min(1, this.contactTarget?.driveStrength ?? 0.85));
        const armIk = this.contactBlend > 0.01 ? this.contactTarget?.arms?.[sideKey] : undefined;
        const wantBl = armIk ? Math.min(0.95, this.contactBlend * strength) : 0;
        this.cArmBlend[sideKey] += (wantBl - this.cArmBlend[sideKey]) * cRate;
        this.cCurl[sideKey] += ((armIk?.curl ?? 0) * (armIk ? 1 : 0) - this.cCurl[sideKey]) * cRate;
        const bl = this.cArmBlend[sideKey];
        let eOut: P = e2;
        let wOut: P = w2;
        let fOut: P = f2;
        if (armIk && bl > 0.01) {
          const ppm = Math.max(80, wide / 0.29);
          const tE: P = [C2[0] + armIk.elbow[0] * ppm, C2[1] - armIk.elbow[1] * ppm];
          const tW: P = [C2[0] + armIk.wrist[0] * ppm, C2[1] - armIk.wrist[1] * ppm];
          // Preserve photographed upper-arm & forearm lengths cleanly (zero rubbery stretching!)
          const l1 = Math.max(20, far(a.s, a.e));
          const l2 = Math.max(20, far(a.e, a.w));
          const lH = Math.max(10, far(a.w, a.f));
          const de = Math.hypot(tE[0] - s2[0], tE[1] - s2[1]) || 1;
          const ke = l1 / de;
          const ce: P = [s2[0] + (tE[0] - s2[0]) * ke, s2[1] + (tE[1] - s2[1]) * ke];
          const dw = Math.hypot(tW[0] - ce[0], tW[1] - ce[1]) || 1;
          const kw = l2 / dw;
          const cw: P = [ce[0] + (tW[0] - ce[0]) * kw, ce[1] + (tW[1] - ce[1]) * kw];
          eOut = [e2[0] + (ce[0] - e2[0]) * bl, e2[1] + (ce[1] - e2[1]) * bl];
          wOut = [w2[0] + (cw[0] - w2[0]) * bl, w2[1] + (cw[1] - w2[1]) * bl];
          // Re-aim wrist-to-finger hand bone along continuum-grasp palm direction when provided
          if (armIk.handDir) {
            const hl = Math.hypot(armIk.handDir[0], armIk.handDir[1]) || 1;
            const cf: P = [cw[0] + (armIk.handDir[0] / hl) * lH, cw[1] - (armIk.handDir[1] / hl) * lH];
            fOut = [f2[0] + (cf[0] - f2[0]) * bl, f2[1] + (cf[1] - f2[1]) * bl];
          } else {
            const fd = Math.hypot(wOut[0] - eOut[0], wOut[1] - eOut[1]) || 1;
            fOut = [wOut[0] + ((wOut[0] - eOut[0]) / fd) * lH, wOut[1] + ((wOut[1] - eOut[1]) / fd) * lH];
          }
        }
        line(a.up, a.s, a.e, s2, eOut);
        line(a.low, a.e, a.w, eOut, wOut);
        line(a.hand, a.w, a.f, wOut, fOut);
        lj[i === 0 ? 13 : 14] = eOut;
        lj[i === 0 ? 15 : 16] = wOut;
        lj[i === 0 ? 19 : 20] = fOut;
      }
      this.liveJoints = lj;
    };
  }
  /** Attach NatuPy's 5-DOF secondary physics directly onto this body's triangle mesh (adult only). */
  attachNatuPy(coeff: NatuPyCoeff, cfg: NatuPyConfig) {
    if (cfg.motion !== undefined) this.motionMode = cfg.motion;
    if (cfg.bodyGain !== undefined) this.bodyGain = cfg.bodyGain;
    this.natupy = new Coupler(coeff, cfg, this.rest, this.chestOrigin, this.shoulderWidth, this.viewBox);
  }
  tuneNatuPy(opts: {
    softness?: number;
    damping?: number;
    gain?: number;
    speechGain?: number;
    motion?: string;
    bodyGain?: number;
    offsetX?: number;
    offsetY?: number;
    rigScale?: number;
    spreadX?: number;
  }) {
    if (opts.motion !== undefined) this.motionMode = opts.motion;
    if (opts.bodyGain !== undefined) this.bodyGain = opts.bodyGain;
    this.natupy?.tune(opts);
  }
  detachNatuPy() {
    this.natupy = undefined;
  }
  setSpeech(level: number) {
    this.speechLevel = Math.max(0, Math.min(1, level));
  }
  setContact(contact: ContactReaction | null) {
    this.contactTarget = contact;
  }
  setHandLandmarks(hands: HandLandmarkSet | null) {
    this.handLandmarks = hands;
  }
  get natupyTelemetry(): NatuPyTelemetry | null {
    const t = this.natupy?.telemetry ?? null;
    if (!t || !t.overlay) return t;
    const [vx, vy, vw, vh] = this.viewBox;
    const joints: Record<number, P> = {};
    for (const [k, pt] of Object.entries(this.liveJoints)) {
      joints[Number(k)] = [(pt[0] - vx) / (vw || 1), (pt[1] - vy) / (vh || 1)];
    }
    t.overlay.joints = joints;
    return t;
  }
  private was = 0;
  /** Where every spot of the net is at this moment (seconds). */
  at(t: number, held?: Held) {
    const dt = Math.min(0.05, Math.max(0, t - this.was));
    this.was = t;
    this.set(t, dt, held);
    const B = this.bones.length,
      { rest, to, weights } = this;
    for (let i = 0, k = 0; i < rest.length; i += 2) {
      const x = rest[i],
        y = rest[i + 1];
      let u = 0,
        v = 0;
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
    if (this.natupy) {
      this.natupy.apply(
        to,
        t,
        dt,
        this.thorax.x,
        this.thorax.y,
        this.thorax.angle,
        this.thorax.arm,
        this.speechSmooth,
        this.cImpX * 4.5,
        this.cImpY * 6.0,
      );
    }
    // Localized real-finger curl/flex warp driven by MediaPipe 21-keypoint hand landmarks (zero pasted CGI!)
    if (this.handLandmarks && this.contactBlend > 0.02) {
      const [vx, vy, vw, vh] = this.viewBox;
      for (const side of ['L', 'R'] as const) {
        const lm = this.handLandmarks[side];
        const curl = this.cCurl[side] * this.cArmBlend[side];
        if (!lm || lm.length < 21 || curl < 0.02) continue;
        // Compute live palm center in photo px (avg of wrist 0 + MCPs 5, 9, 13, 17)
        const px = (idx: number): P => [vx + lm[idx][0] * vw, vy + lm[idx][1] * vh];
        const p0 = px(0), p5 = px(5), p9 = px(9), p13 = px(13), p17 = px(17);
        const palmCx = (p0[0] + p5[0] + p9[0] + p13[0] + p17[0]) / 5;
        const palmCy = (p0[1] + p5[1] + p9[1] + p13[1] + p17[1]) / 5;
        const palmR = Math.max(8, far(p0, p9));
        // Pull each photographed fingertip group (thumb 2-4, index 6-8, mid 10-12, ring 14-16, pinky 18-20) softly toward palm center
        const tips: P[] = [px(4), px(8), px(12), px(16), px(20)];
        const reach = palmR * 0.62;
        for (let i = 0; i < rest.length; i += 2) {
          const rx = rest[i], ry = rest[i + 1];
          let dx = 0, dy = 0;
          for (let k = 0; k < 5; k++) {
            const tp = tips[k];
            const d = Math.hypot(rx - tp[0], ry - tp[1]);
            if (d >= reach) continue;
            const w = (1 - d / reach) * (1 - d / reach) * curl * 0.24;
            dx += (palmCx - tp[0]) * w;
            dy += (palmCy - tp[1]) * w;
          }
          if (dx || dy) {
            to[i] += dx;
            to[i + 1] += dy;
          }
        }
      }
    }
    return to;
  }
}

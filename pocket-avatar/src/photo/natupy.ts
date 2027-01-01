// NatuPy (MIT, Copyright (c) 2026 るー @ru__ru__ru__ru) — pure TypeScript port integrated into Pocket Avatar.
// Reproduces the exact 5-DOF nonlinear reduced-order ODE solver, history lag regression,
// 400 mL bra readout terms, and arm/drive helpers from NatuPy/src/natupy/model.py & drive.py.
// For adult bodies only (requires adult: true).

export const GRAVITY = 9.80665;
export const VOLUMES_ML = [100, 200, 300, 400, 534.21, 635.07, 743.54, 859.93, 984.55] as const;
export const MAX_VOLUME_ML = VOLUMES_ML[VOLUMES_ML.length - 1];
export const CONDITIONS = ['none', 'bra', 'sports', 'bikini'] as const;
export const POINTS = [
  'T1', 'T2',
  'U1', 'U2', 'U3', 'U4', 'U5',
  'M1', 'M2', 'M3', 'M4', 'M5',
  'N1', 'N2', 'N3', 'N4', 'N5',
  'B2', 'B3',
] as const;
export const AT_REST = [0, -GRAVITY, 0, 0, 0, 0, 0, 0, 0] as const;
export const SOFTNESS_RANGE = [1.0, 2.0] as const;
export const DAMPING_RANGE = [0.25, 1.0] as const;

export type VolumeMl = (typeof VOLUMES_ML)[number];
export type Condition = (typeof CONDITIONS)[number];
export type PointName = (typeof POINTS)[number];
export type Vec3 = [number, number, number];
export type Mat3 = [Vec3, Vec3, Vec3];
export type Side = 'L' | 'R';
export type PointMap = Record<PointName, Vec3>;

export type NatuPyConfig = {
  volume: number;
  condition: Condition;
  adult: true;
  softness?: number;
  damping?: number;
  /** Visual amplification factor for the mesh deformation (1.0 = exact FEM scale). */
  gain?: number;
  /** Speech-coupled breathing pulse scale (0 = pure Stand kinematics). */
  speechGain?: number;
  /** Motion profile driving the articulated Stand skeleton (`idle_stand`, `talking`, `walk_sway`, `run_unseen`, `dance`, `bounce`). */
  motion?: string;
  /** Overall Stand body sway amplitude multiplier (0 = locked torso, 1 = natural, 2.5 = expressive). */
  bodyGain?: number;
  /** Manual horizontal chest offset (fraction of shoulder width, -0.4..+0.4). */
  offsetX?: number;
  /** Manual vertical chest offset relative to default 0.38× shoulderW (-0.4..+0.45). */
  offsetY?: number;
  /** Overall chest rig size multiplier (0.55..1.80). */
  rigScale?: number;
  /** Horizontal breast spacing multiplier (0.65..1.50). */
  spreadX?: number;
  /** Base URL serving the 36 JSON files (`<volume>_<condition>.json`). */
  dataUrl?: string;
};

export type NatuPyTelemetry = {
  t: number;
  leftN3Mm: Vec3;
  rightN3Mm: Vec3;
  peakMm: number;
  volume: number;
  condition: Condition;
  /** Optional normalized (0..1 of rendered avatar canvas) coordinates for live overlay drawing. */
  overlay?: {
    restL: [number, number][];
    restR: [number, number][];
    ptsL: [number, number][];
    ptsR: [number, number][];
    magL: number[];
    magR: number[];
    box: [number, number, number, number];
    joints: Record<number, [number, number]>;
  };
};

type StrapDef = { direction: number[]; slack: number; damping: number };
type DynamicsData = {
  center: number[];
  force: number[][];
  spin: number[][];
  spin_squared: number[][];
  arm: number[];
  corner: number;
  stiffness: number[][];
  damping: number[][];
  straps: StrapDef[];
  stop: { radius: number; stiffness: number };
};
type PointData = { rest: Vec3; weights: number[][]; limit: number };
type Readout400Data = {
  memory: { tau: number[]; level: number; arm_weight: number };
  memory_weights: number[][];
  state_weights: number[][];
  vertical: number[];
  vertical_level: number;
  vertical_soften: number;
};
export type NatuPyCoeff = {
  dynamics: DynamicsData;
  readout: { bend_limit: number; points: Record<PointName, PointData> };
  readout400?: Readout400Data;
  history: { cap_mm: number; weights: number[][] };
};

const DOF = 5;
const MAX_STEP = 0.002;
const REFERENCE_ML = 743.54;
const ARM_SWING_DEG = 62.0;

const dot = (a: ArrayLike<number>, b: ArrayLike<number>): number => {
  let s = 0;
  for (let i = 0; i < a.length; i++) s += a[i] * b[i];
  return s;
};
const cross = (a: ArrayLike<number>, b: ArrayLike<number>): Vec3 => [
  a[1] * b[2] - a[2] * b[1],
  a[2] * b[0] - a[0] * b[2],
  a[0] * b[1] - a[1] * b[0],
];
const saturate = (x: number): number => x / Math.sqrt(1.0 + x * x);
const hinge = (x: number, w: number): number => 0.5 * (x + Math.sqrt(x * x + w * w));
const hingeSlope = (x: number, w: number): number => 0.5 * (1.0 + x / Math.sqrt(x * x + w * w));
const lag = (y: number[], u0: number[], u1: number[], dt: number, tau: number): number[] => {
  const q = dt / tau;
  const e = Math.exp(-q);
  const m = -Math.expm1(-q) / q;
  const out = new Array<number>(y.length);
  for (let i = 0; i < y.length; i++) out[i] = e * y[i] + (m - e) * u0[i] + (1.0 - m) * u1[i];
  return out;
};

function solve(m: number[][], y: number[]): number[] {
  const n = y.length;
  for (let k = 0; k < n; k++) {
    for (let j = k + 1; j < n; j++) {
      const q = m[j][k] / m[k][k];
      for (let i = k; i < n; i++) m[j][i] -= q * m[k][i];
      y[j] -= q * y[k];
    }
  }
  const x = new Array<number>(n).fill(0);
  for (let k = n - 1; k >= 0; k--) {
    let s = y[k];
    for (let j = k + 1; j < n; j++) s -= m[k][j] * x[j];
    x[k] = s / m[k][k];
  }
  return x;
}

class Dynamics {
  private c: DynamicsData;
  center: number[];
  force: number[][];
  spin: number[][];
  spinSquared: number[][];
  arm: number[];
  corner: number;
  stopRadius: number;
  stopStiffness: number;
  stiffness!: number[][];
  damping!: number[][];
  straps!: Array<[number[], number, number, number]>;
  z = new Array<number>(DOF).fill(0);
  v = new Array<number>(DOF).fill(0);

  constructor(c: DynamicsData) {
    this.c = c;
    this.center = c.center;
    this.force = c.force;
    this.spin = c.spin;
    this.spinSquared = c.spin_squared;
    this.arm = c.arm;
    this.corner = c.corner;
    this.stopRadius = c.stop.radius;
    this.stopStiffness = c.stop.stiffness;
    this.tune(1.0, 1.0);
  }

  tune(softness: number, damping: number) {
    const k = 1.0 / Math.sqrt(softness);
    this.stiffness = this.c.stiffness.map(row => row.map(x => x / softness));
    this.damping = this.c.damping.map(row => row.map(x => x * damping));
    this.straps = this.c.straps.map(s => [
      s.direction.map(x => x * k),
      s.slack,
      s.damping * damping,
      hinge(-s.slack, this.corner),
    ]);
  }

  step(dt: number, d0: number[], d1: number[], arm0: number, arm1: number) {
    const n = Math.max(1, Math.ceil(dt / MAX_STEP - 1e-9));
    const h = dt / n;
    const interp = new Array<number>(9);
    for (let i = 0; i < n; i++) {
      const q = (i + 0.5) / n;
      for (let j = 0; j < 9; j++) interp[j] = d0[j] + (d1[j] - d0[j]) * q;
      this.substep(h, interp, arm0 + (arm1 - arm0) * q);
    }
  }

  private substep(h: number, d: number[], arm: number) {
    const { z, v } = this;
    const f: Vec3 = [d[0], d[1], d[2]];
    const w: Vec3 = [d[3], d[4], d[5]];
    const a: Vec3 = [d[6], d[7], d[8]];
    const r: Vec3 = [this.center[0], this.center[1], this.center[2]];
    const rv: Vec3 = [0, 0, 0];
    for (let k = 0; k < DOF; k++) {
      const fk = this.force[k];
      for (let i = 0; i < 3; i++) {
        r[i] += fk[i] * z[k];
        rv[i] += fk[i] * v[k];
      }
    }
    const euler = cross(a, r);
    const cent = cross(w, cross(w, r));
    const cor = cross(w, rv);
    const u: Vec3 = [
      f[0] - euler[0] - cent[0] - 2 * cor[0],
      f[1] - euler[1] - cent[1] - 2 * cor[1] + GRAVITY,
      f[2] - euler[2] - cent[2] - 2 * cor[2],
    ];
    const ww = [w[0] * w[0], w[1] * w[1], w[2] * w[2], w[0] * w[1], w[1] * w[2], w[0] * w[2]];
    const g = new Array<number>(DOF);
    const m: number[][] = new Array(DOF);
    for (let k = 0; k < DOF; k++) {
      let gk = this.arm[k] * arm + dot(this.spinSquared[k], ww) - dot(this.stiffness[k], z);
      for (let i = 0; i < 3; i++) gk += this.force[k][i] * u[i] + this.spin[k][i] * a[i];
      g[k] = gk;
      const row = new Array<number>(DOF);
      for (let j = 0; j < DOF; j++) row[j] = (k === j ? 1.0 : 0.0) + h * this.damping[k][j];
      m[k] = row;
    }
    for (const [dir, slack, damp, preload] of this.straps) {
      const stretch = dot(dir, z) - slack;
      const tension = hinge(stretch, this.corner) - preload;
      const hd = h * damp * hingeSlope(stretch, this.corner);
      for (let k = 0; k < DOF; k++) {
        g[k] -= dir[k] * tension;
        for (let j = 0; j < DOF; j++) m[k][j] += hd * dir[k] * dir[j];
      }
    }
    const size = Math.sqrt(dot(z, z));
    if (size > this.stopRadius) {
      const c = this.stopStiffness * (size - this.stopRadius) / size;
      for (let k = 0; k < DOF; k++) g[k] -= c * z[k];
    }
    const rhs = new Array<number>(DOF);
    for (let k = 0; k < DOF; k++) rhs[k] = v[k] + h * g[k];
    this.v = solve(m, rhs);
    for (let k = 0; k < DOF; k++) z[k] += h * this.v[k];
  }
}

class History {
  static readonly LAGS = [0.018, 0.075, 0.24] as const;
  static readonly CASCADE = 0.030;
  private last: number[] | null = null;
  private single: number[][] = [];
  private triple: number[][] = [];

  private static features(d: number[], p: number): number[] {
    const a = saturate(d[0] / 5);
    const b = saturate((d[1] + GRAVITY) / 5);
    const c = saturate(d[2] / 5);
    const u = saturate(d[3] / 2.5);
    const v = saturate(d[4] / 2.5);
    const w = saturate(d[5] / 2.5);
    const x = saturate(d[6] / 25);
    const y = saturate(d[7] / 25);
    const z = saturate(d[8] / 25);
    return [
      a, b, c, p, p * Math.abs(p), p * p, b * Math.abs(b), a * a, c * c, b * p,
      u, v, w, x, y, z,
      v * v, v * w, u * v, u * u, w * w, y * y, y * v, v * p, y * p, u * p, w * p,
      v * a, v * b, v * c, y * a, y * b, y * c, Math.abs(v) * v, Math.abs(y) * y,
      y * z, v * z, y * w, x * v,
      v * v * v, v * v * y, y * y * v, b * b, b * c, a * c, a * b, p * a, p * c, p * y * y,
    ];
  }

  step(dt: number, d: number[], p: number): number[] {
    const f = History.features(d, p);
    if (!this.last) {
      this.single = [f, f, f];
      this.triple = [f, f, f];
    } else {
      this.single = this.single.map((s, i) => lag(s, this.last!, f, dt, History.LAGS[i]));
      let before = this.last;
      let now = f;
      const next: number[][] = [];
      for (const stage of this.triple) {
        const updated = lag(stage, before, now, dt, History.CASCADE);
        before = stage;
        now = updated;
        next.push(updated);
      }
      this.triple = next;
    }
    this.last = f;
    return this.single[0].concat(this.single[1], this.single[2], this.triple[2]);
  }
}

class Readout400Bra {
  static readonly ENERGY_LAG = 0.13;
  private c: Readout400Data;
  private last: { x: number[]; energy: number } | null = null;
  private energy = 0;
  private lags: number[][] = [];

  constructor(c: Readout400Data) {
    this.c = c;
  }

  step(dt: number, d: number[], p: number, z: number[], v: number[], xyz: number[]): number[] {
    const x = [p, d[0], d[1] + GRAVITY, d[2], d[6] * 0.1, d[7] * 0.1, d[8] * 0.1];
    let energy = this.c.memory.arm_weight * p * p;
    for (let i = 1; i < x.length; i++) energy += x[i] * x[i];
    if (!this.last) {
      this.energy = energy;
      this.lags = [x, x, x];
    } else {
      this.energy = lag([this.energy], [this.last.energy], [energy], dt, Readout400Bra.ENERGY_LAG)[0];
      this.lags = this.lags.map((s, i) => lag(s, this.last!.x, x, dt, this.c.memory.tau[i]));
    }
    this.last = { x, energy };
    const q = this.energy;
    const [a, b, c] = this.lags;

    const gate = 1.0 / (1.0 + Math.max(0, q) / (this.c.memory.level * this.c.memory.level));
    const arm = [a[0], b[0], c[0], p - a[0]];
    const f1 = arm.concat(
      this.lags.map(s => s[0] * Math.abs(s[0])),
      this.lags.map(s => s[0] * s[0]),
      arm.map(t => gate * t),
      a.slice(1).map(t => gate * t * 0.1),
      b.slice(1).map(t => gate * t * 0.1),
    );
    const out = xyz.map((t, i) => t + 0.001 * dot(f1, this.c.memory_weights[i]));
    const weight = 1.0 / (1.0 + Math.pow(Math.max(0, q) / (this.c.vertical_level * this.c.vertical_level), 2));
    for (let i = 0; i < this.c.vertical.length; i++) {
      const k = 3 * i + 1;
      out[k] += weight * ((1.0 + this.c.vertical[i]) * xyz[k] - out[k]);
    }
    const f2 = z
      .map(t => saturate(t / 0.009))
      .concat(
        v.map(t => saturate(t / 0.28)),
        [p, a[0], b[0], c[0], Math.abs(p) * p, p * p],
        a.slice(1).map(t => 0.1 * t),
        b.slice(1).map(t => 0.1 * t),
      );
    for (let i = 0; i < out.length; i++) out[i] += 0.001 * dot(this.c.state_weights[i], f2);
    const ratio = 1.0 - this.c.vertical_soften / (1.0 + Math.pow(q / 16.0, 2));
    for (let i = 1; i < out.length; i += 3) out[i] *= ratio;
    return out;
  }
}

export function armSwing(leftDeg: number, rightDeg: number): number {
  return Math.max(-1.0, Math.min(1.0, (leftDeg - rightDeg) / ARM_SWING_DEG));
}

function relativeRot(a: Mat3, b: Mat3): Mat3 {
  const out: Mat3 = [[0, 0, 0], [0, 0, 0], [0, 0, 0]];
  for (let i = 0; i < 3; i++)
    for (let j = 0; j < 3; j++)
      out[i][j] = a[0][i] * b[0][j] + a[1][i] * b[1][j] + a[2][i] * b[2][j];
  return out;
}

function rotVector(r: Mat3): Vec3 {
  const axis: Vec3 = [r[2][1] - r[1][2], r[0][2] - r[2][0], r[1][0] - r[0][1]];
  const sine = Math.sqrt(axis[0] * axis[0] + axis[1] * axis[1] + axis[2] * axis[2]) / 2;
  const angle = Math.atan2(sine, (r[0][0] + r[1][1] + r[2][2] - 1) / 2);
  const k = angle < 1e-6 ? 0.5 : angle / (2 * sine);
  return [k * axis[0], k * axis[1], k * axis[2]];
}

function splineSecondDeriv(y: number[], h: number): number[] {
  const n = y.length;
  const c = new Array<number>(n).fill(0);
  const d = new Array<number>(n).fill(0);
  const s = new Array<number>(n).fill(0);
  for (let i = 1; i < n - 1; i++) {
    const m = 4 - c[i - 1];
    c[i] = 1 / m;
    d[i] = ((6 * (y[i + 1] - 2 * y[i] + y[i - 1])) / (h * h) - d[i - 1]) / m;
  }
  for (let i = n - 2; i > 0; i--) s[i] = d[i] - c[i] * s[i + 1];
  s[0] = s[1];
  s[n - 1] = s[n - 2];
  return s;
}

export function driveFromPoses(positions: Vec3[], rotations: Mat3[], fps: number, loop = false): number[][] {
  const n = positions.length;
  if (n !== rotations.length || n < 3 || !(fps > 0)) {
    throw new Error('need at least 3 frames, as many rotations as positions, and fps > 0');
  }
  if (loop) {
    const pad = 12;
    const pPad: Vec3[] = [];
    const rPad: Mat3[] = [];
    for (let i = -pad; i < n + pad; i++) {
      const idx = ((i % n) + n) % n;
      pPad.push(positions[idx]);
      rPad.push(rotations[idx]);
    }
    return driveFromPoses(pPad, rPad, fps, false).slice(pad, pad + n);
  }
  const h = 1.0 / fps;
  const a0 = splineSecondDeriv(positions.map(p => p[0]), h);
  const a1 = splineSecondDeriv(positions.map(p => p[1]), h);
  const a2 = splineSecondDeriv(positions.map(p => p[2]), h);
  const turn: Vec3[] = [];
  for (let i = 0; i < n - 1; i++) {
    const rv = rotVector(relativeRot(rotations[i], rotations[i + 1]));
    turn.push([rv[0] / h, rv[1] / h, rv[2] / h]);
  }
  const omega: Vec3[] = [turn[0]];
  for (let i = 0; i < turn.length - 1; i++) {
    omega.push([(turn[i][0] + turn[i + 1][0]) / 2, (turn[i][1] + turn[i + 1][1]) / 2, (turn[i][2] + turn[i + 1][2]) / 2]);
  }
  omega.push(turn[turn.length - 1]);
  const alphaMid: Vec3[] = [];
  for (let i = 0; i < turn.length - 1; i++) {
    alphaMid.push([(turn[i + 1][0] - turn[i][0]) / h, (turn[i + 1][1] - turn[i][1]) / h, (turn[i + 1][2] - turn[i][2]) / h]);
  }
  const alpha: Vec3[] = [alphaMid[0], ...alphaMid, alphaMid[alphaMid.length - 1]];
  const out: number[][] = [];
  for (let i = 0; i < n; i++) {
    const r = rotations[i];
    const world: Vec3 = [-a0[i], -a1[i] - GRAVITY, -a2[i]];
    out.push([
      r[0][0] * world[0] + r[1][0] * world[1] + r[2][0] * world[2],
      r[0][1] * world[0] + r[1][1] * world[1] + r[2][1] * world[2],
      r[0][2] * world[0] + r[1][2] * world[1] + r[2][2] * world[2],
      omega[i][0], omega[i][1], omega[i][2],
      alpha[i][0], alpha[i][1], alpha[i][2],
    ]);
  }
  return out;
}

export class SwayModel {
  readonly volumeMl: number;
  readonly condition: Condition;
  readonly side: Side;
  readonly rest: PointMap;
  softness = 1.0;
  damping = 1.0;

  private sign: number;
  private points: PointData[];
  private dynamics!: Dynamics;
  private history!: History;
  private extra: Readout400Bra | null = null;
  private force: Vec3 = [0, 0, 0];
  private last: { d: number[]; p: number } | null = null;

  constructor(
    coeff: NatuPyCoeff,
    volumeMl: number,
    condition: Condition,
    opts: { adult: boolean; side?: Side; softness?: number; damping?: number },
  ) {
    if (opts.adult !== true) throw new Error('This model is for adult bodies only. Pass adult: true to confirm.');
    if (!(CONDITIONS as readonly string[]).includes(condition)) throw new Error(`Invalid condition: ${condition}`);
    if (!(VOLUMES_ML as readonly number[]).includes(volumeMl)) throw new Error(`Invalid volumeMl: ${volumeMl}`);
    const side: Side = opts.side ?? 'L';
    this.volumeMl = volumeMl;
    this.condition = condition;
    this.side = side;
    this.sign = side === 'L' ? 1.0 : -1.0;
    this.coeff = coeff;
    this.points = POINTS.map(k => coeff.readout.points[k]);
    const rest = {} as PointMap;
    POINTS.forEach((k, i) => {
      const r = this.points[i].rest;
      rest[k] = [this.sign * r[0], r[1], r[2]];
    });
    this.rest = rest;
    this.tune({ softness: opts.softness ?? 1.0, damping: opts.damping ?? 1.0 });
    this.reset();
  }

  private coeff: NatuPyCoeff;

  tune({ softness, damping }: { softness?: number; damping?: number }) {
    const s = softness ?? this.softness;
    const d = damping ?? this.damping;
    if (s < SOFTNESS_RANGE[0] || s > SOFTNESS_RANGE[1]) throw new Error(`softness must be within 1 to 2: ${s}`);
    if (d < DAMPING_RANGE[0] || d > DAMPING_RANGE[1]) throw new Error(`damping must be within 0.25 to 1: ${d}`);
    this.softness = s;
    this.damping = d;
    if (this.dynamics) this.dynamics.tune(s, d);
  }

  reset() {
    this.dynamics = new Dynamics(this.coeff.dynamics);
    this.dynamics.tune(this.softness, this.damping);
    this.history = new History();
    this.extra = this.coeff.readout400 ? new Readout400Bra(this.coeff.readout400) : null;
    this.force = [0, 0, 0];
    this.last = null;
  }

  step(dt: number, drive: ArrayLike<number>, arm = 0.0): PointMap {
    if (drive.length !== 9 || !(dt > 0) || !Number.isFinite(dt) || !Number.isFinite(arm)) {
      throw new Error('step() needs dt > 0 and nine finite drive values');
    }
    let d: number[] = Array.from(drive);
    let p = arm;
    if (Math.abs(p) > 1.00001) throw new Error(`arm must be within -1 to 1: ${arm}`);
    if (this.side === 'R') {
      d = [-d[0], d[1], d[2], d[3], -d[4], -d[5], d[6], -d[7], -d[8]];
      p = -p;
    }
    if (this.last) {
      this.dynamics.step(dt, this.last.d, d, this.last.p, p);
      if (this.volumeMl !== REFERENCE_ML) {
        this.force = lag(this.force, this.forceAtRest(this.last.d), this.forceAtRest(d), dt, 0.015) as Vec3;
      }
    }
    this.last = { d, p };
    let out = this.read(p);
    if (this.extra) out = this.extra.step(dt, d, p, this.dynamics.z, this.dynamics.v, out);
    const hist = this.history.step(dt, d, p);
    const cap = this.coeff.history.cap_mm;
    const hw = this.coeff.history.weights;
    for (let i = 0; i < out.length; i++) {
      const val = dot(hw[i], hist);
      out[i] += 0.001 * Math.max(-cap, Math.min(cap, val));
    }
    const res = {} as PointMap;
    POINTS.forEach((k, i) => {
      res[k] = [this.sign * out[3 * i], out[3 * i + 1], out[3 * i + 2]];
    });
    return res;
  }

  private forceAtRest(d: number[]): Vec3 {
    const r = this.dynamics.center;
    const w: Vec3 = [d[3], d[4], d[5]];
    const a: Vec3 = [d[6], d[7], d[8]];
    const euler = cross(a, r);
    const cent = cross(w, cross(w, r));
    return [d[0] - euler[0] - cent[0], d[1] - euler[1] - cent[1] + GRAVITY, d[2] - euler[2] - cent[2]];
  }

  private read(p: number): number[] {
    const { z, v } = this.dynamics;
    const limit = this.coeff.readout.bend_limit;
    const bent = z.map(t => t / Math.sqrt(1 + (t / limit) * (t / limit)));
    const f: number[] = [...z, p];
    for (let i = 0; i < DOF; i++)
      for (let j = i; j < DOF; j++) f.push(bent[i] * bent[j]);
    if (this.volumeMl !== REFERENCE_ML) {
      f.push(p * Math.abs(p), p * p);
      for (let i = 0; i < DOF; i++) f.push(v[i] / Math.sqrt(1 + (v[i] / 0.9) * (v[i] / 0.9)));
      for (let i = 0; i < 3; i++) f.push(this.force[i] / Math.sqrt(1 + (this.force[i] / 23) * (this.force[i] / 23)));
    }
    const out: number[] = [];
    for (const pt of this.points) {
      let dx = dot(f, pt.weights[0]);
      let dy = dot(f, pt.weights[1]);
      let dz = dot(f, pt.weights[2]);
      const size = Math.sqrt(dx * dx + dy * dy + dz * dz);
      const cap = pt.limit;
      if (size > cap) {
        const s = (cap + 0.5 * cap * (1 - Math.exp(-(size - cap) / (0.5 * cap)))) / size;
        dx *= s; dy *= s; dz *= s;
      }
      out.push(dx, dy, dz);
    }
    return out;
  }
}

const coeffCache = new Map<string, Promise<NatuPyCoeff>>();

/** Fetch and cache a NatuPy coefficient JSON pack (`<volume>_<condition>.json`). */
export function loadNatuPyCoeff(volumeMl: number, condition: Condition, dataUrl = '/natupy-data/'): Promise<NatuPyCoeff> {
  const key = `${volumeMl}_${condition}`;
  const fullUrl = `${dataUrl.endsWith('/') ? dataUrl : dataUrl + '/'}${key}.json`;
  let p = coeffCache.get(fullUrl);
  if (!p) {
    p = fetch(fullUrl).then(r => {
      if (!r.ok) throw new Error(`Failed to load NatuPy data ${key}.json (${r.status})`);
      return r.json() as Promise<NatuPyCoeff>;
    });
    coeffCache.set(fullUrl, p);
  }
  return p;
}

type WeightedVert = { vi: number; idx: Uint8Array; w: Float32Array };

/**
 * Couples NatuPy's 5-DOF L/R SwayModels directly to Pocket Avatar's `Stand` triangle mesh.
 * Tracks thorax motion (position, roll, breathing, arm sway, optional speech energy),
 * steps both SwayModels in real time, and displaces chest vertices via precomputed
 * Gaussian RBF weights (same formula as NatuPy's examples/character.py).
 */
export class NatuPyCoupler {
  readonly left: SwayModel;
  readonly right: SwayModel;
  gain: number;
  speechGain: number;
  motion: string;
  bodyGain: number;
  offsetX: number;
  offsetY: number;
  rigScale: number;
  spreadX: number;
  private restVerts: Float32Array;
  private basePxPerMetre: number;
  private pxPerMetre: number;
  private vertsL: WeightedVert[] = [];
  private vertsR: WeightedVert[] = [];
  private prevPos: [number, number] | null = null;
  private prevVel: [number, number] = [0, 0];
  private prevAngle = 0;
  private prevOmega = 0;
  private lastTelem: NatuPyTelemetry | null = null;
  private viewBox: [number, number, number, number] = [0, 0, 1, 1];
  private chestCenterRest: [number, number];
  private shoulderW: number;

  constructor(
    coeff: NatuPyCoeff,
    cfg: NatuPyConfig,
    rest: Float32Array,
    chestCenter: [number, number],
    shoulderWidthPx: number,
    viewBox?: [number, number, number, number],
  ) {
    if (cfg.adult !== true) throw new Error('NatuPy requires adult: true');
    this.chestCenterRest = [chestCenter[0], chestCenter[1]];
    this.shoulderW = shoulderWidthPx;
    if (viewBox) this.viewBox = viewBox;
    this.left = new SwayModel(coeff, cfg.volume, cfg.condition, {
      adult: true,
      side: 'L',
      softness: cfg.softness ?? 1.0,
      damping: cfg.damping ?? 1.0,
    });
    this.right = new SwayModel(coeff, cfg.volume, cfg.condition, {
      adult: true,
      side: 'R',
      softness: cfg.softness ?? 1.0,
      damping: cfg.damping ?? 1.0,
    });
    this.gain = cfg.gain ?? 1.0;
    this.speechGain = cfg.speechGain ?? 1.0;
    this.motion = cfg.motion ?? 'idle_stand';
    this.bodyGain = cfg.bodyGain ?? 1.0;
    this.offsetX = cfg.offsetX ?? 0;
    this.offsetY = cfg.offsetY ?? 0;
    this.rigScale = Math.max(0.55, Math.min(1.8, cfg.rigScale ?? 1.0));
    this.spreadX = Math.max(0.65, Math.min(1.5, cfg.spreadX ?? 1.0));
    this.restVerts = rest;
    // Adult average biacromial shoulder breadth ≈ 0.36 m maps shoulder width px -> metres.
    this.basePxPerMetre = Math.max(80, shoulderWidthPx / 0.36);
    this.pxPerMetre = this.basePxPerMetre * this.rigScale;
    this.rebuildWeights();
  }

  private rebuildWeights() {
    const cx = this.chestCenterRest[0] + this.offsetX * this.shoulderW;
    const cy = this.chestCenterRest[1] + (0.38 + this.offsetY) * this.shoulderW;
    this.pxPerMetre = this.basePxPerMetre * this.rigScale;
    this.buildWeights(this.restVerts, cx, cy);
  }

  private buildWeights(rest: Float32Array, cx: number, cy: number) {
    const spread = 0.032;
    const reach = 0.076;
    const buildSide = (model: SwayModel): WeightedVert[] => {
      const pts = POINTS.map(k => [
        cx + model.rest[k][0] * this.pxPerMetre * this.spreadX,
        cy - model.rest[k][1] * this.pxPerMetre,
      ]);
      const out: WeightedVert[] = [];
      for (let vi = 0; vi < rest.length; vi += 2) {
        const vx = rest[vi];
        const vy = rest[vi + 1];
        let minD = 1e9;
        let sumW = 0;
        const raw = new Float32Array(19);
        for (let k = 0; k < 19; k++) {
          const d = Math.hypot(vx - pts[k][0], vy - pts[k][1]) / this.pxPerMetre;
          if (d < minD) minD = d;
          const w = Math.exp(-0.5 * (d / spread) * (d / spread));
          raw[k] = w;
          sumW += w;
        }
        if (minD >= reach || sumW < 1e-6) continue;
        const q = 1.0 - minD / reach;
        const fade = q * q * (3.0 - 2.0 * q);
        const keepIdx: number[] = [];
        const keepW: number[] = [];
        for (let k = 0; k < 19; k++) {
          const w = (fade * raw[k]) / sumW;
          if (w > 1e-3) {
            keepIdx.push(k);
            keepW.push(w);
          }
        }
        if (keepIdx.length) out.push({ vi, idx: Uint8Array.from(keepIdx), w: Float32Array.from(keepW) });
      }
      return out;
    };
    this.vertsL = buildSide(this.left);
    this.vertsR = buildSide(this.right);
  }

  tune(opts: {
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
    if (opts.softness !== undefined || opts.damping !== undefined) {
      this.left.tune({ softness: opts.softness, damping: opts.damping });
      this.right.tune({ softness: opts.softness, damping: opts.damping });
    }
    if (opts.gain !== undefined) this.gain = opts.gain;
    if (opts.speechGain !== undefined) this.speechGain = opts.speechGain;
    if (opts.motion !== undefined) this.motion = opts.motion;
    if (opts.bodyGain !== undefined) this.bodyGain = opts.bodyGain;
    let needRebuild = false;
    if (opts.offsetX !== undefined) { this.offsetX = Math.max(-0.4, Math.min(0.4, opts.offsetX)); needRebuild = true; }
    if (opts.offsetY !== undefined) { this.offsetY = Math.max(-0.4, Math.min(0.45, opts.offsetY)); needRebuild = true; }
    if (opts.rigScale !== undefined) { this.rigScale = Math.max(0.55, Math.min(1.8, opts.rigScale)); needRebuild = true; }
    if (opts.spreadX !== undefined) { this.spreadX = Math.max(0.65, Math.min(1.5, opts.spreadX)); needRebuild = true; }
    if (needRebuild) this.rebuildWeights();
  }

  get telemetry(): NatuPyTelemetry | null {
    return this.lastTelem;
  }

  /**
   * Step NatuPy using Stand's live thorax pose and displace `to` vertex buffer in place.
   * cx, cy: chest bone position in photo pixels. angleRad: roll angle. arm: -1..1.
   * speech: 0..1 speaking amplitude envelope (adds subtle chest impulse while talking).
   */
  apply(to: Float32Array, t: number, dt: number, cx: number, cy: number, angleRad: number, arm = 0, speech = 0, contactFx = 0, contactFy = 0) {
    const safeDt = Math.max(1 / 240, Math.min(0.05, dt || 1 / 60));
    const px = cx / this.pxPerMetre;
    const py = -cy / this.pxPerMetre;
    let ax = 0, ay = 0, omega = 0, alpha = 0;
    if (this.prevPos) {
      const vx = (px - this.prevPos[0]) / safeDt;
      const vy = (py - this.prevPos[1]) / safeDt;
      ax = Math.max(-45, Math.min(45, (vx - this.prevVel[0]) / safeDt));
      ay = Math.max(-45, Math.min(45, (vy - this.prevVel[1]) / safeDt));
      omega = Math.max(-8, Math.min(8, (angleRad - this.prevAngle) / safeDt));
      alpha = Math.max(-80, Math.min(80, (omega - this.prevOmega) / safeDt));
      this.prevVel = [vx, vy];
    }
    this.prevPos = [px, py];
    this.prevAngle = angleRad;
    this.prevOmega = omega;

    // Realistic thorax inertial drive matching the selected motion profile
    // (real nonlinear 5-DOF SwayModel response: straps, volume mass, softness & damping all matter!).
    const g = Math.max(0, Math.min(2.5, this.bodyGain));
    let extraFx = 0, extraFy = 0, extraWz = 0, extraWy = 0, extraAy = 0, extraArm = 0;
    if (this.motion === 'idle_stand') {
      // Gentle breathing + postural sway impulse so live avatar feels subtly alive
      extraFy = g * (1.2 * Math.sin(t * 1.45) + 0.6 * Math.sin(t * 2.9));
      extraFx = g * 0.45 * Math.sin(t * 0.9);
      extraWz = g * 0.08 * Math.sin(t * 0.9);
    } else if (this.motion === 'talking') {
      const talkAmp = Math.max(0.45, speech) * g;
      extraFy = talkAmp * (2.4 * Math.sin(t * 3.8) + 1.2 * Math.sin(t * 7.6 + 0.5));
      extraFx = talkAmp * 0.9 * Math.sin(t * 1.9 + 0.4);
      extraWz = talkAmp * 0.14 * Math.sin(t * 2.4);
      extraArm = talkAmp * 0.22 * Math.sin(t * 2.2);
    } else if (this.motion === 'walk_sway') {
      const a = t * Math.PI * 1.8; // 1.8 Hz steps
      extraFy = g * (5.2 * Math.cos(a) + 1.4 * Math.cos(2.0 * a - 0.5));
      extraFx = g * 1.6 * Math.sin(a * 0.5);
      extraWz = g * 0.22 * Math.sin(a * 0.5);
      extraWy = g * 0.5 * Math.sin(a * 0.5);
      extraAy = g * 1.5 * Math.cos(a * 0.5);
      extraArm = g * 0.45 * Math.sin(a * 0.5);
    } else if (this.motion === 'run_unseen' || this.motion === 'run_fitted') {
      const a = t * Math.PI * 2.8; // 2.8 Hz running footstrike cadence (~33-38 mm at 400 mL bra)
      extraFy = g * (11.5 * Math.cos(a) + 3.2 * Math.sin(2.0 * a));
      extraFx = g * 2.4 * Math.sin(a * 0.5);
      extraWz = g * 0.30 * Math.sin(a * 0.5);
      extraWy = g * 0.9 * Math.sin(a * 0.5);
      extraAy = g * 4.0 * Math.cos(a * 0.5);
      extraArm = g * 0.75 * Math.sin(a * 0.5);
    } else if (this.motion === 'bounce') {
      const a = t * Math.PI * 5.0; // 2.5 Hz vertical bounce
      extraFy = g * 9.5 * Math.cos(a);
    } else if (this.motion === 'dance') {
      const a = t * Math.PI * 1.5;
      extraFy = g * (5.0 * Math.cos(2.0 * a) + 1.8 * Math.sin(a));
      extraFx = g * 2.8 * Math.sin(a);
      extraWz = g * 0.35 * Math.sin(a + 0.3);
      extraWy = g * 0.7 * Math.sin(a * 0.5);
      extraArm = g * 0.45 * Math.sin(a);
    }

    // Speech-coupled chest excitation (syllable RMS from live AnalyserNode!) + external continuum-grasp impulse.
    const pulse = speech * this.speechGain * (3.2 * Math.sin(t * 14.0) + 1.6 * Math.sin(t * 6.5));
    const fx = -ax + extraFx + contactFx;
    const fy = -ay - GRAVITY + pulse + extraFy + contactFy;
    const c = Math.cos(angleRad);
    const s = Math.sin(angleRad);
    const drive = [
      c * fx + s * fy,
      -s * fx + c * fy,
      0,
      0,
      extraWy,
      omega + extraWz,
      0,
      extraAy,
      alpha,
    ];
    const safeArm = Math.max(-1, Math.min(1, arm + extraArm));
    const dL = this.left.step(safeDt, drive, safeArm);
    const dR = this.right.step(safeDt, drive, safeArm);
    const scale = this.pxPerMetre * this.gain;

    let peakM = 0;
    const dLArr = POINTS.map(k => {
      const v = dL[k];
      peakM = Math.max(peakM, Math.hypot(v[0], v[1]));
      return [v[0] * scale, -v[1] * scale];
    });
    const dRArr = POINTS.map(k => {
      const v = dR[k];
      peakM = Math.max(peakM, Math.hypot(v[0], v[1]));
      return [v[0] * scale, -v[1] * scale];
    });

    const addSide = (verts: WeightedVert[], disp: number[][]) => {
      for (const mv of verts) {
        let ux = 0, uy = 0;
        for (let i = 0; i < mv.idx.length; i++) {
          const w = mv.w[i];
          const p = disp[mv.idx[i]];
          ux += w * p[0];
          uy += w * p[1];
        }
        to[mv.vi] += c * ux - s * uy;
        to[mv.vi + 1] += s * ux + c * uy;
      }
    };
    addSide(this.vertsL, dLArr);
    addSide(this.vertsR, dRArr);

    const n3L = dL.N3;
    const n3R = dR.N3;
    const [vx, vy, vw, vh] = this.viewBox;
    const norm = (pxX: number, pxY: number): [number, number] => [(pxX - vx) / (vw || 1), (pxY - vy) / (vh || 1)];
    // Map chest center offset from shoulder midpoint using the live thorax transform + manual calibration
    const apexOffX = this.offsetX * this.shoulderW;
    const apexOffY = (0.38 + this.offsetY) * this.shoulderW;
    const chestNowX = cx + c * apexOffX - s * apexOffY;
    const chestNowY = cy + s * apexOffX + c * apexOffY;
    const restL: [number, number][] = [];
    const restR: [number, number][] = [];
    const ptsL: [number, number][] = [];
    const ptsR: [number, number][] = [];
    const magL: number[] = [];
    const magR: number[] = [];
    for (let i = 0; i < 19; i++) {
      const k = POINTS[i];
      const rl = this.left.rest[k];
      const rr = this.right.rest[k];
      const dl = dL[k];
      const dr = dR[k];
      const rxL = rl[0] * this.pxPerMetre * this.spreadX;
      const ryL = -rl[1] * this.pxPerMetre;
      const rxR = rr[0] * this.pxPerMetre * this.spreadX;
      const ryR = -rr[1] * this.pxPerMetre;
      restL.push(norm(chestNowX + c * rxL - s * ryL, chestNowY + s * rxL + c * ryL));
      restR.push(norm(chestNowX + c * rxR - s * ryR, chestNowY + s * rxR + c * ryR));
      ptsL.push(norm(chestNowX + c * (rxL + dLArr[i][0]) - s * (ryL + dLArr[i][1]), chestNowY + s * (rxL + dLArr[i][0]) + c * (ryL + dLArr[i][1])));
      ptsR.push(norm(chestNowX + c * (rxR + dRArr[i][0]) - s * (ryR + dRArr[i][1]), chestNowY + s * (rxR + dRArr[i][0]) + c * (ryR + dRArr[i][1])));
      magL.push(Math.hypot(dl[0], dl[1]) * 1000);
      magR.push(Math.hypot(dr[0], dr[1]) * 1000);
    }
    const halfW = 0.165 * this.pxPerMetre * this.spreadX;
    const topH = 0.105 * this.pxPerMetre;
    const botH = 0.075 * this.pxPerMetre;
    const boxPos = norm(chestNowX - halfW, chestNowY - topH);
    const boxEnd = norm(chestNowX + halfW, chestNowY + botH);
    this.lastTelem = {
      t,
      leftN3Mm: [n3L[0] * 1000, n3L[1] * 1000, n3L[2] * 1000],
      rightN3Mm: [n3R[0] * 1000, n3R[1] * 1000, n3R[2] * 1000],
      peakMm: peakM * 1000,
      volume: this.left.volumeMl,
      condition: this.left.condition,
      overlay: {
        restL,
        restR,
        ptsL,
        ptsR,
        magL,
        magR,
        box: [boxPos[0], boxPos[1], boxEnd[0] - boxPos[0], boxEnd[1] - boxPos[1]],
        joints: {},
      },
    };
  }
}

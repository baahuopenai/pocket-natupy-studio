// Cameras that blur the room (Portrait on a Mac, an iPhone or an iPad, video calls on Windows) cut the person out and lay a blurred copy of the whole picture
// behind them, the person included: a glow of skin and hair colour around the head. When the head moves, it either stays behind or comes along.
// Here the glow is measured and taken out: what is blurred further away is continued up to the person. Other photos are left alone.
import { box, edge, grow } from './plate';
const n = 512,
  N = n * n,
  MOST = 44; // how far a glow may reach, of 512 across
export type Halo = { reach: number; glow: number[]; busy: number; wall?: boolean; done?: boolean; who?: Float32Array };
/** For every spot outside, how far the person is, and which spot of theirs is nearest. */
function nearest(on: (i: number) => boolean) {
  const at = new Int32Array(N).fill(-1),
    d = new Float32Array(N).fill(1e9);
  for (let i = 0; i < N; i++)
    if (on(i)) {
      at[i] = i;
      d[i] = 0;
    }
  for (const [from, to, step] of [
    [0, n, 1],
    [n - 1, -1, -1],
  ])
    for (let v = from; v !== to; v += step)
      for (const w of [1, -1])
        for (let u = w > 0 ? 0 : n - 1; u >= 0 && u < n; u += w) {
          const i = v * n + u;
          if (!d[i]) continue;
          for (const [x, y] of [
            [-w, 0],
            [0, -step],
            [-w, -step],
            [w, -step],
          ]) {
            const e = u + x,
              f = v + y;
            if (e < 0 || e >= n || f < 0 || f >= n) continue;
            const j = at[f * n + e];
            if (j < 0) continue;
            const g = Math.hypot(u - (j % n), v - ((j / n) | 0));
            if (g < d[i]) {
              d[i] = g;
              at[i] = j;
            }
          }
        }
  return { at, d };
}
/** In a photo with a blurred room, what is sharp is the person: added to what the network is sure of (both 512 x 512), as far as it hangs together with them. */
export function sharp(I: Float32Array, p: Float32Array) {
  const L = new Float32Array(N);
  for (let v = 1; v < n - 1; v++)
    for (let u = 1; u < n - 1; u++) {
      const i = v * n + u;
      L[i] = Math.abs(4 * I[i] - I[i - 1] - I[i + 1] - I[i - n] - I[i + n]);
    }
  const s = box(L, n, 2),
    { d } = nearest(i => p[i] > 0.6),
    beyond: number[] = [],
    within: number[] = [];
  for (let i = 0; i < N; i += 7)
    if (d[i] > 30 && d[i] < 90) beyond.push(s[i]);
    else if (!d[i] && i < N * 0.8) within.push(s[i]);
  const of = (x: number[], q: number) => x.sort((a, b) => a - b)[Math.floor(x.length * q)] ?? 1,
    low = Math.max(0.004, of(beyond, 0.95) * 1.5, of(within, 0.5) * 0.5),
    hit = s.map(v => Math.min(1, Math.max(0, (v / low - 0.5) / 2))),
    all = p.slice();
  // from the person outwards, spot by spot
  const go: number[] = [],
    seen = new Uint8Array(N);
  for (let i = 0; i < N; i++)
    if (p[i] > 0.6) {
      go.push(i);
      seen[i] = 1;
    }
  while (go.length) {
    const i = go.pop()!,
      u = i % n;
    for (const j of [i - n, i + n, u ? i - 1 : -1, u < n - 1 ? i + 1 : -1])
      if (j >= 0 && j < N && !seen[j] && d[j] < 40 && hit[j] > (p[j] > 0.15 ? 0.01 : 0.5)) {
        seen[j] = 1;
        all[j] = 1;
        go.push(j);
      }
  }
  // no holes in between
  const out = nearest(i => all[i] > 0.6).d,
    back = nearest(i => out[i] > 4).d;
  for (let i = 0; i < N; i++) if (back[i] > 4.5) all[i] = 1;
  return all;
}
/** The same for the face picture (RGB, 1024 x 1024). */
export function sharper(big: Uint8Array, who: { of: Float32Array; w: number }) {
  const I = new Float32Array(N);
  for (let v = 0, i = 0; v < n; v++)
    for (let u = 0; u < n; u++, i++) {
      const o = (v * 2 * 1024 + u * 2) * 3;
      for (const q of [o, o + 3, o + 3072, o + 3075]) I[i] += (0.3 * big[q] + 0.59 * big[q + 1] + 0.11 * big[q + 2]) / 1020;
    }
  return { of: sharp(I, grow(who.of, who.w, n)), w: n };
}
/** photo: RGB, w x h; who: how surely a spot belongs to the person, any size (ww across). Changes the photo if there is a glow; says what it measured. */
export function halo(photo: Uint8Array, w: number, h: number, who: Float32Array, ww: number): Halo | undefined {
  // small and even: the picture at 512 x 512, however wide it is
  const P = [0, 1, 2].map(() => new Float32Array(N)),
    I = new Float32Array(N),
    sx = w / n,
    sy = h / n;
  for (let v = 0, i = 0; v < n; v++)
    for (let u = 0; u < n; u++, i++) {
      const x0 = Math.floor(u * sx),
        x1 = Math.max(x0 + 1, Math.floor((u + 1) * sx)),
        y0 = Math.floor(v * sy),
        y1 = Math.max(y0 + 1, Math.floor((v + 1) * sy)),
        k = (x1 - x0) * (y1 - y0) * 255;
      for (let y = y0; y < y1; y++) for (let x = x0; x < x1; x++) for (let q = 0; q < 3; q++) P[q][i] += photo[3 * (y * w + x) + q] / k;
    }
  for (let i = 0; i < N; i++) I[i] = 0.3 * P[0][i] + 0.59 * P[1][i] + 0.11 * P[2][i];
  const q0 = grow(who, ww, n),
    p = sharp(I, q0),
    m = edge(I, p, 4),
    inside = nearest(i => m[i] > 0.5),
    { d, at } = inside;
  const mean = (x: Float32Array, k: Float32Array, r: number) => {
    const a = box(
        x.map((v, i) => v * k[i]),
        n,
        r,
      ),
      b = box(k, n, r);
    return a.map((v, i) => (b[i] > 1e-4 ? v / b[i] : NaN));
  };
  // the colour of the person at their edge, and that of the room well away from them
  const own = m.map(v => (v > 0.95 ? 1 : 0)),
    room = d.map(v => (v > MOST ? 1 : 0)),
    F = P.map(x => mean(x, own, 7)),
    R = P.map(x => {
      let y = mean(x, room, 24);
      const z = mean(x, room, 90);
      y = y.map((v, i) => (Number.isNaN(v) ? z[i] : v));
      return y;
    });
  const up = new Float64Array(MOST + 1),
    down = new Float64Array(MOST + 1);
  let fine = 0,
    k = 0,
    skin = 0,
    l = 0;
  for (let v = 1; v < n - 1; v++)
    for (let u = 1; u < n - 1; u++) {
      const i = v * n + u,
        e = Math.round(d[i]),
        fine_ = Math.abs(4 * I[i] - I[i - 1] - I[i + 1] - I[i - n] - I[i + n]);
      if (own[i] && v < n * 0.8) {
        skin += fine_;
        l++;
      }
      if (e < 1 || e > MOST) continue;
      for (let q = 0; q < 3; q++) {
        const f = F[q][at[i]] - R[q][i];
        if (Number.isNaN(f)) continue;
        up[e] += (P[q][i] - R[q][i]) * f;
        down[e] += f * f;
      }
      if (e >= 4 && e <= 14) {
        fine += fine_;
        k++;
      }
    }
  const glow = Array.from(up, (v, i) => (down[i] ? v / down[i] : 0)),
    busy = k && l ? fine / k / (skin / l + 0.002) : 9;
  // how much of the person is in what is d away: less and less, and nothing where it ends
  const rest = glow.slice(26).reduce((s, v) => s + v, 0) / (MOST - 25),
    g = glow.map(v => Math.min(0.9, Math.max(0, (v - Math.max(0, rest)) / (1 - Math.max(0, rest)))));
  g[0] = 1;
  for (let e = 1; e <= MOST; e++) g[e] = Math.min(g[e], g[e - 1]);
  const reach = g.findIndex(v => v < 0.04),
    said = { reach, glow: g, busy };
  if (busy > 0.5 || g[2] < 0.1) return said;
  // the room without them is what lies beyond the glow; it is blurred, so continuing it up to the person takes nothing away
  const far = Math.max(9, reach < 0 ? MOST * 0.6 : reach) + 2,
    step = (v: number) => {
      const x = Math.min(1, Math.max(0, v));
      return x * x * (3 - 2 * x);
    },
    clean = P;
  let sd = 0,
    c = 0;
  for (let i = 0; i < N; i++)
    if (room[i] && !Number.isNaN(R[0][i])) {
      for (let q = 0; q < 3; q++) sd += (P[q][i] - R[q][i]) ** 2;
      c += 3;
    }
  const wall = c && Math.sqrt(sd / c) < 0.025;
  // blurred hair that the camera did not take for the person lies further out: in front of a plain wall, what looks more like them than like the room does not count either
  const like = box(
    Float32Array.from(d, (v, i) => {
      if (v < 1 || v > MOST) return 0;
      let a = 0,
        b = 0.01;
      for (let q = 0; q < 3; q++) {
        const f = F[q][at[i]] - R[q][i];
        if (Number.isNaN(f)) return 0;
        a += (P[q][i] - R[q][i]) * f;
        b += f * f;
      }
      return Math.min(1, Math.max(0, a / b));
    }),
    n,
    2,
  );
  const sure = d.map((v, i) =>
    v > 1.5
      ? Math.max(0.0001, step((v - far * 0.7) / (far * 0.5)) * (wall ? 1 - step((like[i] - 0.06) / 0.12) * step((MOST - v) / 12) : 1))
      : 0,
  );
  const wide = [2, 4, 8, 16, 32, 64].map(r => {
      const b = box(box(sure, n, r), n, r);
      return {
        b,
        c: clean.map(x =>
          box(
            box(
              x.map((v, i) => v * sure[i]),
              n,
              r,
            ),
            n,
            r,
          ),
        ),
      };
    }),
    full = clean.map(() => new Float32Array(N));
  for (let i = 0; i < N; i++) {
    if (d[i] > MOST) continue;
    let left = 1;
    for (const l of wide) {
      const k = left * Math.min(1, l.b[i] * 2.5);
      for (let q = 0; q < 3; q++) full[q][i] += (k * l.c[q][i]) / (l.b[i] + 1e-9);
      left -= k;
    }
    const l = wide.at(-1)!;
    for (let q = 0; q < 3; q++) full[q][i] = sure[i] * clean[q][i] + (1 - sure[i]) * (full[q][i] + (left * l.c[q][i]) / (l.b[i] + 1e-9));
  }
  // into the photo, where the glow is
  const put = new Float32Array(N);
  for (let i = 0; i < N; i++) put[i] = d[i] < (wall ? MOST - 1 : far * 1.3) ? step((0.92 - m[i]) / 0.72) : 0;
  const at_ = (x: Float32Array, i: number, s: number, t: number) =>
    (x[i] * (1 - s) + x[i + 1] * s) * (1 - t) + (x[i + n] * (1 - s) + x[i + n + 1] * s) * t;
  for (let y = 0; y < h; y++)
    for (let x = 0; x < w; x++) {
      const a = Math.min(n - 1.001, Math.max(0, (x + 0.5) / sx - 0.5)),
        b = Math.min(n - 1.001, Math.max(0, (y + 0.5) / sy - 0.5)),
        u = a | 0,
        v = b | 0,
        i = v * n + u,
        k = at_(put, i, a - u, b - v);
      if (k)
        for (let q = 0; q < 3; q++) {
          const o = 3 * (y * w + x) + q;
          photo[o] = photo[o] * (1 - k) + 255 * at_(full[q], i, a - u, b - v) * k + 0.5;
        }
    }
  return { ...said, wall: !!wall, done: true, who: p };
}

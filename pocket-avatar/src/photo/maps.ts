// Once per picture: where every spot of the mouth in look 0 and in look 3 (talking) lies in each of the eight looks, measured on the pictures themselves.
// The same as training/lips.py. The search follows "Fast Optical Flow using Dense Inverse Search" (Kroeger and others, 2016): small patches, coarse to fine, good finds spread to the neighbours.
const PAD = 24,
  W = 160 + 2 * PAD,
  H = 112 + 2 * PAD,
  PATCH = 8,
  STEP = 4,
  TRIES = 8;
type Pic = { w: number; h: number; g: Float32Array };
const half = ({ w, h, g }: Pic): Pic => {
  const W = w >> 1,
    H = h >> 1,
    o = new Float32Array(W * H);
  for (let y = 0; y < H; y++)
    for (let x = 0; x < W; x++) {
      const i = 2 * y * w + 2 * x;
      o[y * W + x] = (g[i] + g[i + 1] + g[i + w] + g[i + w + 1]) / 4;
    }
  return { w: W, h: H, g: o };
};
/** Bilinear, from the picture's edge outwards the edge. */
function grow(f: Float32Array, w: number, h: number, W: number, H: number, by: number) {
  const o = new Float32Array(W * H);
  for (let y = 0; y < H; y++) {
    const v = Math.min(h - 1, Math.max(0, ((y + 0.5) * h) / H - 0.5)),
      a = Math.min(h - 2, v | 0),
      t = v - a;
    for (let x = 0; x < W; x++) {
      const u = Math.min(w - 1, Math.max(0, ((x + 0.5) * w) / W - 0.5)),
        b = Math.min(w - 2, u | 0),
        s = u - b,
        i = a * w + b;
      o[y * W + x] = by * ((f[i] * (1 - s) + f[i + 1] * s) * (1 - t) + (f[i + w] * (1 - s) + f[i + w + 1] * s) * t);
    }
  }
  return o;
}
type Steps = { gx: Float32Array; gy: Float32Array };
const slopes = ({ w, h, g }: Pic): Steps => {
  const gx = new Float32Array(w * h),
    gy = new Float32Array(w * h);
  for (let y = 0; y < h; y++) {
    const u = Math.max(0, y - 1) * w,
      m = y * w,
      d = Math.min(h - 1, y + 1) * w;
    for (let x = 0; x < w; x++) {
      const l = Math.max(0, x - 1),
        r = Math.min(w - 1, x + 1);
      gx[m + x] = (g[u + r] - g[u + l] + 2 * (g[m + r] - g[m + l]) + g[d + r] - g[d + l]) / 8;
      gy[m + x] = (g[d + l] - g[u + l] + 2 * (g[d + x] - g[u + x]) + g[d + r] - g[u + r]) / 8;
    }
  }
  return { gx, gy };
};
/** For every spot of a: how far away it is found in b. */
function flow(A: Pic[], S: Steps[], B: Pic[]) {
  let fx = new Float32Array(0),
    fy = fx,
    pw = 0,
    ph = 0;
  const diff = new Float32Array(PATCH * PATCH),
    n = PATCH * PATCH;
  for (let l = A.length - 1; l >= 0; l--) {
    const { w, h, g: a } = A[l],
      b = B[l].g,
      { gx, gy } = S[l];
    if (pw) {
      fx = grow(fx, pw, ph, w, h, 2);
      fy = grow(fy, pw, ph, w, h, 2);
    } else {
      fx = new Float32Array(w * h);
      fy = new Float32Array(w * h);
    }
    pw = w;
    ph = h;
    const cw = 1 + (((w - PATCH) / STEP) | 0),
      ch = 1 + (((h - PATCH) / STEP) | 0),
      sx = new Float32Array(cw * ch),
      sy = new Float32Array(cw * ch);
    const apart = (x: number, y: number, u: number, v: number) => {
      // how badly the patch fits there, light and shade left out; leaves the differences in diff
      const X = Math.min(w - PATCH - 1.001, Math.max(0, x + u)),
        Y = Math.min(h - PATCH - 1.001, Math.max(0, y + v)),
        i = X | 0,
        j = Y | 0,
        s = X - i,
        t = Y - j,
        p = (1 - s) * (1 - t),
        q = s * (1 - t),
        r = (1 - s) * t,
        z = s * t;
      let sum = 0,
        two = 0;
      for (let k = 0; k < PATCH; k++)
        for (let m = 0, o = (j + k) * w + i, c = (y + k) * w + x, e = k * PATCH; m < PATCH; m++, o++, c++, e++) {
          const d = p * b[o] + q * b[o + 1] + r * b[o + w] + z * b[o + w + 1] - a[c];
          diff[e] = d;
          sum += d;
          two += d * d;
        }
      sum /= n;
      for (let e = 0; e < n; e++) diff[e] -= sum;
      return two - sum * sum * n;
    };
    for (let c = 0; c < cw * ch; c++) {
      const i = (((c / cw) | 0) * STEP + PATCH / 2) * w + (c % cw) * STEP + PATCH / 2;
      sx[c] = fx[i];
      sy[c] = fy[i];
    }
    for (let turn = 0; turn < 2; turn++)
      for (let k = 0; k < cw * ch; k++) {
        const c = turn ? cw * ch - 1 - k : k,
          cx = c % cw,
          cy = (c / cw) | 0,
          x = cx * STEP,
          y = cy * STEP,
          d = turn ? 1 : -1;
        let u = sx[c],
          v = sy[c],
          best = apart(x, y, u, v);
        for (const m of [cx + d >= 0 && cx + d < cw ? c + d : -1, cy + d >= 0 && cy + d < ch ? c + d * cw : -1])
          if (m >= 0) {
            const e = apart(x, y, sx[m], sy[m]);
            if (e < best) {
              best = e;
              u = sx[m];
              v = sy[m];
            }
          }
        let xx = 0,
          xy = 0,
          yy = 0,
          mx = 0,
          my = 0;
        for (let r = 0; r < PATCH; r++)
          for (let m = 0, i = (y + r) * w + x; m < PATCH; m++, i++) {
            const p = gx[i],
              q = gy[i];
            xx += p * p;
            xy += p * q;
            yy += q * q;
            mx += p;
            my += q;
          }
        xx += 1 - (mx * mx) / n;
        yy += 1 - (my * my) / n;
        xy -= (mx * my) / n;
        const det = Math.max(1e-3, xx * yy - xy * xy),
          u0 = u,
          v0 = v;
        let good = Infinity,
          gu = u,
          gv = v;
        for (let t = 0; t <= TRIES; t++) {
          const e = apart(x, y, u, v);
          if (e >= good) break;
          good = e;
          gu = u;
          gv = v;
          let p = 0,
            q = 0;
          for (let r = 0, k = 0; r < PATCH; r++)
            for (let m = 0, i = (y + r) * w + x; m < PATCH; m++, i++, k++) {
              p += gx[i] * diff[k];
              q += gy[i] * diff[k];
            }
          u -= (yy * p - xy * q) / det;
          v -= (xx * q - xy * p) / det;
        }
        if (Math.hypot(gu - u0, gv - v0) <= PATCH) {
          sx[c] = gu;
          sy[c] = gv;
        } else {
          sx[c] = u0;
          sy[c] = v0;
        }
      }
    const much = new Float32Array(w * h);
    fx.fill(0);
    fy.fill(0); // every spot: the patches it lies in, those that fit there count more
    for (let c = 0; c < cw * ch; c++) {
      const x = (c % cw) * STEP,
        y = ((c / cw) | 0) * STEP;
      apart(x, y, sx[c], sy[c]);
      for (let r = 0, k = 0; r < PATCH; r++)
        for (let m = 0, i = (y + r) * w + x; m < PATCH; m++, i++, k++) {
          const g = 1 / Math.max(1, Math.abs(diff[k]));
          much[i] += g;
          fx[i] += g * sx[c];
          fy[i] += g * sy[c];
        }
    }
    for (let i = 0; i < w * h; i++)
      if (much[i]) {
        fx[i] /= much[i];
        fy[i] /= much[i];
      }
  }
  return [grow(fx, pw, ph, W, H, 2), grow(fy, pw, ph, W, H, 2)];
}
const BELL = (() => {
  const k = Array.from({ length: 17 }, (_, i) => Math.exp(-((i - 8) ** 2) / 8)),
    s = k.reduce((a, b) => a + b);
  return k.map(v => v / s);
})();
function soft(x: Float32Array) {
  const t = new Float32Array(W * H),
    o = new Float32Array(W * H);
  for (let y = 0; y < H; y++)
    for (let i = 0; i < W; i++) {
      let s = 0;
      for (let k = -8; k <= 8; k++) s += BELL[k + 8] * x[y * W + Math.min(W - 1, Math.max(0, i + k))];
      t[y * W + i] = s;
    }
  for (let y = 0; y < H; y++)
    for (let k = -8; k <= 8; k++) {
      const r = Math.min(H - 1, Math.max(0, y + k)) * W,
        b = BELL[k + 8];
      for (let i = 0; i < W; i++) o[y * W + i] += b * t[r + i];
    }
  return o;
}
const w8 = 80,
  h8 = 56,
  N8 = w8 * h8;
function box(x: Float32Array) {
  for (let turn = 0; turn < 2; turn++) {
    const t = new Float32Array(N8),
      o = new Float32Array(N8);
    for (let y = 0; y < h8; y++)
      for (let i = 0; i < w8; i++) for (let k = Math.max(0, i - 4); k <= Math.min(w8 - 1, i + 4); k++) t[y * w8 + i] += x[y * w8 + k] / 9;
    for (let y = 0; y < h8; y++)
      for (let k = Math.max(0, y - 4); k <= Math.min(h8 - 1, y + 4); k++) for (let i = 0; i < w8; i++) o[y * w8 + i] += t[k * w8 + i] / 9;
    x = o;
  }
  return x;
}
/** K: 8,3,512,512 in 0..1, key: 8,21,3 -> maps 2,8,2,56,80 (offsets in -1..1) and how sure 2,8,56,80. */
export function maps(K: Float32Array, key: Float32Array) {
  const at = Array.from({ length: 8 }, (_, j) =>
    [0, 1].map(a => {
      let s = 0;
      for (let i = 17; i < 21; i++) s += key[j * 63 + i * 3 + a] / 4;
      const n = a ? 56 : 80;
      return Math.min(256 - n, Math.max(0, Math.floor((s + 1) * 128 - n / 2 + 0.5)));
    }),
  );
  const C = at.map(([x0, y0], j) =>
    [0, 1, 2].map(c => {
      const o = new Float32Array(W * H);
      for (let y = 0; y < H; y++)
        for (let x = 0; x < W; x++)
          o[y * W + x] =
            255 *
            K[(j * 3 + c) * 262144 + Math.min(511, Math.max(0, 2 * y0 - PAD + y)) * 512 + Math.min(511, Math.max(0, 2 * x0 - PAD + x))];
      return o;
    }),
  );
  const P = C.map(([r, g, b]) => {
      let p: Pic = { w: W, h: H, g: r.map((v, i) => 0.299 * v + 0.587 * g[i] + 0.114 * b[i]) };
      return [1, 2, 3].map(() => (p = half(p)));
    }),
    S = P.map(p => p.map(slopes)),
    done = new Map<number, Float32Array[]>(),
    way = (a: number, b: number) => {
      const k = a * 8 + b;
      if (!done.has(k)) done.set(k, flow(P[a], S[a], P[b]));
      return done.get(k)!;
    };
  const off = new Float32Array(2 * 8 * 2 * N8),
    sure = new Float32Array(2 * 8 * N8);
  [0, 3].forEach((r, k) => {
    const B = C[r].map(soft);
    for (let j = 0; j < 8; j++) {
      if (j === r) {
        sure.fill(1, (k * 8 + j) * N8, (k * 8 + j + 1) * N8);
        continue;
      }
      const [fx, fy] = way(r, j),
        [bx, by] = way(j, r),
        e = new Float32Array(W * H),
        c = [0, 1, 2].map(() => new Float32Array(W * H));
      for (let y = 0, i = 0; y < H; y++)
        for (let x = 0; x < W; x++, i++) {
          const X = x + fx[i],
            Y = y + fy[i];
          if (X < 0 || Y < 0 || X >= W - 1 || Y >= H - 1) {
            e[i] = 99;
            continue;
          }
          const a = X | 0,
            b = Y | 0,
            s = X - a,
            t = Y - b,
            o = b * W + a,
            g = (q: Float32Array) => (q[o] * (1 - s) + q[o + 1] * s) * (1 - t) + (q[o + W] * (1 - s) + q[o + W + 1] * s) * t;
          e[i] = Math.hypot(fx[i] + g(bx), fy[i] + g(by));
          for (let q = 0; q < 3; q++) c[q][i] = g(C[j][q]);
        }
      const D = c.map(soft),
        s = new Float32Array(N8),
        f = [new Float32Array(N8), new Float32Array(N8)];
      for (let y = 0; y < h8; y++)
        for (let x = 0; x < w8; x++) {
          const o = y * w8 + x;
          for (const i of [0, 1, W, W + 1]) {
            const p = (PAD + 2 * y) * W + PAD + 2 * x + i,
              d = (Math.abs(D[0][p] - B[0][p]) + Math.abs(D[1][p] - B[1][p]) + Math.abs(D[2][p] - B[2][p])) / 3;
            s[o] += Math.exp(-((e[p] / 1.5) ** 2) - (d / 14) ** 2) / 4;
            f[0][o] += fx[p] / 4;
            f[1][o] += fy[p] / 4;
          }
          s[o] = Math.sqrt(s[o]);
          f[0][o] = (f[0][o] + 2 * (at[j][0] - at[r][0])) / 256;
          f[1][o] = (f[1][o] + 2 * (at[j][1] - at[r][1])) / 256;
        }
      const w = s.map(v => v * v + 1e-4),
        all = box(w);
      sure.set(s, (k * 8 + j) * N8);
      f.forEach((q, a) => {
        const m = box(q.map((v, i) => v * w[i]));
        off.set(
          q.map((v, i) => v * s[i] + (m[i] / all[i]) * (1 - s[i])),
          ((k * 8 + j) * 2 + a) * N8,
        );
      });
    }
  });
  return { maps: off, msure: sure };
}
/** Fields of 80 x 56, one after the other, made smooth: drawn lines show every little unevenness of what was measured. */
export function smooth(x: Float32Array, r = 6) {
  const w = 80,
    h = 56,
    n = w * h,
    in_ = (v: number, m: number) => Math.max(0, Math.min(m - 1, v));
  for (let f = 0; f < x.length; f += n)
    for (let turn = 0; turn < 2; turn++) {
      const t = new Float32Array(n);
      for (let b = 0; b < h; b++)
        for (let a = 0; a < w; a++) {
          let s = 0;
          for (let k = -r; k <= r; k++) s += x[f + b * w + in_(a + k, w)];
          t[b * w + a] = s / (2 * r + 1);
        }
      for (let b = 0; b < h; b++)
        for (let a = 0; a < w; a++) {
          let s = 0;
          for (let k = -r; k <= r; k++) s += t[in_(b + k, h) * w + a];
          x[f + b * w + a] = s / (2 * r + 1);
        }
    }
}

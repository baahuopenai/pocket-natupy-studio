// The background stays where it is while the head moves: once per photo the person is told from what is behind them, and what is
// behind is continued under the head. The last drawing step (LOOK in light.ts) puts the two together.
const S = 1024;
/** Mean over a square around every spot. */
export function box(x: Float32Array, n: number, r: number) {
  const y = new Float32Array(n * n),
    z = new Float32Array(n * n);
  for (let v = 0; v < n; v++) {
    let s = 0,
      k = 0;
    for (let u = 0; u < Math.min(r, n); u++) {
      s += x[v * n + u];
      k++;
    }
    for (let u = 0; u < n; u++) {
      if (u + r < n) {
        s += x[v * n + u + r];
        k++;
      }
      if (u - r - 1 >= 0) {
        s -= x[v * n + u - r - 1];
        k--;
      }
      y[v * n + u] = s / k;
    }
  }
  for (let u = 0; u < n; u++) {
    let s = 0,
      k = 0;
    for (let v = 0; v < Math.min(r, n); v++) {
      s += y[v * n + u];
      k++;
    }
    for (let v = 0; v < n; v++) {
      if (v + r < n) {
        s += y[(v + r) * n + u];
        k++;
      }
      if (v - r - 1 >= 0) {
        s -= y[(v - r - 1) * n + u];
        k--;
      }
      z[v * n + u] = s / k;
    }
  }
  return z;
}
/** From a coarse picture (w across) to n across. */
export function grow(x: Float32Array, w: number, n: number) {
  const y = new Float32Array(n * n),
    h = x.length / w;
  for (let v = 0; v < n; v++) {
    const b = Math.min(h - 1.001, Math.max(0, ((v + 0.5) * h) / n - 0.5)),
      j = b | 0,
      t = b - j;
    for (let u = 0; u < n; u++) {
      const a = Math.min(w - 1.001, Math.max(0, ((u + 0.5) * w) / n - 0.5)),
        i = a | 0,
        s = a - i,
        o = j * w + i;
      y[v * n + u] = (x[o] * (1 - s) + x[o + 1] * s) * (1 - t) + (x[o + w] * (1 - s) + x[o + w + 1] * s) * t;
    }
  }
  return y;
}
/** An outline (n across) that follows the edges in the picture: a guided filter on the brightness, r wide. */
export function edge(I: Float32Array, p: Float32Array, r: number, fine = 0.0004) {
  const n = Math.sqrt(I.length),
    N = n * n,
    mI = box(I, n, r),
    mp = box(p, n, r),
    II = box(
      I.map(v => v * v),
      n,
      r,
    ),
    Ip = box(
      I.map((v, i) => v * p[i]),
      n,
      r,
    ),
    a = new Float32Array(N),
    b = new Float32Array(N);
  for (let i = 0; i < N; i++) {
    a[i] = (Ip[i] - mI[i] * mp[i]) / (II[i] - mI[i] * mI[i] + fine);
    b[i] = mp[i] - a[i] * mI[i];
  }
  const A = box(a, n, r),
    B = box(b, n, r);
  return I.map((v, i) => {
    const x = Math.min(1, Math.max(0, (A[i] * v + B[i] - 0.1) / 0.8));
    return x * x * (3 - 2 * x);
  });
}
export type Plate = { behind: Uint8Array<ArrayBuffer>; loose: Uint8Array<ArrayBuffer> };
/** photo: the face picture, 1024 x 1024 RGBA; who: how surely a spot belongs to the person, any size (w across).
 *  behind: what is behind them as RGB and the person as A. loose, half the size: what probably lies between loose hair, soft, as RGB, and where the photo surely shows the background as A.
 *  Nothing if the person was not found well. */
export function plate(photo: Uint8Array, who: Float32Array, w: number): Plate | undefined {
  const n = 512,
    N = n * n;
  {
    let s = 0,
      k = 0;
    for (let v = 0.38; v < 0.68; v += 0.02)
      for (let u = 0.38; u < 0.62; u += 0.02) {
        s += who[Math.floor((v * who.length) / w) * w + Math.floor(u * w)];
        k++;
      }
    if (s / k < 0.9) return;
  }
  // the edge follows the edges in the photo (guided filter on the brightness)
  const I = new Float32Array(N),
    p = grow(who, w, n);
  for (let v = 0, i = 0; v < n; v++)
    for (let u = 0; u < n; u++, i++) {
      const o = (v * 2 * S + u * 2) * 4;
      for (const q of [o, o + 4, o + 4 * S, o + 4 * S + 4]) I[i] += (0.3 * photo[q] + 0.59 * photo[q + 1] + 0.11 * photo[q + 2]) / 1020;
    }
  const cut = edge(I, p, 6);
  // what is surely behind: some way off the person, so that loose hair and shadows are not taken for background
  const near = box(
      cut.map(v => (v > 0.03 ? 1 : 0)),
      n,
      7,
    ),
    full = grow(cut, n, S),
    away = grow(
      near.map(v => (v > 0.001 ? 0 : 1)),
      n,
      S,
    ),
    out = new Uint8Array(S * S * 4);
  let c = new Float32Array(S * S * 4);
  for (let i = 0; i < S * S; i++) {
    const k = away[i];
    c[4 * i] = photo[4 * i] * k;
    c[4 * i + 1] = photo[4 * i + 1] * k;
    c[4 * i + 2] = photo[4 * i + 2] * k;
    c[4 * i + 3] = k;
  }
  // so that leaves stay leaves, what lies next to the person is mirrored inwards, as far as it reaches. at: the nearest spot that is surely behind.
  const at = new Int32Array(N).fill(-1);
  for (let i = 0; i < N; i++) if (near[i] <= 0.001) at[i] = i;
  const far = (i: number, j: number) => (j < 0 ? 1e9 : ((i % n) - (j % n)) ** 2 + (((i / n) | 0) - ((j / n) | 0)) ** 2);
  for (const [from, to, step] of [
    [0, n, 1],
    [n - 1, -1, -1],
  ])
    for (let v = from; v !== to; v += step) {
      for (const w of [1, -1])
        for (let u = w > 0 ? 0 : n - 1; u >= 0 && u < n; u += w) {
          const i = v * n + u;
          let d = far(i, at[i]);
          if (!d) continue;
          for (const [x, y] of [
            [-w, 0],
            [0, -step],
            [-w, -step],
            [w, -step],
          ]) {
            const e = u + x,
              f = v + y;
            if (e < 0 || e >= n || f < 0 || f >= n) continue;
            const j = at[f * n + e],
              g = far(i, j);
            if (g < d) {
              d = g;
              at[i] = j;
            }
          }
        }
    }
  let dx = new Float32Array(N),
    dy = new Float32Array(N);
  for (let i = 0; i < N; i++)
    if (at[i] >= 0) {
      dx[i] = (at[i] % n) - (i % n);
      dy[i] = ((at[i] / n) | 0) - ((i / n) | 0);
    }
  dx = grow(box(dx, n, 6), n, S);
  dy = grow(box(dy, n, 6), n, S);
  for (let v = 0; v < S; v++)
    for (let u = 0; u < S; u++) {
      const i = v * S + u;
      if (away[i] >= 1) continue;
      const x = u + 4 * dx[i],
        y = v + 4 * dy[i];
      if (!(x >= 0 && x < S - 1 && y >= 0 && y < S - 1)) continue; // twice the way, and the way is told in halves
      const a = x | 0,
        b = y | 0,
        e = x - a,
        f = y - b,
        o = b * S + a,
        k = away[o] * (1 - away[i]) * Math.min(1, Math.max(0, 2.5 - Math.hypot(dx[i], dy[i]) / 40));
      if (!k) continue;
      for (let q = 0; q < 3; q++) {
        const z =
          (photo[4 * o + q] * (1 - e) + photo[4 * o + 4 + q] * e) * (1 - f) +
          (photo[4 * (o + S) + q] * (1 - e) + photo[4 * (o + S) + 4 + q] * e) * f;
        c[4 * i + q] += z * k;
      }
      c[4 * i + 3] += k;
    }
  // what is still missing comes from ever coarser pictures of what is there
  type Level = { c: Float32Array; n: number };
  const levels: Level[] = [];
  for (let m = S; ; m /= 2) {
    levels.push({ c, n: m });
    if (m === 1) break;
    const h = m / 2,
      d = new Float32Array(h * h * 4);
    for (let v = 0; v < h; v++)
      for (let u = 0; u < h; u++)
        for (let q = 0; q < 4; q++) {
          const o = (2 * v * m + 2 * u) * 4 + q;
          d[(v * h + u) * 4 + q] = (c[o] + c[o + 4] + c[o + 4 * m] + c[o + 4 * m + 4]) / 4;
        }
    c = d;
  }
  if (levels.at(-1)!.c[3] < 0.01) return; // hardly any background to be seen
  let up = levels
      .at(-1)!
      .c.slice(0, 3)
      .map(v => v / levels.at(-1)!.c[3]),
    m = 1;
  for (let l = levels.length - 2; l >= 0; l--) {
    const { c, n } = levels[l],
      y = new Float32Array(n * n * 3);
    for (let v = 0; v < n; v++) {
      const t = Math.min(m - 1, Math.max(0, v / 2 - 0.25)),
        j = Math.min(Math.max(0, m - 2), t | 0),
        f = t - j,
        down = m > 1 ? m * 3 : 0;
      for (let u = 0; u < n; u++) {
        const s = Math.min(m - 1, Math.max(0, u / 2 - 0.25)),
          i = Math.min(Math.max(0, m - 2), s | 0),
          e = s - i,
          side = m > 1 ? 3 : 0,
          o = v * n + u,
          k = c[4 * o + 3],
          g = Math.min(1, k);
        for (let q = 0; q < 3; q++) {
          const z = (j * m + i) * 3 + q,
            soft = (up[z] * (1 - e) + up[z + side] * e) * (1 - f) + (up[z + down] * (1 - e) + up[z + down + side] * e) * f;
          y[3 * o + q] = k > 0 ? (c[4 * o + q] / k) * g + soft * (1 - g) : soft;
        }
      }
    }
    up = y;
    m = n;
  }
  const loose = new Uint8Array(N * 4);
  for (let q = 0; q < 3; q++) {
    const h = new Float32Array(N);
    for (let v = 0, i = 0; v < n; v++)
      for (let u = 0; u < n; u++, i++) {
        const o = 3 * (v * 2 * S + u * 2) + q;
        h[i] = (up[o] + up[o + 3] + up[o + 3 * S] + up[o + 3 * S + 3]) / 4;
      }
    const g = box(box(h, n, 5), n, 5);
    for (let i = 0; i < N; i++) loose[4 * i + q] = g[i] + 0.5;
  }
  for (let i = 0; i < N; i++) loose[4 * i + 3] = near[i] > 0.001 ? 0 : 255;
  for (let i = 0; i < S * S; i++) {
    out[4 * i] = up[3 * i] + 0.5;
    out[4 * i + 1] = up[3 * i + 1] + 0.5;
    out[4 * i + 2] = up[3 * i + 2] + 0.5;
    out[4 * i + 3] = Math.round(full[i] * 255);
  }
  return { behind: out, loose };
}

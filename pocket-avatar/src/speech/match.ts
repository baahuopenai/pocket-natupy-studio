// A copied voice next to the recording it was made from: how bright or dark each one sounds, and a filter that gives the copy the
// colour of the recording. The voice model makes everybody duller than they are (4 to 5 dB too little around 3 to 8 kHz), and
// microphones and rooms differ; comparing the two puts that right for each voice by itself. All sound here is 24 kHz.
const HZ = 24000,
  N = 1024,
  BANDS = 19,
  middle = (b: number) => 125 * 2 ** (b / 3); // thirds of an octave, 125 Hz to 8 kHz

function fft(re: Float64Array, im: Float64Array) {
  const n = re.length;
  for (let i = 1, j = 0; i < n; i++) {
    let b = n >> 1;
    for (; j & b; b >>= 1) j ^= b;
    j ^= b;
    if (i < j) {
      [re[i], re[j]] = [re[j], re[i]];
      [im[i], im[j]] = [im[j], im[i]];
    }
  }
  for (let m = 2; m <= n; m <<= 1)
    for (let k = 0, h = m >> 1; k < h; k++) {
      const c = Math.cos((2 * Math.PI * k) / m),
        s = -Math.sin((2 * Math.PI * k) / m);
      for (let i = k; i < n; i += m) {
        const j = i + h,
          a = re[j] * c - im[j] * s,
          b = re[j] * s + im[j] * c;
        re[j] = re[i] - a;
        im[j] = im[i] - b;
        re[i] += a;
        im[i] += b;
      }
    }
}
/** The colour of a voice: how much of it lies in each third of an octave, in dB, only while somebody speaks and without the noise of the room. */
export function colour(x: Float32Array): Float32Array {
  const frames: { all: number; p: Float64Array }[] = [];
  for (let at = 0; at + N <= x.length; at += N / 2) {
    const re = new Float64Array(N),
      im = new Float64Array(N),
      p = new Float64Array(BANDS);
    for (let i = 0; i < N; i++) re[i] = x[at + i] * (0.5 - 0.5 * Math.cos((2 * Math.PI * i) / N));
    fft(re, im);
    let all = 0;
    for (let k = 3; k < N / 2; k++) {
      const e = re[k] ** 2 + im[k] ** 2,
        b = Math.round(3 * Math.log2((k * HZ) / N / 125));
      all += e;
      if (b >= 0 && b < BANDS) p[b] += e;
    }
    frames.push({ all, p });
  }
  frames.sort((a, b) => b.all - a.all);
  const loud = frames.filter(f => f.all > frames[Math.floor(frames.length * 0.1)].all * 0.003),
    still = frames.slice(-Math.max(1, Math.floor(frames.length * 0.05)));
  const mean = (l: typeof frames, b: number) => l.reduce((a, f) => a + f.p[b], 0) / l.length;
  return Float32Array.from({ length: BANDS }, (_, b) => {
    const v = mean(loud, b);
    return 10 * Math.log10(Math.max(v - mean(still, b), v * 0.1) + 1e-12);
  });
}
/** What each band of the copy needs to sound like the recording, in dB; never much, and evenly from band to band. */
export function needs(recording: Float32Array, copy: Float32Array): Float32Array {
  const d = recording.map((v, b) => v - copy[b]),
    core = d.slice(2, 13),
    mid = core.reduce((a, v) => a + v, 0) / core.length;
  const l = d.map(v => Math.max(-6, Math.min(8, v - mid)));
  return l.map((v, b) => 0.25 * l[Math.max(0, b - 1)] + 0.5 * v + 0.25 * l[Math.min(BANDS - 1, b + 1)]);
}
const TAPS = 255;
/** That as a filter: 255 numbers, 5 ms late, without changing when anything is said. */
export function filter(gains: Float32Array): Float32Array {
  const h = new Float32Array(TAPS),
    K = 256,
    at = (hz: number) => {
      const b = Math.max(0, Math.min(BANDS - 1, 3 * Math.log2(Math.max(hz, 1) / 125))),
        i = Math.floor(b),
        t = b - i;
      return 10 ** ((gains[i] * (1 - t) + gains[Math.min(BANDS - 1, i + 1)] * t) / 20);
    };
  const g = Array.from({ length: K + 1 }, (_, k) => at((k * HZ) / 2 / K));
  for (let i = 0; i < TAPS; i++) {
    const t = i - (TAPS - 1) / 2;
    let v = 0;
    for (let k = 0; k <= K; k++) v += (k && k < K ? 2 : 1) * g[k] * Math.cos((Math.PI * k * t) / K);
    h[i] = (v / 2 / K) * (0.5 - 0.5 * Math.cos((2 * Math.PI * (i + 1)) / (TAPS + 1)));
  }
  return h;
}
/** Speech comes in pieces; each goes on where the last one stopped. */
export function through(h: Float32Array) {
  let tail = new Float32Array(TAPS - 1);
  return (x: Float32Array) => {
    const all = new Float32Array(tail.length + x.length),
      y = new Float32Array(x.length);
    all.set(tail);
    all.set(x, tail.length);
    for (let i = 0; i < x.length; i++) {
      let v = 0;
      for (let k = 0; k < TAPS; k++) v += h[k] * all[i + k];
      y[i] = Math.abs(v) < 0.9 ? v : Math.sign(v) * (0.9 + 0.1 * Math.tanh((Math.abs(v) - 0.9) / 0.1));
    } // h is the same from both ends
    tail = all.slice(-(TAPS - 1));
    return y;
  };
}

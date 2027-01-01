// @ts-nocheck
// Draws the talking face: a WebGPU player for the networks of ampixa-talkinghead (Ampixa, Apache-2.0; derived from Ditto and
// LivePortrait, see THIRD_PARTY.md). It only does the arithmetic of those two networks, with their weights: the original,
// uncut drawing network and the motion field network. Its pictures match those of PyTorch (more than 50 dB alike). Why not
// onnxruntime: it is about seven times slower at this.
// A 3x3 convolution runs as Winograd F(4x4,3x3): 36 products per 16 pixels instead of 144.
// Tensors are planar groups of four channels: buffer index = ((group * D + d) * H + y) * W + x, element vec4.
const R = Math.SQRT1_2,
  S = Math.SQRT2;
const inverse = m => {
  const n = m.length,
    a = m.map((r, i) => [...r, ...r.map((_, j) => +(i === j))]);
  for (let c = 0; c < n; c++) {
    let p = c;
    for (let r = c; r < n; r++) if (Math.abs(a[r][c]) > Math.abs(a[p][c])) p = r;
    [a[c], a[p]] = [a[p], a[c]];
    const d = a[c][c];
    for (let j = 0; j < 2 * n; j++) a[c][j] /= d;
    for (let r = 0; r < n; r++)
      if (r !== c) {
        const f = a[r][c];
        for (let j = 0; j < 2 * n; j++) a[r][j] -= f * a[c][j];
      }
  }
  return a.map(r => r.slice(n));
};
const PTS = [0, R, -R, S, -S, Infinity];
const vander = n => PTS.map(x => Array.from({ length: n }, (_, j) => (x === Infinity ? +(j === n - 1) : x ** j)));
const VI = inverse(vander(6));
const BT = PTS.map((_, i) => VI.map(r => r[i])); // 6x6, input transform
const AT = [0, 1, 2, 3].map(j => vander(4).map(r => r[j])); // 4x6, output transform
const G36 = vander(3); // 6x3, kernel transform
const G9 = [
  [1, 1, 1],
  [1, 0, 0],
  [0, 0, 1],
]; // kernel transform of the upsampled form

const lit = x => {
  const s = (Math.abs(x) < 1e-12 ? 0 : x).toPrecision(9);
  return /[.e]/.test(s) ? s : s + '.0';
};
// linear combination of variables as WGSL
const comb = (row, name) => {
  const t = row
    .map((c, i) => (Math.abs(c) < 1e-12 ? null : Math.abs(c - 1) < 1e-12 ? name(i) : `F(${lit(c)}) * ${name(i)}`))
    .filter(Boolean);
  return t.length ? t.join(' + ') : 'V(0)';
};
const up4 = n => (n + 3) >> 2;

class Net {
  static async create(device, meta, bin, lean = false, near = null) {
    const f = new this();
    f.near = near;
    f.norms = [];
    if (meta.enlarge) Object.assign(f, near);
    f.lean = lean;
    f.once = [];
    f.gone = [];
    f.dev = device;
    f.meta = meta;
    f.bin = bin;
    f.bytesUsed = 0;
    const make = device.createBuffer.bind(device);
    device.createBuffer = d => {
      f.bytesUsed += d.size;
      return make(d);
    };
    f.half = device.features.has('shader-f16');
    f.F = f.half ? 'f16' : 'f32';
    f.bytes = f.half ? 2 : 4;
    f.pipes = new Map();
    f.ops = [];
    f.scratch = {};
    if (!meta.enlarge) prepareCompress(f, meta, bin);
    if (meta.detail) await f.skin();
    f.build();
    await Promise.all(
      [...f.once, ...f.ops].map(async o => {
        o.pipe = await o.pipe;
      }),
    );
    for (const o of [...f.once, ...f.ops])
      o.bind = device.createBindGroup({
        layout: o.pipe.getBindGroupLayout(0),
        entries: o.bufs.map((b, i) => ({
          binding: i,
          resource: b instanceof GPUSampler ? b : b.createView ? b.createView() : { buffer: b },
        })),
      });
    if (f.once.length) {
      const e = device.createCommandEncoder(),
        pass = e.beginComputePass();
      for (const o of f.once) {
        pass.setPipeline(o.pipe);
        pass.setBindGroup(0, o.bind);
        pass.dispatchWorkgroups(...o.groups);
      }
      pass.end();
      device.queue.submit([e.finish()]);
      for (const b of f.gone) {
        f.bytesUsed -= b.size;
        b.destroy();
      }
      f.once = f.gone = null;
    }
    f.bin = null;
    return f;
  }

  // ---- plumbing ----
  buffer(vec4s, type = this.F, usage = 0) {
    const size = Math.max(16, vec4s * 4 * (type === 'f16' ? 2 : 4));
    return this.dev.createBuffer({ size, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC | usage });
  }
  temp(name, vec4s) {
    // one shared scratch buffer per role, grown at build time
    const s = (this.scratch[name] ??= { size: 0, users: [] });
    s.size = Math.max(s.size, vec4s);
    return s;
  }
  op(label, code, bufs, groups) {
    const src = `${this.half ? 'enable f16;\n' : ''}alias F = ${this.F}; alias V = vec4<F>;\n${code}`;
    if (!this.pipes.has(src)) {
      const module = this.dev.createShaderModule({ code: src, label });
      this.pipes.set(src, this.dev.createComputePipelineAsync({ layout: 'auto', label, compute: { module, entryPoint: 'main' } }));
    }
    this.ops.push({ label, part: this.part, pipe: this.pipes.get(src), bufs, groups: groups.map(Math.ceil) });
  }
  raw(name) {
    // fp16 tensor from the file as Float32Array
    const t = this.meta.tensors[name];
    if (!t) return null;
    const n = t.shape.reduce((a, b) => a * b, 1);
    if (!t.q) return { shape: t.shape, data: halfToFloat(new Uint16Array(this.bin, t.offset, n)) };
    const q = new Int8Array(this.bin, t.offset, n),
      s = new Float32Array(this.bin, t.scale, t.shape[0]),
      data = new Float32Array(n),
      e = n / t.shape[0];
    for (let o = 0, i = 0; o < s.length; o++) for (const end = i + e; i < end; i++) data[i] = q[i] * s[o];
    return { shape: t.shape, data };
  }
  upload(f32) {
    const data = this.half ? floatToHalf(f32) : f32;
    const b = this.buffer(Math.ceil(f32.length / 4));
    this.dev.queue.writeBuffer(b, 0, data.buffer, data.byteOffset, data.byteLength & ~3);
    return b;
  }
  bias(name, groups) {
    const b = this.raw(name + '.b'),
      slope = this.raw(name + '.a'),
      a = new Float32Array(groups * (slope ? 8 : 4));
    if (b) a.set(b.data);
    if (slope) a.set(slope.data, groups * 4);
    return this.upload(a);
  }
  // transformed kernels: [p][out block of 8][depth tap][in group] x (4 inputs x 8 outputs)
  kernel(name, G) {
    if (G && this.meta.tensors[name + '.w'].q) return this.packedKernel(name, G);
    const { shape, data } = this.raw(name + '.w');
    const [co, ci] = shape,
      kz = shape.length === 5 ? shape[2] : 1,
      k = shape[shape.length - 1];
    const cin4 = up4(ci),
      ob = Math.ceil(co / 8),
      n = G ? G.length : 1,
      P = n * n;
    const out = new Float32Array(P * ob * kz * cin4 * 32);
    const tmp = new Float64Array(n * 3);
    for (let o = 0; o < co; o++)
      for (let i = 0; i < ci; i++)
        for (let z = 0; z < kz; z++) {
          const at = ((o * ci + i) * kz + z) * k * k;
          const base = ((o >> 3) * kz + z) * cin4 + (i >> 2),
            lane = (i & 3) * 8 + (o & 7);
          if (!G) {
            out[base * 32 + lane] = data[at];
            continue;
          }
          for (let r = 0; r < n; r++)
            for (let c = 0; c < 3; c++) tmp[r * 3 + c] = G[r][0] * data[at + c] + G[r][1] * data[at + 3 + c] + G[r][2] * data[at + 6 + c];
          for (let r = 0; r < n; r++)
            for (let c = 0; c < n; c++) {
              const v = tmp[r * 3] * G[c][0] + tmp[r * 3 + 1] * G[c][1] + tmp[r * 3 + 2] * G[c][2];
              out[((r * n + c) * ob * kz * cin4 + base) * 32 + lane] = v;
            }
        }
    return { buf: this.upload(out), cin4, cout4: up4(co), ob, kz, P };
  }

  // The same from 8 bit weights, on the graphics chip: once, or (lean) right before each use, which takes far less memory and some time.
  packedKernel(name, G) {
    const t = this.meta.tensors[name + '.w'],
      [co, ci] = t.shape,
      kz = t.shape.length === 5 ? t.shape[2] : 1,
      n = G.length,
      P = n * n;
    const cin4 = up4(ci),
      ob = Math.ceil(co / 8),
      N = ob * kz * cin4 * 8,
      out = this.lean ? this.temp('K', P * N) : this.buffer(P * N);
    const put = a => {
      const b = this.dev.createBuffer({ size: Math.ceil(a.byteLength / 4) * 4, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST }),
        z = new Uint8Array(b.size);
      z.set(new Uint8Array(a.buffer, a.byteOffset, a.byteLength));
      this.dev.queue.writeBuffer(b, 0, z);
      return b;
    };
    const w = put(new Int8Array(this.bin, t.offset, co * ci * kz * 9)),
      s = put(new Float32Array(this.bin, t.scale, co));
    this.op(
      'kernel',
      `
@group(0) @binding(0) var<storage, read> w: array<u32>;
@group(0) @binding(1) var<storage, read> s: array<f32>;
@group(0) @binding(2) var<storage, read_write> o: array<V>;
fn at(oc: u32, i: u32, z: u32, k: u32) -> f32 {
  if (oc >= ${co}u || i >= ${ci}u) { return 0.0; }
  let j = ((oc * ${ci}u + i) * ${kz}u + z) * 9u + k;
  return f32(extractBits(bitcast<i32>(w[j / 4u]), (j % 4u) * 8u, 8u)) * s[oc];
}
@compute @workgroup_size(64) fn main(@builtin(global_invocation_id) id: vec3u) {
  let g = id.y * 16384u + id.x; if (g >= ${N}u) { return; }
  let base = g / 8u; let v = g % 8u; let i = (base % ${cin4}u) * 4u + v / 2u; let z = (base / ${cin4}u) % ${kz}u;
  let oc = base / ${cin4 * kz}u * 8u + (v % 2u) * 4u;
  var a: array<vec4f, 9>; var b: array<vec4f, ${n * 3}>;
  for (var k = 0u; k < 9u; k++) { a[k] = vec4f(at(oc, i, z, k), at(oc + 1u, i, z, k), at(oc + 2u, i, z, k), at(oc + 3u, i, z, k)); }
  for (var c = 0u; c < 3u; c++) { ${G.map(
    (r, q) =>
      `b[${q * 3}u + c] = ${[0, 1, 2]
        .map(k => (Math.abs(r[k]) < 1e-12 ? null : `${lit(r[k])} * a[${k * 3}u + c]`))
        .filter(Boolean)
        .join(' + ')};`,
  ).join(' ')} }
  for (var r = 0u; r < ${n}u; r++) { ${G.map(
    (c, q) =>
      `o[(r * ${n}u + ${q}u) * ${N}u + g] = V(${[0, 1, 2]
        .map(k => (Math.abs(c[k]) < 1e-12 ? null : `${lit(c[k])} * b[r * 3u + ${k}u]`))
        .filter(Boolean)
        .join(' + ')});`,
  ).join(' ')} }
}`,
      [w, s, out],
      [Math.min(N, 16384) / 64, Math.ceil(N / 16384), 1],
    );
    if (!this.lean) {
      this.once.push(this.ops.pop());
      this.gone.push(w, s);
    }
    return { buf: out, cin4, cout4: up4(co), ob, kz, P };
  }

  // ---- convolution pieces ----
  // 4x4-tile input transform -> [p][tile][group]
  winoIn(x, cin4, D, H, W, { off = 0, act = '', s = 1, from = 0, T = D * up4(H) * up4(W) } = {}, dst = null) {
    const Tx = up4(W),
      Ty = up4(H);
    const out = dst || this.temp('V', 36 * T * cin4);
    this.op(
      'winoIn',
      `
@group(0) @binding(0) var<storage, read> x: array<V>;
@group(0) @binding(1) var<storage, read_write> o: array<V>;
fn px(c: i32, d: i32, yy: i32, xx: i32) -> V {
  if (yy < 0 || xx < 0 || yy >= ${H} || xx >= ${W}) { return V(0); }
  let v = x[((c + ${off}) * ${D} + d) * ${H * W} + yy * ${W} + xx]${s === 1 ? '' : ` * F(${1 / s})`};
  return ${act === 'lrelu' ? 'select(v * F(0.2), v, v > V(0))' : 'v'};
}
@compute @workgroup_size(8, 4, 1) fn main(@builtin(global_invocation_id) id: vec3u) {
  if (id.x >= ${T} || id.y >= ${cin4}) { return; }
  let t = i32(id.x); let c = i32(id.y);
  let d = (t + ${from}) / ${Ty * Tx}; let r = (t + ${from}) % ${Ty * Tx};
  let y0 = (r / ${Tx}) * 4 - 1; let x0 = (r % ${Tx}) * 4 - 1;
  var a: array<V, 36>;
  for (var j = 0; j < 6; j++) {
    ${[0, 1, 2, 3, 4, 5].map(i => `let v${i} = px(c, d, y0 + ${i}, x0 + j);`).join(' ')}
    ${BT.map((row, i) => `a[${i * 6} + j] = ${comb(row, k => `v${k}`)};`).join('\n    ')}
  }
  for (var i = 0; i < 6; i++) {
    ${[0, 1, 2, 3, 4, 5].map(i => `let v${i} = a[i * 6 + ${i}];`).join(' ')}
    ${BT.map((row, j) => `o[((i * 6 + ${j}) * ${T} + t) * ${cin4} + c] = ${comb(row, k => `v${k}`)};`).join('\n    ')}
  }
}`,
      [x, out],
      [T / 8, cin4 / 4, 1],
    );
    return { buf: out, T, stride: Ty * Tx, P: 36 };
  }
  // per-cell transform for a convolution whose input is x enlarged by nearest neighbour
  cellIn(x, cin4, D, H, W, { off = 0 } = {}, dst = null) {
    const T = D * H * W,
      out = dst || this.temp('V', 9 * T * cin4);
    this.op(
      'cellIn',
      `
@group(0) @binding(0) var<storage, read> x: array<V>;
@group(0) @binding(1) var<storage, read_write> o: array<V>;
fn px(c: i32, d: i32, yy: i32, xx: i32) -> V {
  if (yy < 0 || xx < 0 || yy >= ${H} || xx >= ${W}) { return V(0); }
  return x[((c + ${off}) * ${D} + d) * ${H * W} + yy * ${W} + xx];
}
@compute @workgroup_size(8, 4, 1) fn main(@builtin(global_invocation_id) id: vec3u) {
  if (id.x >= ${T} || id.y >= ${cin4}) { return; }
  let t = i32(id.x); let c = i32(id.y);
  let d = t / ${H * W}; let y = (t / ${W}) % ${H}; let xx = t % ${W};
  var a: array<V, 9>;
  for (var j = 0; j < 3; j++) {
    let m = px(c, d, y, xx + j - 1);
    a[j] = m; a[3 + j] = px(c, d, y - 1, xx + j - 1) - m; a[6 + j] = px(c, d, y + 1, xx + j - 1) - m;
  }
  for (var i = 0; i < 3; i++) {
    let m = a[i * 3 + 1];
    o[((i * 3) * ${T} + t) * ${cin4} + c] = m;
    o[((i * 3 + 1) * ${T} + t) * ${cin4} + c] = a[i * 3] - m;
    o[((i * 3 + 2) * ${T} + t) * ${cin4} + c] = a[i * 3 + 2] - m;
  }
}`,
      [x, out],
      [T / 8, cin4 / 4, 1],
    );
    return { buf: out, T, stride: H * W, P: 9 };
  }
  // the multiply: out[p][tile][group] = sum over depth taps and input groups
  mul(v, k) {
    const { T, stride, P } = v,
      { cin4, cout4, ob, kz } = k;
    const out = this.temp('Y', P * T * ob * 2),
      Tb = Math.ceil(T / 4),
      D = T / stride;
    const load = (n, z) => (kz === 1 ? `x[b${n} + i]` : `x[u32(i32(b${n}) + ${(z - 1) * stride * cin4}) + i]`);
    const body = z => {
      const guard = n =>
        kz === 1 || z === 1 ? '' : z === 0 ? `if (d${n} == 0u) { a${n} = V(0); }` : `if (d${n} == ${D - 1}u) { a${n} = V(0); }`;
      // the guarded tap may point outside the buffer; WebGPU clamps the read and the value is zeroed
      return `
  for (var i = 0u; i < ${cin4}u; i++) {
    let w = kb + (${z * cin4}u + i) * 8u;
    let k0 = k[w]; let k1 = k[w + 1u]; let k2 = k[w + 2u]; let k3 = k[w + 3u];
    let k4 = k[w + 4u]; let k5 = k[w + 5u]; let k6 = k[w + 6u]; let k7 = k[w + 7u];
    ${[0, 1, 2, 3].map(n => `var a${n} = ${load(n, z)}; ${guard(n)}`).join('\n    ')}
    ${[0, 1, 2, 3].map(n => `p${n} += a${n}.x * k0 + a${n}.y * k2 + a${n}.z * k4 + a${n}.w * k6; q${n} += a${n}.x * k1 + a${n}.y * k3 + a${n}.z * k5 + a${n}.w * k7;`).join('\n    ')}
  }`;
    };
    this.op(
      'mul',
      `
@group(0) @binding(0) var<storage, read> x: array<V>;
@group(0) @binding(1) var<storage, read> k: array<V>;
@group(0) @binding(2) var<storage, read_write> o: array<V>;
@compute @workgroup_size(8, 4, 1) fn main(@builtin(global_invocation_id) id: vec3u) {
  if (id.x >= ${Tb}u || id.y >= ${ob}u) { return; }
  let p = id.z; let t = id.x * 4u;
  let kb = (p * ${ob}u + id.y) * ${kz * cin4 * 8}u;
  ${[0, 1, 2, 3].map(n => `let t${n} = min(t + ${n}u, ${T - 1}u); let b${n} = (p * ${T}u + t${n}) * ${cin4}u;${kz > 1 ? ` let d${n} = t${n} / ${stride}u;` : ''}`).join('\n  ')}
  ${[0, 1, 2, 3].map(n => `var p${n} = V(0); var q${n} = V(0);`).join(' ')}
  ${Array.from({ length: kz }, (_, z) => body(kz === 1 ? 0 : z)).join('')}
  ${[0, 1, 2, 3].map(n => `{ let w = (p * ${T}u + t${n}) * ${ob * 2}u + id.y * 2u; o[w] = p${n}; o[w + 1u] = q${n}; }`).join('\n  ')}
}`,
      [v.buf, k.buf, out],
      [Tb / 8, ob / 4, P],
    );
    return out;
  }
  act(kind, v = 'v') {
    return kind === 'relu'
      ? `max(${v}, V(0))`
      : kind === 'lrelu01'
        ? `select(${v} * F(0.01), ${v}, ${v} > V(0))`
        : kind === 'prelu'
          ? `select(${v} * slope, ${v}, ${v} > V(0))`
          : v;
  }

  winoOut(y, k, dst, D, H, W, name, { off = 0, act = '', add = null, pool = false, s = 1, from = 0, T = D * up4(H) * up4(W) } = {}) {
    const Tx = up4(W),
      Ty = up4(H),
      c4 = k.cout4;
    const bufs = [y, this.bias(name, c4), dst];
    if (add) bufs.push(add);
    const oh = pool ? H / 2 : H,
      ow = pool ? W / 2 : W;
    this.op(
      'winoOut',
      `
@group(0) @binding(0) var<storage, read> y: array<V>;
@group(0) @binding(1) var<storage, read> b: array<V>;
@group(0) @binding(2) var<storage, read_write> o: array<V>;
${add ? '@group(0) @binding(3) var<storage, read> r: array<V>;' : ''}
@compute @workgroup_size(8, 4, 1) fn main(@builtin(global_invocation_id) id: vec3u) {
  if (id.x >= ${T}u || id.y >= ${c4}u) { return; }
  let t = id.x; let c = id.y; let d = (t + ${from}u) / ${Ty * Tx}u; let q = (t + ${from}u) % ${Ty * Tx}u;
  let y0 = (q / ${Tx}u) * 4u; let x0 = (q % ${Tx}u) * 4u;
  var a: array<V, 24>;
  for (var j = 0u; j < 6u; j++) {
    ${[0, 1, 2, 3, 4, 5].map(i => `let v${i} = y[((${i * 6}u + j) * ${T}u + t) * ${k.ob * 2}u + c];`).join(' ')}
    ${AT.map((row, i) => `a[${i * 6}u + j] = ${comb(row, n => `v${n}`)};`).join('\n    ')}
  }
  let bias = b[c]; ${act === 'prelu' ? `let slope = b[c + ${c4}u];` : ''} let base = ((c + ${off}u) * ${D}u + d) * ${oh * ow}u;
  ${pool ? 'var s: array<V, 4>;' : ''}
  for (var i = 0u; i < 4u; i++) {
    ${[0, 1, 2, 3, 4, 5].map(n => `let v${n} = a[i * 6u + ${n}u];`).join(' ')}
    ${AT.map((row, j) => {
      const e = s === 1 ? `${comb(row, n => `v${n}`)} + bias` : `(${comb(row, n => `v${n}`)}) * F(${s}) + bias`;
      if (pool) return `{ let v = ${e}; s[(i / 2u) * 2u + ${j >> 1}u] += ${this.act(act)} * F(0.25); }`;
      return `if (y0 + i < ${H}u && x0 + ${j}u < ${W}u) { let w = base + (y0 + i) * ${W}u + x0 + ${j}u; let v = ${e}; o[w] = ${this.act(act)}${add ? ' + r[w]' : ''}; }`;
    }).join('\n    ')}
  }
  ${pool ? `for (var i = 0u; i < 4u; i++) { let yy = y0 / 2u + i / 2u; let xx = x0 / 2u + i % 2u; if (yy < ${oh}u && xx < ${ow}u) { o[base + yy * ${ow}u + xx] = s[i]; } }` : ''}
}`,
      bufs,
      [T / 8, c4 / 4, 1],
    );
  }
  // scale 2 or 4: expands every source cell to scale x scale outputs
  cellOut(y, k, dst, D, H, W, scale, name, { off = 0, act = '' } = {}) {
    const T = D * H * W,
      c4 = k.cout4,
      OW = W * scale,
      OH = H * scale;
    const sel = scale === 2 ? [1, 2] : [1, 0, 0, 2];
    this.op(
      'cellOut',
      `
@group(0) @binding(0) var<storage, read> y: array<V>;
@group(0) @binding(1) var<storage, read> b: array<V>;
@group(0) @binding(2) var<storage, read_write> o: array<V>;
@compute @workgroup_size(8, 4, 1) fn main(@builtin(global_invocation_id) id: vec3u) {
  if (id.x >= ${T}u || id.y >= ${c4}u) { return; }
  let t = id.x; let c = id.y; let d = t / ${H * W}u; let yy = (t / ${W}u) % ${H}u; let xx = t % ${W}u;
  var a: array<V, 9>;
  for (var j = 0u; j < 3u; j++) {
    let m = y[(j * ${T}u + t) * ${k.ob * 2}u + c];
    a[j] = m; a[3u + j] = m + y[((3u + j) * ${T}u + t) * ${k.ob * 2}u + c]; a[6u + j] = m + y[((6u + j) * ${T}u + t) * ${k.ob * 2}u + c];
  }
  for (var i = 0u; i < 3u; i++) { let m = a[i * 3u] + b[c]; ${['m', 'm + a[i * 3u + 1u]', 'm + a[i * 3u + 2u]'].map((e, n) => `let e${n} = ${e};`).join(' ')}
    ${[0, 1, 2].map(n => `{ let v = e${n}; a[i * 3u + ${n}u] = ${this.act(act)}; }`).join(' ')} }
  let base = ((c + ${off}u) * ${D}u + d) * ${OH * OW}u + yy * ${scale * OW}u + xx * ${scale}u;
  ${sel.map((r, i) => sel.map((q, j) => `o[base + ${i * OW + j}u] = a[${r * 3 + q}];`).join(' ')).join('\n  ')}
}`,
      [y, this.bias(name, c4), dst],
      [T / 8, c4 / 4, 1],
    );
  }
  conv3(x, dst, D, H, W, name, o = {}) {
    const k = this.kernel(name, G36),
      T = D * up4(H) * up4(W),
      n = D === 1 && !o.pre && T >= 1024 ? T / 1024 : 1; // in strips: less memory
    for (let i = 0; i < n; i++) {
      const part = n > 1 ? { from: (T / n) * i, T: T / n } : {};
      const v = o.pre || this.winoIn(x, k.cin4, D, H, W, { off: o.inOff, act: o.inAct, s: o.s, ...part });
      this.winoOut(this.mul(v, k), k, dst, D, H, W, name, { ...o, ...part });
    }
  }
  convUp(x, dst, D, H, W, scale, name, o = {}) {
    const k = this.kernel(name, G9);
    const v = o.pre || this.cellIn(x, k.cin4, D, H, W, { off: o.inOff });
    this.cellOut(this.mul(v, k), k, dst, D, H, W, scale, name, o);
  }
  conv1(x, dst, H, W, name) {
    const k = this.kernel(name, null),
      n = H * W;
    this.op(
      'conv1',
      `
@group(0) @binding(0) var<storage, read> x: array<V>;
@group(0) @binding(1) var<storage, read> k: array<V>;
@group(0) @binding(2) var<storage, read> b: array<V>;
@group(0) @binding(3) var<storage, read_write> o: array<V>;
@compute @workgroup_size(8, 4, 1) fn main(@builtin(global_invocation_id) id: vec3u) {
  if (id.x >= ${n / 4}u || id.y >= ${k.ob}u) { return; }
  let s = id.x * 4u; let kb = id.y * ${k.cin4 * 8}u;
  ${[0, 1, 2, 3].map(j => `var p${j} = b[id.y * 2u]; var q${j} = b[id.y * 2u + 1u];`).join(' ')}
  for (var i = 0u; i < ${k.cin4}u; i++) {
    let w = kb + i * 8u; let r = i * ${n}u + s;
    ${[0, 1, 2, 3, 4, 5, 6, 7].map(j => `let k${j} = k[w + ${j}u];`).join(' ')}
    ${[0, 1, 2, 3].map(j => `{ let a = x[r + ${j}u]; p${j} += a.x * k0 + a.y * k2 + a.z * k4 + a.w * k6; q${j} += a.x * k1 + a.y * k3 + a.z * k5 + a.w * k7; }`).join('\n    ')}
  }
  ${[0, 1, 2, 3].map(j => `o[id.y * ${2 * n}u + s + ${j}u] = p${j}; o[(id.y * 2u + 1u) * ${n}u + s + ${j}u] = q${j};`).join('\n  ')}
}`,
      [x, k.buf, this.bias(name, k.ob * 2), dst],
      [n / 32, k.ob / 4, 1],
    );
  }

  // instance norm + spatial gamma/beta (+ leaky relu). x may be half the size of the output (nearest enlargement).
  stats(x, c4, H, W) {
    // A square of the picture would have other averages than the whole one, so it gets those of the whole picture.
    if (this.near?.norms) return this.upload32(this.near.norms[this.norms.push(0) - 1]);
    const rows = this.buffer(c4 * H * 2, 'f32'),
      out = this.buffer(c4 * 2, 'f32');
    this.op(
      'rowSum',
      `
@group(0) @binding(0) var<storage, read> x: array<V>;
@group(0) @binding(1) var<storage, read_write> o: array<vec4f>;
@compute @workgroup_size(16, 4, 1) fn main(@builtin(global_invocation_id) id: vec3u) {
  if (id.x >= ${H}u || id.y >= ${c4}u) { return; }
  let r = id.y * ${H}u + id.x; var s = vec4f(0); var q = vec4f(0);
  for (var i = 0u; i < ${W}u; i++) { let v = vec4f(x[r * ${W}u + i]); s += v; q += v * v; }
  o[r * 2u] = s; o[r * 2u + 1u] = q;
}`,
      [x, rows],
      [H / 16, c4 / 4, 1],
    );
    this.op(
      'stats',
      `
@group(0) @binding(0) var<storage, read> x: array<vec4f>;
@group(0) @binding(1) var<storage, read_write> o: array<vec4f>;
@compute @workgroup_size(16, 1, 1) fn main(@builtin(global_invocation_id) id: vec3u) {
  if (id.x >= ${c4}u) { return; }
  var s = vec4f(0); var q = vec4f(0);
  for (var i = 0u; i < ${H}u; i++) { let r = (id.x * ${H}u + i) * 2u; s += x[r]; q += x[r + 1u]; }
  let m = s / ${H * W}.0; let v = max(q / ${H * W}.0 - m * m, vec4f(0));
  o[id.x * 2u] = m; o[id.x * 2u + 1u] = 1.0 / sqrt(v + 1e-5);
}`,
      [rows, out],
      [c4 / 16, 1, 1],
    );
    this.norms.push(out);
    return out;
  }
  upload32(a) {
    const b = this.buffer(a.length / 4, 'f32');
    this.dev.queue.writeBuffer(b, 0, a);
    return b;
  }
  // low > 1: brightness/shift maps are 64 px and are read with bilinear enlargement
  spade(x, st, gb, dst, c4, H, W, half, act, low = 1) {
    const L = H / low,
      map =
        low === 1
          ? 'let ga = g[i]; let be = g[i + ${n}u];'.replace('${n}', c4 * H * W)
          : `
  let p = clamp((vec2f(id.xy) + 0.5) / ${low}.0 - 0.5, vec2f(0), vec2f(${L - 1}.0)); let b = vec2u(p); let e = min(b + 1u, vec2u(${L - 1}u)); let w = vec2<F>(p - vec2f(b));
  let r0 = (id.z * ${L}u + b.y) * ${L}u; let r1 = (id.z * ${L}u + e.y) * ${L}u; let z = ${c4 * L * L}u;
  let ga = mix(mix(g[r0 + b.x], g[r0 + e.x], w.x), mix(g[r1 + b.x], g[r1 + e.x], w.x), w.y);
  let be = mix(mix(g[z + r0 + b.x], g[z + r0 + e.x], w.x), mix(g[z + r1 + b.x], g[z + r1 + e.x], w.x), w.y);`;
    this.op(
      'spade',
      `
@group(0) @binding(0) var<storage, read> x: array<V>;
@group(0) @binding(1) var<storage, read> s: array<vec4f>;
@group(0) @binding(2) var<storage, read> g: array<V>;
@group(0) @binding(3) var<storage, read_write> o: array<V>;
@compute @workgroup_size(8, 4, 2) fn main(@builtin(global_invocation_id) id: vec3u) {
  if (id.x >= ${W}u || id.y >= ${H}u || id.z >= ${c4}u) { return; }
  let i = (id.z * ${H}u + id.y) * ${W}u + id.x;
  let j = ${half ? `(id.z * ${H / 2}u + id.y / 2u) * ${W / 2}u + id.x / 2u` : 'i'};
  let n = V((vec4f(x[j]) - s[id.z * 2u]) * s[id.z * 2u + 1u]);
  ${map}
  let v = n * (V(1) + ga) + be;
  o[i] = ${act ? 'select(v * F(0.2), v, v > V(0))' : 'v'};
}`,
      [x, st, gb, dst],
      [W / 8, H / 4, c4 / 2],
    );
  }

  // ---- the networks ----
  /** The fine detail of the two portraits (pores, lashes, single hairs), side by side, taken out of the weight file: grey plus what is finer than 8 pixels. Left the one everything is drawn from, right the one with lips and eyes closed. */
  async skin() {
    const { offset, size } = this.meta.detail,
      shot = await createImageBitmap(new Blob([new Uint8Array(this.bin, offset, size)], { type: 'image/jpeg' }), {
        colorSpaceConversion: 'none',
        premultiplyAlpha: 'none',
      });
    this.detail = this.dev.createTexture({
      size: [2048, 1024],
      format: 'rgba8unorm',
      usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST | GPUTextureUsage.RENDER_ATTACHMENT,
    });
    this.dev.queue.copyExternalImageToTexture({ source: shot }, { texture: this.detail }, [2048, 1024]);
  }
  /** A network that has learnt one person: colours and shapes of its own, and for every spot where in the portrait it comes from and how much of the detail there belongs here. */
  fineImage(im, flow, D, M, W) {
    const n = W * W,
      d = this.raw('depth.w').data,
      m = Math.max(...d),
      e = [...d].map(v => Math.exp(v - m)),
      sum = e.reduce((a, b) => a + b),
      from = this.buffer(M * M, 'f32');
    this.op(
      'pointer',
      `
@group(0) @binding(0) var<storage, read> f: array<vec4f>;
@group(0) @binding(1) var<storage, read_write> o: array<vec4f>;
@compute @workgroup_size(8, 8, 1) fn main(@builtin(global_invocation_id) id: vec3u) {
  let i = id.y * ${M}u + id.x;
  o[i] = (${e.map((v, k) => `${lit(v / sum)} * f[${k * M * M}u + i]`).join(' + ')} + 1.0) * 512.0 - 0.5;
}`,
      [flow, from],
      [M / 8, M / 8, 1],
    );
    this.op(
      'image',
      `
@group(0) @binding(0) var<storage, read> x: array<V>;
@group(0) @binding(1) var<storage, read> f: array<vec4f>;
@group(0) @binding(2) var skin: texture_2d<f32>;
@group(0) @binding(3) var soft_: sampler;
@group(0) @binding(4) var o: texture_storage_2d<rgba8unorm, write>;
fn at_(p: vec2i) -> i32 { let q = clamp(p, vec2i(0), vec2i(${W - 1})); return q.y * ${W} + q.x; }
fn fine(p: vec2f, side: f32) -> vec3f { return textureSampleLevel(skin, soft_, (clamp(p, vec2f(0), vec2f(1023.0)) + vec2f(side, 0.0) + 0.5) / vec2f(2048.0, 1024.0), 0.0).rgb - 0.5; }
@compute @workgroup_size(8, 8, 1) fn main(@builtin(global_invocation_id) id: vec3u) {
  let at = id.y * ${W}u + id.x; let c = vec2i(id.xy);
  var a: array<vec4f, 9>; var m: array<vec2f, 9>;
  for (var j = 0; j < 3; j++) { for (var i = 0; i < 3; i++) { let q = at_(c + vec2i(i - 1, j - 1)); a[j * 3 + i] = vec4f(x[${12 * n} + q]); m[j * 3 + i] = vec2f(x[${13 * n} + q].xy); } }
  for (var i = 0u; i < 4u; i++) {
    let r = vec4f(x[i * ${n}u + at]); let g = vec4f(x[(4u + i) * ${n}u + at]); let b = vec4f(x[(8u + i) * ${n}u + at]);
    for (var j = 0u; j < 4u; j++) {
      let px = id.xy * 4u + vec2u(j, i);
      let t = (vec2f(f32(j), f32(i)) + 0.5) / 4.0 + 0.5; let u = vec2u(t); let w = fract(t); let k = u.y * 3u + u.x;
      let shift = mix(mix(a[k], a[k + 1u], w.x), mix(a[k + 3u], a[k + 4u], w.x), w.y);
      let much = 1.0 / (1.0 + exp(-mix(mix(m[k], m[k + 1u], w.x), mix(m[k + 3u], m[k + 4u], w.x), w.y)));
      let s = clamp((vec2f(px) + 0.5) / ${1024 / M}.0 - 0.5, vec2f(0), vec2f(${M - 1}.0)); let l = vec2u(s); let h = min(l + 1u, vec2u(${M - 1}u)); let v = s - vec2f(l);
      let base = mix(mix(f[l.y * ${M}u + l.x], f[l.y * ${M}u + h.x], v.x), mix(f[h.y * ${M}u + l.x], f[h.y * ${M}u + h.x], v.x), v.y).xy;
      textureStore(o, px, vec4f(1.0 / (1.0 + exp(-vec3f(r[j], g[j], b[j]))) + much.x * fine(base + shift.xy * 16.0, 0.0) + much.y * fine(base + shift.zw * 16.0, 1024.0), 1.0));
    }
  }
}`,
      [im, from, this.detail, this.dev.createSampler({ magFilter: 'linear', minFilter: 'linear' }), this.out],
      [W / 8, W / 8, 1],
    );
  }
  /** Where every part of the picture comes from (flow) and what was hidden (occ). */
  motion(D, M, C) {
    this.part = 'flow';
    const { nb } = this.meta;
    this.kp = this.dev.createBuffer({ size: 21 * 32, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
    this.feat = this.buffer(8 * D * 64 * 64); // [group][d][y][x]
    this.small = this.buffer(D * M * M); // compressed features, computed once per portrait
    // concat buffers: level i holds [up output | skip], level 0 = [last up output | network input]
    const upC = Array.from({ length: nb }, (_, i) => C('up' + (nb - 1 - i))[0] / 4),
      inG = 28;
    const skipC = [inG, ...Array.from({ length: nb - 1 }, (_, i) => C('down' + i)[0] / 4)];
    const size = Array.from({ length: nb + 1 }, (_, i) => M >> i);
    const cat = skipC.map((s, i) => this.buffer((upC[i] + s) * D * size[i] * size[i]));
    const deep = this.buffer((C('down' + (nb - 1))[0] / 4) * D * size[nb] * size[nb]);
    this.op(
      'motionIn',
      `
@group(0) @binding(0) var<storage, read> f: array<V>;
@group(0) @binding(1) var<storage, read> kp: array<vec4f>;
@group(0) @binding(2) var<storage, read_write> o: array<V>;
fn px(d: i32, y: i32, x: i32) -> vec4f {
  if (d < 0 || y < 0 || x < 0 || d >= ${D} || y >= ${M} || x >= ${M}) { return vec4f(0); }
  return vec4f(f[(d * ${M} + y) * ${M} + x]);
}
fn sample(g: vec3f) -> vec4f {
  let p = ((g + 1.0) * vec3f(${M}.0, ${M}.0, ${D}.0) - 1.0) * 0.5;
  let b = floor(p); let w = p - b; let i = vec3i(b);
  let a = mix(mix(px(i.z, i.y, i.x), px(i.z, i.y, i.x + 1), w.x), mix(px(i.z, i.y + 1, i.x), px(i.z, i.y + 1, i.x + 1), w.x), w.y);
  let c = mix(mix(px(i.z + 1, i.y, i.x), px(i.z + 1, i.y, i.x + 1), w.x), mix(px(i.z + 1, i.y + 1, i.x), px(i.z + 1, i.y + 1, i.x + 1), w.x), w.y);
  return mix(a, c, w.z);
}
@compute @workgroup_size(8, 8, 1) fn main(@builtin(global_invocation_id) id: vec3u) {
  let g = vec3f(id) / vec3f(${M - 1}.0, ${M - 1}.0, ${D - 1}.0) * 2.0 - 1.0;
  var a: array<f32, 112>;
  for (var k = 0u; k < 22u; k++) {
    var h = 0.0; var q = g;
    if (k > 0u) {
      let s = kp[(k - 1u) * 2u].xyz; let d = kp[(k - 1u) * 2u + 1u].xyz;
      h = exp(-50.0 * dot(g - d, g - d)) - exp(-50.0 * dot(g - s, g - s)); q = g - d + s;
    }
    let v = sample(q); let i = k * 5u;
    a[i] = h; a[i + 1u] = v.x; a[i + 2u] = v.y; a[i + 3u] = v.z; a[i + 4u] = v.w;
  }
  let at = (id.z * ${M}u + id.y) * ${M}u + id.x;
  for (var c = 0u; c < 28u; c++) { o[(${upC[0]}u + c) * ${D * M * M}u + at] = V(vec4f(a[c * 4u], a[c * 4u + 1u], a[c * 4u + 2u], a[c * 4u + 3u])); }
}`,
      [this.small, this.kp, cat[0]],
      [M / 8, M / 8, D],
    );
    for (let i = 0; i < nb; i++) {
      const last = i === nb - 1;
      this.conv3(cat[i], last ? deep : cat[i + 1], D, size[i], size[i], 'down' + i, {
        inOff: upC[i],
        off: last ? 0 : upC[i + 1],
        act: 'relu',
        pool: true,
      });
    }
    for (let j = 0; j < nb; j++) {
      const l = nb - 1 - j; // writes level l from level l + 1
      this.convUp(j ? cat[l + 1] : deep, cat[l], D, size[l + 1], size[l + 1], 2, 'up' + j, { act: 'relu' });
    }
    const pg = upC[0] + inG,
      pred = this.buffer(pg * D * M * M),
      mask = this.buffer(6 * D * M * M);
    this.conv3(cat[0], pred, D, M, M, 'hg', { act: 'relu' });
    this.conv3(pred, mask, D, M, M, 'mask');
    const flow = (this.flow = this.buffer(D * M * M, 'f32')),
      occ = (this.occ = this.buffer((M * M) / 4, 'f32'));
    this.op(
      'flow',
      `
@group(0) @binding(0) var<storage, read> m: array<V>;
@group(0) @binding(1) var<storage, read> kp: array<vec4f>;
@group(0) @binding(2) var<storage, read_write> o: array<vec4f>;
@compute @workgroup_size(8, 8, 1) fn main(@builtin(global_invocation_id) id: vec3u) {
  let g = vec3f(id) / vec3f(${M - 1}.0, ${M - 1}.0, ${D - 1}.0) * 2.0 - 1.0;
  let at = (id.z * ${M}u + id.y) * ${M}u + id.x;
  var a: array<vec4f, 6>; var top = -1e9;
  for (var i = 0u; i < 6u; i++) { a[i] = vec4f(m[i * ${D * M * M}u + at]); }
  for (var k = 0u; k < 22u; k++) { top = max(top, a[k / 4u][k % 4u]); }
  var sum = 0.0; var f = vec3f(0);
  for (var k = 0u; k < 22u; k++) {
    let e = exp(a[k / 4u][k % 4u] - top); sum += e;
    if (k > 0u) { f += e * (kp[(k - 1u) * 2u].xyz - kp[(k - 1u) * 2u + 1u].xyz); }
  }
  o[at] = vec4f(g + f / sum, 0);
}`,
      [mask, this.kp, flow],
      [M / 8, M / 8, D],
    );
    // 7x7 occlusion head over all depths
    const ow = this.raw('occ.w');
    if (ow.shape[1] === 32) this.occLite(ow.data, mask, occ, M);
    else {
      const ok = new Float32Array(49 * D * pg * 4);
      const oc = ow.shape[1] / D;
      for (let c = 0; c < oc; c++)
        for (let d = 0; d < D; d++)
          for (let q = 0; q < 49; q++) ok[(((c >> 2) * D + d) * 49 + q) * 4 + (c & 3)] = ow.data[(c * D + d) * 49 + q];
      const part = this.buffer((D * M * M) / 4, 'f32');
      this.op(
        'occlusion',
        `
@group(0) @binding(0) var<storage, read> x: array<V>;
@group(0) @binding(1) var<storage, read> k: array<V>;
@group(0) @binding(2) var<storage, read_write> o: array<f32>;
@compute @workgroup_size(8, 8, 1) fn main(@builtin(global_invocation_id) id: vec3u) {
  let y0 = max(i32(id.y) - 3, 0); let y1 = min(i32(id.y) + 4, ${M}); let x0 = max(i32(id.x) - 3, 0); let x1 = min(i32(id.x) + 4, ${M});
  var s = 0.0;
  for (var y = y0; y < y1; y++) { for (var i = x0; i < x1; i++) {
    let xb = i32(id.z) * ${M * M} + y * ${M} + i; let kb = i32(id.z) * 49 + (y - i32(id.y) + 3) * 7 + i - i32(id.x) + 3; var r = F(0);
    for (var c = 0; c < ${pg}; c++) { r += dot(x[xb + c * ${D * M * M}], k[kb + c * ${D * 49}]); }
    s += f32(r);
  } }
  o[(id.z * ${M}u + id.y) * ${M}u + id.x] = s;
}`,
        [pred, this.upload(ok), part],
        [M / 8, M / 8, D],
      );
      this.op(
        'occlusion',
        `
@group(0) @binding(0) var<storage, read> x: array<f32>;
@group(0) @binding(1) var<storage, read_write> o: array<f32>;
@compute @workgroup_size(8, 8, 1) fn main(@builtin(global_invocation_id) id: vec3u) {
  let i = id.y * ${M}u + id.x; var s = ${lit(this.raw('occ.b').data[0])};
  for (var d = 0u; d < ${D}u; d++) { s += x[d * ${M * M}u + i]; }
  o[i] = 1.0 / (1.0 + exp(-s));
}`,
        [part, occ],
        [M / 8, M / 8, 1],
      );
    }
  }
  build() {
    const { n_mid, low } = this.meta,
      near = this.near,
      C = n => this.meta.tensors[n + '.w'].shape;
    // near: only a square of the picture, N of its 64 cells wide, with the movement another network has already worked out.
    const move = near?.of ?? this,
      md = near?.of ? near.of.meta.motion_down : this.meta.motion_down,
      D = 16,
      M = 64 / md,
      N = near ? near.N : 64,
      NN = N * N;
    if (near) {
      if (near.of) this.feat = near.of.feat;
      this.at = this.dev.createBuffer({ size: 16, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
    }
    if (move === this) this.motion(D, M, C);
    const { flow, occ } = move,
      at = near ? [this.at] : [],
      bindAt = n => (near ? `@group(0) @binding(${n}) var<storage, read> corner: array<u32>;` : ''),
      here = near ? '(id.xy + vec2u(corner[0], corner[1]))' : 'id.xy';
    this.part = 'warp';
    const vol = this.buffer(128 * NN);
    const lerpAt =
      md === 1
        ? ''
        : `
  let p = max((vec2f(${here}) + 0.5) / ${md}.0 - 0.5, vec2f(0)); let b = vec2u(p); let e = min(b + 1u, vec2u(${M - 1}u)); let w = p - vec2f(b);`;
    const lerp = f =>
      md === 1
        ? f(`${here}.y`, `${here}.x`)
        : `mix(mix(${f('b.y', 'b.x')}, ${f('b.y', 'e.x')}, w.x), mix(${f('e.y', 'b.x')}, ${f('e.y', 'e.x')}, w.x), w.y)`;
    this.op(
      'warp',
      `
@group(0) @binding(0) var<storage, read> f: array<V>;
@group(0) @binding(1) var<storage, read> fl: array<vec4f>;
@group(0) @binding(2) var<storage, read_write> o: array<V>;
${bindAt(3)}
@compute @workgroup_size(8, 8, 1) fn main(@builtin(global_invocation_id) id: vec3u) {${lerpAt}
  let g = ${lerp((y, x) => `fl[(id.z * ${M}u + ${y}) * ${M}u + ${x}]`)}.xyz;
  let q = ((g + 1.0) * vec3f(64.0, 64.0, ${D}.0) - 1.0) * 0.5;
  let fb = floor(q); let r = q - fb; let i = vec3i(fb);
  var a: array<V, 8>;
  for (var c = 0; c < 8; c++) {
    let n = i + vec3i(c & 1, (c >> 1) & 1, c >> 2);
    if (any(n < vec3i(0)) || n.x > 63 || n.y > 63 || n.z > ${D - 1}) { continue; }
    let s = select(1.0 - r, r, vec3<bool>((c & 1) != 0, (c & 2) != 0, (c & 4) != 0));
    let m = F(s.x * s.y * s.z); let at = (n.z * 64 + n.y) * 64 + n.x;
    for (var j = 0; j < 8; j++) { a[j] += m * f[j * ${D * 4096} + at]; }
  }
  for (var j = 0u; j < 8u; j++) { o[(id.z * 8u + j) * ${NN}u + id.y * ${N}u + id.x] = a[j]; }
}`,
      [this.feat, flow, vol, ...at],
      [N / 8, N / 8, D],
    );
    const t3 = this.buffer(64 * NN),
      t4 = this.buffer(64 * NN),
      seg = (this.seg = this.buffer(64 * NN));
    this.conv3(vol, t3, 1, N, N, 'third', { act: 'lrelu01' });
    this.conv1(t3, t4, N, N, 'fourth');
    this.op(
      'occlude',
      `
@group(0) @binding(0) var<storage, read> x: array<V>;
@group(0) @binding(1) var<storage, read> q: array<f32>;
@group(0) @binding(2) var<storage, read_write> o: array<V>;
${bindAt(3)}
@compute @workgroup_size(8, 8, 1) fn main(@builtin(global_invocation_id) id: vec3u) {${lerpAt}
  let i = (id.z * ${N}u + id.y) * ${N}u + id.x;
  o[i] = x[i] * F(${lerp((y, x) => `q[${y} * ${M}u + ${x}]`)});
}`,
      [t4, occ, seg, ...at],
      [N / 8, N / 8, 64],
    );

    this.part = 'start';
    // decoder: every SPADE reads the same map, so its transforms are shared
    const segV = this.winoIn(seg, 64, 1, N, N, {}, this.buffer(36 * up4(N) * up4(N) * 64));
    const segC = low ? null : this.cellIn(seg, 64, 1, N, N, {}, this.buffer(9 * NN * 64));
    const mid = C('fc')[0] / 4;
    let x = this.buffer(mid * NN),
      y = this.buffer(mid * NN);
    this.conv3(null, x, 1, N, N, 'fc', { pre: segV });
    const block = (b, x, dst, H, half) => {
      this.part = b.replace(/middle_\d/, 'middle');
      const cin = C(b + '.c0')[1] / 4,
        cm = C(b + '.c0')[0] / 4,
        W = H,
        scale = H / N;
      const norm = (n, src, c4, fromHalf, act) => {
        const h = C(`${b}.${n}.sh`)[0] / 4,
          g = low ? N : H,
          sh = this.temp('sh', h * g * g),
          gb = this.temp('gb', 2 * c4 * g * g),
          out = this.temp(n === 's' ? 'ns' : 'n', c4 * H * W);
        if (g === N) this.conv3(null, sh, 1, N, N, `${b}.${n}.sh`, { pre: segV, act: 'relu' });
        else this.convUp(null, sh, 1, N, N, scale, `${b}.${n}.sh`, { pre: segC, act: 'relu' });
        this.conv3(sh, gb, 1, g, g, `${b}.${n}.gb`);
        const S2 = fromHalf ? H / 2 : H;
        const st = n === 's' ? this.lastStats : this.stats(src, c4, S2, S2);
        if (n === '0') this.lastStats = st;
        this.spade(src, st, gb, out, c4, H, W, fromHalf, act, H / g);
        return out;
      };
      const dx = this.temp('dx', cm * H * W);
      this.conv3(norm('0', x, cin, half, true), dx, 1, H, W, b + '.c0');
      let res = x;
      if (C2(b + '.cs', this.meta)) {
        res = this.temp('res', (C(b + '.cs')[0] / 4) * H * W);
        this.conv1(norm('s', x, cin, half, false), res, H, W, b + '.cs');
      }
      this.conv3(norm('1', dx, cm, false, true), dst, 1, H, W, b + '.c1', { add: res, s: 64 }); // activations here can reach tens of thousands; keep fp16 in range
    };
    for (let i = 0; i < n_mid; i++) {
      block(`G_middle_${i}`, x, y, N, false);
      [x, y] = [y, x];
    }
    const u0 = this.buffer((C('up_0.c1')[0] / 4) * 4 * NN),
      u1 = this.buffer((C('up_1.c1')[0] / 4) * 16 * NN),
      im = this.buffer((C('img')[0] / 4) * 16 * NN);
    block('up_0', x, u0, 2 * N, true);
    block('up_1', u0, u1, 4 * N, true);
    this.part = 'img';
    this.conv3(u1, im, 1, 4 * N, 4 * N, 'img', { inAct: 'lrelu' });
    const fine = C('img')[0] === 56; // 4 x 4 pixels at once instead of 2 x 2: networks that have learnt one person draw 1024 x 1024
    this.size = (fine ? 16 : 8) * N;
    this.out = this.dev.createTexture({
      size: [this.size, this.size],
      format: 'rgba8unorm',
      usage: GPUTextureUsage.STORAGE_BINDING | GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_SRC,
    });
    if (fine) this.fineImage(im, flow, D, M, 4 * N);
    else
      this.op(
        'image',
        `
@group(0) @binding(0) var<storage, read> x: array<V>;
@group(0) @binding(1) var o: texture_storage_2d<rgba8unorm, write>;
@compute @workgroup_size(8, 8, 1) fn main(@builtin(global_invocation_id) id: vec3u) {
  let at = id.y * ${4 * N}u + id.x; let r = vec4f(x[at]); let g = vec4f(x[${16 * NN}u + at]); let b = vec4f(x[${32 * NN}u + at]);
  for (var i = 0u; i < 4u; i++) {
    textureStore(o, id.xy * 2u + vec2u(i % 2u, i / 2u), vec4f(1.0 / (1.0 + exp(-vec3f(r[i], g[i], b[i]))), 1.0));
  }
}`,
        [im, this.out],
        [N / 2, N / 2, 1],
      );
    // scratch sizes are known now
    const real = new Map();
    for (const s of Object.values(this.scratch)) real.set(s, this.buffer(s.size));
    for (const o of this.ops) o.bufs = o.bufs.map(b => real.get(b) || b);
  }

  // our own small occlusion layer: reads the two spare channels of the motion mask at all 16 depths
  occLite(w, mask, occ, M) {
    const D = 16,
      k = new Float32Array(D * 49 * 4);
    for (let d = 0; d < D; d++)
      for (let q = 0; q < 49; q++) {
        k[(d * 49 + q) * 4] = w[d * 49 + q];
        k[(d * 49 + q) * 4 + 1] = w[(16 + d) * 49 + q];
      }
    this.op(
      'occLite',
      `
@group(0) @binding(0) var<storage, read> x: array<V>;
@group(0) @binding(1) var<storage, read> k: array<V>;
@group(0) @binding(2) var<storage, read_write> o: array<f32>;
@compute @workgroup_size(8, 8, 1) fn main(@builtin(global_invocation_id) id: vec3u) {
  var s = ${lit(this.raw('occ.b').data[0])};
  let y0 = max(i32(id.y) - 3, 0); let y1 = min(i32(id.y) + 4, ${M}); let x0 = max(i32(id.x) - 3, 0); let x1 = min(i32(id.x) + 4, ${M});
  for (var d = 0; d < ${D}; d++) { var r = F(0); let xb = (${5 * D} + d) * ${M * M};
    for (var y = y0; y < y1; y++) { for (var i = x0; i < x1; i++) { r += dot(x[xb + y * ${M} + i].zw, k[d * 49 + (y - i32(id.y) + 3) * 7 + i - i32(id.x) + 3].xy); } }
    s += f32(r); }
  o[id.y * ${M}u + id.x] = 1.0 / (1.0 + exp(-s));
}`,
      [mask, this.upload(k), occ],
      [M / 8, M / 8, 1],
    );
  }

  // f_s: Float32Array [32][16][64][64] from the appearance network; runs once per portrait
  setPortrait(fs) {
    const D = 16,
      n = D * 4096,
      f = new Float32Array(32 * n),
      M = 64 / this.meta.motion_down,
      md = this.meta.motion_down;
    for (let c = 0; c < 32; c++) {
      const g = (c >> 2) * n * 4 + (c & 3);
      for (let i = 0; i < n; i++) f[g + i * 4] = fs[c * n + i];
    }
    this.write(this.feat, f);
    const { w, b } = this.compress,
      s = new Float32Array(4 * D * M * M);
    for (let d = 0; d < D; d++)
      for (let y = 0; y < 64; y++)
        for (let x = 0; x < 64; x++) {
          const i = (d * 64 + y) * 64 + x,
            o = ((d * M + Math.floor(y / md)) * M + Math.floor(x / md)) * 4;
          for (let k = 0; k < 4; k++) {
            let v = b[k];
            for (let c = 0; c < 32; c++) v += w[k * 32 + c] * fs[c * n + i];
            if (v > 0) s[o + k] += v / (md * md);
          }
        }
    this.write(this.small, s);
  }
  write(buf, f32) {
    const d = this.half ? floatToHalf(f32) : f32;
    this.dev.queue.writeBuffer(buf, 0, d.buffer, d.byteOffset, d.byteLength);
  }

  // encodes one frame into `enc`; the picture lands in this.out
  encode(enc, kpS, kpD, again = false) {
    const k = new Float32Array(21 * 8);
    for (let i = 0; i < 21; i++) {
      k.set(kpS.subarray(i * 3, i * 3 + 3), i * 8);
      k.set(kpD.subarray(i * 3, i * 3 + 3), i * 8 + 4);
    }
    if (this.kp) this.dev.queue.writeBuffer(this.kp, 0, k);
    const pass = enc.beginComputePass();
    for (const o of this.ops)
      if (!again || o.part !== 'flow') {
        pass.setPipeline(o.pipe);
        pass.setBindGroup(0, o.bind);
        pass.dispatchWorkgroups(...o.groups);
      }
    pass.end();
  }
}
const C2 = (n, meta) => meta.tensors[n + '.w'];

function prepareCompress(face, meta, bin) {
  const get = n => face.raw(n).data;
  face.compress = { w: get('compress.w'), b: get('compress.b') };
}

let h2f;
function halfToFloat(h) {
  if (!h2f) {
    h2f = new Float32Array(65536);
    for (let i = 0; i < 65536; i++) {
      const s = i & 0x8000 ? -1 : 1,
        e = (i >> 10) & 31,
        m = i & 1023;
      h2f[i] = e === 0 ? s * m * 2 ** -24 : e === 31 ? (m ? NaN : s * Infinity) : s * (1 + m / 1024) * 2 ** (e - 15);
    }
  }
  const o = new Float32Array(h.length);
  for (let i = 0; i < h.length; i++) o[i] = h2f[h[i]];
  return o;
}
const fb = new Float32Array(1),
  ib = new Uint32Array(fb.buffer);
function floatToHalf(f) {
  if (typeof Float16Array !== 'undefined') return new Uint16Array(new Float16Array(f).buffer);
  const o = new Uint16Array(f.length);
  for (let i = 0; i < f.length; i++) {
    fb[0] = f[i];
    const x = ib[0],
      s = (x >>> 16) & 0x8000;
    let e = ((x >>> 23) & 255) - 112,
      m = x & 0x7fffff;
    if (e >= 31) o[i] = s | 0x7c00;
    else if (e <= 0) {
      if (e < -10) o[i] = s;
      else {
        m |= 0x800000;
        const sh = 14 - e;
        o[i] = s | ((m + (1 << (sh - 1))) >> sh);
      }
    } else o[i] = s | (((e << 10) | (m >> 13)) + ((m >> 12) & 1));
  }
  return o;
}

async function openDevice() {
  const adapter = await navigator.gpu?.requestAdapter({ powerPreference: 'high-performance' });
  if (!adapter) return null;
  const want = ['shader-f16', 'timestamp-query'].filter(f => adapter.features.has(f)),
    L = adapter.limits;
  return adapter.requestDevice({
    requiredFeatures: want,
    requiredLimits: { maxStorageBufferBindingSize: L.maxStorageBufferBindingSize, maxBufferSize: L.maxBufferSize },
  });
}

/** Enlarges what the drawing network made: Real-ESRGAN's small network realesr-general-x4v3 (BSD-3-Clause, Xintao Wang), unchanged, on a window of
 *  W x H pixels of the 512 x 512 picture. It draws 4 x 4 pixels for each one; averaged to 2 x 2, for a picture of 1024 x 1024. */
class Enlarger extends Net {
  build() {
    // W * H / 16 has to be a multiple of 1024: the convolutions go in strips of that size
    const { from, to, W, H } = this,
      n = W * H,
      whole = W === 512 && H === 512;
    this.at = this.dev.createBuffer({ size: 16, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
    const x0 = this.buffer(n);
    let a = this.buffer(16 * n),
      b = this.buffer(16 * n);
    const im = this.buffer(12 * n);
    this.op(
      'take',
      `
@group(0) @binding(0) var x: texture_2d<f32>;
@group(0) @binding(1) var<storage, read_write> o: array<V>;
@group(0) @binding(2) var<storage, read> corner: array<u32>;
@compute @workgroup_size(8, 8, 1) fn main(@builtin(global_invocation_id) id: vec3u) {
  o[id.y * ${W}u + id.x] = V(vec4f(textureLoad(x, id.xy + vec2u(corner[0], corner[1]), 0).rgb, 0.0));
}`,
      [from, x0, this.at],
      [W / 8, H / 8, 1],
    );
    const last = this.meta.enlarge;
    this.conv3(x0, a, 1, H, W, 'c0', { act: 'prelu' });
    for (let i = 1; i < last; i++) {
      this.conv3(a, b, 1, H, W, `c${i}`, { act: 'prelu' });
      [a, b] = [b, a];
    }
    this.conv3(a, im, 1, H, W, `c${last}`);
    this.op(
      'put',
      `
@group(0) @binding(0) var x: texture_2d<f32>;
@group(0) @binding(1) var<storage, read> d: array<V>;
@group(0) @binding(2) var o: texture_storage_2d<rgba8unorm, write>;
@group(0) @binding(3) var<storage, read> corner: array<u32>;
@group(0) @binding(4) var soft_: sampler;
@compute @workgroup_size(8, 8, 1) fn main(@builtin(global_invocation_id) id: vec3u) {
  let at = id.y * ${W}u + id.x; let p = id.xy + vec2u(corner[0], corner[1]); let q = textureLoad(x, p, 0).rgb;
  ${whole ? 'let w = 1.0;' : `let e = (abs(vec2f(id.xy) + 0.5 - vec2f(${W / 2}.0, ${H / 2}.0)) - vec2f(${W / 2 - 30}.0, ${H / 2 - 30}.0)) / 28.0; let w = (1.0 - smoothstep(0.0, 1.0, length(max(e, vec2f(0))))) * f32(corner[2]) / 1000.0;`}
  for (var v = 0u; v < 2u; v++) { for (var u = 0u; u < 2u; u++) {
    var s = vec3f(0); let j = u * 2u;
    for (var i = v * 2u; i < v * 2u + 2u; i++) { for (var c = 0u; c < 3u; c++) { let g = vec4f(d[(c * 4u + i) * ${n}u + at]); s[c] += g[j] + g[j + 1u]; } }
    let px = p * 2u + vec2u(u, v); let new_ = q + s * 0.25;
    textureStore(o, px, vec4f(${whole ? 'new_' : 'mix(textureSampleLevel(x, soft_, (vec2f(px) + 0.5) / 1024.0, 0.0).rgb, new_, w)'}, 1.0));
  } }
}`,
      whole ? [from, im, to, this.at] : [from, im, to, this.at, this.dev.createSampler({ magFilter: 'linear', minFilter: 'linear' })],
      [W / 8, H / 8, 1],
    );
    const real = new Map();
    for (const s of Object.values(this.scratch)) real.set(s, this.buffer(s.size));
    for (const o of this.ops) o.bufs = o.bufs.map(q => real.get(q) || q);
  }
  run(e) {
    const p = e.beginComputePass();
    for (const o of this.ops) {
      p.setPipeline(o.pipe);
      p.setBindGroup(0, o.bind);
      p.dispatchWorkgroups(...o.groups);
    }
    p.end();
  }
}

export class Drawer {
  /** Gives undefined where the graphics chip cannot do it. */
  static async make(
    meta,
    bin,
    lean = false,
    build = async d => {
      d.net = await Net.create(d.dev, meta, bin, lean);
    },
  ) {
    const dev = await openDevice();
    if (!dev || !dev.features.has('shader-f16')) return undefined;
    const d = new Drawer(),
      bad = [];
    dev.addEventListener('uncapturederror', e => bad.push(e.error.message));
    d.dev = dev;
    d.lost = dev.lost;
    dev.pushErrorScope('out-of-memory');
    await build(d);
    await dev.queue.onSubmittedWorkDone();
    const full = await dev.popErrorScope();
    if (full || bad.length) {
      dev.destroy();
      throw new Error(full?.message ?? bad[0]);
    }
    d.spare = [0, 1, 2].map(() => dev.createBuffer({ size: 4 * 1024 ** 2, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ }));
    return d;
  }
  /** From now on the picture is enlarged to 1024 x 1024: all of it, or (parts) only mouth and eyes, and the rest just stretched. */
  async enlarge(meta, bin, parts) {
    const dev = this.dev,
      from = this.both ?? this.net.out,
      to = dev.createTexture({
        size: [1024, 1024],
        format: 'rgba8unorm',
        usage: GPUTextureUsage.STORAGE_BINDING | GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_SRC,
      });
    this.crisp = await Enlarger.create(dev, meta, bin, false, parts ? { from, to, W: 256, H: 128 } : { from, to, W: 512, H: 512 });
    this.crisp.parts = parts;
    this.crisp.where = [0, 1].map(() => dev.createBuffer({ size: 16, usage: GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST }));
    this.last = to;
    const code = `
@group(0) @binding(0) var x: texture_2d<f32>;
@group(0) @binding(1) var s: sampler;
@group(0) @binding(2) var o: texture_storage_2d<rgba8unorm, write>;
@compute @workgroup_size(8, 8, 1) fn main(@builtin(global_invocation_id) id: vec3u) { textureStore(o, id.xy, vec4f(textureSampleLevel(x, s, (vec2f(id.xy) + 0.5) / 1024.0, 0.0).rgb, 1.0)); }`;
    this.grow = dev.createComputePipeline({ layout: 'auto', compute: { module: dev.createShaderModule({ code }), entryPoint: 'main' } });
    this.growBind = dev.createBindGroup({
      layout: this.grow.getBindGroupLayout(0),
      entries: [from.createView(), dev.createSampler({ magFilter: 'linear', minFilter: 'linear' }), to.createView()].map(
        (resource, binding) => ({ binding, resource }),
      ),
    });
  }
  sharpen(e, kp_d) {
    const c = this.crisp,
      dev = this.dev;
    if (!c) return;
    if (!c.parts) return c.run(e);
    const p = e.beginComputePass();
    p.setPipeline(this.grow);
    p.setBindGroup(0, this.growBind);
    p.dispatchWorkgroups(128, 128);
    p.end();
    for (const [n, points] of [
      [11, 13, 15, 16],
      [19, 20],
    ].entries()) {
      const at = (k, size) =>
        Math.max(
          0,
          Math.min(512 - size, Math.round((points.reduce((a, i) => a + kp_d[3 * i + k], 0) / points.length + 1) * 256 - size / 2)),
        );
      dev.queue.writeBuffer(c.where[n], 0, new Uint32Array([at(0, c.W), at(1, c.H), 1000, 0]));
      e.copyBufferToBuffer(c.where[n], 0, c.at, 0, 16);
      c.run(e);
    }
  }
  /** The finished picture and its side. */
  get out() {
    return this.last ?? this.both ?? this.net.out;
  }
  get side() {
    return this.last ? 1024 : this.net.size;
  }
  /** The averages inside the drawing network for the last picture, for `close`. */
  async norms() {
    const all = this.net.norms,
      size = all.reduce((a, b) => a + b.size, 0),
      to = this.dev.createBuffer({ size, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ }),
      e = this.dev.createCommandEncoder();
    let at = 0;
    for (const b of all) {
      e.copyBufferToBuffer(b, 0, to, at, b.size);
      at += b.size;
    }
    this.dev.queue.submit([e.finish()]);
    await to.mapAsync(GPUMapMode.READ);
    const raw = to.getMappedRange().slice(0);
    to.destroy();
    at = 0;
    return all.map(b => {
      const a = new Float32Array(raw, at, b.size / 4);
      at += b.size;
      return a;
    });
  }
  /** The makers' two networks together: the big one works out the movement and draws a square around the mouth (N of the picture's 64 cells wide) and one around the eyes while they blink, the light one the rest. `norms` as from above. */
  static async pair(meta, bin, big, bigBin, norms, N = 32, lean = false) {
    if (N % 8 || N > 32) throw new Error('size'); // the programs work in blocks of 8 cells
    return Drawer.make(meta, bin, lean, async d => {
      const n = (d.near = await Net.create(d.dev, big, bigBin, lean, { N, norms }));
      d.net = await Net.create(d.dev, meta, bin, lean, { N: 64, of: n });
      d.join(N);
    });
  }
  join(N) {
    const dev = this.dev,
      n = this.near;
    this.both = dev.createTexture({
      size: [512, 512],
      format: 'rgba8unorm',
      usage: GPUTextureUsage.STORAGE_BINDING | GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_SRC,
    });
    const code = `
@group(0) @binding(0) var a: texture_2d<f32>;
@group(0) @binding(1) var b: texture_2d<f32>;
@group(0) @binding(2) var o: texture_storage_2d<rgba8unorm, write>;
@group(0) @binding(3) var<storage, read> corner: array<u32>;
@compute @workgroup_size(8, 8, 1) fn main(@builtin(global_invocation_id) id: vec3u) {
  let far = textureLoad(a, id.xy, 0); let q = vec2i(id.xy) - vec2i(i32(corner[0]), i32(corner[1])) * 8;
  let d = (abs(vec2f(q) + 0.5 - ${N * 4}.0) - ${N * 4 - 72}.0) / 56.0; let w = (1.0 - smoothstep(0.0, 1.0, length(max(d, vec2f(0))))) * f32(corner[2]) / 1000.0;
  if (w <= 0.0) { textureStore(o, id.xy, far); return; }
  textureStore(o, id.xy, mix(far, textureLoad(b, q, 0), w));
}`;
    this.merge = dev.createComputePipeline({ layout: 'auto', compute: { module: dev.createShaderModule({ code }), entryPoint: 'main' } });
    this.under = dev.createTexture({
      size: [512, 512],
      format: 'rgba8unorm',
      usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST,
    });
    this.mergeBind = [this.net.out, this.under].map(a =>
      dev.createBindGroup({
        layout: this.merge.getBindGroupLayout(0),
        entries: [a.createView(), n.out.createView(), this.both.createView(), { buffer: n.at }].map((resource, binding) => ({
          binding,
          resource,
        })),
      }),
    );
    this.eyes = dev.createBuffer({ size: 16, usage: GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST });
    this.open = 0;
  }
  draw(e, kp_s, kp_d) {
    this.paint(e, kp_s, kp_d);
    this.sharpen(e, kp_d);
  }
  paint(e, kp_s, kp_d) {
    if (!this.near) return this.net.encode(e, kp_s, kp_d);
    const N = this.near.near.N,
      dev = this.dev,
      y = i => kp_d[3 * i + 1];
    const corner = (points, w) =>
      new Uint32Array([
        ...[0, 1].map(k =>
          Math.max(0, Math.min(64 - N, Math.round((points.reduce((a, i) => a + kp_d[3 * i + k], 0) / points.length + 1) * 32 - N / 2))),
        ),
        Math.round(1000 * w),
        0,
      ]);
    const paste = n => {
      const p = e.beginComputePass();
      p.setPipeline(this.merge);
      p.setBindGroup(0, this.mergeBind[n]);
      p.dispatchWorkgroups(64, 64);
      p.end();
    };
    // Lids: the light network smears a blink. How far shut, against the widest seen; a square around the eyes fades in with it.
    const gap = y(13) - y(11) + y(16) - y(15),
      shut = 1 - gap / (this.open = Math.max(this.open, gap)),
      t = Math.max(0, Math.min(1, (shut - 0.05) / 0.12)),
      blink = t * t * (3 - 2 * t);
    dev.queue.writeBuffer(this.near.at, 0, corner([19, 20], 1));
    this.near.encode(e, kp_s, kp_d);
    this.net.encode(e, kp_s, kp_d);
    paste(0);
    if (blink < 0.01) return;
    dev.queue.writeBuffer(this.eyes, 0, corner([11, 13, 15, 16], blink));
    e.copyBufferToBuffer(this.eyes, 0, this.near.at, 0, 16);
    this.near.encode(e, kp_s, kp_d, true);
    e.copyTextureToTexture({ texture: this.both }, { texture: this.under }, [512, 512]);
    paste(1);
  }
  /** f_s: what the look network says about the photo, [32, 16, 64, 64]. */
  photo(f_s) {
    (this.near ?? this.net).setPortrait(f_s);
  }
  /** One picture, 512 x 512 RGBA (1024 x 1024 from a network that has learnt the person). */
  async shoot(kp_s, kp_d) {
    const b = this.spare.pop(),
      e = this.dev.createCommandEncoder();
    this.draw(e, kp_s, kp_d);
    e.copyTextureToBuffer({ texture: this.out }, { buffer: b, bytesPerRow: 4 * this.side }, [this.side, this.side]);
    this.dev.queue.submit([e.finish()]);
    await b.mapAsync(GPUMapMode.READ);
    const px = new Uint8Array(b.getMappedRange(0, 4 * this.side ** 2)).slice();
    b.unmap();
    this.spare.push(b);
    return px;
  }
  /** Prepares a canvas that shows the whole photo with the drawn face in its place: the makers' paste-back, on the graphics chip. */
  stage(canvas, { rgb, w: W, h: H }, { roi: [x0, x1, y0, y1], mask, map1, map2 }) {
    const dev = this.dev,
      RW = x1 - x0,
      format = navigator.gpu.getPreferredCanvasFormat();
    canvas.width = W;
    canvas.height = H;
    this.ctx = canvas.getContext('webgpu');
    this.ctx.configure({ device: dev, format, alphaMode: 'opaque' });
    const base = dev.createTexture({
        size: [W, H],
        format: 'rgba8unorm',
        usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST,
      }),
      px = new Uint8Array(W * H * 4);
    for (let i = 0, j = 0; j < px.length; i += 3, j += 4) {
      px[j] = rgb[i];
      px[j + 1] = rgb[i + 1];
      px[j + 2] = rgb[i + 2];
      px[j + 3] = 255;
    }
    dev.queue.writeTexture({ texture: base }, px, { bytesPerRow: W * 4 }, [W, H]);
    const m = new Float32Array(mask.length * 4);
    for (let k = 0; k < mask.length; k++) {
      m[k * 4] = map1[2 * k] + (map2[k] & 31) / 32;
      m[k * 4 + 1] = map1[2 * k + 1] + (map2[k] >> 5) / 32;
      m[k * 4 + 2] = mask[k];
    }
    const maps = dev.createBuffer({ size: m.byteLength, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
    dev.queue.writeBuffer(maps, 0, m);
    const module = dev.createShaderModule({
      code: `
@group(0) @binding(0) var base: texture_2d<f32>;
@group(0) @binding(1) var face: texture_2d<f32>;
@group(0) @binding(2) var<storage, read> maps: array<vec4f>;
@vertex fn v(@builtin(vertex_index) i: u32) -> @builtin(position) vec4f { return vec4f(f32(i & 1u) * 4.0 - 1.0, f32(i >> 1u) * 4.0 - 1.0, 0, 1); }
fn px(p: vec2i) -> vec3f { if (any(p < vec2i(0)) || any(p > vec2i(${this.side - 1}))) { return vec3f(0); } return textureLoad(face, p, 0).rgb; }
@fragment fn f(@builtin(position) at: vec4f) -> @location(0) vec4f {
  let p = vec2i(at.xy); let b = textureLoad(base, p, 0).rgb;
  if (p.x < ${x0} || p.x >= ${x1} || p.y < ${y0} || p.y >= ${y1}) { return vec4f(b, 1); }
  let m = maps[(p.y - ${y0}) * ${RW} + p.x - ${x0}]; let xy = (m.xy + 0.5) * ${this.side / 512}.0 - 0.5; let q = vec2i(floor(xy)); let w = fract(xy);
  return vec4f(mix(b, mix(mix(px(q), px(q + vec2i(1, 0)), w.x), mix(px(q + vec2i(0, 1)), px(q + vec2i(1, 1)), w.x), w.y), m.z), 1);
}`,
    });
    this.pipe = dev.createRenderPipeline({
      layout: 'auto',
      vertex: { module, entryPoint: 'v' },
      fragment: { module, entryPoint: 'f', targets: [{ format }] },
    });
    this.bind = dev.createBindGroup({
      layout: this.pipe.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: base.createView() },
        { binding: 1, resource: this.out.createView() },
        { binding: 2, resource: { buffer: maps } },
      ],
    });
  }
  /** Draws one picture onto that canvas; done when the graphics chip is done. */
  async show(kp_s, kp_d) {
    const e = this.dev.createCommandEncoder();
    this.draw(e, kp_s, kp_d);
    const p = e.beginRenderPass({
      colorAttachments: [{ view: this.ctx.getCurrentTexture().createView(), loadOp: 'clear', storeOp: 'store' }],
    });
    p.setPipeline(this.pipe);
    p.setBindGroup(0, this.bind);
    p.draw(3);
    p.end();
    this.dev.queue.submit([e.finish()]);
    await this.dev.queue.onSubmittedWorkDone();
  }
  /** What it takes on the graphics chip, in megabytes. */
  get size() {
    return Math.round((this.net.bytesUsed + (this.near?.bytesUsed ?? 0) + (this.crisp?.bytesUsed ?? 0)) / 1e6);
  }
  end() {
    this.dev.destroy();
  }
}

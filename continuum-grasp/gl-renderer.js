/**
 * ContinuumGrasp — Zero-Dependency Native WebGL Smooth Renderer.
 *
 * Stacked underneath transparent #viewportCanvas with sub-pixel exact
 * perspective projection matching demo.js `makeCamera(w, h)`:
 *   cx = dot(rel, right) * (2 * f / w)
 *   cy = dot(rel, up)    * (2 * f / h)
 *   cw = dot(rel, fwd)
 *
 * Materials:
 *  - `skin`      : Warm anatomical SSS skin shader (wrap diffuse + red-orange
 *                  subsurface terminator glow + dual-lobe Fresnel specular +
 *                  procedural 3D micro-grain normal detail + baked crevice AO +
 *                  subtle contact-proximity darkening)
 *  - `fem`       : Smooth vertex-normal scientific rainbow FEM shader with
 *                  anti-aliased screen-space Tris / Quads wireframe
 *  - `porcelain` : Smooth frosted studio ceramic shader for optional bodies & fixtures
 */

const VS_COMMON = `
attribute vec3 aPos;
attribute vec3 aNorm;
attribute vec3 aColor;
attribute float aAo;
attribute vec3 aBary;

uniform vec3 uCamEye;
uniform vec3 uCamRight;
uniform vec3 uCamUp;
uniform vec3 uCamFwd;
uniform vec2 uProjScale;
uniform vec2 uDepthAB;

varying vec3 vWorldPos;
varying vec3 vNorm;
varying vec3 vColor;
varying float vAo;
varying vec3 vBary;

void main() {
  vWorldPos = aPos;
  vNorm = aNorm;
  vColor = aColor;
  vAo = aAo;
  vBary = aBary;
  vec3 rel = aPos - uCamEye;
  float cw = dot(rel, uCamFwd);
  float cx = dot(rel, uCamRight) * uProjScale.x;
  float cy = dot(rel, uCamUp) * uProjScale.y;
  float cz = uDepthAB.x * cw + uDepthAB.y;
  gl_Position = vec4(cx, cy, cz, cw);
}
`

const FS_SKIN = `
precision highp float;

uniform vec3 uCamEye;
uniform vec3 uKeyDir;
uniform vec3 uFillDir;
uniform vec3 uBackDir;
uniform vec3 uContactPt;
uniform float uContactRadius;
uniform float uHasContact;

varying vec3 vWorldPos;
varying vec3 vNorm;
varying vec3 vColor;
varying float vAo;
varying vec3 vBary;

void main() {
  vec3 N = normalize(vNorm);
  vec3 V = normalize(uCamEye - vWorldPos);
  if (dot(N, V) < 0.0) N = -N;

  float ao = clamp(vAo, 0.42, 1.0);
  // Subtle clean contact-proximity darkening right where palm/fingertips meet the FEM mound
  float contactDark = 1.0;
  if (uHasContact > 0.5) {
    float dc = length(vWorldPos - uContactPt) / max(uContactRadius, 0.015);
    float prox = exp(-2.0 * dc * dc);
    contactDark = 1.0 - 0.14 * prox * (1.0 - 0.30 * max(dot(N, uKeyDir), 0.0));
  }
  float occ = ao * contactDark;

  // Classic crisp anime cel-shading (NPR toon ramp, silky clean with zero bump noise!)
  float ndotl = dot(N, uKeyDir);
  float celLit = smoothstep(0.02, 0.16, ndotl);

  // Luminous cream-peach lit skin tinted softly by per-vertex anime blush
  vec3 litCol = vColor;
  // Clean warm rose-apricot cel shadow + gentle mauve-terracotta depth only in true crevice/contact AO
  vec3 celShadowCol = vColor * vec3(0.868, 0.703, 0.684);
  vec3 deepCreviceCol = vColor * vec3(0.755, 0.535, 0.535);
  vec3 shadowTone = mix(deepCreviceCol, celShadowCol, smoothstep(0.50, 0.88, occ));

  // Soft secondary fill lift so shadow side stays airy and luminous, never muddy
  float fillLift = clamp(dot(N, uFillDir) * 0.5 + 0.5, 0.0, 1.0);
  shadowTone += vec3(0.045, 0.038, 0.046) * fillLift;

  vec3 baseCol = mix(shadowTone, litCol, celLit);
  // Gentle crevice tint even on lit side (keeps inter-digital webs cleanly defined)
  baseCol = mix(baseCol * vec3(0.91, 0.82, 0.81), baseCol, smoothstep(0.48, 0.86, occ));

  // Signature anime warm coral SSS terminator band right along the cel shadow edge!
  float sssBand = exp(-pow((ndotl - 0.07) / 0.14, 2.0));
  vec3 sssGlow = sssBand * vec3(0.19, 0.055, 0.038) * (0.65 + 0.35 * occ);

  // Crisp stylized anime rim light + subtle soft highlight (no greasy silicone glare!)
  float ndotv = clamp(dot(N, V), 0.0, 1.0);
  float rimStep = smoothstep(0.56, 0.78, 1.0 - ndotv) * smoothstep(-0.15, 0.35, ndotl);
  vec3 animeRim = rimStep * vec3(0.24, 0.19, 0.17) * (0.65 + 0.35 * occ);

  vec3 H = normalize(uKeyDir + V);
  float ndoth = max(dot(N, H), 0.0);
  vec3 softSpec = vec3(1.0, 0.96, 0.93) * pow(ndoth, 32.0) * 0.07 * celLit * occ;

  vec3 col = baseCol + sssGlow + animeRim + softSpec;
  gl_FragColor = vec4(clamp(col, 0.0, 1.0), 1.0);
}
`

function buildOutlineVS(isWebGL2) {
  const header = isWebGL2 ? '#version 300 es\n' : ''
  const attrKw = isWebGL2 ? 'in' : 'attribute'
  return `${header}
${attrKw} vec3 aPos;
${attrKw} vec3 aNorm;
${attrKw} float aAo;

uniform vec3 uCamEye;
uniform vec3 uCamRight;
uniform vec3 uCamUp;
uniform vec3 uCamFwd;
uniform vec2 uProjScale;
uniform vec2 uDepthAB;
uniform float uOutlineWidth;

void main() {
  float aoScale = smoothstep(0.76, 0.96, aAo);
  vec3 extruded = aPos + normalize(aNorm) * (uOutlineWidth * aoScale) + uCamFwd * 0.0008;
  vec3 rel = extruded - uCamEye;
  float cw = dot(rel, uCamFwd);
  float cx = dot(rel, uCamRight) * uProjScale.x;
  float cy = dot(rel, uCamUp) * uProjScale.y;
  float cz = uDepthAB.x * cw + uDepthAB.y;
  gl_Position = vec4(cx, cy, cz, cw);
}
`
}

function buildOutlineFS(isWebGL2) {
  const body = `
precision highp float;
uniform vec3 uOutlineColor;
void main() {
  gl_FragColor = vec4(uOutlineColor, 1.0);
}
`
  return adaptFSForGL2(body, isWebGL2)
}

function buildVS(isWebGL2) {
  if (isWebGL2) {
    return `#version 300 es
in vec3 aPos;
in vec3 aNorm;
in vec3 aColor;
in float aAo;
in vec3 aBary;

uniform vec3 uCamEye;
uniform vec3 uCamRight;
uniform vec3 uCamUp;
uniform vec3 uCamFwd;
uniform vec2 uProjScale;
uniform vec2 uDepthAB;

out vec3 vWorldPos;
out vec3 vNorm;
out vec3 vColor;
out float vAo;
out vec3 vBary;

void main() {
  vWorldPos = aPos;
  vNorm = aNorm;
  vColor = aColor;
  vAo = aAo;
  vBary = aBary;
  vec3 rel = aPos - uCamEye;
  float cw = dot(rel, uCamFwd);
  float cx = dot(rel, uCamRight) * uProjScale.x;
  float cy = dot(rel, uCamUp) * uProjScale.y;
  float cz = uDepthAB.x * cw + uDepthAB.y;
  gl_Position = vec4(cx, cy, cz, cw);
}
`
  }
  return VS_COMMON
}

function adaptFSForGL2(src, isWebGL2) {
  if (!isWebGL2) return src
  return '#version 300 es\n' + src
    .replace(/\bvarying\b/g, 'in')
    .replace(/precision highp float;/, 'precision highp float;\nout vec4 outColor;')
    .replace(/\bgl_FragColor\b/g, 'outColor')
}

function buildFemFS(hasDeriv, isWebGL2) {
  const ext = (!isWebGL2 && hasDeriv) ? '#extension GL_OES_standard_derivatives : enable\n' : ''
  const wireFn = hasDeriv ? `
  vec3 fw = fwidth(vBary);
  float dEdge = uShowDiag > 0.5
    ? min(min(vBary.x / max(fw.x, 1e-5), vBary.y / max(fw.y, 1e-5)), vBary.z / max(fw.z, 1e-5))
    : min(vBary.x / max(fw.x, 1e-5), vBary.z / max(fw.z, 1e-5));
  float wireLine = 1.0 - smoothstep(0.55, 1.35, dEdge);
` : `
  float edgeDist = uShowDiag > 0.5 ? min(min(vBary.x, vBary.y), vBary.z) : min(vBary.x, vBary.z);
  float wireLine = 1.0 - smoothstep(0.025, 0.065, edgeDist);
`
  const body = `${ext}
precision highp float;

uniform vec3 uCamEye;
uniform vec3 uKeyDir;
uniform vec3 uFillDir;
uniform float uShowDiag;
uniform float uWireAlpha;

varying vec3 vWorldPos;
varying vec3 vNorm;
varying vec3 vColor;
varying float vAo;
varying vec3 vBary;

void main() {
  vec3 N = normalize(vNorm);
  vec3 V = normalize(uCamEye - vWorldPos);
  if (dot(N, V) < 0.0) N = -N;

  float wrapKey = clamp((dot(N, uKeyDir) + 0.35) / 1.35, 0.0, 1.0);
  float wrapFill = clamp((dot(N, uFillDir) + 0.25) / 1.25, 0.0, 1.0);
  float diff = 0.36 + 0.60 * wrapKey + 0.22 * wrapFill;

  vec3 H = normalize(uKeyDir + V);
  float spec = 0.36 * pow(max(dot(N, H), 0.0), 26.0);
  float ndotv = clamp(dot(N, V), 0.0, 1.0);
  float rim = 0.32 * pow(1.0 - ndotv, 2.4);

  vec3 col = vColor * diff + vec3(0.96, 0.98, 1.0) * spec + vec3(0.42, 0.76, 1.0) * rim;
  ${wireFn}
  float wAlpha = uWireAlpha * (0.55 + 0.45 * vAo);
  col = mix(col, vec3(1.0), wireLine * wAlpha);
  gl_FragColor = vec4(clamp(col, 0.0, 1.0), 0.95);
}
`
  return adaptFSForGL2(body, isWebGL2)
}

const FS_PORCELAIN = `
precision highp float;

uniform vec3 uCamEye;
uniform vec3 uKeyDir;
uniform vec3 uFillDir;
uniform float uAlpha;

varying vec3 vWorldPos;
varying vec3 vNorm;
varying vec3 vColor;
varying float vAo;
varying vec3 vBary;

void main() {
  vec3 N = normalize(vNorm);
  vec3 V = normalize(uCamEye - vWorldPos);
  if (dot(N, V) < 0.0) N = -N;

  float wrapKey = clamp((dot(N, uKeyDir) + 0.35) / 1.35, 0.0, 1.0);
  float wrapFill = clamp((dot(N, uFillDir) + 0.25) / 1.25, 0.0, 1.0);
  float diff = (0.34 + 0.60 * wrapKey + 0.22 * wrapFill) * clamp(vAo, 0.55, 1.0);

  vec3 H = normalize(uKeyDir + V);
  float spec = 0.30 * pow(max(dot(N, H), 0.0), 22.0);
  float ndotv = clamp(dot(N, V), 0.0, 1.0);
  float rim = 0.34 * pow(1.0 - ndotv, 2.3);

  vec3 col = vColor * diff + vec3(0.95, 0.97, 1.0) * spec + vec3(0.48, 0.78, 1.0) * rim;
  gl_FragColor = vec4(clamp(col, 0.0, 1.0), uAlpha);
}
`

function compileShader(gl, type, src) {
  const sh = gl.createShader(type)
  gl.shaderSource(sh, src)
  gl.compileShader(sh)
  if (!gl.getShaderParameter(sh, gl.COMPILE_STATUS)) {
    const log = gl.getShaderInfoLog(sh)
    gl.deleteShader(sh)
    throw new Error(`WebGL shader error: ${log}`)
  }
  return sh
}

function linkProgram(gl, vsSrc, fsSrc) {
  const vs = compileShader(gl, gl.VERTEX_SHADER, vsSrc)
  const fs = compileShader(gl, gl.FRAGMENT_SHADER, fsSrc)
  const prog = gl.createProgram()
  gl.attachShader(prog, vs)
  gl.attachShader(prog, fs)
  gl.linkProgram(prog)
  gl.deleteShader(vs)
  gl.deleteShader(fs)
  if (!gl.getProgramParameter(prog, gl.LINK_STATUS)) {
    const log = gl.getProgramInfoLog(prog)
    gl.deleteProgram(prog)
    throw new Error(`WebGL link error: ${log}`)
  }
  return {
    prog,
    attrs: {
      aPos: gl.getAttribLocation(prog, 'aPos'),
      aNorm: gl.getAttribLocation(prog, 'aNorm'),
      aColor: gl.getAttribLocation(prog, 'aColor'),
      aAo: gl.getAttribLocation(prog, 'aAo'),
      aBary: gl.getAttribLocation(prog, 'aBary')
    },
    uniforms: {}
  }
}

export function createGLRenderer(glCanvas) {
  if (!glCanvas) return null
  const opts = { alpha: true, antialias: true, depth: true, premultipliedAlpha: false, preserveDrawingBuffer: true }
  let isWebGL2 = false
  let gl = null
  try {
    gl = glCanvas.getContext('webgl2', opts)
    if (gl) isWebGL2 = true
    else gl = glCanvas.getContext('webgl', opts) || glCanvas.getContext('experimental-webgl', opts)
  } catch {
    return null
  }
  if (!gl) return null

  const hasDeriv = isWebGL2 || Boolean(gl.getExtension('OES_standard_derivatives'))
  const hasUint32 = isWebGL2 || Boolean(gl.getExtension('OES_element_index_uint'))

  let progs
  try {
    const vsSrc = buildVS(isWebGL2)
    progs = {
      skin: linkProgram(gl, vsSrc, adaptFSForGL2(FS_SKIN, isWebGL2)),
      outline: linkProgram(gl, buildOutlineVS(isWebGL2), buildOutlineFS(isWebGL2)),
      fem: linkProgram(gl, vsSrc, buildFemFS(hasDeriv, isWebGL2)),
      porcelain: linkProgram(gl, vsSrc, adaptFSForGL2(FS_PORCELAIN, isWebGL2))
    }
  } catch (err) {
    console.warn('ContinuumGrasp WebGL init fallback to Canvas2D:', err)
    return null
  }

  const getUniform = (p, name) => {
    if (!(name in p.uniforms)) p.uniforms[name] = gl.getUniformLocation(p.prog, name)
    return p.uniforms[name]
  }

  // Reusable dynamic streaming VBOs (zero per-frame GL buffer leaks!)
  const vboPos = gl.createBuffer()
  const vboNorm = gl.createBuffer()
  const vboColor = gl.createBuffer()
  const vboAo = gl.createBuffer()
  const vboBary = gl.createBuffer()
  const ibo = gl.createBuffer()

  const KEY_DIR = [0.45, 0.68, -0.58]
  const FILL_DIR = [-0.62, 0.26, -0.74]
  const BACK_DIR = [0.18, -0.35, 0.92]
  const norm3 = v => { const l = Math.hypot(v[0], v[1], v[2]) || 1; return [v[0] / l, v[1] / l, v[2] / l] }
  const kDir = norm3(KEY_DIR), fDir = norm3(FILL_DIR), bDir = norm3(BACK_DIR)

  const NEAR = 0.04, FAR = 12.0
  const DEPTH_A = (FAR + NEAR) / (FAR - NEAR)
  const DEPTH_B = (-2.0 * FAR * NEAR) / (FAR - NEAR)

  let camState = null
  let totalTrisThisFrame = 0

  function bindCameraUniforms(p) {
    gl.uniform3f(getUniform(p, 'uCamEye'), camState.eye.x, camState.eye.y, camState.eye.z)
    gl.uniform3f(getUniform(p, 'uCamRight'), camState.right.x, camState.right.y, camState.right.z)
    gl.uniform3f(getUniform(p, 'uCamUp'), camState.up.x, camState.up.y, camState.up.z)
    gl.uniform3f(getUniform(p, 'uCamFwd'), camState.fwd.x, camState.fwd.y, camState.fwd.z)
    gl.uniform2f(getUniform(p, 'uProjScale'), camState.sx, camState.sy)
    gl.uniform2f(getUniform(p, 'uDepthAB'), DEPTH_A, DEPTH_B)
    gl.uniform3f(getUniform(p, 'uKeyDir'), kDir[0], kDir[1], kDir[2])
    gl.uniform3f(getUniform(p, 'uFillDir'), fDir[0], fDir[1], fDir[2])
  }

  function bindAttr(loc, buf, data, size) {
    if (loc < 0) return
    if (data) {
      gl.bindBuffer(gl.ARRAY_BUFFER, buf)
      gl.bufferData(gl.ARRAY_BUFFER, data, gl.DYNAMIC_DRAW)
      gl.enableVertexAttribArray(loc)
      gl.vertexAttribPointer(loc, size, gl.FLOAT, false, 0, 0)
    } else {
      gl.disableVertexAttribArray(loc)
      if (size === 1) gl.vertexAttrib1f(loc, 1.0)
      else if (size === 3) gl.vertexAttrib3f(loc, 1.0, 1.0, 1.0)
    }
  }

  return {
    gl,
    isWebGL2,
    hasUint32,

    beginFrame(cssW, cssH, dpr, cam) {
      const pw = Math.max(320, Math.round(cssW * dpr))
      const ph = Math.max(300, Math.round(cssH * dpr))
      if (glCanvas.width !== pw || glCanvas.height !== ph) {
        glCanvas.width = pw
        glCanvas.height = ph
      }
      gl.viewport(0, 0, pw, ph)
      gl.clearColor(0, 0, 0, 0)
      gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT)
      gl.enable(gl.DEPTH_TEST)
      gl.depthFunc(gl.LEQUAL)
      gl.depthMask(true)
      gl.disable(gl.CULL_FACE)
      gl.enable(gl.BLEND)
      gl.blendFuncSeparate(gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA, gl.ONE, gl.ONE_MINUS_SRC_ALPHA)

      const f = Math.min(cssW, cssH) * 1.18
      camState = {
        eye: cam.eye,
        right: cam.right,
        up: cam.up,
        fwd: cam.fwd,
        sx: (2.0 * f) / cssW,
        sy: (2.0 * f) / cssH
      }
      totalTrisThisFrame = 0
    },

    drawSkinMesh(mesh, contactOpts = null) {
      if (!mesh || !mesh.positions || !mesh.indices || mesh.indices.length === 0) return
      const p = progs.skin
      gl.useProgram(p.prog)
      bindCameraUniforms(p)
      gl.uniform3f(getUniform(p, 'uBackDir'), bDir[0], bDir[1], bDir[2])
      if (contactOpts && contactOpts.point) {
        gl.uniform3f(getUniform(p, 'uContactPt'), contactOpts.point.x, contactOpts.point.y, contactOpts.point.z)
        gl.uniform1f(getUniform(p, 'uContactRadius'), contactOpts.radius ?? 0.048)
        gl.uniform1f(getUniform(p, 'uHasContact'), 1.0)
      } else {
        gl.uniform3f(getUniform(p, 'uContactPt'), 0, 0, 0)
        gl.uniform1f(getUniform(p, 'uContactRadius'), 0.05)
        gl.uniform1f(getUniform(p, 'uHasContact'), 0.0)
      }

      gl.depthMask(true)
      gl.disable(gl.BLEND)
      bindAttr(p.attrs.aPos, vboPos, mesh.positions, 3)
      bindAttr(p.attrs.aNorm, vboNorm, mesh.normals, 3)
      bindAttr(p.attrs.aColor, vboColor, mesh.colors, 3)
      bindAttr(p.attrs.aAo, vboAo, mesh.ao, 1)
      bindAttr(p.attrs.aBary, vboBary, null, 3)

      gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, ibo)
      const useU32 = mesh.indices instanceof Uint32Array && hasUint32
      const idxData = useU32 ? mesh.indices : (mesh.indices instanceof Uint16Array ? mesh.indices : new Uint16Array(mesh.indices))
      gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, idxData, gl.DYNAMIC_DRAW)
      gl.drawElements(gl.TRIANGLES, idxData.length, useU32 ? gl.UNSIGNED_INT : gl.UNSIGNED_SHORT, 0)
      totalTrisThisFrame += (idxData.length / 3) | 0

      // Pass 2: Refined inverted-hull warm rose-plum anime ink outline (VBOs & IBO already uploaded!)
      const po = progs.outline
      if (po) {
        gl.useProgram(po.prog)
        bindCameraUniforms(po)
        gl.uniform1f(getUniform(po, 'uOutlineWidth'), 0.00075)
        gl.uniform3f(getUniform(po, 'uOutlineColor'), 0.36, 0.22, 0.27)
        if (po.attrs.aPos >= 0) {
          gl.bindBuffer(gl.ARRAY_BUFFER, vboPos)
          gl.enableVertexAttribArray(po.attrs.aPos)
          gl.vertexAttribPointer(po.attrs.aPos, 3, gl.FLOAT, false, 0, 0)
        }
        if (po.attrs.aNorm >= 0) {
          gl.bindBuffer(gl.ARRAY_BUFFER, vboNorm)
          gl.enableVertexAttribArray(po.attrs.aNorm)
          gl.vertexAttribPointer(po.attrs.aNorm, 3, gl.FLOAT, false, 0, 0)
        }
        if (po.attrs.aAo >= 0) {
          gl.bindBuffer(gl.ARRAY_BUFFER, vboAo)
          gl.enableVertexAttribArray(po.attrs.aAo)
          gl.vertexAttribPointer(po.attrs.aAo, 1, gl.FLOAT, false, 0, 0)
        }
        gl.enable(gl.CULL_FACE)
        gl.cullFace(gl.FRONT)
        gl.drawElements(gl.TRIANGLES, idxData.length, useU32 ? gl.UNSIGNED_INT : gl.UNSIGNED_SHORT, 0)
        gl.disable(gl.CULL_FACE)
      }
      gl.enable(gl.BLEND)
    },

    drawFemMesh(mesh, opts = {}) {
      if (!mesh || !mesh.positions || mesh.vertexCount === 0) return
      const p = progs.fem
      gl.useProgram(p.prog)
      bindCameraUniforms(p)
      gl.uniform1f(getUniform(p, 'uShowDiag'), opts.showDiag ? 1.0 : 0.0)
      gl.uniform1f(getUniform(p, 'uWireAlpha'), opts.wireAlpha ?? 0.24)

      gl.depthMask(true)
      bindAttr(p.attrs.aPos, vboPos, mesh.positions, 3)
      bindAttr(p.attrs.aNorm, vboNorm, mesh.normals, 3)
      bindAttr(p.attrs.aColor, vboColor, mesh.colors, 3)
      bindAttr(p.attrs.aAo, vboAo, mesh.ao, 1)
      bindAttr(p.attrs.aBary, vboBary, mesh.bary, 3)

      gl.drawArrays(gl.TRIANGLES, 0, mesh.vertexCount)
      totalTrisThisFrame += (mesh.vertexCount / 3) | 0
    },

    drawPorcelainQuads(quads, alphaOverride = null) {
      if (!quads || quads.length === 0) return
      const nTri = quads.length * 2
      const nVert = nTri * 3
      const positions = new Float32Array(nVert * 3)
      const normals = new Float32Array(nVert * 3)
      const colors = new Float32Array(nVert * 3)
      const ao = new Float32Array(nVert)
      let vo = 0, aoI = 0

      // Accumulate smooth normals for coincident positions (fast spatial hash by mm)
      const nAcc = new Map()
      const keyOf = v => `${Math.round(v.x * 2000)},${Math.round(v.y * 2000)},${Math.round(v.z * 2000)}`
      const addTriN = (a, b, c) => {
        const e1x = b.x - a.x, e1y = b.y - a.y, e1z = b.z - a.z
        const e2x = c.x - a.x, e2y = c.y - a.y, e2z = c.z - a.z
        let nx = e1y * e2z - e1z * e2y
        let ny = e1z * e2x - e1x * e2z
        let nz = e1x * e2y - e1y * e2x
        const l = Math.hypot(nx, ny, nz)
        if (l > 1e-9) { nx /= l; ny /= l; nz /= l }
        for (const v of [a, b, c]) {
          const k = keyOf(v)
          let acc = nAcc.get(k)
          if (!acc) { acc = [0, 0, 0]; nAcc.set(k, acc) }
          acc[0] += nx; acc[1] += ny; acc[2] += nz
        }
      }
      for (let i = 0; i < quads.length; i++) {
        const q = quads[i]
        addTriN(q.v0, q.v1, q.v2)
        addTriN(q.v0, q.v2, q.v3)
      }
      for (const acc of nAcc.values()) {
        const l = Math.hypot(acc[0], acc[1], acc[2]) || 1
        acc[0] /= l; acc[1] /= l; acc[2] /= l
      }

      const writeV = (v, r, g, b) => {
        positions[vo] = v.x; positions[vo + 1] = v.y; positions[vo + 2] = v.z
        const n = nAcc.get(keyOf(v)) || [0, 1, 0]
        normals[vo] = n[0]; normals[vo + 1] = n[1]; normals[vo + 2] = n[2]
        colors[vo] = r; colors[vo + 1] = g; colors[vo + 2] = b
        vo += 3
        ao[aoI++] = 0.92
      }
      let meanAlpha = 0
      for (let i = 0; i < quads.length; i++) {
        const q = quads[i]
        const r = q.rgb[0] / 255, g = q.rgb[1] / 255, b = q.rgb[2] / 255
        meanAlpha += (q.alpha ?? 0.85)
        writeV(q.v0, r, g, b); writeV(q.v1, r, g, b); writeV(q.v2, r, g, b)
        writeV(q.v0, r, g, b); writeV(q.v2, r, g, b); writeV(q.v3, r, g, b)
      }
      const alpha = alphaOverride ?? (meanAlpha / quads.length)

      const p = progs.porcelain
      gl.useProgram(p.prog)
      bindCameraUniforms(p)
      gl.uniform1f(getUniform(p, 'uAlpha'), alpha)
      gl.depthMask(alpha >= 0.92)
      bindAttr(p.attrs.aPos, vboPos, positions, 3)
      bindAttr(p.attrs.aNorm, vboNorm, normals, 3)
      bindAttr(p.attrs.aColor, vboColor, colors, 3)
      bindAttr(p.attrs.aAo, vboAo, ao, 1)
      bindAttr(p.attrs.aBary, vboBary, null, 3)
      gl.drawArrays(gl.TRIANGLES, 0, nVert)
      gl.depthMask(true)
      totalTrisThisFrame += nTri
    },

    getRenderedTriCount() {
      return totalTrisThisFrame
    }
  }
}

/**
 * Helper: convert a smooth grid[ny+1][nx+1] of `{ p: Vec3, rgb: [r,g,b], heat: float }`
 * into a smooth vertex-normal non-indexed triangle mesh with per-vertex barycentric coords
 * so WebGL renders smooth Phong shading + crisp Tris/Quads screen-space wireframe!
 */
export function buildSmoothGridFemMesh(grid, wrapU = false) {
  const ny = grid.length - 1
  const nx = grid[0].length - 1
  if (ny <= 0 || nx <= 0) return null

  // 1. Compute smooth vertex normals across grid
  const nGrid = Array.from({ length: ny + 1 }, () => new Array(nx + 1))
  for (let iy = 0; iy <= ny; iy++) {
    for (let ix = 0; ix <= nx; ix++) {
      const ixL = wrapU ? (ix === 0 ? nx - 1 : ix - 1) : Math.max(0, ix - 1)
      const ixR = wrapU ? (ix === nx ? 1 : ix + 1) : Math.min(nx, ix + 1)
      const iyD = Math.max(0, iy - 1)
      const iyU = Math.min(ny, iy + 1)
      const pL = grid[iy][ixL].p, pR = grid[iy][ixR].p
      const pD = grid[iyD][ix].p, pU = grid[iyU][ix].p
      const ux = pR.x - pL.x, uy = pR.y - pL.y, uz = pR.z - pL.z
      const vx = pU.x - pD.x, vy = pU.y - pD.y, vz = pU.z - pD.z
      let nxv = vy * uz - vz * uy
      let nyv = vz * ux - vx * uz
      let nzv = vx * uy - vy * ux
      const l = Math.hypot(nxv, nyv, nzv) || 1
      nGrid[iy][ix] = [nxv / l, nyv / l, nzv / l]
    }
  }

  // 2. Pack triangles with barycentric coords (y === 0 along diagonal a-c!)
  const nVert = nx * ny * 6
  const positions = new Float32Array(nVert * 3)
  const normals = new Float32Array(nVert * 3)
  const colors = new Float32Array(nVert * 3)
  const ao = new Float32Array(nVert)
  const bary = new Float32Array(nVert * 3)

  let vo = 0, aoI = 0
  const emit = (cell, n, bx, by, bz) => {
    positions[vo] = cell.p.x; positions[vo + 1] = cell.p.y; positions[vo + 2] = cell.p.z
    normals[vo] = n[0]; normals[vo + 1] = n[1]; normals[vo + 2] = n[2]
    colors[vo] = cell.rgb[0] / 255; colors[vo + 1] = cell.rgb[1] / 255; colors[vo + 2] = cell.rgb[2] / 255
    bary[vo] = bx; bary[vo + 1] = by; bary[vo + 2] = bz
    vo += 3
    ao[aoI++] = cell.heat ?? 0.5
  }

  for (let iy = 0; iy < ny; iy++) {
    for (let ix = 0; ix < nx; ix++) {
      const a = grid[iy][ix], b = grid[iy][ix + 1], c = grid[iy + 1][ix + 1], d = grid[iy + 1][ix]
      const na = nGrid[iy][ix], nb = nGrid[iy][ix + 1], nc = nGrid[iy + 1][ix + 1], nd = nGrid[iy + 1][ix]
      // Tri 1: a-b-c (diagonal a-c has bary.y == 0)
      emit(a, na, 1, 0, 0)
      emit(b, nb, 0, 1, 0)
      emit(c, nc, 0, 0, 1)
      // Tri 2: a-c-d (diagonal a-c ALSO has bary.y == 0!)
      emit(a, na, 1, 0, 0)
      emit(c, nc, 0, 0, 1)
      emit(d, nd, 0, 1, 0)
    }
  }

  return { positions, normals, colors, ao, bary, vertexCount: nVert }
}

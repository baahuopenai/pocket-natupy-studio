// Realistic PBR + Subsurface Scattering (SSS) Skin & Prop WebGL Renderer
// Layered on top of upstream continuum-grasp watertight DQS hand & muscular arm meshes
// (zero modifications to upstream continuum-grasp/).
//
// Features:
//  - Front-key 3-point portrait studio lighting (matches live talking avatar photography)
//  - Separable/wrapped oxygenated dermal SSS + fingertip translucency glow
//  - Dual-lobe GGX specular (skin satin + natural micro-oil sheen) + Fresnel grazing sheen
//  - Procedural 3D dermal micro-grain normal perturbation (zero UV seams)
//  - Anatomical per-vertex natural glossy fingernails + pale tip edge + capillary joint/tip blush
//  - Smooth proximal upper-arm alpha feathering (eliminates floating shoulder cylinder stump)
//  - Realistic frosted dome, brushed anodized aluminum rail, & soft-matte silicone tube shaders
//  - 5 calibrated human skin-tone presets + optional photo-sampled custom RGB tone

export const SKIN_TONES = {
  fair: {
    label: "Fair Porcelain",
    base: [0.91, 0.76, 0.68],
    blush: [0.88, 0.56, 0.52],
    shadow: [0.58, 0.34, 0.30],
    sss: [0.96, 0.38, 0.24],
    nail: [0.92, 0.74, 0.72],
    nailTip: [0.95, 0.90, 0.86],
  },
  light_warm: {
    label: "Warm Light",
    base: [0.87, 0.68, 0.56],
    blush: [0.83, 0.50, 0.43],
    shadow: [0.50, 0.27, 0.22],
    sss: [0.94, 0.34, 0.20],
    nail: [0.88, 0.67, 0.63],
    nailTip: [0.93, 0.87, 0.81],
  },
  natural: {
    label: "Natural Medium",
    base: [0.77, 0.56, 0.43],
    blush: [0.72, 0.41, 0.33],
    shadow: [0.40, 0.21, 0.17],
    sss: [0.88, 0.30, 0.16],
    nail: [0.80, 0.58, 0.53],
    nailTip: [0.88, 0.81, 0.74],
  },
  golden_tan: {
    label: "Golden / Olive",
    base: [0.66, 0.46, 0.33],
    blush: [0.62, 0.34, 0.26],
    shadow: [0.32, 0.16, 0.12],
    sss: [0.82, 0.26, 0.14],
    nail: [0.72, 0.51, 0.46],
    nailTip: [0.83, 0.76, 0.69],
  },
  rich_deep: {
    label: "Rich Deep",
    base: [0.42, 0.27, 0.19],
    blush: [0.44, 0.22, 0.17],
    shadow: [0.18, 0.09, 0.07],
    sss: [0.66, 0.21, 0.11],
    nail: [0.55, 0.39, 0.36],
    nailTip: [0.74, 0.67, 0.61],
  },
};

const clamp01 = (x) => (x < 0 ? 0 : x > 1 ? 1 : x);
const smoothstep = (e0, e1, x) => {
  const t = clamp01((x - e0) / Math.max(1e-6, e1 - e0));
  return t * t * (3 - 2 * t);
};

export function toneFromHexOrRgb(r, g, b, shadowRgb = null) {
  // Normalize 0..255 sRGB into balanced skin preset triplet
  const br = clamp01(r / 255);
  const bg = clamp01(g / 255);
  const bb = clamp01(b / 255);
  const sr = shadowRgb ? clamp01(shadowRgb[0] / 255) : clamp01(br * 0.56);
  const sg = shadowRgb ? clamp01(shadowRgb[1] / 255) : clamp01(bg * 0.40);
  const sb = shadowRgb ? clamp01(shadowRgb[2] / 255) : clamp01(bb * 0.38);
  return {
    label: "Photo Match",
    hex: `#${[r, g, b].map((v) => Math.round(Math.max(0, Math.min(255, v))).toString(16).padStart(2, "0")).join("")}`,
    base: [br, bg, bb],
    blush: [clamp01(br * 0.96 + 0.04), clamp01(bg * 0.74), clamp01(bb * 0.72)],
    shadow: [sr, sg, sb],
    sss: [0.90, 0.32, 0.18],
    nail: [clamp01(br * 0.85 + 0.12), clamp01(bg * 0.78 + 0.12), clamp01(bb * 0.78 + 0.12)],
    nailTip: [clamp01(br * 0.5 + 0.44), clamp01(bg * 0.5 + 0.41), clamp01(bb * 0.5 + 0.37)],
  };
}

/**
 * Analyze an uploaded photo or live avatar canvas in YCbCr color space to extract:
 *  - Calibrated skin tone (lit median + real sampled shadow hue, works fair -> deep)
 *  - Estimated 3D key-light direction from left/right & top/bottom skin luminance gradient
 *  - Ambient room color temperature / bounce tint (e.g. warm tungsten vs cool LED room)
 *  - Exposure match factor so the 3D hand blends naturally into the photo's lighting
 */
export function analyzePhotoLightingAndTone(src, joints = null) {
  const S = 96;
  const c = document.createElement("canvas");
  c.width = S;
  c.height = S;
  const g = c.getContext("2d", { willReadFrequently: true });
  g.drawImage(src, 0, 0, S, S);
  const data = g.getImageData(0, 0, S, S).data;

  // Build weighted regions around real MediaPipe pose landmarks when available
  const roiCenters = [];
  if (joints && joints[11] && joints[12]) {
    const sL = joints[11], sR = joints[12];
    const cx = (sL[0] + sR[0]) * 0.5;
    const cy = (sL[1] + sR[1]) * 0.5;
    const sw = Math.max(0.12, Math.hypot(sL[0] - sR[0], sL[1] - sR[1]));
    // Face/head center sits above shoulder midpoint
    roiCenters.push([cx, cy - sw * 0.62, sw * 0.55, 2.6]);
    roiCenters.push([cx, cy - sw * 0.18, sw * 0.45, 1.8]);
    // Wrists/hands when visible
    if (joints[15]) roiCenters.push([joints[15][0], joints[15][1], sw * 0.30, 1.6]);
    if (joints[16]) roiCenters.push([joints[16][0], joints[16][1], sw * 0.30, 1.6]);
  } else {
    // Fallback upper-center portrait bias
    roiCenters.push([0.5, 0.34, 0.28, 2.0]);
  }

  const skinSamples = [];
  let sumBgR = 0, sumBgG = 0, sumBgB = 0, cntBg = 0;

  for (let y = 0; y < S; y++) {
    const ny = (y + 0.5) / S;
    for (let x = 0; x < S; x++) {
      const nx = (x + 0.5) / S;
      const i = (y * S + x) * 4;
      const r = data[i], gr = data[i + 1], b = data[i + 2], a = data[i + 3];
      if (a < 180) continue;

      // Ambient room bounce sampled mostly from border/outer frame
      if (nx < 0.22 || nx > 0.78 || ny < 0.20) {
        sumBgR += r; sumBgG += gr; sumBgB += b; cntBg++;
      }

      // Standard BT.601 YCbCr skin locus (robust across fair -> rich deep human skin tones)
      const Y = 0.299 * r + 0.587 * gr + 0.114 * b;
      const Cb = 128 - 0.168736 * r - 0.331264 * gr + 0.5 * b;
      const Cr = 128 + 0.5 * r - 0.418688 * gr - 0.081312 * b;
      if (Y < 48 || Y > 238 || Cb < 76 || Cb > 128 || Cr < 132 || Cr > 176) continue;
      // Compute spatial weight toward detected face/neck/hand ROIs
      let wt = 0.35;
      for (let k = 0; k < roiCenters.length; k++) {
        const [rx, ry, rad, boost] = roiCenters[k];
        const d = Math.hypot(nx - rx, ny - ry) / rad;
        if (d < 1.0) wt = Math.max(wt, boost * (1.0 - d * 0.45));
      }
      if (wt >= 0.9 || skinSamples.length < 2500) {
        skinSamples.push({ r, g: gr, b, Y, nx, ny, wt });
      }
    }
  }

  if (skinSamples.length < 18) return null;

  // Prefer higher-weight ROI skin pixels when we have enough
  const hi = skinSamples.filter((s) => s.wt >= 0.95);
  const pool = hi.length >= 40 ? hi : skinSamples;
  pool.sort((a, b) => a.Y - b.Y);

  // Extract lit-skin tone (62nd percentile) & true shadowed-skin tint (18th percentile)
  const litIdx = Math.min(pool.length - 1, Math.floor(pool.length * 0.62));
  const shdIdx = Math.max(0, Math.floor(pool.length * 0.18));
  const avgWindow = (arr, center) => {
    const lo = Math.max(0, center - 8), hiI = Math.min(arr.length - 1, center + 8);
    let sr = 0, sg = 0, sb = 0, sy = 0, n = 0;
    for (let i = lo; i <= hiI; i++) {
      sr += arr[i].r; sg += arr[i].g; sb += arr[i].b; sy += arr[i].Y; n++;
    }
    return [sr / n, sg / n, sb / n, sy / n];
  };
  const [lr, lg, lb, lY] = avgWindow(pool, litIdx);
  const [sr, sg, sb] = avgWindow(pool, shdIdx);

  // Estimate 3D key-light direction from weighted luminance gradient across skin region
  let mx = 0, my = 0, mw = 0;
  for (const p of pool) { mx += p.nx; my += p.ny; }
  mx /= pool.length; my /= pool.length;
  let gx = 0, gy = 0, normG = 0;
  for (const p of pool) {
    const dy = (p.Y - lY) / 64.0;
    gx += (p.nx - mx) * dy;
    gy += (p.ny - my) * dy;
    normG += (p.nx - mx) * (p.nx - mx) + (p.ny - my) * (p.ny - my);
  }
  const lx = clamp01((normG > 1e-4 ? (gx / normG) * 1.15 : 0.25) * 0.5 + 0.5) * 2 - 1;
  const ly = clamp01((normG > 1e-4 ? -(gy / normG) * 0.95 : 0.45) * 0.5 + 0.5) * 2 - 1;
  const kx = Math.max(-0.78, Math.min(0.78, lx * 0.85 + 0.10));
  const ky = Math.max(0.28, Math.min(0.88, 0.58 + ly * 0.26));
  const kz = 0.68;
  const kl = Math.hypot(kx, ky, kz) || 1;
  const keyDir = [kx / kl, ky / kl, kz / kl];

  // Fill mirrors opposite side softly
  const fx = -kx * 0.95, fy = 0.22, fz = 0.72;
  const fl = Math.hypot(fx, fy, fz) || 1;
  const fillDir = [fx / fl, fy / fl, fz / fl];

  // Ambient bounce color from outer/background frame (clamped so it never turns hands neon!)
  const bgR = cntBg > 0 ? sumBgR / cntBg / 255 : 0.55;
  const bgG = cntBg > 0 ? sumBgG / cntBg / 255 : 0.53;
  const bgB = cntBg > 0 ? sumBgB / cntBg / 255 : 0.58;
  const bgMean = (bgR + bgG + bgB) / 3 || 0.5;
  const ambTint = [
    clamp01(0.16 + ((bgR - bgMean) * 0.18)),
    clamp01(0.16 + ((bgG - bgMean) * 0.18)),
    clamp01(0.18 + ((bgB - bgMean) * 0.20)),
  ];

  // Subtle key warmth vs cool room tone
  const warmDelta = (lr - lb) / 255;
  const keyColor = [
    1.10 + Math.max(-0.08, Math.min(0.14, warmDelta * 0.22)),
    1.07 + Math.max(-0.05, Math.min(0.06, warmDelta * 0.05)),
    1.05 - Math.max(-0.10, Math.min(0.14, warmDelta * 0.24)),
  ];
  const fillColor = [
    0.34 + (bgR - bgMean) * 0.24,
    0.36 + (bgG - bgMean) * 0.24,
    0.42 + (bgB - bgMean) * 0.28,
  ];
  // Exposure softly matched to real photo brightness
  const exposure = Math.max(0.80, Math.min(1.22, (lY / 168) * 0.55 + 0.45));

  const lightSide = kx < -0.22 ? "Left key" : kx > 0.22 ? "Right key" : "Frontal key";
  const tempLbl = bgB > bgR + 0.04 ? "cool bounce" : bgR > bgB + 0.04 ? "warm bounce" : "neutral";
  const tone = toneFromHexOrRgb(lr, lg, lb, [sr, sg, sb]);

  return {
    tone,
    lighting: {
      keyDir,
      fillDir,
      keyColor,
      fillColor,
      ambTint,
      exposure,
    },
    summary: `${lightSide} · ${tempLbl} · ${Math.round(exposure * 100)}%`,
    samples: pool.length,
  };
}

function buildRealisticVS(isWebGL2) {
  const hdr = isWebGL2 ? "#version 300 es\n" : "";
  const aKw = isWebGL2 ? "in" : "attribute";
  const vKw = isWebGL2 ? "out" : "varying";
  return `${hdr}
${aKw} vec3 aPos;
${aKw} vec3 aNorm;
${aKw} float aAo;
${aKw} float aNail;
${aKw} float aFlush;
${aKw} float aFade;
${aKw} float aTipEdge;

uniform vec3 uCamEye;
uniform vec3 uCamRight;
uniform vec3 uCamUp;
uniform vec3 uCamFwd;
uniform vec2 uProjScale;
uniform vec2 uDepthAB;

${vKw} vec3 vWorldPos;
${vKw} vec3 vNorm;
${vKw} float vAo;
${vKw} float vNail;
${vKw} float vFlush;
${vKw} float vFade;
${vKw} float vTipEdge;

void main() {
  vWorldPos = aPos;
  vNorm = aNorm;
  vAo = aAo;
  vNail = aNail;
  vFlush = aFlush;
  vFade = aFade;
  vTipEdge = aTipEdge;
  vec3 rel = aPos - uCamEye;
  float cw = dot(rel, uCamFwd);
  float cx = dot(rel, uCamRight) * uProjScale.x;
  float cy = dot(rel, uCamUp) * uProjScale.y;
  float cz = uDepthAB.x * cw + uDepthAB.y;
  gl_Position = vec4(cx, cy, cz, cw);
}
`;
}

function buildRealisticSkinFS(isWebGL2) {
  const hdr = isWebGL2 ? "#version 300 es\n" : "";
  const vKw = isWebGL2 ? "in" : "varying";
  const outDecl = isWebGL2 ? "out vec4 outColor;\n" : "";
  const outVar = isWebGL2 ? "outColor" : "gl_FragColor";
  return `${hdr}
precision highp float;
${outDecl}
uniform vec3 uCamEye;
uniform vec3 uKeyDir;
uniform vec3 uFillDir;
uniform vec3 uRimDir;
uniform vec3 uSkinBase;
uniform vec3 uSkinBlush;
uniform vec3 uSkinShadow;
uniform vec3 uSkinSSS;
uniform vec3 uNailCol;
uniform vec3 uNailTipCol;
uniform vec3 uContactPt;
uniform float uContactRadius;
uniform float uHasContact;
uniform vec3 uKeyColor;
uniform vec3 uFillColor;
uniform vec3 uAmbTint;
uniform float uExposure;
uniform float uAlphaMul;
uniform float uMicroScale;

${vKw} vec3 vWorldPos;
${vKw} vec3 vNorm;
${vKw} float vAo;
${vKw} float vNail;
${vKw} float vFlush;
${vKw} float vFade;
${vKw} float vTipEdge;

// Fast seamless 3D value noise for subtle dermal pores & fine skin grain
float hash31(vec3 p) {
  p = fract(p * 0.1031);
  p += dot(p, p.zyx + 31.32);
  return fract((p.x + p.y) * p.z);
}
float vnoise(vec3 x) {
  vec3 i = floor(x);
  vec3 f = fract(x);
  f = f * f * (3.0 - 2.0 * f);
  return mix(
    mix(mix(hash31(i + vec3(0,0,0)), hash31(i + vec3(1,0,0)), f.x),
        mix(hash31(i + vec3(0,1,0)), hash31(i + vec3(1,1,0)), f.x), f.y),
    mix(mix(hash31(i + vec3(0,0,1)), hash31(i + vec3(1,0,1)), f.x),
        mix(hash31(i + vec3(0,1,1)), hash31(i + vec3(1,1,1)), f.x), f.y), f.z
  );
}

// GGX microfacet specular (Schlick Fresnel + Smith visibility approximation)
float ggxSpec(vec3 N, vec3 V, vec3 L, float rough, float f0) {
  vec3 H = normalize(L + V);
  float ndh = max(dot(N, H), 0.0);
  float ndv = max(dot(N, V), 1e-4);
  float ndl = max(dot(N, L), 0.0);
  float a = rough * rough;
  float a2 = a * a;
  float d = (ndh * ndh * (a2 - 1.0) + 1.0);
  float D = a2 / max(3.1415926 * d * d, 1e-5);
  float k = (rough + 1.0);
  k = (k * k) * 0.125;
  float G = (ndv / (ndv * (1.0 - k) + k)) * (ndl / (ndl * (1.0 - k) + k));
  float F = f0 + (1.0 - f0) * pow(1.0 - max(dot(H, V), 0.0), 5.0);
  return D * G * F * ndl;
}

vec3 toLinear(vec3 c) { return pow(max(c, vec3(0.0)), vec3(2.2)); }
vec3 toSRGB(vec3 c) { return pow(clamp(c, 0.0, 1.0), vec3(1.0 / 2.2)); }
vec3 aces(vec3 x) {
  return clamp((x * (2.51 * x + 0.03)) / (x * (2.43 * x + 0.59) + 0.14), 0.0, 1.0);
}

void main() {
  float alpha = clamp(vFade, 0.0, 1.0) * uAlphaMul;
  if (alpha < 0.015) discard;

  vec3 N = normalize(vNorm);
  vec3 V = normalize(uCamEye - vWorldPos);
  if (dot(N, V) < 0.0) N = -N;

  // Fine dermal pore/micro-grain normal perturbation (fades smoothly with camera distance)
  float camDist = length(uCamEye - vWorldPos);
  float microFade = clamp(1.25 - camDist * 0.55, 0.0, 1.0) * (1.0 - vNail * 0.90) * uMicroScale;
  vec3 mp = vWorldPos * 380.0;
  float n0 = vnoise(mp);
  float nx = vnoise(mp + vec3(0.35, 0.0, 0.0)) - n0;
  float ny = vnoise(mp + vec3(0.0, 0.35, 0.0)) - n0;
  float nz = vnoise(mp + vec3(0.0, 0.0, 0.35)) - n0;
  N = normalize(N + vec3(nx, ny, nz) * (0.14 * microFade));
  // Subtle large-scale organic hue mottle (capillary tone variation across skin)
  float mottle = vnoise(vWorldPos * 34.0) - 0.5;

  // Contact ambient occlusion darkening where palm/fingers press target surfaces
  float ao = clamp(vAo, 0.42, 1.0);
  float contactOcc = 1.0;
  if (uHasContact > 0.5) {
    float dc = length(vWorldPos - uContactPt) / max(uContactRadius, 0.015);
    float prox = exp(-2.2 * dc * dc);
    contactOcc = 1.0 - 0.24 * prox * (1.0 - 0.35 * max(dot(N, uKeyDir), 0.0));
  }
  float occ = ao * contactOcc;

  // Linear-space skin albedo with subtle blush, knuckle/web warmth, and delicate natural nail bed
  vec3 baseLin = toLinear(uSkinBase);
  vec3 blushLin = toLinear(uSkinBlush);
  vec3 shadLin = toLinear(uSkinShadow);
  vec3 sssLin = toLinear(uSkinSSS);

  vec3 albedo = mix(baseLin, blushLin, clamp(vFlush * 0.65 + (1.0 - ao) * 0.55 + mottle * 0.14, 0.0, 0.78));
  // Slight warm-red crevice undertone between fingers & in palmar creases
  albedo = mix(shadLin * 1.15, albedo, smoothstep(0.46, 0.90, occ));

  // Natural fingernail plate: rosier translucent bed + delicate ivory free-edge tip
  float nailMask = smoothstep(0.32, 0.72, vNail);
  vec3 nailCol = mix(toLinear(uNailCol), toLinear(uNailTipCol), smoothstep(0.55, 0.92, vTipEdge));
  // Subtle pale cuticle border / lunula feel
  albedo = mix(albedo, nailCol, nailMask * 0.90);

  // Separable wrapped Subsurface Scattering (red wraps much further than green/blue!)
  float ndlKey = dot(N, uKeyDir);
  float ndlFill = dot(N, uFillDir);
  vec3 wrapKey = vec3(
    clamp((ndlKey + 0.52) / 1.52, 0.0, 1.0),
    clamp((ndlKey + 0.28) / 1.28, 0.0, 1.0),
    clamp((ndlKey + 0.18) / 1.18, 0.0, 1.0)
  );
  // Dynamic portrait studio lighting matched to the uploaded photo
  vec3 keyLight = uKeyColor * wrapKey;
  vec3 fillLight = uFillColor * clamp((ndlFill + 0.65) / 1.65, 0.0, 1.0);
  // Subtle oxygenated crimson scatter band right along the shadow terminator
  float term = exp(-pow((ndlKey + 0.02) / 0.28, 2.0));
  vec3 sssTerminator = sssLin * term * (0.28 + 0.22 * vFlush) * (1.0 - nailMask * 0.65);

  // Soft hemispherical ambient bounce (matched to room ceiling/wall tone of photo)
  float hemi = N.y * 0.5 + 0.5;
  vec3 amb = mix(uAmbTint * 0.65, uAmbTint * 1.18, hemi) * (0.55 + 0.45 * occ);

  // Backlight fingertip translucency (warm glow through thin finger edges when backlit)
  float backGlow = pow(clamp(dot(V, -uRimDir), 0.0, 1.0), 3.0) * (0.25 + 0.75 * vFlush);
  vec3 trans = sssLin * backGlow * 0.16 * (1.0 - nailMask * 0.5);

  vec3 diffuse = albedo * (amb + (keyLight + fillLight) * mix(0.42, 1.0, occ)) + sssTerminator + trans;

  // Dual-lobe GGX specular: realistic skin satin + natural oil micro-sheen; crisp glossy nail!
  float roughMain = mix(0.46 - 0.08 * vFlush, 0.11, nailMask);
  float f0 = mix(0.028, 0.042, nailMask);
  float specKey = ggxSpec(N, V, uKeyDir, roughMain, f0) * 1.15
                + ggxSpec(N, V, uKeyDir, 0.22, 0.024) * (1.0 - nailMask) * 0.28;
  float specFill = ggxSpec(N, V, uFillDir, mix(0.54, 0.18, nailMask), f0) * 0.35;
  vec3 specCol = (uKeyColor * 0.88 * specKey + uFillColor * 2.2 * specFill) * mix(0.35, 1.0, occ);

  // Subtle fine skin Fresnel peach-fuzz sheen + soft photographic rim separation (faded with vFade!)
  float ndv = clamp(dot(N, V), 0.0, 1.0);
  float fres = pow(1.0 - ndv, 3.2);
  vec3 rim = vec3(0.95, 0.89, 0.86) * fres * (0.14 + 0.18 * clamp(dot(N, uRimDir) * 0.5 + 0.5, 0.0, 1.0)) * occ * vFade;

  vec3 col = toSRGB(aces((diffuse + specCol * mix(0.25, 1.0, vFade) + rim) * uExposure));
  ${outVar} = vec4(col, alpha);
}
`;
}

function buildPropVS(isWebGL2) {
  const hdr = isWebGL2 ? "#version 300 es\n" : "";
  const aKw = isWebGL2 ? "in" : "attribute";
  const vKw = isWebGL2 ? "out" : "varying";
  return `${hdr}
${aKw} vec3 aPos;
${aKw} vec3 aNorm;
${aKw} vec3 aColor;
${aKw} float aAo;

uniform vec3 uCamEye;
uniform vec3 uCamRight;
uniform vec3 uCamUp;
uniform vec3 uCamFwd;
uniform vec2 uProjScale;
uniform vec2 uDepthAB;

${vKw} vec3 vWorldPos;
${vKw} vec3 vNorm;
${vKw} vec3 vColor;
${vKw} float vAo;

void main() {
  vWorldPos = aPos;
  vNorm = aNorm;
  vColor = aColor;
  vAo = aAo;
  vec3 rel = aPos - uCamEye;
  float cw = dot(rel, uCamFwd);
  float cx = dot(rel, uCamRight) * uProjScale.x;
  float cy = dot(rel, uCamUp) * uProjScale.y;
  float cz = uDepthAB.x * cw + uDepthAB.y;
  gl_Position = vec4(cx, cy, cz, cw);
}
`;
}

function buildPropFS(isWebGL2) {
  const hdr = isWebGL2 ? "#version 300 es\n" : "";
  const vKw = isWebGL2 ? "in" : "varying";
  const outDecl = isWebGL2 ? "out vec4 outColor;\n" : "";
  const outVar = isWebGL2 ? "outColor" : "gl_FragColor";
  return `${hdr}
precision highp float;
${outDecl}
uniform vec3 uCamEye;
uniform vec3 uKeyDir;
uniform vec3 uFillDir;
uniform float uKind; // 0 = dome frosted silicone, 1 = brushed metal rail, 2 = soft-matte elastic tube

${vKw} vec3 vWorldPos;
${vKw} vec3 vNorm;
${vKw} vec3 vColor;
${vKw} float vAo;

void main() {
  vec3 N = normalize(vNorm);
  vec3 V = normalize(uCamEye - vWorldPos);
  if (dot(N, V) < 0.0) N = -N;
  float ndv = clamp(dot(N, V), 0.0, 1.0);
  float ndl = max(dot(N, uKeyDir), 0.0);
  float fill = clamp((dot(N, uFillDir) + 0.45) / 1.45, 0.0, 1.0);
  vec3 H = normalize(uKeyDir + V);
  float ndh = max(dot(N, H), 0.0);

  vec3 col;
  float alpha = 1.0;
  if (uKind < 0.5) {
    // Translucent frosted glass/silicone head-pat dome
    float fres = pow(1.0 - ndv, 2.2);
    vec3 base = mix(vec3(0.68, 0.72, 0.88), vColor, 0.42);
    float spec = pow(ndh, 48.0) * 0.55;
    col = base * (0.45 + 0.45 * ndl + 0.18 * fill) + vec3(0.95, 0.97, 1.0) * (spec + fres * 0.30);
    alpha = 0.44 + fres * 0.36;
  } else if (uKind < 1.5) {
    // Brushed anodized aluminum studio handrail / microphone boom
    float spec1 = pow(ndh, 36.0) * 0.72;
    float spec2 = pow(max(dot(N, normalize(uFillDir + V)), 0.0), 18.0) * 0.25;
    float rim = pow(1.0 - ndv, 2.8) * 0.28;
    vec3 metal = mix(vec3(0.32, 0.36, 0.42), vColor, 0.55);
    col = metal * (0.36 + 0.62 * ndl + 0.28 * fill) + vec3(0.98, 0.98, 1.0) * (spec1 + spec2) + vec3(0.75, 0.85, 1.0) * rim;
    alpha = 0.98;
  } else {
    // Soft-matte elastic silicone compliant tube with subtle strain tint
    vec3 base = mix(vec3(0.24, 0.34, 0.44), vColor, 0.68);
    float wrap = clamp((dot(N, uKeyDir) + 0.35) / 1.35, 0.0, 1.0);
    float spec = pow(ndh, 16.0) * 0.22;
    float fres = pow(1.0 - ndv, 3.0) * 0.24;
    col = base * (0.35 + 0.60 * wrap + 0.22 * fill) + vec3(0.95, 0.98, 1.0) * spec + vec3(0.55, 0.82, 0.96) * fres;
    alpha = 0.96;
  }
  ${outVar} = vec4(clamp(col, 0.0, 1.0), alpha);
}
`;
}

function compile(gl, type, src) {
  const sh = gl.createShader(type);
  gl.shaderSource(sh, src);
  gl.compileShader(sh);
  if (!gl.getShaderParameter(sh, gl.COMPILE_STATUS)) {
    const log = gl.getShaderInfoLog(sh);
    gl.deleteShader(sh);
    throw new Error(`RealisticHandGL shader error: ${log}`);
  }
  return sh;
}

function link(gl, vsSrc, fsSrc) {
  const vs = compile(gl, gl.VERTEX_SHADER, vsSrc);
  const fs = compile(gl, gl.FRAGMENT_SHADER, fsSrc);
  const prog = gl.createProgram();
  gl.attachShader(prog, vs);
  gl.attachShader(prog, fs);
  gl.linkProgram(prog);
  gl.deleteShader(vs);
  gl.deleteShader(fs);
  if (!gl.getProgramParameter(prog, gl.LINK_STATUS)) {
    const log = gl.getProgramInfoLog(prog);
    gl.deleteProgram(prog);
    throw new Error(`RealisticHandGL link error: ${log}`);
  }
  return {
    prog,
    attrs: {
      aPos: gl.getAttribLocation(prog, "aPos"),
      aNorm: gl.getAttribLocation(prog, "aNorm"),
      aColor: gl.getAttribLocation(prog, "aColor"),
      aAo: gl.getAttribLocation(prog, "aAo"),
      aNail: gl.getAttribLocation(prog, "aNail"),
      aFlush: gl.getAttribLocation(prog, "aFlush"),
      aFade: gl.getAttribLocation(prog, "aFade"),
      aTipEdge: gl.getAttribLocation(prog, "aTipEdge"),
    },
    uniforms: {},
  };
}

/**
 * Compute anatomical per-vertex attributes for a DQS-skinned hand mesh:
 *  - nail: glossy curved oval nail on the dorsal distal phalanx of each finger & thumb
 *  - tipEdge: delicate pale free-edge tip gradient on nails
 *  - flush: capillary blush on fingertips, knuckles, webs, and inner palm
 *  - fade: 1.0 everywhere on the hand
 */
export function computeHandDetailAttrs(handMesh, handState) {
  const nVerts = (handMesh.positions.length / 3) | 0;
  const nail = new Float32Array(nVerts);
  const flush = new Float32Array(nVerts);
  const tipEdge = new Float32Array(nVerts);
  const fade = new Float32Array(nVerts);
  fade.fill(1.0);

  if (!handState) return { nail, flush, tipEdge, fade };

  const pos = handMesh.positions;
  const nrm = handMesh.normals;
  const ao = handMesh.ao;
  const palmN = handState.normal; // dorsal normal
  const pnx = palmN.x, pny = palmN.y, pnz = palmN.z;

  // Gather all 5 distal phalanx tips + proximal/intermediate joint centres in world space
  const tips = [];
  const joints = [];
  for (const ch of handState.rig.chains) {
    const mats = handState.matrices[ch.key];
    const p0 = ch.start.clone().applyMat4(mats[0]);
    const p1 = ch.parts[0].clone().applyMat4(mats[0]);
    const p2 = ch.parts[1].clone().applyMat4(mats[1]);
    const p3 = ch.parts[2].clone().applyMat4(mats[2]);
    const dx = p3.x - p2.x, dy = p3.y - p2.y, dz = p3.z - p2.z;
    const len = Math.hypot(dx, dy, dz) || 1;
    const rTip = ch.radii[2] * (ch.thumb ? 0.88 : 0.78);
    // Estimate dorsal vector for this distal phalanx (orthogonal to segment, aligned with palm dorsal normal)
    const tx = dx / len, ty = dy / len, tz = dz / len;
    const dotN = pnx * tx + pny * ty + pnz * tz;
    let ux = pnx - dotN * tx, uy = pny - dotN * ty, uz = pnz - dotN * tz;
    const ul = Math.hypot(ux, uy, uz) || 1;
    ux /= ul; uy /= ul; uz /= ul;
    tips.push({ ax: p2.x, ay: p2.y, az: p2.z, tx, ty, tz, len, r: rTip, ux, uy, uz, isThumb: ch.thumb });
    joints.push(p0, p1, p2);
  }

  for (let i = 0; i < nVerts; i++) {
    const vo = i * 3;
    const px = pos[vo], py = pos[vo + 1], pz = pos[vo + 2];
    const nx = nrm[vo], ny = nrm[vo + 1], nz = nrm[vo + 2];

    // Natural palmar/web capillary warmth
    const palmar = clamp01(-(nx * pnx + ny * pny + nz * pnz) - 0.10) * 0.42;
    const web = clamp01((1.0 - ao[i]) * 1.15) * 0.36;
    let fl = palmar + web;

    // Gentle knuckle redness near MCP/PIP/DIP joints
    for (let j = 0; j < joints.length; j++) {
      const jt = joints[j];
      const d2 = (px - jt.x) * (px - jt.x) + (py - jt.y) * (py - jt.y) + (pz - jt.z) * (pz - jt.z);
      if (d2 < 0.00028) fl += (1.0 - d2 / 0.00028) * 0.22;
    }

    // Fingernail & rosy fingertip flush
    let nl = 0.0;
    let te = 0.0;
    for (let k = 0; k < tips.length; k++) {
      const tp = tips[k];
      const rx = px - tp.ax, ry = py - tp.ay, rz = pz - tp.az;
      const along = rx * tp.tx + ry * tp.ty + rz * tp.tz;
      if (along < -0.002 || along > tp.len + tp.r * 1.45) continue;
      const s = along / tp.len;
      const cx = tp.ax + tp.tx * along, cy = tp.ay + tp.ty * along, cz = tp.az + tp.tz * along;
      const rad = Math.hypot(px - cx, py - cy, pz - cz);
      if (rad > tp.r * 2.2) continue;

      // Capillary fingertip flush
      if (s > 0.15) fl += smoothstep(0.15, 0.85, s) * 0.56;

      // Oval dorsal nail plate centered on s ∈ [0.46, 0.96]
      const nd = nx * tp.ux + ny * tp.uy + nz * tp.uz;
      if (nd > 0.32 && s > 0.40 && s < 1.05 && rad < tp.r * 1.45) {
        const sNorm = (s - 0.72) / (tp.isThumb ? 0.27 : 0.25);
        // Lateral offset perpendicular to both segment and dorsal normal
        const latX = tp.ty * tp.uz - tp.tz * tp.uy;
        const latY = tp.tz * tp.ux - tp.tx * tp.uz;
        const latZ = tp.tx * tp.uy - tp.ty * tp.ux;
        const lat = (rx * latX + ry * latY + rz * latZ) / (tp.r * 0.72);
        const oval = sNorm * sNorm + lat * lat;
        if (oval < 1.0) {
          const m = smoothstep(1.0, 0.52, oval) * smoothstep(0.32, 0.62, nd);
          if (m > nl) {
            nl = m;
            te = smoothstep(0.68, 0.98, s);
          }
        }
      }
    }
    nail[i] = nl;
    tipEdge[i] = te;
    flush[i] = clamp01(fl);
  }

  return { nail, flush, tipEdge, fade };
}

/**
 * Compute smooth natural proximal alpha feathering on the muscular arm mesh
 * so the upper arm emerges seamlessly near the avatar's shoulder instead of
 * ending in a hard floating cylinder cap.
 */
export function computeArmFadeAttrs(armMesh, armObj, featherUpper = true) {
  const nVerts = (armMesh.positions.length / 3) | 0;
  const nail = new Float32Array(nVerts);
  const tipEdge = new Float32Array(nVerts);
  const flush = new Float32Array(nVerts);
  const fade = new Float32Array(nVerts);

  const pos = armMesh.positions;
  const sh = armObj.shoulder;
  const el = armObj.elbow;
  const ux = el.x - sh.x, uy = el.y - sh.y, uz = el.z - sh.z;
  const uLen2 = ux * ux + uy * uy + uz * uz || 1e-6;

  for (let i = 0; i < nVerts; i++) {
    const vo = i * 3;
    const rx = pos[vo] - sh.x, ry = pos[vo + 1] - sh.y, rz = pos[vo + 2] - sh.z;
    const s = (rx * ux + ry * uy + rz * uz) / uLen2; // 0 = shoulder, 1 = elbow
    // Gentle warm elbow blush
    flush[i] = Math.exp(-Math.pow((s - 1.0) / 0.22, 2)) * 0.22;
    fade[i] = featherUpper ? smoothstep(0.28, 0.80, s) : 1.0;
  }

  return { nail, flush, tipEdge, fade };
}

export function createRealisticHandGL(gl, isWebGL2) {
  const hasUint32 = isWebGL2 || Boolean(gl.getExtension("OES_element_index_uint"));
  const pSkin = link(gl, buildRealisticVS(isWebGL2), buildRealisticSkinFS(isWebGL2));
  const pProp = link(gl, buildPropVS(isWebGL2), buildPropFS(isWebGL2));

  const getU = (p, name) => {
    if (!(name in p.uniforms)) p.uniforms[name] = gl.getUniformLocation(p.prog, name);
    return p.uniforms[name];
  };

  const vboPos = gl.createBuffer();
  const vboNorm = gl.createBuffer();
  const vboColor = gl.createBuffer();
  const vboAo = gl.createBuffer();
  const vboNail = gl.createBuffer();
  const vboFlush = gl.createBuffer();
  const vboFade = gl.createBuffer();
  const vboTipEdge = gl.createBuffer();
  const ibo = gl.createBuffer();

  const norm3 = (v) => {
    const l = Math.hypot(v[0], v[1], v[2]) || 1;
    return [v[0] / l, v[1] / l, v[2] / l];
  };
  // Portrait front-key studio 3-point lighting (+Z faces the viewer!)
  const keyDir = norm3([0.42, 0.62, 0.66]);
  const fillDir = norm3([-0.68, 0.22, 0.69]);
  const rimDir = norm3([-0.18, 0.58, -0.79]);

  const NEAR = 0.04, FAR = 12.0;
  const DEPTH_A = (FAR + NEAR) / (FAR - NEAR);
  const DEPTH_B = (-2.0 * FAR * NEAR) / (FAR - NEAR);

  let camState = null;
  let triCount = 0;

  const bindAttr = (loc, buf, data, size, def = 0.0) => {
    if (loc < 0) return;
    if (data) {
      gl.bindBuffer(gl.ARRAY_BUFFER, buf);
      gl.bufferData(gl.ARRAY_BUFFER, data, gl.DYNAMIC_DRAW);
      gl.enableVertexAttribArray(loc);
      gl.vertexAttribPointer(loc, size, gl.FLOAT, false, 0, 0);
    } else {
      gl.disableVertexAttribArray(loc);
      if (size === 1) gl.vertexAttrib1f(loc, def);
      else gl.vertexAttrib3f(loc, def, def, def);
    }
  };

  const bindCam = (p) => {
    gl.uniform3f(getU(p, "uCamEye"), camState.eye.x, camState.eye.y, camState.eye.z);
    gl.uniform3f(getU(p, "uCamRight"), camState.right.x, camState.right.y, camState.right.z);
    gl.uniform3f(getU(p, "uCamUp"), camState.up.x, camState.up.y, camState.up.z);
    gl.uniform3f(getU(p, "uCamFwd"), camState.fwd.x, camState.fwd.y, camState.fwd.z);
    gl.uniform2f(getU(p, "uProjScale"), camState.sx, camState.sy);
    gl.uniform2f(getU(p, "uDepthAB"), DEPTH_A, DEPTH_B);
    gl.uniform3f(getU(p, "uKeyDir"), keyDir[0], keyDir[1], keyDir[2]);
    gl.uniform3f(getU(p, "uFillDir"), fillDir[0], fillDir[1], fillDir[2]);
  };

  return {
    beginFrame(cssW, cssH, dpr, cam) {
      const pw = Math.max(320, Math.round(cssW * dpr));
      const ph = Math.max(300, Math.round(cssH * dpr));
      if (gl.canvas.width !== pw || gl.canvas.height !== ph) {
        gl.canvas.width = pw;
        gl.canvas.height = ph;
      }
      gl.viewport(0, 0, pw, ph);
      gl.clearColor(0, 0, 0, 0);
      gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
      gl.enable(gl.DEPTH_TEST);
      gl.depthFunc(gl.LEQUAL);
      gl.depthMask(true);
      gl.enable(gl.BLEND);
      gl.blendFuncSeparate(gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA, gl.ONE, gl.ONE_MINUS_SRC_ALPHA);
      const f = Math.min(cssW, cssH) * 1.18;
      camState = {
        eye: cam.eye, right: cam.right, up: cam.up, fwd: cam.fwd,
        sx: (2.0 * f) / cssW, sy: (2.0 * f) / cssH,
      };
      triCount = 0;
    },

    drawSkin(mesh, attrs, tone, contactOpts = null, transparentFade = false, lighting = null) {
      if (!mesh || !mesh.positions || !mesh.indices?.length) return;
      const p = pSkin;
      gl.useProgram(p.prog);
      bindCam(p);
      const kd = lighting?.keyDir || keyDir;
      const fd = lighting?.fillDir || fillDir;
      gl.uniform3f(getU(p, "uKeyDir"), kd[0], kd[1], kd[2]);
      gl.uniform3f(getU(p, "uFillDir"), fd[0], fd[1], fd[2]);
      gl.uniform3f(getU(p, "uRimDir"), rimDir[0], rimDir[1], rimDir[2]);
      gl.uniform3fv(getU(p, "uKeyColor"), lighting?.keyColor || [1.18, 1.10, 1.02]);
      gl.uniform3fv(getU(p, "uFillColor"), lighting?.fillColor || [0.38, 0.42, 0.50]);
      gl.uniform3fv(getU(p, "uAmbTint"), lighting?.ambTint || [0.16, 0.15, 0.16]);
      gl.uniform1f(getU(p, "uExposure"), lighting?.exposure ?? 1.0);
      gl.uniform3fv(getU(p, "uSkinBase"), tone.base);
      gl.uniform3fv(getU(p, "uSkinBlush"), tone.blush);
      gl.uniform3fv(getU(p, "uSkinShadow"), tone.shadow);
      gl.uniform3fv(getU(p, "uSkinSSS"), tone.sss);
      gl.uniform3fv(getU(p, "uNailCol"), tone.nail);
      gl.uniform3fv(getU(p, "uNailTipCol"), tone.nailTip);
      gl.uniform1f(getU(p, "uAlphaMul"), 1.0);
      gl.uniform1f(getU(p, "uMicroScale"), 1.0);
      if (contactOpts?.point) {
        gl.uniform3f(getU(p, "uContactPt"), contactOpts.point.x, contactOpts.point.y, contactOpts.point.z);
        gl.uniform1f(getU(p, "uContactRadius"), contactOpts.radius ?? 0.06);
        gl.uniform1f(getU(p, "uHasContact"), 1.0);
      } else {
        gl.uniform1f(getU(p, "uHasContact"), 0.0);
      }

      if (transparentFade) {
        gl.enable(gl.BLEND);
        gl.enable(gl.CULL_FACE);
        gl.cullFace(gl.BACK);
        gl.depthMask(true);
      } else {
        gl.disable(gl.BLEND);
        gl.enable(gl.CULL_FACE);
        gl.cullFace(gl.BACK);
        gl.depthMask(true);
      }

      bindAttr(p.attrs.aPos, vboPos, mesh.positions, 3);
      bindAttr(p.attrs.aNorm, vboNorm, mesh.normals, 3);
      bindAttr(p.attrs.aAo, vboAo, mesh.ao, 1, 1.0);
      bindAttr(p.attrs.aNail, vboNail, attrs?.nail ?? null, 1, 0.0);
      bindAttr(p.attrs.aFlush, vboFlush, attrs?.flush ?? null, 1, 0.0);
      bindAttr(p.attrs.aFade, vboFade, attrs?.fade ?? null, 1, 1.0);
      bindAttr(p.attrs.aTipEdge, vboTipEdge, attrs?.tipEdge ?? null, 1, 0.0);

      gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, ibo);
      const useU32 = mesh.indices instanceof Uint32Array && hasUint32;
      const idxData = useU32 ? mesh.indices : (mesh.indices instanceof Uint16Array ? mesh.indices : new Uint16Array(mesh.indices));
      gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, idxData, gl.DYNAMIC_DRAW);
      gl.drawElements(gl.TRIANGLES, idxData.length, useU32 ? gl.UNSIGNED_INT : gl.UNSIGNED_SHORT, 0);
      gl.disable(gl.CULL_FACE);
      gl.enable(gl.BLEND);
      triCount += (idxData.length / 3) | 0;
    },

    drawProp(mesh, kind = 0) {
      if (!mesh || !mesh.positions || mesh.vertexCount === 0) return;
      const p = pProp;
      gl.useProgram(p.prog);
      bindCam(p);
      gl.uniform1f(getU(p, "uKind"), kind);
      gl.enable(gl.BLEND);
      gl.depthMask(kind >= 0.5);
      bindAttr(p.attrs.aPos, vboPos, mesh.positions, 3);
      bindAttr(p.attrs.aNorm, vboNorm, mesh.normals, 3);
      bindAttr(p.attrs.aColor, vboColor, mesh.colors, 3, 1.0);
      bindAttr(p.attrs.aAo, vboAo, mesh.ao, 1, 1.0);
      gl.drawArrays(gl.TRIANGLES, 0, mesh.vertexCount);
      gl.depthMask(true);
      triCount += (mesh.vertexCount / 3) | 0;
    },

    getRenderedTriCount() {
      return triCount;
    },
  };
}

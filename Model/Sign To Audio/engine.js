/* engine.js — استخراج الميزات + المصنِّف (بدون أي كود واجهة، يعتمد على CONFIG فقط)

   تخطيط الإطار الواحد (132 رقماً):
   [ يد 0: 63 ][ يد 1: 63 ][ حضور0, حضور1 ][ مسار المركز x,y ][ متجه بين اليدين x,y ]
   اليد 0 = اليد الأقرب لليسار في الصورة، اليد 1 = الأقرب لليمين (تُرتَّب بموضع المعصم).
   يد غائبة = أصفار + حضور 0. */

import { expectedHand, handMismatch, roleBias, pairKey } from "./roles.js";

export const SHAPE_DIMS = 63;
export const FRAME_DIMS = 132;
export const WINDOW_MS = 1500;
export const MIN_FRAMES = 8;

const HAND = 63;
const O_PRES = 126;
const O_TRAJ = 128;
const O_INTER = 130;

const clamp = (v, a, b) => Math.min(b, Math.max(a, v));
const r3 = (v) => Math.round(v * 1000) / 1000;

export const vecLen = () => CONFIG.FRAMES_PER_SAMPLE * FRAME_DIMS;

/* ---------- الإطارات ---------- */

function handFeature(lm, aspect) {
  const w = lm[0];
  const refX = (lm[9].x - w.x) * aspect;
  const refY = lm[9].y - w.y;
  const refZ = lm[9].z - w.z;
  const ref = Math.hypot(refX, refY, refZ) || 1e-6;
  const s = new Array(HAND);
  for (let i = 0; i < 21; i++) {
    s[i * 3] = ((lm[i].x - w.x) * aspect) / ref;
    s[i * 3 + 1] = (lm[i].y - w.y) / ref;
    s[i * 3 + 2] = (lm[i].z - w.z) / ref;
  }
  return { s, p: [w.x * aspect, w.y], r: ref };
}

// hands: مصفوفة landmarks لكل يد مكتشفة (0 إلى 2). prev: الإطار السابق لتثبيت ترتيب اليد المنفردة.
export function makeFrame(hands, aspect, t, prev) {
  const feats = hands.slice(0, 2).map((lm) => handFeature(lm, aspect));
  const h = [null, null];
  if (feats.length === 2) {
    feats.sort((a, b) => a.p[0] - b.p[0]);
    h[0] = feats[0];
    h[1] = feats[1];
  } else if (feats.length === 1) {
    const f = feats[0];
    const pp = prev && prev.h;
    let slot;
    if (pp && (pp[0] || pp[1])) {
      const d0 = pp[0] ? Math.hypot(pp[0].p[0] - f.p[0], pp[0].p[1] - f.p[1]) : Infinity;
      const d1 = pp[1] ? Math.hypot(pp[1].p[0] - f.p[0], pp[1].p[1] - f.p[1]) : Infinity;
      slot = d0 <= d1 ? 0 : 1;
    } else {
      slot = f.p[0] < 0.5 * aspect ? 0 : 1;
    }
    h[slot] = f;
  }
  return { t, h };
}

function center(h) {
  const a = h[0];
  const b = h[1];
  if (a && b) return [(a.p[0] + b.p[0]) / 2, (a.p[1] + b.p[1]) / 2];
  const o = a || b;
  return o ? o.p : null;
}

/* ---------- قص الإطارات الساكنة ---------- */

export function trimIdle(frames) {
  const n = frames.length;
  if (n < MIN_FRAMES) return frames;
  const sp = new Array(n).fill(0);
  for (let i = 1; i < n; i++) {
    const a = frames[i - 1];
    const b = frames[i];
    const dt = clamp((b.t - a.t) / 1000, 0.015, 0.1);
    let num = 0;
    for (let s = 0; s < 2; s++) {
      const ha = a.h[s];
      const hb = b.h[s];
      if (ha && hb) {
        let sum = 0;
        for (let k = 0; k < HAND; k++) sum += Math.abs(hb.s[k] - ha.s[k]);
        const pd = Math.hypot(hb.p[0] - ha.p[0], hb.p[1] - ha.p[1]) / ((ha.r + hb.r) / 2);
        num += sum / HAND + 0.5 * pd;
      } else if (ha || hb) {
        num += 0.15; // ظهور/اختفاء يد يُعدّ حركة
      }
    }
    sp[i] = num / dt;
  }
  sp[0] = sp[1];
  const sm = sp.map((_, i) => (sp[Math.max(0, i - 1)] + sp[i] + sp[Math.min(n - 1, i + 1)]) / 3);
  let first = -1;
  let last = -1;
  for (let i = 0; i < n; i++) {
    if (sm[i] > CONFIG.MOTION_THRESHOLD) {
      if (first < 0) first = i;
      last = i;
    }
  }
  if (first < 0 || last - first + 1 < CONFIG.MIN_ACTIVE_FRAMES) return frames; // إشارة ثابتة
  const a = Math.max(0, first - CONFIG.TRIM_PAD_FRAMES);
  const b = Math.min(n - 1, last + CONFIG.TRIM_PAD_FRAMES);
  const out = frames.slice(a, b + 1);
  return out.length >= MIN_FRAMES ? out : frames;
}

/* ---------- إعادة التشكيل الزمني ---------- */

export function resampleFrames(frames) {
  const N = CONFIG.FRAMES_PER_SAMPLE;
  const m = frames.length;
  let rs = 0;
  let rc = 0;
  frames.forEach((f) => f.h.forEach((h) => { if (h) { rs += h.r; rc++; } }));
  const meanR = rs / rc || 1e-6;
  const c0 = center(frames[0].h) || [0, 0];
  let lastC = c0;
  const tStart = frames[0].t;
  const span = Math.max(frames[m - 1].t - tStart, 1);
  let j = 0;
  const vec = [];
  for (let i = 0; i < N; i++) {
    // إعادة التشكيل بحسب الزمن (وليس رقم الإطار): فجوات الاكتشاف لا تضغط الإشارة
    const T = m === 1 ? tStart : tStart + (i * span) / (N - 1);
    while (j < m - 2 && frames[j + 1].t <= T) j++;
    const f0 = frames[j];
    const f1 = frames[Math.min(m - 1, j + 1)];
    const gap = f1.t - f0.t;
    const a = gap > 0 ? clamp((T - f0.t) / gap, 0, 1) : 0;
    const near = a < 0.5 ? f0 : f1;
    const dn = Math.abs(T - near.t);
    const hs = [null, null];
    for (let s = 0; s < 2; s++) {
      const h0 = f0.h[s];
      const h1 = f1.h[s];
      if (h0 && h1 && gap <= CONFIG.GAP_MAX_MS) {
        const sh = new Array(HAND);
        for (let k = 0; k < HAND; k++) sh[k] = h0.s[k] + (h1.s[k] - h0.s[k]) * a;
        hs[s] = { s: sh, p: [h0.p[0] + (h1.p[0] - h0.p[0]) * a, h0.p[1] + (h1.p[1] - h0.p[1]) * a] };
      } else {
        const hn = near.h[s];
        hs[s] = hn && dn <= CONFIG.GAP_NEAR_MS ? hn : null;
      }
    }
    for (let s = 0; s < 2; s++) {
      for (let k = 0; k < HAND; k++) vec.push(hs[s] ? r3(hs[s].s[k]) : 0);
    }
    vec.push(hs[0] ? 1 : 0, hs[1] ? 1 : 0);
    const c = center(hs) || lastC;
    lastC = c;
    vec.push(r3((c[0] - c0[0]) / meanR), r3((c[1] - c0[1]) / meanR));
    if (hs[0] && hs[1]) {
      vec.push(r3((hs[1].p[0] - hs[0].p[0]) / meanR), r3((hs[1].p[1] - hs[0].p[1]) / meanR));
    } else {
      vec.push(0, 0);
    }
  }
  return vec;
}

export function buildSample(frames) {
  if (frames.length < MIN_FRAMES) return null;
  return resampleFrames(trimIdle(frames));
}

/* ---------- تنويعات (augmentation) ---------- */

// معكوس أفقي = اليد الأخرى: قلب x وتبديل مكان اليدين (لأن الترتيب بحسب x)
export function mirrorVec(vec) {
  const out = new Array(vec.length);
  for (let b = 0; b < vec.length; b += FRAME_DIMS) {
    for (let k = 0; k < HAND; k++) {
      const x0 = k % 3 === 0 ? -1 : 1;
      out[b + k] = vec[b + HAND + k] * x0 || 0;
      out[b + HAND + k] = vec[b + k] * x0 || 0;
    }
    out[b + O_PRES] = vec[b + O_PRES + 1];
    out[b + O_PRES + 1] = vec[b + O_PRES];
    out[b + O_TRAJ] = -vec[b + O_TRAJ] || 0;
    out[b + O_TRAJ + 1] = vec[b + O_TRAJ + 1];
    out[b + O_INTER] = vec[b + O_INTER];
    out[b + O_INTER + 1] = -vec[b + O_INTER + 1] || 0;
  }
  return out;
}

// دوران ثلاثي الأبعاد حول المعصم: yaw (التفاف اليد يميناً/يساراً)، pitch (إمالة للأعلى/الأسفل)، roll (دوران في مستوى الصورة)
export function rotate3dVec(vec, yawDeg, pitchDeg, rollDeg) {
  const d = Math.PI / 180;
  const cy = Math.cos(yawDeg * d);
  const sy = Math.sin(yawDeg * d);
  const cp = Math.cos(pitchDeg * d);
  const sp = Math.sin(pitchDeg * d);
  const cr = Math.cos(rollDeg * d);
  const sr = Math.sin(rollDeg * d);
  const out = Array.from(vec);
  // R = Rz(roll) · Rx(pitch) · Ry(yaw)
  const rot = (ix, hasZ) => {
    let x = out[ix];
    let y = out[ix + 1];
    let z = hasZ ? out[ix + 2] : 0;
    let t = x * cy + z * sy; z = -x * sy + z * cy; x = t;       // yaw (حول y)
    t = y * cp - z * sp; z = y * sp + z * cp; y = t;            // pitch (حول x)
    t = x * cr - y * sr; y = x * sr + y * cr; x = t;            // roll (حول z)
    out[ix] = r3(x);
    out[ix + 1] = r3(y);
    if (hasZ) out[ix + 2] = r3(z);
  };
  for (let b = 0; b < out.length; b += FRAME_DIMS) {
    for (let h = 0; h < 2; h++) {
      if (!(out[b + O_PRES + h] > 0.5)) continue;
      for (let k = 0; k < 21; k++) rot(b + h * HAND + k * 3, true);
    }
    rot(b + O_TRAJ, false);
    rot(b + O_INTER, false);
  }
  return out;
}

const gauss = (rand) => Math.sqrt(-2 * Math.log(rand() || 1e-9)) * Math.cos(2 * Math.PI * rand());

// ضجيج: إزاحة ثابتة لكل نقطة (اختلاف شكل اليد بين الأشخاص) + اهتزاز صغير لكل إطار (ضجيج التتبع)
export function noiseVec(vec, sigma, rand = Math.random) {
  const out = Array.from(vec);
  const offs = [new Array(HAND), new Array(HAND)];
  for (let h = 0; h < 2; h++) for (let k = 0; k < HAND; k++) offs[h][k] = k < 3 ? 0 : gauss(rand) * sigma;
  for (let b = 0; b < out.length; b += FRAME_DIMS) {
    for (let h = 0; h < 2; h++) {
      if (!(out[b + O_PRES + h] > 0.5)) continue;
      for (let k = 3; k < HAND; k++) out[b + h * HAND + k] = r3(out[b + h * HAND + k] + offs[h][k] + gauss(rand) * sigma * 0.3);
    }
  }
  return out;
}

// تنويعات زوايا + ضجيج لعينة واحدة (بدون العينة الأصلية)
export function viewVariants(vec, level) {
  const L = CONFIG.AUGMENT_LEVELS[level];
  if (!L) return [];
  return [
    rotate3dVec(vec, L.yaw, 0, 0),
    rotate3dVec(vec, -L.yaw, 0, 0),
    rotate3dVec(vec, 0, L.pitch, 0),
    rotate3dVec(vec, 0, -L.pitch, 0),
    rotate3dVec(vec, 0, 0, L.roll),
    rotate3dVec(vec, 0, 0, -L.roll),
    noiseVec(rotate3dVec(vec, L.yaw, -L.pitch, L.roll / 2), L.noise),
    noiseVec(rotate3dVec(vec, -L.yaw, L.pitch, -L.roll / 2), L.noise)
  ];
}

// عينة + تنويعاتها (+ معكوسها): تُستعمل للتسجيل بالكاميرا
export function expandVec(vec, opts = {}) {
  let out = [vec].concat(opts.level && opts.level !== "off" ? viewVariants(vec, opts.level) : []);
  if (opts.mirror) out = out.concat(out.map(mirrorVec));
  return out;
}

// عينة رئيسية + نوافذ إضافية للإشارات الطويلة + تنويعات زوايا/ضجيج + معكوس
export function samplesFromFrames(frames, opts = {}) {
  const main = buildSample(frames);
  if (!main) return [];
  let out = [main];
  const trimmed = trimIdle(frames);
  const start = trimmed[0].t;
  const end = trimmed[trimmed.length - 1].t;
  if (end - start > WINDOW_MS * 1.3) {
    let n = 0;
    for (let s = start; s + WINDOW_MS <= end && n < CONFIG.IMPORT_MAX_WINDOWS; s += CONFIG.IMPORT_WINDOW_STRIDE_MS) {
      const v = buildSample(frames.filter((f) => f.t >= s && f.t <= s + WINDOW_MS));
      if (v) {
        out.push(v);
        n++;
      }
    }
  }
  if (opts.level && opts.level !== "off") out = out.concat(viewVariants(main, opts.level));
  if (opts.mirror) out = out.concat(out.map(mirrorVec));
  return out;
}

/* ---------- المسافة ---------- */

const prepCache = new WeakMap();

function prepare(vec) {
  const N = vec.length / FRAME_DIMS;
  const shape = new Float32Array(N * 2 * HAND);
  const vel = new Float32Array(N * 2 * HAND);
  const pres = new Uint8Array(N * 2);
  const traj = new Float32Array(N * 2);
  const inter = new Float32Array(N * 2);
  for (let i = 0; i < N; i++) {
    const b = i * FRAME_DIMS;
    for (let k = 0; k < 2 * HAND; k++) shape[i * 2 * HAND + k] = vec[b + k];
    pres[i * 2] = vec[b + O_PRES] > 0.5 ? 1 : 0;
    pres[i * 2 + 1] = vec[b + O_PRES + 1] > 0.5 ? 1 : 0;
    traj[i * 2] = vec[b + O_TRAJ];
    traj[i * 2 + 1] = vec[b + O_TRAJ + 1];
    inter[i * 2] = vec[b + O_INTER];
    inter[i * 2 + 1] = vec[b + O_INTER + 1];
  }
  for (let i = 1; i < N; i++) {
    for (let s = 0; s < 2; s++) {
      if (!pres[i * 2 + s] || !pres[(i - 1) * 2 + s]) continue;
      for (let k = 0; k < HAND; k++) {
        const o = i * 2 * HAND + s * HAND + k;
        vel[o] = shape[o] - shape[o - 2 * HAND];
      }
    }
  }
  let norm = 0;
  for (let i = 0; i < shape.length; i++) norm += shape[i] * shape[i];
  let both = 0;
  let c0 = 0;
  let c1 = 0;
  for (let i = 0; i < N; i++) {
    c0 += pres[i * 2];
    c1 += pres[i * 2 + 1];
    if (pres[i * 2] && pres[i * 2 + 1]) both++;
  }
  return { N, vec, shape, vel, pres, traj, inter, norm: Math.sqrt(norm) || 1e-9, bothFrac: both / N, slotCount: [c0, c1] };
}

/* ---------- وضع اليد الواحدة (إذا اختفت إحدى اليدين أو أُخفيت) ----------
   يُنقل شكل اليد المرئية إلى الخانة 0 ويُعاد حساب مسارها، فلا يهم أي خانة التُقطت فيها.
   العينات ذات اليدين تُقارن بنسختين (اليد 0 فقط / اليد 1 فقط) ويُؤخذ الأقرب. */
function singleViewVec(vec, s, fill) {
  const n = vec.length / FRAME_DIMS;
  const out = new Array(vec.length).fill(0);
  const bothAt = (b) => vec[b + O_PRES] > 0.5 && vec[b + O_PRES + 1] > 0.5;
  const ix0 = bothAt(0) ? vec[O_INTER] : 0;
  const iy0 = bothAt(0) ? vec[O_INTER + 1] : 0;
  let lastX = 0;
  let lastY = 0;
  for (let i = 0; i < n; i++) {
    const b = i * FRAME_DIMS;
    const has = [vec[b + O_PRES] > 0.5, vec[b + O_PRES + 1] > 0.5];
    let use = s;
    if (!has[s]) use = fill && has[1 - s] ? 1 - s : -1;
    if (use < 0) {
      out[b + O_TRAJ] = lastX;
      out[b + O_TRAJ + 1] = lastY;
      continue;
    }
    for (let k = 0; k < HAND; k++) out[b + k] = vec[b + use * HAND + k];
    out[b + O_PRES] = 1;
    const sg = use === 0 ? -1 : 1;
    const both = has[0] && has[1];
    lastX = vec[b + O_TRAJ] + (sg * ((both ? vec[b + O_INTER] : 0) - ix0)) / 2;
    lastY = vec[b + O_TRAJ + 1] + (sg * ((both ? vec[b + O_INTER + 1] : 0) - iy0)) / 2;
    out[b + O_TRAJ] = lastX;
    out[b + O_TRAJ + 1] = lastY;
  }
  return out;
}

function getViews(p) {
  if (!p.views) {
    p.views = [0, 1].map((s) => prepare(singleViewVec(p.vec, s, false))).filter((v) => v.slotCount[0] >= 3);
  }
  return p.views;
}

// أقرب مسافة (عادية أو بيد واحدة) مع نوعها
function bestDist(q, q1, p, fn) {
  let best = fn(q, p);
  let via = "normal";
  if (q1) {
    const pen = p.bothFrac >= 0.3 ? CONFIG.SINGLE_HAND_PENALTY : 0;
    for (const v of getViews(p)) {
      const d = fn(q1, v) + pen;
      if (d < best) {
        best = d;
        via = "single";
      }
    }
  }
  return { d: best, via };
}

function getPrepared(vec) {
  let p = prepCache.get(vec);
  if (!p) {
    p = prepare(vec);
    prepCache.set(vec, p);
  }
  return p;
}

function rmsPair(A, i, sa, B, j, sb) {
  const ao = i * 2 * HAND + sa * HAND;
  const bo = j * 2 * HAND + sb * HAND;
  let ss = 0;
  let vv = 0;
  for (let k = 0; k < HAND; k++) {
    const d = A.shape[ao + k] - B.shape[bo + k];
    ss += d * d;
    const e = A.vel[ao + k] - B.vel[bo + k];
    vv += e * e;
  }
  return [Math.sqrt(ss / HAND), Math.sqrt(vv / HAND)];
}

// تكلفة إطار واحد. إذا ظهرت يد واحدة في أحد الطرفين تُقارن بأقرب يد في الطرف الآخر بغض النظر عن الخانة
function frameCost(A, i, B, j) {
  const a0 = A.pres[i * 2];
  const a1 = A.pres[i * 2 + 1];
  const b0 = B.pres[j * 2];
  const b1 = B.pres[j * 2 + 1];
  const na = a0 + a1;
  const nb = b0 + b1;
  if (na === 0 && nb === 0) return 0;
  let shapeC = 0;
  let velC = 0;
  let trajC = 0;
  let interC = 0;
  const t0 = A.traj[i * 2] - B.traj[j * 2];
  const t1 = A.traj[i * 2 + 1] - B.traj[j * 2 + 1];
  const trajD = Math.sqrt((t0 * t0 + t1 * t1) / 2);
  if (na === 0 || nb === 0) {
    shapeC = CONFIG.MISSING_HAND_PENALTY; // يدان/يد في طرف ولا شيء في الطرف الآخر
    trajC = trajD;
  } else if (na === 2 && nb === 2) {
    const r0 = rmsPair(A, i, 0, B, j, 0);
    const r1 = rmsPair(A, i, 1, B, j, 1);
    shapeC = (r0[0] + r1[0]) / 2;
    velC = (r0[1] + r1[1]) / 2;
    trajC = trajD;
    const q0 = A.inter[i * 2] - B.inter[j * 2];
    const q1 = A.inter[i * 2 + 1] - B.inter[j * 2 + 1];
    interC = Math.sqrt((q0 * q0 + q1 * q1) / 2);
  } else {
    let best = null;
    for (let sa = 0; sa < 2; sa++) {
      if (!A.pres[i * 2 + sa]) continue;
      for (let sb = 0; sb < 2; sb++) {
        if (!B.pres[j * 2 + sb]) continue;
        const r = rmsPair(A, i, sa, B, j, sb);
        if (!best || r[0] < best[0]) best = r;
      }
    }
    shapeC = best[0] + (na !== nb ? CONFIG.PARTIAL_HAND_PENALTY : 0);
    velC = best[1];
    if (na === 1 && nb === 1) trajC = trajD; // مركز اليد المنفردة = معصمها
  }
  const ws = CONFIG.W_SHAPE;
  const wv = CONFIG.W_VELOCITY;
  const wt = CONFIG.W_TRAJECTORY;
  const wi = CONFIG.W_INTERHAND;
  return (ws * shapeC + wv * velC + wt * trajC + wi * interC) / (ws + wv + wt + wi);
}

function alignedDist(A, B) {
  let s = 0;
  for (let i = 0; i < A.N; i++) s += frameCost(A, i, B, i);
  return s / A.N;
}

function dtwDist(A, B) {
  const N = A.N;
  const band = CONFIG.DTW_BAND;
  const INF = 1e9;
  const D = new Float32Array(N * N).fill(INF);
  const L = new Float32Array(N * N);
  for (let i = 0; i < N; i++) {
    const j0 = Math.max(0, i - band);
    const j1 = Math.min(N - 1, i + band);
    for (let j = j0; j <= j1; j++) {
      const c = frameCost(A, i, B, j);
      if (i === 0 && j === 0) {
        D[0] = c;
        L[0] = 1;
        continue;
      }
      let best = INF;
      let bl = 0;
      if (i > 0 && D[(i - 1) * N + j] < best) { best = D[(i - 1) * N + j]; bl = L[(i - 1) * N + j]; }
      if (j > 0 && D[i * N + j - 1] < best) { best = D[i * N + j - 1]; bl = L[i * N + j - 1]; }
      if (i > 0 && j > 0 && D[(i - 1) * N + j - 1] < best) { best = D[(i - 1) * N + j - 1]; bl = L[(i - 1) * N + j - 1]; }
      D[i * N + j] = c + best;
      L[i * N + j] = bl + 1;
    }
  }
  return D[N * N - 1] / (L[N * N - 1] || 1);
}

function cosDist(A, B) {
  let dot = 0;
  for (let k = 0; k < A.shape.length; k++) dot += A.shape[k] * B.shape[k];
  return Math.max(0, 1 - dot / (A.norm * B.norm));
}

function hybridDist(A, B) {
  const cw = CONFIG.COSINE_WEIGHT;
  return (1 - cw) * dtwDist(A, B) + cw * cosDist(A, B) * CONFIG.COSINE_SCALE;
}

/* ---------- المصنِّف: k-NN موزون + فحص الفارق ---------- */

export function classify(vec, signs, settings) {
  if (vec.length !== vecLen()) return null;
  const q = prepare(vec);
  let q1 = null;
  if (q.bothFrac < CONFIG.SINGLE_MODE_BOTH_MAX) {
    const dom = q.slotCount[1] > q.slotCount[0] ? 1 : 0;
    q1 = prepare(singleViewVec(vec, dom, true));
  }
  const gate = settings.handMode !== false;
  const qStats = {
    slotFrac: [q.slotCount[0] / q.N, q.slotCount[1] / q.N],
    bothFrac: q.bothFrac,
    anyFrac: (q.slotCount[0] + q.slotCount[1] - q.bothFrac * q.N) / q.N
  };
  // حركة كل يد (متوسط تغيّر الشكل بين الإطارات): اليدان «نشطتان» فقط إذا تحركتا معاً، فلا تُعدّ يد ساكنة إشارةً بيدين
  const motion = [0, 0];
  for (let sl = 0; sl < 2; sl++) {
    let sum = 0;
    let cnt = 0;
    for (let i = 1; i < q.N; i++) {
      if (!q.pres[i * 2 + sl] || !q.pres[(i - 1) * 2 + sl]) continue;
      let m = 0;
      for (let k = 0; k < HAND; k++) m += Math.abs(q.vel[i * 2 * HAND + sl * HAND + k]);
      sum += m / HAND;
      cnt++;
    }
    motion[sl] = cnt ? sum / cnt : 0;
  }
  const mx = Math.max(motion[0], motion[1]);
  const mn = Math.min(motion[0], motion[1]);
  qStats.slotMotion = motion;
  qStats.bothActive = q.bothFrac >= (CONFIG.BOTH_FRAC_THRESHOLD || 0.55) && mx > 0 && mn / mx >= (CONFIG.BOTH_ACTIVE_RATIO || 0.35);
  const penW = isFinite(settings.handPenalty) ? settings.handPenalty : CONFIG.HAND_PENALTY;
  const cands = [];
  for (const s of signs) {
    const list = [];
    const exp = gate ? expectedHand(s, settings) : null;
    const pen = exp ? penW * handMismatch(exp, qStats, settings) + roleBias(exp, qStats, penW) : 0;
    for (const sample of s.samples) {
      if (sample.length !== vec.length) continue;
      const p = getPrepared(sample);
      list.push({ sign: s, p, cheap: bestDist(q, q1, p, alignedDist).d });
    }
    if (list.length > CONFIG.PREFILTER_PER_SIGN) {
      list.sort((a, b) => a.cheap - b.cheap);
      list.length = CONFIG.PREFILTER_PER_SIGN;
    }
    for (const c of list) {
      const r = bestDist(q, q1, c.p, hybridDist);
      c.d = Math.max(0, r.d + pen);
      c.pen = pen;
      c.via = r.via;
      cands.push(c);
    }
  }
  if (!cands.length) return null;
  cands.sort((a, b) => a.d - b.d);

  const nearest = new Map();
  for (const c of cands) if (!nearest.has(c.sign.id)) nearest.set(c.sign.id, { sign: c.sign, d: c.d });
  const ranking = Array.from(nearest.values()).sort((a, b) => a.d - b.d);

  const votes = new Map();
  const wd = new Map();
  for (const c of cands.slice(0, CONFIG.K_NEIGHBORS)) {
    const w = 1 / (c.d + 0.02);
    votes.set(c.sign.id, (votes.get(c.sign.id) || 0) + w);
    wd.set(c.sign.id, (wd.get(c.sign.id) || 0) + w * c.d);
  }
  let winId = null;
  let winVote = -1;
  votes.forEach((v, id) => { if (v > winVote) { winVote = v; winId = id; } });
  const sign = signs.find((s) => s.id === winId);
  const dist = wd.get(winId) / winVote;
  const winNearest = nearest.get(winId).d;
  const second = ranking.find((r) => r.sign.id !== winId) || null;
  const pairs = new Set(settings.pairs || []);
  const isPair = second && pairs.has(pairKey(String(winId), String(second.sign.id)));
  const extra = isPair ? (isFinite(settings.pairMargin) ? settings.pairMargin : CONFIG.PAIR_EXTRA_MARGIN) : 0;
  const marginOk = !second || second.d >= winNearest * (1 + (settings.marginPct + extra) / 100);

  let reason = null;
  if (dist > settings.threshold) reason = "over";
  else if (!marginOk) reason = "margin";
  const via = (cands.find((c) => c.sign.id === winId) || {}).via || "normal";
  const winCand = cands.find((c) => c.sign.id === winId) || {};
  return { sign, dist, ranking, second, accepted: !reason, reason, via, pairGuard: !!isPair, handPenalty: winCand.pen || 0, qStats };
}

/* ---------- جودة الاكتشاف في فيديو (counts = عدد الأيدي المكتشفة في كل إطار مقروء) ---------- */

export function detectionStats(counts) {
  const first = counts.findIndex((c) => c > 0);
  if (first < 0) return { span: 0, withHand: 0, two: 0, flicker: 1, poor: true };
  let last = counts.length - 1;
  while (last > first && counts[last] === 0) last--;
  const span = last - first + 1;
  let withHand = 0;
  let two = 0;
  let changes = 0;
  for (let i = first; i <= last; i++) {
    if (counts[i] > 0) withHand++;
    if (counts[i] > 1) two++;
    if (i > first && counts[i] !== counts[i - 1]) changes++;
  }
  const flicker = changes / span;
  return { span, withHand, two, flicker, poor: withHand < 8 || flicker > CONFIG.FLICKER_WARN };
}

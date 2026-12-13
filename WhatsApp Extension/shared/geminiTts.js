/**
 * geminiTts.js
 * نطق عربي عبر Gemini TTS (صوت عصبي من الإنترنت). مفيش حاجة لازم تتثبت على الجهاز.
 *
 * الاستخدام:
 *   import { speakWithGemini, stopGeminiSpeech, describeTtsError } from "./geminiTts.js";
 *   await speakWithGemini("مرحبا كيف حالك", { key: "...", rate: 1 });
 *   stopGeminiSpeech();
 *
 * speakWithGemini بترجّع Promise بيتحل لما الصوت يخلص، وبترمي GeminiTtsError (فيه .code) لو فشلت.
 */

const BASE_URL = "https://generativelanguage.googleapis.com/v1beta/models/";
const MODELS = ["gemini-3.5-flash-lite-preview-tts", "gemini-3.1-flash-tts-preview", "gemini-3.8-flash-tts"];
const DEFAULT_VOICE = "Kore";
const REQUEST_TIMEOUT_MS = 20000;
const MAX_CHARS = 800;
const CACHE_LIMIT = 40;

export class GeminiTtsError extends Error {
  constructor(code, message, status) {
    super(message || code);
    this.name = "GeminiTtsError";
    this.code = code;
    this.status = status || 0;
  }
}

const MESSAGES = {
  NO_KEY: "مفتاح Gemini غير موجود. أضفه من الإعدادات.",
  AUTH: "مفتاح Gemini مرفوض. راجع المفتاح في الإعدادات.",
  QUOTA: "تم تجاوز الحد المجاني لـ Gemini. انتظر دقيقة ثم جرّب مرة أخرى.",
  NOT_FOUND: "نماذج الصوت غير متاحة لهذا المفتاح.",
  SERVER: "خدمة Gemini مشغولة الآن. جرّب بعد قليل.",
  BAD_REQUEST: "Gemini رفض طلب الصوت.",
  NO_AUDIO: "Gemini لم يُرجع صوتاً لهذه الجملة. جرّب مرة أخرى.",
  NETWORK: "تعذر الاتصال بـ Gemini. تأكد من الإنترنت.",
  TIMEOUT: "تأخر Gemini في الرد. جرّب مرة أخرى.",
  DECODE: "تعذر تشغيل الصوت القادم من Gemini.",
  BLOCKED: "المتصفح منع تشغيل الصوت تلقائياً. اضغط في أي مكان داخل اللوحة ثم جرّب مرة أخرى.",
  EMPTY: "لا يوجد نص للنطق.",
};

export function describeTtsError(error) {
  if (error && error.code && MESSAGES[error.code]) return MESSAGES[error.code];
  return "تعذر النطق: " + ((error && error.message) || "خطأ غير معروف");
}

let audioCtx = null;
let currentSource = null;
let playToken = 0;
let goodModel = null;
const cache = new Map();

function getContext() {
  if (!audioCtx) {
    const Ctx = window.AudioContext || window.webkitAudioContext;
    audioCtx = new Ctx();
  }
  return audioCtx;
}

export function unlockAudio() {
  try {
    const ctx = getContext();
    if (ctx.state === "suspended") ctx.resume();
  } catch (err) {
    /* مفيش صوت متاح */
  }
}

if (typeof document !== "undefined") {
  document.addEventListener("pointerdown", unlockAudio);
  document.addEventListener("keydown", unlockAudio);
}

function clampRate(rate) {
  const value = Number(rate);
  if (!Number.isFinite(value)) return 1;
  return Math.min(2, Math.max(0.5, value));
}

function base64ToBytes(b64) {
  const bin = atob(b64);
  const bytes = new Uint8Array(bin.length);
  for (let i = 0; i < bin.length; i++) bytes[i] = bin.charCodeAt(i);
  return bytes;
}

function pcm16ToFloat32(b64) {
  const bytes = base64ToBytes(b64);
  const count = bytes.length >> 1;
  const out = new Float32Array(count);
  for (let i = 0; i < count; i++) {
    let value = bytes[2 * i] | (bytes[2 * i + 1] << 8);
    if (value & 0x8000) value -= 0x10000;
    out[i] = value / 32768;
  }
  return out;
}

function fadeEdges(samples, sampleRate) {
  const n = Math.min(Math.floor(sampleRate * 0.012), samples.length >> 1);
  for (let i = 0; i < n; i++) {
    const gain = i / n;
    samples[i] *= gain;
    samples[samples.length - 1 - i] *= gain;
  }
}

async function decodeAudio(mime, b64) {
  if (/pcm|L16/i.test(mime) && !b64.startsWith("UklGR")) {
    const match = /rate=(\d+)/.exec(mime);
    return { samples: pcm16ToFloat32(b64), sampleRate: match ? parseInt(match[1], 10) : 24000 };
  }
  try {
    const bytes = base64ToBytes(b64);
    const decoded = await getContext().decodeAudioData(bytes.buffer);
    return { samples: Float32Array.from(decoded.getChannelData(0)), sampleRate: decoded.sampleRate };
  } catch (err) {
    throw new GeminiTtsError("DECODE");
  }
}

function classifyHttp(status, body) {
  if (status === 401 || status === 403) return new GeminiTtsError("AUTH", null, status);
  if (status === 400 && /api key|API_KEY/i.test(body || "")) return new GeminiTtsError("AUTH", null, status);
  if (status === 404) return new GeminiTtsError("NOT_FOUND", null, status);
  if (status === 429) return new GeminiTtsError("QUOTA", null, status);
  if (status >= 500) return new GeminiTtsError("SERVER", null, status);
  return new GeminiTtsError("BAD_REQUEST", "HTTP " + status + " " + String(body || "").slice(0, 120), status);
}

async function requestOnce(model, prompt, key, voice) {
  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort(), REQUEST_TIMEOUT_MS);
  let response;
  try {
    response = await fetch(BASE_URL + model + ":generateContent", {
      method: "POST",
      signal: controller.signal,
      headers: { "Content-Type": "application/json", "x-goog-api-key": key },
      body: JSON.stringify({
        contents: [{ parts: [{ text: prompt }] }],
        generationConfig: {
          responseModalities: ["AUDIO"],
          speechConfig: { voiceConfig: { prebuiltVoiceConfig: { voiceName: voice } } },
        },
      }),
    });
  } catch (err) {
    if (err && err.name === "AbortError") throw new GeminiTtsError("TIMEOUT");
    throw new GeminiTtsError("NETWORK");
  } finally {
    clearTimeout(timer);
  }

  if (!response.ok) {
    let body = "";
    try {
      body = await response.text();
    } catch (err) {
      body = "";
    }
    throw classifyHttp(response.status, body);
  }

  let data;
  try {
    data = await response.json();
  } catch (err) {
    throw new GeminiTtsError("NO_AUDIO");
  }

  const candidate = data && data.candidates && data.candidates[0];
  const parts = (candidate && candidate.content && candidate.content.parts) || [];
  const part = parts.find((p) => p.inlineData && p.inlineData.data);
  if (!part) throw new GeminiTtsError("NO_AUDIO");

  return { mime: part.inlineData.mimeType || "", data: part.inlineData.data };
}

async function fetchSpeech(text, key, voice) {
  const cacheKey = voice + "|" + text;
  if (cache.has(cacheKey)) return cache.get(cacheKey);

  let models = MODELS.slice();
  if (goodModel) models = [goodModel].concat(models.filter((m) => m !== goodModel));

  // النموذج ساعات بيفهم النص كأنه سؤال ويرد من غير صوت، فنجرّب صيغة «قل:» ثم النص لوحده
  const prompts = ["Say in a clear, natural voice: " + text, text];
  let lastError = new GeminiTtsError("NO_AUDIO");

  for (const model of models) {
    for (const prompt of prompts) {
      let result;
      try {
        result = await requestOnce(model, prompt, key, voice);
      } catch (err) {
        if (!(err instanceof GeminiTtsError)) throw err;
        lastError = err;
        if (err.code === "AUTH" || err.code === "NETWORK" || err.code === "TIMEOUT") throw err;
        if (err.code === "NOT_FOUND" || err.code === "QUOTA" || err.code === "SERVER") break;
        continue;
      }

      goodModel = model;
      const audio = await decodeAudio(result.mime, result.data);
      fadeEdges(audio.samples, audio.sampleRate);
      cache.set(cacheKey, audio);
      if (cache.size > CACHE_LIMIT) cache.delete(cache.keys().next().value);
      return audio;
    }
  }
  throw lastError;
}

async function ensureRunning(ctx) {
  if (ctx.state === "running") return;
  try {
    await Promise.race([ctx.resume(), new Promise((resolve) => setTimeout(resolve, 1500))]);
  } catch (err) {
    /* هنتأكد من الحالة تحت */
  }
  if (ctx.state !== "running") throw new GeminiTtsError("BLOCKED");
}

async function playSamples(samples, sampleRate, rate) {
  const ctx = getContext();
  await ensureRunning(ctx);

  return new Promise((resolve) => {
    // سكوت 0.35 ثانية في آخر الصوت عشان آخر كلمة ما تتقطعش
    const tail = Math.floor(sampleRate * 0.35);
    const buffer = ctx.createBuffer(1, samples.length + tail, sampleRate);
    buffer.copyToChannel(samples, 0);

    const source = ctx.createBufferSource();
    source.buffer = buffer;
    source.playbackRate.value = clampRate(rate);
    source.connect(ctx.destination);
    source.onended = () => {
      if (currentSource === source) currentSource = null;
      resolve();
    };
    currentSource = source;
    source.start();
  });
}

export function stopGeminiSpeech() {
  playToken += 1;
  if (currentSource) {
    try {
      currentSource.stop();
    } catch (err) {
      /* انتهى بالفعل */
    }
    currentSource = null;
  }
}

export async function speakWithGemini(text, options = {}) {
  const { key = "", voice = DEFAULT_VOICE, rate = 1 } = options;

  const clean = String(text || "").replace(/\s+/g, " ").trim().slice(0, MAX_CHARS);
  if (!clean) throw new GeminiTtsError("EMPTY");
  const apiKey = String(key || "").trim();
  if (!apiKey) throw new GeminiTtsError("NO_KEY");

  stopGeminiSpeech();
  const myToken = playToken;

  const audio = await fetchSpeech(clean, apiKey, voice);
  if (myToken !== playToken) throw new GeminiTtsError("INTERRUPTED");

  await playSamples(audio.samples, audio.sampleRate, rate);
}

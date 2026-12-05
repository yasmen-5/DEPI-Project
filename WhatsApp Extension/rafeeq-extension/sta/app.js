import {
  WINDOW_MS,
  MIN_FRAMES,
  vecLen,
  makeFrame,
  buildSample,
  samplesFromFrames,
  expandVec,
  detectionStats,
  classify as engineClassify
} from "./engine.js";
import { expectedHand, handStats, handMismatch, pairKey, HAND_LABEL } from "./roles.js";

const DB_NAME = "sta_db";
const DB_STORE = "kv";
const DATA_KEY = "signs_v50"; // new key: the old big vocabulary in the browser is ignored
const SETTINGS_KEY = "signToAudioSettings_v1";
const MIN_SAMPLES_READY = 5;
const NO_HAND_RESET_MS = 400;
const NEW_WORD = "__new__";
const SKIP_WORD = "__skip__";
const GENERIC_LABEL = /^(video|vid|clip|img|image|sign|take|sample|ملف|فيديو|مقطع|اشارة|إشارة)$/i;

const $ = (id) => document.getElementById(id);
const el = {
  status: $("status"),
  video: $("video"),
  overlay: $("overlay"),
  countdown: $("countdown"),
  startBtn: $("startBtn"),
  stopBtn: $("stopBtn"),
  wordSelect: $("wordSelect"),
  recordBtn: $("recordBtn"),
  resetWordBtn: $("resetWordBtn"),
  newWordInput: $("newWordInput"),
  addWordBtn: $("addWordBtn"),
  apiKeyInput: $("apiKeyInput"),
  apiKeySave: $("apiKeySave"),
  apiKeyState: $("apiKeyState"),
  apiKeyTest: $("apiKeyTest"),
  voiceSelect: $("voiceSelect"),
  sentenceErr: $("sentenceErr"),
  sampleCounts: $("sampleCounts"),
  exportBtn: $("exportBtn"),
  exportBtn2: $("exportBtn2"),
  importInput: $("importInput"),
  mergeInput: $("mergeInput"),
  currentWord: $("currentWord"),
  wordsList: $("wordsList"),
  autoSpeak: $("autoSpeak"),
  speakBtn: $("speakBtn"),
  clearBtn: $("clearBtn"),
  sentenceOut: $("sentenceOut"),
  altOut: $("altOut"),
  meterFill: $("meterFill"),
  meterMark: $("meterMark"),
  meterText: $("meterText"),
  rankList: $("rankList"),
  thresholdRange: $("thresholdRange"),
  thresholdValue: $("thresholdValue"),
  marginRange: $("marginRange"),
  marginValue: $("marginValue"),
  testMode: $("testMode"),
  resetCalibBtn: $("resetCalibBtn"),
  dropzone: $("dropzone"),
  videoInput: $("videoInput"),
  mirrorAug: $("mirrorAug"),
  augLevel: $("augLevel"),
  importList: $("importList"),
  processBtn: $("processBtn"),
  clearImportBtn: $("clearImportBtn"),
  importSummary: $("importSummary"),
  importVideo: $("importVideo")
};

let mpModule = null;
let vision = null;
let handLandmarker = null;
let importLandmarker = null;
let imageLandmarker = null;
let drawing = null;
let stream = null;
let rafId = null;
let lastVideoTime = -1;
let signsData = { version: 3, signs: [] };
let buffer = [];
let lastHandTime = 0;
let recording = false;
let busy = false;
let importing = false;
let candidateId = null;
let candidateCount = 0;
let missCount = 0;
let lockedId = null;
let lastRecogTime = 0;
let words = [];
let lastWordTime = 0;
let history = [];
let droppedOldSamples = 0;
let phantomsPurged = 0;
let cleanedOld = false;

let importItems = [];
let importCounter = 0;
const settings = {
  threshold: CONFIG.MATCH_THRESHOLD, marginPct: CONFIG.MARGIN_PERCENT, augLevel: CONFIG.DEFAULT_AUGMENT, mirror: true,
  // أدوار اليدين
  handMode: true, dominant: "right", swapHands: false, handPenalty: CONFIG.HAND_PENALTY, pairMargin: CONFIG.PAIR_EXTRA_MARGIN, pairs: null
};
let liveHands = [false, false];
let lastQuery = null;           // آخر نتيجة تعرّف { vec, res, t } لزر التصحيح
const confusion = new Map();    // pairKey -> عدد مرات الرفض بسبب التقارب
const uiHooks = [];             // دوال تُستدعى عند تغيّر البيانات/النتيجة (تستعملها handui.js)
const notify = (what) => uiHooks.forEach((fn) => { try { fn(what); } catch (e) { console.error(e); } });

const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
const clamp = (v, a, b) => Math.min(b, Math.max(a, v));

function setStatus(msg, type) {
  el.status.textContent = msg;
  el.status.className = "status" + (type ? " " + type : "");
}

/* ---------- التخزين: IndexedDB (مساحة كبيرة، تتّسع لمجموعات بيانات كبيرة) ---------- */

function openDb() {
  return new Promise((resolve, reject) => {
    const req = indexedDB.open(DB_NAME, 1);
    req.onupgradeneeded = () => req.result.createObjectStore(DB_STORE);
    req.onsuccess = () => resolve(req.result);
    req.onerror = () => reject(req.error);
  });
}

async function idbGet(key) {
  const db = await openDb();
  return new Promise((resolve, reject) => {
    const rq = db.transaction(DB_STORE, "readonly").objectStore(DB_STORE).get(key);
    rq.onsuccess = () => resolve(rq.result);
    rq.onerror = () => reject(rq.error);
  });
}

async function idbSet(key, value) {
  const db = await openDb();
  return new Promise((resolve, reject) => {
    const tx = db.transaction(DB_STORE, "readwrite");
    tx.objectStore(DB_STORE).put(value, key);
    tx.oncomplete = () => resolve();
    tx.onerror = () => reject(tx.error);
  });
}

let saveChain = Promise.resolve();
function saveData() {
  saveChain = saveChain
    .then(() => idbSet(DATA_KEY, signsData))
    .catch((e) => {
      console.error(e);
      setStatus("تعذر الحفظ في قاعدة بيانات المتصفح. نزّل نسخة signs.json احتياطية.", "error");
    });
  return saveChain;
}

/* ---------- البيانات (الإشارات) ---------- */

// يُبقي العينات المتوافقة مع الصيغة الحالية فقط ويحوّلها إلى Float32Array
function sanitizeData(data) {
  let dropped = 0;
  data.signs.forEach((s) => {
    if (!Array.isArray(s.samples)) s.samples = [];
    const before = s.samples.length;
    s.samples = s.samples
      .filter((v) => v && v.length === vecLen())
      .map((v) => (v instanceof Float32Array ? v : Float32Array.from(v)));
    dropped += before - s.samples.length;
  });
  return dropped;
}

// كلمة «شبحية» = بلا أي عينة ولا تسجيل شخصي ولم يُضفها المستخدم بنفسه: تُحذف حتى لا تلوّث المفردات
function purgePhantoms(data) {
  const before = data.signs.length;
  data.signs = data.signs.filter((s) => s.samples.length > 0 || (s.userRecs || 0) > 0 || s.custom);
  return before - data.signs.length;
}

async function loadData() {
  try {
    const saved = await idbGet(DATA_KEY);
    if (saved && Array.isArray(saved.signs) && (saved.signs.length || saved.clean)) {
      droppedOldSamples += sanitizeData(saved);
      let migrated = false;
      try { migrated = !!(await idbGet("clean_v2_done")); } catch (e) { /* ignore */ }
      if (!migrated) {
        saved.signs.forEach((x) => {
          if ((x.starterN || 0) > 0) { x.samples.splice(0, x.starterN); x.starterN = 0; }
          if (!(x.userRecs > 0)) x.samples = [];
        });
        saved.ghDone = [];
        saved.clean = true;
        try { await idbSet("clean_v2_done", true); } catch (e) { /* ignore */ }
        cleanedOld = true;
      }
      phantomsPurged += purgePhantoms(saved);
      signsData = saved;
      if (phantomsPurged || cleanedOld) saveData();
      return;
    }
  } catch (e) {
    console.warn("IndexedDB unreadable, starting empty", e);
  }
  signsData = { version: 3, clean: true, ghDone: [], signs: [] };
}

function populateSelect() {
  const prev = el.wordSelect.value;
  el.wordSelect.innerHTML = "";
  signsData.signs.forEach((s) => {
    const opt = document.createElement("option");
    opt.value = s.id;
    opt.textContent = s.arabic;
    el.wordSelect.appendChild(opt);
  });
  if (prev && signsData.signs.some((s) => s.id === prev)) el.wordSelect.value = prev;
}

function refreshSetupBanner() {
  const b = document.getElementById("setupBanner");
  if (b) b.classList.toggle("hidden", signsData.signs.some((x) => x.samples.length > 0));
}

function renderCounts() {
  refreshSetupBanner();
  el.sampleCounts.innerHTML = "";
  signsData.signs.forEach((s) => {
    const li = document.createElement("li");
    if (s.samples.length >= MIN_SAMPLES_READY) li.className = "ready";
    li.dataset.recs = String(s.userRecs || 0);
    const name = document.createElement("span");
    name.textContent = s.arabic;
    const n = document.createElement("span");
    n.className = "n";
    n.textContent = s.samples.length;
    li.appendChild(name);
    li.appendChild(n);
    const personal = (s.userRecs || 0) >= PERSONAL_RECS;
    const starter = (s.starterN || 0) > 0;
    if (personal || starter) {
      const tag = document.createElement("span");
      tag.className = "tag" + (personal ? " me" : "");
      tag.textContent = personal ? "عليك ✓" : "جاهز";
      tag.title = personal ? "مدرَّبة على تسجيلاتك" : "عينات جاهزة من شخص آخر، سجّل مرتين لتتدرب عليك";
      li.appendChild(tag);
    }
    el.sampleCounts.appendChild(li);
  });
  notify("data");
}

function currentSign() {
  return signsData.signs.find((s) => s.id === el.wordSelect.value) || null;
}

// source "starter" = ready-made samples from datasets/ (another signer): they sit at the front and are
// dropped as soon as the word has PERSONAL_RECS recordings from the actual user ("trained on you").
const PERSONAL_RECS = CONFIG.PERSONAL_RECORDINGS || 2;

function addSamples(sign, vecs, source = "user") {
  const arr = vecs.map((v) => (v instanceof Float32Array ? v : Float32Array.from(v)));
  if (source === "starter") {
    if ((sign.userRecs || 0) >= PERSONAL_RECS) return false; // already personalised: keep only the user's own
    sign.samples.unshift(...arr);
    sign.starterN = (sign.starterN || 0) + arr.length;
  } else {
    arr.forEach((v) => sign.samples.push(v));
    sign.userRecs = (sign.userRecs || 0) + 1;
    if ((sign.starterN || 0) > 0 && sign.userRecs >= PERSONAL_RECS) {
      sign.samples.splice(0, sign.starterN);
      sign.starterN = 0;
    }
  }
  while (sign.samples.length > CONFIG.MAX_SAMPLES_PER_SIGN) {
    if ((sign.starterN || 0) > 0) {
      sign.samples.splice(sign.starterN - 1, 1); // أقدم عينة جاهزة
      sign.starterN--;
    } else {
      sign.samples.shift();
    }
  }
  return true;
}

/* ---------- الإعدادات والمعايرة ---------- */

function loadSettings() {
  try {
    const s = JSON.parse(localStorage.getItem(SETTINGS_KEY));
    if (s && isFinite(s.threshold)) settings.threshold = s.threshold;
    if (s && isFinite(s.marginPct)) settings.marginPct = s.marginPct;
    if (s && typeof s.augLevel === "string" && (s.augLevel === "off" || CONFIG.AUGMENT_LEVELS[s.augLevel])) settings.augLevel = s.augLevel;
    if (s && typeof s.mirror === "boolean") settings.mirror = s.mirror;
    if (s && typeof s.handMode === "boolean") settings.handMode = s.handMode;
    if (s && (s.dominant === "left" || s.dominant === "right")) settings.dominant = s.dominant;
    if (s && typeof s.swapHands === "boolean") settings.swapHands = s.swapHands;
    if (s && isFinite(s.handPenalty)) settings.handPenalty = s.handPenalty;
    if (s && isFinite(s.pairMargin)) settings.pairMargin = s.pairMargin;
    if (s && Array.isArray(s.pairs)) settings.pairs = s.pairs.filter((x) => typeof x === "string");
  } catch (e) { /* ignore */ }
  if (!Array.isArray(settings.pairs)) settings.pairs = (CONFIG.DEFAULT_PAIRS || []).map((p) => pairKey(p[0], p[1]));
}

function saveSettings() {
  try { localStorage.setItem(SETTINGS_KEY, JSON.stringify(settings)); } catch (e) { /* ignore */ }
}

function syncCalibUI() {
  el.thresholdRange.value = settings.threshold;
  el.thresholdValue.textContent = settings.threshold.toFixed(2);
  el.marginRange.value = settings.marginPct;
  el.marginValue.textContent = settings.marginPct + "%";
  el.meterMark.style.right = clamp(1 - settings.threshold / CONFIG.SIM_MAX_DISTANCE, 0, 1) * 100 + "%";
  el.augLevel.value = settings.augLevel;
  el.mirrorAug.checked = settings.mirror;
}

/* ---------- شريط التشابه ---------- */

function classify(vec) {
  return engineClassify(vec, signsData.signs.filter((s) => s.samples.length > 0), settings);
}

function resetMeter() {
  el.meterFill.style.width = "0%";
  el.meterFill.classList.remove("ok");
  el.meterText.textContent = "—";
  el.rankList.innerHTML = "";
}

function showResult(res) {
  const sim = clamp(1 - res.dist / CONFIG.SIM_MAX_DISTANCE, 0, 1);
  el.meterFill.style.width = Math.round(sim * 100) + "%";
  el.meterFill.classList.toggle("ok", res.accepted);
  let t = "«" + res.sign.arabic + "» تشابه " + Math.round(sim * 100) + "% (مسافة " + res.dist.toFixed(2) + ")";
  if (res.reason === "over") t += " — مرفوض: أبعد من حدّ المطابقة";
  else if (res.reason === "margin") t += " — مرفوض: قريبة أيضاً من «" + res.second.sign.arabic + "»";
  else t += " — مقبول";
  if (res.via === "single") t += " (مطابقة باليد المرئية فقط)";
  if (res.handPenalty > 0.005) t += " • عقوبة اليد " + res.handPenalty.toFixed(2);
  else if (res.handPenalty < -0.005) t += " • أفضلية اليدين " + Math.abs(res.handPenalty).toFixed(2);
  if (res.pairGuard) t += " • زوج مختلط: فارق أمان أشدّ";
  el.meterText.textContent = t;
  el.rankList.innerHTML = "";
  res.ranking.slice(0, 3).forEach((r, i) => {
    const span = document.createElement("span");
    if (i === 0) span.className = "top";
    span.textContent = r.sign.arabic + " " + r.d.toFixed(2);
    el.rankList.appendChild(span);
  });
}

/* ---------- MediaPipe ---------- */

async function loadMediaPipe() {
  if (mpModule) return mpModule;
  try {
    mpModule = await import(CONFIG.MODULE_URL);
    vision = await mpModule.FilesetResolver.forVisionTasks(CONFIG.WASM_PATH);
  } catch (e) {
    mpModule = null;
    throw new Error("ملفات MediaPipe ناقصة داخل الإضافة (مجلد vendor/mediapipe). شغّل setup.bat (ويندوز) أو setup.sh (ماك/لينكس) مرة واحدة ثم أعد تحميل الإضافة.");
  }
  return mpModule;
}

let modelUrlCache = null;
// يجرّب المسار المحلي أولاً (models/hand_landmarker.task)، وإن لم يوجد (404) يحمّله من خادم Google الرسمي
async function resolveModelPath() {
  if (modelUrlCache) return modelUrlCache;
  const list = [CONFIG.HAND_MODEL_PATH].concat(CONFIG.HAND_MODEL_FALLBACKS || []);
  for (let i = 0; i < list.length; i++) {
    try {
      const r = await fetch(list[i]);
      if (!r.ok) throw new Error("HTTP " + r.status);
      const blob = await r.blob();
      if (blob.size < 100000) throw new Error("ملف صغير جداً");
      modelUrlCache = URL.createObjectURL(blob);
      if (i > 0) setStatus("تعذّر تحميل النموذج من خادم Google، استُعملت النسخة المحلية.", "ok");
      return modelUrlCache;
    } catch (e) {
      console.warn("model source failed:", list[i], e);
    }
  }
  throw new Error("تعذر تحميل نموذج اليد (hand_landmarker.task) من أي مصدر. تأكد من الإنترنت.");
}

async function createLandmarker(mode, conf) {
  const mod = await loadMediaPipe();
  const modelPath = await resolveModelPath();
  const make = (delegate) =>
    mod.HandLandmarker.createFromOptions(vision, {
      baseOptions: { modelAssetPath: modelPath, delegate },
      runningMode: mode,
      numHands: CONFIG.NUM_HANDS,
      minHandDetectionConfidence: conf,
      minHandPresenceConfidence: conf,
      minTrackingConfidence: conf
    });
  try {
    return await make("GPU");
  } catch (e) {
    console.warn("GPU failed, using CPU", e);
    return await make("CPU");
  }
}

async function loadHandModel() {
  if (handLandmarker) return;
  setStatus("جاري تحميل نموذج تتبع اليد (يحتاج إنترنت أول مرة)...");
  handLandmarker = await createLandmarker("VIDEO", CONFIG.HAND_CONF_LIVE);
  drawing = {
    utils: new mpModule.DrawingUtils(el.overlay.getContext("2d")),
    connections: mpModule.HandLandmarker.HAND_CONNECTIONS
  };
}

/* ---------- الكاميرا ---------- */

async function startCamera() {
  el.startBtn.disabled = true;
  try {
    await loadHandModel();
    setStatus("جاري فتح الكاميرا...");
    stream = await navigator.mediaDevices.getUserMedia({
      video: { width: { ideal: 640 }, height: { ideal: 480 }, facingMode: "user" },
      audio: false
    });
    el.video.srcObject = stream;
    await el.video.play();
    el.overlay.width = el.video.videoWidth;
    el.overlay.height = el.video.videoHeight;
    el.stopBtn.disabled = false;
    el.recordBtn.disabled = false;
    lastVideoTime = -1;
    buffer = [];
    setStatus("الكاميرا تعمل. ضع يدك (أو يديك) أمامها.", "ok");
    loop();
  } catch (e) {
    console.error(e);
    el.startBtn.disabled = false;
    if (stream) stopCamera(true);
    if (e && e.name === "NotAllowedError") {
      setStatus("تم رفض إذن الكاميرا. اضغط على أيقونة القفل بجانب العنوان، اختر الكاميرا: سماح، ثم أعد تحميل الصفحة.", "error");
    } else if (e && e.name === "NotFoundError") {
      setStatus("لم يتم العثور على كاميرا في الجهاز.", "error");
    } else if (e && e.name === "NotReadableError") {
      setStatus("الكاميرا مستخدمة في برنامج آخر (Zoom/Teams...). أغلقه وحاول مرة ثانية.", "error");
    } else {
      setStatus("خطأ: " + (e && e.message ? e.message : e) + " (افتح F12 ثم Console للتفاصيل)", "error");
    }
  }
}

function stopCamera(silent) {
  if (rafId) cancelAnimationFrame(rafId);
  rafId = null;
  if (stream) stream.getTracks().forEach((t) => t.stop());
  stream = null;
  el.video.srcObject = null;
  const ctx = el.overlay.getContext("2d");
  ctx.clearRect(0, 0, el.overlay.width, el.overlay.height);
  buffer = [];
  candidateId = null;
  candidateCount = 0;
  lockedId = null;
  el.currentWord.textContent = "—";
  resetMeter();
  el.startBtn.disabled = false;
  el.stopBtn.disabled = true;
  el.recordBtn.disabled = true;
  if (!silent) setStatus("تم إيقاف الكاميرا.");
}

function loop() {
  if (!stream) return;
  if (el.video.readyState >= 2 && el.video.currentTime !== lastVideoTime) {
    lastVideoTime = el.video.currentTime;
    const now = performance.now();
    let result = null;
    try {
      result = handLandmarker.detectForVideo(el.video, now);
    } catch (e) {
      console.error(e);
    }
    if (result) processResult(result, now);
  }
  rafId = requestAnimationFrame(loop);
}

function processResult(result, now) {
  const ctx = el.overlay.getContext("2d");
  ctx.clearRect(0, 0, el.overlay.width, el.overlay.height);

  if (result.landmarks && result.landmarks.length) {
    result.landmarks.forEach((lm) => {
      drawing.utils.drawConnectors(lm, drawing.connections, { color: "#22c55e", lineWidth: 3 });
      drawing.utils.drawLandmarks(lm, { color: "#ef4444", radius: 3 });
    });
    const aspect = el.video.videoWidth / el.video.videoHeight || 1;
    buffer.push(makeFrame(result.landmarks, aspect, now, buffer[buffer.length - 1]));
    liveHands = buffer[buffer.length - 1].h.map(Boolean);
    while (buffer.length && buffer[0].t < now - 2000) buffer.shift();
    lastHandTime = now;
    recognize(now);
  } else {
    liveHands = [false, false];
    if (now - lastHandTime > NO_HAND_RESET_MS) {
      buffer = [];
      candidateId = null;
      candidateCount = 0;
      lockedId = null;
      if (!recording) {
        el.currentWord.textContent = "—";
        resetMeter();
      }
    }
  }

  if (
    words.length &&
    !busy &&
    !recording &&
    el.autoSpeak.checked &&
    Date.now() - lastWordTime > CONFIG.PAUSE_MS_TO_FINISH_SENTENCE
  ) {
    buildAndSpeak();
  }
}

function windowVector(now) {
  return buildSample(buffer.filter((b) => b.t >= now - WINDOW_MS));
}

/* ---------- التسجيل ---------- */

async function recordSample() {
  if (!handLandmarker || !stream || recording) return;
  const sign = currentSign();
  if (!sign) return;
  recording = true;
  el.recordBtn.disabled = true;
  el.countdown.classList.remove("hidden");
  for (let i = 3; i > 0; i--) {
    el.countdown.textContent = i;
    await sleep(1000);
  }
  el.countdown.textContent = "سجّل: " + sign.arabic;
  buffer = [];
  await sleep(WINDOW_MS + 100);
  const vec = windowVector(performance.now());
  el.countdown.classList.add("hidden");
  if (!vec) {
    setStatus("اليد لم تظهر بوضوح أثناء التسجيل. حاول مرة أخرى مع إضاءة أفضل وبقاء اليد داخل الإطار.", "error");
  } else {
    const vecs = expandVec(vec, { mirror: el.mirrorAug.checked, level: el.augLevel.value });
    addSamples(sign, vecs, "user");
    saveData();
    renderCounts();
    let msg = "تم تسجيل عينة للكلمة «" + sign.arabic + "» مع " + (vecs.length - 1) + " تنويعة (العدد الكلي: " + sign.samples.length + ").";
    let kind = "ok";
    const hs = handStats(vec);
    const exp = expectedHand(sign, settings);
    if (exp.hand !== "any" && handMismatch(exp, hs, settings) > 0.5) {
      const rs = settings.swapHands ? 1 : 0;
      const used = hs.bothFrac > 0.5 ? "both" : hs.slotFrac[rs] >= hs.slotFrac[1 - rs] ? "right" : "left";
      msg += " تنبيه: المتوقع «" + HAND_LABEL[exp.hand] + "» لكنك استعملت «" + HAND_LABEL[used] + "». إن كانت إشارتك هكذا غيّر اليد المتوقعة للكلمة من لوحة «اليد المتوقعة».";
      kind = "error";
    }
    setStatus(msg, kind);
    notify("data");
  }
  buffer = [];
  recording = false;
  el.recordBtn.disabled = !stream;
}

// صفحة بيضاء: keepMine=false يمسح كل شيء؛ keepMine=true يمسح الجاهز/المستورد ويُبقي تسجيلاتك الشخصية فقط
async function wipeVocab(keepMine) {
  if (importing || recording) { setStatus("انتظر انتهاء العملية الجارية.", "error"); return false; }
  const msg = keepMine
    ? "سيُحذف كل ما هو جاهز أو مستورد، وتبقى تسجيلاتك الشخصية فقط. متابعة؟"
    : "صفحة بيضاء: سيُحذف كل شيء (كل الكلمات والعينات وتسجيلاتك والأزواج وتعيينات اليد). لا يمكن التراجع إلا من نسخة JSON احتياطية. متابعة؟";
  if (!confirm(msg)) return false;
  const kept = [];
  if (keepMine) {
    signsData.signs.forEach((x) => {
      const mine = x.samples.slice(x.starterN || 0);
      if ((x.userRecs || 0) > 0 && mine.length) kept.push({ id: x.id, arabic: x.arabic, samples: mine, userRecs: x.userRecs, starterN: 0, hand: x.hand, role: x.role, custom: true });
    });
  }
  signsData = { version: 3, clean: true, ghDone: [], signs: kept };
  if (!keepMine) settings.pairs = (CONFIG.DEFAULT_PAIRS || []).map((p) => pairKey(p[0], p[1]));
  saveSettings();
  lastQuery = null;
  confusion.clear();
  buffer = [];
  candidateId = null;
  candidateCount = 0;
  lockedId = null;
  try { localStorage.removeItem("sta_recorded"); } catch (e) { /* ignore */ }
  await saveData();
  populateSelect();
  renderCounts();
  resetMeter();
  el.currentWord.textContent = "—";
  setStatus(keepMine ? "تم المسح. بقيت " + kept.length + " كلمة من تسجيلاتك." : "صفحة بيضاء ✓ لا توجد أي كلمة. ابدأ التدريب من GitHub أو أضف كلماتك وسجّلها.", "ok");
  return true;
}

// يغلق نماذج اليد المؤقتة بين مراحل التدريب حتى لا تتراكم الذاكرة
function releaseLandmarkers() {
  [importLandmarker, imageLandmarker].forEach((l) => { try { if (l) l.close(); } catch (e) { /* ignore */ } });
  importLandmarker = null;
  imageLandmarker = null;
}

function resetWord() {
  const sign = currentSign();
  if (!sign) return;
  if (!confirm("مسح كل عينات الكلمة «" + sign.arabic + "»؟")) return;
  sign.samples = [];
  sign.userRecs = 0;
  sign.starterN = 0;
  saveData();
  renderCounts();
}

function addNewWord() {
  const name = el.newWordInput.value.trim();
  if (!name) {
    setStatus("اكتب اسم الكلمة الجديدة أولاً.", "error");
    el.newWordInput.focus();
    return;
  }
  let sign = matchSign(normLabel(name));
  if (sign) {
    setStatus("الكلمة «" + sign.arabic + "» موجودة بالفعل، تم اختيارها.", "ok");
  } else {
    sign = { id: makeId(name), arabic: name, samples: [], custom: true };
    signsData.signs.push(sign);
    saveData();
    setStatus("تمت إضافة الكلمة «" + name + "». سجّل لها عينات الآن.", "ok");
  }
  populateSelect();
  el.wordSelect.value = sign.id;
  renderCounts();
  el.newWordInput.value = "";
  el.wordSelect.dispatchEvent(new Event("change", { bubbles: true }));
}

/* ---------- تصدير / استيراد signs.json ---------- */

function exportData() {
  const round = (x) => Math.round(x * 1000) / 1000;
  const rows = signsData.signs.map(
    (s) =>
      '    {"id":' + JSON.stringify(s.id) + ',"arabic":' + JSON.stringify(s.arabic) + ',"hand":' + JSON.stringify(s.hand || "auto") + ',"role":' + JSON.stringify(s.role || "auto") + ',"userRecs":' + (s.userRecs || 0) + ',"starterN":' + (s.starterN || 0) + (s.custom ? ',"custom":true' : "") + ',"samples":[' +
      (s.samples.length ? "\n" + s.samples.map((v) => "      [" + Array.from(v, round).join(",") + "]").join(",\n") + "\n    " : "") +
      "]}"
  );
  const text = '{\n  "version": 3,\n  "ghDone": ' + JSON.stringify(signsData.ghDone || []) + ',\n  "pairs": ' + JSON.stringify(settings.pairs || []) + ',\n  "signs": [\n' + rows.join(",\n") + "\n  ]\n}\n";
  const blob = new Blob([text], { type: "application/json" });
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = "signs.json";
  document.body.appendChild(a);
  a.click();
  a.remove();
  URL.revokeObjectURL(url);
}

function readSignsFile(file, onOk) {
  if (!file) return;
  const reader = new FileReader();
  reader.onload = () => {
    try {
      const parsed = JSON.parse(reader.result);
      if (!parsed || !Array.isArray(parsed.signs)) throw new Error("bad format");
      parsed.signs.forEach((s) => {
        if (typeof s.id !== "string" || typeof s.arabic !== "string") throw new Error("bad sign");
      });
      const dropped = sanitizeData(parsed);
      onOk(parsed, dropped);
    } catch (e) {
      setStatus("ملف signs.json غير صالح.", "error");
    }
  };
  reader.readAsText(file);
}

function importData(file) {
  readSignsFile(file, (parsed, dropped) => {
    purgePhantoms(parsed);
    parsed.clean = true;
    signsData = parsed;
    saveData();
    populateSelect();
    renderCounts();
    setStatus(
      dropped
        ? "تم استبدال البيانات، وتم تجاهل " + dropped + " عينة قديمة بصيغة غير متوافقة (أعد تسجيلها)."
        : "تم استبدال البيانات بالملف.",
      dropped ? "error" : "ok"
    );
  });
  el.importInput.value = "";
}

// دمج: يضيف الكلمات الجديدة والعينات إلى ما هو موجود دون حذف شيء
function mergeData(file) {
  readSignsFile(file, (parsed, dropped) => {
    let newWords = 0;
    let added = 0;
    if (Array.isArray(parsed.pairs)) settings.pairs = Array.from(new Set((settings.pairs || []).concat(parsed.pairs.filter((x) => typeof x === "string"))));
    if (Array.isArray(parsed.ghDone)) signsData.ghDone = Array.from(new Set((signsData.ghDone || []).concat(parsed.ghDone)));
    parsed.signs.forEach((s) => {
      if (!s.samples.length) return; // لا تُنشأ كلمات فارغة
      let target = signsData.signs.find((x) => x.id === s.id || normLabel(x.arabic) === normLabel(s.arabic));
      if (!target) {
        target = { id: uniqueId(s.id), arabic: s.arabic, samples: [] };
        signsData.signs.push(target);
        newWords++;
      }
      if ((!target.hand || target.hand === "auto") && s.hand && s.hand !== "auto") target.hand = s.hand;
      if ((!target.role || target.role === "auto") && s.role && s.role !== "auto") target.role = s.role;
      addSamples(target, s.samples, (s.starterN || 0) > 0 ? "starter" : "user");
      if ((s.starterN || 0) === 0 && (s.userRecs || 0) > (target.userRecs || 0)) {
        target.userRecs = s.userRecs; // يحفظ عدد تسجيلاتك الشخصية عند استيراد ملف بياناتك
        if (target.userRecs >= PERSONAL_RECS && (target.starterN || 0) > 0) { target.samples.splice(0, target.starterN); target.starterN = 0; }
      }
      added += s.samples.length;
    });
    saveData();
    saveSettings();
    populateSelect();
    renderCounts();
    notify("data");
    setStatus(
      "تم الدمج: " + newWords + " كلمة جديدة و" + added + " عينة" + (dropped ? " (تم تجاهل " + dropped + " عينة غير متوافقة)" : "") + ".",
      "ok"
    );
  });
  el.mergeInput.value = "";
}

/* ---------- التعرّف المباشر ---------- */

function recognize(now) {
  if (recording || busy || importing) return;
  if (now - lastRecogTime < CONFIG.RECOG_INTERVAL_MS) return;
  lastRecogTime = now;
  const vec = windowVector(now);
  const res = vec ? classify(vec) : null;
  if (!res) {
    candidateId = null;
    candidateCount = 0;
    resetMeter();
    return;
  }
  showResult(res);
  lastQuery = { vec, res, t: Date.now() };
  if (res.reason === "margin" && res.second) {
    const k = pairKey(String(res.sign.id), String(res.second.sign.id));
    confusion.set(k, (confusion.get(k) || 0) + 1);
  }
  notify("result");
  if (res.accepted) {
    missCount = 0;
    el.currentWord.textContent = res.sign.arabic;
    if (res.sign.id === candidateId) candidateCount++;
    else {
      candidateId = res.sign.id;
      candidateCount = 1;
    }
    if (!el.testMode.checked && candidateCount >= CONFIG.HOLD_FRAMES_TO_CONFIRM && lockedId !== res.sign.id) {
      addWord(res.sign);
      lockedId = res.sign.id;
    }
  } else {
    el.currentWord.textContent = "—";
    candidateId = null;
    candidateCount = 0;
    missCount++;
    if (missCount >= CONFIG.UNLOCK_AFTER_MISSES) lockedId = null;
  }
}

function addWord(sign) {
  words.push(sign.arabic);
  lastWordTime = Date.now();
  renderWords();
}

function renderWords() {
  el.wordsList.innerHTML = "";
  words.forEach((w) => {
    const chip = document.createElement("span");
    chip.className = "chip";
    chip.textContent = w;
    el.wordsList.appendChild(chip);
  });
}

/* ---------- استيراد الفيديو: اسم الملف ← الكلمة ---------- */

const AR_MARKS = /[\u064B-\u065F\u0670\u0640]/g;

function normLabel(s) {
  return String(s)
    .toLowerCase()
    .replace(AR_MARKS, "")
    .replace(/[أإآٱ]/g, "ا")
    .replace(/ى/g, "ي")
    .replace(/ة/g, "ه")
    .replace(/[\s_\-.]+/g, " ")
    .trim();
}

// يزيل الأرقام والنسخ من آخر الاسم: ماء_1 ، ماء (2) ، salam-copy ، ana_1_copy 3
function cleanLabel(name) {
  let s = String(name).replace(/[٠-٩]/g, (d) => "٠١٢٣٤٥٦٧٨٩".indexOf(d));
  let prev;
  do {
    prev = s;
    s = s
      .replace(/[\s_\-.]*\(\s*\d+\s*\)\s*$/, "")
      .replace(/[\s_\-.]+(?:copy|نسخة|نسخه)\s*\d*\s*$/i, "")
      .replace(/[\s_\-.]*\d+\s*$/, "");
  } while (s !== prev);
  return s.replace(/[_\-.]+/g, " ").replace(/\s+/g, " ").trim();
}

const cleanFilename = (name) => cleanLabel(name.replace(/\.[^.]+$/, ""));

function matchSign(n) {
  if (!n) return null;
  const compact = n.replace(/ /g, "");
  return signsData.signs.find((s) => normLabel(s.arabic) === n || s.id.toLowerCase() === compact) || null;
}

function matchLabel(label) {
  const n = normLabel(label);
  let sign = matchSign(n);
  if (!sign && n) {
    const hits = n.split(" ").map((t) => (/^\d+$/.test(t) ? null : matchSign(t))).filter(Boolean);
    const uniq = Array.from(new Set(hits.map((h) => h.id)));
    if (uniq.length === 1) sign = hits[0];
  }
  return sign;
}

// الأولوية: تلميح من manifest ← اسم الملف ← اسم المجلد الأب (ماء/1.mp4)
function pickLabel(entry) {
  const cands = [];
  const add = (l) => { if (l && !cands.includes(l)) cands.push(l); };
  if (entry.label) add(cleanLabel(entry.label));
  add(cleanFilename(entry.file.name));
  let parent = "";
  const rel = entry.file.webkitRelativePath;
  if (rel) {
    const p = rel.split("/");
    if (p.length >= 2) parent = cleanLabel(p[p.length - 2]);
  }
  for (const c of cands.concat(parent ? [parent] : [])) {
    const sign = matchLabel(c);
    if (sign) return { label: c, sign };
  }
  const good = cands.find((c) => !GENERIC_LABEL.test(c) && !/^\d+$/.test(c));
  if (good) return { label: good, sign: null };
  return { label: parent, sign: null };
}

function uniqueId(base) {
  let id = base;
  while (signsData.signs.some((s) => s.id === id)) id += "x";
  return id;
}

function makeId(label) {
  const lower = label.toLowerCase();
  if (/^[a-z0-9]+$/.test(lower)) return uniqueId(lower);
  let h = 0;
  for (const ch of label) h = (h * 31 + ch.charCodeAt(0)) >>> 0;
  return uniqueId("w_" + h.toString(36));
}

/* ---------- استيراد الفيديو: القائمة ---------- */

function isImageFile(f) {
  return /\.(jpe?g|png|webp|bmp|gif|avif|heic)$/i.test(f.name) || (f.type && f.type.startsWith("image/"));
}

function isVideoFile(f) {
  if (/\.(jpe?g|png|webp|bmp|gif|avif|heic)$/i.test(f.name)) return false;
  return (f.type && f.type.startsWith("video/")) || /\.(mp4|webm|mov|m4v|ogv|mkv)$/i.test(f.name);
}

const isMediaFile = (f) => isVideoFile(f) || isImageFile(f);

function addEntries(entries) {
  const valid = entries.filter((e) => isMediaFile(e.file));
  if (!valid.length) {
    setStatus("لم يتم العثور على ملفات فيديو أو صور صالحة.", "error");
    return 0;
  }
  let added = 0;
  valid.forEach((entry) => {
    const key = (entry.file.webkitRelativePath || entry.file.name) + "|" + entry.file.size;
    if (importItems.some((i) => i.key === key)) return;
    const { label, sign } = pickLabel(entry);
    importItems.push({
      id: ++importCounter,
      key,
      file: entry.file,
      starter: !!entry.starter,
      choice: sign ? sign.id : label ? NEW_WORD : SKIP_WORD,
      newText: label,
      status: "pending",
      progress: 0,
      msg: "",
      added: 0,
      warn: false,
      ui: null
    });
    added++;
  });
  renderImportList();
  if (added) setStatus("أُضيف " + added + " ملف إلى القائمة. راجع الكلمات ثم اضغط «معالجة الفيديوهات».", "ok");
  return added;
}

const addFiles = (fileList) => addEntries(Array.from(fileList || []).map((file) => ({ file })));


function itemStatusText(item) {
  if (item.status === "processing") return "جاري المعالجة… " + Math.round(item.progress * 100) + "%";
  if (item.status === "done") return item.msg;
  if (item.status === "error") return item.msg || "فشلت المعالجة";
  if (item.choice === SKIP_WORD) return "سيتم تجاهل هذا الملف";
  if (item.choice === NEW_WORD) return "ستُنشأ كلمة جديدة: «" + (item.newText.trim() || "؟") + "»";
  const s = signsData.signs.find((x) => x.id === item.choice);
  return "الكلمة: «" + (s ? s.arabic : "؟") + "»";
}

function updateItemUI(item) {
  if (!item.ui) return;
  item.ui.row.className =
    "import-row" + (item.status === "done" ? " done" : item.status === "error" ? " error" : "") + (item.warn ? " warn" : "");
  item.ui.bar.style.width = Math.round(item.progress * 100) + "%";
  item.ui.status.textContent = itemStatusText(item);
}

function renderImportList() {
  el.importList.innerHTML = "";
  importItems.forEach((item) => {
    const row = document.createElement("div");
    row.className = "import-row";

    const top = document.createElement("div");
    top.className = "ir-top";
    const name = document.createElement("div");
    name.className = "ir-name";
    name.dir = "auto";
    name.textContent = item.file.webkitRelativePath || item.file.name;
    name.title = name.textContent;
    const rm = document.createElement("button");
    rm.className = "ir-remove";
    rm.textContent = "✕";
    rm.setAttribute("aria-label", "إزالة الملف");
    rm.addEventListener("click", () => {
      importItems = importItems.filter((x) => x !== item);
      renderImportList();
    });
    top.appendChild(name);
    top.appendChild(rm);

    const fields = document.createElement("div");
    fields.className = "ir-fields";
    const sel = document.createElement("select");
    signsData.signs.forEach((s) => {
      const o = document.createElement("option");
      o.value = s.id;
      o.textContent = s.arabic;
      sel.appendChild(o);
    });
    const oNew = document.createElement("option");
    oNew.value = NEW_WORD;
    oNew.textContent = "＋ كلمة جديدة…";
    sel.appendChild(oNew);
    const oSkip = document.createElement("option");
    oSkip.value = SKIP_WORD;
    oSkip.textContent = "تجاهل هذا الملف";
    sel.appendChild(oSkip);
    sel.value = item.choice;
    const txt = document.createElement("input");
    txt.type = "text";
    txt.dir = "rtl";
    txt.placeholder = "اكتب الكلمة العربية الجديدة";
    txt.value = item.newText;
    txt.className = item.choice === NEW_WORD ? "" : "hidden";
    sel.addEventListener("change", () => {
      item.choice = sel.value;
      txt.className = item.choice === NEW_WORD ? "" : "hidden";
      if (item.status === "error") item.status = "pending";
      updateItemUI(item);
    });
    txt.addEventListener("input", () => {
      item.newText = txt.value;
      updateItemUI(item);
    });
    fields.appendChild(sel);
    fields.appendChild(txt);

    const prog = document.createElement("div");
    prog.className = "progress";
    const bar = document.createElement("div");
    bar.className = "progress-bar";
    prog.appendChild(bar);
    const status = document.createElement("div");
    status.className = "ir-status";

    row.appendChild(top);
    row.appendChild(fields);
    row.appendChild(prog);
    row.appendChild(status);
    el.importList.appendChild(row);
    item.ui = { row, bar, status, sel, txt, rm };
    updateItemUI(item);
  });
  setImportBusy(importing);
}

function setImportBusy(on) {
  el.processBtn.disabled = on || importItems.length === 0;
  el.clearImportBtn.disabled = on || importItems.length === 0;
  el.dropzone.style.pointerEvents = on ? "none" : "";
  importItems.forEach((it) => {
    if (!it.ui) return;
    it.ui.sel.disabled = on;
    it.ui.txt.disabled = on;
    it.ui.rm.disabled = on;
  });
}

/* ---------- استيراد الفيديو: المعالجة ---------- */

function waitEvent(target, okEvt, ms) {
  return new Promise((resolve, reject) => {
    let timer;
    const clean = () => {
      clearTimeout(timer);
      target.removeEventListener(okEvt, onOk);
      target.removeEventListener("error", onBad);
    };
    const onOk = () => { clean(); resolve(); };
    const onBad = () => { clean(); reject(new Error("تعذر قراءة الفيديو (صيغة غير مدعومة أو ملف تالف)")); };
    target.addEventListener(okEvt, onOk);
    target.addEventListener("error", onBad);
    timer = setTimeout(() => { clean(); reject(new Error("انتهت مهلة قراءة الفيديو")); }, ms);
  });
}

async function seekTo(v, t) {
  if (Math.abs(v.currentTime - t) < 1e-3 && v.readyState >= 2) return;
  const p = waitEvent(v, "seeked", 8000);
  v.currentTime = t;
  await p;
}

async function openVideo(file) {
  const url = URL.createObjectURL(file);
  const v = el.importVideo;
  try {
    v.src = url;
    v.load();
    await waitEvent(v, "loadeddata", 20000);
    if (!isFinite(v.duration)) {
      await seekTo(v, 1e7); // ملفات webm المسجَّلة قد لا تحمل المدة
      if (!isFinite(v.duration)) throw new Error("مدة الفيديو غير معروفة");
    }
    await seekTo(v, 0);
    return { url, duration: v.duration };
  } catch (e) {
    URL.revokeObjectURL(url);
    throw e;
  }
}

// صورة ثابتة = إشارة ثابتة: يُكتشف الإطار مرة واحدة ثم يُكرَّر ليصبح عينة كاملة
const IMAGE_REPEAT = 12;
const IMAGE_GAP_MS = 80;

async function extractImageFrames(item) {
  if (!imageLandmarker) {
    imageLandmarker = await createLandmarker("IMAGE", CONFIG.HAND_CONF_IMPORT);
  }
  const bmp = await createImageBitmap(item.file);
  try {
    const aspect = bmp.width / bmp.height || 1;
    let res = imageLandmarker.detect(bmp);
    let n = res && res.landmarks ? res.landmarks.length : 0;
    item.progress = 0.5;
    updateItemUI(item);
    if (n < 2) {
      const lo = await createLandmarker("IMAGE", Math.min(0.15, CONFIG.HAND_CONF_IMPORT));
      try {
        const r2 = lo.detect(bmp);
        const n2 = r2 && r2.landmarks ? r2.landmarks.length : 0;
        if (n2 > n) { res = r2; n = n2; }
      } finally {
        try { lo.close(); } catch (e) { /* ignore */ }
      }
    }
    item.progress = 1;
    if (!n) return { frames: [], stats: detectionStats([]) };
    const base = makeFrame(res.landmarks, aspect, 0, null);
    const frames = [];
    for (let i = 0; i < IMAGE_REPEAT; i++) frames.push({ t: i * IMAGE_GAP_MS, h: base.h });
    const stats = { span: IMAGE_REPEAT, withHand: IMAGE_REPEAT, two: n > 1 ? IMAGE_REPEAT : 0, flicker: 0, poor: false };
    return { frames, stats };
  } finally {
    if (bmp.close) bmp.close();
  }
}

async function extractFrames(item) {
  if (isImageFile(item.file)) return extractImageFrames(item);
  const v = el.importVideo;
  // tracker جديد لكل فيديو: الطوابع الزمنية تبدأ من 0 ولا تتسرب حالة التتبع من الفيديو السابق
  if (importLandmarker) {
    try { importLandmarker.close(); } catch (e) { /* ignore */ }
    importLandmarker = null;
  }
  importLandmarker = await createLandmarker("VIDEO", CONFIG.HAND_CONF_IMPORT);
  const { url, duration } = await openVideo(item.file);
  try {
    const aspect = v.videoWidth / v.videoHeight || 1;
    const dur = Math.min(duration, CONFIG.IMPORT_MAX_SECONDS);
    const step = 1 / CONFIG.IMPORT_FPS;
    const total = Math.max(1, Math.floor(dur / step));
    const frames = [];
    const counts = [];
    for (let i = 0; i < total; i++) {
      const t = i * step;
      await seekTo(v, Math.min(t, Math.max(0, duration - 0.02)));
      let res = null;
      try {
        res = importLandmarker.detectForVideo(v, Math.round(t * 1000) + 1);
      } catch (e) {
        console.warn("detect failed", e);
      }
      const n = res && res.landmarks ? res.landmarks.length : 0;
      counts.push(n);
      if (n) frames.push(makeFrame(res.landmarks, aspect, t * 1000, frames[frames.length - 1]));
      item.progress = (i + 1) / total;
      if (i % 3 === 0) {
        updateItemUI(item);
        await sleep(0);
      }
    }
    return { frames, stats: detectionStats(counts) };
  } finally {
    v.removeAttribute("src");
    v.load();
    URL.revokeObjectURL(url);
  }
}

function resolveSign(item) {
  if (item.choice === SKIP_WORD) return null;
  if (item.choice === NEW_WORD) {
    const name = item.newText.trim();
    if (!name) throw new Error("اكتب الكلمة العربية للكلمة الجديدة أولاً");
    let sign = matchSign(normLabel(name));
    if (!sign) {
      sign = { id: makeId(name), arabic: name, samples: [] };
      signsData.signs.push(sign);
      populateSelect();
      renderCounts();
    }
    return sign;
  }
  const sign = signsData.signs.find((s) => s.id === item.choice);
  if (!sign) throw new Error("الكلمة المختارة غير موجودة");
  return sign;
}

async function processOne(item) {
  const sign = resolveSign(item);
  if (!sign) {
    item.status = "pending";
    return false;
  }
  item.status = "processing";
  item.progress = 0;
  item.warn = false;
  updateItemUI(item);
  const { frames, stats } = await extractFrames(item);
  if (frames.length < MIN_FRAMES) {
    throw new Error(isImageFile(item.file) ? "لم تُكتشف أي يد في الصورة. جرّب صورة أوضح بإضاءة أفضل ويد كاملة داخل الإطار." : "لم تُكتشف اليد بوضوح (" + frames.length + " إطار فقط). جرّب فيديو بإضاءة أوضح أو بدقة أعلى.");
  }
  const vecs = samplesFromFrames(frames, { mirror: el.mirrorAug.checked, level: el.augLevel.value });
  if (!vecs.length) throw new Error("تعذر استخراج عينة من الفيديو.");
  const kept = addSamples(sign, vecs, item.starter ? "starter" : "user");
  item.added = kept === false ? 0 : vecs.length;
  item.choice = sign.id;
  item.newText = sign.arabic;
  item.status = "done";
  item.progress = 1;
  item.warn = stats.poor;
  const two = Math.round((stats.two / Math.max(1, stats.span)) * 100);
  item.msg =
    "تمت: أُضيفت " + vecs.length + " عينة (اليدان ظهرتا في " + two + "% من مدة الإشارة)" +
    (stats.poor ? " — الاكتشاف غير مستقر في هذا الفيديو، يُفضَّل أيضاً تسجيل عينات حيّة بالكاميرا لهذه الكلمة" : "");
  return true;
}

async function processVideos() {
  if (importing) return;
  const todo = importItems.filter((i) => i.status !== "done" && i.choice !== SKIP_WORD);
  if (!todo.length) {
    setStatus("لا توجد فيديوهات بانتظار المعالجة.");
    return;
  }
  importing = true;
  setImportBusy(true);
  buffer = [];
  candidateId = null;
  candidateCount = 0;
  try {
    if (!importLandmarker) {
      setStatus("جاري تحميل نموذج اليد لمعالجة الفيديوهات...");
      importLandmarker = await createLandmarker("VIDEO", CONFIG.HAND_CONF_IMPORT);
    }
  } catch (e) {
    console.error(e);
    setStatus("تعذر تحميل نموذج اليد: " + (e && e.message ? e.message : e), "error");
    importing = false;
    setImportBusy(false);
    return;
  }
  let ok = 0;
  let fail = 0;
  let weak = 0;
  let added = 0;
  for (let k = 0; k < todo.length; k++) {
    const item = todo[k];
    setStatus("معالجة الفيديو " + (k + 1) + " من " + todo.length + ": " + item.file.name);
    try {
      if (await processOne(item)) {
        ok++;
        added += item.added;
        if (item.warn) weak++;
      }
    } catch (e) {
      console.error(e);
      item.status = "error";
      item.msg = e && e.message ? e.message : String(e);
      fail++;
    }
    updateItemUI(item);
    saveData();
    renderCounts();
  }
  importing = false;
  renderImportList();
  const summary =
    "تمت معالجة " + ok + " فيديو وإضافة " + added + " عينة" + (weak ? "، منها " + weak + " باكتشاف ضعيف" : "") + (fail ? "، وفشل " + fail : "") + ".";
  el.importSummary.textContent = summary + " نزّل signs.json لحفظ نسخة احتياطية.";
  setStatus(summary, fail || weak ? "error" : "ok");
}

/* ---------- Gemini + النطق ---------- */

const SYSTEM_PROMPT = [
  "أنت مترجم محترف من لغة الإشارة العربية إلى العربية الفصحى المبسّطة الطبيعية.",
  "تصلك كلمات (غلوسات) التقطتها كاميرا من إشارات شخص أصم أو ضعيف السمع. الكلمات بترتيب لغة الإشارة لا بترتيب النحو العربي، وهي غير مصرّفة، وتنقصها غالباً الأفعال المساعدة وحروف الجر والضمائر وأدوات الربط والاستفهام والنفي.",
  "مهمتك: افهم قصد الشخص الأرجح، ثم أعد صياغته في جملة عربية سليمة نحوياً وصرفياً وطبيعية، كما يقولها متحدث عربي.",
  "",
  "قواعد التحويل:",
  "1) صرّف الفعل بحسب الفاعل: أنا→أ… (أساعد)، أنت→تـ…، هو→يـ…، هي→تـ…، نحن→نـ…، هم→يـ…ون. الكلمة قد تصلك في صيغة الأمر أو الغائب (مثل «يساعد»)، فحوّلها إلى الصيغة الصحيحة للفاعل.",
  "2) الزمن: إن وُجدت كلمة زمن (أمس، غداً، الآن، قبل، بعد…) فاستعملها، وإلا فالمضارع الحاضر هو الأصل.",
  "3) الإضافة والملكية: الاسمان المتجاوران غالباً مضاف ومضاف إليه، وبالترتيب المعكوس عن الإشارة غالباً. مثال: «أم صديق» تعني «صديق أمي» لا «أم صديقي»، إلا إذا دلّ السياق على غير ذلك. أضف ياء المتكلم (أمي، صديقي) حين يكون المتكلم هو المقصود بالملكية ولم يُذكر غير ذلك.",
  "4) الأسئلة: إن وُجدت أداة استفهام (ماذا، أين، متى، كيف، لماذا، من، هل) فاجعل الجملة سؤالاً صحيحاً وأنهِها بعلامة الاستفهام. وكلمة مفردة مثل «ماء؟» تُحوَّل إلى سؤال مناسب فقط إن دلّ عليه شيء.",
  "5) النفي: «لا»، «ليس»، «بدون»، «ممنوع» تُحوَّل إلى نفي صحيح (لا أريد، لستُ، دون…) في موضعه الصحيح من الجملة.",
  "6) أكمل فقط ما هو ضروري لسلامة الجملة (فعل، ضمير، حرف جر، أداة). لا تضف أي تفاصيل أو أسماء أو معلومات أو مشاعر لم يشر إليها الشخص. لا تغيّر معنى أي كلمة وصلت.",
  "7) إن وصلت كلمة واحدة فقط، فاكتب أقصر جملة طبيعية تعبّر عنها (مثل: ماء ← أريد ماءً، شكراً ← شكراً لك).",
  "8) استعن بالجمل السابقة (إن وُجدت) لفهم السياق وحل الغموض (من يُقصد، أي زمن)، دون تكرارها.",
  "9) في alternatives ضع من 5 إلى 8 صيغ مختلفة لنفس المعنى (رسمية مهذبة، عامية مصرية بسيطة، قصيرة جداً، أكثر تفصيلاً، بصيغة طلب مهذب أو سؤال إن ناسب، بأسلوب ودّي)، دون تغيير المعنى ودون إضافة معلومات جديدة. وإن احتملت الكلمات معنى آخر مختلفاً فعلاً فأضفه أيضاً. وفي followups ضع من 3 إلى 4 جمل قصيرة يُحتمل أن يقولها الشخص بعد ذلك مباشرة (هذه وحدها يجوز أن تحمل محتوى جديداً). الكلمة قد تكون عبارة جاهزة كاملة (مرحباً، كيف حالك؟، أحتاج مساعدة): أعطِ لها صيغاً وبدائل أيضاً.",
  "10) اكتب بالعربية الفصحى المبسّطة، بهمزات صحيحة، بلا تشكيل، وبجمل قصيرة وواضحة.",
  "12) يجب أن تظهر في best كل كلمة وصلت (باستثناء التكرار الواضح الناتج عن خطأ الكاميرا)، ولا تحذف أي كلمة مثل التحية (سلام ← السلام عليكم، تُوضع أول الجملة) أو الشكر أو الاسم. كلمات الربط (و، ثم، لكن) اربط بها الأفعال أو الجمل بشكل طبيعي.",
  "11) إن كانت الكلمات غير مفهومة إطلاقاً، فرتّبها بأقرب جملة ممكنة ولا تعتذر ولا تشرح.",
  "",
  "أمثلة:",
  "الكلمات: أنا يساعد أم صديق ← best: أنا أساعد صديق أمي ، alternatives: [أنا أساعد أمي وصديقي]",
  "الكلمات: أنا ماء ← best: أريد ماءً ، alternatives: [أنا أشرب ماءً، أحتاج إلى ماء]",
  "الكلمات: مساعدة أنا ← best: أحتاج إلى مساعدة ، alternatives: [ساعدني من فضلك]",
  "الكلمات: شكرا مساعدة ← best: شكراً على مساعدتك",
  "الكلمات: أمس أنا مدرسة ذهاب ← best: ذهبت إلى المدرسة أمس",
  "الكلمات: أنت اسم ماذا ← best: ما اسمك؟",
  "الكلمات: أنا أكل لا ← best: لا أريد أن آكل ، alternatives: [أنا لا آكل]",
  "الكلمات: هو يأكل بيت ← best: هو يأكل في البيت",
  "الكلمات: أنا أحب أب أم ← best: أنا أحب أبي وأمي",
  "",
  "أخرج JSON فقط بهذا الشكل بلا أي نص آخر ولا علامات ```: {\"best\":\"...\",\"alternatives\":[\"...\"],\"followups\":[\"...\"]}"
].join("\n");

function parseGeminiJson(text) {
  const cleaned = text.replace(/^```(?:json)?/i, "").replace(/```$/, "").trim();
  try {
    const obj = JSON.parse(cleaned);
    const best = typeof obj.best === "string" ? obj.best.trim() : "";
    const alts = Array.isArray(obj.alternatives)
      ? obj.alternatives.filter((a) => typeof a === "string" && a.trim() && a.trim() !== best).map((a) => a.trim()).slice(0, 8)
      : [];
    const follows = Array.isArray(obj.followups)
      ? obj.followups.filter((a) => typeof a === "string" && a.trim()).map((a) => a.trim()).slice(0, 4)
      : [];
    if (best) return { best, alternatives: alts, followups: follows };
  } catch (e) {
    console.warn("JSON parse failed, using raw text", e);
  }
  return { best: cleaned, alternatives: [], followups: [] };
}

const API_KEY_STORE = "sta_gemini_key";

function getApiKey() {
  let k = "";
  try { k = (localStorage.getItem(API_KEY_STORE) || "").trim(); } catch (e) { /* ignore */ }
  if (!k) k = (CONFIG.GEMINI_API_KEY || "").trim();
  if (!k || k.includes("PUT_YOUR") || k.includes("YOUR_")) return "";
  return k;
}

async function callGeminiOnce(model, key, list, signal) {
  const url = CONFIG.GEMINI_URL + model + ":generateContent";
  const context = history.length ? "الجمل السابقة في المحادثة: " + history.join(" | ") + "\n" : "";
  const generationConfig = {
    temperature: 0.5,
    responseMimeType: "application/json",
    responseSchema: {
      type: "OBJECT",
      properties: {
        best: { type: "STRING" },
        alternatives: { type: "ARRAY", items: { type: "STRING" } },
        followups: { type: "ARRAY", items: { type: "STRING" } }
      },
      required: ["best"]
    }
  };
  const resp = await fetch(url, {
    method: "POST",
    signal,
    headers: { "Content-Type": "application/json", "x-goog-api-key": key },
    body: JSON.stringify({
      systemInstruction: { parts: [{ text: SYSTEM_PROMPT }] },
      contents: [{ role: "user", parts: [{ text: context + "الكلمات: " + list.join(" ") }] }],
      generationConfig
    })
  });
  if (!resp.ok) {
    const t = await resp.text();
    const err = new Error("HTTP " + resp.status + " " + t.slice(0, 160));
    err.status = resp.status;
    err.body = t;
    throw err;
  }
  const data = await resp.json();
  const parts = (data.candidates && data.candidates[0] && data.candidates[0].content && data.candidates[0].content.parts) || [];
  const text = parts.map((p) => p.text || "").join("").trim();
  if (!text) throw new Error("empty response");
  return parseGeminiJson(text);
}

async function geminiSentence(list) {
  const key = getApiKey();
  if (!key) throw new Error("no api key");
  const models = (CONFIG.GEMINI_MODELS && CONFIG.GEMINI_MODELS.length ? CONFIG.GEMINI_MODELS : [CONFIG.GEMINI_MODEL, CONFIG.GEMINI_FALLBACK_MODEL]).filter(Boolean);
  let lastErr = null;
  for (let m = 0; m < models.length; m++) {
    for (let attempt = 0; attempt < 2; attempt++) {
      const ctrl = new AbortController();
      const timer = setTimeout(() => ctrl.abort(), 15000);
      try {
        return await callGeminiOnce(models[m], key, list, ctrl.signal);
      } catch (e) {
        lastErr = e;
        const body = (e && e.body) || "";
        // المفتاح نفسه مرفوض: لا فائدة من تجربة نماذج أخرى
        if (e && (e.status === 401 || e.status === 403 || (e.status === 400 && /api key|API_KEY/i.test(body)))) throw e;
        // النموذج غير موجود/متوقف أو لا يقبل الإعدادات: جرّب النموذج التالي فوراً
        if (e && (e.status === 404 || e.status === 400)) break;
        if (e && e.status === 429 && attempt === 0) await new Promise((r) => setTimeout(r, 800));
      } finally {
        clearTimeout(timer);
      }
    }
  }
  throw lastErr || new Error("failed");
}

function explainGeminiError(e) {
  const m = e && e.message ? e.message : String(e);
  if (m === "no api key") return "لا يوجد مفتاح Gemini محفوظ. ألصقه في الخانة واضغط حفظ.";
  if (e && e.status === 401 && /ACCESS_TOKEN_TYPE_UNSUPPORTED/.test(e.body || "")) return "Google رفضت نوع هذا المفتاح (AQ.) مع هذا الطلب. أنشئ مفتاحاً جديداً من Google AI Studio في مشروع جديد، أو جرّب مفتاحاً آخر.";
  if (e && (e.status === 400 || e.status === 401 || e.status === 403)) return "المفتاح مرفوض أو غير صالح (" + m + "). أنشئ مفتاحاً جديداً من Google AI Studio وألصقه كاملاً بلا مسافات.";
  if (e && e.status === 404) return "النماذج المطلوبة غير متاحة لمفتاحك (" + m + ").";
  if (e && e.status === 429) return "تجاوزت حدّ الطلبات المجاني. انتظر دقيقة وحاول مجدداً.";
  if (e && e.name === "AbortError") return "انتهت مهلة الاتصال (15 ثانية). تحقق من الإنترنت.";
  if (/Failed to fetch|NetworkError/i.test(m)) return "تعذر الوصول إلى خوادم Google. تحقق من الإنترنت أو من حاجب الإعلانات/VPN.";
  return m;
}

function initApiKeyUI() {
  let saved = "";
  try { saved = localStorage.getItem(API_KEY_STORE) || ""; } catch (e) { /* ignore */ }
  const hasConfig = !!(CONFIG.GEMINI_API_KEY && !/PUT_YOUR|YOUR_/.test(CONFIG.GEMINI_API_KEY));
  el.apiKeyState.textContent = saved || hasConfig ? "المفتاح: محفوظ ✓" : "المفتاح: غير موجود";
  el.apiKeyTest.addEventListener("click", async () => {
    el.apiKeyTest.disabled = true;
    el.apiKeyState.textContent = "جاري الاختبار…";
    try {
      const r = await geminiSentence(["أنا", "يساعد", "أم", "صديق"]);
      el.apiKeyState.textContent = "يعمل ✓ → " + r.best;
    } catch (e) {
      el.apiKeyState.textContent = "فشل ✗ " + explainGeminiError(e);
    }
    el.apiKeyTest.disabled = false;
  });
  el.apiKeySave.addEventListener("click", () => {
    const v = el.apiKeyInput.value.trim();
    try {
      if (v) localStorage.setItem(API_KEY_STORE, v);
      else localStorage.removeItem(API_KEY_STORE);
    } catch (e) { /* ignore */ }
    el.apiKeyInput.value = "";
    el.apiKeyState.textContent = v || hasConfig ? "المفتاح: محفوظ ✓" : "المفتاح: غير موجود";
    setStatus(v ? "تم حفظ المفتاح في هذا المتصفح." : "تم حذف المفتاح المحفوظ.", "ok");
  });
}

function renderAlternatives(alts, follows) {
  el.altOut.innerHTML = "";
  const all = alts.map((t) => [t, false]).concat((follows || []).map((t) => [t, true]));
  all.forEach(([a, isFollow]) => {
    const b = document.createElement("button");
    b.className = "alt-btn" + (isFollow ? " follow" : "");
    b.title = isFollow ? "ما قد تقوله بعد ذلك" : "صيغة أخرى لنفس المعنى";
    b.textContent = (isFollow ? "↪ " : "") + a;
    b.addEventListener("click", () => {
      el.sentenceOut.textContent = a;
      history[history.length - 1] = a;
      speak(a);
    });
    el.altOut.appendChild(b);
  });
}

function pickArabicVoice() {
  const voices = window.speechSynthesis.getVoices();
  return voices.find((v) => v.lang.toLowerCase().startsWith("ar")) || null;
}

function browserSpeak(text) {
  if (!("speechSynthesis" in window)) {
    setStatus("المتصفح لا يدعم النطق.", "error");
    return;
  }
  window.speechSynthesis.cancel();
  const go = () => {
    const u = new SpeechSynthesisUtterance(text);
    u.lang = CONFIG.SPEECH_LANG;
    u.rate = 0.9;
    const voice = pickArabicVoice();
    if (voice) u.voice = voice;
    else setStatus("لا يوجد صوت عربي مثبت في الجهاز. ثبّت حزمة صوت عربي من إعدادات النظام.", "error");
    window.speechSynthesis.speak(u);
  };
  // أصوات المتصفح تُحمَّل متأخرة: انتظرها بدل النطق بصوت غير عربي
  if (window.speechSynthesis.getVoices().length) go();
  else {
    let fired = false;
    const once = () => { if (fired) return; fired = true; window.speechSynthesis.removeEventListener("voiceschanged", once); go(); };
    window.speechSynthesis.addEventListener("voiceschanged", once);
    setTimeout(once, 800);
  }
}

/* ---------- صوت عصبي طبيعي (Gemini TTS) مع رجوع تلقائي لصوت المتصفح ---------- */

const VOICE_KEY = "sta_voice";
let audioCtx = null;
let currentSource = null;
let speakToken = 0;
const ttsCache = new Map();
let ttsGoodModel = null;

function getVoice() {
  try { return localStorage.getItem(VOICE_KEY) || CONFIG.TTS_VOICE || "Kore"; } catch (e) { return "Kore"; }
}

function unlockAudio() {
  try {
    if (!audioCtx) audioCtx = new (window.AudioContext || window.webkitAudioContext)();
    if (audioCtx.state === "suspended") audioCtx.resume();
  } catch (e) { /* ignore */ }
}
document.addEventListener("pointerdown", unlockAudio);
document.addEventListener("keydown", unlockAudio);

function stopSpeaking() {
  if ("speechSynthesis" in window) window.speechSynthesis.cancel();
  if (currentSource) {
    try { currentSource.stop(); } catch (e) { /* ignore */ }
    currentSource = null;
  }
}

function pcmToFloat32(b64) {
  const bin = atob(b64);
  const n = bin.length >> 1;
  const out = new Float32Array(n);
  for (let k = 0; k < n; k++) {
    let v = bin.charCodeAt(2 * k) | (bin.charCodeAt(2 * k + 1) << 8);
    if (v & 0x8000) v -= 0x10000;
    out[k] = v / 32768;
  }
  return out;
}

async function fetchGeminiSpeech(text, voice) {
  const key = getApiKey();
  if (!key) throw new Error("no api key");
  const cacheKey = voice + "|" + text;
  if (ttsCache.has(cacheKey)) return ttsCache.get(cacheKey);
  let models = CONFIG.TTS_MODELS && CONFIG.TTS_MODELS.length ? CONFIG.TTS_MODELS.slice() : ["gemini-2.5-flash-preview-tts"];
  if (ttsGoodModel && models.includes(ttsGoodModel)) models = [ttsGoodModel].concat(models.filter((x) => x !== ttsGoodModel));
  // نموذج TTS قد يرد بلا صوت (finishReason=OTHER) إذا فهم النص كطلب محادثة: نجرّب صيغة «قل:» ثم النص وحده
  const variants = ["Say in a clear, natural voice: " + text, text];
  let lastErr = null;
  for (let m = 0; m < models.length; m++) {
    for (let v = 0; v < variants.length; v++) {
    const ctrl = new AbortController();
    const timer = setTimeout(() => ctrl.abort(), 20000);
    try {
      const resp = await fetch(CONFIG.GEMINI_URL + models[m] + ":generateContent", {
        method: "POST",
        signal: ctrl.signal,
        headers: { "Content-Type": "application/json", "x-goog-api-key": key },
        body: JSON.stringify({
          contents: [{ parts: [{ text: variants[v] }] }],
          generationConfig: {
            responseModalities: ["AUDIO"],
            speechConfig: { voiceConfig: { prebuiltVoiceConfig: { voiceName: voice } } }
          }
        })
      });
      if (!resp.ok) {
        const t = await resp.text();
        const err = new Error("HTTP " + resp.status + " " + t.slice(0, 140));
        err.status = resp.status;
        err.body = t;
        throw err;
      }
      const data = await resp.json();
      const cand = data.candidates && data.candidates[0];
      const parts = (cand && cand.content && cand.content.parts) || [];
      const part = parts.find((p) => p.inlineData && p.inlineData.data);
      if (!part) {
        const why = (cand && cand.finishReason) || (data.promptFeedback && data.promptFeedback.blockReason) || "empty";
        const err = new Error("no audio in response (" + models[m] + ": " + why + ")");
        err.noAudio = true;
        throw err;
      }
      ttsGoodModel = models[m];
      const mime = part.inlineData.mimeType || "";
      const b64 = part.inlineData.data;
      let result;
      if (/pcm|L16/i.test(mime) && !b64.startsWith("UklGR")) {
        const rm = /rate=(\d+)/.exec(mime);
        result = { samples: pcmToFloat32(b64), rate: rm ? parseInt(rm[1], 10) : 24000 };
      } else {
        // ملف صوتي كامل (WAV/MP3/OGG) له ترويسة: يجب فك ترميزه وإلا تُسمع الترويسة كأنها ضجيج
        unlockAudio();
        const bin = atob(b64);
        const bytes = new Uint8Array(bin.length);
        for (let k = 0; k < bin.length; k++) bytes[k] = bin.charCodeAt(k);
        const decoded = await audioCtx.decodeAudioData(bytes.buffer);
        result = { samples: Float32Array.from(decoded.getChannelData(0)), rate: decoded.sampleRate };
      }
      fadeEdges(result.samples, result.rate);
      ttsCache.set(cacheKey, result);
      if (ttsCache.size > 40) ttsCache.delete(ttsCache.keys().next().value);
      return result;
    } catch (e) {
      lastErr = e;
      const body = (e && e.body) || "";
      if (e && (e.status === 401 || e.status === 403 || (e.status === 400 && /api key|API_KEY/i.test(body)))) throw e;
      if (e && e.status === 404) break; // النموذج غير موجود: انتقل للنموذج التالي
    } finally {
      clearTimeout(timer);
    }
    }
  }
  throw lastErr || new Error("tts failed");
}

// تلاشي قصير في أول الصوت وآخره لإزالة أي طقطقة
function fadeEdges(samples, rate) {
  const n = Math.min(Math.floor(rate * 0.012), samples.length >> 1);
  for (let k = 0; k < n; k++) {
    const g = k / n;
    samples[k] *= g;
    samples[samples.length - 1 - k] *= g;
  }
}

function playSamples(samples, rate) {
  unlockAudio();
  // سكوت 0.35 ثانية في النهاية حتى لا يُقصّ آخر الكلام
  const buf = audioCtx.createBuffer(1, samples.length + Math.floor(rate * 0.35), rate);
  buf.copyToChannel(samples, 0);
  const src = audioCtx.createBufferSource();
  src.buffer = buf;
  src.connect(audioCtx.destination);
  src.onended = () => { if (currentSource === src) currentSource = null; };
  currentSource = src;
  src.start();
}

async function speak(text) {
  if (window.STA_MUTE) return; // الإضافة: النطق اختياري
  stopSpeaking();
  const token = ++speakToken;
  const voice = getVoice();
  if (voice !== "browser" && getApiKey()) {
    try {
      const { samples, rate } = await fetchGeminiSpeech(text, voice);
      if (token !== speakToken) return; // طلب نطق أحدث بدأ
      playSamples(samples, rate);
      return;
    } catch (e) {
      console.warn("Gemini TTS failed, falling back to browser voice", e);
      if (token !== speakToken) return;
      el.sentenceErr.textContent = "⚠ الصوت الطبيعي فشل (" + explainGeminiError(e) + ") — تم استخدام صوت المتصفح.";
    }
  }
  browserSpeak(text);
}

function initVoiceUI() {
  el.voiceSelect.value = getVoice();
  if (el.voiceSelect.value !== getVoice()) el.voiceSelect.value = "Kore";
  el.voiceSelect.addEventListener("change", () => {
    try { localStorage.setItem(VOICE_KEY, el.voiceSelect.value); } catch (e) { /* ignore */ }
    speak("مرحباً، هذا هو الصوت المختار");
  });
}

async function buildAndSpeak() {
  if (busy) return;
  if (!words.length) {
    setStatus("لا توجد كلمات بعد. أدِّ إشارة أمام الكاميرا.");
    return;
  }
  busy = true;
  const list = words.slice();
  setStatus("جاري تكوين الجملة...");
  let best;
  let alternatives = [];
  let followups = [];
  try {
    const result = await geminiSentence(list);
    best = result.best;
    alternatives = result.alternatives;
    followups = result.followups || [];
    el.sentenceErr.textContent = "";
    setStatus("تم.", "ok");
  } catch (e) {
    console.error(e);
    best = list.join(" ");
    el.sentenceErr.textContent = "⚠ فشل تكوين الجملة: " + explainGeminiError(e);
    setStatus(
      e && e.message === "no api key"
        ? "لا يوجد مفتاح Gemini. ألصقه في خانة «مفتاح Gemini» أسفل الصفحة ثم اضغط حفظ. تم نطق الكلمات كما هي."
        : "تعذر تكوين الجملة (" + (e && e.message ? e.message : e) + "). تم نطق الكلمات كما هي.",
      "error"
    );
  }
  el.sentenceOut.textContent = best;
  renderAlternatives(alternatives, followups);
  history.push(best);
  if (history.length > 3) history.shift();
  speak(best);
  words = [];
  renderWords();
  busy = false;
}

/* ---------- التشغيل ---------- */

el.startBtn.addEventListener("click", startCamera);
el.stopBtn.addEventListener("click", () => stopCamera(false));
el.recordBtn.addEventListener("click", recordSample);
el.resetWordBtn.addEventListener("click", resetWord);
$("resetVocabBtn").addEventListener("click", () => wipeVocab(false));
$("cleanBtn").addEventListener("click", () => wipeVocab(true));
el.addWordBtn.addEventListener("click", addNewWord);
initApiKeyUI();
initVoiceUI();
el.newWordInput.addEventListener("keydown", (e) => {
  if (e.key === "Enter") { e.preventDefault(); addNewWord(); }
});
el.exportBtn.addEventListener("click", exportData);
el.exportBtn2.addEventListener("click", exportData);
el.importInput.addEventListener("change", (e) => importData(e.target.files[0]));
el.mergeInput.addEventListener("change", (e) => mergeData(e.target.files[0]));
el.speakBtn.addEventListener("click", buildAndSpeak);
el.clearBtn.addEventListener("click", () => {
  words = [];
  renderWords();
  el.sentenceOut.textContent = "—";
  el.altOut.innerHTML = "";
});

el.thresholdRange.addEventListener("input", () => {
  settings.threshold = parseFloat(el.thresholdRange.value);
  syncCalibUI();
  saveSettings();
});
el.marginRange.addEventListener("input", () => {
  settings.marginPct = parseInt(el.marginRange.value, 10);
  syncCalibUI();
  saveSettings();
});
el.augLevel.addEventListener("change", () => {
  settings.augLevel = el.augLevel.value;
  saveSettings();
});
el.mirrorAug.addEventListener("change", () => {
  settings.mirror = el.mirrorAug.checked;
  saveSettings();
});
el.resetCalibBtn.addEventListener("click", () => {
  settings.threshold = CONFIG.MATCH_THRESHOLD;
  settings.marginPct = CONFIG.MARGIN_PERCENT;
  syncCalibUI();
  saveSettings();
});

["dragenter", "dragover"].forEach((evt) =>
  el.dropzone.addEventListener(evt, (e) => {
    e.preventDefault();
    el.dropzone.classList.add("over");
  })
);
["dragleave", "drop"].forEach((evt) =>
  el.dropzone.addEventListener(evt, (e) => {
    e.preventDefault();
    el.dropzone.classList.remove("over");
  })
);
el.dropzone.addEventListener("drop", (e) => addFiles(e.dataTransfer.files));
el.dropzone.addEventListener("keydown", (e) => {
  if (e.key === "Enter" || e.key === " ") {
    e.preventDefault();
    el.videoInput.click();
  }
});
el.videoInput.addEventListener("change", (e) => {
  addFiles(e.target.files);
  e.target.value = "";
});
// منع المتصفح من فتح الفيديو إذا أُفلت خارج المنطقة
["dragover", "drop"].forEach((evt) => window.addEventListener(evt, (e) => e.preventDefault()));
el.processBtn.addEventListener("click", processVideos);
el.clearImportBtn.addEventListener("click", () => {
  importItems = [];
  el.importSummary.textContent = "";
  renderImportList();
});

if ("speechSynthesis" in window) {
  window.speechSynthesis.onvoiceschanged = () => window.speechSynthesis.getVoices();
}

/* ---------- التصحيح، الأزواج المختلطة، إعادة التسجيل (تستعملها handui.js) ---------- */

function addPair(a, b) {
  if (!a || !b || a === b) return false;
  const k = pairKey(String(a), String(b));
  settings.pairs = Array.isArray(settings.pairs) ? settings.pairs : [];
  if (settings.pairs.includes(k)) return false;
  settings.pairs.push(k);
  saveSettings();
  notify("pairs");
  return true;
}

function removePair(k) {
  settings.pairs = (settings.pairs || []).filter((x) => x !== k);
  confusion.delete(k);
  saveSettings();
  notify("pairs");
}

// «كانت هذه الإشارة كذا»: تُضاف آخر نافذة تعرّف كعينة للكلمة الصحيحة، وتُعلَّم الكلمتان كمختلطتين
function learnFromLast(signId) {
  const sign = signsData.signs.find((x) => x.id === signId);
  if (!sign) return { ok: false, msg: "اختر الكلمة الصحيحة أولاً." };
  if (!lastQuery || Date.now() - lastQuery.t > 20000) {
    return { ok: false, msg: "لا توجد إشارة حديثة (آخر 20 ثانية). أدِّ الإشارة أمام الكاميرا ثم صحّح مباشرة." };
  }
  const vecs = expandVec(lastQuery.vec, { mirror: el.mirrorAug.checked, level: el.augLevel.value });
  addSamples(sign, vecs, "user");
  const wrong = lastQuery.res && lastQuery.res.sign && lastQuery.res.sign.id !== sign.id ? lastQuery.res.sign : null;
  if (wrong) addPair(sign.id, wrong.id);
  saveData();
  renderCounts();
  lastQuery = null;
  const msg = "تعلّمتُ: هذه الإشارة هي «" + sign.arabic + "»" + (wrong ? " وليست «" + wrong.arabic + "» (عُلِّمتا كمختلطتين)." : ".");
  setStatus(msg, "ok");
  return { ok: true, msg };
}

// إعادة تسجيل كلمة: يُحذف ما سجّلتَه أنت (ويبقى الجاهز إن وُجد) ثم تسجّلها من جديد
function rerecordWord(signId) {
  const sign = signsData.signs.find((x) => x.id === signId);
  if (!sign) return false;
  const keep = sign.starterN || 0;
  if (!confirm("حذف تسجيلاتك للكلمة «" + sign.arabic + "» وإعادة تسجيلها من الصفر؟" + (keep ? " (العينات الجاهزة تبقى حتى تسجّل من جديد)" : " (لا توجد عينات جاهزة لها، ستحتاج تسجيلها قبل أن يتعرّف عليها التطبيق)"))) return false;
  sign.samples = sign.samples.slice(0, keep);
  sign.userRecs = 0;
  saveData();
  renderCounts();
  el.wordSelect.value = sign.id;
  el.wordSelect.dispatchEvent(new Event("change", { bubbles: true }));
  setStatus("سجّل الكلمة «" + sign.arabic + "» من جديد (زر المسافة أو «سجّل»).", "ok");
  return true;
}

/* ---------- جسر لوحدة media.js (GitHub + المرجع + التصدير المضغوط) ---------- */
window.STA = {
  el, setStatus, addSamples, saveData, renderCounts, populateSelect, extractFrames, makeId, matchSign, normLabel,
  pushWord(w) { addWord({ arabic: w }); }, get frame() { return buffer.length ? buffer[buffer.length - 1] : null; },
  idbGet, idbSet, sleep, currentSign, sanitize: sanitizeData, wipeVocab, releaseLandmarkers, purgePhantoms,
  get data() { return signsData; },
  get busy() { return importing || recording; },
  setImporting(v) { importing = v; buffer = []; },
  settings, saveSettings, notify, addPair, removePair, learnFromLast, rerecordWord, expectedHand, handStats, pairKey,
  onChange(fn) { uiHooks.push(fn); },
  get live() { return liveHands; },
  get last() { return lastQuery; },
  get confusion() { return confusion; },
  augment() { return { mirror: el.mirrorAug.checked, level: el.augLevel.value }; }
};
window.dispatchEvent(new Event("sta-ready"));

(async function init() {
  loadSettings();
  syncCalibUI();
  await loadData();
  populateSelect();
  renderCounts();
  renderImportList();
  window.STA_DATA_READY = true;
  window.dispatchEvent(new Event("sta-data"));
  if (cleanedOld || phantomsPurged) {
    setStatus("نُظّف المتصفح: حُذفت العينات الجاهزة القديمة والكلمات الفارغة (بقيت تسجيلاتك الشخصية فقط).", "ok");
  } else if (droppedOldSamples) {
    setStatus("تم تجاهل " + droppedOldSamples + " عينة قديمة بصيغة غير متوافقة. أعد تسجيلها أو استوردها من الفيديو.", "error");
  } else if (signsData.signs.length) {
    setStatus("جاهز. اضغط \"تشغيل الكاميرا\" للبدء.");
  }
})();
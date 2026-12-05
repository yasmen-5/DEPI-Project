import { SpeechToText, SUPPORTED_LANGUAGES, SPEECH_ERROR_CODES, isSpeechRecognitionSupported } from "./modules/speechToText.js";
import { TextToSpeech, isSpeechSynthesisSupported, loadVoices } from "./modules/textToSpeech.js";
import { speakWithGemini, stopGeminiSpeech, describeTtsError } from "./shared/geminiTts.js";
import { getSettings, setSettings } from "./shared/settings.js";
import { loadDictionary, textToSignItems } from "./shared/signs.js";

const $ = (id) => document.getElementById(id);
let panelReceived = 0;
const el = {
  compose: $("compose"), interim: $("interim"), micBtn: $("micBtn"), signBtn: $("signBtn"), clearBtn: $("clearBtn"),
  sendBtn: $("sendBtn"), insertBtn: $("insertBtn"), msg: $("msg"), waStatus: $("waStatus"),
  signCard: $("signCard"), staFrame: $("staFrame"), vendorWarn: $("vendorWarn"), signClose: $("signClose"), signTab: $("signTab"),
  staSpeak: $("staSpeak"), paused: $("paused"), recvText: $("recvText"), recvVoice: $("recvVoice"), recvSign: $("recvSign"),
  stopSign: $("stopSign"), log: $("log"), geminiKey: $("geminiKey"), sttLang: $("sttLang"), signSpeed: $("signSpeed"),
  ttsRate: $("ttsRate"), useLlm: $("useLlm"), saveSettings: $("saveSettings"), grantBtn: $("grantBtn"), diagBtn: $("diagBtn"), diag: $("diag"), dictInfo: $("dictInfo"),
};

let settings = null;
let lastStaSentence = "";

/* ---------------- رسائل الحالة ---------------- */
function say(text, kind) {
  el.msg.textContent = text || "";
  el.msg.className = "note" + (kind ? " " + kind : "");
}

function openPermissionsTab() {
  chrome.tabs.create({ url: chrome.runtime.getURL("permissions.html") });
}

/* ---------------- منفذ للخلفية (لمعرفة أن اللوحة مفتوحة) ---------------- */
function keepPort() {
  try {
    const port = chrome.runtime.connect({ name: "panel" });
    port.onDisconnect.addListener(() => setTimeout(keepPort, 1000));
  } catch (e) { setTimeout(keepPort, 2000); }
}
keepPort();

/* ---------------- تبويب واتساب ---------------- */
async function findWaTab() {
  const tabs = await chrome.tabs.query({ url: "https://web.whatsapp.com/*" });
  if (!tabs.length) return null;
  return tabs.find((t) => t.active) || tabs.sort((a, b) => (b.lastAccessed || 0) - (a.lastAccessed || 0))[0];
}

async function toWa(message) {
  const tab = await findWaTab();
  if (!tab) throw new Error("افتح web.whatsapp.com في تبويب أولاً.");
  try {
    return await chrome.tabs.sendMessage(tab.id, message);
  } catch (e) {
    throw new Error("صفحة واتساب لا تستجيب. حدّث الصفحة (F5) ثم جرّب مرة أخرى.");
  }
}

async function refreshWaStatus() {
  const tab = await findWaTab();
  if (!tab) {
    el.waStatus.textContent = "واتساب: غير مفتوح";
    el.waStatus.className = "pill off";
    return null;
  }
  try {
    const r = await chrome.tabs.sendMessage(tab.id, { type: "wa:ping" });
    if (r && r.ok) {
      el.waStatus.textContent = "واتساب: متصل" + (r.chat ? " — " + r.chat : r.composer ? "" : " (افتح محادثة)");
      el.waStatus.className = "pill on";
      return r;
    }
  } catch (e) { /* الصفحة لم تحمّل سكربت الإضافة */ }
  el.waStatus.textContent = "واتساب: حدّث الصفحة (F5)";
  el.waStatus.className = "pill off";
  return null;
}
setInterval(refreshWaStatus, 3000);

/* ---------------- الإرسال ---------------- */
async function pushToWhatsApp(sendNow) {
  const text = el.compose.value.trim();
  if (!text) return say("اكتب رسالة أو تحدث أولاً.", "err");
  el.sendBtn.disabled = el.insertBtn.disabled = true;
  say(sendNow ? "جاري الإرسال..." : "جاري الإدخال...");
  try {
    const r = await toWa({ type: "wa:send", text, send: sendNow });
    if (!r || !r.ok) throw new Error((r && r.error) || "فشل غير معروف.");
    say(sendNow ? "تم الإرسال ✓" : "تم إدخال النص في واتساب. راجعه ثم اضغط إرسال هناك.", "ok");
    if (sendNow) { el.compose.value = ""; lastStaSentence = ""; }
  } catch (e) {
    say(e.message, "err");
  } finally {
    el.sendBtn.disabled = el.insertBtn.disabled = false;
  }
}
el.sendBtn.addEventListener("click", () => pushToWhatsApp(true));
el.insertBtn.addEventListener("click", () => pushToWhatsApp(false));
el.clearBtn.addEventListener("click", () => { el.compose.value = ""; el.interim.textContent = ""; lastStaSentence = ""; say(""); });

/* ---------------- صوت ← نص ---------------- */
let stt = null;

function appendCompose(text) {
  const t = String(text || "").trim();
  if (!t) return;
  el.compose.value = (el.compose.value.trim() ? el.compose.value.trim() + " " : "") + t;
  el.compose.classList.remove("pulse"); void el.compose.offsetWidth; el.compose.classList.add("pulse");
}

function setMicUi(on) {
  el.micBtn.textContent = on ? "⏹ إيقاف" : "🎤 تكلّم";
  el.micBtn.classList.toggle("rec", on);
}

function ensureStt() {
  if (stt) return stt;
  stt = new SpeechToText({
    lang: settings.sttLang, continuous: true, interimResults: true,
    onStart: () => { setMicUi(true); say("بسمعك... تكلم الآن"); },
    onInterim: (t) => { el.interim.textContent = t; },
    onFinal: ({ text }) => { appendCompose(text); el.interim.textContent = ""; },
    onError: (e) => {
      say(e.message, "err");
      if (e.code === SPEECH_ERROR_CODES.PERMISSION_DENIED) openPermissionsTab();
    },
    onEnd: () => { setMicUi(false); el.interim.textContent = ""; if (el.msg.className.indexOf("err") === -1) say(""); },
  });
  return stt;
}

el.micBtn.addEventListener("click", () => {
  if (!isSpeechRecognitionSupported()) return say("المتصفح لا يدعم التعرف على الصوت. استخدم Chrome.", "err");
  const s = ensureStt();
  if (s.isListening) { s.stop(); return; }
  s.setLanguage(settings.sttLang);
  s.start();
});

/* ---------------- إشارة ← نص (STA داخل اللوحة) ---------------- */
let staLoaded = false;
async function openSign() {
  el.signCard.classList.remove("hidden");
  if (!staLoaded) {
    staLoaded = true;
    try {
      const r = await fetch(chrome.runtime.getURL("vendor/mediapipe/vision_bundle.mjs"), { method: "HEAD" });
      if (!r.ok) throw new Error("missing");
    } catch (e) { el.vendorWarn.classList.remove("hidden"); }
    el.staFrame.src = chrome.runtime.getURL("sta/index.html");
  }
  el.signCard.scrollIntoView({ behavior: "smooth", block: "nearest" });
}
el.signBtn.addEventListener("click", () => (el.signCard.classList.contains("hidden") ? openSign() : el.signCard.classList.add("hidden")));
el.signClose.addEventListener("click", () => el.signCard.classList.add("hidden"));
el.signTab.addEventListener("click", () => chrome.tabs.create({ url: chrome.runtime.getURL("sta/index.html") }));

function onStaSentence(text) {
  const cur = el.compose.value;
  if (lastStaSentence && cur.trimEnd().endsWith(lastStaSentence)) {
    // نفس الجملة بصيغة بديلة: استبدلها بدل التكرار
    const idx = cur.lastIndexOf(lastStaSentence);
    el.compose.value = (cur.slice(0, idx) + text).trim();
  } else {
    appendCompose(text);
  }
  lastStaSentence = text;
  say("وصلت جملة من الإشارة. راجعها ثم اضغط إرسال.", "ok");
}

/* ---------------- الاستقبال ---------------- */
let tts = null;
let voiceProbeDone = false;

function isArabicVoice(voice) {
  return /^ar([-_]|$)/i.test(voice.lang || "");
}

// هل في صوت عربي مثبت في الجهاز؟ (لو مفيش، بنستخدم Gemini بدل الصمت)
async function hasSystemArabicVoice() {
  if (!isSpeechSynthesisSupported()) return false;
  let voices = window.speechSynthesis.getVoices();
  if (!voices.length && !voiceProbeDone) {
    voices = await loadVoices(800);
    voiceProbeDone = true;
  }
  return voices.some(isArabicVoice);
}

function stopAllSpeech() {
  stopGeminiSpeech();
  if (tts) tts.stop();
}

const VOICE_BUSY = "جاري تجهيز الصوت…";

function voiceMessage(noteEl, text, kind) {
  if (noteEl && noteEl.isConnected) noteEl.textContent = text || "";
  if (text) say(text, kind);
  else if (el.msg.textContent === VOICE_BUSY) say("");
}

async function speakText(text, noteEl) {
  const clean = String(text || "").trim();
  if (!clean) return;
  stopAllSpeech();
  const rate = Number(settings.ttsRate) || 1;

  // 1) صوت الجهاز العربي (لو موجود)
  if (await hasSystemArabicVoice()) {
    try {
      if (!tts) { tts = new TextToSpeech({ lang: "ar-SA", rate }); await tts.init(); }
      tts.setRate(rate);
      await tts.speak(clean);
      return;
    } catch (e) {
      if (e && e.code === "interrupted") return;
      /* لو فشل صوت الجهاز نكمل على Gemini */
    }
  }

  // 2) صوت Gemini (أونلاين، مفيش حاجة تتثبت)
  voiceMessage(noteEl, VOICE_BUSY);
  try {
    await speakWithGemini(clean, { key: settings.geminiKey, rate });
    voiceMessage(noteEl, "");
  } catch (e) {
    if (e && e.code === "INTERRUPTED") {
      if (noteEl && noteEl.isConnected && noteEl.textContent === VOICE_BUSY) noteEl.textContent = "";
      return;
    }
    voiceMessage(noteEl, describeTtsError(e), "err");
  }
}

async function playSigns(entryData, chipsEl, noteEl) {
  try {
    const r = await textToSignItems(entryData.text, { key: settings.geminiKey, useLlm: settings.useLlm });
    chipsEl.innerHTML = "";
    r.items.forEach((it) => {
      const c = document.createElement("span");
      c.className = "chip" + (it.url ? "" : " miss");
      c.textContent = it.word;
      chipsEl.appendChild(c);
    });
    if (r.warning) noteEl.textContent = r.warning + " (تمت المطابقة بدون ترتيب Gemini)";
    const playable = r.items.filter((i) => i.url);
    if (!playable.length) { noteEl.textContent = (noteEl.textContent ? noteEl.textContent + " — " : "") + "لا توجد إشارات لهذه الكلمات في القاموس."; return; }
    await toWa({ type: "wa:overlay", items: r.items.map((i) => ({ word: i.word, url: i.url })), speed: Number(settings.signSpeed) || 1 });
  } catch (e) {
    noteEl.textContent = e.message;
  }
}

function addLogEntry(data) {
  const empty = el.log.querySelector(".empty"); if (empty) empty.remove();
  const box = document.createElement("div");
  box.className = "entry";
  const txt = document.createElement("div"); txt.className = "txt"; txt.textContent = data.text;
  const chips = document.createElement("div"); chips.className = "chips";
  const note = document.createElement("div"); note.className = "note";
  const meta = document.createElement("div"); meta.className = "meta";
  const time = document.createElement("span");
  time.textContent = (data.chat ? data.chat + " · " : "") + new Date().toLocaleTimeString("ar-EG", { hour: "2-digit", minute: "2-digit" });
  const btns = document.createElement("span");
  const bSign = document.createElement("button"); bSign.className = "small"; bSign.textContent = "▶ إشارة";
  const bVoice = document.createElement("button"); bVoice.className = "small"; bVoice.textContent = "🔊 صوت";
  bSign.addEventListener("click", () => playSigns(data, chips, note));
  bVoice.addEventListener("click", () => speakText(data.text, note));
  btns.append(bSign, " ", bVoice);
  meta.append(time, btns);
  box.append(txt, meta, chips, note);
  el.log.prepend(box);
  while (el.log.children.length > 30) el.log.lastChild.remove();
  return { chips, note };
}

function onIncoming(data) {
  panelReceived += 1;
  if (!settings || settings.paused) return;
  let ui = null;
  if (settings.recvText) ui = addLogEntry(data);
  if (settings.recvVoice) speakText(data.text, ui ? ui.note : null);
  if (settings.recvSign) {
    const target = ui || (() => { const c = document.createElement("div"), n = document.createElement("div"); return { chips: c, note: n }; })();
    playSigns(data, target.chips, target.note);
  }
}

el.stopSign.addEventListener("click", () => toWa({ type: "wa:overlay-stop" }).catch(() => {}));

chrome.runtime.onMessage.addListener((msg) => {
  if (!msg || !msg.type) return;
  if (msg.type === "wa:incoming") onIncoming(msg);
  else if (msg.type === "sta:sentence") onStaSentence(String(msg.text || ""));
});

/* ---------------- الإعدادات ---------------- */
function fillSettings() {
  el.geminiKey.value = settings.geminiKey || "";
  el.sttLang.value = settings.sttLang;
  el.signSpeed.value = String(settings.signSpeed);
  el.ttsRate.value = String(settings.ttsRate);
  el.useLlm.checked = !!settings.useLlm;
  el.paused.checked = !!settings.paused;
  el.recvText.checked = !!settings.recvText;
  el.recvVoice.checked = !!settings.recvVoice;
  el.recvSign.checked = !!settings.recvSign;
  el.staSpeak.checked = !!settings.staSpeak;
}

function bindToggle(input, key) {
  input.addEventListener("change", async () => {
    settings[key] = input.type === "checkbox" ? input.checked : input.value;
    await setSettings({ [key]: settings[key] });
  });
}

async function init() {
  settings = await getSettings();
  for (const [code, label] of Object.entries(SUPPORTED_LANGUAGES)) {
    const o = document.createElement("option"); o.value = code; o.textContent = label; el.sttLang.appendChild(o);
  }
  fillSettings();
  ["paused", "recvText", "recvVoice", "recvSign", "staSpeak"].forEach((k) => bindToggle(el[k], k));
  el.sttLang.addEventListener("change", async () => { settings.sttLang = el.sttLang.value; await setSettings({ sttLang: settings.sttLang }); });
  el.signSpeed.addEventListener("change", async () => { settings.signSpeed = Number(el.signSpeed.value); await setSettings({ signSpeed: settings.signSpeed }); });
  el.ttsRate.addEventListener("change", async () => { settings.ttsRate = Number(el.ttsRate.value); await setSettings({ ttsRate: settings.ttsRate }); });
  el.useLlm.addEventListener("change", async () => { settings.useLlm = el.useLlm.checked; await setSettings({ useLlm: settings.useLlm }); });
  el.saveSettings.addEventListener("click", async () => {
    settings.geminiKey = el.geminiKey.value.trim();
    await setSettings({ geminiKey: settings.geminiKey });
    say(settings.geminiKey ? "تم حفظ الإعدادات." : "تم حذف المفتاح (سيُستخدم المفتاح الافتراضي).", "ok");
  });
  el.grantBtn.addEventListener("click", openPermissionsTab);
  el.diagBtn.addEventListener("click", async () => {
    const r = await refreshWaStatus();
    if (!r) { el.diag.textContent = "الإضافة لا ترى صفحة واتساب. افتح web.whatsapp.com ثم حدّث الصفحة (F5) وجرّب مرة أخرى."; return; }
    el.diag.textContent = JSON.stringify({ chat: r.chat, composerFound: r.composer, ...r.diag, panelReceived }, null, 1);
  });
  chrome.storage.onChanged.addListener(async () => { const keepKey = document.activeElement === el.geminiKey; settings = await getSettings(); if (!keepKey) fillSettings(); });

  try {
    const n = await loadDictionary();
    el.dictInfo.textContent = "القاموس: " + n + " إشارة. الفيديوهات تُقرأ من مجلد signs داخل الإضافة.";
  } catch (e) { el.dictInfo.textContent = "تعذر تحميل القاموس."; }
  refreshWaStatus();
}
init();

// نص عربي → قائمة إشارات (Gloss عبر Gemini ثم مطابقة القاموس). مأخوذ من وحدة (text & voice)-to-sign.
const GEMINI_URL = "https://generativelanguage.googleapis.com/v1beta/models/";
const GEMINI_MODELS = ["gemini-3.5-flash-lite", "gemini-3.8-flash", "gemini-2.5-flash"];
const LLM_TIMEOUT_MS = 20000;

let signs = [];
let signIndex = new Map();
let loaded = null;

export function normalizeArabic(text) {
  return String(text || "")
    .replace(/[\u064B-\u065F\u0670\u06D6-\u06ED]/g, "")
    .replace(/\u0640/g, "")
    .replace(/[أإآٱ]/g, "ا")
    .replace(/ى/g, "ي")
    .replace(/ة/g, "ه")
    .replace(/[^\u0621-\u064A\u0660-\u0669a-zA-Z0-9\s]/g, " ")
    .replace(/\s+/g, " ")
    .trim()
    .toLowerCase();
}

const stripAl = (w) => (w.length > 3 && w.startsWith("ال") ? w.slice(2) : w);
const splitWords = (t) => String(t || "").replace(/[^\p{L}\p{M}\p{N}\s]/gu, " ").split(/\s+/).filter(Boolean);

function buildIndex() {
  signIndex = new Map();
  for (const s of signs) {
    const k = normalizeArabic(s.word);
    if (k && !signIndex.has(k)) signIndex.set(k, s);
  }
  for (const s of signs) {
    for (const a of Array.isArray(s.aliases) ? s.aliases : []) {
      const k = normalizeArabic(a);
      if (k && !signIndex.has(k)) signIndex.set(k, s);
    }
  }
}

export function loadDictionary() {
  if (!loaded) {
    loaded = fetch(chrome.runtime.getURL("data/dictionary.json"))
      .then((r) => r.json())
      .then((d) => {
        signs = (d.signs || []).filter((s) => s && s.word && s.file);
        buildIndex();
        return signs.length;
      });
  }
  return loaded;
}

function findSign(token) {
  const n = normalizeArabic(token);
  if (!n) return null;
  if (signIndex.has(n)) return signIndex.get(n);
  const st = stripAl(n);
  return st !== n && signIndex.has(st) ? signIndex.get(st) : null;
}

function greedyMatch(words) {
  const res = [];
  for (let i = 0; i < words.length; ) {
    if (i + 1 < words.length) {
      const pair = words[i] + " " + words[i + 1];
      const ps = findSign(pair);
      if (ps) { res.push({ token: pair, sign: ps }); i += 2; continue; }
    }
    res.push({ token: words[i], sign: findSign(words[i]) });
    i += 1;
  }
  return res;
}

export function buildItems(glossList) {
  let items = [];
  for (const entry of glossList) {
    const whole = findSign(entry);
    if (whole) { items.push({ token: entry, sign: whole }); continue; }
    const words = splitWords(entry);
    if (words.length > 1) items = items.concat(greedyMatch(words));
    else if (words.length === 1) items.push({ token: words[0], sign: findSign(words[0]) });
  }
  return items;
}

function describeError(status, data) {
  const m = (data && data.error && data.error.message) || "";
  if (status === 400 && /api key/i.test(m)) return "مفتاح Gemini غير صحيح.";
  if (status === 401 || status === 403) return "المفتاح غير مسموح له بهذا النموذج (" + status + ").";
  if (status === 429) return "تجاوزت حد طلبات Gemini (429). انتظر دقيقة.";
  if (status >= 500) return "خادم Gemini مشغول (" + status + ").";
  return "خطأ من Gemini (" + status + ")" + (m ? ": " + m : "");
}

async function callGemini(model, key, sentence) {
  const vocabulary = signs.map((s) => s.word).join("، ");
  const systemText =
    "You convert Modern Standard Arabic or Egyptian Arabic sentences into Arabic Sign Language gloss.\n" +
    "Rules:\n1. Return ONLY a JSON array of Arabic strings, nothing else.\n" +
    "2. Keep only meaningful content words: nouns, verbs, adjectives, pronouns, numbers, question words.\n" +
    "3. Remove articles (ال), prepositions, conjunctions and auxiliary words that sign language does not use.\n" +
    "4. Convert every verb to its base present-tense third-person masculine singular form (examples: أكلت -> يأكل, بحب -> يحب).\n" +
    "5. Order the words the way sign language does: subject, then object, then verb.\n" +
    "6. If a word has the same meaning as a word in the provided dictionary list, use that dictionary word exactly as written.\n" +
    "7. Never add words that are not in the meaning of the sentence and never translate to another language.\n" +
    "Examples:\nSentence: أنا بحب أمي وأبي -> [\"أنا\",\"أم\",\"أب\",\"يحب\"]\n" +
    "Sentence: مرحبا يا صديقي كيف حالك -> [\"أهلا وسهلا\",\"صديق\",\"كيف\",\"حال\"]";
  const ctrl = new AbortController();
  const timer = setTimeout(() => ctrl.abort(), LLM_TIMEOUT_MS);
  let resp;
  try {
    resp = await fetch(GEMINI_URL + model + ":generateContent", {
      method: "POST",
      headers: { "Content-Type": "application/json", "x-goog-api-key": key },
      body: JSON.stringify({
        systemInstruction: { parts: [{ text: systemText }] },
        contents: [{ role: "user", parts: [{ text: "كلمات القاموس المتاحة: " + vocabulary + "\nالجملة: " + sentence }] }],
        generationConfig: { temperature: 0, responseMimeType: "application/json", responseSchema: { type: "ARRAY", items: { type: "STRING" } } },
      }),
      signal: ctrl.signal,
    });
  } catch (e) {
    throw Object.assign(new Error(e && e.name === "AbortError" ? "Gemini تأخر في الرد." : "تعذر الوصول إلى Gemini (الإنترنت؟)."), { retry: true });
  } finally { clearTimeout(timer); }
  let data = null;
  try { data = await resp.json(); } catch (e) { /* ignore */ }
  if (!resp.ok) throw Object.assign(new Error(describeError(resp.status, data)), { retry: resp.status === 404 || resp.status >= 500 || resp.status === 429 });
  const parts = data && data.candidates && data.candidates[0] && data.candidates[0].content && data.candidates[0].content.parts;
  if (!parts || !parts.length) throw Object.assign(new Error("رد Gemini فارغ."), { retry: true });
  const raw = parts.map((p) => p.text || "").join("").replace(/```json/gi, "").replace(/```/g, "").trim();
  let parsed = JSON.parse(raw);
  if (parsed && !Array.isArray(parsed) && Array.isArray(parsed.gloss)) parsed = parsed.gloss;
  const list = (Array.isArray(parsed) ? parsed : []).filter((w) => typeof w === "string" && w.trim()).map((w) => w.trim());
  if (!list.length) throw new Error("Gemini أرجع قائمة فارغة.");
  return list;
}

/** يرجع { items, gloss, usedLlm, warning } */
export async function textToSignItems(text, { key, useLlm }) {
  await loadDictionary();
  let gloss = null, usedLlm = false, warning = "";
  if (useLlm && key) {
    for (const model of GEMINI_MODELS) {
      try { gloss = await callGemini(model, key, text); usedLlm = true; warning = ""; break; }
      catch (e) { warning = e.message; if (!e.retry) break; }
    }
  } else if (useLlm && !key) {
    warning = "لا يوجد مفتاح Gemini.";
  }
  if (!gloss) gloss = splitWords(text);
  const items = buildItems(gloss).map((it) => ({
    word: it.sign ? it.sign.word : it.token,
    url: it.sign ? chrome.runtime.getURL(it.sign.file) : null,
    token: it.token,
  }));
  return { items, gloss, usedLlm, warning };
}

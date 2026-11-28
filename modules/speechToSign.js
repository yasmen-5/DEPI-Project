/**
 * ====== CONTRACT ======
 *
 * speechToSignSequence(options?) -> Promise<{ text, gloss, sequence }>
 * arabicToGloss(text) -> Promise<string>
 *
 * arabicToGloss: لو مفتاح Gemini موجود في صفحة الإعدادات بيبسّط الجملة لـ Gloss،
 * ولو المفتاح مش موجود أو حصل أي خطأ بيرجّع النص الأصلي (الإضافة ما بتقفش).
 */

import { startListening } from './speechToText.js';
import { textToSignSequence } from './textToSign.js';

const DEFAULT_MODEL = 'gemini-2.5-flash';
const GEMINI_BASE = 'https://generativelanguage.googleapis.com/v1beta/models/';
const TIMEOUT_MS = 6000;

async function getSettings() {
  if (typeof chrome === 'undefined' || !chrome.storage || !chrome.storage.local) {
    return { apiKey: '', model: DEFAULT_MODEL };
  }
  const stored = await chrome.storage.local.get(['geminiApiKey', 'geminiModel']);
  return {
    apiKey: String(stored.geminiApiKey || '').trim(),
    model: String(stored.geminiModel || DEFAULT_MODEL).trim() || DEFAULT_MODEL
  };
}

function buildPrompt(text) {
  return [
    'أنت مساعد لترجمة العربية الفصحى إلى تسلسل كلمات (Gloss) مناسب للغة الإشارة العربية.',
    'القواعد: احذف حروف الجر وأدوات الربط والكلمات غير الضرورية، واستخدم الفعل بصيغته الأساسية،',
    'وحافظ على المعنى بأقل عدد من الكلمات.',
    'أعد الكلمات فقط مفصولة بمسافة، بدون علامات ترقيم أو شرح أو أسطر إضافية.',
    `الجملة: ${text}`
  ].join('\n');
}

export async function arabicToGloss(text) {
  const clean = String(text || '').trim();
  if (!clean) return '';

  try {
    const { apiKey, model } = await getSettings();
    if (!apiKey) return clean;

    const controller = new AbortController();
    const timer = setTimeout(() => controller.abort(), TIMEOUT_MS);

    const response = await fetch(`${GEMINI_BASE}${encodeURIComponent(model)}:generateContent`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json', 'x-goog-api-key': apiKey },
      body: JSON.stringify({
        contents: [{ parts: [{ text: buildPrompt(clean) }] }],
        generationConfig: { temperature: 0, maxOutputTokens: 120 }
      }),
      signal: controller.signal
    });
    clearTimeout(timer);

    if (!response.ok) return clean;

    const data = await response.json();
    const raw =
      data &&
      data.candidates &&
      data.candidates[0] &&
      data.candidates[0].content &&
      data.candidates[0].content.parts &&
      data.candidates[0].content.parts[0] &&
      data.candidates[0].content.parts[0].text;

    const gloss = String(raw || '')
      .replace(/[\[\]|=\r\n]+/g, ' ')
      .replace(/[،,.؟?!؛:;"'()«»]/g, ' ')
      .replace(/\s+/g, ' ')
      .trim();

    return gloss || clean;
  } catch (err) {
    return clean;
  }
}

export async function speechToSignSequence(options = {}) {
  const text = await startListening(options);
  const gloss = await arabicToGloss(text);
  const sequence = gloss ? await textToSignSequence(gloss) : [];
  return { text, gloss, sequence };
}
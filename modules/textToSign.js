/**
 * ====== CONTRACT ======
 *
 * textToSignSequence(text: string) -> Promise<SignItem[]>
 *
 * SignItem = {
 *   type     : 'word' | 'letter'   // letter = تهجئة بالحروف (Fallback)
 *   text     : string              // النص المعروض
 *   src      : string | null       // رابط كامل لملف الإشارة (gif/png/webm/mp4) أو null لو غير موجود
 *   emoji    : string | null       // رمز بديل يظهر لو الملف مش موجود
 *   duration : number              // مدة العرض بالملي ثانية
 * }
 *
 * الوحدة بتقرأ assets/dictionary.json. لما عضو 6 يجهز الفيديوهات يحطها في assets/signs/
 * ويحدّث dictionary.json فقط، ومش لازم أي تعديل في الكود.
 */

const DICTIONARY_URL = new URL('../assets/dictionary.json', import.meta.url);
const ASSETS_BASE = new URL('../assets/', import.meta.url);

let dictionaryPromise = null;

export function normalizeArabic(input) {
  return String(input || '')
    .replace(/[\u064B-\u065F\u0670\u0640]/g, '')
    .replace(/[أإآٱ]/g, 'ا')
    .replace(/ى/g, 'ي')
    .replace(/ة/g, 'ه')
    .replace(/[^\u0621-\u063A\u0641-\u064A\u0660-\u0669a-zA-Z0-9\s]/g, ' ')
    .replace(/\s+/g, ' ')
    .trim();
}

function loadDictionary() {
  if (!dictionaryPromise) {
    dictionaryPromise = fetch(DICTIONARY_URL)
      .then((response) => {
        if (!response.ok) throw new Error('تعذر تحميل dictionary.json');
        return response.json();
      })
      .then((raw) => {
        const words = new Map();
        let maxWords = 1;

        Object.entries(raw.words || {}).forEach(([key, entry]) => {
          const normalized = normalizeArabic(key);
          words.set(normalized, entry);
          maxWords = Math.max(maxWords, normalized.split(' ').length);
        });

        const letters = new Map();
        Object.entries(raw.letters || {}).forEach(([key, entry]) => {
          letters.set(normalizeArabic(key), entry);
        });

        return { words, letters, maxWords, defaults: raw.defaults || {} };
      })
      .catch((err) => {
        dictionaryPromise = null;
        throw err;
      });
  }
  return dictionaryPromise;
}

function makeItem(type, text, entry, defaults) {
  const file = entry && entry.file ? entry.file : null;
  const fallbackDuration = type === 'letter' ? defaults.letterDuration || 900 : defaults.wordDuration || 1600;
  return {
    type,
    text,
    src: file ? new URL(file, ASSETS_BASE).href : null,
    emoji: (entry && entry.emoji) || null,
    duration: (entry && entry.duration) || fallbackDuration
  };
}

export async function textToSignSequence(text) {
  const dictionary = await loadDictionary();
  const tokens = normalizeArabic(text).split(' ').filter(Boolean);
  const sequence = [];

  let i = 0;
  while (i < tokens.length) {
    let matched = false;

    for (let n = Math.min(dictionary.maxWords, tokens.length - i); n >= 1; n--) {
      const phrase = tokens.slice(i, i + n).join(' ');
      const entry = dictionary.words.get(phrase);
      if (entry) {
        sequence.push(makeItem('word', entry.label || phrase, entry, dictionary.defaults));
        i += n;
        matched = true;
        break;
      }
    }

    if (matched) continue;

    for (const char of tokens[i]) {
      sequence.push(makeItem('letter', char, dictionary.letters.get(char), dictionary.defaults));
    }
    i += 1;
  }

  return sequence;
}
/**
 * textToSpeech.js
 * وحدة تحويل النص إلى صوت (Text → Speech) — عضو 2
 *
 * الاعتماد: Web Speech API (window.speechSynthesis) فقط.
 * بدون سيرفرات أو مكتبات خارجية.
 *
 * مشكلة Chrome المعروفة: قائمة الأصوات (getVoices) بتكون فاضية أول ما الصفحة تفتح
 * وبتتحمل بعدين بشكل غير متزامن، ويصدر حدث voiceschanged. الوحدة دي بتنتظر التحميل
 * وبتعمل fallback بالـ polling لو الحدث ما صدرش.
 *
 * الاستخدام السريع:
 *   import { speak, stopSpeaking } from './textToSpeech.js';
 *   await speak('مرحبا كيف حالك', { rate: 0.9 });
 *   stopSpeaking();
 *
 * الاستخدام المتقدم:
 *   import { TextToSpeech } from './textToSpeech.js';
 *   const tts = new TextToSpeech({ lang: 'ar-SA', rate: 1 });
 *   await tts.init();
 *   const voices = tts.getArabicVoices();
 *   tts.setVoice(voices[0].voiceURI);
 *   await tts.speak('السلام عليكم');
 */

export const DEFAULT_LANG = 'ar-SA';
export const MIN_RATE = 0.5;
export const MAX_RATE = 2;
export const DEFAULT_RATE = 1;

export const TTS_ERROR_CODES = Object.freeze({
  UNSUPPORTED: 'unsupported',
  EMPTY_TEXT: 'empty-text',
  NO_VOICES: 'no-voices',
  INTERRUPTED: 'interrupted',
  SYNTHESIS_FAILED: 'synthesis-failed',
});

const ERROR_MESSAGES = Object.freeze({
  [TTS_ERROR_CODES.UNSUPPORTED]:
    'المتصفح لا يدعم النطق الصوتي (speechSynthesis). استخدم Google Chrome أو Microsoft Edge.',
  [TTS_ERROR_CODES.EMPTY_TEXT]: 'النص فارغ. اكتب نصاً عربياً أولاً.',
  [TTS_ERROR_CODES.NO_VOICES]:
    'لم يتم العثور على أي أصوات في المتصفح. تأكد من تثبيت حزمة أصوات النظام.',
  [TTS_ERROR_CODES.INTERRUPTED]: 'تم إيقاف النطق.',
  [TTS_ERROR_CODES.SYNTHESIS_FAILED]: 'فشل النطق الصوتي. جرّب صوتاً آخر.',
});

export class TextToSpeechError extends Error {
  /**
   * @param {string} code أحد قيم TTS_ERROR_CODES
   * @param {string} [message]
   * @param {unknown} [originalError]
   */
  constructor(code, message, originalError = null) {
    super(message ?? ERROR_MESSAGES[code] ?? ERROR_MESSAGES[TTS_ERROR_CODES.SYNTHESIS_FAILED]);
    this.name = 'TextToSpeechError';
    this.code = code;
    this.originalError = originalError;
  }
}

/** هل المتصفح يدعم speechSynthesis؟ */
export function isSpeechSynthesisSupported() {
  return (
    typeof window !== 'undefined' &&
    'speechSynthesis' in window &&
    typeof window.SpeechSynthesisUtterance === 'function'
  );
}

function clampRate(rate) {
  const value = Number(rate);
  if (!Number.isFinite(value)) return DEFAULT_RATE;
  return Math.min(MAX_RATE, Math.max(MIN_RATE, value));
}

function isArabicVoice(voice) {
  return /^ar([-_]|$)/i.test(voice.lang);
}

/**
 * انتظار تحميل أصوات المتصفح (حل مشكلة Chrome غير المتزامنة).
 * @param {number} [timeoutMs=3000]
 * @returns {Promise<SpeechSynthesisVoice[]>} قد تكون فاضية لو انتهت المهلة
 */
export function loadVoices(timeoutMs = 3000) {
  return new Promise((resolve) => {
    if (!isSpeechSynthesisSupported()) {
      resolve([]);
      return;
    }

    const synth = window.speechSynthesis;
    const existing = synth.getVoices();
    if (existing.length > 0) {
      resolve(existing);
      return;
    }

    let done = false;
    let poll = null;
    let timer = null;

    const finish = () => {
      if (done) return;
      done = true;
      synth.removeEventListener('voiceschanged', onChanged);
      clearInterval(poll);
      clearTimeout(timer);
      resolve(synth.getVoices());
    };

    const onChanged = () => {
      if (synth.getVoices().length > 0) finish();
    };

    synth.addEventListener('voiceschanged', onChanged);
    // احتياطي: بعض النسخ ما بتصدرش voiceschanged
    poll = setInterval(onChanged, 250);
    timer = setTimeout(finish, timeoutMs);
  });
}

/**
 * اختيار أفضل صوت عربي من قائمة أصوات.
 * الأولوية: تطابق اللغة المطلوبة تماماً، ثم ar-SA، ثم أي عربي.
 * وداخل كل مستوى: أصوات جوجل/مايكروسوفت Online (الأعلى جودة) ثم الصوت الافتراضي.
 * @param {SpeechSynthesisVoice[]} voices
 * @param {string} [preferredLang='ar-SA']
 * @returns {SpeechSynthesisVoice|null}
 */
export function pickBestArabicVoice(voices, preferredLang = DEFAULT_LANG) {
  const arabic = voices.filter(isArabicVoice);
  if (arabic.length === 0) return null;

  const normalize = (lang) => lang.replace('_', '-').toLowerCase();
  const preferred = normalize(preferredLang);

  const score = (voice) => {
    let points = 0;
    const lang = normalize(voice.lang);
    if (lang === preferred) points += 100;
    else if (lang === 'ar-sa') points += 60;
    else if (lang === 'ar') points += 30;

    const name = voice.name.toLowerCase();
    if (name.includes('google')) points += 25;
    if (name.includes('online') || name.includes('natural')) points += 25;
    if (!voice.localService) points += 5;
    if (voice.default) points += 3;
    return points;
  };

  return [...arabic].sort((a, b) => score(b) - score(a))[0];
}

export class TextToSpeech {
  #voices = [];
  #voice = null;
  #lang;
  #rate;
  #pitch;
  #volume;
  #ready = false;
  #currentReject = null;
  #keepAliveTimer = null;

  /**
   * @param {object} [options]
   * @param {string} [options.lang='ar-SA']
   * @param {number} [options.rate=1] من 0.5 إلى 2
   * @param {number} [options.pitch=1] من 0 إلى 2
   * @param {number} [options.volume=1] من 0 إلى 1
   */
  constructor({ lang = DEFAULT_LANG, rate = DEFAULT_RATE, pitch = 1, volume = 1 } = {}) {
    this.#lang = lang;
    this.#rate = clampRate(rate);
    this.#pitch = pitch;
    this.#volume = volume;
  }

  get isSupported() {
    return isSpeechSynthesisSupported();
  }

  get isReady() {
    return this.#ready;
  }

  get isSpeaking() {
    return this.isSupported && window.speechSynthesis.speaking;
  }

  get rate() {
    return this.#rate;
  }

  get voice() {
    return this.#voice;
  }

  /**
   * تحميل الأصوات واختيار أفضل صوت عربي تلقائياً. يُستدعى مرة قبل الاستخدام (speak تناديه تلقائياً).
   * @returns {Promise<SpeechSynthesisVoice[]>} الأصوات العربية المتاحة
   */
  async init() {
    if (!this.isSupported) {
      throw new TextToSpeechError(TTS_ERROR_CODES.UNSUPPORTED);
    }
    this.#voices = await loadVoices();
    this.#ready = true;
    // لا نغيّر الصوت لو المستخدم اختاره يدوياً قبل كده وما زال موجوداً
    const stillExists =
      this.#voice && this.#voices.some((v) => v.voiceURI === this.#voice.voiceURI);
    if (!stillExists) {
      this.#voice = pickBestArabicVoice(this.#voices, this.#lang);
    }
    return this.getArabicVoices();
  }

  /** كل الأصوات العربية المتاحة */
  getArabicVoices() {
    return this.#voices.filter(isArabicVoice);
  }

  /** كل الأصوات المتاحة (لأغراض التشخيص) */
  getAllVoices() {
    return [...this.#voices];
  }

  /**
   * اختيار صوت بعينه.
   * @param {string|null} voiceURI قيمة voiceURI، أو null للرجوع للاختيار التلقائي
   * @returns {boolean} true لو الصوت موجود
   */
  setVoice(voiceURI) {
    if (voiceURI === null) {
      this.#voice = pickBestArabicVoice(this.#voices, this.#lang);
      return this.#voice !== null;
    }
    const match = this.#voices.find((v) => v.voiceURI === voiceURI);
    if (!match) return false;
    this.#voice = match;
    return true;
  }

  /** ضبط سرعة النطق (0.5 — 2). تسري على النطق القادم. */
  setRate(rate) {
    this.#rate = clampRate(rate);
    return this.#rate;
  }

  /**
   * نطق نص عربي. يعيد Promise يتحقق عند انتهاء النطق.
   * لو استُدعيت وفيه نطق شغال، يتم إيقاف القديم وبدء الجديد.
   * @param {string} text
   * @param {object} [overrides]
   * @param {number} [overrides.rate]
   * @param {string} [overrides.voiceURI]
   * @param {() => void} [overrides.onStart]
   * @param {() => void} [overrides.onEnd]
   * @param {(event: {charIndex: number}) => void} [overrides.onBoundary]
   * @returns {Promise<void>}
   */
  async speak(text, { rate, voiceURI, onStart, onEnd, onBoundary } = {}) {
    if (!this.isSupported) {
      throw new TextToSpeechError(TTS_ERROR_CODES.UNSUPPORTED);
    }
    const clean = typeof text === 'string' ? text.trim() : '';
    if (!clean) {
      throw new TextToSpeechError(TTS_ERROR_CODES.EMPTY_TEXT);
    }

    if (!this.#ready) await this.init();

    let voice = this.#voice;
    if (voiceURI) {
      voice = this.#voices.find((v) => v.voiceURI === voiceURI) ?? voice;
    }

    if (!voice && this.getArabicVoices().length === 0) {
      // مفيش صوت عربي: بنكمل بإعداد lang فقط، المتصفح هيحاول، لكن نبلّغ لو مفيش أصوات أصلاً
      if (this.#voices.length === 0) {
        throw new TextToSpeechError(TTS_ERROR_CODES.NO_VOICES);
      }
    }

    // نلغي النطق القديم فقط لو فيه نطق شغال (cancel() ثم speak() فوراً بيتجاهل الكلام في بعض نسخ Chrome)
    if (window.speechSynthesis.speaking || window.speechSynthesis.pending) {
      this.stop();
    }

    return new Promise((resolve, reject) => {
      const synth = window.speechSynthesis;
      const utterance = new SpeechSynthesisUtterance(clean);
      utterance.lang = voice ? voice.lang : this.#lang;
      if (voice) utterance.voice = voice;
      utterance.rate = clampRate(rate ?? this.#rate);
      utterance.pitch = this.#pitch;
      utterance.volume = this.#volume;

      let finished = false;
      const cleanup = () => {
        finished = true;
        this.#currentReject = null;
        this.#stopKeepAlive();
      };

      this.#currentReject = (error) => {
        if (finished) return;
        cleanup();
        reject(error);
      };

      utterance.onstart = () => onStart?.();
      utterance.onboundary = (event) => onBoundary?.({ charIndex: event.charIndex });
      utterance.onend = () => {
        if (finished) return;
        cleanup();
        onEnd?.();
        resolve();
      };
      utterance.onerror = (event) => {
        if (finished) return;
        cleanup();
        if (event.error === 'interrupted' || event.error === 'canceled') {
          reject(new TextToSpeechError(TTS_ERROR_CODES.INTERRUPTED, undefined, event));
        } else {
          reject(new TextToSpeechError(TTS_ERROR_CODES.SYNTHESIS_FAILED, undefined, event));
        }
      };

      // Chrome يوقف النطق الطويل (>15 ثانية) بشكل عشوائي؛ pause/resume دورياً يمنع ده
      this.#startKeepAlive();
      synth.speak(utterance);
    });
  }

  /** إيقاف النطق الحالي فوراً */
  stop() {
    if (!this.isSupported) return;
    const rejectCurrent = this.#currentReject;
    window.speechSynthesis.cancel();
    this.#stopKeepAlive();
    rejectCurrent?.(new TextToSpeechError(TTS_ERROR_CODES.INTERRUPTED));
  }

  pause() {
    if (this.isSupported) window.speechSynthesis.pause();
  }

  resume() {
    if (this.isSupported) window.speechSynthesis.resume();
  }

  #startKeepAlive() {
    this.#stopKeepAlive();
    this.#keepAliveTimer = setInterval(() => {
      const synth = window.speechSynthesis;
      if (synth.speaking && !synth.paused) {
        synth.pause();
        synth.resume();
      }
    }, 10000);
  }

  #stopKeepAlive() {
    if (this.#keepAliveTimer !== null) {
      clearInterval(this.#keepAliveTimer);
      this.#keepAliveTimer = null;
    }
  }
}

/* ---------- دوال مساعدة سريعة (نسخة مشتركة واحدة) ---------- */

let sharedInstance = null;

function getShared() {
  if (!sharedInstance) sharedInstance = new TextToSpeech();
  return sharedInstance;
}

/**
 * نطق نص عربي بأفضل صوت متاح.
 * @param {string} text
 * @param {{rate?: number, voiceURI?: string}} [options]
 * @returns {Promise<void>}
 */
export function speak(text, options = {}) {
  return getShared().speak(text, options);
}

/** إيقاف أي نطق شغال حالياً */
export function stopSpeaking() {
  if (sharedInstance) sharedInstance.stop();
  else if (isSpeechSynthesisSupported()) window.speechSynthesis.cancel();
}

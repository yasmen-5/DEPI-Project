/**
 * speechToText.js
 * وحدة تحويل الصوت إلى نص (Speech → Text) — عضو 1
 *
 * الاعتماد: Web Speech API (SpeechRecognition / webkitSpeechRecognition) فقط.
 * بدون سيرفرات أو مكتبات خارجية. تعمل في Chrome و Edge.
 *
 * ملاحظة: Chrome يرسل الصوت لسيرفرات جوجل للتعرف عليه، فالخدمة تحتاج إنترنت.
 *
 * الاستخدام السريع (مرة واحدة):
 *   import { listenOnce } from './speechToText.js';
 *   const text = await listenOnce({ lang: 'ar-SA' });
 *
 * الاستخدام المستمر (مع نتائج لحظية):
 *   import { SpeechToText } from './speechToText.js';
 *   const stt = new SpeechToText({
 *     lang: 'ar-SA',
 *     onInterim: (text) => console.log('مؤقت:', text),
 *     onFinal: ({ text }) => console.log('نهائي:', text),
 *     onError: (err) => console.error(err.code, err.message),
 *     onEnd: ({ transcript }) => console.log('انتهى:', transcript),
 *   });
 *   stt.start();
 *   // ... لاحقاً
 *   stt.stop();
 */

export const DEFAULT_LANG = 'ar-SA';

export const SUPPORTED_LANGUAGES = Object.freeze({
  'ar-SA': 'العربية الفصحى (السعودية)',
  'ar-EG': 'العربية (مصر)',
});

export const SPEECH_ERROR_CODES = Object.freeze({
  UNSUPPORTED: 'unsupported',
  PERMISSION_DENIED: 'permission-denied',
  NO_MICROPHONE: 'no-microphone',
  NO_SPEECH: 'no-speech',
  NETWORK: 'network',
  LANGUAGE_NOT_SUPPORTED: 'language-not-supported',
  ABORTED: 'aborted',
  UNKNOWN: 'unknown',
});

const ERROR_MESSAGES = Object.freeze({
  [SPEECH_ERROR_CODES.UNSUPPORTED]:
    'المتصفح لا يدعم التعرف على الصوت. استخدم Google Chrome أو Microsoft Edge بنسخة حديثة.',
  [SPEECH_ERROR_CODES.PERMISSION_DENIED]:
    'تم رفض صلاحية الميكروفون. اضغط على أيقونة القفل بجوار عنوان الصفحة، اسمح باستخدام الميكروفون، ثم أعد المحاولة.',
  [SPEECH_ERROR_CODES.NO_MICROPHONE]:
    'لا يوجد ميكروفون متصل أو لا يمكن الوصول إليه. تأكد من توصيله ومن إعدادات الصوت في النظام.',
  [SPEECH_ERROR_CODES.NO_SPEECH]:
    'لم يتم التقاط أي صوت. تحدث بوضوح بالقرب من الميكروفون ثم أعد المحاولة.',
  [SPEECH_ERROR_CODES.NETWORK]:
    'تعذر الاتصال بخدمة التعرف على الصوت. تأكد من اتصالك بالإنترنت (الخدمة تعمل عبر سيرفرات جوجل).',
  [SPEECH_ERROR_CODES.LANGUAGE_NOT_SUPPORTED]:
    'اللغة المختارة غير مدعومة في هذا المتصفح. جرّب ar-SA أو ar-EG.',
  [SPEECH_ERROR_CODES.ABORTED]: 'تم إيقاف التسجيل.',
  [SPEECH_ERROR_CODES.UNKNOWN]: 'حدث خطأ غير متوقع أثناء التعرف على الصوت.',
});

/** تحويل أكواد أخطاء المتصفح إلى أكوادنا الموحدة */
const BROWSER_ERROR_MAP = Object.freeze({
  'not-allowed': SPEECH_ERROR_CODES.PERMISSION_DENIED,
  'service-not-allowed': SPEECH_ERROR_CODES.PERMISSION_DENIED,
  'audio-capture': SPEECH_ERROR_CODES.NO_MICROPHONE,
  'no-speech': SPEECH_ERROR_CODES.NO_SPEECH,
  network: SPEECH_ERROR_CODES.NETWORK,
  'language-not-supported': SPEECH_ERROR_CODES.LANGUAGE_NOT_SUPPORTED,
  aborted: SPEECH_ERROR_CODES.ABORTED,
});

export class SpeechToTextError extends Error {
  /**
   * @param {string} code أحد قيم SPEECH_ERROR_CODES
   * @param {string} [message] رسالة عربية للمستخدم (افتراضية حسب الكود)
   * @param {unknown} [originalError] الخطأ الأصلي من المتصفح
   */
  constructor(code, message, originalError = null) {
    super(message ?? ERROR_MESSAGES[code] ?? ERROR_MESSAGES[SPEECH_ERROR_CODES.UNKNOWN]);
    this.name = 'SpeechToTextError';
    this.code = code;
    this.originalError = originalError;
  }
}

function getRecognitionConstructor() {
  if (typeof window === 'undefined') return null;
  return window.SpeechRecognition || window.webkitSpeechRecognition || null;
}

/** هل المتصفح يدعم التعرف على الصوت؟ */
export function isSpeechRecognitionSupported() {
  return getRecognitionConstructor() !== null;
}

function assertValidLang(lang) {
  if (typeof lang !== 'string' || !/^ar(-[A-Za-z]{2})?$/.test(lang)) {
    throw new RangeError(
      `لغة غير صالحة: "${lang}". استخدم رمزاً عربياً مثل ar-SA أو ar-EG.`
    );
  }
}

export class SpeechToText {
  #recognition = null;
  #active = false;
  #stopRequested = false;
  #finalTranscript = '';
  #lang;
  #continuous;
  #interimResults;
  #handlers;

  /**
   * @param {object} [options]
   * @param {string} [options.lang='ar-SA'] ar-SA أو ar-EG
   * @param {boolean} [options.continuous=true] الاستمرار في الاستماع بعد أول جملة
   * @param {boolean} [options.interimResults=true] إظهار النتائج اللحظية أثناء الكلام
   * @param {() => void} [options.onStart] عند بدء الاستماع فعلياً
   * @param {(text: string) => void} [options.onInterim] نص مؤقت أثناء الكلام
   * @param {(result: {text: string, confidence: number, transcript: string}) => void} [options.onFinal]
   *        جملة نهائية (text) + النص التراكمي لهذه الجلسة (transcript)
   * @param {(error: SpeechToTextError) => void} [options.onError]
   * @param {(info: {transcript: string}) => void} [options.onEnd] عند انتهاء الجلسة
   */
  constructor({
    lang = DEFAULT_LANG,
    continuous = true,
    interimResults = true,
    onStart,
    onInterim,
    onFinal,
    onError,
    onEnd,
  } = {}) {
    assertValidLang(lang);
    this.#lang = lang;
    this.#continuous = continuous;
    this.#interimResults = interimResults;
    this.#handlers = { onStart, onInterim, onFinal, onError, onEnd };
  }

  get lang() {
    return this.#lang;
  }

  get isListening() {
    return this.#active;
  }

  /** النص النهائي المتراكم في الجلسة الحالية/الأخيرة */
  get transcript() {
    return this.#finalTranscript.trim();
  }

  /** تغيير اللغة. إذا كان التسجيل شغالاً يسري التغيير من الجلسة القادمة. */
  setLanguage(lang) {
    assertValidLang(lang);
    this.#lang = lang;
  }

  /**
   * بدء الاستماع.
   * @returns {boolean} true لو بدأت المحاولة، false لو فشلت (الخطأ يصل عبر onError)
   */
  start() {
    if (this.#active) return false;

    const RecognitionCtor = getRecognitionConstructor();
    if (!RecognitionCtor) {
      this.#emitError(SPEECH_ERROR_CODES.UNSUPPORTED);
      return false;
    }

    if (typeof navigator !== 'undefined' && navigator.onLine === false) {
      this.#emitError(SPEECH_ERROR_CODES.NETWORK);
      return false;
    }

    const recognition = new RecognitionCtor();
    recognition.lang = this.#lang;
    recognition.continuous = this.#continuous;
    recognition.interimResults = this.#interimResults;
    recognition.maxAlternatives = 1;

    this.#finalTranscript = '';
    this.#stopRequested = false;

    recognition.onstart = () => {
      this.#emit('onStart');
    };

    recognition.onresult = (event) => {
      let interim = '';
      for (let i = event.resultIndex; i < event.results.length; i += 1) {
        const result = event.results[i];
        const alternative = result[0];
        if (result.isFinal) {
          const text = alternative.transcript.trim();
          if (text) {
            this.#finalTranscript += `${text} `;
            this.#emit('onFinal', {
              text,
              confidence: alternative.confidence,
              transcript: this.#finalTranscript.trim(),
            });
          }
        } else {
          interim += alternative.transcript;
        }
      }
      if (interim.trim()) {
        this.#emit('onInterim', interim.trim());
      }
    };

    recognition.onerror = (event) => {
      const code = BROWSER_ERROR_MAP[event.error] ?? SPEECH_ERROR_CODES.UNKNOWN;
      // الإيقاف اليدوي ينتج أحياناً خطأ aborted — مش خطأ حقيقي
      if (code === SPEECH_ERROR_CODES.ABORTED && this.#stopRequested) return;
      this.#emitError(code, event);
    };

    recognition.onend = () => {
      if (this.#recognition !== recognition) return;
      this.#recognition = null;
      this.#active = false;
      this.#emit('onEnd', { transcript: this.#finalTranscript.trim() });
    };

    this.#recognition = recognition;
    this.#active = true;

    try {
      recognition.start();
    } catch (error) {
      this.#recognition = null;
      this.#active = false;
      this.#emitError(SPEECH_ERROR_CODES.UNKNOWN, error);
      return false;
    }
    return true;
  }

  /** إيقاف الاستماع مع إنهاء آخر جملة (تظهر النتيجة النهائية ثم onEnd) */
  stop() {
    if (!this.#recognition || !this.#active) return;
    this.#stopRequested = true;
    try {
      this.#recognition.stop();
    } catch {
      /* لا شيء */
    }
  }

  /** إلغاء فوري بدون انتظار آخر نتيجة */
  abort() {
    if (!this.#recognition || !this.#active) return;
    this.#stopRequested = true;
    try {
      this.#recognition.abort();
    } catch {
      /* لا شيء */
    }
  }

  #emit(name, payload) {
    try {
      this.#handlers[name]?.(payload);
    } catch (error) {
      console.error(`[SpeechToText] خطأ داخل ${name}:`, error);
    }
  }

  #emitError(code, originalError = null) {
    this.#emit('onError', new SpeechToTextError(code, undefined, originalError));
  }
}

/**
 * جلسة استماع واحدة تُرجع النص كاملاً.
 * @param {object} [options]
 * @param {string} [options.lang='ar-SA']
 * @param {number} [options.timeoutMs=15000] أقصى مدة استماع قبل الإيقاف التلقائي
 * @returns {Promise<string>} النص العربي، أو يُرفض بـ SpeechToTextError
 */
export function listenOnce({ lang = DEFAULT_LANG, timeoutMs = 15000 } = {}) {
  return new Promise((resolve, reject) => {
    let settled = false;
    let lastError = null;
    let timer = null;

    const settle = (fn, value) => {
      if (settled) return;
      settled = true;
      clearTimeout(timer);
      fn(value);
    };

    const stt = new SpeechToText({
      lang,
      continuous: false,
      interimResults: false,
      onError: (error) => {
        lastError = error;
      },
      onEnd: ({ transcript }) => {
        if (lastError) {
          settle(reject, lastError);
        } else if (!transcript) {
          settle(reject, new SpeechToTextError(SPEECH_ERROR_CODES.NO_SPEECH));
        } else {
          settle(resolve, transcript);
        }
      },
    });

    timer = setTimeout(() => stt.stop(), timeoutMs);

    if (!stt.start()) {
      settle(reject, lastError ?? new SpeechToTextError(SPEECH_ERROR_CODES.UNKNOWN));
    }
  });
}

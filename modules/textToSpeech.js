/**
 * ====== CONTRACT ======
 *
 * speak(text, options?) -> Promise<void>
 *   options.lang      : الافتراضي 'ar-SA'
 *   options.rate      : سرعة النطق (0.1 – 10)، الافتراضي 1
 *   options.pitch     : درجة الصوت (0 – 2)، الافتراضي 1
 *   options.volume    : مستوى الصوت (0 – 1)، الافتراضي 1
 *   options.voiceName : اسم صوت محدد (اختياري)
 *   - يحل الـ Promise عند انتهاء النطق أو عند إيقافه بـ stopSpeaking().
 *
 * stopSpeaking() -> void
 *
 * هذا الملف تنفيذ حقيقي بسيط على speechSynthesis (مش Stub)، تقدر عضو 2 تحسّنه وتستبدله.
 * لو الجهاز مفيهوش صوت عربي، المتصفح هيستخدم الصوت الافتراضي (النطق ممكن يكون ضعيف).
 */

const DEFAULTS = { lang: 'ar-SA', rate: 1, pitch: 1, volume: 1, voiceName: null };

function loadVoices() {
  return new Promise((resolve) => {
    const synth = window.speechSynthesis;
    const existing = synth.getVoices();
    if (existing.length) {
      resolve(existing);
      return;
    }
    const onChange = () => {
      synth.removeEventListener('voiceschanged', onChange);
      resolve(synth.getVoices());
    };
    synth.addEventListener('voiceschanged', onChange);
    setTimeout(() => {
      synth.removeEventListener('voiceschanged', onChange);
      resolve(synth.getVoices());
    }, 1500);
  });
}

function pickVoice(voices, lang, voiceName) {
  if (voiceName) {
    const byName = voices.find((voice) => voice.name === voiceName);
    if (byName) return byName;
  }
  return (
    voices.find((voice) => voice.lang === lang) ||
    voices.find((voice) => voice.lang.toLowerCase().startsWith('ar')) ||
    null
  );
}

export async function speak(text, options = {}) {
  if (!('speechSynthesis' in window)) {
    throw new Error('speechSynthesis غير مدعوم في هذا المتصفح');
  }

  const clean = String(text || '').trim();
  if (!clean) return;

  const opts = { ...DEFAULTS, ...options };
  const synth = window.speechSynthesis;
  synth.cancel();

  const voices = await loadVoices();

  return new Promise((resolve, reject) => {
    const utterance = new SpeechSynthesisUtterance(clean);
    utterance.lang = opts.lang;
    utterance.rate = opts.rate;
    utterance.pitch = opts.pitch;
    utterance.volume = opts.volume;

    const voice = pickVoice(voices, opts.lang, opts.voiceName);
    if (voice) {
      utterance.voice = voice;
      utterance.lang = voice.lang;
    }

    utterance.onend = () => resolve();
    utterance.onerror = (event) => {
      if (event.error === 'canceled' || event.error === 'interrupted') resolve();
      else reject(new Error(event.error || 'speech-error'));
    };

    synth.speak(utterance);
  });
}

export function stopSpeaking() {
  if ('speechSynthesis' in window) window.speechSynthesis.cancel();
}
import {
  SpeechToText,
  isSpeechRecognitionSupported,
} from './modules/speechToText.js';
import {
  TextToSpeech,
  isSpeechSynthesisSupported,
  TTS_ERROR_CODES,
} from './modules/textToSpeech.js';

/* ---------- عناصر الصفحة ---------- */
const $ = (id) => document.getElementById(id);

const els = {
  banner: $('support-banner'),
  // STT
  sttLang: $('stt-lang'),
  sttToggle: $('stt-toggle'),
  sttClear: $('stt-clear'),
  sttStatus: $('stt-status'),
  sttError: $('stt-error'),
  sttFinal: $('stt-final'),
  sttInterim: $('stt-interim'),
  sttSend: $('stt-send-to-tts'),
  // TTS
  ttsInput: $('tts-input'),
  ttsVoice: $('tts-voice'),
  ttsRate: $('tts-rate'),
  ttsRateValue: $('tts-rate-value'),
  ttsSpeak: $('tts-speak'),
  ttsStop: $('tts-stop'),
  ttsStatus: $('tts-status'),
  ttsError: $('tts-error'),
  ttsVoiceWarning: $('tts-voice-warning'),
};

function showMessage(el, message) {
  el.textContent = message;
  el.hidden = false;
}

function hideMessage(el) {
  el.textContent = '';
  el.hidden = true;
}

/* ---------- فحص الدعم ---------- */
const sttSupported = isSpeechRecognitionSupported();
const ttsSupported = isSpeechSynthesisSupported();

if (!sttSupported || !ttsSupported) {
  const missing = [];
  if (!sttSupported) missing.push('التعرف على الصوت');
  if (!ttsSupported) missing.push('النطق الصوتي');
  showMessage(
    els.banner,
    `المتصفح الحالي لا يدعم: ${missing.join(' و')}. استخدم Google Chrome أو Microsoft Edge.`
  );
}

/* ==========================================================
 * وحدة 1: Speech → Text
 * ========================================================== */
let finalText = '';

const stt = new SpeechToText({
  lang: els.sttLang.value,
  continuous: true,
  interimResults: true,
  onStart: () => {
    els.sttToggle.textContent = '⏹ إيقاف التسجيل';
    els.sttToggle.classList.add('recording');
    els.sttStatus.textContent = 'جاري الاستماع... تحدث الآن';
    hideMessage(els.sttError);
  },
  onInterim: (text) => {
    els.sttInterim.textContent = text;
  },
  onFinal: ({ text }) => {
    finalText += (finalText ? ' ' : '') + text;
    els.sttFinal.textContent = finalText;
    els.sttInterim.textContent = '';
  },
  onError: (error) => {
    showMessage(els.sttError, error.message);
    els.sttStatus.textContent = `خطأ (${error.code})`;
  },
  onEnd: () => {
    els.sttToggle.textContent = '🎤 ابدأ التسجيل';
    els.sttToggle.classList.remove('recording');
    els.sttInterim.textContent = '';
    if (els.sttError.hidden) els.sttStatus.textContent = 'تم إيقاف التسجيل';
  },
});

els.sttToggle.addEventListener('click', () => {
  if (stt.isListening) {
    stt.stop();
  } else {
    stt.setLanguage(els.sttLang.value);
    stt.start();
  }
});

els.sttLang.addEventListener('change', () => {
  stt.setLanguage(els.sttLang.value);
  if (stt.isListening) {
    els.sttStatus.textContent = 'سيسري تغيير اللغة من التسجيل القادم';
  }
});

els.sttClear.addEventListener('click', () => {
  finalText = '';
  els.sttFinal.textContent = '';
  els.sttInterim.textContent = '';
  hideMessage(els.sttError);
  els.sttStatus.textContent = 'جاهز';
});

els.sttSend.addEventListener('click', () => {
  if (!finalText.trim()) {
    showMessage(els.sttError, 'لا يوجد نص منقول بعد. سجّل صوتك أولاً.');
    return;
  }
  els.ttsInput.value = finalText.trim();
  els.ttsInput.focus();
});

if (!sttSupported) {
  els.sttToggle.disabled = true;
  els.sttLang.disabled = true;
}

/* ==========================================================
 * وحدة 2: Text → Speech
 * ========================================================== */
const tts = new TextToSpeech({ lang: 'ar-SA', rate: Number(els.ttsRate.value) });

function fillVoiceList() {
  const arabicVoices = tts.getArabicVoices();
  els.ttsVoice.innerHTML = '';

  if (arabicVoices.length === 0) {
    const option = document.createElement('option');
    option.value = '';
    option.textContent = 'لا توجد أصوات عربية متاحة';
    els.ttsVoice.appendChild(option);
    els.ttsVoice.disabled = true;
    showMessage(
      els.ttsVoiceWarning,
      'لم يتم العثور على صوت عربي في جهازك. على ويندوز: الإعدادات ← الوقت واللغة ← اللغة ← أضف اللغة العربية ثم ثبّت حزمة الكلام (Speech)، ثم أعد تشغيل المتصفح.'
    );
    return;
  }

  els.ttsVoice.disabled = false;
  hideMessage(els.ttsVoiceWarning);

  const best = tts.voice;
  for (const voice of arabicVoices) {
    const option = document.createElement('option');
    option.value = voice.voiceURI;
    option.textContent = `${voice.name} (${voice.lang})${voice.localService ? '' : ' — أونلاين'}`;
    if (best && voice.voiceURI === best.voiceURI) option.selected = true;
    els.ttsVoice.appendChild(option);
  }
}

async function initTts() {
  if (!ttsSupported) {
    els.ttsSpeak.disabled = true;
    els.ttsStop.disabled = true;
    els.ttsVoice.disabled = true;
    els.ttsRate.disabled = true;
    els.ttsVoice.innerHTML = '<option value="">غير مدعوم</option>';
    return;
  }
  try {
    await tts.init();
    fillVoiceList();
  } catch (error) {
    showMessage(els.ttsError, error.message);
  }
}

els.ttsVoice.addEventListener('change', () => {
  tts.setVoice(els.ttsVoice.value || null);
});

els.ttsRate.addEventListener('input', () => {
  const rate = tts.setRate(els.ttsRate.value);
  els.ttsRateValue.textContent = rate.toFixed(1);
});

els.ttsSpeak.addEventListener('click', async () => {
  hideMessage(els.ttsError);
  els.ttsStatus.textContent = 'جاري النطق...';
  try {
    await tts.speak(els.ttsInput.value, {
      onEnd: () => {
        els.ttsStatus.textContent = 'انتهى النطق';
      },
    });
  } catch (error) {
    if (error.code === TTS_ERROR_CODES.INTERRUPTED) {
      els.ttsStatus.textContent = 'تم إيقاف النطق';
      return;
    }
    els.ttsStatus.textContent = 'خطأ';
    showMessage(els.ttsError, error.message);
  }
});

els.ttsStop.addEventListener('click', () => {
  tts.stop();
  els.ttsStatus.textContent = 'تم إيقاف النطق';
});

// لو الأصوات اتغيرت بعد التحميل (مثلاً تثبيت حزمة جديدة)
if (ttsSupported) {
  window.speechSynthesis.addEventListener('voiceschanged', () => {
    if (tts.isReady) {
      tts.init().then(fillVoiceList).catch(() => {});
    }
  });
}

// إيقاف النطق عند إغلاق/إعادة تحميل الصفحة
window.addEventListener('beforeunload', () => {
  tts.stop();
  stt.abort();
});

initTts();

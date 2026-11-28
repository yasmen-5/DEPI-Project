import { stopListening } from '../modules/speechToText.js';
import { speechToSignSequence } from '../modules/speechToSign.js';
import { speak, stopSpeaking } from '../modules/textToSpeech.js';
import { speechToSignSequence, arabicToGloss } from '../modules/speechToSign.js';
import { startCameraRecognition, stopCameraRecognition } from '../modules/signToText.js';
import { speakDetectedSign } from '../modules/signToSpeech.js';

const $ = (id) => document.getElementById(id);
const sleep = (ms) => new Promise((resolve) => setTimeout(resolve, ms));

const state = {
  mode: 'text',
  listening: false,
  cameraOn: false,
  playing: false,
  speaking: false,
  playId: 0,
  previewToken: 0,
  lastIncoming: null
};

const ERROR_MESSAGES = {
  NO_WHATSAPP_TAB: 'افتح web.whatsapp.com في تبويب أولاً.',
  CONTENT_SCRIPT_NOT_READY: 'حدّث صفحة واتساب (F5) ثم أعد المحاولة.',
  COMPOSER_NOT_FOUND: 'افتح محادثة في واتساب أولاً (مربع الكتابة غير ظاهر).',
  INSERT_FAILED: 'تعذر كتابة الرسالة في مربع واتساب.',
  EMPTY_PAYLOAD: 'لا يوجد نص للإرسال.',
  NO_RESPONSE: 'لا يوجد رد من صفحة واتساب.'
};

/* ================= أدوات عامة ================= */

async function sendBg(message) {
  try {
    const response = await chrome.runtime.sendMessage(message);
    return response || { ok: false, error: 'NO_RESPONSE' };
  } catch (err) {
    return { ok: false, error: String((err && err.message) || err) };
  }
}

function setFeedback(el, text, kind) {
  el.textContent = text || '';
  el.classList.remove('ok', 'error');
  if (kind) el.classList.add(kind);
}

function friendlyMediaError(err) {
  const code = err && (err.code || err.name || err.message);
  if (code === 'not-allowed' || code === 'NotAllowedError' || code === 'service-not-allowed') {
    return 'الصلاحية مرفوضة. اضغط «تفعيل صلاحيات المايكروفون والكاميرا» بالأسفل.';
  }
  if (code === 'NotFoundError' || code === 'audio-capture') return 'لم يتم العثور على جهاز مناسب.';
  return (err && err.message) || 'حدث خطأ غير متوقع.';
}

function makeGloss(text) {
  return String(text || '')
    .replace(/[،,.؟?!؛:;"'()«»]/g, ' ')
    .replace(/[\[\]|=\r\n]+/g, ' ')
    .replace(/\s+/g, ' ')
    .trim();
}

function buildPayload(text, glossOverride) {
  const clean = String(text || '').replace(/\s+/g, ' ').trim();
  const gloss = glossOverride ? makeGloss(glossOverride) : makeGloss(clean);
  return `[ARSL|v1|type=SIGN|gloss=${gloss}] ${clean}`;
}
/* ================= عرض الإشارات ================= */

function renderChips(container, sequence) {
  container.innerHTML = '';
  sequence.forEach((item) => {
    const chip = document.createElement('span');
    chip.className = item.type === 'letter' ? 'chip letter' : 'chip';
    chip.textContent = item.text;
    container.appendChild(chip);
  });
}

function renderStageItem(stage, item, index, total) {
  stage.innerHTML = '';

  const card = document.createElement('div');
  card.className = 'sign-card';

  const media = document.createElement('div');
  media.className = 'sign-media';

  const showPlaceholder = () => {
    media.innerHTML = '';
    const emoji = document.createElement('div');
    emoji.className = 'sign-emoji';
    emoji.textContent = item.emoji || (item.type === 'letter' ? '🔤' : '🤟');
    media.appendChild(emoji);
  };

  if (item.src) {
    const isVideo = /\.(mp4|webm)$/i.test(item.src);
    const el = document.createElement(isVideo ? 'video' : 'img');
    el.src = item.src;
    el.onerror = showPlaceholder;
    if (isVideo) {
      el.autoplay = true;
      el.muted = true;
      el.loop = true;
      el.playsInline = true;
    } else {
      el.alt = item.text;
    }
    media.appendChild(el);
  } else {
    showPlaceholder();
  }

  const caption = document.createElement('div');
  caption.className = 'sign-caption';
  caption.textContent = item.text;

  const counter = document.createElement('div');
  counter.className = 'sign-counter';
  counter.textContent = `${index + 1} / ${total}`;

  card.append(media, caption, counter);
  stage.appendChild(card);
}

function setPlaying(on) {
  state.playing = on;
  $('btnPlaySign').textContent = on ? '⏹ إيقاف' : '▶ تشغيل بلغة الإشارة';
}

function stopPlayback() {
  state.playId++;
  setPlaying(false);
}

async function playSequence(sequence) {
  const myId = ++state.playId;
  const stage = $('signStage');
  const speed = Number($('speedSelect').value) || 1;
  setPlaying(true);

  for (let i = 0; i < sequence.length; i++) {
    if (myId !== state.playId) return;
    renderStageItem(stage, sequence[i], i, sequence.length);
    await sleep((sequence[i].duration || 1500) / speed);
  }

  if (myId === state.playId) setPlaying(false);
}

/* ================= التبويبات ================= */

function switchTab(name) {
  document.querySelectorAll('.tab').forEach((btn) => {
    btn.classList.toggle('active', btn.dataset.tab === name);
  });
  document.querySelectorAll('.panel').forEach((panel) => {
    panel.classList.toggle('active', panel.id === `panel-${name}`);
  });
  if (name === 'receive') refreshIncoming(false);
}

document.querySelectorAll('.tab').forEach((btn) => {
  btn.addEventListener('click', () => switchTab(btn.dataset.tab));
});

/* ================= وضع الإرسال ================= */

async function updatePreview() {
  const token = ++state.previewToken;
  const text = $('textInput').value.trim();
  const previewText = $('previewText');

  if (!text) {
    previewText.textContent = 'لا يوجد نص بعد';
    previewText.classList.add('empty');
    $('previewSigns').innerHTML = '';
    $('previewPayload').textContent = '';
    $('btnSend').disabled = true;
    return;
  }

  previewText.textContent = text;
  previewText.classList.remove('empty');
  $('previewPayload').textContent = buildPayload(text);
  $('btnSend').disabled = false;

  try {
    const sequence = await textToSignSequence(text);
    if (token !== state.previewToken) return;
    renderChips($('previewSigns'), sequence);
  } catch (err) {
    $('previewSigns').textContent = 'تعذر تحميل القاموس';
  }
}

async function switchMode(mode) {
  if (mode !== state.mode) {
    if (state.listening) stopListening();
    if (state.cameraOn) await toggleCamera();
  }
  state.mode = mode;
  document.querySelectorAll('.seg').forEach((btn) => {
    btn.classList.toggle('active', btn.dataset.mode === mode);
  });
  document.querySelectorAll('.mode-pane').forEach((pane) => {
    pane.classList.toggle('active', pane.id === `mode-${mode}`);
  });
}

document.querySelectorAll('.seg').forEach((btn) => {
  btn.addEventListener('click', () => switchMode(btn.dataset.mode));
});

$('textInput').addEventListener('input', updatePreview);

/* ---- الصوت ---- */

function setMicUi(on) {
  const btn = $('btnMic');
  btn.classList.toggle('recording', on);
  btn.textContent = on ? '⏹ إيقاف التسجيل' : '🎤 ابدأ التسجيل';
}

async function toggleMic() {
  if (state.listening) {
    stopListening();
    return;
  }

  state.listening = true;
  setMicUi(true);
  $('micHint').textContent = 'جارٍ الاستماع…';

  try {
    const { text } = await speechToSignSequence({
      onInterim: (partial) => {
        $('micHint').textContent = partial;
      }
    });
    if (text) {
      $('textInput').value = text;
      await updatePreview();
      $('micHint').textContent = 'تم التقاط النص ✔';
    } else {
      $('micHint').textContent = 'لم يتم التقاط كلام، حاول مرة أخرى.';
    }
  } catch (err) {
    $('micHint').textContent = friendlyMediaError(err);
  } finally {
    state.listening = false;
    setMicUi(false);
  }
}

$('btnMic').addEventListener('click', toggleMic);

/* ---- الكاميرا ---- */

function setCameraUi(on) {
  const btn = $('btnCamera');
  btn.classList.toggle('recording', on);
  btn.textContent = on ? '⏹ إيقاف الكاميرا' : '📷 ابدأ التعرف على الإشارة';
}

function onDetected(text) {
  const input = $('textInput');
  input.value = `${input.value.trim()} ${text}`.trim();
  updatePreview();
  $('cameraHint').textContent = `تم اكتشاف: ${text}`;
  if ($('speakDetected').checked) speakDetectedSign(text).catch(() => {});
}

async function toggleCamera() {
  if (state.cameraOn) {
    await stopCameraRecognition();
    state.cameraOn = false;
    setCameraUi(false);
    return;
  }

  try {
    await startCameraRecognition({
      videoElement: $('cameraPreview'),
      onResult: onDetected,
      onError: (err) => {
        $('cameraHint').textContent = friendlyMediaError(err);
      }
    });
    state.cameraOn = true;
    setCameraUi(true);
  } catch (err) {
    $('cameraHint').textContent = friendlyMediaError(err);
  }
}

$('btnCamera').addEventListener('click', toggleCamera);

/* ---- الإرسال إلى واتساب ---- */

async function onSend() {
  const text = $('textInput').value.trim();
  if (!text) return;

  const feedback = $('sendFeedback');
  const btn = $('btnSend');
  btn.disabled = true;
  setFeedback(feedback, 'جارٍ الإرسال…');

    let gloss = '';
  try {
    gloss = await arabicToGloss(text);
  } catch (err) {
    gloss = '';
  }

  const response = await sendBg({
    type: 'SEND_TO_WHATSAPP',
    payload: buildPayload(text, gloss),
    autoSend: $('autoSend').checked
  });

  if (response.ok) {
    setFeedback(feedback, response.sent ? 'تم إرسال الرسالة ✔' : 'تم إدراج الرسالة في مربع الكتابة ✔', 'ok');
  } else {
    setFeedback(feedback, ERROR_MESSAGES[response.error] || `فشل الإرسال: ${response.error}`, 'error');
  }
  btn.disabled = false;
}

$('btnSend').addEventListener('click', onSend);

/* ================= وضع الاستقبال ================= */

function showIncoming(data) {
  state.lastIncoming = data;
  const has = !!data;

  $('incomingEmpty').hidden = has;
  $('incomingBox').hidden = !has;
  $('btnPlaySign').disabled = !has;
  $('btnSpeak').disabled = !has;

  if (!has) return;

  $('incomingText').textContent = data.text || '(بدون نص مصاحب)';
  $('incomingGloss').textContent = data.gloss || '—';
  const when = new Date(data.receivedAt || data.ts || Date.now()).toLocaleTimeString('ar-EG');
  $('incomingMeta').textContent = `بروتوكول v${data.version} · ${data.type} · ${when}`;
}

async function refreshIncoming(rescan) {
  if (rescan) {
    await sendBg({ type: 'RESCAN_WHATSAPP' });
    await sleep(450);
  }
  const response = await sendBg({ type: 'GET_LAST_INCOMING' });
  showIncoming(response.ok ? response.data : null);
}

async function onPlaySign() {
  if (state.playing) {
    stopPlayback();
    return;
  }
  const data = state.lastIncoming;
  if (!data) return;

  const feedback = $('receiveFeedback');
  setFeedback(feedback, '');

  try {
    const sequence = await textToSignSequence(data.gloss || data.text);
    if (!sequence.length) {
      setFeedback(feedback, 'لا توجد كلمات لعرضها.', 'error');
      return;
    }
    await playSequence(sequence);
  } catch (err) {
    setFeedback(feedback, 'تعذر تشغيل الإشارات: ' + ((err && err.message) || err), 'error');
  }
}

async function onSpeak() {
  if (state.speaking) {
    stopSpeaking();
    return;
  }
  const data = state.lastIncoming;
  if (!data) return;

  const feedback = $('receiveFeedback');
  setFeedback(feedback, '');
  state.speaking = true;
  $('btnSpeak').textContent = '⏹ إيقاف النطق';

  try {
    await speak(data.text || data.gloss, { lang: 'ar-SA' });
  } catch (err) {
    setFeedback(feedback, 'تعذر النطق: ' + ((err && err.message) || err), 'error');
  } finally {
    state.speaking = false;
    $('btnSpeak').textContent = '🔊 نطق بالصوت';
  }
}

$('btnPlaySign').addEventListener('click', onPlaySign);
$('btnSpeak').addEventListener('click', onSpeak);
$('btnRefresh').addEventListener('click', () => refreshIncoming(true));

chrome.storage.onChanged.addListener((changes, area) => {
  if (area === 'local' && changes.lastIncoming) {
    showIncoming(changes.lastIncoming.newValue || null);
  }
});

/* ================= الحالة العامة والصلاحيات ================= */

async function refreshStatus() {
  const response = await sendBg({ type: 'GET_STATUS' });
  const connected = !!(response.ok && response.connected);
  const badge = $('statusBadge');
  badge.classList.toggle('connected', connected);
  badge.classList.toggle('disconnected', !connected);
  $('statusText').textContent = connected ? 'متصل بواتساب' : 'واتساب غير متصل';
}

$('btnPermissions').addEventListener('click', () => {
  chrome.tabs.create({ url: chrome.runtime.getURL('permissions.html') });
});

window.addEventListener('pagehide', () => {
  stopListening();
  stopSpeaking();
  stopCameraRecognition();
});

/* ================= التشغيل الأولي ================= */

updatePreview();
refreshStatus();
refreshIncoming(false);
setInterval(refreshStatus, 4000);
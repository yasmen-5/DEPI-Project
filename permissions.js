const STATUS_TEXT = {
  granted: '✅ مسموح',
  denied: '⛔ مرفوض (غيّره من أيقونة القفل بجانب العنوان أو من إعدادات الموقع)',
  prompt: '⏳ لم يُطلب بعد',
  unknown: 'غير معروف'
};

const CONSTRAINTS = {
  microphone: { audio: true },
  camera: { video: true }
};

function renderStatus(kind, status, extra) {
  const el = document.getElementById(`status-${kind}`);
  el.textContent = STATUS_TEXT[status] || STATUS_TEXT.unknown;
  el.className = `status ${status}`;
  if (extra) document.getElementById('note').textContent = extra;
}

async function watchPermission(kind) {
  try {
    const result = await navigator.permissions.query({ name: kind });
    renderStatus(kind, result.state);
    result.onchange = () => renderStatus(kind, result.state);
  } catch (err) {
    renderStatus(kind, 'unknown');
  }
}

async function requestPermission(kind) {
  try {
    const stream = await navigator.mediaDevices.getUserMedia(CONSTRAINTS[kind]);
    stream.getTracks().forEach((track) => track.stop());
    renderStatus(kind, 'granted', '');
  } catch (err) {
    renderStatus(kind, 'denied', `تعذر الحصول على الصلاحية (${err.name}).`);
  }
}

['microphone', 'camera'].forEach((kind) => {
  watchPermission(kind);
  document.getElementById(`btn-${kind}`).addEventListener('click', () => requestPermission(kind));
});

document.getElementById('btn-close').addEventListener('click', () => window.close());
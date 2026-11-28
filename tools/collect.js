import { createHandLandmarker, landmarksToFeatures } from '../modules/lib/handTracker.js';
import { KnnClassifier } from '../modules/lib/knn.js';

const $ = (id) => document.getElementById(id);
const knn = new KnnClassifier(5);

let landmarker = null;
let stream = null;
let lastVideoTime = -1;
let currentFeatures = null;

function setStatus(text, kind) {
  const el = $('status');
  el.textContent = text;
  el.className = `status ${kind || ''}`;
}

function renderTable() {
  const body = $('tbody');
  body.innerHTML = '';

  Object.entries(knn.counts()).forEach(([label, count]) => {
    const row = document.createElement('tr');

    const name = document.createElement('td');
    name.textContent = label;

    const total = document.createElement('td');
    total.textContent = String(count);

    const actions = document.createElement('td');
    const remove = document.createElement('button');
    remove.className = 'danger';
    remove.textContent = 'حذف';
    remove.addEventListener('click', () => {
      knn.removeLabel(label);
      renderTable();
    });
    actions.appendChild(remove);

    row.append(name, total, actions);
    body.appendChild(row);
  });
}

function loop() {
  if (!stream) return;

  const video = $('video');
  if (video.readyState >= 2 && video.currentTime !== lastVideoTime) {
    lastVideoTime = video.currentTime;

    try {
      const result = landmarker.detectForVideo(video, performance.now());
      const hand = result.landmarks && result.landmarks[0];
      currentFeatures = hand ? landmarksToFeatures(hand) : null;
      $('handState').textContent = hand ? '✅ يد مكتشفة' : '— لا توجد يد';

      if (hand && knn.size) {
        const prediction = knn.predict(currentFeatures);
        $('prediction').textContent = prediction
          ? `${prediction.label} (${Math.round(prediction.confidence * 100)}%)`
          : '—';
      } else {
        $('prediction').textContent = '—';
      }
    } catch (err) {
      console.error(err);
    }
  }

  requestAnimationFrame(loop);
}

async function start() {
  $('btnStart').disabled = true;
  setStatus('جارٍ تحميل التتبع…');

  try {
    landmarker = await createHandLandmarker();
  } catch (err) {
    console.error(err);
    setStatus('تعذر تحميل MediaPipe. تأكد من modules/vendor/mediapipe و assets/model/hand_landmarker.task', 'error');
    $('btnStart').disabled = false;
    return;
  }

  try {
    stream = await navigator.mediaDevices.getUserMedia({ video: { width: 640, height: 480 }, audio: false });
  } catch (err) {
    setStatus('تعذر فتح الكاميرا. فعّل الصلاحية من صفحة permissions.html.', 'error');
    $('btnStart').disabled = false;
    return;
  }

  const video = $('video');
  video.srcObject = stream;
  await video.play().catch(() => {});

  setStatus('الكاميرا شغالة ✔', 'ok');
  $('btnRecord').disabled = false;
  requestAnimationFrame(loop);
}

function record() {
  const label = $('labelInput').value.trim();
  if (!label) {
    setStatus('اكتب اسم الإشارة أولاً', 'error');
    return;
  }

  const total = Math.max(5, Number($('countInput').value) || 40);
  let added = 0;
  $('btnRecord').disabled = true;

  const timer = setInterval(() => {
    if (currentFeatures) {
      knn.add(currentFeatures, label);
      added += 1;
      setStatus(`تسجيل «${label}»: ${added}/${total}`);
      renderTable();
    }

    if (added >= total) {
      clearInterval(timer);
      $('btnRecord').disabled = false;
      setStatus(`تم تسجيل ${total} عينة لـ «${label}» ✔`, 'ok');
    }
  }, 100);
}

function exportSamples() {
  if (!knn.size) {
    setStatus('مفيش عينات لتصديرها', 'error');
    return;
  }
  const blob = new Blob([JSON.stringify(knn.toJSON())], { type: 'application/json' });
  const url = URL.createObjectURL(blob);
  const link = document.createElement('a');
  link.href = url;
  link.download = 'knn-samples.json';
  link.click();
  URL.revokeObjectURL(url);
  setStatus('تم التصدير. حط الملف في assets/model/', 'ok');
}

async function importSamples(file) {
  try {
    const data = JSON.parse(await file.text());
    (data.samples || []).forEach((sample, index) => knn.add(sample, data.labels[index]));
    renderTable();
    setStatus('تم استيراد الملف وإضافته للعينات الحالية ✔', 'ok');
  } catch (err) {
    setStatus('ملف غير صالح', 'error');
  }
}

$('btnStart').addEventListener('click', start);
$('btnRecord').addEventListener('click', record);
$('btnExport').addEventListener('click', exportSamples);
$('btnClear').addEventListener('click', () => {
  knn.clear();
  renderTable();
});
$('fileInput').addEventListener('change', (event) => {
  const file = event.target.files[0];
  if (file) importSamples(file);
  event.target.value = '';
});

window.addEventListener('pagehide', () => {
  if (stream) stream.getTracks().forEach((track) => track.stop());
});

renderTable();
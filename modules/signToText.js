/**
 * ====== CONTRACT ======
 *
 * startCameraRecognition(options?) -> Promise<void>
 *   options.videoElement  : عنصر <video> للمعاينة (اختياري)
 *   options.onResult      : (text: string) => void
 *   options.onError       : (error: Error) => void   (error.code مثل 'NotAllowedError' / 'MODEL_MISSING')
 *   options.stableFrames  : عدد الإطارات المتتالية لتأكيد الإشارة (افتراضي 8)
 *   options.minConfidence : أقل ثقة للتصويت (افتراضي 0.6)
 *   options.maxDistance   : أقصى مسافة لأقرب جار (افتراضي 2.0 - اضبطها بالتجربة)
 *
 * stopCameraRecognition() -> Promise<void>
 *
 * الوضع الحقيقي: MediaPipe Hands + KNN، ويتفعّل لما تتحط الملفات:
 *   modules/vendor/mediapipe/...  و  assets/model/hand_landmarker.task  و  assets/model/knn-samples.json
 * لو أي ملف ناقص: بيشتغل بالوضع التجريبي (كلمات وهمية) وينبّه عبر onError (code = 'MODEL_MISSING').
 */

import { createHandLandmarker, landmarksToFeatures } from './lib/handTracker.js';
import { KnnClassifier } from './lib/knn.js';

const SAMPLES_URL = new URL('../assets/model/knn-samples.json', import.meta.url).href;
const MOCK_SIGNS = ['مرحبا', 'شكرا', 'نعم', 'لا', 'كيف حالك'];
const HAND_LOST_MS = 700;

let session = null;
let classifierPromise = null;

function loadClassifier() {
  if (!classifierPromise) {
    classifierPromise = fetch(SAMPLES_URL)
      .then((response) => {
        if (!response.ok) throw new Error('knn-samples.json غير موجود');
        return response.json();
      })
      .then((data) => {
        const knn = new KnnClassifier(data.k || 5);
        knn.load(data);
        if (!knn.size) throw new Error('knn-samples.json فارغ');
        return knn;
      })
      .catch((err) => {
        classifierPromise = null;
        throw err;
      });
  }
  return classifierPromise;
}

function runMockLoop(current, onResult, intervalMs) {
  let index = 0;
  current.timer = setInterval(() => {
    onResult(MOCK_SIGNS[index % MOCK_SIGNS.length]);
    index += 1;
  }, intervalMs);
}

function runRealLoop(current, landmarker, knn, config) {
  const { onResult, onError, stableFrames, minConfidence, maxDistance } = config;

  let lastVideoTime = -1;
  let candidate = null;
  let stable = 0;
  let lastEmitted = null;
  let lastSeenAt = 0;

  const tick = () => {
    if (current.stopped) return;

    const video = current.video;
    if (video.readyState >= 2 && video.currentTime !== lastVideoTime) {
      lastVideoTime = video.currentTime;
      let label = null;

      try {
        const result = landmarker.detectForVideo(video, performance.now());
        const hand = result.landmarks && result.landmarks[0];
        if (hand) {
          lastSeenAt = Date.now();
          const prediction = knn.predict(landmarksToFeatures(hand));
          if (prediction && prediction.confidence >= minConfidence && prediction.distance <= maxDistance) {
            label = prediction.label;
          }
        }
      } catch (err) {
        onError(err);
      }

      if (label && label === candidate) {
        stable += 1;
      } else {
        candidate = label;
        stable = label ? 1 : 0;
      }

      if (lastEmitted && Date.now() - lastSeenAt > HAND_LOST_MS) lastEmitted = null;

      if (label && stable >= stableFrames && label !== lastEmitted) {
        lastEmitted = label;
        onResult(label);
      }
    }

    current.rafId = requestAnimationFrame(tick);
  };

  current.rafId = requestAnimationFrame(tick);
}

export async function startCameraRecognition(options = {}) {
  const {
    videoElement = null,
    onResult = () => {},
    onError = () => {},
    intervalMs = 2500,
    stableFrames = 8,
    minConfidence = 0.6,
    maxDistance = 2.0
  } = options;

  if (session) await stopCameraRecognition();

  const video = videoElement || document.createElement('video');
  let stream = null;

  try {
    stream = await navigator.mediaDevices.getUserMedia({
      video: { width: 640, height: 480, facingMode: 'user' },
      audio: false
    });
    video.srcObject = stream;
    video.muted = true;
    video.playsInline = true;
    await video.play().catch(() => {});
  } catch (err) {
    const error = new Error('تعذر فتح الكاميرا');
    error.code = err && err.name;
    onError(error);
    stream = null;
  }

  let landmarker = null;
  let knn = null;

  if (stream) {
    try {
      [landmarker, knn] = await Promise.all([createHandLandmarker(), loadClassifier()]);
    } catch (err) {
      console.warn('[ArSL] ملفات الموديل غير مكتملة:', err);
      const error = new Error('الموديل غير مضاف بعد، يعمل الوضع التجريبي.');
      error.code = 'MODEL_MISSING';
      onError(error);
      landmarker = null;
      knn = null;
    }
  }

  const current = { stream, video, rafId: 0, timer: 0, stopped: false };
  session = current;

  if (landmarker && knn) {
    runRealLoop(current, landmarker, knn, { onResult, onError, stableFrames, minConfidence, maxDistance });
  } else {
    runMockLoop(current, onResult, intervalMs);
  }
}

export async function stopCameraRecognition() {
  if (!session) return;
  const current = session;
  session = null;

  current.stopped = true;
  if (current.rafId) cancelAnimationFrame(current.rafId);
  if (current.timer) clearInterval(current.timer);
  if (current.stream) current.stream.getTracks().forEach((track) => track.stop());
  if (current.video) current.video.srcObject = null;
}
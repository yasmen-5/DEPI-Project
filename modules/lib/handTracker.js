/**
 * تحميل MediaPipe HandLandmarker (@mediapipe/tasks-vision) من ملفات محلية جوه الإضافة.
 * الملفات المطلوبة:
 *   modules/vendor/mediapipe/vision_bundle.mjs
 *   modules/vendor/mediapipe/wasm/   (كل ملفات المجلد)
 *   assets/model/hand_landmarker.task
 */

const BUNDLE_URL = new URL('../vendor/mediapipe/vision_bundle.mjs', import.meta.url).href;
const WASM_DIR = new URL('../vendor/mediapipe/wasm', import.meta.url).href;
const MODEL_URL = new URL('../../assets/model/hand_landmarker.task', import.meta.url).href;

let landmarkerPromise = null;

export function createHandLandmarker() {
  if (!landmarkerPromise) {
    landmarkerPromise = (async () => {
      const vision = await import(BUNDLE_URL);
      const fileset = await vision.FilesetResolver.forVisionTasks(WASM_DIR);
      return vision.HandLandmarker.createFromOptions(fileset, {
        baseOptions: { modelAssetPath: MODEL_URL, delegate: 'CPU' },
        runningMode: 'VIDEO',
        numHands: 1
      });
    })().catch((err) => {
      landmarkerPromise = null;
      throw err;
    });
  }
  return landmarkerPromise;
}

/**
 * يحوّل 21 نقطة لليد إلى 63 رقم مستقلين عن مكان اليد وحجمها في الصورة:
 * (طرح نقطة الرسغ ثم القسمة على أكبر مسافة).
 */
export function landmarksToFeatures(landmarks) {
  const base = landmarks[0];
  const shifted = landmarks.map((p) => [p.x - base.x, p.y - base.y, p.z - base.z]);

  let scale = 0;
  shifted.forEach(([x, y, z]) => {
    scale = Math.max(scale, Math.hypot(x, y, z));
  });
  if (!scale) scale = 1;

  return shifted.flatMap(([x, y, z]) => [x / scale, y / scale, z / scale]);
}
/**
 * ====== CONTRACT ======
 *
 * speakDetectedSign(text: string, options?) -> Promise<void>
 *   ينطق النص المكتشف من الكاميرا عبر وحدة textToSpeech.
 */

import { speak } from './textToSpeech.js';

export async function speakDetectedSign(text, options = {}) {
  const clean = String(text || '').trim();
  if (!clean) return;
  await speak(clean, { rate: 0.95, ...options });
}
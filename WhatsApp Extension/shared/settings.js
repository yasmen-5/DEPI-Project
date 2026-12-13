import { DEFAULT_GEMINI_KEY } from "./defaults.js";

export const DEFAULTS = {
  geminiKey: DEFAULT_GEMINI_KEY,
  sttLang: "ar-EG",
  recvText: true,
  recvVoice: false,
  recvSign: true,
  paused: false,
  useLlm: true,
  signSpeed: 2,
  ttsRate: 1,
  staSpeak: false,
};

export async function getSettings() {
  const saved = await chrome.storage.local.get(Object.keys(DEFAULTS));
  const out = { ...DEFAULTS };
  for (const k of Object.keys(DEFAULTS)) {
    if (saved[k] !== undefined && !(k === "geminiKey" && !String(saved[k]).trim())) out[k] = saved[k];
  }
  return out;
}

export function setSettings(patch) {
  return chrome.storage.local.set(patch);
}

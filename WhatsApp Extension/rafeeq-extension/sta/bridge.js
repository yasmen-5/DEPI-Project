// جسر الإضافة: يرسل الجملة الناتجة من الإشارة إلى لوحة رفيق، ويزامن المفتاح وخيار النطق.
const $ = (id) => document.getElementById(id);
const out = $("sentenceOut");
let last = "";

function post(text) {
  try { chrome.runtime.sendMessage({ type: "sta:sentence", text }).catch(() => {}); } catch (e) { /* ignore */ }
}

new MutationObserver(() => {
  const t = (out.textContent || "").trim();
  if (!t || t === "—" || t === last) return;
  last = t;
  post(t);
}).observe(out, { childList: true, characterData: true, subtree: true });

async function syncSettings() {
  try {
    const s = await chrome.storage.local.get(["geminiKey", "staSpeak"]);
    window.STA_MUTE = !s.staSpeak;
    if (s.geminiKey) localStorage.setItem("sta_gemini_key", s.geminiKey);
  } catch (e) { /* ignore */ }
}
syncSettings();
chrome.storage.onChanged.addListener(syncSettings);

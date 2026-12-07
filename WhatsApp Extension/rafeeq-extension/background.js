// رفيق — Service Worker: إعداد اللوحة الجانبية، شارة الرسائل الفائتة، وصفحة الصلاحيات عند التثبيت.
const BADGE_KEY = "missedCount";
let panelPorts = 0;

chrome.runtime.onInstalled.addListener((details) => {
  chrome.sidePanel.setPanelBehavior({ openPanelOnActionClick: false }).catch(() => {});
  if (details.reason === "install") {
    chrome.tabs.create({ url: chrome.runtime.getURL("permissions.html") });
  }
});

async function setBadge(n) {
  await chrome.storage.session.set({ [BADGE_KEY]: n });
  await chrome.action.setBadgeText({ text: n > 0 ? String(n) : "" });
  if (n > 0) await chrome.action.setBadgeBackgroundColor({ color: "#0c6ca8" });
}

// اللوحة تفتح منفذاً دائماً؛ إغلاقها يقطعه فنعرف أنها مغلقة.
chrome.runtime.onConnect.addListener((port) => {
  if (port.name !== "panel") return;
  panelPorts += 1;
  chrome.storage.session.set({ panelOpen: true });
  setBadge(0);
  port.onDisconnect.addListener(() => {
    panelPorts = Math.max(0, panelPorts - 1);
    if (panelPorts === 0) chrome.storage.session.set({ panelOpen: false });
  });
});

chrome.runtime.onMessage.addListener((msg) => {
  if (msg && msg.type === "wa:incoming") {
    chrome.storage.session.get(["panelOpen", BADGE_KEY]).then((s) => {
      if (!s.panelOpen) setBadge((s[BADGE_KEY] || 0) + 1);
    });
  }
});

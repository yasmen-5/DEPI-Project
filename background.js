const WA_URL_PATTERN = 'https://web.whatsapp.com/*';
const KEY_LAST_INCOMING = 'lastIncoming';

chrome.runtime.onInstalled.addListener(async (details) => {
  if (details.reason !== 'install') return;
  const { permissionsPageShown } = await chrome.storage.local.get('permissionsPageShown');
  if (permissionsPageShown) return;
  await chrome.storage.local.set({ permissionsPageShown: true });
  chrome.tabs.create({ url: chrome.runtime.getURL('permissions.html') });
});

async function findWhatsAppTab() {
  let tabs = await chrome.tabs.query({ url: WA_URL_PATTERN, active: true, currentWindow: true });
  if (!tabs.length) tabs = await chrome.tabs.query({ url: WA_URL_PATTERN, currentWindow: true });
  if (!tabs.length) tabs = await chrome.tabs.query({ url: WA_URL_PATTERN });
  return tabs[0] || null;
}

async function sendToWhatsApp(message) {
  const tab = await findWhatsAppTab();
  if (!tab) return { ok: false, error: 'NO_WHATSAPP_TAB' };
  try {
    const response = await chrome.tabs.sendMessage(tab.id, message);
    return response || { ok: false, error: 'NO_RESPONSE' };
  } catch (err) {
    return { ok: false, error: 'CONTENT_SCRIPT_NOT_READY' };
  }
}

async function handleMessage(msg) {
  const type = msg && msg.type;
  switch (type) {
    case 'INCOMING_ARSL': {
      const record = { ...msg.data, receivedAt: Date.now() };
      await chrome.storage.local.set({ [KEY_LAST_INCOMING]: record });
      return { ok: true };
    }
    case 'GET_LAST_INCOMING': {
      const stored = await chrome.storage.local.get(KEY_LAST_INCOMING);
      return { ok: true, data: stored[KEY_LAST_INCOMING] || null };
    }
    case 'SEND_TO_WHATSAPP': {
      return sendToWhatsApp({
        type: 'INJECT_MESSAGE',
        payload: msg.payload,
        autoSend: msg.autoSend !== false
      });
    }
    case 'RESCAN_WHATSAPP': {
      return sendToWhatsApp({ type: 'RESCAN' });
    }
    case 'GET_STATUS': {
      const tab = await findWhatsAppTab();
      if (!tab) return { ok: true, connected: false };
      const ping = await sendToWhatsApp({ type: 'PING' });
      return { ok: true, connected: !!ping.ok };
    }
    default:
      return { ok: false, error: 'UNKNOWN_MESSAGE' };
  }
}

chrome.runtime.onMessage.addListener((msg, sender, sendResponse) => {
  handleMessage(msg)
    .then(sendResponse)
    .catch((err) => sendResponse({ ok: false, error: String(err) }));
  return true;
});
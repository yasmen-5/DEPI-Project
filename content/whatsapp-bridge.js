(() => {
  'use strict';

  if (window.__ARSL_BRIDGE_LOADED__) return;
  window.__ARSL_BRIDGE_LOADED__ = true;

  /* ============ إعدادات و Selectors (عدّل هنا لو واتساب غيّر الـ DOM) ============ */

  // خليها true لو بتجرب لوحدك في شات "راسل نفسك" (الرسائل بتبقى message-out)
  const INCLUDE_OUTGOING_FOR_TESTING = false;

  const INCOMING_ROW_SELECTOR = 'div.message-in, div[data-id^="false_"]';
  const OUTGOING_ROW_SELECTOR = 'div.message-out, div[data-id^="true_"]';

  const TEXT_NODE_SELECTORS = 'span.selectable-text, [data-testid="selectable-text"], .copyable-text';

  const COMPOSER_SELECTORS = [
    'footer div[contenteditable="true"][role="textbox"]',
    'footer div[contenteditable="true"]',
    'div[contenteditable="true"][data-tab="10"]'
  ];

  const SEND_BUTTON_SELECTOR =
    'footer [data-icon="send"], footer [data-icon^="wds-ic-send"], footer button[aria-label="Send"], footer button[aria-label="إرسال"]';

  /* ============ أدوات مساعدة ============ */

  const PREFIX_RE = /\[ARSL\|v(\d+)\|([^\]]*)\]\s*([\s\S]*)/;
  const seenIds = new Set();
  let scanTimer = null;

  const sleep = (ms) => new Promise((resolve) => setTimeout(resolve, ms));

  function cleanTail(text) {
    return String(text || '')
      .replace(/\s*\n?\s*\d{1,2}:\d{2}\s*(?:[AaPp]\.?[Mm]\.?|[صم])?\s*$/, '')
      .trim();
  }

  function parseArsl(raw) {
    const match = PREFIX_RE.exec(raw || '');
    if (!match) return null;
    const fields = {};
    match[2].split('|').forEach((part) => {
      const idx = part.indexOf('=');
      if (idx > 0) fields[part.slice(0, idx).trim()] = part.slice(idx + 1).trim();
    });
    return {
      version: Number(match[1]),
      type: fields.type || 'SIGN',
      gloss: fields.gloss || '',
      text: (match[3] || '').trim(),
      raw: match[0].trim()
    };
  }

  function getMessageText(row) {
    const nodes = row.querySelectorAll(TEXT_NODE_SELECTORS);
    for (const node of nodes) {
      const text = (node.innerText || node.textContent || '').trim();
      if (text.includes('[ARSL|')) return text;
    }
    const rowText = (row.innerText || '').trim();
    return rowText.includes('[ARSL|') ? cleanTail(rowText) : '';
  }

  function notify(data) {
    try {
      const result = chrome.runtime.sendMessage({ type: 'INCOMING_ARSL', data });
      if (result && typeof result.catch === 'function') result.catch(() => {});
    } catch (err) {
      console.warn('[ArSL] تعذر إرسال الرسالة للـ background (أعد تحميل صفحة واتساب):', err);
    }
  }

  /* ============ مراقبة الرسائل الواردة ============ */

  function scanIncoming(force) {
    const selector = INCLUDE_OUTGOING_FOR_TESTING
      ? `${INCOMING_ROW_SELECTOR}, ${OUTGOING_ROW_SELECTOR}`
      : INCOMING_ROW_SELECTOR;

    const rows = document.querySelectorAll(selector);
    let latest = null;

    rows.forEach((row) => {
      const text = getMessageText(row);
      if (!text) return;
      const parsed = parseArsl(text);
      if (!parsed) return;

      const idHolder = row.closest('[data-id]') || row;
      const id = idHolder.getAttribute('data-id') || `txt:${parsed.raw}`;
      if (!force && seenIds.has(id)) return;

      seenIds.add(id);
      latest = { id, ...parsed, ts: Date.now() };
    });

    if (latest) notify(latest);
  }

  function scheduleScan() {
    clearTimeout(scanTimer);
    scanTimer = setTimeout(() => scanIncoming(false), 300);
  }

  const observer = new MutationObserver(scheduleScan);
  observer.observe(document.body, { childList: true, subtree: true });
  scheduleScan();

  /* ============ حقن الرسائل الصادرة ============ */

  function findComposer() {
    for (const selector of COMPOSER_SELECTORS) {
      const elements = document.querySelectorAll(selector);
      if (elements.length) return elements[elements.length - 1];
    }
    return null;
  }

  function findSendButton() {
    const el = document.querySelector(SEND_BUTTON_SELECTOR);
    if (!el) return null;
    return el.closest('button') || el.closest('[role="button"]') || el;
  }

  function composerHas(composer, snippet) {
    return (composer.textContent || '').includes(snippet);
  }

  async function injectMessage(payload, autoSend) {
    const composer = findComposer();
    if (!composer) return { ok: false, error: 'COMPOSER_NOT_FOUND' };

    const text = String(payload || '').replace(/\s*[\r\n]+\s*/g, ' ').trim();
    if (!text) return { ok: false, error: 'EMPTY_PAYLOAD' };
    const snippet = text.slice(0, 12);

    composer.focus();
    document.execCommand('selectAll', false, null);
    document.execCommand('delete', false, null);
    const inserted = document.execCommand('insertText', false, text);
    await sleep(150);

    if (!inserted || !composerHas(composer, snippet)) {
      const data = new DataTransfer();
      data.setData('text/plain', text);
      composer.dispatchEvent(
        new ClipboardEvent('paste', { clipboardData: data, bubbles: true, cancelable: true })
      );
      await sleep(200);
    }

    if (!composerHas(composer, snippet)) return { ok: false, error: 'INSERT_FAILED' };
    if (!autoSend) return { ok: true, sent: false };

    let button = null;
    for (let i = 0; i < 20 && !button; i++) {
      button = findSendButton();
      if (!button) await sleep(100);
    }

    if (button) {
      button.click();
      return { ok: true, sent: true };
    }

    const enterOptions = { key: 'Enter', code: 'Enter', keyCode: 13, which: 13, bubbles: true, cancelable: true };
    composer.dispatchEvent(new KeyboardEvent('keydown', enterOptions));
    composer.dispatchEvent(new KeyboardEvent('keypress', enterOptions));
    composer.dispatchEvent(new KeyboardEvent('keyup', enterOptions));
    return { ok: true, sent: true };
  }

  /* ============ الاستماع لرسائل الـ background ============ */

  chrome.runtime.onMessage.addListener((msg, sender, sendResponse) => {
    if (!msg || !msg.type) return false;

    switch (msg.type) {
      case 'PING':
        sendResponse({ ok: true, composer: !!findComposer() });
        return false;

      case 'RESCAN':
        scanIncoming(true);
        sendResponse({ ok: true });
        return false;

      case 'INJECT_MESSAGE':
        injectMessage(msg.payload, msg.autoSend)
          .then(sendResponse)
          .catch((err) => sendResponse({ ok: false, error: String(err) }));
        return true;

      default:
        return false;
    }
  });
})();
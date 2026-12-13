// رفيق — سكربت واتساب ويب
// 1) إدخال النص في مربع الكتابة (وإرساله عند الطلب)
// 2) التقاط الرسائل الواردة الجديدة فقط
// 3) صندوق عائم يعرض فيديوهات الإشارة
(() => {
  if (window.__rafeeqLoaded) return;
  window.__rafeeqLoaded = true;

  const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
  const safeSend = (msg) => {
    try { const p = chrome.runtime.sendMessage(msg); if (p && p.catch) p.catch(() => {}); } catch (e) { /* السياق انتهى */ }
  };

  /* ====================== مربع الكتابة والإرسال ====================== */

  function findComposer() {
    const sels = [
      '#main footer div[contenteditable="true"][role="textbox"]',
      'footer div[contenteditable="true"][role="textbox"]',
      'footer div[contenteditable="true"][data-tab]',
      '#main footer [contenteditable="true"]',
      'footer [contenteditable="true"]',
    ];
    for (const s of sels) {
      const el = document.querySelector(s);
      if (el && !el.closest("#side")) return el;
    }
    return null;
  }

  function findSendButton() {
    const direct = [
      'footer button[aria-label="إرسال"]',
      'footer button[aria-label="ارسال"]',
      'footer button[aria-label="Send"]',
      'footer button[data-tab="11"]',
    ];
    for (const s of direct) {
      const el = document.querySelector(s);
      if (el) return el;
    }
    const icon = document.querySelector('footer [data-icon="send"], footer [data-icon="wds-ic-send-filled"]');
    if (icon) return icon.closest("button") || icon.closest('[role="button"]') || icon;
    for (const b of document.querySelectorAll("footer button, footer [role='button']")) {
      const label = (b.getAttribute("aria-label") || "").toLowerCase();
      if (/send|إرسال|ارسال/.test(label)) return b;
    }
    return null;
  }

  function placeCaretAtEnd(el) {
    const sel = window.getSelection();
    const range = document.createRange();
    range.selectNodeContents(el);
    range.collapse(false);
    sel.removeAllRanges();
    sel.addRange(range);
  }

  function pasteText(el, text) {
    const dt = new DataTransfer();
    dt.setData("text/plain", text);
    el.dispatchEvent(new ClipboardEvent("paste", { clipboardData: dt, bubbles: true, cancelable: true }));
  }

  async function insertText(text) {
    const el = findComposer();
    if (!el) throw new Error("مش لاقي مربع الكتابة. افتح محادثة في واتساب الأول.");
    el.focus();
    placeCaretAtEnd(el);
    const before = el.textContent || "";
    let ok = false;
    if (!text.includes("\n")) {
      try { ok = document.execCommand("insertText", false, text); } catch (e) { ok = false; }
    }
    await sleep(80);
    if (!ok || (el.textContent || "") === before) {
      pasteText(el, text);
      await sleep(120);
    }
    if ((el.textContent || "") === before) {
      throw new Error("واتساب ما قبلش النص. جرّب تدوس داخل مربع الكتابة مرة وتحاول تاني.");
    }
    return el;
  }

  function pressEnter(el) {
    const opts = { key: "Enter", code: "Enter", keyCode: 13, which: 13, bubbles: true, cancelable: true };
    el.dispatchEvent(new KeyboardEvent("keydown", opts));
    el.dispatchEvent(new KeyboardEvent("keypress", opts));
    el.dispatchEvent(new KeyboardEvent("keyup", opts));
  }

  async function sendMessage(text, sendNow) {
    const el = await insertText(text);
    if (!sendNow) return;
    let btn = null;
    for (let i = 0; i < 12 && !btn; i++) {
      btn = findSendButton();
      if (!btn) await sleep(120);
    }
    if (btn) btn.click(); else pressEnter(el);
    await sleep(700);
    // لو النص لسه موجود يبقى الإرسال ما تمش — نجرب Enter كخطة بديلة
    const composer = findComposer();
    if (composer && (composer.textContent || "").includes(text.slice(0, 6))) {
      pressEnter(composer);
      await sleep(600);
      const again = findComposer();
      if (again && (again.textContent || "").includes(text.slice(0, 6))) {
        throw new Error("النص اتكتب في واتساب لكن الإرسال ما تمش. دوس إرسال بنفسك.");
      }
    }
  }

  /* ====================== الرسائل الواردة ====================== */

  const seen = new Set();
  const pending = new Map(); // id -> محاولات القراءة
  let currentChat = null;
  let lastId = null;
  let scanTimer = null;

  const ROW_RE = /^(true|false)_.+@/;
  const chatOf = (id) => id.split("_")[1] || "";

  function nodeText(node) {
    let out = "";
    node.childNodes.forEach((n) => {
      if (n.nodeType === Node.TEXT_NODE) out += n.nodeValue;
      else if (n.nodeName === "IMG") out += n.getAttribute("alt") || "";
      else if (n.nodeName === "BR") out += "\n";
      else out += nodeText(n);
    });
    return out;
  }

  function collectText(nodes) {
    const arr = [...nodes];
    const top = arr.filter((n) => !arr.some((o) => o !== n && o.contains(n)));
    return top.map((n) => nodeText(n).replace(/\s+/g, " ").trim()).filter(Boolean).join(" ").trim();
  }

  function extractText(row) {
    const tries = [
      "[data-pre-plain-text] span.selectable-text",
      "span.selectable-text",
      "[data-testid='selectable-text']",
      "span[class*='selectable-text']",
      "[data-pre-plain-text]",
    ];
    for (const sel of tries) {
      const t = collectText(row.querySelectorAll(sel));
      if (t) return t;
    }
    // خطة أخيرة: أطول نص ظاهر بعيداً عن الوقت
    let best = "";
    row.querySelectorAll("span[dir='auto'], div[dir='auto']").forEach((n) => {
      const t = nodeText(n).replace(/\s+/g, " ").trim();
      if (t.length > best.length && !/^\d{1,2}[:٫.]\d{2}/.test(t)) best = t;
    });
    return best;
  }

  function chatTitle() {
    const el = document.querySelector("#main header [title]");
    return el ? el.getAttribute("title") || "" : "";
  }

  function getRows() {
    return [...document.querySelectorAll("[data-id]")].filter(
      (r) => ROW_RE.test(r.getAttribute("data-id")) && !r.closest("#pane-side")
    );
  }

  function scan() {
    const rows = getRows();
    if (!rows.length) { lastId = null; return; }
    const ids = rows.map((r) => r.getAttribute("data-id"));
    const chat = chatOf(ids[ids.length - 1]);

    if (chat !== currentChat) { // تغيّر الشات: كل ما فيه قديم
      currentChat = chat;
      ids.forEach((id) => seen.add(id));
      lastId = ids[ids.length - 1];
      return;
    }

    let candidates;
    const at = lastId ? ids.indexOf(lastId) : -1;
    if (at !== -1) {
      candidates = rows.slice(at + 1).filter((r) => !seen.has(r.getAttribute("data-id")));
    } else {
      candidates = rows.filter((r) => !seen.has(r.getAttribute("data-id")));
      if (candidates.length > 3) { // إعادة رسم كبيرة، مش رسائل جديدة
        ids.forEach((id) => seen.add(id));
        lastId = ids[ids.length - 1];
        return;
      }
    }

    let retry = false;
    for (const row of candidates) {
      const id = row.getAttribute("data-id");
      if (!id.startsWith("false_")) { seen.add(id); continue; } // رسائلي أنا
      const text = extractText(row);
      if (text) {
        seen.add(id);
        pending.delete(id);
        emitted += 1;
        safeSend({ type: "wa:incoming", id, text, chat: chatTitle() });
      } else {
        const n = (pending.get(id) || 0) + 1;
        pending.set(id, n);
        if (n >= 6) { seen.add(id); pending.delete(id); } // وسائط بدون نص
        else retry = true;
      }
    }
    // الصفوف الأقدم (تحميل تاريخ المحادثة بالتمرير) تُعدّ مقروءة
    ids.forEach((id) => { if (!pending.has(id)) seen.add(id); });
    lastId = ids[ids.length - 1];
    if (seen.size > 5000) { const keep = [...seen].slice(-2000); seen.clear(); keep.forEach((k) => seen.add(k)); }
    if (retry) schedule(450);
  }

  /* رسائل المحادثات غير المفتوحة: نراقب شارات "غير مقروء" في قائمة المحادثات */
  const listState = new Map(); // اسم المحادثة -> بصمة آخر حالة
  let listBaselined = false;
  let emitted = 0;
  const MEDIA_RE = /^(📷|🎤|🎥|🎵|📎|photo|video|voice|audio|sticker|gif|صورة|فيديو|رسالة صوتية|ملصق)/i;

  function unreadBadges(pane) {
    return [...pane.querySelectorAll("span[aria-label]")].filter((b) => /unread|غير مقروء/i.test(b.getAttribute("aria-label") || ""));
  }

  function rowOf(badge, pane) {
    let row = badge;
    for (let i = 0; i < 10; i++) {
      const p = row.parentElement;
      if (!p || p === pane) break;
      row = p;
      const role = row.getAttribute("role");
      if (role === "listitem" || role === "row") break;
      if (row.querySelector("span[title]") && row.querySelectorAll("span[dir]").length >= 2) break;
    }
    return row;
  }

  function readListRow(row, badge) {
    const titleEl = row.querySelector("span[title]");
    const title = titleEl ? (titleEl.getAttribute("title") || titleEl.textContent || "").trim() : "";
    let preview = "";
    row.querySelectorAll("span[dir], span[title]").forEach((n) => {
      if (n.querySelector("span")) return; // ورقة فقط
      const t = (n.textContent || "").replace(/\s+/g, " ").trim();
      if (!t || t === title || /^\d{1,3}$/.test(t) || /^\d{1,2}[:٫.]\d{2}/.test(t)) return;
      if (t.length > preview.length) preview = t;
    });
    const count = parseInt((badge.textContent || "").trim(), 10) || 1;
    return { title, preview, count };
  }

  function scanList() {
    const pane = document.getElementById("pane-side");
    if (!pane) return;
    const open = chatTitle();
    const live = new Set();
    for (const badge of unreadBadges(pane)) {
      const info = readListRow(rowOf(badge, pane), badge);
      if (!info.title || !info.preview) continue;
      live.add(info.title);
      const key = info.count + "|" + info.preview;
      const old = listState.get(info.title);
      listState.set(info.title, key);
      if (!listBaselined || old === key) continue;
      if (info.title === open) continue;      // المحادثة المفتوحة يتولاها المسار الأول
      if (MEDIA_RE.test(info.preview)) continue;
      emitted += 1;
      safeSend({ type: "wa:incoming", id: "list:" + info.title + ":" + key, text: info.preview, chat: info.title, source: "list" });
    }
    for (const t of [...listState.keys()]) if (!live.has(t)) listState.delete(t);
    listBaselined = true;
  }

  function runScans() {
    try { scan(); } catch (e) { console.warn("[رفيق] scan", e); }
    try { scanList(); } catch (e) { console.warn("[رفيق] scanList", e); }
  }

  function schedule(ms) {
    clearTimeout(scanTimer);
    scanTimer = setTimeout(runScans, ms);
  }

  new MutationObserver(() => schedule(250)).observe(document.body, { childList: true, subtree: true });
  schedule(1200);

  /* ====================== صندوق الإشارة العائم ====================== */

  let overlay = null;
  let cancelHook = null;
  function buildOverlay() {
    const host = document.createElement("div");
    host.id = "rafeeq-overlay-host";
    host.style.cssText = "all:initial;position:fixed;z-index:2147483647;left:24px;bottom:24px;";
    const root = host.attachShadow({ mode: "closed" });
    root.innerHTML = `
      <style>
        .box{width:300px;background:#0f1a17;color:#fff;border-radius:14px;box-shadow:0 8px 30px rgba(0,0,0,.45);
             font-family:"Segoe UI",Tahoma,Arial,sans-serif;direction:rtl;overflow:hidden;display:none}
        .box.show{display:block}
        .bar{display:flex;align-items:center;gap:6px;padding:6px 10px;background:#0c6ca8;cursor:move;user-select:none;font-size:13px}
        .bar b{flex:1}
        .bar button{background:rgba(255,255,255,.2);border:0;color:#fff;border-radius:6px;cursor:pointer;padding:2px 8px;font-size:13px}
        video{width:100%;display:block;background:#000;aspect-ratio:4/3;object-fit:contain}
        .word{padding:8px 10px;font-size:18px;text-align:center;min-height:24px}
        .chips{display:flex;flex-wrap:wrap;gap:4px;padding:0 10px 10px}
        .chip{font-size:12px;padding:2px 8px;border-radius:99px;background:#24362f}
        .chip.on{background:#0c6ca8}.chip.done{opacity:.55}.chip.miss{background:#5b2a2a}
      </style>
      <div class="box" id="box">
        <div class="bar" id="bar"><b>رفيق — إشارة</b><button id="stop" title="إيقاف">⏹</button><button id="x" title="إغلاق">✕</button></div>
        <video id="v" muted playsinline></video>
        <div class="word" id="w"></div>
        <div class="chips" id="c"></div>
      </div>`;
    document.documentElement.appendChild(host);
    const $ = (id) => root.getElementById(id);
    const o = { host, box: $("box"), v: $("v"), w: $("w"), c: $("c"), queue: [], playing: false, run: 0, hideTimer: null };

    // سحب الصندوق
    let drag = null;
    $("bar").addEventListener("mousedown", (e) => {
      if (e.target.tagName === "BUTTON") return;
      const r = host.getBoundingClientRect();
      drag = { dx: e.clientX - r.left, dy: e.clientY - r.top };
      e.preventDefault();
    });
    window.addEventListener("mousemove", (e) => {
      if (!drag) return;
      host.style.left = Math.max(0, e.clientX - drag.dx) + "px";
      host.style.top = Math.max(0, e.clientY - drag.dy) + "px";
      host.style.bottom = "auto";
    });
    window.addEventListener("mouseup", () => { drag = null; });
    $("x").addEventListener("click", () => stopOverlay(true));
    $("stop").addEventListener("click", () => stopOverlay(false));
    return o;
  }

  function stopOverlay(hide) {
    if (!overlay) return;
    overlay.run += 1;
    overlay.queue = [];
    overlay.playing = false;
    if (cancelHook) { const c = cancelHook; cancelHook = null; c(); }
    try { overlay.v.pause(); } catch (e) { /* ignore */ }
    if (hide) overlay.box.classList.remove("show");
  }

  function playClip(o, url, speed, myRun) {
    return new Promise((resolve) => {
      const v = o.v;
      let done = false, triedBlob = false, timer = null;
      const finish = (ok) => {
        if (done) return; done = true; clearTimeout(timer);
        v.onended = null; v.onerror = null; resolve(ok);
      };
      v.onended = () => finish(true);
      v.onerror = async () => {
        if (triedBlob || myRun !== o.run) return finish(false);
        triedBlob = true; // قد تمنع سياسة واتساب الرابط المباشر، فنجرب blob
        try {
          const r = await fetch(url);
          if (!r.ok) throw new Error("HTTP " + r.status);
          v.src = URL.createObjectURL(await r.blob());
          v.playbackRate = speed;
          await v.play();
        } catch (e) { finish(false); }
      };
      v.src = url;
      v.defaultPlaybackRate = speed;
      v.playbackRate = speed;
      timer = setTimeout(() => finish(false), 20000);
      const p = v.play();
      if (p && p.catch) p.catch((e) => { if (!(e && e.name === "AbortError")) finish(false); });
      cancelHook = () => finish(false);
    });
  }

  async function drain(o) {
    if (o.playing) return;
    o.playing = true;
    const myRun = o.run;
    while (o.queue.length && myRun === o.run) {
      const job = o.queue.shift();
      o.c.innerHTML = "";
      const chips = job.items.map((it) => {
        const s = document.createElement("span");
        s.className = "chip" + (it.url ? "" : " miss");
        s.textContent = it.word;
        o.c.appendChild(s);
        return s;
      });
      for (let i = 0; i < job.items.length; i++) {
        if (myRun !== o.run) break;
        const it = job.items[i];
        if (!it.url) continue;
        chips[i].classList.add("on");
        o.w.textContent = it.word;
        const ok = await playClip(o, it.url, job.speed || 1, myRun);
        chips[i].classList.remove("on");
        chips[i].classList.add(ok ? "done" : "miss");
      }
      if (myRun === o.run) o.w.textContent = "✓";
    }
    if (myRun === o.run) {
      o.playing = false;
      clearTimeout(o.hideTimer);
      o.hideTimer = setTimeout(() => { if (!o.playing) o.box.classList.remove("show"); }, 6000);
    }
  }

  function enqueueSigns(items, speed) {
    if (!overlay) overlay = buildOverlay();
    clearTimeout(overlay.hideTimer);
    overlay.box.classList.add("show");
    overlay.queue.push({ items, speed });
    drain(overlay);
  }

  /* ====================== رسائل من اللوحة ====================== */

  chrome.runtime.onMessage.addListener((msg, _sender, sendResponse) => {
    if (!msg || typeof msg.type !== "string" || !msg.type.startsWith("wa:")) return;
    if (msg.type === "wa:ping") {
      const rows = getRows();
      const inc = rows.filter((r) => r.getAttribute("data-id").startsWith("false_"));
      const pane = document.getElementById("pane-side");
      sendResponse({
        ok: true, chat: chatTitle(), composer: !!findComposer(),
        diag: {
          rows: rows.length, incomingRows: inc.length,
          lastIncoming: inc.length ? extractText(inc[inc.length - 1]).slice(0, 60) : "",
          hasChatList: !!pane, unreadBadges: pane ? unreadBadges(pane).length : 0,
          listTracked: listState.size, emitted,
        },
      });
      return;
    }
    if (msg.type === "wa:send") {
      sendMessage(String(msg.text || ""), !!msg.send)
        .then(() => sendResponse({ ok: true }))
        .catch((e) => sendResponse({ ok: false, error: e.message }));
      return true;
    }
    if (msg.type === "wa:overlay") {
      enqueueSigns(Array.isArray(msg.items) ? msg.items : [], msg.speed);
      sendResponse({ ok: true });
      return;
    }
    if (msg.type === "wa:overlay-stop") {
      stopOverlay(true);
      sendResponse({ ok: true });
    }
  });

  safeSend({ type: "wa:hello" });
})();

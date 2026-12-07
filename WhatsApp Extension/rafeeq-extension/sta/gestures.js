/* gestures.js — الوضع الأساسي: إيماءات جاهزة (أرقام + إيموجي اليد) → نص يعدّله المستخدم. بلا مجموعات بيانات.
   مبنية على قواعد بسيطة على نقاط اليد (أي أصابع مرفوعة)، لا تحتاج تدريباً.
   للإشارات التي تريدها بنفسك (أي شكل/حركة): تبويب «تدريب مخصص» يسجّل عيناتك أنت. */
const $ = (id) => document.getElementById(id);
const KEY = "sta_gestures_v3";
const TICK_MS = 80;
const FING = ["الإبهام", "السبابة", "الوسطى", "البنصر", "الخنصر"];

/* جاهزة للاستعمال: لكل إيماءة معنى لليد اليسرى (تحيات وضمائر) ومعنى لليد اليمنى (طلبات وأفعال). كلها قابلة للتعديل */
const DEFAULTS = [
  { id: "g1", emoji: "☝️", pats: ["01000"], text: "1", left: "مرحباً", right: "نعم" },
  { id: "g2", emoji: "✌️", pats: ["01100"], text: "2", left: "كيف حالك؟", right: "لا" },
  { id: "g3", emoji: "3️⃣", pats: ["01110", "11100"], text: "3", left: "أنا", right: "أريد" },
  { id: "g4", emoji: "4️⃣", pats: ["01111"], text: "4", left: "أنت", right: "أحتاج مساعدة" },
  { id: "g5", emoji: "🖐️", pats: ["11111"], text: "5", left: "مع السلامة", right: "شكراً" },
  { id: "g0", emoji: "✊", pats: ["00000"], text: "0", left: "انتظر", right: "توقف" },
  { id: "gup", emoji: "👍", pats: ["10000"], text: "نعم", left: "أنا بخير", right: "موافق" },
  { id: "gcall", emoji: "🤙", pats: ["10001"], text: "اتصل بي", left: "اتصل بي", right: "أريد أن أتصل" },
  { id: "glove", emoji: "🤟", pats: ["11001"], text: "أحبك" },
  { id: "grock", emoji: "🤘", pats: ["01001"], text: "رائع", left: "رائع", right: "ممتاز" },
  { id: "gok", emoji: "👌", pats: ["OK"], text: "تمام", left: "تمام", right: "حسناً" }
].map((g) => Object.assign({ left: "", right: "", on: true }, g));

let S = null;
const CFG_KEY = "sta_g_cfg_v1";
const cfg = { holdMs: 500, size: 1.2, tol: 0.3, panels: true, hideBar: false };
try { Object.assign(cfg, JSON.parse(localStorage.getItem(CFG_KEY))); } catch (e) { /* ignore */ }
const saveCfg = () => { try { localStorage.setItem(CFG_KEY, JSON.stringify(cfg)); } catch (e) { /* ignore */ } };
const holdTicks = () => Math.max(2, Math.round(cfg.holdMs / TICK_MS));
let gestures = JSON.parse(JSON.stringify(DEFAULTS));
try {
  const j = JSON.parse(localStorage.getItem(KEY));
  if (Array.isArray(j)) gestures = j;
} catch (e) { /* ignore */ }
const save = () => { try { localStorage.setItem(KEY, JSON.stringify(gestures)); } catch (e) { /* ignore */ } };

const textFor = (g, side) => {
  const t = (g[side] || "").trim() || (g.text || "").trim();
  return t === "-" ? "" : t;
};

/* حالة الأصابع من شكل اليد (63 رقماً: 21 نقطة xyz نسبةً للمعصم؛ لا تتأثر بالدوران) */
function pose(s) {
  const P = (i) => [s[i * 3], s[i * 3 + 1], s[i * 3 + 2]];
  const d = (a, b) => Math.hypot(a[0] - b[0], a[1] - b[1], a[2] - b[2]);
  const w = P(0);
  const f = [d(P(4), P(17)) > d(P(3), P(17)) * 1.1 ? 1 : 0];
  [[6, 8], [10, 12], [14, 16], [18, 20]].forEach(([pip, tip]) => f.push(d(w, P(tip)) > d(w, P(pip)) * 1.15 ? 1 : 0));
  const palm = d(w, P(9)) || 1;
  const ok = d(P(4), P(8)) < palm * 0.35 && f[2] && f[3] && f[4];
  return { bits: f.join(""), ok, s };
}

/* مسافة شكلين (جذر متوسط المربعات لكل نقطة)؛ الشكل مقيس نسبةً للمعصم فلا يتأثر بمكان اليد في الصورة */
function shapeDist(a, b) {
  let sum = 0;
  for (let i = 0; i < 63; i++) { const d = a[i] - b[i]; sum += d * d; }
  return Math.sqrt(sum / 21);
}

function match(p) {
  const on = gestures.filter((g) => g.on);
  let best = null;
  let bd = Infinity;
  on.forEach((g) => {
    if (!g.useShape || !g.shape) return;
    const d = shapeDist(p.s, g.shape);
    if (d < bd) { bd = d; best = g; }
  });
  if (best && bd <= cfg.tol) return best; // الشكل الملتقَط له الأولوية
  const okG = p.ok && on.find((g) => !g.useShape && g.pats.includes("OK"));
  if (okG) return okG;
  return on.find((g) => !g.useShape && g.pats.includes(p.bits)) || null;
}

const sideOfSlot = (slot) => ((slot === 0) !== !!S.settings.swapHands ? "right" : "left"); // الخانة 0 = اليمنى ما لم يُعكس التعريف
const mirrored = () => /scaleX/.test(getComputedStyle(document.documentElement).getPropertyValue("--mirror"));
const st = { left: { id: null, ticks: 0, fired: false }, right: { id: null, ticks: 0, fired: false } };

/* ---------- اللوحتان فوق الكاميرا ---------- */
function buildPanels() {
  ["left", "right"].forEach((side) => {
    const p = document.createElement("div");
    p.id = "q-" + side;
    p.className = "q-panel hidden";
    $("videoWrap").appendChild(p);
  });
}

function renderPanels() {
  const mir = mirrored();
  ["left", "right"].forEach((side) => {
    const p = $("q-" + side);
    const screenRight = (side === "right") === mir; // الكاميرا المعكوسة: يدك اليمنى على يمين الشاشة
    p.classList.toggle("q-r", screenRight);
    p.classList.toggle("q-l", !screenRight);
    p.innerHTML = "";
    const h = document.createElement("div");
    h.className = "q-head";
    h.textContent = side === "left" ? "اليد اليسرى" : "اليد اليمنى";
    p.appendChild(h);
    gestures.filter((g) => g.on && textFor(g, side)).forEach((g) => {
      const row = document.createElement("div");
      row.className = "q-row";
      row.dataset.id = g.id;
      const e = document.createElement("b");
      e.textContent = g.emoji;
      const t = document.createElement("span");
      t.textContent = textFor(g, side);
      const bar = document.createElement("i");
      row.append(e, t, bar);
      p.appendChild(row);
    });
  });
}

function paint(side, id, frac) {
  const p = $("q-" + side);
  if (!p) return;
  p.querySelectorAll(".q-row").forEach((r) => {
    const on = r.dataset.id === id;
    r.classList.toggle("on", on);
    r.querySelector("i").style.width = on ? Math.round(frac * 100) + "%" : "0%";
  });
}

function fire(side, g) {
  const w = textFor(g, side);
  if (!w) return;
  S.pushWord(w);
  const r = $("q-" + side).querySelector('.q-row[data-id="' + g.id + '"]');
  if (r) { r.classList.add("hit"); setTimeout(() => r.classList.remove("hit"), 400); }
}

const paneOn = () => {
  const pane = document.querySelector('.pane[data-pane="quick"]');
  return !!(pane && pane.classList.contains("active"));
};

function tick() {
  const on = paneOn();
  ["left", "right"].forEach((s) => $("q-" + s).classList.toggle("hidden", !on || !cfg.panels));
  if (!on) return;
  const f = S.frame;
  const cur = { left: null, right: null };
  if (f && performance.now() - f.t < 300) {
    [0, 1].forEach((slot) => { if (f.h[slot]) cur[sideOfSlot(slot)] = match(pose(f.h[slot].s)); });
  }
  ["left", "right"].forEach((side) => {
    const s = st[side];
    const g = cur[side] && textFor(cur[side], side) ? cur[side] : null;
    const id = g ? g.id : null;
    if (id !== s.id) { s.id = id; s.ticks = 0; s.fired = false; } else s.ticks++;
    if (g) {
      if (!s.fired && s.ticks >= holdTicks()) { s.fired = true; fire(side, g); }
      paint(side, id, s.fired ? 1 : Math.min(1, s.ticks / holdTicks()));
    } else paint(side, null, 0);
  });
}

/* ---------- جدول التعديل ---------- */
function renderTable() {
  const box = $("gTable");
  box.innerHTML = "";
  gestures.forEach((g, idx) => {
    const row = document.createElement("div");
    row.className = "g-row";
    const mk = (tag, props, ev, fn) => {
      const x = document.createElement(tag);
      Object.assign(x, props);
      if (ev) x.addEventListener(ev, () => fn(x));
      return x;
    };
    const on = mk("input", { type: "checkbox", checked: !!g.on, title: "تفعيل" }, "change", (x) => { g.on = x.checked; save(); renderPanels(); });
    const em = mk("input", { type: "text", value: g.emoji, className: "g-emoji", maxLength: 8 }, "change", (x) => { g.emoji = x.value.trim() || "✋"; save(); renderPanels(); });
    const pat = document.createElement("span");
    pat.className = "g-pat";
    if (g.useShape) {
      pat.textContent = "📷 شكل يد ملتقَط";
    } else if (g.pats.includes("OK")) {
      pat.textContent = "👌 دائرة الإبهام والسبابة + 3 أصابع";
    } else {
      const bits = g.pats[0].split("");
      bits.forEach((b, i) => {
        const l = document.createElement("label");
        l.title = FING[i];
        const c = mk("input", { type: "checkbox", checked: b === "1" }, "change", (x) => {
          bits[i] = x.checked ? "1" : "0";
          g.pats = [bits.join("")];
          save();
        });
        l.append(c, document.createTextNode(FING[i][0] === "ا" ? "إ" : FING[i].slice(0, 2)));
        pat.appendChild(l);
      });
    }
    const txt = mk("input", { type: "text", value: g.text, placeholder: "النص", className: "g-text" }, "change", (x) => { g.text = x.value; save(); renderPanels(); });
    const l = mk("input", { type: "text", value: g.left, placeholder: "يسرى (اختياري)", className: "g-text" }, "change", (x) => { g.left = x.value; save(); renderPanels(); });
    const r = mk("input", { type: "text", value: g.right, placeholder: "يمنى (اختياري)", className: "g-text" }, "change", (x) => { g.right = x.value; save(); renderPanels(); });
    const del = mk("button", { type: "button", textContent: "✕", className: "danger", title: "حذف" }, "click", () => { gestures.splice(idx, 1); save(); renderTable(); renderPanels(); });
    row.append(on, em, pat, txt, l, r, del);
    box.appendChild(row);
  });
}

function init() {
  S = window.STA;
  buildPanels();
  renderPanels();
  renderTable();
  $("gAdd").addEventListener("click", () => {
    gestures.push({ id: "c" + Date.now(), emoji: "✋", pats: ["11000"], text: "", left: "", right: "", on: true });
    save();
    renderTable();
  });
  $("gReset").addEventListener("click", () => {
    if (!confirm("استرجاع الإيماءات الافتراضية؟ ستُحذف تعديلاتك.")) return;
    gestures = JSON.parse(JSON.stringify(DEFAULTS));
    save();
    renderTable();
    renderPanels();
  });
  document.querySelectorAll(".tab, #uiMirror").forEach((e) => e.addEventListener("click", () => setTimeout(renderPanels, 0)));
  setInterval(tick, TICK_MS);
  setInterval(() => document.body.classList.toggle("no-trained", !S.data.signs.some((x) => x.samples.length > 0)), 700);
  initSettings();
}

/* ---------- سرعة الاكتشاف، حجم اللوحات، تساهل الشكل ---------- */
function initSettings() {
  const hold = $("gHold");
  const holdV = $("gHoldV");
  const size = $("gSize");
  const tol = $("gTol");
  const tolV = $("gTolV");
  hold.value = cfg.holdMs;
  size.value = String(cfg.size);
  tol.value = cfg.tol;
  const show = () => {
    holdV.textContent = (cfg.holdMs / 1000).toFixed(2) + " ث";
    tolV.textContent = Number(cfg.tol).toFixed(2);
    document.documentElement.style.setProperty("--qs", cfg.size);
  };
  show();
  /* إخفاء/إظهار جدول الإيماءات، إخفاء اللوحات فوق الكاميرا، ومسح الكل للبدء من الصفر */
  const applyBar = () => {
    $("gBody").classList.toggle("hidden", !!cfg.hideBar);
    $("gHideBar").textContent = cfg.hideBar ? "إظهار الجدول" : "إخفاء الجدول";
  };
  applyBar();
  $("gHideBar").addEventListener("click", () => { cfg.hideBar = !cfg.hideBar; saveCfg(); applyBar(); });
  $("gPanels").checked = cfg.panels !== false;
  $("gPanels").addEventListener("change", () => { cfg.panels = $("gPanels").checked; saveCfg(); });
  $("gClear").addEventListener("click", () => {
    if (!confirm("مسح كل الإيماءات والبدء من الصفر؟ (يمكنك استرجاع الافتراضية لاحقاً)")) return;
    gestures = [];
    save();
    renderTable();
    renderPanels();
    S.setStatus("الجدول فارغ. أضف إيماءاتك أو التقطها من الكاميرا.", "ok");
  });
  hold.addEventListener("input", () => { cfg.holdMs = parseInt(hold.value, 10); saveCfg(); show(); });
  size.addEventListener("change", () => { cfg.size = parseFloat(size.value); saveCfg(); show(); });
  tol.addEventListener("input", () => { cfg.tol = parseFloat(tol.value); saveCfg(); show(); });

  /* التقاط إيماءة من الكاميرا: ثلاث ثوانٍ للتحضير ثم ثانية تُؤخذ فيها اليد */
  $("gCapture").addEventListener("click", async () => {
    const text = $("gCapText").value.trim();
    if (!text) { S.setStatus("اكتب النص الذي ستمثله الإيماءة أولاً.", "error"); return; }
    const hand = $("gCapHand").value;
    const btn = $("gCapture");
    btn.disabled = true;
    for (let i = 3; i > 0; i--) { S.setStatus("جهّز إيماءتك... " + i); await new Promise((r) => setTimeout(r, 1000)); }
    S.setStatus("ثبّت إيماءتك الآن...");
    const shapes = [];
    const bits = {};
    const t0 = Date.now();
    while (Date.now() - t0 < 1000) {
      const f = S.frame;
      if (f && performance.now() - f.t < 300) {
        for (const slot of [0, 1]) {
          if (!f.h[slot]) continue;
          if (hand !== "any" && sideOfSlot(slot) !== hand) continue;
          const p = pose(f.h[slot].s);
          shapes.push(p.s);
          bits[p.bits] = (bits[p.bits] || 0) + 1;
          break;
        }
      }
      await new Promise((r) => setTimeout(r, 50));
    }
    btn.disabled = false;
    if (shapes.length < 8) { S.setStatus("لم أرَ يداً بوضوح. شغّل الكاميرا وأعد المحاولة.", "error"); return; }
    const avg = Array.from({ length: 63 }, (_, i) => +(shapes.reduce((a, s) => a + s[i], 0) / shapes.length).toFixed(3));
    const topBits = Object.keys(bits).sort((a, b) => bits[b] - bits[a])[0];
    const byShape = $("gCapMode").value === "shape";
    gestures.push({
      id: "c" + Date.now(), emoji: $("gCapEmoji").value.trim() || "✋", pats: [topBits], shape: avg, useShape: byShape,
      text: hand === "any" ? text : "-", left: hand === "left" ? text : "", right: hand === "right" ? text : "", on: true
    });
    save();
    renderTable();
    renderPanels();
    $("gCapText").value = "";
    S.setStatus("حُفظت الإيماءة «" + text + "» " + (byShape ? "(مطابقة الشكل الكامل)." : "(حسب الأصابع المرفوعة)."), "ok");
  });

  /* حفظ / استيراد الإيماءات */
  $("gExport").addEventListener("click", () => {
    const a = document.createElement("a");
    a.href = URL.createObjectURL(new Blob([JSON.stringify({ gestures, cfg }, null, 1)], { type: "application/json" }));
    a.download = "sta_gestures.json";
    a.click();
    setTimeout(() => URL.revokeObjectURL(a.href), 1000);
  });
  $("gImport").addEventListener("change", async (e) => {
    try {
      const j = JSON.parse(await e.target.files[0].text());
      const list = Array.isArray(j) ? j : j.gestures;
      if (!Array.isArray(list)) throw new Error("bad");
      list.forEach((x) => {
        if (!x || !x.id || !Array.isArray(x.pats)) return;
        const i = gestures.findIndex((y) => y.id === x.id);
        if (i >= 0) gestures[i] = x; else gestures.push(x);
      });
      save();
      renderTable();
      renderPanels();
      S.setStatus("استُوردت الإيماءات.", "ok");
    } catch (err) { S.setStatus("ملف الإيماءات غير صالح.", "error"); }
    e.target.value = "";
  });
}

if (window.STA) init(); else window.addEventListener("sta-ready", init, { once: true });

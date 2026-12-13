/* handui.js — لوحة اليد المتوقعة، جدول الأدوار، تصحيح الأخطاء، الأزواج المختلطة، إعدادات اليدين
   يعتمد على الجسر window.STA الذي يوفّره app.js */
import { HAND_LABEL, HAND_SHORT, ROLE_LABEL } from "./roles.js";

const $ = (id) => document.getElementById(id);
let S = null;

const nameOf = (id) => {
  const s = S.data.signs.find((x) => x.id === id);
  return s ? s.arabic : id;
};
const slotName = (slot) => ((slot === 0) !== !!S.settings.swapHands ? "right" : "left"); // الخانة 0 = اليمنى ما لم يُعكس التعريف

function usedHand(q) {
  if (!q || !(q.anyFrac > 0)) return null;
  if (q.bothFrac / q.anyFrac >= 0.5) return "both";
  return q.slotFrac[0] >= q.slotFrac[1] ? slotName(0) : slotName(1);
}

/* ---------- لوحة اليد المتوقعة للكلمة المختارة ---------- */
function renderCard() {
  const sign = S.currentSign();
  const w = $("handWord");
  if (!sign) { w.textContent = "—"; $("handExpect").textContent = "اختر كلمة."; return; }
  w.textContent = sign.arabic;
  $("handSel").value = sign.hand || "auto";
  $("roleSel").value = sign.role || "auto";
  const exp = S.expectedHand(sign, S.settings);
  let txt = "المتوقع: " + HAND_LABEL[exp.hand] + " — " + exp.why + ".";
  const n = sign.samples.length;
  if (n) {
    const pick = Math.min(8, n);
    let r = 0, l = 0, b = 0;
    for (let k = 0; k < pick; k++) {
      const st = S.handStats(sign.samples[Math.floor((k * n) / pick)]);
      const both = st.bothFrac;
      const rs = S.settings.swapHands ? 1 : 0;
      r += st.slotFrac[rs] - both;
      l += st.slotFrac[1 - rs] - both;
      b += both;
    }
    const f = (x) => Math.round((x / pick) * 100) + "%";
    txt += " من عيناتها: يمنى وحدها " + f(r) + " • يسرى وحدها " + f(l) + " • اليدان معاً " + f(b) + ".";
  }
  $("handExpect").textContent = txt;
}

function renderTable() {
  const ul = $("roleTable");
  ul.innerHTML = "";
  const cur = S.currentSign();
  S.data.signs.forEach((s) => {
    const exp = S.expectedHand(s, S.settings);
    const li = document.createElement("li");
    if (cur && cur.id === s.id) li.className = "cur";
    const nm = document.createElement("span");
    nm.textContent = s.arabic;
    const tg = document.createElement("span");
    tg.className = "gh-tags";
    const bits = [];
    bits.push(exp.hand === "any" ? "أي يد" : HAND_LABEL[exp.hand]);
    if (exp.role !== "any") bits.push(exp.role === "ref" ? "مرجع" : "فعل");
    if (exp.source === "user") bits.push("✎");
    tg.textContent = bits.join(" • ");
    // تعديل اليد مباشرة من الجدول: تلقائي / يسرى / يمنى / اليدان
    const hs = document.createElement("select");
    hs.className = "hand-pick";
    hs.setAttribute("aria-label", "اليد المتوقعة للكلمة " + s.arabic);
    [["auto", "تلقائي"], ["left", "يسرى"], ["right", "يمنى"], ["both", "اليدان"]].concat(s.hand === "any" ? [["any", "أي يد"]] : []).forEach(([v, t]) => {
      const o = document.createElement("option");
      o.value = v;
      o.textContent = t;
      hs.appendChild(o);
    });
    hs.value = s.hand || "auto";
    hs.addEventListener("change", () => {
      s.hand = hs.value;
      S.saveData();
      renderCard();
      renderTable();
    });
    const b = document.createElement("button");
    b.type = "button";
    b.textContent = "اختيار";
    b.addEventListener("click", () => {
      S.el.wordSelect.value = s.id;
      S.el.wordSelect.dispatchEvent(new Event("change", { bubbles: true }));
      renderCard();
      renderTable();
    });
    li.append(nm, tg, hs, b);
    ul.appendChild(li);
  });
}

/* ---------- الكاميرا الآن + آخر قراءة + التصحيح ---------- */
function fillSelects() {
  ["fixSelect", "pairA", "pairB"].forEach((id) => {
    const sel = $(id);
    const prev = sel.value;
    sel.innerHTML = "";
    S.data.signs.forEach((s) => {
      const o = document.createElement("option");
      o.value = s.id;
      o.textContent = s.arabic;
      sel.appendChild(o);
    });
    if (prev && S.data.signs.some((s) => s.id === prev)) sel.value = prev;
  });
}

function renderLive() {
  const l = S.live;
  let t = "لا يد ظاهرة";
  if (l[0] && l[1]) t = "اليدان ظاهرتان";
  else if (l[0] || l[1]) t = "تظهر " + HAND_LABEL[slotName(l[0] ? 0 : 1)];
  $("handLive").textContent = "الكاميرا ترى الآن: " + t;
}

let lastShown = 0;
function renderLast() {
  const now = Date.now();
  if (now - lastShown < 250) return;
  lastShown = now;
  const q = S.last;
  if (!q || !q.res) return;
  const r = q.res;
  const exp = S.expectedHand(r.sign, S.settings);
  const used = usedHand(r.qStats);
  let t = "آخر قراءة: «" + r.sign.arabic + "» (" + (r.accepted ? "مقبولة" : "مرفوضة") + ")";
  if (used) t += " • اليد المستعملة: " + HAND_LABEL[used];
  t += " • المتوقعة لها: " + HAND_LABEL[exp.hand];
  $("fixLast").textContent = t;
  checkConfusion();
}

function checkConfusion() {
  const box = $("confSuggest");
  const need = CONFIG.CONFUSION_SUGGEST_AFTER || 6;
  const pairs = new Set(S.settings.pairs || []);
  let found = null;
  S.confusion.forEach((n, k) => { if (!found && n >= need && !pairs.has(k)) found = k; });
  if (!found) { box.classList.add("hidden"); return; }
  const [a, b] = found.split("|");
  box.innerHTML = "";
  box.classList.remove("hidden");
  const msg = document.createElement("span");
  msg.textContent = "«" + nameOf(a) + "» و«" + nameOf(b) + "» تختلطان كثيراً. ";
  const mk = (label, fn) => {
    const x = document.createElement("button");
    x.type = "button";
    x.textContent = label;
    x.addEventListener("click", fn);
    return x;
  };
  box.append(
    msg,
    mk("علّمهما كمختلطتين", () => { S.addPair(a, b); S.confusion.delete(found); }),
    mk("أعد تسجيل «" + nameOf(a) + "»", () => S.rerecordWord(a)),
    mk("أعد تسجيل «" + nameOf(b) + "»", () => S.rerecordWord(b)),
    mk("تجاهل", () => { S.confusion.delete(found); box.classList.add("hidden"); })
  );
}

function renderPairs() {
  const ul = $("pairList");
  ul.innerHTML = "";
  const list = S.settings.pairs || [];
  if (!list.length) {
    const li = document.createElement("li");
    li.className = "dim";
    li.textContent = "لا توجد أزواج مختلطة.";
    ul.appendChild(li);
    return;
  }
  list.forEach((k) => {
    const [a, b] = k.split("|");
    const li = document.createElement("li");
    const nm = document.createElement("span");
    nm.textContent = nameOf(a) + " ↔ " + nameOf(b);
    const mk = (label, fn, cls) => {
      const x = document.createElement("button");
      x.type = "button";
      x.textContent = label;
      if (cls) x.className = cls;
      x.addEventListener("click", fn);
      return x;
    };
    const wrap = document.createElement("span");
    wrap.className = "pair-btns";
    wrap.append(mk("إعادة تسجيل " + nameOf(a), () => S.rerecordWord(a)), mk("إعادة تسجيل " + nameOf(b), () => S.rerecordWord(b)), mk("إزالة", () => S.removePair(k), "danger"));
    li.append(nm, wrap);
    ul.appendChild(li);
  });
}

/* ---------- إعدادات اليدين ---------- */
function syncSettings() {
  const st = S.settings;
  $("handMode").checked = st.handMode !== false;
  $("dominantSel").value = st.dominant;
  $("swapHands").checked = !!st.swapHands;
  $("handPenaltyRange").value = st.handPenalty;
  $("handPenaltyValue").textContent = Number(st.handPenalty).toFixed(2);
  $("pairMarginRange").value = st.pairMargin;
  $("pairMarginValue").textContent = st.pairMargin + "%";
}

/* ---------- معايرة اليدين تلقائياً (تعويض وضع المرآة / الكاميرا المعكوسة) ----------
   تعريف المشروع: الخانة 0 = اليد الأقرب لليسار في الصورة الخام. كاميرا أمامية عادية: يدك اليمنى تظهر هناك.
   بعض الأجهزة تُرسل الصورة معكوسة أصلاً، فنتحقق: ارفع يدك اليمنى فقط ونرى أي خانة تظهر فيها. */
function calibrateHands() {
  const btn = $("calibHands");
  const out = $("calibMsg");
  const c = [0, 0];
  const t0 = Date.now();
  btn.disabled = true;
  out.textContent = "ارفع يدك اليمنى فقط أمام الكاميرا لمدة 3 ثوانٍ...";
  const iv = setInterval(() => {
    const l = S.live;
    if (l[0] && !l[1]) c[0]++;
    else if (l[1] && !l[0]) c[1]++;
    if (Date.now() - t0 < 3000) return;
    clearInterval(iv);
    btn.disabled = false;
    if (c[0] + c[1] < 8) {
      out.textContent = "لم أرَ يداً واحدة بوضوح. شغّل الكاميرا وارفع يدك اليمنى وحدها ثم أعد المحاولة.";
      return;
    }
    const swap = c[1] > c[0];
    S.settings.swapHands = swap;
    $("swapHands").checked = swap;
    S.saveSettings();
    renderTable();
    renderCard();
    out.textContent = swap
      ? "يدك اليمنى ظهرت على يمين الصورة الخام (كاميرا معكوسة) ← فُعِّل «اعكس تعريف اليدين» تلقائياً."
      : "الإعداد صحيح: يدك اليمنى تظهر على يسار الصورة الخام. وضع المرآة في المظهر لا يؤثر على التعرّف.";
  }, 100);
}

function refreshAll() {
  fillSelects();
  renderCard();
  renderTable();
  renderPairs();
  syncSettings();
}

function init() {
  S = window.STA;
  const st = S.settings;

  $("handSel").addEventListener("change", () => {
    const s = S.currentSign();
    if (!s) return;
    s.hand = $("handSel").value;
    S.saveData();
    S.setStatus("اليد المتوقعة للكلمة «" + s.arabic + "»: " + HAND_LABEL[s.hand] + ".", "ok");
    renderCard();
    renderTable();
  });
  $("roleSel").addEventListener("change", () => {
    const s = S.currentSign();
    if (!s) return;
    s.role = $("roleSel").value;
    S.saveData();
    renderCard();
    renderTable();
  });
  $("reRecBtn").addEventListener("click", () => {
    const s = S.currentSign();
    if (s) S.rerecordWord(s.id);
  });
  S.el.wordSelect.addEventListener("change", () => { renderCard(); renderTable(); });

  $("fixBtn").addEventListener("click", () => {
    const r = S.learnFromLast($("fixSelect").value);
    $("fixLast").textContent = r.msg;
    if (r.ok) $("fixLast").classList.add("okmsg"); else $("fixLast").classList.remove("okmsg");
  });
  $("pairAdd").addEventListener("click", () => {
    const a = $("pairA").value;
    const b = $("pairB").value;
    if (a === b) { S.setStatus("اختر كلمتين مختلفتين.", "error"); return; }
    S.addPair(a, b);
  });

  $("handMode").addEventListener("change", () => { st.handMode = $("handMode").checked; S.saveSettings(); renderTable(); renderCard(); });
  $("dominantSel").addEventListener("change", () => { st.dominant = $("dominantSel").value; S.saveSettings(); renderTable(); renderCard(); });
  $("swapHands").addEventListener("change", () => { st.swapHands = $("swapHands").checked; S.saveSettings(); renderTable(); renderCard(); });
  $("handPenaltyRange").addEventListener("input", () => { st.handPenalty = parseFloat($("handPenaltyRange").value); syncSettings(); S.saveSettings(); });
  $("pairMarginRange").addEventListener("input", () => { st.pairMargin = parseInt($("pairMarginRange").value, 10); syncSettings(); S.saveSettings(); });
  $("calibHands").addEventListener("click", calibrateHands);
  $("handResetBtn").addEventListener("click", () => {
    st.handMode = true;
    st.dominant = "right";
    st.swapHands = false;
    st.handPenalty = CONFIG.HAND_PENALTY;
    st.pairMargin = CONFIG.PAIR_EXTRA_MARGIN;
    S.saveSettings();
    refreshAll();
  });

  S.onChange((what) => {
    if (what === "result") renderLast();
    else if (what === "pairs") renderPairs();
    else if (what === "data") { fillSelects(); renderCard(); renderTable(); renderPairs(); }
  });
  setInterval(renderLive, 150);

  const start = () => refreshAll();
  if (window.STA_DATA_READY) start(); else window.addEventListener("sta-data", start, { once: true });
}

if (window.STA) init(); else window.addEventListener("sta-ready", init, { once: true });

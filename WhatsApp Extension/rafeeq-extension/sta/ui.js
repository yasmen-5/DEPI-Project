/* واجهة STA: التبويبات، خيارات المظهر، الترجمة فوق الكاميرا */
(function () {
  "use strict";
  var KEY = "sta_ui";
  var root = document.documentElement;
  var defaults = { theme: "auto", accent: "blue", size: "md", layout: "stacked", mirror: true, captions: true };
  var st = Object.assign({}, defaults);
  try { Object.assign(st, JSON.parse(localStorage.getItem(KEY) || "{}")); } catch (e) { /* ignore */ }

  function save() {
    try { localStorage.setItem(KEY, JSON.stringify(st)); } catch (e) { /* ignore */ }
  }

  function apply() {
    root.setAttribute("data-theme", st.theme);
    root.setAttribute("data-accent", st.accent);
    root.setAttribute("data-size", st.size);
    root.setAttribute("data-layout", st.layout);
    root.style.setProperty("--mirror", st.mirror ? "scaleX(-1)" : "none");
    document.body.classList.toggle("no-captions", !st.captions);
    document.querySelectorAll("[data-key]").forEach(function (group) {
      var k = group.getAttribute("data-key");
      group.querySelectorAll("button").forEach(function (b) {
        b.setAttribute("aria-pressed", String(b.getAttribute("data-v") === st[k]));
      });
    });
    var m = document.getElementById("uiMirror");
    var c = document.getElementById("uiCaptions");
    if (m) m.checked = !!st.mirror;
    if (c) c.checked = !!st.captions;
  }

  document.querySelectorAll("[data-key] button").forEach(function (b) {
    b.addEventListener("click", function () {
      var k = b.parentElement.getAttribute("data-key");
      st[k] = b.getAttribute("data-v");
      save();
      apply();
    });
  });

  var mirror = document.getElementById("uiMirror");
  var captions = document.getElementById("uiCaptions");
  if (mirror) mirror.addEventListener("change", function () { st.mirror = mirror.checked; save(); apply(); });
  if (captions) captions.addEventListener("change", function () { st.captions = captions.checked; save(); apply(); });

  apply();

  /* ---------- التبويبات ---------- */
  var tabs = document.querySelectorAll(".tab");
  var panes = document.querySelectorAll(".pane");
  function showTab(name) {
    tabs.forEach(function (t) { t.classList.toggle("active", t.getAttribute("data-tab") === name); });
    panes.forEach(function (p) { p.classList.toggle("active", p.getAttribute("data-pane") === name); });
    try { sessionStorage.setItem("sta_tab", name); } catch (e) { /* ignore */ }
  }
  tabs.forEach(function (t) {
    t.addEventListener("click", function () { showTab(t.getAttribute("data-tab")); });
  });
  try {
    var last = sessionStorage.getItem("sta_tab");
    if (last && document.querySelector('.pane[data-pane="' + last + '"]')) showTab(last);
  } catch (e) { /* ignore */ }

  /* ---------- ملء الشاشة ---------- */
  var wrap = document.getElementById("videoWrap");
  var fs = document.getElementById("fsBtn");
  if (fs && wrap) {
    fs.addEventListener("click", function () {
      var cur = document.fullscreenElement || document.webkitFullscreenElement;
      if (cur) {
        (document.exitFullscreen || document.webkitExitFullscreen).call(document);
      } else {
        var req = wrap.requestFullscreen || wrap.webkitRequestFullscreen;
        if (req) req.call(wrap);
      }
    });
  }

  /* ---------- الترجمة فوق الكاميرا + شارة الإشارة الحالية ---------- */
  var wordsList = document.getElementById("wordsList");
  var sentenceOut = document.getElementById("sentenceOut");
  var currentWord = document.getElementById("currentWord");
  var capBox = document.getElementById("camCaption");
  var capLine = document.getElementById("capLine");
  var badge = document.getElementById("camBadge");

  function refresh() {
    if (!capBox) return;
    var chips = Array.prototype.map.call(wordsList.querySelectorAll(".chip"), function (c) {
      return c.textContent.trim();
    });
    var sentence = sentenceOut.textContent.trim();
    var text = chips.length ? chips.join("  ") : (sentence && sentence !== "—" ? sentence : "");
    capLine.textContent = text;
    capBox.classList.toggle("hidden", !text);

    var cur = currentWord.textContent.trim();
    badge.textContent = cur;
    badge.classList.toggle("hidden", !cur || cur === "—");
  }

  var opts = { childList: true, subtree: true, characterData: true };
  if (wordsList) new MutationObserver(refresh).observe(wordsList, opts);
  if (sentenceOut) new MutationObserver(refresh).observe(sentenceOut, opts);
  if (currentWord) new MutationObserver(refresh).observe(currentWord, opts);
  refresh();
})();

/* ---------- التدريب الموجّه ---------- */
(function () {
  "use strict";
  var sel = document.getElementById("wordSelect");
  var rec = document.getElementById("recordBtn");
  var counts = document.getElementById("sampleCounts");
  var wrap = document.getElementById("wizard");
  if (!sel || !rec || !counts || !wrap) return;
  var $ = function (id) { return document.getElementById(id); };
  var wWord = $("wizWord"), wStep = $("wizStep"), wCount = $("wizCount"), wBar = $("wizBar");
  var wRec = $("wizRec"), wPrev = $("wizPrev"), wSkip = $("wizSkip"), wTarget = $("wizTarget"), wHint = $("wizHint");

  var TKEY = "sta_wiz_target";
  // عدد تسجيلاتك لكل كلمة يأتي من IndexedDB (sign.userRecs) عبر قائمة العدّادات، لا من localStorage
  var recorded = {};
  function syncRecorded() {
    recorded = {};
    Array.prototype.forEach.call(sel.options, function (o) {
      recorded[o.value] = 0;
    });
    Array.prototype.forEach.call(counts.querySelectorAll("li"), function (li) {
      var sp = li.querySelectorAll("span");
      if (sp.length < 2) return;
      var name = sp[0].textContent.trim();
      Array.prototype.forEach.call(sel.options, function (o) {
        if (o.textContent.trim() === name) recorded[o.value] = parseInt(li.dataset.recs, 10) || 0;
      });
    });
  }
  try { var t0 = localStorage.getItem(TKEY); if (t0) wTarget.value = t0; } catch (e) { /* ignore */ }
  var target = function () { return parseInt(wTarget.value, 10) || 5; };

  var last = {};        // arabic -> last seen sample count
  var awaiting = 0;     // time when the user asked for a recording
  var advanceTimer = null;

  function opts() { return Array.prototype.slice.call(sel.options); }
  function idx() { return sel.selectedIndex; }
  function done(o) { return (recorded[o.value] || 0) >= target(); }

  function go(i) {
    var list = opts();
    if (!list.length) return;
    i = (i + list.length) % list.length;
    sel.selectedIndex = i;
    sel.dispatchEvent(new Event("change", { bubbles: true }));
    render();
  }

  function nextNeeded(from) {
    var list = opts();
    for (var k = 1; k <= list.length; k++) {
      var i = (from + k) % list.length;
      if (!done(list[i])) return i;
    }
    return -1;
  }

  function render() {
    syncRecorded();
    var list = opts();
    if (!list.length) { wWord.textContent = "—"; return; }
    var o = list[idx()] || list[0];
    var total = list.length * target();
    var have = 0;
    list.forEach(function (x) { have += Math.min(recorded[x.value] || 0, target()); });
    var allDone = have >= total;
    wrap.classList.toggle("done", allDone);
    wWord.textContent = allDone ? "اكتمل التدريب ✓" : o.textContent;
    wStep.textContent = "الكلمة " + (idx() + 1) + " من " + list.length;
    wCount.textContent = "سجّلت " + Math.min(recorded[o.value] || 0, target()) + " / " + target();
    wBar.style.width = Math.round((have / total) * 100) + "%";
  }

  function onRecorded() {
    var o = opts()[idx()];
    if (!o) return;
    render();
    if (done(o)) {
      clearTimeout(advanceTimer);
      advanceTimer = setTimeout(function () {
        var n = nextNeeded(idx());
        if (n >= 0) go(n); else render();
      }, 700);
    }
  }

  // detect that a new sample really arrived for the selected word
  function readCounts() {
    var map = {};
    Array.prototype.forEach.call(counts.querySelectorAll("li"), function (li) {
      var sp = li.querySelectorAll("span");
      if (sp.length >= 2) map[sp[0].textContent.trim()] = parseInt(li.dataset.recs, 10) || 0;
    });
    return map;
  }
  function onCounts() {
    var map = readCounts();
    var o = opts()[idx()];
    if (o && awaiting && Date.now() - awaiting < 20000) {
      var name = o.textContent.trim();
      if (last[name] !== undefined && map[name] > last[name]) { awaiting = 0; onRecorded(); }
    }
    last = map;
  }
  new MutationObserver(onCounts).observe(counts, { childList: true, subtree: true, characterData: true });
  last = readCounts();

  new MutationObserver(render).observe(sel, { childList: true });
  sel.addEventListener("change", render);
  wTarget.addEventListener("change", function () {
    try { localStorage.setItem(TKEY, wTarget.value); } catch (e) { /* ignore */ }
    render();
  });

  function doRecord() {
    if (rec.disabled) { wHint.textContent = "شغّل الكاميرا أولاً (الزر تحت الفيديو)."; return; }
    wHint.textContent = "سجّل الآن: أدِّ الإشارة بعد العدّ التنازلي، ثم أنزل يديك.";
    awaiting = Date.now();
    rec.click();
  }
  wRec.addEventListener("click", doRecord);
  wPrev.addEventListener("click", function () { go(idx() - 1); });
  wSkip.addEventListener("click", function () { go(idx() + 1); });
  document.addEventListener("keydown", function (e) {
    var tag = (e.target && e.target.tagName) || "";
    if (e.code !== "Space" || /INPUT|TEXTAREA|SELECT|BUTTON/.test(tag)) return;
    var pane = document.querySelector('.pane[data-pane="train"]');
    if (!pane || !pane.classList.contains("active")) return;
    e.preventDefault();
    doRecord();
  });

  render();
})();

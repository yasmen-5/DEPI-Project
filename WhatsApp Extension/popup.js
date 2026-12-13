const status = document.getElementById("status");

(async () => {
  const tabs = await chrome.tabs.query({ url: "https://web.whatsapp.com/*" });
  if (!tabs.length) { status.textContent = "واتساب ويب غير مفتوح"; return; }
  try {
    const r = await chrome.tabs.sendMessage(tabs[0].id, { type: "wa:ping" });
    status.textContent = r && r.ok ? "متصل بواتساب" + (r.chat ? " — " + r.chat : "") : "واتساب مفتوح (حدّث الصفحة)";
    if (r && r.ok) status.className = "status on";
  } catch (e) { status.textContent = "واتساب مفتوح — حدّث الصفحة (F5)"; }
})();

document.getElementById("open").addEventListener("click", async () => {
  try {
    const win = await chrome.windows.getCurrent();
    await chrome.sidePanel.open({ windowId: win.id });
    window.close();
  } catch (e) { status.textContent = "تعذر فتح اللوحة: " + e.message; }
});
document.getElementById("win").addEventListener("click", () => {
  chrome.windows.create({ url: chrome.runtime.getURL("panel.html"), type: "popup", width: 440, height: 780 });
  window.close();
});
document.getElementById("perm").addEventListener("click", (e) => {
  e.preventDefault();
  chrome.tabs.create({ url: chrome.runtime.getURL("permissions.html") });
});

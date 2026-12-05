const result = document.getElementById("result");
document.getElementById("grant").addEventListener("click", async () => {
  result.textContent = "";
  let ok = [];
  for (const [name, c] of [["الميكروفون", { audio: true }], ["الكاميرا", { video: true }]]) {
    try {
      const s = await navigator.mediaDevices.getUserMedia(c);
      s.getTracks().forEach((t) => t.stop());
      ok.push(name + " ✓");
    } catch (e) {
      ok.push(name + " ✗ (" + (e && e.name) + ")");
    }
  }
  result.textContent = ok.join("   ");
});

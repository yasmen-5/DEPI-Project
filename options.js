const apiKeyInput = document.getElementById('apiKey');
const modelInput = document.getElementById('model');
const savedLabel = document.getElementById('saved');

chrome.storage.local.get(['geminiApiKey', 'geminiModel']).then((stored) => {
  apiKeyInput.value = stored.geminiApiKey || '';
  modelInput.value = stored.geminiModel || '';
});

document.getElementById('btnSave').addEventListener('click', async () => {
  await chrome.storage.local.set({
    geminiApiKey: apiKeyInput.value.trim(),
    geminiModel: modelInput.value.trim()
  });
  savedLabel.textContent = 'تم الحفظ ✔';
  setTimeout(() => {
    savedLabel.textContent = '';
  }, 2000);
});
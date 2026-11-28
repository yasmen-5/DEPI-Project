/**
 * ====== CONTRACT (لا تغيّر أسماء الدوال أو أشكال المدخلات/المخرجات) ======
 *
 * startListening(options?) -> Promise<string>
 *   options.lang      : كود اللغة، الافتراضي 'ar-SA'
 *   options.onInterim : (partialText: string) => void  (اختياري)
 *   - يبدأ الاستماع، ويرجّع Promise بالنص النهائي لما يخلص الكلام أو لما يتم استدعاء stopListening().
 *   - لو الصلاحية مرفوضة: ارمِ Error وعليه code = 'not-allowed'.
 *   - لو مفيش كلام: رجّع نص فاضي ''.
 *
 * stopListening() -> void
 *   - يوقف الاستماع. يجب أن يتم حل (resolve) الـ Promise المعلّق لـ startListening.
 *   - آمن للاستدعاء حتى لو مفيش جلسة شغالة.
 *
 * هذا الملف Stub: يرجّع جملة وهمية بعد ثواني. استبدله بملف عضو 1 الحقيقي (Web Speech API).
 */

const MOCK_PHRASES = ['مرحبا كيف حالك', 'شكرا', 'نعم', 'لا شكرا', 'مرحبا'];

let session = null;

export function startListening(options = {}) {
  const { onInterim = () => {}, mockDelay = 2200 } = options;

  if (session) stopListening();

  return new Promise((resolve) => {
    const phrase = MOCK_PHRASES[Math.floor(Math.random() * MOCK_PHRASES.length)];
    const words = phrase.split(' ');
    const timers = [];
    const shown = [];

    words.forEach((word, index) => {
      timers.push(
        setTimeout(() => {
          shown.push(word);
          onInterim(shown.join(' '));
        }, 500 * (index + 1))
      );
    });

    const finish = () => {
      timers.forEach(clearTimeout);
      session = null;
      resolve(phrase);
    };

    timers.push(setTimeout(finish, Math.max(mockDelay, 500 * words.length + 300)));
    session = { finish };
  });
}

export function stopListening() {
  if (session) session.finish();
}
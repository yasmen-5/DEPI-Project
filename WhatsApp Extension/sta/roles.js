/* roles.js — أدوار اليدين لكل كلمة (يمنى / يسرى / اليدان / أي يد) + الكلمات الأساسية الـ 20

   تعريف اليدين: الخانة 0 في الميزات = اليد الأقرب لليسار في الصورة الخام = يد المُشير اليمنى (كاميرا أمامية عادية).
   الخانة 1 = يده اليسرى. إذا كانت كاميراك معكوسة فعّل «اعكس تعريف اليدين» من الإعدادات.

   اليد المتوقعة لكل كلمة تُحسب بهذا الترتيب:
   1) اختيارك الصريح للكلمة (sign.hand) ← 2) جدول الإشارات بيدين (يحب، يساعد) ← 3) عيناتها نفسها إن كانت بيدين غالباً
   ← 4) دور الكلمة: «مرجع» (ضمائر/روابط/عائلة) = اليد غير المهيمنة، «فعل/شعور/طلب» = اليد المهيمنة ← 5) أي يد. */

const FRAME = 132;
const O_PRES = 126;

export const norm = (s) =>
  String(s)
    .toLowerCase()
    .replace(/[\u064B-\u065F\u0670\u0640]/g, "")
    .replace(/[أإآٱ]/g, "ا")
    .replace(/ى/g, "ي")
    .replace(/ة/g, "ه")
    .replace(/[\s_\-.]+/g, " ")
    .trim();

/* الكلمات الأساسية (14 لها فيديو + 6 تسجّلها بنفسك) */
export const CORE_WORDS = [
  ["ana", "أنا"], ["anta", "أنت"], ["la", "لا"], ["kayfa", "كيف"], ["madha", "ماذا"], ["ayna", "أين"], ["mata", "متى"],
  ["yusaid", "يساعد"], ["yuhibb", "يحب"], ["yakul", "يأكل"], ["yashrab", "يشرب"], ["hatif", "هاتف"], ["yatasil", "يتصل"], ["bayt", "بيت"],
  ["naam", "نعم"], ["shukran", "شكرا"], ["salam", "سلام"], ["minfadlak", "من فضلك"], ["urid", "أريد"], ["maa", "ماء"]
].map(([id, arabic]) => ({ id, arabic }));

/* مرجع: ضمائر، روابط، عائلة */
const REF = new Set(
  ["أنا", "أنت", "هو", "هي", "نحن", "هم", "هن", "أنتم", "أنتما", "و", "أو", "ثم", "لكن", "أم", "أب", "أخ", "أخت", "ابن", "بنت", "جد", "جدة", "عم", "عمة", "خال", "خالة", "صديق", "صديقة", "زوج", "زوجة"].map(norm)
);
/* فعل / شعور / طلب */
const ACT = new Set(
  ["يساعد", "يحب", "يأكل", "يشرب", "يتصل", "ينام", "يشتري", "يفتح", "يستحم", "يذهب", "يريد", "أريد", "شكرا", "من فضلك", "سعيد", "حزين", "مريض", "غاضب", "خائف", "متعب", "جائع", "عطشان", "يغلق", "يقرأ", "يكتب"].map(norm)
);
/* إشارات بيدين افتراضياً */
const BOTH = new Set(["يحب", "يساعد"].map(norm));

export const HAND_LABEL = { right: "اليد اليمنى", left: "اليد اليسرى", both: "اليدان معاً", any: "أي يد", auto: "تلقائي" };
export const HAND_SHORT = { right: "يمنى", left: "يسرى", both: "يدان", any: "" };
export const ROLE_LABEL = { ref: "مرجع (ضمير/رابط/عائلة)", act: "فعل/شعور/طلب", any: "عام", auto: "حسب الجدول" };

/* نسبة الإطارات التي ظهرت فيها كل يد واليدان معاً في متجه عينة */
export function handStats(vec) {
  const n = Math.floor(vec.length / FRAME) || 1;
  let c0 = 0;
  let c1 = 0;
  let both = 0;
  for (let i = 0; i < n; i++) {
    const a = vec[i * FRAME + O_PRES] > 0.5;
    const b = vec[i * FRAME + O_PRES + 1] > 0.5;
    if (a) c0++;
    if (b) c1++;
    if (a && b) both++;
  }
  return { slotFrac: [c0 / n, c1 / n], bothFrac: both / n, anyFrac: (c0 + c1 - both) / n };
}

const bothCache = new WeakMap();
function samplesBothFrac(sign) {
  const n = sign.samples ? sign.samples.length : 0;
  if (!n) return null;
  const c = bothCache.get(sign);
  if (c && c.n === n) return c.frac;
  const pick = Math.min(6, n);
  let sum = 0;
  for (let k = 0; k < pick; k++) sum += handStats(sign.samples[Math.floor((k * n) / pick)]).bothFrac;
  const frac = sum / pick;
  bothCache.set(sign, { n, frac });
  return frac;
}

export function roleOf(sign) {
  if (sign.role && sign.role !== "auto") return sign.role;
  const k = norm(sign.arabic || "");
  if (REF.has(k)) return "ref";
  if (ACT.has(k)) return "act";
  return "any";
}

export function expectedHand(sign, settings) {
  const st = settings || {};
  const role = roleOf(sign);
  if (sign.hand && sign.hand !== "auto") {
    return { hand: sign.hand, role, source: "user", why: "اخترتَها بنفسك" };
  }
  if (BOTH.has(norm(sign.arabic || ""))) {
    return { hand: "both", role, source: "table", why: "إشارة بيدين حسب الجدول" };
  }
  const bf = samplesBothFrac(sign);
  const thr = typeof CONFIG !== "undefined" && CONFIG.BOTH_FRAC_THRESHOLD ? CONFIG.BOTH_FRAC_THRESHOLD : 0.55;
  if (bf !== null && bf >= thr) {
    return { hand: "both", role, source: "samples", why: "عيناتها تظهر فيها اليدان معاً" };
  }
  if (role === "ref" || role === "act") {
    const dom = st.dominant === "left" ? "left" : "right";
    const other = dom === "right" ? "left" : "right";
    return role === "act"
      ? { hand: dom, role, source: "role", why: "فعل/شعور/طلب ← اليد المهيمنة" }
      : { hand: other, role, source: "role", why: "ضمير/رابط/عائلة ← اليد غير المهيمنة" };
  }
  return { hand: "any", role, source: "none", why: "كلمة عامة بلا قيد" };
}

/* خانة الميزات (0 أو 1) التي تقابل «يمنى/يسرى» */
export function slotOf(hand, settings) {
  const base = hand === "right" ? 0 : 1;
  return settings && settings.swapHands ? 1 - base : base;
}

/* 0 = اليد المستعملة تطابق المتوقع، 1 = تعاكسه تماماً.
   إشارة بيد واحدة: ظهور اليد الأخرى معها لا يُعدّ خطأً (قد تكون ساكنة)؛ الخطأ فقط إطارات ظهرت فيها اليد الخطأ وحدها.
   إشارة بيدين: الخطأ هو الإطارات التي ظهرت فيها يد واحدة فقط. */
export function handMismatch(exp, q, settings) {
  if (!exp || exp.hand === "any") return 0;
  const any = q.anyFrac;
  if (!(any > 0)) return 0;
  if (exp.hand === "both") return Math.min(1, Math.max(0, 1 - q.bothFrac / any));
  const want = slotOf(exp.hand, settings);
  const wrongOnly = q.slotFrac[1 - want] - q.bothFrac;
  return Math.min(1, Math.max(0, wrongOnly / any));
}

/* مفتاح زوج الكلمات المختلطة (بلا ترتيب) */
export const pairKey = (a, b) => (a < b ? a + "|" + b : b + "|" + a);

/* تحيّز اليدين: عندما تتحرك اليدان معاً (q.bothActive) تُفضَّل الكلمات ذات اليدين ويُخفَّف ترجيح كلمات اليد الواحدة.
   تحيّز ناعم (يُضاف إلى المسافة) وليس منعاً، ويتناسب مع «قوة عقوبة اليد» (0 = إيقاف). سالب = أفضلية. */
export function roleBias(exp, q, penW) {
  if (!exp || exp.hand === "any" || !q || !q.bothActive) return 0;
  const base = typeof CONFIG !== "undefined" && CONFIG.HAND_PENALTY > 0 ? CONFIG.HAND_PENALTY : 0.2;
  const k = Math.max(0, penW) / base;
  const bonus = typeof CONFIG !== "undefined" && isFinite(CONFIG.BOTH_BONUS) ? CONFIG.BOTH_BONUS : 0.08;
  const against = typeof CONFIG !== "undefined" && isFinite(CONFIG.BOTH_AGAINST) ? CONFIG.BOTH_AGAINST : 0.06;
  return k * (exp.hand === "both" ? -bonus : against);
}

import json
import re
import shutil
import sys
import time
import traceback
import urllib.error
import urllib.request
from pathlib import Path

try:
    sys.stdout.reconfigure(encoding="utf-8", line_buffering=True)
except Exception:
    pass

ROOT = Path(__file__).resolve().parent
SIGNS_DIR = ROOT / "signs"
DICT_PATH = ROOT / "dictionary.json"
BACKUP_PATH = ROOT / "dictionary.backup.json"
CACHE_PATH = ROOT / "translations_cache.json"
REPORT_PATH = ROOT / "dictionary_report.txt"
CONFIG_PATH = ROOT / "config.js"

MEDIA_EXT = {".mp4", ".webm", ".gif", ".png", ".jpg", ".jpeg", ".webp"}
BATCH_SIZE = 40
PAUSE_SECONDS = 4
MAX_PASSES = 3
MAX_RETRIES = 6

SYSTEM_PROMPT = (
    "You are helping build an Arabic Sign Language dictionary.\n"
    "Each input is the English file name (kebab-case) of a sign video taken from the Arabic sign language dictionary.\n"
    "For every input return one object with these fields:\n"
    "- id: exactly the same string as the input.\n"
    "- word: the Arabic word or short phrase (Modern Standard Arabic) that this sign means. "
    "Nouns in singular without the definite article 'ال' (except names that normally keep it, such as countries, seas, cities). "
    "Verbs in present tense, third person masculine singular (example: يأكل, يساعد). "
    "Ignore a trailing number in the name (for example 'bank-2' means 'bank') but keep it in id.\n"
    "- aliases: between 0 and 4 useful alternatives: close synonyms, plural form, or common Egyptian colloquial forms. "
    "Do not list spelling variants that only differ by hamza or taa marbuta. Never put the same word in aliases.\n"
    "- confident: false if the English name is ambiguous or has several unrelated Arabic meanings, "
    "or if you are not sure of the Arabic translation; otherwise true.\n"
    "Return only the JSON array, with one object per input, in the same order."
)

RESPONSE_SCHEMA = {
    "type": "ARRAY",
    "items": {
        "type": "OBJECT",
        "properties": {
            "id": {"type": "STRING"},
            "word": {"type": "STRING"},
            "aliases": {"type": "ARRAY", "items": {"type": "STRING"}},
            "confident": {"type": "BOOLEAN"},
        },
        "required": ["id", "word", "aliases", "confident"],
    },
}


def normalize(text):
    text = re.sub(r"[\u064B-\u065F\u0670\u06D6-\u06ED\u0640]", "", str(text))
    text = re.sub(r"[أإآٱ]", "ا", text)
    text = text.replace("ى", "ي").replace("ة", "ه")
    text = re.sub(r"\s+", " ", text).strip().lower()
    return text


def die(message):
    print("\n[خطأ] " + message)
    sys.exit(1)


def load_json(path, default, fatal_on_error):
    if not path.exists():
        return default
    try:
        with open(path, "r", encoding="utf-8") as handle:
            return json.load(handle)
    except json.JSONDecodeError as err:
        if fatal_on_error:
            die("الملف %s فيه خطأ صياغة JSON: %s" % (path.name, err))
        print("تحذير: الملف %s تالف، هبدأ من جديد." % path.name)
        return default


def save_json(path, data):
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(data, handle, ensure_ascii=False, indent=2)


def read_config():
    if not CONFIG_PATH.exists():
        die("مش لاقي config.js جنب السكربت.")
    text = CONFIG_PATH.read_text(encoding="utf-8")

    def pick(name):
        match = re.search(name + r"\s*:\s*[\"']([^\"']+)[\"']", text)
        return match.group(1).strip() if match else ""

    key = pick("GEMINI_API_KEY")
    model = pick("GEMINI_MODEL")
    endpoint = pick("GEMINI_ENDPOINT")
    if not key or "PUT_YOUR" in key:
        die("مفتاح Gemini مش متحط في config.js.")
    if not model:
        die("GEMINI_MODEL مش موجود في config.js.")
    if not endpoint:
        endpoint = "https://generativelanguage.googleapis.com/v1beta/models/"
    print("المفتاح المقروء: %s...%s (طوله %d) | الموديل: %s" % (key[:4], key[-4:], len(key), model))
    return {"key": key, "model": model, "endpoint": endpoint}


def scan_media():
    if not SIGNS_DIR.is_dir():
        die("مجلد signs مش موجود جنب السكربت.")
    found = {}
    for path in sorted(SIGNS_DIR.iterdir()):
        if path.is_file() and path.suffix.lower() in MEDIA_EXT:
            stem = path.stem
            if stem in found:
                print("تحذير: ملفين بنفس الاسم %s، هستخدم %s فقط." % (stem, found[stem]))
                continue
            found[stem] = path.name
    return found


def load_base():
    if DICT_PATH.exists() and not BACKUP_PATH.exists():
        shutil.copyfile(DICT_PATH, BACKUP_PATH)
        print("اتعمل نسخة احتياطية: dictionary.backup.json")
    source = BACKUP_PATH if BACKUP_PATH.exists() else DICT_PATH
    data = load_json(source, {"signs": []}, True)
    signs = data.get("signs", []) if isinstance(data, dict) else []
    return [sign for sign in signs if isinstance(sign, dict)]


def parse_response(payload):
    candidates = payload.get("candidates") or []
    if not candidates:
        raise ValueError("رد فاضي من Gemini")
    parts = (candidates[0].get("content") or {}).get("parts") or []
    raw = "".join(part.get("text", "") for part in parts).strip()
    raw = raw.replace("```json", "").replace("```", "").strip()
    parsed = json.loads(raw)
    if not isinstance(parsed, list):
        raise ValueError("الرد مش مصفوفة")
    return parsed


def call_gemini(cfg, ids):
    url = cfg["endpoint"] + cfg["model"] + ":generateContent"
    body = {
        "systemInstruction": {"parts": [{"text": SYSTEM_PROMPT}]},
        "contents": [{"role": "user", "parts": [{"text": "Inputs:\n" + "\n".join(ids)}]}],
        "generationConfig": {
            "temperature": 0,
            "responseMimeType": "application/json",
            "responseSchema": RESPONSE_SCHEMA,
        },
    }
    data = json.dumps(body).encode("utf-8")

    for attempt in range(1, MAX_RETRIES + 1):
        request = urllib.request.Request(
            url,
            data=data,
            method="POST",
            headers={"Content-Type": "application/json", "x-goog-api-key": cfg["key"]},
        )
        try:
            with urllib.request.urlopen(request, timeout=120) as response:
                payload = json.loads(response.read().decode("utf-8"))
            return parse_response(payload)
        except urllib.error.HTTPError as err:
            detail = err.read().decode("utf-8", errors="replace")[:300]
            if err.code in (429, 500, 502, 503, 504):
                wait = 65 if err.code == 429 else 15 * attempt
                print("   خطأ %d من Gemini، هستنى %d ثانية وأحاول تاني (محاولة %d/%d)" % (err.code, wait, attempt, MAX_RETRIES))
                time.sleep(wait)
                continue
            if err.code == 404:
                die("اسم الموديل غلط أو مش متاح (404). راجع GEMINI_MODEL في config.js.")
            if err.code in (401, 403):
                die("المفتاح مش مسموح له (%d). راجع GEMINI_API_KEY. التفاصيل: %s" % (err.code, detail))
            die("Gemini رفض الطلب (%d): %s" % (err.code, detail))
        except (urllib.error.URLError, TimeoutError, ConnectionError) as err:
            print("   مشكلة اتصال: %s — هحاول تاني (محاولة %d/%d)" % (err, attempt, MAX_RETRIES))
            time.sleep(10 * attempt)
        except ValueError as err:
            print("   رد غير صالح: %s — هحاول تاني (محاولة %d/%d)" % (err, attempt, MAX_RETRIES))
            time.sleep(5)
    return []


def clean_aliases(word, aliases):
    seen = {normalize(word)}
    result = []
    for alias in aliases or []:
        if not isinstance(alias, str):
            continue
        alias = alias.strip()
        key = normalize(alias)
        if alias and key and key not in seen:
            seen.add(key)
            result.append(alias)
    return result


def build_outputs(media, base_signs, todo, cache):
    new_signs = []
    failed = []
    for stem in sorted(todo):
        info = cache.get(stem)
        if not info:
            failed.append(stem)
            continue
        entry = {
            "id": stem,
            "word": info["word"],
            "aliases": info["aliases"],
            "file": "signs/" + media[stem],
            "en": stem,
        }
        if not info.get("confident", True):
            entry["review"] = True
        new_signs.append(entry)

    all_signs = list(base_signs) + new_signs

    missing_files = [
        sign.get("file", "")
        for sign in all_signs
        if sign.get("file") and not (ROOT / sign["file"]).exists()
    ]

    by_word = {}
    for sign in all_signs:
        by_word.setdefault(normalize(sign.get("word", "")), []).append(sign)
    duplicates = [group for key, group in by_word.items() if key and len(group) > 1]

    review = [sign for sign in new_signs if sign.get("review")]

    save_json(DICT_PATH, {
        "version": "2.0",
        "description": "قاموس لغة الإشارة العربية - %d إشارة" % len(all_signs),
        "signs": all_signs,
    })

    lines = []
    lines.append("إجمالي الإشارات في القاموس: %d" % len(all_signs))
    lines.append("إشارات جديدة اتضافت: %d" % len(new_signs))
    lines.append("")
    lines.append("=== ملفات لسه متترجمتش (شغّل السكربت تاني) : %d ===" % len(failed))
    lines.extend(failed)
    lines.append("")
    lines.append("=== ترجمة مشكوك فيها (راجعها) : %d ===" % len(review))
    for sign in review:
        lines.append("%s  ->  %s" % (sign["id"], sign["word"]))
    lines.append("")
    lines.append("=== كلمات مكررة لأكتر من ملف (الأول بس هو اللي هيظهر) : %d ===" % len(duplicates))
    for group in duplicates:
        lines.append(" | ".join("%s (%s)" % (s.get("word", ""), s.get("id", "")) for s in group))
    lines.append("")
    lines.append("=== ملفات مذكورة في القاموس وغير موجودة فعلياً : %d ===" % len(missing_files))
    lines.extend(missing_files)
    REPORT_PATH.write_text("\n".join(lines), encoding="utf-8")

    return {
        "total": len(all_signs),
        "new": len(new_signs),
        "failed": len(failed),
        "review": len(review),
        "duplicates": len(duplicates),
    }


def translate_missing(cfg, media, base_signs, todo, cache):
    for pass_number in range(1, MAX_PASSES + 1):
        pending = [item for item in todo if item not in cache]
        if not pending:
            return
        total_batches = (len(pending) + BATCH_SIZE - 1) // BATCH_SIZE
        print("\nالمرور %d: فاضل %d ملف (%d دفعة)" % (pass_number, len(pending), total_batches))
        for number, start in enumerate(range(0, len(pending), BATCH_SIZE), 1):
            batch = pending[start:start + BATCH_SIZE]
            results = call_gemini(cfg, batch)
            allowed = set(batch)
            added = 0
            for entry in results:
                if not isinstance(entry, dict):
                    continue
                entry_id = entry.get("id")
                word = entry.get("word")
                if entry_id in allowed and isinstance(word, str) and word.strip():
                    cache[entry_id] = {
                        "word": word.strip(),
                        "aliases": clean_aliases(word, entry.get("aliases")),
                        "confident": bool(entry.get("confident", True)),
                    }
                    added += 1
            save_json(CACHE_PATH, cache)
            stats = build_outputs(media, base_signs, todo, cache)
            translated = len([item for item in todo if item in cache])
            print("  دفعة %d/%d: ترجمت %d من %d | إجمالي المترجم %d من %d | القاموس فيه %d إشارة" % (
                number, total_batches, added, len(batch), translated, len(todo), stats["total"]))
            time.sleep(PAUSE_SECONDS)


def main():
    cfg = read_config()
    media = scan_media()
    if not media:
        die("مفيش ملفات فيديو أو صور جوه مجلد signs.")
    print("لقيت %d ملف في مجلد signs." % len(media))

    base_signs = load_base()
    base_ids = {sign.get("id") for sign in base_signs}
    cache = load_json(CACHE_PATH, {}, False)

    todo = [stem for stem in media if stem not in base_ids]
    already = len([stem for stem in todo if stem in cache])
    print("إشارات أساسية (من النسخة الاحتياطية): %d" % len(base_signs))
    print("ملفات محتاجة ترجمة: %d (منها %d مترجمة قبل كده)" % (len(todo), already))

    stats = build_outputs(media, base_signs, todo, cache)
    translate_missing(cfg, media, base_signs, todo, cache)
    stats = build_outputs(media, base_signs, todo, cache)

    print("\n==================================================")
    print("تم. القاموس فيه %d إشارة." % stats["total"])
    print("لسه متترجمتش: %d | مشكوك فيها: %d | مكررة: %d" % (stats["failed"], stats["review"], stats["duplicates"]))
    print("التقرير: dictionary_report.txt")
    if stats["failed"]:
        print("فيه ملفات لسه متترجمتش. شغّل السكربت تاني وهيكمل من حيث وقف.")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\nاتوقّف يدوياً. اللي اترجم اتحفظ، شغّل السكربت تاني يكمل.")
    except Exception:
        print("\n[خطأ غير متوقع] ابعتلي الرسالة اللي تحت دي:")
        traceback.print_exc()
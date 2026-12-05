#!/usr/bin/env bash
# تحميل ملفات MediaPipe (مرة واحدة)
set -e
cd "$(dirname "$0")"
mkdir -p vendor/mediapipe
while read -r url; do
  [ -z "$url" ] && continue
  name="$(basename "$url")"
  if [ -s "vendor/mediapipe/$name" ]; then echo "موجود: $name"; continue; fi
  echo "تحميل: $name ..."
  curl -fL --retry 3 -o "vendor/mediapipe/$name" "$url"
done < tools/files.txt
echo "تم. أعد تحميل الإضافة من chrome://extensions"

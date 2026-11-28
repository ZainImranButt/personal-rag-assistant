#!/usr/bin/env bash
# Nightly backup (run by rag-backup.timer). Copies the knowledge base, mirrors the original documents,
# keeps the newest 14 nightly copies and the newest 20 "before a change" copies made by the app, and trims the log.
set -euo pipefail
APP="${1:-$HOME/rag-assistant/app}"
B="$APP/backups"; mkdir -p "$B" "$APP/logs"
ts="$(date +%Y%m%d_%H%M%S)"
[ -d "$APP/kb_chroma" ] && cp -a "$APP/kb_chroma" "$B/nightly_kb_chroma_$ts"
mkdir -p "$B/documents_mirror"
rsync -a "$APP/documents/" "$B/documents_mirror/"          # adds and updates; never deletes a document copy
ls -1dt "$B"/nightly_kb_chroma_* 2>/dev/null | tail -n +15 | xargs -r rm -rf
ls -1dt "$B"/kb_chroma_2* 2>/dev/null | tail -n +21 | xargs -r rm -rf
log="$APP/logs/app.log"
if [ -f "$log" ] && [ "$(stat -c %s "$log")" -gt 20000000 ]; then tail -c 5000000 "$log" > "$log.tmp" && mv "$log.tmp" "$log"; fi
echo "$(date '+%F %T') backup done: nightly_kb_chroma_$ts" >> "$APP/logs/backup.log"

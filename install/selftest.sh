#!/usr/bin/env bash
# Document Assistant - self-test. Run by install.sh, and any time later:  ~/rag-assistant/selftest.sh
# Checks the graphics card, the model server, the app, runs the program's own tests, then builds a temporary
# knowledge base from the sample documents and asks it the 52 test questions. The school's own knowledge base
# is not touched. Writes ~/rag-assistant/selftest_report.txt.
set -uo pipefail

TARGET="${RAG_HOME:-$HOME/rag-assistant}"
APP="$TARGET/app"
PY="$TARGET/miniforge3/envs/rag-assistant/bin/python"
PYC="$TARGET/miniforge3/envs/doc-convert/bin/python"
REPORT="$TARGET/selftest_report.txt"
PORT=7860
MIN_DRIVER=580
MIN_PASS=48                    # of the 52 sample questions (52/52 on the development PC)
MODEL=qwen3.5:9b               # the answering model (school_app.OLLAMA_MODEL)
fails=0
lines=()

note() { lines+=("$1"); printf '%s\n' "$1"; }
pass() { note "PASS  $1"; }
fail() { note "FAIL  $1"; fails=$((fails + 1)); }
py()   { env -u PYTHONPATH HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 GRADIO_ANALYTICS_ENABLED=False "$@"; }

note "Document Assistant self-test - $(date '+%F %T') - release $(cat "$APP/VERSION" 2>/dev/null || echo unknown)"
note ""

# 1. graphics card
if drv=$(nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader 2>/dev/null | head -1) && [ -n "$drv" ]; then
    major=$(echo "$drv" | awk -F', ' '{print $2}' | cut -d. -f1)
    [ "$major" -ge "$MIN_DRIVER" ] && pass "graphics card: $drv" || fail "graphics driver too old ($drv); need $MIN_DRIVER+"
else
    fail "nvidia-smi does not work (graphics driver missing or blocked by Secure Boot)"
fi

# 2. model server
if curl -fsS -o /dev/null http://127.0.0.1:11434/api/version; then
    pass "Ollama is running ($(ollama --version 2>&1 | tail -1))"
    systemctl show ollama --property=Environment | grep -q LLAMA_ARG_CACHE_RAM= \
        && pass "Ollama prompt-cache memory limit is set" || fail "Ollama prompt-cache limit missing (re-run install.sh)"
    ollama list | grep -q "^$MODEL" && pass "model $MODEL is installed" || fail "model $MODEL is missing"
else
    fail "Ollama is not running (sudo systemctl restart ollama)"
fi

# 3. the app
systemctl --user is-active --quiet rag-assistant.service && pass "the assistant service is running" \
    || fail "the assistant service is not running (journalctl --user -u rag-assistant -n 50)"
curl -fsS -o /dev/null "http://127.0.0.1:$PORT/" && pass "the web page answers at http://127.0.0.1:$PORT" \
    || fail "the web page does not answer"
systemctl --user is-enabled --quiet rag-assistant.service && loginctl show-user "$(id -un)" -p Linger 2>/dev/null | grep -q yes \
    && pass "starts automatically when the computer starts" || fail "automatic start is not set up"
systemctl --user is-active --quiet rag-backup.timer && pass "nightly backup is scheduled" || fail "nightly backup timer is not active"

# 4. the program's own tests (no internet allowed)
cd "$APP" || exit 1
for t in test_school_search.py test_evaluate.py test_app_extras.py test_multi_value.py test_number_check.py test_admin_docs.py test_publish_docs.py; do
    [ -f "$t" ] || continue
    out=$(py "$PY" "$t" 2>&1 | grep -E '[0-9]+ passed' | tail -1)
    if echo "$out" | grep -q ' 0 failed'; then pass "$t: $out"; else fail "$t: ${out:-did not finish}"; fi
done

# 5. end to end: sample documents -> temporary knowledge base -> 52 questions
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
mkdir -p "$tmp/school" "$tmp/company"
cp "$TARGET/samples/Staff_Handbook.docx" "$TARGET/samples/Annual_Budget_2026.pdf" "$tmp/school/"
cp "$TARGET/samples/HIP-STD-101_RevC.pdf" "$TARGET/samples/HIP-STD-205_RevA.docx" "$TARGET/samples/HIP-DS-310_CableGland.pdf" "$tmp/company/"
# free the graphics card first, as the app does before reading a document: the answering model is loaded
# (the app warms it up) and the document reader needs graphics memory too. The questions below reload it.
curl -fsS -o /dev/null http://127.0.0.1:11434/api/generate -d "{\"model\": \"$MODEL\", \"keep_alive\": 0}" 2>/dev/null || true
t0=$(date +%s)
( cd "$tmp" \
  && py "$PYC" "$APP/convert_docs.py" school/* --group school \
  && py "$PYC" "$APP/convert_docs.py" company/* --group company \
  && py "$PYC" "$APP/convert_docs.py" "$TARGET/samples/HIP-STD-101_RevB_SUPERSEDED.pdf" --group company --superseded \
  && py "$PY" "$APP/publish_docs.py" --kb-dir "$tmp/kb_selftest" --staging "$tmp/staging" ) > "$tmp/build.log" 2>&1
if [ $? -eq 0 ]; then
    pass "read and added the 6 sample documents in $(( $(date +%s) - t0 )) s (temporary knowledge base)"
    py "$PY" "$APP/evaluate.py" --gold "$TARGET/samples_gold.json" --kb-dir "$tmp/kb_selftest" --out "$tmp/result.json" > "$tmp/eval.log" 2>&1
    summary=$(py "$PY" - "$tmp/result.json" <<'EOF'
import json, sys
r = json.load(open(sys.argv[1]))["results"]
s = sorted(x["seconds"] for x in r)
print(sum(x["passed"] for x in r), len(r), s[len(s) // 2], s[-1], sum(bool(x.get("error")) for x in r))
EOF
)
    read -r got total median slowest errors <<< "${summary:-0 0 0 0 0}"
    if [ "${got:-0}" -ge "$MIN_PASS" ] && [ "${errors:-1}" -eq 0 ]; then
        pass "sample questions: $got/$total correct (median ${median}s per answer, slowest ${slowest}s)"
    else
        fail "sample questions: ${got:-0}/${total:-52} correct, $errors model errors (need $MIN_PASS+; details: $tmp/eval.log)"
        cp "$tmp/eval.log" "$TARGET/selftest_eval.log" 2>/dev/null
    fi
else
    fail "could not read the sample documents (log saved to $TARGET/selftest_build.log)"
    cp "$tmp/build.log" "$TARGET/selftest_build.log" 2>/dev/null
fi

# 6. resources after the run
note ""
note "Memory: $(free -h | awk '/^Mem:/{print $3" used of "$2}')   Graphics memory: $(nvidia-smi --query-gpu=memory.used,memory.total --format=csv,noheader 2>/dev/null | head -1)"
note "Disk free: $(df -h --output=avail "$TARGET" | tail -1 | tr -d ' ')"
note ""
if [ "$fails" -eq 0 ]; then note "RESULT: ALL CHECKS PASSED"; else note "RESULT: $fails CHECK(S) FAILED"; fi
printf '%s\n' "${lines[@]}" > "$REPORT"
[ "$fails" -eq 0 ]

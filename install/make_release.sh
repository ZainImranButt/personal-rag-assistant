#!/usr/bin/env bash
# Build the release file for the school PC. Run on the development PC (WSL), from the project folder:
#     bash install/make_release.sh
# Result: dist/rag-assistant-<date>-<commit>.tar.gz  (copy it to the school PC, e.g. on a USB stick).
#
# Only the files listed below go in: program files, tests, the install scripts and six SAMPLE documents
# (used only by the self-test, never added to the school's knowledge base). No documents/, kb_chroma/,
# staging/, backups/, eval_results/, chat exports or anything else from this folder.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."

APP_FILES="school_app.py school_search.py calc_route.py number_check.py multi_value.py table_tools.py
           admin_docs.py convert_docs.py publish_docs.py evaluate.py wordlist_en.txt"
TEST_FILES="test_school_search.py test_evaluate.py test_app_extras.py test_multi_value.py test_number_check.py
            test_admin_docs.py test_publish_docs.py"
INSTALL_FILES="install.sh selftest.sh uninstall.sh backup.sh rag-assistant.service rag-backup.service rag-backup.timer
               requirements-app.txt requirements-convert.txt shortcuts/open-assistant.desktop
               shortcuts/restart-assistant.desktop shortcuts/stop-assistant.desktop"
SAMPLES="documents/school/Staff_Handbook.docx documents/school/Annual_Budget_2026.pdf
         documents/school/Annual_Budget_2026_scan_mild.pdf documents/company/HIP-STD-101_RevC.pdf
         documents/company/HIP-STD-101_RevB_SUPERSEDED.pdf documents/company/HIP-STD-205_RevA.docx
         documents/company/HIP-DS-310_CableGland.pdf"

commit="$(git rev-parse --short HEAD 2>/dev/null || echo nogit)"
version="$(date +%Y%m%d)-$commit"
name="rag-assistant-$version"
work="$(mktemp -d)"                      # built outside the project folder; only the finished .tar.gz goes to dist/
out="$work/$name"
mkdir -p "$out/app" "$out/install/shortcuts" "$out/samples" dist

for f in $APP_FILES $TEST_FILES; do cp "$f" "$out/app/"; done
for f in $INSTALL_FILES; do cp "install/$f" "$out/install/$f"; done
for f in $SAMPLES; do cp "$f" "$out/samples/"; done
cp gold_questions.json "$out/samples_gold.json"
chmod +x "$out/install/"*.sh
echo "$version (built $(date '+%F %T') from $(git describe --always --dirty 2>/dev/null || echo 'no git'))" > "$out/VERSION"

# the program must at least parse, and nothing private may be in the release
for f in "$out"/app/*.py; do python3 -c "import ast, sys; ast.parse(open(sys.argv[1]).read(), sys.argv[1])" "$f"; done
if find "$out" -type f | grep -iE "personal|chat_export|conversations|kb_chroma|eval_results|report[0-9]*\.pdf|FPR_" ; then
    echo "STOP: a private file ended up in the release (listed above)"; exit 1
fi

(cd "$out" && find . -type f ! -name SHA256SUMS -print0 | sort -z | xargs -0 sha256sum > SHA256SUMS)
tar -C "$work" -czf "dist/$name.tar.gz" "$name"
rm -rf "$work"
echo
echo "Release ready: dist/$name.tar.gz ($(du -h "dist/$name.tar.gz" | cut -f1))"
echo "On the school PC:  tar -xzf $name.tar.gz && cd $name && bash install/install.sh"

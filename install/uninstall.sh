#!/usr/bin/env bash
# Document Assistant - uninstall.   ~/rag-assistant/uninstall.sh            (keeps Ollama and the model)
#                                    ~/rag-assistant/uninstall.sh --ollama   (also removes Ollama and the model)
# The documents, the knowledge base and the backups are NOT deleted: they are moved to ~/rag-assistant-data-<date>.
set -euo pipefail
TARGET="${RAG_HOME:-$HOME/rag-assistant}"
APP="$TARGET/app"

echo "This removes the Document Assistant program from this computer."
echo "Your documents, knowledge base and backups are kept (moved to $HOME/rag-assistant-data-<date>)."
[ "${1:-}" = "--ollama" ] && echo "Ollama and the language model will ALSO be removed."
read -r -p "Type YES to continue: " answer
[ "$answer" = "YES" ] || { echo "Nothing was changed."; exit 0; }

systemctl --user disable --now rag-assistant.service rag-backup.timer 2>/dev/null || true
rm -f "$HOME/.config/systemd/user/rag-assistant.service" "$HOME/.config/systemd/user/rag-backup.service" \
      "$HOME/.config/systemd/user/rag-backup.timer"
systemctl --user daemon-reload
desk="$(xdg-user-dir DESKTOP 2>/dev/null || echo "$HOME/Desktop")"
for f in open-assistant restart-assistant stop-assistant; do
    rm -f "$desk/$f.desktop" "$HOME/.local/share/applications/$f.desktop"
done

keep="$HOME/rag-assistant-data-$(date +%Y%m%d_%H%M%S)"
mkdir -p "$keep"
for d in documents kb_chroma backups staging logs; do [ -e "$APP/$d" ] && mv "$APP/$d" "$keep/"; done
rm -rf "$TARGET"
echo "Program removed. Your data is in $keep"

if [ "${1:-}" = "--ollama" ]; then
    sudo systemctl disable --now ollama 2>/dev/null || true
    sudo rm -rf /etc/systemd/system/ollama.service /etc/systemd/system/ollama.service.d /usr/local/bin/ollama \
                /usr/local/lib/ollama /usr/share/ollama
    sudo userdel ollama 2>/dev/null || true
    sudo groupdel ollama 2>/dev/null || true
    sudo systemctl daemon-reload
    echo "Ollama and the model removed."
fi

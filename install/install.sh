#!/usr/bin/env bash
# Document Assistant - installer for Ubuntu 22.04 (also works on 24.04) with an NVIDIA graphics card.
#
# Run it from the unpacked release folder, as the normal (admin) user, NOT with sudo:
#     bash install/install.sh
# It asks for your password when it needs administrator rights. It needs internet while it runs.
#
# Safe to run again: finished steps are skipped, and the same command updates an existing installation
# (your documents, the knowledge base and the backups are never touched).
# If the graphics driver has to be installed, the script stops and asks you to restart the computer;
# after the restart, run the same command again and it continues where it stopped.

set -Eeuo pipefail

# ---------------------------------------------------------------- tested versions (do not change casually)
PY_APP=3.10.21          # Python for the app (tested on the development PC)
PY_CONVERT=3.11.18      # Python for the document converter (Docling)
OLLAMA_VERSION=0.33.2
MODEL=qwen3.5:9b
MODEL_ID=56671c2ab938   # the exact model build that was tested ("ollama list" shows this ID)
MIN_DRIVER=580          # PyTorch here is built for CUDA 13, which needs NVIDIA driver 580 or newer
CACHE_RAM_MB=1024       # Ollama prompt-cache limit: the default (8 GB) froze the development PC
PORT=7860
MINIFORGE=26.9.4-2      # pinned: the release that was tested (its checksum file is per version)

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
RELEASE="$(dirname "$HERE")"
TARGET="${RAG_HOME:-$HOME/rag-assistant}"
APP="$TARGET/app"
CONDA="$TARGET/miniforge3"
STATE="$TARGET/.install_state"
LOG="$TARGET/install.log"
ENV_APP="$CONDA/envs/rag-assistant"
ENV_CONVERT="$CONDA/envs/doc-convert"

# ---------------------------------------------------------------- helpers
mkdir -p "$TARGET"
exec > >(tee -a "$LOG") 2>&1
say()  { printf '\n\033[1;34m==> %s\033[0m\n' "$*"; }
ok()   { printf '    \033[32mOK\033[0m  %s\n' "$*"; }
warn() { printf '    \033[33mWARNING\033[0m  %s\n' "$*"; }
die()  { printf '\n\033[1;31mSTOPPED: %s\033[0m\n\nNothing is broken; fix the problem above and run the same command again.\nFull log: %s\n' "$*" "$LOG"; exit 1; }
done_step() { grep -qx "$1" "$STATE" 2>/dev/null; }
mark()      { echo "$1" >> "$STATE"; }
trap 'die "an unexpected error on line $LINENO (see the log)"' ERR
# Ubuntu's servers are sometimes briefly out of sync ("Mirror sync in progress?"): try again before giving up
apt_update() {
    local i
    for i in 1 2 3; do
        sudo apt-get update -y && return 0
        warn "refreshing Ubuntu's package lists failed (attempt $i of 3); trying again in 30 seconds"
        sleep 30
    done
    return 1
}

[ "$(id -u)" -ne 0 ] || die "do not run this with sudo. Run it as your normal user: bash install/install.sh"
[ -f "$RELEASE/app/school_app.py" ] || die "run this from the unpacked release folder (app/school_app.py not found next to install/)"

echo "Document Assistant installer - $(date)"
echo "Release: $(cat "$RELEASE/VERSION" 2>/dev/null || echo unknown)   Install folder: $TARGET"

# ---------------------------------------------------------------- 1. checks
step_preflight() {
    say "1/9 Checking this computer"
    sudo -v || die "administrator password needed"
    # a fresh Ubuntu desktop has no 'curl', and some have no 'lspci': install them before they are used below
    if ! command -v curl >/dev/null || ! command -v lspci >/dev/null; then
        apt_update >/dev/null || die "no internet connection (could not reach Ubuntu's package servers)"
        sudo DEBIAN_FRONTEND=noninteractive apt-get install -y curl pciutils >/dev/null || die "could not install curl and pciutils"
    fi
    . /etc/os-release
    case "$VERSION_ID" in
        22.04|24.04) ok "Ubuntu $VERSION_ID" ;;
        *) warn "Ubuntu $VERSION_ID was not tested (22.04 was); continuing" ;;
    esac
    [ "$(uname -m)" = x86_64 ] || die "this needs a 64-bit Intel/AMD computer (found $(uname -m))"
    lspci 2>/dev/null | grep -qi nvidia || die "no NVIDIA graphics card found (lspci)"
    ok "NVIDIA card: $(lspci | grep -i nvidia | grep -iE 'vga|3d' | head -1 | sed 's/.*: //' || true)"
    local free_gb ram_gb
    free_gb=$(df -BG --output=avail "$TARGET" | tail -1 | tr -dc 0-9)
    [ "$free_gb" -ge 40 ] || die "only ${free_gb} GB free in $TARGET; at least 40 GB is needed"
    ok "${free_gb} GB free disk space"
    ram_gb=$(free -g | awk '/^Mem:/{print $2}')
    [ "$ram_gb" -ge 15 ] || warn "only ${ram_gb} GB memory; 16 GB or more is recommended"
    ok "${ram_gb} GB memory"
    curl -fsS --max-time 15 -o /dev/null https://ollama.com || die "no internet connection (could not reach ollama.com)"
    ok "internet connection"
}

# ---------------------------------------------------------------- 2. system packages
step_packages() {
    say "2/9 Installing system packages"
    apt_update || die "could not refresh Ubuntu's package lists (internet down, or Ubuntu's servers busy: try again later)"
    sudo DEBIAN_FRONTEND=noninteractive apt-get install -y curl ca-certificates rsync pciutils git \
        libgl1 libglib2.0-0 fonts-dejavu-core libnotify-bin xdg-utils xdg-user-dirs ubuntu-drivers-common mokutil \
        software-properties-common zstd
    ok "system packages"
}

# ---------------------------------------------------------------- 3. NVIDIA driver
driver_major() { nvidia-smi --query-gpu=driver_version --format=csv,noheader 2>/dev/null | head -1 | cut -d. -f1; }

step_driver() {
    say "3/9 NVIDIA graphics driver"
    local have
    have=$(driver_major || true)
    if [ -n "$have" ] && [ "$have" -ge "$MIN_DRIVER" ]; then
        ok "driver $(nvidia-smi --query-gpu=driver_version --format=csv,noheader | head -1) is working"
        return 0
    fi
    if [ -f "$TARGET/.driver_installed" ]; then
        die "the driver was installed but is not working yet. Did you restart the computer? If you did and this
         message repeats: run 'nvidia-smi' and 'mokutil --sb-state' and send the output."
    fi
    [ -n "$have" ] && warn "driver $have is too old (need $MIN_DRIVER or newer); installing a newer one"
    local sb=off ver v offered
    mokutil --sb-state 2>/dev/null | grep -qi "SecureBoot enabled" && sb=on
    say "Secure Boot is $sb"
    # Ubuntu's own drivers come with kernel modules signed by Canonical, which Secure Boot already trusts:
    # no key to enroll, no password, no blue screen. 'ubuntu-drivers' always installs those signed modules.
    # the newest '-open' driver Ubuntu offers for this card that also has Canonical-signed kernel modules
    ver=""
    local offered
    offered=$(ubuntu-drivers list 2>/dev/null | grep -oE 'nvidia-driver-[0-9]+-open\b' | grep -oE '[0-9]+' | sort -un || true)
    for v in $offered; do
        apt-cache search --names-only "^linux-modules-nvidia-${v}-open-generic" 2>/dev/null | grep -q . && ver=$v
    done
    if [ -n "$ver" ] && [ "$ver" -ge "$MIN_DRIVER" ]; then
        say "Installing Ubuntu's signed NVIDIA driver $ver (this takes a few minutes)"
        sudo ubuntu-drivers install "nvidia:${ver}-open"
        dpkg -l "linux-modules-nvidia-${ver}-open-*" 2>/dev/null | grep -q '^ii' \
            || die "the signed kernel modules for driver $ver were not installed; send the output above"
    elif [ "$sb" = on ]; then
        # The only drivers left would be built on this PC (DKMS). Under Secure Boot those need a key enrolled at
        # the next start; that is easy to get wrong without a screen in front of you, so stop and explain.
        die "Ubuntu offers no signed NVIDIA driver $MIN_DRIVER+ for this PC (have you run 'sudo apt update && sudo apt upgrade'
         and restarted?). Two ways on: switch Secure Boot OFF in the BIOS and run the installer again, or send
         the output of 'ubuntu-drivers list' to whoever installed the assistant."
    else
        warn "Ubuntu's list has no signed driver $MIN_DRIVER+; Secure Boot is off, so the graphics-drivers PPA is used"
        sudo add-apt-repository -y ppa:graphics-drivers/ppa
        apt_update || die "could not refresh the package lists after adding the graphics-drivers PPA"
        local pkg
        pkg=$(apt-cache search --names-only '^nvidia-driver-[0-9]+-open$' | awk '{print $1}' | sort -t- -k3 -n | tail -1)
        [ -n "$pkg" ] && [ "$(echo "$pkg" | cut -d- -f3)" -ge "$MIN_DRIVER" ] || die "could not find NVIDIA driver $MIN_DRIVER or newer"
        say "Installing $pkg (this takes a few minutes)"
        sudo DEBIAN_FRONTEND=noninteractive apt-get install -y "$pkg"
    fi
    touch "$TARGET/.driver_installed"
    printf '\n\033[1;32mThe graphics driver is installed. RESTART THE COMPUTER NOW, then run the same command again:\033[0m\n'
    printf '    cd "%s" && bash install/install.sh\n\n' "$RELEASE"
    exit 0
}

# ---------------------------------------------------------------- 4. Ollama + model
step_ollama() {
    say "4/9 Ollama and the language model ($MODEL)"
    if ! command -v ollama >/dev/null || ! ollama --version 2>/dev/null | grep -q "$OLLAMA_VERSION"; then
        curl -fsSL https://ollama.com/install.sh | OLLAMA_VERSION="$OLLAMA_VERSION" sh
    fi
    ok "$(ollama --version 2>&1 | tail -1)"
    # memory limit for the prompt cache (the freeze fix) and local-only access
    sudo mkdir -p /etc/systemd/system/ollama.service.d
    printf '[Service]\nEnvironment="LLAMA_ARG_CACHE_RAM=%s"\nEnvironment="OLLAMA_HOST=127.0.0.1:11434"\n' "$CACHE_RAM_MB" \
        | sudo tee /etc/systemd/system/ollama.service.d/rag-assistant.conf >/dev/null
    sudo systemctl daemon-reload
    sudo systemctl enable ollama >/dev/null 2>&1 || true
    sudo systemctl restart ollama
    for _ in $(seq 30); do curl -fsS -o /dev/null http://127.0.0.1:11434/api/version && break; sleep 2; done
    curl -fsS -o /dev/null http://127.0.0.1:11434/api/version || die "Ollama did not start (sudo journalctl -u ollama)"
    systemctl show ollama --property=Environment | grep -q "LLAMA_ARG_CACHE_RAM=$CACHE_RAM_MB" \
        && ok "prompt-cache limit ${CACHE_RAM_MB} MB" || die "the Ollama memory limit was not applied"
    ollama pull "$MODEL"
    local id
    id=$(ollama list | awk -v m="$MODEL" '$1==m{print $2}')
    if [ "$id" = "$MODEL_ID" ]; then ok "$MODEL ($id, the tested build)"
    else warn "$MODEL has ID '$id', not the tested '$MODEL_ID'. It should still work; the self-test will show."; fi
}

# ---------------------------------------------------------------- 5. Python environments
make_env() {   # name python_version requirements_file
    local env="$CONDA/envs/$1" req="$HERE/$3" stamp
    stamp="$(sha256sum "$req" | cut -c1-16)"
    if [ -x "$env/bin/python" ] && [ "$(cat "$env/.requirements_stamp" 2>/dev/null)" = "$stamp" ]; then
        ok "$1 environment is up to date"; return 0
    fi
    if [ ! -x "$env/bin/python" ]; then
        "$CONDA/bin/conda" create -y -q -n "$1" "python=$2" || "$CONDA/bin/conda" create -y -q -n "$1" "python=${2%.*}"
    fi
    env -u PYTHONPATH "$env/bin/python" -m pip install -q --upgrade pip || die "could not update pip for '$1' (internet?)"
    env -u PYTHONPATH "$env/bin/python" -m pip install --no-cache-dir -r "$req" \
        || die "installing the Python packages for '$1' failed (see the lines above; usually the internet dropped: run the installer again)"
    echo "$stamp" > "$env/.requirements_stamp"
    ok "$1 environment (Python $("$env/bin/python" -c 'import platform;print(platform.python_version())'))"
}

step_python() {
    say "5/9 Python environments (large download, about 10-20 minutes)"
    if [ ! -x "$CONDA/bin/conda" ]; then
        local name="Miniforge3-$MINIFORGE-Linux-x86_64.sh" dir
        dir=$(mktemp -d)
        curl -fsSL -o "$dir/$name" "https://github.com/conda-forge/miniforge/releases/download/$MINIFORGE/$name" \
            || die "could not download Miniforge $MINIFORGE from github.com"
        curl -fsSL -o "$dir/$name.sha256" "https://github.com/conda-forge/miniforge/releases/download/$MINIFORGE/$name.sha256" \
            || die "could not download the Miniforge checksum from github.com"
        (cd "$dir" && sha256sum -c "$name.sha256") || die "the Miniforge download is corrupt; run the installer again"
        bash "$dir/$name" -b -p "$CONDA"
        rm -rf "$dir"
    fi
    ok "Miniforge at $CONDA (separate from any other Python on this computer)"
    make_env rag-assistant "$PY_APP" requirements-app.txt
    make_env doc-convert "$PY_CONVERT" requirements-convert.txt
    env -u PYTHONPATH "$ENV_APP/bin/python" -c "import torch; assert torch.cuda.is_available(), 'no GPU'; print('    GPU for PyTorch:', torch.cuda.get_device_name(0))" \
        || warn "PyTorch cannot see the graphics card (the app still works; documents are read more slowly)"
}

# ---------------------------------------------------------------- 6. app files
step_app() {
    say "6/9 Installing the app"
    mkdir -p "$APP"/{documents/school,documents/company,kb_chroma,staging,backups,logs}
    # program files only: documents, knowledge base, staging and backups are never overwritten
    rsync -a --delete --exclude documents/ --exclude kb_chroma/ --exclude staging/ --exclude backups/ \
        --exclude logs/ --exclude examples.txt --exclude __pycache__/ "$RELEASE/app/" "$APP/"
    cp "$RELEASE/VERSION" "$APP/VERSION" 2>/dev/null || true
    ok "app files in $APP"
}

# ---------------------------------------------------------------- 7. offline models
step_models() {
    say "7/9 Downloading the search and document-reading models (so the app never needs the internet)"
    (cd "$APP" && env -u PYTHONPATH HF_HUB_OFFLINE=0 "$ENV_APP/bin/python" -c "
from sentence_transformers import SentenceTransformer
m = SentenceTransformer('all-MiniLM-L6-v2'); print('    search model:', m.encode(['test']).shape)")
    # read the sample documents once (one of them a scan): Docling and the OCR engine download their models on first use
    local tmp
    tmp=$(mktemp -d)
    cp "$RELEASE/samples/"* "$tmp/"
    (cd "$tmp" && env -u PYTHONPATH HF_HUB_OFFLINE=0 "$ENV_CONVERT/bin/python" "$APP/convert_docs.py" "$tmp"/*.pdf "$tmp"/*.docx --group company >/dev/null)
    ls "$tmp/staging/"*.json >/dev/null 2>&1 || die "the document converter did not produce any output (see the log)"
    rm -rf "$tmp"
    # and once more offline, to prove nothing is still missing
    tmp=$(mktemp -d)
    cp "$RELEASE/samples/HIP-STD-205_RevA.docx" "$RELEASE/samples/Annual_Budget_2026_scan_mild.pdf" "$tmp/"
    (cd "$tmp" && env -u PYTHONPATH HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 "$ENV_CONVERT/bin/python" "$APP/convert_docs.py" \
        "$tmp/HIP-STD-205_RevA.docx" "$tmp/Annual_Budget_2026_scan_mild.pdf" --group company >/dev/null) \
        || die "the converter still needs the internet after the model download"
    rm -rf "$tmp"
    ok "all models stored on this computer"
}

# ---------------------------------------------------------------- 8. start automatically, backups, shortcuts
step_services() {
    say "8/9 Automatic start, nightly backups and desktop shortcuts"
    local units="$HOME/.config/systemd/user"
    mkdir -p "$units"
    sed -e "s#@APP@#$APP#g" -e "s#@ENV_APP@#$ENV_APP#g" -e "s#@ENV_CONVERT@#$ENV_CONVERT#g" \
        "$HERE/rag-assistant.service" > "$units/rag-assistant.service"
    sed -e "s#@APP@#$APP#g" "$HERE/rag-backup.service" > "$units/rag-backup.service"
    cp "$HERE/rag-backup.timer" "$units/rag-backup.timer"
    cp "$HERE/backup.sh" "$TARGET/backup.sh"; chmod +x "$TARGET/backup.sh"
    sudo loginctl enable-linger "$(id -un)"          # start at boot, even before anyone logs in
    systemctl --user daemon-reload
    systemctl --user enable rag-assistant.service rag-backup.timer >/dev/null
    systemctl --user restart rag-assistant.service
    systemctl --user start rag-backup.timer
    ok "the assistant starts by itself when the computer starts, and restarts itself if it stops"
    ok "nightly backup at 02:30 (the last 14 are kept in $APP/backups)"

    local desk
    desk="$(xdg-user-dir DESKTOP 2>/dev/null || echo "$HOME/Desktop")"
    mkdir -p "$desk" "$HOME/.local/share/applications"
    for f in "$HERE"/shortcuts/*.desktop; do
        local out
        out="$HOME/.local/share/applications/$(basename "$f")"
        sed -e "s#@PORT@#$PORT#g" -e "s#@TARGET@#$TARGET#g" "$f" > "$out"
        chmod +x "$out"
        cp "$out" "$desk/"
        chmod +x "$desk/$(basename "$f")"
        gio set "$desk/$(basename "$f")" metadata::trusted true 2>/dev/null || true
    done
    ok "desktop shortcuts: Open Assistant, Restart Assistant, Stop Assistant"

    for _ in $(seq 90); do curl -fsS -o /dev/null "http://127.0.0.1:$PORT/" && break; sleep 2; done
    curl -fsS -o /dev/null "http://127.0.0.1:$PORT/" && ok "the assistant is running at http://127.0.0.1:$PORT" \
        || die "the assistant did not start. See: journalctl --user -u rag-assistant -n 50   and   $APP/logs/app.log"
}

# ---------------------------------------------------------------- 9. self-test
step_selftest() {
    say "9/9 Self-test (about 5-10 minutes)"
    cp "$HERE/selftest.sh" "$TARGET/selftest.sh"; chmod +x "$TARGET/selftest.sh"
    cp "$HERE/uninstall.sh" "$TARGET/uninstall.sh"; chmod +x "$TARGET/uninstall.sh"
    mkdir -p "$TARGET/samples"; cp "$RELEASE/samples/"* "$TARGET/samples/"
    cp "$RELEASE/samples_gold.json" "$TARGET/samples_gold.json"
    "$TARGET/selftest.sh" || die "the self-test found a problem (report: $TARGET/selftest_report.txt)"
}

# ---------------------------------------------------------------- run
done_step preflight || { step_preflight; mark preflight; }
done_step packages  || { step_packages;  mark packages; }
step_driver                                   # always re-checked: a kernel update can break a driver
step_ollama                                   # quick when already done; re-applies the memory limit
step_python                                   # skips environments whose package list did not change
step_app                                      # always: this is how an update reaches the computer
done_step models    || { step_models;    mark models; }
step_services
step_selftest

say "Finished"
cat <<EOF

    The Document Assistant is installed and running.

    Open it:            double-click "Open Assistant" on the desktop
                        (or open http://127.0.0.1:$PORT in Firefox)
    Add documents:      the "Manage documents" tab
    If it seems stuck:  double-click "Restart Assistant"

    Self-test report:   $TARGET/selftest_report.txt
    Documents:          $APP/documents
    Backups:            $APP/backups   (every night, and before every change)

EOF
xdg-open "http://127.0.0.1:$PORT" >/dev/null 2>&1 || true

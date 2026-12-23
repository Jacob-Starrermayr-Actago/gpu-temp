#!/usr/bin/env bash
# Einmalig auf dem GPU-Server: Notbremse, Python-Umgebung, Images und Darkstar.
# Weitere Modelle laedt serve.sh erst, wenn sie gebraucht werden.
# Kann gefahrlos wiederholt werden.
set -euo pipefail
cd "$(dirname "$0")"
source config.sh

# Notbremse zuerst: Server faehrt nach MAX_HOURS von selbst herunter, damit die GPU nicht weiter kostet.
shutdown -c 2>/dev/null || true
shutdown -h "+$((${MAX_HOURS:-4} * 60))"

cloud-init status --wait >/dev/null || true
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
command -v docker >/dev/null || { echo "FEHLER: Docker fehlt im Template"; exit 1; }

export DEBIAN_FRONTEND=noninteractive
apt-get -o DPkg::Lock::Timeout=600 update -qq
apt-get -o DPkg::Lock::Timeout=600 install -y -qq python3-venv >/dev/null
[ -x /opt/venv/bin/pip ] || python3 -m venv /opt/venv
/opt/venv/bin/pip install -q numpy==2.3.5 huggingface_hub==2.8.0

mkdir -p "$MODELS" "$CACHE"
echo "Lade Images und Darkstar parallel (zusammen ca. 15 GB) ..."
pids=()
for image in "$IMAGE" "$LITELLM_IMAGE" "$CADDY_IMAGE"; do docker pull -q "$image" & pids+=($!); done
fetch_model nvfp4-ds & pids+=($!)
for p in "${pids[@]}"; do wait "$p"; done

echo "GPU im Container:"
docker run --rm --gpus all --entrypoint nvidia-smi "$IMAGE" -L
du -sh "$MODELS"/*
echo "SETUP FERTIG"

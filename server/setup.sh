#!/usr/bin/env bash
# Einmalig auf dem GPU-Server: Notbremse, Python-Umgebung, Images und Darkstar.
# Weitere Modelle laedt serve.sh erst, wenn sie gebraucht werden.
# Kann gefahrlos wiederholt werden.
set -euo pipefail
cd "$(dirname "$0")"

# Deutsche Zeit, damit die Logs zu denen auf dem eigenen Rechner passen. Der Link reicht, die Uhr bleibt unberuehrt.
ln -sf /usr/share/zoneinfo/Europe/Berlin /etc/localtime

# Systemlog: auf der Disk behalten, nichts wegen Menge verwerfen, alle 10 s sichern (sonst alle 5 Minuten).
# SystemKeepFree: Ab Werk haelt journald 4 GB frei und loescht dafuer alte Eintraege, sobald die Gewichte die Disk fuellen.
mkdir -p /etc/systemd/journald.conf.d
printf '[Journal]\nStorage=persistent\nSystemMaxUse=5G\nSystemKeepFree=500M\nRateLimitIntervalSec=0\nSyncIntervalSec=10s\n' \
  >/etc/systemd/journald.conf.d/gpu-stack.conf
systemctl restart systemd-journald

source config.sh

# Notbremse zuerst: Server faehrt nach MAX_HOURS von selbst herunter, damit die GPU nicht weiter kostet.
shutdown -c 2>/dev/null || true
shutdown -h "+$((${MAX_HOURS:-4} * 60))"

cloud-init status --wait >/dev/null || true
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader

cat >/etc/systemd/system/gpu-metrics.service <<UNIT
[Unit]
Description=Schreibt GPU-, System- und vLLM-Werte mit
[Service]
ExecStart=$PWD/metrics.sh
Restart=always
RestartSec=10
[Install]
WantedBy=multi-user.target
UNIT
systemctl daemon-reload
systemctl enable -q gpu-metrics
systemctl restart gpu-metrics
command -v docker >/dev/null || { echo "FEHLER: Docker fehlt im Template"; exit 1; }

# Die automatischen Updates starten mitten im Lauf Dienste neu und nehmen den Messungen CPU weg.
systemctl disable -q --now apt-daily.timer apt-daily-upgrade.timer unattended-upgrades || true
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
echo "Messwerte (kommen alle 10 s dazu):"
(head -n 1 "$LOGS/gpu.csv"; tail -n 1 "$LOGS/gpu.csv")
echo "SETUP FERTIG"

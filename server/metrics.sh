#!/usr/bin/env bash
# Schreibt alle 10 Sekunden mit, was GPU, Server und vLLM machen. Laeuft als Dienst "gpu-metrics" (setup.sh).
set -uo pipefail
cd "$(dirname "$0")"
IM_LOG=1 source config.sh
mkdir -p "$LOGS"

gpu=utilization.gpu,utilization.memory,memory.used,temperature.gpu,power.draw,clocks.sm,clocks_event_reasons.active,ecc.errors.uncorrected.volatile.total
[ -s "$LOGS/gpu.csv" ] || echo "zeit,load1,ram_mb,disk_frei_gb,$gpu" >"$LOGS/gpu.csv"

while true; do
  now=$(date -Is)
  ram=$(free -m | awk '/^Mem:/ {print $3}')
  disk=$(df -BG --output=avail / | tail -n 1 | tr -dc 0-9)
  # Haengt oder fehlt die GPU, steht die Fehlermeldung in der Zeile.
  werte=$(timeout 8 nvidia-smi --query-gpu="$gpu" --format=csv,noheader,nounits 2>&1 | head -n 1)
  echo "$now,$(cut -d' ' -f1 /proc/loadavg),$ram,$disk,${werte:-keine Antwort}" >>"$LOGS/gpu.csv"
  # Zaehler von vLLM: Tokens, Warteschlange, Laufzeiten. Ohne die Histogramm-Stufen, die nur Platz brauchen.
  for port in 8000 8001 8002 8003 8010 8020 8030; do # Embedding, Muse, Qwen4, Reranker, OCR, Gemma, Sprache
    curl -sf -m 5 http://127.0.0.1:$port/metrics | grep '^vllm:' | grep -v '_bucket{' |
      sed "s/^/$now /" >>"$LOGS/vllm-metrics.txt"
  done
  sleep 10
done

#!/usr/bin/env bash
# Diagnose auf dem laufenden Server. Wird von "gpu.ps1 check" aufgerufen.
set -uo pipefail

echo "Server laeuft seit $(uptime -s)"

if ! gpu=$(timeout 30 nvidia-smi --query-gpu=name,memory.used,temperature.gpu --format=csv,noheader 2>&1); then
  echo "URSACHE: GPU oder Treiber antwortet nicht: $gpu"
  dmesg | grep -i 'NVRM' | tail -n 8
  echo "NAECHSTER SCHRITT: upctl server restart gpu1 --stop-type hard"
  exit 0
fi
echo "GPU ok: $gpu"
ende=$(journalctl -b -1 -q --no-pager -o short-iso -u systemd-logind 2>/dev/null | grep -iE 'power|shut|reboot' | tail -n 3)
[ -z "$ende" ] || printf 'Letztes Herunterfahren laut Systemlog:\n%s\n' "$ende"
xid=$(dmesg | grep 'NVRM: Xid' | tail -n 3)
for c in rerank muse qwen4 llm ocr stt litellm caddy; do
  s=$(docker inspect -f '{{.State.Status}}' "$c" 2>/dev/null) && echo "Container $c: $s"
done
if docker inspect muse >/dev/null 2>&1; then
  curl -sf -m 10 http://127.0.0.1:8001/health >/dev/null && echo "Muse antwortet" ||
    { echo "Muse antwortet nicht. Letzte Logzeilen:"; docker logs --tail 15 muse 2>&1; }
fi
if docker inspect rerank >/dev/null 2>&1; then
  curl -sf -m 10 http://127.0.0.1:8003/health >/dev/null && echo "Reranker antwortet" ||
    { echo "Reranker antwortet nicht. Letzte Logzeilen:"; docker logs --tail 15 rerank 2>&1; }
fi
[ -z "$xid" ] || printf 'GPU-Fehler im Kernel-Log:\n%s\n' "$xid"

if curl -sf -m 10 http://127.0.0.1:8000/health >/dev/null; then
  echo "ERGEBNIS: vLLM antwortet normal. Dann war es nur die Verbindung zu deinem Rechner."
  exit 0
fi

if ! state=$(docker inspect -f '{{.State.Status}} {{.State.ExitCode}} {{.State.OOMKilled}} {{.State.FinishedAt}}' emb 2>/dev/null); then
  echo "ERGEBNIS: vLLM wurde noch nicht gestartet."
  exit 0
fi
read -r status code oom finished <<<"$state"

if [ "$status" = running ]; then
  echo "URSACHE: vLLM laeuft, antwortet aber nicht (startet noch oder haengt). Letzte Logzeilen:"
  docker logs --tail 25 emb 2>&1
elif [ "$(date -d "$finished" +%s)" -lt "$(date -d "$(uptime -s)" +%s)" ]; then
  echo "ERGEBNIS: Der Server wurde neu gestartet, vLLM laeuft seitdem noch nicht wieder."
else
  echo "URSACHE: vLLM ist abgestuerzt (Exit-Code $code, Arbeitsspeicher voll: $oom). Letzte Logzeilen:"
  docker logs --tail 40 emb 2>&1
fi

#!/usr/bin/env bash
# Schickt jedem Dienst aus stack.sh regelmaessig eine echte Anfrage und startet neu, wer zweimal nicht antwortet.
#
#   ./watchdog.sh                       laeuft dauernd, prueft alle 20 Sekunden
#   EINMAL=1 ./watchdog.sh              eine Runde, dann Schluss
#   PII_NAME=gliner PII_PORT=5110 ...   prueft auch Presidio
#   GEDULD=60                           so viele Sekunden darf eine Antwort dauern, bei viel OCR lieber mehr
#
# Warum nicht einfach "docker run --restart": Stirbt der MPS-Server, beendet sich das Embedding mit Code 0, Reranker, OCR und Sprache haengen,
# und Presidio antwortet mit Fehlern, waehrend /health weiter "ok" sagt. Neu gestartet wird nacheinander, wie in stack.sh.
set -uo pipefail
cd "$(dirname "$0")"
PAUSE=${PAUSE:-20} GEDULD=${GEDULD:-60}
export CUDA_MPS_PIPE_DIRECTORY=/tmp/nvidia-mps
ton=$(mktemp --suffix=.wav); trap 'rm -f "$ton"' EXIT
python3 -c "import sys, wave; w = wave.open(sys.argv[1], 'wb'); w.setparams((1, 2, 16000, 0, 'NONE', '')); w.writeframes(bytes(32000))" "$ton"

json() { curl -sf -m "$GEDULD" -o /dev/null -H 'Content-Type: application/json' "127.0.0.1:$1" -d "$2"; }
lebt() {
  case $1 in
    emb) json 8000/v1/embeddings '{"model":"emb","input":"Test","dimensions":1024}' ;;
    rerank) json 8003/v1/rerank '{"model":"rerank","query":"Test","documents":["Test"]}' ;;
    ocr) json 8010/v1/chat/completions '{"model":"glm-ocr","max_tokens":1,"messages":[{"role":"user","content":"Test"}]}' ;;
    stt) curl -sf -m "$GEDULD" -o /dev/null 127.0.0.1:8030/v1/audio/transcriptions -F model=stt -F language=de -F "file=@$ton" ;;
    *) json "${PII_PORT:-5110}/analyze" '{"text":"Erika Mustermann wohnt in Ulm.","language":"de"}' ;;
  esac
}
neustart() {
  local t=$SECONDS
  echo "$(date +%T) $1 antwortet nicht, Neustart"
  [ -z "${MPS-1}" ] || pgrep -x nvidia-cuda-mps >/dev/null || nvidia-cuda-mps-control -d -multiuser-server
  docker restart -t 5 "$1" >/dev/null || return
  until GEDULD=5 lebt "$1"; do
    [ $((SECONDS - t)) -lt 300 ] || { echo "$(date +%T) $1 kommt nicht hoch"; return; }
    sleep 1
  done
  echo "$(date +%T) $1 laeuft wieder nach $((SECONDS - t)) s"
}

dienste=(emb rerank ocr stt ${PII_NAME:-})
while :; do
  krank=()
  for d in "${dienste[@]}"; do lebt "$d" || krank+=("$d"); done
  if [ ${#krank[@]} -gt 0 ]; then
    sleep 3
    for d in "${krank[@]}"; do lebt "$d" || neustart "$d"; done
  fi
  [ -z "${EINMAL:-}" ] || break
  sleep "$PAUSE"
done

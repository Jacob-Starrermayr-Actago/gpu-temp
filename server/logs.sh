#!/usr/bin/env bash
# Packt alle Logs nach /opt/logs.tar.gz. Wird von "gpu.ps1 logs" aufgerufen und abgeholt.
set -uo pipefail
cd "$(dirname "$0")"
IM_LOG=1 source config.sh
out=$(mktemp -d)
trap 'rm -rf "$out"' EXIT

journal() { journalctl -q --no-pager -o short-iso "$@"; }
journal >"$out/alles.log" # alles der Reihe nach, auch Kernel, SSH und Herunterfahren
journal -t gpu-stack >"$out/ablauf.log"
journal _TRANSPORT=kernel >"$out/kernel.log"
for c in emb litellm caddy; do journal CONTAINER_NAME=$c >"$out/$c.log"; done
mv "$out/emb.log" "$out/vllm.log"
cp "$LOGS"/* "$out/" 2>/dev/null

{
  date -Is
  journalctl --list-boots --no-pager
  df -h /
  docker ps -a
  docker inspect -f '{{.Name}} {{json .State}} {{json .Args}}' emb litellm caddy # ohne Env, da steht der Key
  timeout 30 nvidia-smi -q
} >"$out/zustand.txt" 2>&1

if [ -d out ]; then
  mkdir "$out/bench"
  (cd out && find . -name '*.json' -o -name '*.md' | tar -cf - -T -) | tar -xf - -C "$out/bench"
fi

# Sicherheitsnetz: der API-Key darf in keinem Log stehen.
KEY=$(sed -n 's/^LITELLM_MASTER_KEY=//p' litellm.env 2>/dev/null)
export KEY
[ -z "$KEY" ] || find "$out" -type f -exec perl -pi -e 's/\Q$ENV{KEY}\E/<KEY>/g' {} +

tar -czf /opt/logs.tar.gz -C "$out" . && echo "Logs gepackt: $(du -h /opt/logs.tar.gz | cut -f1)"

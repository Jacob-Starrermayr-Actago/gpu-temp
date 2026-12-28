#!/usr/bin/env bash
# Startet einen Reranker neben Darkstar auf 127.0.0.1:8003 und wartet, bis er bereit ist.
#   ./rerank.sh nemotron      Nemotron 3.5 Rerank 8B (Darkstar)
#   ./rerank.sh qwen3         Qwen3-Reranker-8B
#   ./rerank.sh qwen3-recht   derselbe, mit einer Anweisung fuer deutsche Rechtstexte statt fuer Websuche
#   ./rerank.sh qwen3-4b      Qwen3-Reranker-4B (Darkstar), halb so gross
#   MEM=0.15 ./rerank.sh ...  anderer Anteil am GPU-Speicher
#   PORT=8004 ./rerank.sh ... zusaetzlich zum ersten, im Container rerank-8004
# Alle geben Werte von 0 bis 1 aus, die Skalen sind aber verschieden: Eine Schwelle gilt immer nur fuer ein Modell.
set -euo pipefail
cd "$(dirname "$0")"
source config.sh

variant=${1:?Variante fehlt: nemotron, qwen3, qwen3-recht oder qwen3-4b}
MEM=${MEM:-$RERANK_MEM}
PORT=${PORT:-8003}
box=rerank
[ "$PORT" = 8003 ] || box=rerank-$PORT
WEB='Given a web search query, retrieve relevant passages that answer the query'
RECHT='Given a question in German, retrieve passages from German laws, court decisions and municipal documents that answer it'
case "$variant" in
  nemotron)
    model=rr-nemotron
    template=/models/$model/chat_template.jinja
    extra=(--pooler-config '{"seq_pooling_type":"MEAN","use_activation":true}'
      --chat-template-content-format openai --limit-mm-per-prompt '{"image":1}')
    ;;
  qwen3 | qwen3-recht | qwen3-4b)
    model=rr-qwen3
    [ "$variant" != qwen3-4b ] || model=rr-qwen3-4b
    # Die Vorlage aus dem Modell-Repo, nicht die aus den vLLM-Beispielen: Dort fehlt am Ende eine Leerzeile des Originals.
    template=/models/$model/chat_template.jinja
    extra=(--hf-overrides '{"architectures":["Qwen3ForSequenceClassification"],"classifier_from_token":["no","yes"],"is_original_qwen3_reranker":true}')
    ;;
  *) echo "Unbekannter Reranker: $variant"; exit 1 ;;
esac

label="$variant-stable${STABLE:-0}-mem$MEM${MPS:+-mps$MPS}"
if [ "$(docker inspect -f '{{.State.Running}} {{.Config.Labels.variant}}' "$box" 2>/dev/null)" = "true $label" ] &&
  curl -sf http://127.0.0.1:$PORT/health >/dev/null; then
  echo "$variant laeuft schon"
  exit 0
fi

set_vllm_env
fetch_model "$model"
if [ "$variant" = qwen3-recht ]; then
  template=/cache/qwen3-recht.jinja
  sed "s/$WEB/$RECHT/" "$MODELS/$model/chat_template.jinja" >"$CACHE/qwen3-recht.jinja"
  grep -qF "$RECHT" "$CACHE/qwen3-recht.jinja" || { echo "FEHLER: Anweisung steht nicht in der Vorlage"; exit 1; }
fi
docker rm -f "$box" >/dev/null 2>&1 || true
docker run -d --name "$box" "${DOCKER_LOG[@]}" --label variant="$label" --gpus all --ipc=host -p "127.0.0.1:$PORT:8000" \
  -v "$MODELS":/models:ro -v "$CACHE":/cache "${vllm_env[@]}" "$IMAGE" \
  "/models/$model" --served-model-name rerank --runner pooling --chat-template "$template" \
  --max-model-len 8192 --max-num-batched-tokens 8192 --gpu-memory-utilization "$MEM" "${extra[@]}" >/dev/null

echo "Starte Reranker $variant ..."
for _ in $(seq 1 240); do
  if curl -sf http://127.0.0.1:$PORT/health >/dev/null; then
    docker logs "$box" 2>&1 | grep -oE 'Model loading took [0-9.]+ GiB|Using [A-Za-z0-9]+ for [A-Za-z0-9 -]+' | sort -u || true
    check_nvfp4_kernel "$box"
    # Eine falsche Vorlage faellt sonst nicht auf: Die Werte sehen normal aus, die Reihenfolge ist Zufall.
    curl -sf -m 60 http://127.0.0.1:$PORT/v1/rerank -H 'Content-Type: application/json' -d '{"model":"rerank",
      "query":"Wie lange ist die gesetzliche Kuendigungsfrist fuer Mieter?",
      "documents":["Der Bebauungsplan setzt die Zahl der Vollgeschosse fest.",
        "Die Kuendigung durch den Mieter ist spaetestens am dritten Werktag eines Monats zum Ablauf des uebernaechsten Monats zulaessig.",
        "Die Steuererklaerung ist bis zum 31. Juli abzugeben."]}' |
      python3 -c '
import json, sys
s = {r["index"]: r["relevance_score"] for r in json.load(sys.stdin)["results"]}
print("Probe (passend, unpassend, unpassend): %.4f %.4f %.4f" % (s[1], s[0], s[2]))
sys.exit(not (0 <= min(s.values()) and s[1] > max(s[0], s[2]) and s[1] <= 1))' ||
      { echo "FEHLER: Der Reranker sortiert die Probe falsch. Vorlage und Aufruf pruefen."; exit 1; }
    echo "Reranker $variant bereit"
    exit 0
  fi
  [ "$(docker inspect -f '{{.State.Running}}' "$box")" = true ] || break
  sleep 5
done
echo "FEHLER: Reranker $variant startet nicht. Letzte Logzeilen:"
docker logs --tail 60 "$box" 2>&1
exit 1

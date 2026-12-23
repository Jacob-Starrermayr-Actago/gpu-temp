# Feste Versionen, damit jeder Lauf vergleichbar ist.
# vLLM v0.32.0: damit ist das Darkstar-Quant auf der RTX PRO 6000 vermessen.
IMAGE=vllm/vllm-openai:v0.32.0@sha256:befccf0e7e4089aa23926bb6f887a85c0d46c2a99e6de5c5ffdf5cb7957c5b34
# LiteLLM v1.108.33 (LTS). Nie auf "latest" stellen: v1.107.0 wurde im Oktober 2026 manipuliert verteilt.
LITELLM_IMAGE=ghcr.io/berriai/litellm:v1.108.33@sha256:3cb4df70b7ef8029c6b8cbf7421b11b96e4eee9636bb8e49bdf47f4737eef35c
CADDY_IMAGE=caddy:2.11.9@sha256:ba5419d52b77fc3e52d78418342ed27f009d9d36dbae790d12a5dfbbde1b4ab7
MODELS=/opt/models
CACHE=/opt/vllm-cache
LOGS=/opt/logs

# Alles landet im Systemlog (journald): das ueberlebt "docker rm", Abstuerze und Neustarts.
DOCKER_LOG=(--log-driver "${LOG_DRIVER:-journald}")
if [ -z "${IM_LOG:-}" ] && command -v systemd-cat >/dev/null; then
  export IM_LOG=1 # bench.sh ruft serve.sh auf, die Ausgabe soll trotzdem nur einmal im Log stehen
  exec > >(tee >(systemd-cat -t gpu-stack)) 2>&1
  echo "=== $(basename "$0") $*"
fi

# Name | Hugging-Face-Repo | Revision
MODEL_LIST="
bf16      Qwen/Qwen3-Embedding-8B                                             1d8ad4ca9b3dd8059ad90a75d4983776a23d44af
nvfp4     excpt/Qwen3-Embedding-8B-NVFP4                                      6028719b9ed917d5ff8b1f55583ec44e347ba9cb
nvfp4-ds  HangGlidersRule/Darkstar-Qwen3-Embedding-8B-Base-ModelOpt-W4A4-NVFP4 9c1435111bdd0ae1ccd6edd7f58a630d303a1b62
"

# Laedt ein Modell, falls es noch nicht vollstaendig da ist: fetch_model nvfp4-ds
fetch_model() {
  local name repo rev
  [ ! -f "$MODELS/$1/.fertig" ] || return 0
  while read -r name repo rev; do
    [ "$name" = "$1" ] || continue
    echo "Lade Modell $1 ..."
    HF_HUB_DISABLE_PROGRESS_BARS=1 /opt/venv/bin/hf download "$repo" --revision "$rev" \
      --local-dir "$MODELS/$name" </dev/null >/dev/null || return 1
    touch "$MODELS/$name/.fertig"
    return 0
  done <<<"$MODEL_LIST"
  echo "Unbekanntes Modell: $1"
  return 1
}

# Feste Versionen, damit jeder Lauf vergleichbar ist.
# vLLM v0.32.0: damit ist das Darkstar-Quant auf der RTX PRO 6000 vermessen.
IMAGE=vllm/vllm-openai:v0.32.0@sha256:befccf0e7e4089aa23926bb6f887a85c0d46c2a99e6de5c5ffdf5cb7957c5b34
# Muse Glimmer 1.5 braucht ein eigenes Image, v0.32.0 kennt das Modell noch nicht. Vom 21.12.2026.
MUSE_IMAGE=vllm/vllm-openai:muse-glimmer-15@sha256:7c2f42c2f79cecbca77046bd57f0c61c43295b1d7d48cf63148d7b190f49940f
# LiteLLM v1.108.33 (LTS). Nie auf "latest" stellen: v1.107.0 wurde im Oktober 2026 manipuliert verteilt.
LITELLM_IMAGE=ghcr.io/berriai/litellm:v1.108.33@sha256:3cb4df70b7ef8029c6b8cbf7421b11b96e4eee9636bb8e49bdf47f4737eef35c
CADDY_IMAGE=caddy:2.11.9@sha256:ba5419d52b77fc3e52d78418342ed27f009d9d36dbae790d12a5dfbbde1b4ab7
MODELS=/opt/models
MUSE_MODELS=/dev/shm/muse
CACHE=/opt/vllm-cache
LOGS=/opt/logs

# Aufteilung des GPU-Speichers. Zusammen hoechstens 0.95.
EMB_MEM=0.2       # Darkstar und nvfp4
EMB_MEM_GROSS=0.3 # bf16 und fp8
MUSE_MEM=0.65
RERANK_MEM=0.12   # Reranker, neben Darkstar
QWEN4_MEM=0.62     # statt Darkstar, neben Muse mit MEM=0.36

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
muse-nvfp4   meta-models/Muse-Glimmer-1.5-30B-NVFP4           10be8b0abc62ea899ac715f7d9ad29517b203604
muse-dflash2 meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant 29586efd3008f8df8f0c6fd573ec283e3cd85e43
qwen4        RedHatAI/Qwen4-35B-A3B-NVFP4                       cdcecb38b0f6bf1d3d6b968bba75cdd21f86bd76
rr-nemotron  HangGlidersRule/Darkstar-Nemotron-3.5-Rerank-8B-Base-ModelOpt-W4A4-NVFP4 e93d763ec646f35a85baffab9c56460cd2ac7a13
rr-qwen3     excpt/Qwen3-Reranker-8B-NVFP4                      6521a7625d4369c4be742dba726c83380e164208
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

# Umgebung fuer das Image $IMAGE, Ergebnis im Array vllm_env.
set_vllm_env() {
  vllm_env=(-e HF_HUB_OFFLINE=1
    -e VLLM_BATCH_INVARIANT="${STABLE:-0}"
    -e VLLM_CACHE_ROOT=/cache/vllm -e TRITON_CACHE_DIR=/cache/triton
    -e TORCHINDUCTOR_CACHE_DIR=/cache/inductor -e FLASHINFER_WORKSPACE_BASE=/cache/flashinfer
    -e VLLM_FLASHINFER_AUTOTUNE_CACHE_DIR=/cache/fi-autotune)
  # CUDA-13-Images brauchen Treiber R580+; fuer aeltere gibt es einen Kompatibilitaetsmodus.
  local driver
  driver=$(nvidia-smi --query-gpu=driver_version --format=csv,noheader | head -n1)
  if [ "${driver%%.*}" -lt 580 ]; then
    echo "Treiber $driver ist aelter als 580, nutze CUDA-Kompatibilitaetsmodus"
    vllm_env+=(-e VLLM_ENABLE_CUDA_COMPATIBILITY=1)
  fi
}

# vLLM weicht sonst still auf Rechenkerne aus, die langsam sind oder nur die Gewichte in 4 Bit nutzen.
# Beendet den Container in dem Fall: check_nvfp4_kernel emb
check_nvfp4_kernel() {
  local kernel
  kernel=$(docker logs "$1" 2>&1 | grep -oE 'Using [A-Za-z0-9]+ for NVFP4 GEMM' | awk '{print $2}' | sort -u | paste -sd' ' || true)
  if [ -z "$kernel" ]; then
    echo "WARNUNG: Im Log steht nicht, mit welchem NVFP4-Kern vLLM rechnet. Pruefen mit: docker logs $1 | grep -i nvfp4"
  elif ! [[ $kernel =~ ^(Cutlass|FlashInferCutlass|FlashInferCuteDsl)NvFp4LinearKernel$ ]]; then
    echo "FEHLER: vLLM rechnet nicht mit einem schnellen NVFP4-Kern, sondern mit: $kernel"
    docker logs "$1" 2>&1 | grep -iE 'warn.*(nvfp4|kernel|quant)|LinearKernel:' | head -n 15 || true
    docker rm -f "$1" >/dev/null
    return 1
  fi
}

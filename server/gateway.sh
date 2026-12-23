#!/usr/bin/env bash
# Oeffentlicher Zugang: Internet -> Caddy (HTTPS, 443) -> LiteLLM (API-Key, nur lokal) -> vLLM (nur lokal).
# Host-Netzwerk ist Absicht: so laesst sich die Variante mit serve.sh wechseln, ohne das Gateway anzufassen.
set -euo pipefail
cd "$(dirname "$0")"
source config.sh

PUBLIC_IP=${PUBLIC_IP:-$(ip -4 route get 1.1.1.1 | grep -oP 'src \K\S+')}
CADDY_DATA=${CADDY_DATA:-/opt/caddy-data}

# Key nur erzeugen, wenn gpu.ps1 keinen mitgeschickt hat, und nie ausgeben.
if [ ! -s litellm.env ]; then
  (
    umask 077
    cat >litellm.env <<ENV
LITELLM_MASTER_KEY=sk-$(openssl rand -hex 32)
DISABLE_ADMIN_UI=True
NO_DOCS=True
NO_REDOC=True
NO_OPENAPI=True
ENV
  )
fi

chmod 600 litellm.env

docker rm -f litellm caddy >/dev/null 2>&1 || true
docker run -d --name litellm "${DOCKER_LOG[@]}" --restart unless-stopped --network host \
  --env-file litellm.env -v "$PWD/litellm.yaml:/app/config.yaml:ro" "$LITELLM_IMAGE" \
  --config /app/config.yaml --host 127.0.0.1 --port 4000 >/dev/null
docker run -d --name caddy "${DOCKER_LOG[@]}" --restart unless-stopped --network host \
  -e PUBLIC_IP="$PUBLIC_IP" -v "$PWD/Caddyfile:/etc/caddy/Caddyfile:ro" \
  -v "$CADDY_DATA":/data "$CADDY_IMAGE" >/dev/null

# HTTP-Status holen; der Key geht ueber stdin, damit er nicht in der Prozessliste steht.
status() { # status <pfad> [mit-key]
  { [ -z "${2:-}" ] || sed -n 's/^LITELLM_MASTER_KEY=\(.*\)/header = "Authorization: Bearer \1"/p' litellm.env; } |
    curl -s -o /dev/null -w '%{http_code}' -m 10 ${CURL_OPTS:-} -K - "https://$PUBLIC_IP$1" || true
}

echo "Warte auf Zertifikat und LiteLLM ..."
for _ in $(seq 1 60); do
  [ "$(status /v1/models mit-key)" = 200 ] && break
  sleep 3
done

ok=1
expect() { # expect <erwartet> <bekommen> <beschreibung>
  if [ "$1" = "$2" ]; then echo "  ok      $3"; else echo "  FEHLER  $3: HTTP $2 statt $1"; ok=0; fi
}
expect 200 "$(status /v1/models mit-key)" "mit Key erreichbar"
expect 401 "$(status /v1/models)" "ohne Key gesperrt"
expect 404 "$(status /health/readiness mit-key)" "andere Pfade gesperrt"
if [ "$ok" = 0 ]; then
  echo "--- caddy"; docker logs --tail 15 caddy 2>&1
  echo "--- litellm"; docker logs --tail 15 litellm 2>&1
  exit 1
fi
curl -sf -m 5 http://127.0.0.1:8000/health >/dev/null ||
  echo "HINWEIS: vLLM laeuft noch nicht, Anfragen schlagen bis dahin fehl. Starten mit: .\\gpu.ps1 serve"
echo "Gateway laeuft: https://$PUBLIC_IP/v1"

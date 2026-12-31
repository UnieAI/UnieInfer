#!/bin/bash
# Install or restart Muse Glimmer 1.5 on this GB10: bash install.sh
# Safe to run again; finished downloads are checked, not repeated.
set -euo pipefail
cd "$(dirname "$(readlink -f "$0")")"
. ./.env
say() { printf '\n== %s\n' "$*"; }
die() { printf '\nERROR: %s\n' "$*" >&2; exit 1; }

say "Checking this computer"
[ "$(uname -m)" = aarch64 ] || die "this package is for a GB10 (aarch64)"
docker info >/dev/null 2>&1 || die "Docker is not running, or this user may not use it"
docker compose version >/dev/null 2>&1 || die "Docker Compose is missing"
nvidia-smi >/dev/null 2>&1 || die "the NVIDIA driver does not answer"
existing=$(docker ps -aq --filter 'name=^unieinfer-glimmer$')
if [ -z "$existing" ]; then
  mem=$(awk '/MemAvailable/{print int($2/1048576)}' /proc/meminfo)
  [ "$mem" -ge 65 ] || die "only $mem GB of memory is available; 65 GB is needed. Close other models first"
elif [ "$(docker inspect -f '{{index .Config.Labels "com.docker.compose.project.working_dir"}}' "$existing")" != "$PWD" ]; then
  die "a container named unieinfer-glimmer from another place exists; remove it first"
fi

say "Loading UnieInfer"
if ! docker image inspect "$UNIEINFER_IMAGE" >/dev/null 2>&1; then
  if [ -f image.tar ]; then docker load -i image.tar; else docker pull "$UNIEINFER_IMAGE"; fi
fi

say "Loading the models (about 19 GB the first time)"
mkdir -p models
if ! (cd models && sha256sum --quiet -c ../models.sha256) >/dev/null 2>&1; then
  free=$(df -BG --output=avail . | tail -1 | tr -dc 0-9)
  [ "$free" -ge 130 ] || die "only $free GB of disk is free; 130 GB is needed"
  while read -r repo revision; do
    docker run --rm --user "$(id -u):$(id -g)" -e HOME=/tmp -v "$PWD/models:/models" "$UNIEINFER_IMAGE" \
      python3 -c 'import sys; from huggingface_hub import snapshot_download as d; d(sys.argv[1], revision=sys.argv[2], local_dir="/models/" + sys.argv[1].split("/")[1])' \
      "$repo" "$revision" </dev/null
  done < models.txt
  (cd models && sha256sum --quiet -c ../models.sha256) || die "a model file is damaged; run install.sh again"
fi

say "Starting (one to two minutes)"
docker compose up -d
for _ in $(seq 300); do
  code=$(curl -s -m 2 -o /dev/null -w '%{http_code}' http://127.0.0.1:8101/readiness || true)
  [ "$code" = 200 ] && break
  sleep 2
done
[ "$code" = 200 ] || { docker compose logs --tail 30; die "the server did not become ready"; }

say "Asking a test question"
curl -sf -m 120 http://127.0.0.1:8101/v1/chat/completions -H 'content-type: application/json' \
  -d '{"model":"glimmer","messages":[{"role":"user","content":"1+1=? Reply with the number only."}],"reasoning_effort":"low","max_tokens":500}' |
  grep -q '"content":"[^"]*2' || die "the test question was not answered"
say "Ready: http://127.0.0.1:8101/v1, model name glimmer"

#!/usr/bin/env bash
set -euo pipefail

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
IMAGE_NAME="${IMAGE_NAME:-ml-car-racing:latest}"

DOCKER_ARGS=(
  --rm
  --gpus all
  --name ml-car-racing-gpu
  --user "$(id -u):$(id -g)"
  -e HOME=/tmp
  -e MPLCONFIGDIR=/tmp/matplotlib
  -v "${REPO_DIR}:/workspace"
  -w /workspace
)

if [ $# -eq 0 ]; then
  exec docker run -it "${DOCKER_ARGS[@]}" -p 127.0.0.1:8888:8888 "${IMAGE_NAME}"
else
  exec docker run "${DOCKER_ARGS[@]}" "${IMAGE_NAME}" "$@"
fi

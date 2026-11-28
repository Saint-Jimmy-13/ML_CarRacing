#!/usr/bin/env bash
set -euo pipefail

IMAGE_NAME="${1:-ml-car-racing}"
TAG="${2:-latest}"

docker build -t "${IMAGE_NAME}:${TAG}" -f Dockerfile .

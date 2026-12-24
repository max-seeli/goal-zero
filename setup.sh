#!/usr/bin/env bash
set -euo pipefail

cd -- "$(dirname -- "${BASH_SOURCE[0]}")"

uv run python -m scripts.data_processing.ogbench.extract_all --datasets \
    antmaze-medium-stitch-v0 \
    antmaze-large-stitch-v0 \
    antmaze-giant-stitch-v0 \
    humanoidmaze-large-stitch-v0 \
    scene-play-v0 \
    "$@"

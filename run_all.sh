#!/usr/bin/env bash
set -euo pipefail

cd -- "$(dirname -- "${BASH_SOURCE[0]}")"

custom_suite=(antmaze-large-stitch-v0 humanoidmaze-large-stitch-v0 scene-play-v0)
antmaze_suite=(antmaze-medium-stitch-v0 antmaze-giant-stitch-v0)

for method in hilp fb td_jepa fb_pi_switch; do
    uv run python -m scripts.experiments.workflow launch "$method" "$@" \
        --dataset "${custom_suite[@]}" --modes reward_inference reward_inference_custom
    uv run python -m scripts.experiments.workflow launch "$method" "$@" \
        --dataset "${antmaze_suite[@]}" --modes reward_inference_custom
done

for method in crl mqe; do
    uv run python -m scripts.experiments.workflow launch "$method" "$@" \
        --dataset "${custom_suite[@]}" --modes goal_zero_custom goal_zero_native goal_conditioned
done

uv run python -m scripts.experiments.workflow launch gas "$@" \
    --dataset "${custom_suite[@]}" --modes goal_zero_custom goal_zero_native goal_conditioned goal_conditioned_custom
uv run python -m scripts.experiments.workflow launch gas "$@" \
    --dataset "${antmaze_suite[@]}" --modes goal_zero_custom

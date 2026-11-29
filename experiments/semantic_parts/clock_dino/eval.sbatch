#!/usr/bin/env bash
set -euo pipefail

root="${1:-$HOME/splatastrophe-clock-dino-20261128}"
scratch=$(mktemp -d "${SLURM_TMPDIR:-/tmp}/splat-clock-dino.XXXXXX")
trap 'rm -rf "$scratch"' EXIT
tar -xzf "$root/deps.tgz" -C "$scratch"
export PYTHONPATH="$scratch/deps"
export HF_HOME="$root/hf"
export HF_HUB_OFFLINE=1
export OMP_NUM_THREADS=4
echo "SLURM_JOB_ID=$SLURM_JOB_ID NODE=$(hostname) CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES"
"${2:-$HOME/splatastrophe-wild-20261128/.venv/bin/python}" "$root/run_clock_dino.py" \
    "$(cat "$root/pinned-model-path")" "$root/frames" "$root/logs/predictions-$SLURM_JOB_ID.json"

#!/usr/bin/env bash
#SBATCH --job-name=taj-surface-mvs
#SBATCH --partition=ocf-hpc
#SBATCH --gres=gpu:nv6000:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:25:00
#SBATCH --output=taj-surface-%j.log
set -euo pipefail

cd "$HOME/splatastrophe-surface-mvs-20261128"
base_python="$HOME/splatastrophe-wild-20261128/.venv/bin/python"
if [[ ! -x .venv/bin/python ]]; then
    "$base_python" -m venv .venv
fi
.venv/bin/python -m pip install --disable-pip-version-check 'pycolmap-cuda12==4.2.1'
nvidia-smi --query-gpu=name,driver_version --format=csv,noheader
.venv/bin/python -u colmap_surface.py taj/images taj/sparse "taj-dense-${SLURM_JOB_ID}" taj-region.json

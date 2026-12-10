#!/bin/bash
# Generic Slurm job template for Oscar. Contains no personal information.
#
# To use: copy to slurm/<name>.local.sbatch (git-ignored), fill in every <PLACEHOLDER>,
# then submit from the repo root with:  sbatch slurm/<name>.local.sbatch
# Never commit a filled-in copy.
#
# Lines marked INTENTIONALLY MISSING must be filled in by you or deleted.
# Check partition names, limits and the scratch path in CCV's Oscar documentation.

#SBATCH --job-name=<JOB_NAME>          # INTENTIONALLY MISSING: short name, e.g. fetch-nsd
#SBATCH --time=<HH:MM:SS>              # INTENTIONALLY MISSING: wall-time limit
#SBATCH --mem=<MEMORY>                 # INTENTIONALLY MISSING: e.g. 16G
#SBATCH --cpus-per-task=<N_CPUS>       # INTENTIONALLY MISSING: e.g. 4
#SBATCH --output=slurm/logs/%x-%j.out  # logs/ is git-ignored
##SBATCH --account=<ACCOUNT>           # INTENTIONALLY MISSING: only if your allocation needs it; remove one '#' to enable
##SBATCH --partition=<GPU_PARTITION>   # INTENTIONALLY MISSING: GPU jobs only (feature extraction); remove one '#' to enable
##SBATCH --gres=gpu:1                  # GPU jobs only; remove one '#' to enable

set -euo pipefail
mkdir -p slurm/logs

# INTENTIONALLY MISSING: where data and features live (a shared project folder, not $HOME).
export FSDIM_DATA="<DATA_DIR>"

# INTENTIONALLY MISSING: load a Python module first if uv is not on your PATH (check `module avail`).
# module load <PYTHON_MODULE>

# INTENTIONALLY MISSING: the command to run, e.g.
#   uv run python scripts/fetch_nsd.py
#   uv run python scripts/fetch_imagenet21k.py --per-concept 100
<COMMAND>

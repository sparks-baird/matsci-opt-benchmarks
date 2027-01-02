#!/bin/bash
# CPU version of rerun.sbatch, for the paired_fidelity_cpu design (one run per array
# task, results apart from the A100 results). Submit from $RERUN_DIR, for example:
#   cd ~/crabnet_rerun && sbatch --array=0-99 --export=ALL,REPO=<repo> <repo>/scripts/crabnet_hyperparameter/byu_rc/rerun_cpu.sbatch
# The code and environment are those of the A100 runs; only the device differs, so these
# runs give MAE and RMSE but not A100 runtime.

#SBATCH --job-name=crabnet-v2-cpu
#SBATCH --time=12:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --requeue
#SBATCH --output=logs/%x_%A_%a.out

set -eo pipefail

export RERUN_DIR="${RERUN_DIR:-$SLURM_SUBMIT_DIR}"
export MATMINER_DATA="$RERUN_DIR/matminer_data"
DESIGN="${DESIGN:-paired_fidelity_cpu}"
REPO="${REPO:-$HOME/matsci-opt-benchmarks}"
ENV_NAME="${ENV_NAME:-crabnet-v2}"
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK MKL_NUM_THREADS=$SLURM_CPUS_PER_TASK ALLOW_CPU=1

module purge
module load miniforge3
eval "$(conda shell.bash hook)"
conda activate "$ENV_NAME"

WORKDIR="/tmp/$SLURM_JOB_ID"
mkdir -p "$WORKDIR"
trap 'rm -rf "$WORKDIR"' EXIT TERM
cd "$WORKDIR"

echo "array task $SLURM_ARRAY_TASK_ID of job $SLURM_ARRAY_JOB_ID on $(hostname), design $DESIGN"
grep -m1 "model name" /proc/cpuinfo
python "$REPO/scripts/crabnet_hyperparameter/byu_rc/rerun.py" run --design "$DESIGN"

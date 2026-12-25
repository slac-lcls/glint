#!/bin/bash
#SBATCH --job-name=j256_ac
#SBATCH --account=lcls:prjdat21
#SBATCH --partition=ampere
#SBATCH --nodes=1
#SBATCH --ntasks=2
#SBATCH --gpus=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64g
#SBATCH --time=1:00:00
#SBATCH --exclude=sdfampere002,sdfampere003,sdfampere038,sdfampere042
#SBATCH --output=/sdf/scratch/users/s/smarches/glint_pr256_20261106/logs/j256_ac_%j.out
#SBATCH --error=/sdf/scratch/users/s/smarches/glint_pr256_20261106/logs/j256_ac_%j.err

# glint#256 cases (a) and (c).
#   (a) 1 rank, the REAL conda2 reader: does it land on the rank's GPU?   <- Mona's objection
#   (c) 2 ranks on ONE gpu, no --share-gpu: MUST STOP.                     <- makes (a) evidence
# ⚠ NOT `set -u`: psconda.sh reads unbound variables and exits silently.
set +u
R=/sdf/scratch/users/s/smarches/glint_pr256_20261106
export GLINT_ROOT=$R/tree_d7fce31
PROBE=/sdf/home/s/smarches/jac_r1_jobs_20261015/pr256/probe_real_reader.py

echo "=== PROVENANCE ==="
echo "host $(hostname)  job $SLURM_JOB_ID  $(date -Is)"
echo "glint sha $(git -C $GLINT_ROOT rev-parse HEAD)  dirty=$(git -C $GLINT_ROOT status --porcelain | wc -l)"
nvidia-smi -L
echo "SLURM_GPUS=$SLURM_GPUS  SLURM_NTASKS=$SLURM_NTASKS  CUDA_VISIBLE_DEVICES(batch)=$CUDA_VISIBLE_DEVICES"

source /sdf/group/lcls/ds/ana/sw/conda1/manage/bin/psconda.sh >/dev/null 2>&1
conda activate ana-4.0.58-py3-minipytorch >/dev/null 2>&1
export PYTHONPATH=$GLINT_ROOT
python -c "import torch, mpi4py; print('torch', torch.__version__, 'mpi4py', mpi4py.__version__)" || exit 1

run () { echo; echo "################ $1"; shift; "$@" 2>&1 | grep -vE '^OS_VER|^$'; echo "[exit ${PIPESTATUS[0]}]"; }

# ---- (a): ONE rank, one GPU, the real conda2 reader through envbridge
run "CASE (a): 1 rank, --gpus-per-task=1, REAL conda2 reader (expect RUN + worker on the rank's GPU)" \
    srun --mpi=pmix -n 1 --gpus-per-task=1 python $PROBE

# ---- (c): the case that MUST FAIL. A check that passes either way is no evidence.
run "CASE (c): 2 ranks, ONE gpu, no --share-gpu (MUST STOP with the actionable error)" \
    srun --mpi=pmix -n 2 --gpus=1 python $PROBE

# ---- control for (c): the same collision, explicitly allowed. Distinguishes "the rule fires" from
# "the job cannot run 2 ranks at all".
run "CONTROL: 2 ranks, ONE gpu, WITH --share-gpu (expect RUN)" \
    srun --mpi=pmix -n 2 --gpus=1 python $PROBE --share-gpu

echo; echo "=== reminder for the write-up ==="
echo "A CPU reader (worker n_dev=0) is an OUTCOME, not a pass: report 'none' and say the"
echo "placement question is unanswered for that configuration."

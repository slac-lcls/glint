#!/bin/bash
#SBATCH --job-name=j256_bd
#SBATCH --account=lcls:prjdat21
#SBATCH --partition=ampere
#SBATCH --nodes=1
#SBATCH --ntasks=2
#SBATCH --gpus=2
#SBATCH --cpus-per-task=4
#SBATCH --mem=96g
#SBATCH --time=1:00:00
#SBATCH --exclude=sdfampere002,sdfampere003,sdfampere038,sdfampere042
#SBATCH --output=/sdf/scratch/users/s/smarches/glint_pr256_20261106/logs/j256_bd_%j.out
#SBATCH --error=/sdf/scratch/users/s/smarches/glint_pr256_20261106/logs/j256_bd_%j.err

# glint#256 cases (b) and (d).
#   (b) 2 ranks, --gpus-per-task=1: distinct PHYSICAL GPUs, each worker on its own.
#   (d) Mona's ask: mask "3,4", assigned local ordinal 1, physical GPU 4.
# ⛔ DECLARED PROXY (the brief: "asked X, measured Y, gap Z"):
#    asked:    mask "3,4", local ordinal 1 -> physical GPU 4.
#    measured: mask "1" on a 2-GPU allocation -> cupy Device(0) resolves to a NON-ZERO
#              physical GPU, and GLINT must report that identity rather than assume cuda:0.
#    gap:      an ampere node has 4 GPUs, indices 0-3, so INDEX 4 DOES NOT EXIST and the
#              literal "3,4" is not reproducible on this hardware. What transfers is the
#              PROPERTY (non-zero physical GPU behind a shifted mask); what does not is
#              Mona's exact two-device mask. A 5+-GPU node would be needed for the literal case.
# ⚠ NOT `set -u`: psconda.sh reads unbound variables.
set +u
R=/sdf/scratch/users/s/smarches/glint_pr256_20261106
export GLINT_ROOT=$R/tree_d7fce31
PROBE=/sdf/home/s/smarches/jac_r1_jobs_20261015/pr256/probe_real_reader.py

echo "=== PROVENANCE ==="
echo "host $(hostname)  job $SLURM_JOB_ID  $(date -Is)"
echo "glint sha $(git -C $GLINT_ROOT rev-parse HEAD)  dirty=$(git -C $GLINT_ROOT status --porcelain | wc -l)"
nvidia-smi -L
echo "SLURM_GPUS=$SLURM_GPUS  CUDA_VISIBLE_DEVICES(batch)=$CUDA_VISIBLE_DEVICES"

source /sdf/group/lcls/ds/ana/sw/conda1/manage/bin/psconda.sh >/dev/null 2>&1
conda activate ana-4.0.58-py3-minipytorch >/dev/null 2>&1
export PYTHONPATH=$GLINT_ROOT
python -c "import torch, mpi4py; print('torch', torch.__version__, 'mpi4py', mpi4py.__version__)" || exit 1

run () { echo; echo "################ $1"; shift; "$@" 2>&1 | grep -vE '^OS_VER|^$'; echo "[exit ${PIPESTATUS[0]}]"; }

# ---- (b): two ranks, one GPU each. Both ranks see mask '0' -- so the check MUST use identity.
run "CASE (b): 2 ranks, --gpus-per-task=1 (expect RUN, DISTINCT physical GPUs, each worker on its own)" \
    srun --mpi=pmix -n 2 --gpus-per-task=1 python $PROBE

# ---- (d): the assigned LOCAL ordinal is 1, physical GPU is the second in the mask.
# ⚠ The allocation gives 2 GPUs whose local ordinals are 0,1 -- a literal mask "3,4" is only
# meaningful if the node exposes those indices. Setting CUDA_VISIBLE_DEVICES here is MY mask, not
# GLINT's: the point is that GLINT must leave it alone and resolve identity, not that srun chose it.
# Both forms are run so the comparison is visible.
run "CASE (d-i): 2 ranks, mask forced to the SECOND device only (local ordinal maps to a non-zero physical GPU)" \
    srun --mpi=pmix -n 2 --gpus=2 --gpu-bind=none bash -c 'export CUDA_VISIBLE_DEVICES=1; exec python '"$PROBE"' --share-gpu'

run "CASE (d-ii): single rank, mask '1' (physical = the node's GPU 1, local ordinal 0 of a shifted mask)" \
    srun --mpi=pmix -n 1 --gpus=2 --gpu-bind=none bash -c 'export CUDA_VISIBLE_DEVICES=1; exec python '"$PROBE"

# ---- the STOP case at 2 GPUs: both ranks see BOTH GPUs -> must stop (masks cannot disambiguate)
run "CASE (b-stop): 2 ranks, both see BOTH gpus, no --share-gpu (MUST STOP)" \
    srun --mpi=pmix -n 2 --gpus=2 --gpu-bind=none python $PROBE

echo; echo "=== write-up reminders ==="
echo "Report per rank: mask in parent AND worker, parent physical GPU, what the WORKER holds,"
echo "PS_PARALLEL in the worker, and whether GLINT left the mask unchanged. Identity, never the string."

#!/bin/bash
#SBATCH --job-name=g256gap
#SBATCH --partition=ampere
#SBATCH --account=lcls:default
#SBATCH --nodes=1
#SBATCH --ntasks=2
#SBATCH --gpus=2
#SBATCH --cpus-per-task=4
#SBATCH --mem=96G
#SBATCH --time=01:30:00
#SBATCH --output=/sdf/home/s/smarches/pr256_gap/gap_%j.out
# glint#256: close the three gaps the 6 Nov conda2 probe left open.
# No `set -u`: psconda.sh reads unbound variables.
cd /sdf/home/s/smarches/pr256_gap
export GLINT_ROOT=/sdf/home/s/smarches/git/glint
echo "node $(hostname -s); job $SLURM_JOB_ID; $(date -Is)"
echo "glint $(cd $GLINT_ROOT && git rev-parse --short HEAD) on $(cd $GLINT_ROOT && git branch --show-current); dirty=$(cd $GLINT_ROOT && git status --porcelain | wc -l)"
nvidia-smi -L
source /sdf/group/lcls/ds/ana/sw/conda1/manage/bin/psconda.sh
conda activate ana-4.0.58-py3-minipytorch
export PYTHONPATH=$GLINT_ROOT
python -c 'import mpi4py, torch; print("parent env: mpi4py", mpi4py.__version__, "torch", torch.__version__)'

step () { echo; echo "================ $1"; shift; "$@" 2>&1 | grep -v -E 'OS_VER|^$'; }

# A. gap 1: each rank's REAL conda2 worker allocates, and the driver names the PID.
G256_STEP=alloc step "A. 2 ranks, one GPU each, worker ALLOCATES (expect RUN, driver confirms)" \
  srun --mpi=pmix -n 2 --gpus-per-task=1 python probe_gap.py

# B. gap 2, first half: an exported PS_PARALLEL=mpi really reaches the conda2 worker.
PS_PARALLEL=mpi G256_STEP=psp step "B. 2 ranks, PS_PARALLEL=mpi exported (expect worker inherits 'mpi')" \
  srun --mpi=pmix -n 2 --gpus-per-task=1 python probe_gap.py

# C. gap 3: both ranks see BOTH GPUs. The 6 Nov attempt saw mask '1' under
# --gpu-bind=none and degenerated into a duplicate of the one-GPU collision, so
# force the mask inside the task, after Slurm has set its own.
step "C. 2 ranks, mask forced to '0,1' in-task (expect STOP, both-see-both)" \
  srun --mpi=pmix -n 2 --gpus=2 --gpu-bind=none bash -c \
    'export CUDA_VISIBLE_DEVICES=0,1; export G256_STEP=alloc; exec python probe_gap.py'

# D. gaps 1 and 2 at full strength: the ACTUAL reader on real data. run_to_qframes
# sets PS_PARALLEL='none' itself just before importing psana, and peak-finds on the GPU.
PS_PARALLEL=mpi G256_STEP=real G256_MAXEV=4 step "D. 1 rank, REAL reader on real XTC2, 4 events (expect override to 'none' + allocation)" \
  srun --mpi=pmix -n 1 --gpus-per-task=1 python probe_gap.py

echo; echo "DONE $(date -Is)"

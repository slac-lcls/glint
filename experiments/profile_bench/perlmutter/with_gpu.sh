#!/bin/bash
# Run "$@" on one GPU of this node. A no-op when the job sees one GPU (the per-rule slurm jobs of the
# perlmutter profile); on a whole node (node_gpu.sbatch, local snakemake with --resources gpu=4) it
# takes the first GPU whose lock file it can flock, so concurrent rules land on different GPUs.
# The candidates are the GPUs CUDA_VISIBLE_DEVICES already allows when it is set (set but empty means
# no GPU, and is left alone), every GPU nvidia-smi lists when it is unset.
if [ -n "${CUDA_VISIBLE_DEVICES+x}" ]; then
    IFS=, read -r -a gpus <<< "$CUDA_VISIBLE_DEVICES"
else
    n=$(nvidia-smi -L 2>/dev/null | wc -l)
    [ "$n" -le 1 ] && exec "$@"
    gpus=($(seq 0 $((n - 1))))
fi
if [ "${#gpus[@]}" -le 1 ]; then
    exec "$@"
fi
while true; do
    for i in "${gpus[@]}"; do
        exec {fd}>"${TMPDIR:-/tmp}/glint_gpu_${SLURM_JOB_ID:-user$(id -u)}.${i//\//_}.lock"   # outside Slurm: one namespace per user
        if flock -n $fd; then
            CUDA_VISIBLE_DEVICES=$i "$@"
            exit $?
        fi
        exec {fd}>&-
    done
    sleep 5
done

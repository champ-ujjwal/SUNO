#!/bin/bash
# SUNO on a synthetic CIFAR-100 homonym (scripts/merge_unlearn.py), one GPU. Submit from the repository root, e.g.
#     sbatch -p <partition> slurm/merge_unlearn.sbatch                                       (elephant + whale, Table C2)
#     MERGE="apple pear" LABEL=fruit sbatch -p <partition> slurm/merge_unlearn.sbatch
# Environment:
#     MERGE              CIFAR-100 classes to merge (default "elephant whale")
#     LABEL              new text label (default: ElephantAndWhale-style concatenation)
#     FORGET             forget classes (default: each merged class in turn)
#     SEEDS              seeds (default 0); S1_EPOCHS / LAMBDA_M: Stage-1 recipe (default 1 / 40, as the paper)
#     PY, SUNO_CIFAR_ROOT, SMOKE=1                  as in slurm/cifar_unlearn.sbatch
# Resubmitting resumes (finished runs and the cached Stage-1 model are reused).
#SBATCH --job-name=merge_suno
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --gres=gpu:1
#SBATCH --time=02:00:00
#SBATCH --output=merge_suno-%j.out

set -u
D=${SLURM_SUBMIT_DIR:-$(pwd)}
PY=${PY:-python}
export SUNO_CIFAR_ROOT=${SUNO_CIFAR_ROOT:-$D/data/cifar100} OMP_NUM_THREADS=4
hostname; nvidia-smi -L
$PY $D/scripts/merge_unlearn.py --classes ${MERGE:-elephant whale} ${LABEL:+--label "$LABEL"} ${FORGET:+--forget $FORGET} \
    --seeds ${SEEDS:-0} --s1_epochs ${S1_EPOCHS:-1} --lambda_m ${LAMBDA_M:-40} $([ "${SMOKE:-0}" = 1 ] && echo --smoke)

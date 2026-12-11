#!/bin/bash
# CIFAR-100 class unlearning, every class forgotten once (scripts/cifar_unlearn.py). One worker per GPU on every node of the
# allocation; all workers of all jobs share one task queue in the output folder, so the same script can be submitted
# to several partitions at once and every job helps. Submit from the repository root, e.g.
#     STAGE1=1 sbatch -p <partition> --gres=gpu:8 slurm/cifar_unlearn.sbatch                 (also builds Stage 1)
#     sbatch -p <partition> --gres=gpu:4 --cpus-per-task=20 --mem=80G slurm/cifar_unlearn.sbatch     (extra workers)
#     sbatch -p <partition> --nodes=3 --gres=gpu:2 --cpus-per-task=10 --mem=40G slurm/cifar_unlearn.sbatch
# Environment:
#     PY                 python of the environment with requirements.txt (default: python on PATH)
#     SUNO_CIFAR_ROOT    torchvision CIFAR-100 root (downloaded if missing)
#     INIT_LORA          optional LoRA weights of the 4-epoch Stage-1 recipe (otherwise Stage 1 is trained)
#     SMOKE=1            quick test (outputs/cifar100_all_smoke); CLASSES="apple camel" restricts the forget classes
# Resubmitting resumes (finished tasks are skipped).
#SBATCH --job-name=cifar_all
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=40
#SBATCH --mem=160G
#SBATCH --gres=gpu:8
#SBATCH --time=08:00:00
#SBATCH --output=cifar_all-%j.out

set -u
D=${SLURM_SUBMIT_DIR:-$(pwd)}
PY=${PY:-python}
SCRIPT=$D/slurm/cifar_unlearn.sbatch
export SUNO_CIFAR_ROOT=${SUNO_CIFAR_ROOT:-$D/data/cifar100} OMP_NUM_THREADS=2
EXTRA=""; [ "${SMOKE:-0}" = 1 ] && EXTRA="--smoke"

if [ "${1:-}" = "--node" ]; then      # ---- one node: one worker per GPU of this node ----
  IFS=',' read -ra G <<< "$CUDA_VISIBLE_DEVICES"
  echo "$(hostname -s): GPUs ${CUDA_VISIBLE_DEVICES}"
  PIDS=()
  for i in "${!G[@]}"; do
    W=${SLURM_JOB_ID}r${SLURM_RESTART_COUNT:-0}_$(hostname -s)_gpu$i
    CUDA_VISIBLE_DEVICES=${G[$i]} $PY $D/scripts/cifar_unlearn.py work --worker "$W" $EXTRA ${CLASSES:+--classes $CLASSES} \
        > "$D/logs/cifar_all_worker_$W.out" 2>&1 &
    PIDS+=($!); sleep 2
  done
  FAIL=0; for p in "${PIDS[@]}"; do wait $p || FAIL=1; done
  exit $FAIL
fi

# ---- batch step ----
echo "job $SLURM_JOB_ID on $SLURM_JOB_NODELIST ($SLURM_JOB_PARTITION), $(date)"
mkdir -p $D/logs
if [ "${STAGE1:-0}" = 1 ]; then
  $PY $D/scripts/cifar_unlearn.py stage1 ${INIT_LORA:+--init_lora "$INIT_LORA"} $EXTRA || { echo "STAGE 1 FAILED"; exit 1; }
fi
srun --ntasks-per-node=1 --cpus-per-task=$SLURM_CPUS_PER_TASK bash $SCRIPT --node
FAIL=$?
$PY $D/scripts/cifar_unlearn.py status $EXTRA ${CLASSES:+--classes $CLASSES}
$PY $D/scripts/cifar_unlearn.py table $EXTRA ${CLASSES:+--classes $CLASSES} | head -20
[ $FAIL = 0 ] && echo "DONE (all tasks finished) $(date)" || { echo "SOME WORKER FAILED (see logs/cifar_all_worker_${SLURM_JOB_ID}*)"; exit 1; }

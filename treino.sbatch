#!/bin/bash
# Treino distribuído em cluster HPC (Slurm + Apptainer). Veja readme_hpc.md.
#
#   GPU:  sbatch treino.sbatch
#   CPU:  DEVICE=cpu sbatch --gpus-per-node=0 treino.sbatch
#
# Um único job mede vários layouts (nós x processos x threads), um após o
# outro, nos mesmos nós. Ajuste os pedidos abaixo ao seu cluster.
#SBATCH --job-name=ml-treino
#SBATCH --nodes=2
#SBATCH --ntasks-per-node=8
#SBATCH --gpus-per-node=2
#SBATCH --mem=32G
#SBATCH --time=08:00:00
#SBATCH --exclusive
#SBATCH --hint=nomultithread
#SBATCH --output=treino_%j.log

set -uo pipefail

# ---- Configuração (mude aqui ou por variável de ambiente) --------------------
DEVICE="${DEVICE:-gpu}"
# Layouts: NÓS x PROCESSOS_POR_NÓ x THREADS_POR_PROCESSO. Em cada nó,
# processos x threads não pode passar de --ntasks-per-node (as CPUs pedidas).
# Na GPU, processos por nó = GPUs por nó.
if [[ "$DEVICE" == "gpu" ]]; then
    LAYOUTS="${LAYOUTS:-1x1x4 1x2x4 2x2x4}"
else
    LAYOUTS="${LAYOUTS:-1x1x1 1x1x8 1x8x1 2x1x8 2x8x1}"
fi
DATASETS="${DATASETS:-all}"
SEEDS="${SEEDS:-42,43,44}"
EPOCHS="${EPOCHS:-10}"
BATCH_SIZE="${BATCH_SIZE:-64}"
BATCH_SCOPE="${BATCH_SCOPE:-global}"       # global ou processo
LR_SCALING="${LR_SCALING:-none}"           # none, sqrt ou linear
BACKEND="${BACKEND:-auto}"                 # auto, nccl ou gloo
IMAGE="${IMAGE:-ml-training.sif}"
# ------------------------------------------------------------------------------

cd "$SLURM_SUBMIT_DIR" || exit 1
for file in "$IMAGE" training_hpc.py; do
    [[ -f "$file" ]] || { echo "ERRO: falta $file em $PWD" >&2; exit 1; }
done
RESULTS="resultados_hpc/$SLURM_JOB_ID"
mkdir -p "$RESULTS"

# Ponto de encontro dos processos: o primeiro nó do job.
mapfile -t HOSTS < <(scontrol show hostnames "$SLURM_JOB_NODELIST")
MASTER_ADDR="${HOSTS[0]}"
MASTER_PORT=$((10000 + SLURM_JOB_ID % 20000))
export MASTER_ADDR MASTER_PORT

NV=()
[[ "$DEVICE" == "gpu" ]] && NV=(--nv)

failed=()
for layout in $LAYOUTS; do
    IFS=x read -r nodes procs threads <<< "$layout"
    MASTER_PORT=$((MASTER_PORT + 1))
    echo "##### $DEVICE: $nodes nó(s) x $procs processo(s) x $threads thread(s)"
    # Usa sempre os primeiros nós do job: o rank 0 precisa estar no MASTER_ADDR.
    nodelist="$(IFS=,; echo "${HOSTS[*]:0:nodes}")"
    # A pasta do projeto vira /mnt no container; os datasets e o training.py
    # vêm da imagem (/app).
    srun --nodes="$nodes" --ntasks=$((nodes * procs)) --ntasks-per-node="$procs" \
         --cpus-per-task="$threads" --nodelist="$nodelist" --kill-on-bad-exit=1 \
        apptainer exec "${NV[@]}" --pwd /app --bind "$PWD:/mnt" \
            --env PYTHONPATH=/app "$IMAGE" \
        python /mnt/training_hpc.py \
            --dataset "$DATASETS" --device "$DEVICE" --threads "$threads" \
            --batch-size "$BATCH_SIZE" --batch-scope "$BATCH_SCOPE" \
            --lr-scaling "$LR_SCALING" --epochs "$EPOCHS" --seed "$SEEDS" \
            --backend "$BACKEND" --data-dir /app/data \
            --results-dir "/mnt/$RESULTS" \
        || failed+=("$layout")
done

echo "Resultados: $RESULTS/all_results.csv"
if (( ${#failed[@]} )); then
    echo "ERRO: layouts que falharam: ${failed[*]}" >&2
    exit 1
fi

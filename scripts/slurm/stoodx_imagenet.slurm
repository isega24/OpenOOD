#!/bin/bash
#SBATCH --job-name=stoodx_imagenet
#SBATCH --output=results/logs/stoodx_imagenet_%j.out
#SBATCH --error=results/logs/stoodx_imagenet_%j.err
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --gres=gpu:1
#SBATCH --time=48:00:00
#SBATCH --partition=gpu
#SBATCH --mem=64G

# =============================================================================
# Script SLURM para ejecutar STOOD-X en ImageNet
# =============================================================================
# Uso: sbatch scripts/slurm/stoodx_imagenet.slurm
# =============================================================================

# Cargar módulos
module load python/3.10 cuda/11.8

# Variables de configuración
DATASET=${DATASET:-"imagenet"}
MODEL=${MODEL:-"resnet50"}
CONFIG=${CONFIG:-"configs/${DATASET}/${MODEL}/stoodx.py"}
RESULTS_DIR=${RESULTS_DIR:-"results/stoodx/${DATASET}_${MODEL}"}

# Crear directorios
mkdir -p ${RESULTS_DIR}
mkdir -p results/logs

# Información del job
echo "========================================="
echo "STOOD-X ImageNet Evaluation"
echo "========================================="
echo "Job ID: ${SLURM_JOB_ID}"
echo "Dataset: ${DATASET}"
echo "Model: ${MODEL}"
echo "Config: ${CONFIG}"
echo "GPUs: ${CUDA_VISIBLE_DEVICES}"
echo "Start time: $(date)"
echo "========================================="

# Ejecutar evaluación
python main.py ${CONFIG} \
    --output-dir ${RESULTS_DIR} \
    --num-workers ${SLURM_CPUS_PER_TASK} \
    --seed ${RANDOM}

# Información del sistema
echo ""
echo "========================================="
echo "System Information"
echo "========================================="
echo "Python: $(python --version)"
echo "PyTorch: $(python -c 'import torch; print(torch.__version__)')"
echo "CUDA: $(python -c 'import torch; print(torch.cuda.is_available())')"
if [ -n "$CUDA_VISIBLE_DEVICES" ]; then
    echo "GPU: $(nvidia-smi --query-gpu=name --format=csv,noheader -i 0)"
    echo "GPU Memory: $(nvidia-smi --query-gpu=memory.total --format=csv,noheader -i 0)"
fi
echo "End time: $(date)"
echo "========================================="

# Generar JSON para leaderboard
python scripts/generate_leaderboard_json.py \
    --results-dir ${RESULTS_DIR} \
    --method stoodx \
    --dataset ${DATASET} \
    --model ${MODEL} \
    --output ${RESULTS_DIR}/leaderboard_results.json

echo "Leaderboard JSON: ${RESULTS_DIR}/leaderboard_results.json"
echo "Completed!"

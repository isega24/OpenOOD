#!/bin/bash
#SBATCH --job-name=stoodx_cifar10
#SBATCH --output=results/logs/stoodx_cifar10_%j.out
#SBATCH --error=results/logs/stoodx_cifar10_%j.err
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1
#SBATCH --time=24:00:00
#SBATCH --partition=gpu
#SBATCH --mem=32G

# =============================================================================
# Script SLURM para ejecutar STOOD-X en OpenOOD
# =============================================================================
# Uso: sbatch scripts/slurm/stoodx_cifar10.slurm
# =============================================================================

# Cargar módulos (ajustar según tu cluster)
module load python/3.10 cuda/11.8

# Activar entorno virtual (si usas uno)
# source /path/to/venv/bin/activate

# Variables de configuración
DATASET=${DATASET:-"cifar10"}
MODEL=${MODEL:-"resnet18"}
CONFIG=${CONFIG:-"configs/${DATASET}/${MODEL}/stoodx.py"}
RESULTS_DIR=${RESULTS_DIR:-"results/stoodx/${DATASET}_${MODEL}"}

# Crear directorio de resultados
mkdir -p ${RESULTS_DIR}
mkdir -p results/logs

# Información del job
echo "========================================="
echo "STOOD-X Evaluation on SLURM"
echo "========================================="
echo "Job ID: ${SLURM_JOB_ID}"
echo "Dataset: ${DATASET}"
echo "Model: ${MODEL}"
echo "Config: ${CONFIG}"
echo "Results: ${RESULTS_DIR}"
echo "GPU: ${CUDA_VISIBLE_DEVICES}"
echo "Start time: $(date)"
echo "========================================="

# Ejecutar evaluación
python main.py ${CONFIG} \
    --output-dir ${RESULTS_DIR} \
    --num-workers ${SLURM_CPUS_PER_TASK} \
    --seed ${RANDOM}

# Guardar información del sistema
echo ""
echo "========================================="
echo "System Information"
echo "========================================="
echo "Python version: $(python --version)"
echo "PyTorch version: $(python -c 'import torch; print(torch.__version__)')"
echo "CUDA available: $(python -c 'import torch; print(torch.cuda.is_available())')"
echo "CUDA version: $(python -c 'import torch; print(torch.version.cuda)')"
if [ -n "$CUDA_VISIBLE_DEVICES" ]; then
    echo "GPU: $(nvidia-smi --query-gpu=name --format=csv,noheader -i 0)"
fi
echo "End time: $(date)"
echo "========================================="

# Generar JSON para leaderboard
echo ""
echo "Generating leaderboard JSON..."
python scripts/generate_leaderboard_json.py \
    --results-dir ${RESULTS_DIR} \
    --method stoodx \
    --dataset ${DATASET} \
    --model ${MODEL} \
    --output ${RESULTS_DIR}/leaderboard_results.json

echo "Leaderboard JSON generated at ${RESULTS_DIR}/leaderboard_results.json"
echo "Job completed successfully!"

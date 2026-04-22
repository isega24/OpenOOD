# Guía de Ejecución en SLURM para STOOD-X

Esta guía explica cómo ejecutar experimentos STOOD-X en clusters con SLURM y GPUs.

---

## 📋 Requisitos Previos

1. **Acceso a cluster SLURM** con GPUs
2. **OpenOOD instalado** en el entorno
3. **Datos descargados** en el cluster

---

## 🚀 Instalación en el Cluster

```bash
# Clonar el fork
git clone git@github.com:Isega24/OpenOOD.git
cd OpenOOD

# Instalar dependencias
pip install -e .
pip install scipy pandas numpy torch torchvision

# Verificar instalación
python -c "from openood.postprocessors import STOODXPostprocessor; print('✅ STOOD-X instalado')"
```

---

## 📁 Scripts SLURM Disponibles

### 1. CIFAR-10 (Experimento Estándar)

**Archivo:** `scripts/slurm/stoodx_cifar10.slurm`

```bash
# Enviar job
sbatch scripts/slurm/stoodx_cifar10.slurm

# Con parámetros personalizados
DATASET=cifar10 MODEL=resnet18 sbatch scripts/slurm/stoodx_cifar10.slurm
```

**Recursos solicitados:**
- 1 GPU
- 8 CPUs
- 32GB RAM
- 24 horas máx.

---

### 2. ImageNet (Experimento Grande)

**Archivo:** `scripts/slurm/stoodx_imagenet.slurm`

```bash
# Enviar job
sbatch scripts/slurm/stoodx_imagenet.slurm

# Para ResNet-50
DATASET=imagenet MODEL=resnet50 sbatch scripts/slurm/stoodx_imagenet.slurm
```

**Recursos solicitados:**
- 1 GPU
- 16 CPUs
- 64GB RAM
- 48 horas máx.

---

### 3. Búsqueda de Hiperparámetros (Grid Search)

**Archivo:** `scripts/slurm/stoodx_hyperparam_sweep.slurm`

```bash
# Enviar array job (9 configuraciones)
sbatch scripts/slurm/stoodx_hyperparam_sweep.slurm

# Ver progreso
squeue -u $USER --name=stoodx_sweep
```

**Grid de hiperparámetros:**
- `k_neighbors`: [250, 500, 1000]
- `k_NNs`: [20, 50, 100]
- `quantile`: [0.95, 0.99, 0.999]

**Total:** 3 × 3 × 3 = 27 jobs (ajustar según array size)

---

## 📊 Ver Resultados

```bash
# Ver jobs en cola
squeue -u $USER

# Ver jobs completados
sacct -u $USER --format=JobID,JobName,State,Elapsed

# Ver logs
tail -f results/logs/stoodx_cifar10_<job_id>.out

# Ver resultados
ls results/stoodx/cifar10_resnet18/
```

---

## 🏆 Generar JSON para Leaderboard

Después de completar la evaluación:

```bash
python scripts/generate_leaderboard_json.py \
    --results-dir results/stoodx/cifar10_resnet18 \
    --method stoodx \
    --dataset cifar10 \
    --model resnet18 \
    --output results/stoodx/cifar10_resnet18/leaderboard_results.json
```

**Salida:**
```json
{
  "method_name": "STOOD-X",
  "dataset": "cifar10",
  "model": "resnet18",
  "metrics": {
    "auroc": 0.8953,
    "fpr95": 0.3245,
    "aupr": 0.9123
  },
  "hyperparameters": {...},
  ...
}
```

---

## 🔧 Personalización de Scripts

### Modificar Recursos SLURM

Editar el archivo `.slurm`:

```bash
#SBATCH --gres=gpu:2          # Usar 2 GPUs
#SBATCH --cpus-per-task=16    # Más CPUs
#SBATCH --mem=64G             # Más RAM
#SBATCH --time=72:00:00       # Más tiempo
```

### Usar Entorno Virtual

Añadir al inicio del script:

```bash
source /path/to/venv/bin/activate
```

### Cambiar Partición

```bash
#SBATCH --partition=gpu_a100   # GPUs específicas
```

---

## 📈 Monitoreo de Experimentos

```bash
# Ver uso de GPU
watch -n 1 nvidia-smi

# Ver progreso en tiempo real
tail -f results/logs/stoodx_cifar10_<job_id>.out

# Ver métricas parciales
cat results/stoodx/cifar10_resnet18/results.txt
```

---

## ❌ Solución de Problemas

### Job Cancelado (Time Limit)

```bash
# Aumentar tiempo en el script
#SBATCH --time=48:00:00
```

### Out of Memory

```bash
# Reducir batch size en config
# O aumentar memoria solicitada
#SBATCH --mem=64G
```

### Error de Importación

```bash
# Verificar instalación
python -c "import openood; print(openood.__version__)"

# Reinstalar si es necesario
pip install -e . --force-reinstall
```

---

## 📝 Ejemplo Completo

```bash
# 1. Clonar y preparar
git clone git@github.com:Isega24/OpenOOD.git
cd OpenOOD
pip install -e .

# 2. Enviar experimento
sbatch scripts/slurm/stoodx_cifar10.slurm

# 3. Monitorear
watch squeue -u $USER

# 4. Ver resultados
tail -f results/logs/stoodx_cifar10_12345.out

# 5. Generar JSON leaderboard
python scripts/generate_leaderboard_json.py \
    --results-dir results/stoodx/cifar10_resnet18 \
    --dataset cifar10 \
    --model resnet18

# 6. Verificar JSON
cat results/stoodx/cifar10_resnet18/leaderboard_results.json
```

---

## 🔗 Referencias

- **OpenOOD Leaderboard:** https://zjysteven.github.io/OpenOOD/
- **Leaderboard Submission Guide:** https://github.com/Jingkang50/OpenOOD/wiki/Leaderboard-Submission
- **STOOD-X Paper:** https://doi.org/10.1016/j.patcog.2026.113254

---

*Última actualización: 22 de abril de 2026*

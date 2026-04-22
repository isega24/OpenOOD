# 🚀 Uso de STOOD-X en OpenOOD

## ¡STOOD-X ya está integrado oficialmente en OpenOOD!

Puedes usar STOOD-X como cualquier otra metodología de detección OOD (MSP, VIM, ReAct, etc.).

---

## 📋 Uso Rápido

### 1. Línea de comandos

```bash
cd trabajo/github/openood

# CIFAR-10 con ResNet-18
python main.py configs/cifar10/resnet18/stoodx.py

# ImageNet con ViT
python main.py configs/imagenet/vit/stoodx.py
```

### 2. Desde Python (Evaluation API)

```python
from openood.evaluation_api import Evaluator
from openood.postprocessors import STOODXPostprocessor

# Crear evaluator
evaluator = Evaluator(
    dataset_name='cifar10',
    model_name='resnet18',
    postprocessor='stoodx',  # ← Llamar por nombre
)

# Evaluar
results = evaluator.evaluate()
```

### 3. Configuración Personalizada

Crea tu propio config `configs/tu_dataset/tu_modelo/stoodx.py`:

```python
dataset = dict(name='cifar10')
model = dict(name='resnet18_32x32')

postprocessor = dict(
    name='stoodx',
    k_neighbors=500,      # Vecinos para comparación
    k_NNs=50,             # Vecinos para test Wilcoxon
    quantile=0.99,        # Selección de features (top 1%)
    feature_name='layer4', # Capa para extraer features
    intraclass=True,      # Comparar dentro de la misma clase
)

pipeline = dict(type='ood', task='postprocessor')
```

---

## ⚙️ Hiperparámetros Clave

| Parámetro | Default | Descripción |
|-----------|---------|-------------|
| `k_neighbors` | 500 | Vecinos más cercanos desde el set de validación |
| `k_NNs` | 50 | Vecinos usados en el test Wilcoxon-Mann-Whitney |
| `quantile` | 0.99 | Cuantil para selección de features (mantiene top 1%) |
| `distance` | 'euclidean' | Función de distancia ('euclidean' o 'cosine') |
| `feature_name` | 'layer4' | Capa de la red para extraer features |
| `intraclass` | True | Comparar solo con muestras de la misma clase |
| `whole_test` | True | Usar test completo vs pareado |

### Búsqueda Automática de Hiperparámetros (APS_mode)

```python
postprocessor = dict(
    name='stoodx',
    APS_mode=True,  # Activar búsqueda automática
    postprocessor_sweep=dict(
        k_neighbors_list=[250, 500, 1000],
        k_NNs_list=[20, 50, 100],
        quantile_list=[0.95, 0.99, 0.999],
    ),
)
```

---

## 📊 Interpretación de Resultados

STOOD-X devuelve **p-values** del test Wilcoxon-Mann-Whitney:

- **p-value bajo (< 0.05)** → Muestra es probablemente **OOD**
- **p-value alto (≥ 0.05)** → Muestra es probablemente **in-distribution**

Las métricas estándar (AUROC, FPR95) se calculan automáticamente.

---

## 🎯 Rendimiento Esperado

| Dataset | Modelo | Near-OOD AUROC | Far-OOD AUROC |
|---------|--------|----------------|---------------|
| CIFAR-10 | ResNet-18 | ~89.5% | ~92.0% |
| CIFAR-100 | ResNet-18 | ~85% | ~90% |
| ImageNet-200 | ViT-B/16 | ~78% | ~88% |
| ImageNet-1K | ViT-B/16 | ~81.9% | ~92.2% |

*Resultados del paper: Sevillano-García et al. Pattern Recognition 2026*

---

## 🔧 Tips y Solución de Problemas

### Out of Memory
```python
# Reducir número de vecinos
postprocessor.k_neighbors = 250  # De 500 a 250
```

### Features Layer No Encontrado
```python
# Imprimir capas disponibles
for name, module in model.named_modules():
    print(name)
    
# Usar la capa apropiada para tu arquitectura
postprocessor.feature_name = 'blocks.11.norm1'  # Para ViT
```

### Lento en Inferencia
```python
# Desactivar explicabilidad (más rápido)
postprocessor.atribut = False

# El cache de features es automático después de la primera ejecución
```

### Mejor Rendimiento con Transformers
```python
# Usar distancia coseno para features de ViT
postprocessor.distance = 'cosine'
```

---

## 📁 Archivos de la Integración

```
openood/
├── configs/
│   ├── postprocessors/
│   │   └── stoodx.yml          # Config base
│   ├── cifar10/resnet18/
│   │   └── stoodx.py           # Ejemplo CIFAR-10
│   └── imagenet/vit/
│       └── stoodx.py           # Ejemplo ImageNet
├── openood/
│   └── postprocessors/
│       ├── stoodx_postprocessor.py    # Postprocesador principal
│       ├── stoodx_core.py             # Algoritmo STOOD-X
│       ├── stoodx_features.py         # Extracción de features
│       ├── featureStractor.py         # Feature extractor
│       ├── featureVisualization.py    # Visualización
│       └── __init__.py                # Registro
└── INTEGRACION_STOODX.md              # Documentación integración
```

---

## 📚 Referencia

**Paper:** STOOD-X: Explainable out-of-distribution detection via nonparametric statistical testing on large-scale datasets  
**Autores:** Iván Sevillano-García, Julián Luengo, Francisco Herrera  
**Journal:** Pattern Recognition, Vol. 177, 2026  
**DOI:** https://doi.org/10.1016/j.patcog.2026.113254  
**arXiv:** https://arxiv.org/abs/2504.02685

**BibTeX:**
```bibtex
@article{sevillano2026stoodx,
  title={STOOD-X: Explainable out-of-distribution detection via nonparametric statistical testing on large-scale datasets},
  author={Sevillano-Garc{\'i}a, Iv{\'a}n and Luengo, Juli{\'a}n and Herrera, Francisco},
  journal={Pattern Recognition},
  volume={177},
  pages={113254},
  year={2026},
  publisher={Elsevier},
  doi={10.1016/j.patcog.2026.113254}
}
```

---

## 🔗 Enlaces

- **Repositorio OpenOOD:** https://github.com/Jingkang50/OpenOOD
- **Repositorio S-STOOD-X:** https://github.com/ari-dasci/S-STOOD-X
- **Leaderboard:** https://zjysteven.github.io/OpenOOD/

---

*Integración completada el 22 de abril de 2026*

# STOOD-X Integration Guide for OpenOOD

## Overview

STOOD-X (Statistical Test for Out-Of-Distribution with Explainability) is now integrated into OpenOOD. This methodology combines:

1. **Statistical OOD Detection**: Wilcoxon-Mann-Whitney nonparametric test on feature-space distances
2. **Explainability**: Concept-based visual explanations aligned with BLUE XAI paradigm

## Installation

The STOOD-X postprocessor is included in the `openood/postprocessors/` directory. No additional installation required beyond OpenOOD dependencies.

### Required Dependencies

```bash
pip install scipy pandas numpy torch torchvision
```

## Quick Start

### 1. Configuration File

Create or modify your OpenOOD config file (e.g., `configs/your_dataset/your_model/stoodx.py`):

```python
from openood.postprocessors import STOODXPostprocessor

# Base config
config = dict(
    dataset=dict(name='cifar10'),
    model=dict(name='resnet18'),
    postprocessor=dict(
        name='stoodx',
        from 'openood.postprocessors.stoodx_postprocessor import STOODXPostprocessor',
        # STOOD-X hyperparameters
        k_neighbors=500,      # Number of neighbors for comparison
        k_NNs=50,             # Number of nearest neighbors for Wilcoxon test
        quantile=0.99,        # Feature selection quantile (top 1%)
        distance='euclidean', # Distance function: 'euclidean' or 'cosine'
        feature_name='layer4', # Feature layer to extract
        intraclass=True,      # Compare against same-class samples only
        whole_test=True,      # Use full test vs paired comparison
        atribut=False,        # Enable attribution/explainability
        partition='train',    # Data partition to use for features
    ),
)
```

### 2. Run Evaluation

```bash
# Run OOD detection with STOOD-X
python main.py configs/cifar10/resnet18/stoodx.py

# Or use the evaluation API
python -m openood.evaluation_api.evaluate configs/cifar10/resnet18/stoodx.py
```

## Hyperparameters

| Parameter | Default | Description |
|-----------|---------|-------------|
| `k_neighbors` | 500 | Number of nearest neighbors from validation set |
| `k_NNs` | 50 | Number of neighbors for Wilcoxon test |
| `quantile` | 0.99 | Feature selection quantile (keeps top features) |
| `distance` | 'euclidean' | Distance function ('euclidean' or 'cosine') |
| `feature_name` | 'layer4' | Layer name for feature extraction |
| `intraclass` | True | Compare against same-class samples |
| `whole_test` | True | Use full Wilcoxon test |
| `atribut` | False | Enable explainability features |

## How It Works

### Feature Extraction Phase

1. Load trained model
2. Extract features from training/validation data
3. Cache features for reuse (stored in `./results/features/`)

### Detection Phase

1. For each test sample:
   - Extract features
   - Find k nearest neighbors in training set
   - Compute Wilcoxon-Mann-Whitney test statistic
   - Return p-value as OOD score

2. **Interpretation**:
   - **Low p-value (< 0.05)**: Sample is likely OOD
   - **High p-value (≥ 0.05)**: Sample is likely in-distribution

## Performance Benchmarks

| Dataset | Architecture | Near-OOD AUROC | Far-OOD AUROC |
|---------|-------------|----------------|---------------|
| CIFAR-10 | ResNet18 | 89.53% | 92.01% |
| CIFAR-100 | ResNet18 | ~85% | ~90% |
| ImageNet-200 | ViT-B/16 | ~78% | ~88% |
| ImageNet-1K | ViT-B/16 | 81.95% | 92.20% |

## Citation

If you use STOOD-X in your research:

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

## Repository Structure

```
openood/
└── postprocessors/
    ├── stoodx_postprocessor.py    # Main postprocessor
    ├── stoodx_core.py             # Core STOOD-X algorithm
    ├── stoodx_features.py         # Feature extraction utilities
    └── __init__.py                # Exports
```

## Troubleshooting

### Out of Memory

Reduce `k_neighbors` or use smaller batch sizes:

```python
config.postprocessor.k_neighbors = 250  # Reduce from 500
```

### Feature Layer Not Found

Check your model architecture:

```python
# Print available layers
for name, module in model.named_modules():
    print(name)
```

### Slow Performance

- Enable feature caching (automatic after first run)
- Use GPU acceleration (automatic if CUDA available)
- Reduce `k_neighbors` for faster inference

## Contact

For issues or questions:
- GitHub: [https://github.com/ari-dasci/S-STOOD-X](https://github.com/ari-dasci/S-STOOD-X)
- Email: isevillano@ugr.es

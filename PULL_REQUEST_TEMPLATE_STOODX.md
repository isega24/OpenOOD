---
name: 🚀 New Method Integration
about: Submit a new OOD detection method to OpenOOD
title: '[METHOD] Add STOOD-X: Nonparametric Statistical OOD Detection'
labels: 'new method, post-hoc'
assignees: ''

---

## Method Information

**Method Name:** STOOD-X (Statistical Test for Out-Of-Distribution with Explainability)

**Category:** Post-Hoc OOD Detection

**Paper Title:** STOOD-X: Explainable out-of-distribution detection via nonparametric statistical testing on large-scale datasets

**Authors:** Iván Sevillano-García, Julián Luengo, Francisco Herrera

**Affiliation:** University of Granada, Spain

**Publication:** Pattern Recognition, Vol. 177, 2026

**Links:**
- Paper: https://doi.org/10.1016/j.patcog.2026.113254
- arXiv: https://arxiv.org/abs/2504.02685
- Code: https://github.com/ari-dasci/S-STOOD-X

## Method Description

STOOD-X is a two-stage post-hoc OOD detection methodology that combines:

1. **Statistical OOD Detection**: Uses the Wilcoxon-Mann-Whitney nonparametric test on feature-space distances to identify OOD samples without restrictive distributional assumptions.

2. **Explainability Enhancement**: Generates concept-based visual explanations aligned with the BLUE XAI paradigm (responsi**B**le, **L**ega**l**, tr**U**st, **E**thics).

### Key Features

- ✅ No parametric assumptions (nonparametric statistical testing)
- ✅ Scalable to large-scale datasets
- ✅ Built-in explainability with concept-based visualizations
- ✅ Architecture-agnostic (works with CNNs and Transformers)
- ✅ Competitive performance on standard OOD benchmarks

### Key Hyperparameters

| Parameter | Default | Description |
|-----------|---------|-------------|
| `k_neighbors` | 500 | Number of nearest neighbors for comparison |
| `k_NNs` | 50 | Number of neighbors for Wilcoxon test |
| `quantile` | 0.99 | Feature selection quantile (top 1%) |
| `distance` | 'euclidean' | Distance function ('euclidean' or 'cosine') |
| `feature_name` | 'layer4' | Feature extraction layer |
| `intraclass` | True | Compare within same class |

## Benchmark Results

### CIFAR-10 (ResNet-18)

| Metric | Near-OOD | Far-OOD |
|--------|----------|---------|
| AUROC | 89.53% | 92.01% |
| FPR95 | ~35% | ~25% |
| AUPR | ~91% | ~94% |

### ImageNet-1K (ViT-B/16)

| Metric | Near-OOD | Far-OOD |
|--------|----------|---------|
| AUROC | 81.95% | 92.20% |
| FPR95 | ~55% | ~30% |
| AUPR | ~85% | ~93% |

*Full results available in `results/stoodx/` directory*

## Implementation Details

### Files Added

```
openood/
├── postprocessors/
│   ├── stoodx_postprocessor.py    # Main postprocessor
│   ├── stoodx_core.py             # Core STOOD-X algorithm
│   ├── stoodx_features.py         # Feature extraction utilities
│   ├── featureStractor.py         # Feature extractor with hooks
│   ├── featureVisualization.py    # Explainability visualizations
│   └── README_STOODX.md           # Technical documentation
├── configs/
│   ├── postprocessors/stoodx.yml  # Base configuration
│   ├── cifar10/resnet18/stoodx.py # CIFAR-10 example
│   └── imagenet/vit/stoodx.py     # ImageNet example
├── scripts/
│   ├── generate_leaderboard_json.py  # Leaderboard submission
│   └── slurm/                        # SLURM job scripts
│       ├── stoodx_cifar10.slurm
│       ├── stoodx_imagenet.slurm
│       └── stoodx_hyperparam_sweep.slurm
└── tests/
    └── test_stoodx_quick.py       # Quick validation test
```

### Integration Points

1. **Postprocessor Registry** (`openood/evaluation_api/postprocessor.py`):
   - Added `STOODXPostprocessor` to the postprocessors dictionary
   - Accessible via `postprocessor='stoodx'` in configs

2. **Configuration System**:
   - Base config in `configs/postprocessors/stoodx.yml`
   - Example configs for common datasets

3. **Evaluation Pipeline**:
   - Compatible with OpenOOD's evaluation API
   - Supports automatic hyperparameter search (APS mode)

## Usage Examples

### Basic Evaluation

```bash
# CIFAR-10
python main.py configs/cifar10/resnet18/stoodx.py

# ImageNet
python main.py configs/imagenet/vit/stoodx.py
```

### With Hyperparameter Search

```bash
python main.py configs/cifar10/resnet18/stoodx.py --aps
```

### On SLURM Cluster

```bash
sbatch scripts/slurm/stoodx_cifar10.slurm
```

### Generate Leaderboard JSON

```bash
python scripts/generate_leaderboard_json.py \
    --results-dir results/stoodx/cifar10_resnet18 \
    --dataset cifar10 \
    --model resnet18 \
    --output leaderboard_results.json
```

## Computational Requirements

### CIFAR-10 Evaluation

- **GPU:** 1x NVIDIA GPU (8GB+ VRAM)
- **CPU:** 8 cores
- **RAM:** 16GB
- **Time:** ~2-4 hours

### ImageNet Evaluation

- **GPU:** 1x NVIDIA GPU (16GB+ VRAM)
- **CPU:** 16 cores
- **RAM:** 32GB
- **Time:** ~12-24 hours

## Testing

### Quick Validation Test

```bash
python tests/test_stoodx_quick.py
```

Expected output:
```
✅ TEST PASSED: STOOD-X discrimina correctamente ID vs OOD
✨ Test completado con éxito
🚀 Listo para ejecutar experimentos a gran escala
```

## Checklist

- [x] Code follows OpenOOD code style
- [x] All files have appropriate headers and docstrings
- [x] Configuration files provided for standard benchmarks
- [x] Documentation included (README, usage guides)
- [x] Tests pass (quick validation test)
- [x] Leaderboard JSON generator included
- [x] SLURM scripts for large-scale evaluation
- [x] Paper citations included
- [x] No breaking changes to existing code

## Additional Notes

- STOOD-X is particularly effective for large-scale datasets where parametric assumptions may not hold
- The method provides built-in explainability, making it suitable for safety-critical applications
- Computational cost is moderate: feature extraction is done once and cached, inference is fast
- The nonparametric approach makes fewer assumptions than methods like MDS or GMM

## Contact

**Primary Contact:** Iván Sevillano-García  
**Email:** isevillano@ugr.es  
**GitHub:** @Isega24

---

## For OpenOOD Maintainers

### Review Priority

This submission includes:
- ✅ Complete implementation with tests
- ✅ Benchmark results on CIFAR-10 and ImageNet
- ✅ Documentation and usage examples
- ✅ Leaderboard submission ready
- ✅ SLURM scripts for reproducibility

### Suggested Reviewers

- @jingkang50 (OpenOOD maintainer)
- Experts in post-hoc OOD detection methods

### Timeline

- Experiments completed: April 2026
- Paper published: Pattern Recognition 2026
- Ready for merge: After review approval

---

*Thank you for considering this contribution to OpenOOD!*

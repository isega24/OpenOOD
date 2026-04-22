# STOOD-X Configuration for CIFAR-10 with ResNet-18
# Usage: python main.py configs/cifar10/resnet18/stoodx.py

# =============================================================================
# DATASET CONFIGURATION
# =============================================================================
dataset = dict(
    name='cifar10',
    num_classes=10,
    image_size=32,
)

# =============================================================================
# MODEL CONFIGURATION
# =============================================================================
model = dict(
    name='resnet18_32x32',
    num_classes=10,
)

# =============================================================================
# POSTPROCESSOR CONFIGURATION - STOOD-X
# =============================================================================
postprocessor = dict(
    name='stoodx',
    # STOOD-X hyperparameters
    k_neighbors=500,      # Number of nearest neighbors for comparison
    k_NNs=50,             # Number of nearest neighbors for Wilcoxon test
    quantile=0.99,        # Feature selection quantile (top 1%)
    distance='euclidean', # Distance function: 'euclidean' or 'cosine'
    feature_name='layer4', # Feature extraction layer (ResNet-18)
    intraclass=True,      # Compare against same-class samples only
    whole_test=True,      # Use full Wilcoxon test (vs paired)
    atribut=False,        # Enable explainability features (slower)
    partition='train',    # Data partition for feature extraction
    
    # Hyperparameter search (optional)
    postprocessor_sweep=dict(
        k_neighbors_list=[250, 500, 1000],
        k_NNs_list=[20, 50, 100],
        quantile_list=[0.95, 0.99, 0.999],
    ),
)

# =============================================================================
# PIPELINE CONFIGURATION
# =============================================================================
pipeline = dict(
    type='ood',
    task='postprocessor',
)

# =============================================================================
# EVALUATION METRICS
# =============================================================================
evaluation = dict(
    metrics=['auroc', 'fpr95', 'aucpr'],
)

# =============================================================================
# NOTES
# =============================================================================
# STOOD-X uses Wilcoxon-Mann-Whitney nonparametric test for OOD detection.
# Lower p-values indicate higher likelihood of being OOD.
# 
# Reference: Sevillano-García et al. "STOOD-X: Explainable out-of-distribution 
# detection via nonparametric statistical testing on large-scale datasets"
# Pattern Recognition, 2026. https://doi.org/10.1016/j.patcog.2026.113254

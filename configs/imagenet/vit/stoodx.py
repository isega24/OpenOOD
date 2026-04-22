# STOOD-X Configuration for ImageNet-1K with ViT-B/16
# Usage: python main.py configs/imagenet/vit/stoodx.py

# =============================================================================
# DATASET CONFIGURATION
# =============================================================================
dataset = dict(
    name='imagenet',
    num_classes=1000,
    image_size=224,
)

# =============================================================================
# MODEL CONFIGURATION
# =============================================================================
model = dict(
    name='vit_b16_224',
    num_classes=1000,
)

# =============================================================================
# POSTPROCESSOR CONFIGURATION - STOOD-X
# =============================================================================
postprocessor = dict(
    name='stoodx',
    # STOOD-X hyperparameters (optimized for ImageNet)
    k_neighbors=500,       # Number of nearest neighbors
    k_NNs=50,              # Number of neighbors for Wilcoxon test
    quantile=0.99,         # Feature selection quantile
    distance='cosine',     # Cosine distance works better for ViT features
    feature_name='blocks.11.norm1',  # Last transformer block
    intraclass=True,       # Compare within same class
    whole_test=True,       # Full Wilcoxon test
    atribut=False,         # Disable for faster inference on large datasets
    partition='train',
    
    # Hyperparameter search
    postprocessor_sweep=dict(
        k_neighbors_list=[250, 500, 750],
        k_NNs_list=[30, 50, 70],
        quantile_list=[0.975, 0.99, 0.995],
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
# For ImageNet with ViT, we recommend:
# - Using cosine distance instead of euclidean
# - Extracting features from the last transformer block
# - Reducing k_neighbors if memory is limited
#
# Expected performance (from paper):
# - Near-OOD AUROC: ~81.95%
# - Far-OOD AUROC: ~92.20%

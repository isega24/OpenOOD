#!/usr/bin/env python3
"""Example script for using STOOD-X with OpenOOD.

This script demonstrates how to use the STOOD-X postprocessor
for out-of-distribution detection.

Usage:
    python examples/stoodx_example.py
"""

import torch
from torchvision import models, transforms
from torch.utils.data import DataLoader, TensorDataset

# Import STOOD-X postprocessor
from openood.postprocessors import STOODXPostprocessor


def create_mock_config():
    """Create a mock configuration object for testing."""
    class MockConfig:
        def __init__(self):
            self.name = 'cifar10'
            self.postprocessor = type('obj', (object,), {
                'k_neighbors': 500,
                'k_NNs': 50,
                'quantile': 0.99,
                'distance': 'euclidean',
                'feature_name': 'layer4',
                'intraclass': True,
                'whole_test': True,
                'atribut': False,
                'partition': 'train',
            })()
            self.model = type('obj', (object,), {'name': 'resnet18'})()
            self.dataset = type('obj', (object,), {'name': 'cifar10'})()
    return MockConfig()


def main():
    print("🔬 STOOD-X Example for OpenOOD")
    print("=" * 50)
    
    # Load a pretrained model
    print("\n📦 Loading ResNet18 model...")
    model = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
    model.eval()
    
    # Create mock config
    config = create_mock_config()
    
    # Initialize STOOD-X postprocessor
    print("⚙️  Initializing STOOD-X postprocessor...")
    postprocessor = STOODXPostprocessor(config)
    
    # Create mock data loaders
    print("📊 Creating mock data loaders...")
    # In real usage, these would be your actual data loaders
    # For this example, we'll use random tensors
    train_data = torch.randn(100, 3, 224, 224)
    train_labels = torch.randint(0, 10, (100,))
    train_dataset = TensorDataset(train_data, train_labels)
    train_loader = DataLoader(train_dataset, batch_size=32)
    
    id_loader_dict = {'train': train_loader}
    ood_loader_dict = {}
    
    # Setup: extract features from training data
    print("🔍 Extracting features from training data...")
    postprocessor.setup(model, id_loader_dict, ood_loader_dict)
    print(f"✅ Extracted {postprocessor.oodTest.feats.shape[0]} feature vectors")
    
    # Test with sample data
    print("\n🧪 Testing OOD detection...")
    test_sample = torch.randn(1, 3, 224, 224)
    
    result = postprocessor.oodTest.test(test_sample, intraclass=True)
    p_value = result["p_value"].mean()
    
    print(f"📈 Mean p-value: {p_value:.4f}")
    
    if p_value < 0.05:
        print("⚠️  Sample classified as OOD (p < 0.05)")
    else:
        print("✓ Sample classified as in-distribution (p ≥ 0.05)")
    
    print("\n✨ Example completed successfully!")
    print("\n💡 Next steps:")
    print("   1. Configure your dataset in configs/")
    print("   2. Run: python main.py configs/your_config/stoodx.py")
    print("   3. Check results in results/ directory")


if __name__ == '__main__':
    main()

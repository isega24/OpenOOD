"""Feature extraction module for STOOD-X.

Provides FeatureStractor class for extracting features and attributions
from neural network models.
"""

import torch
import torch.nn as nn


class FeatureStractor(nn.Module):
    """Feature Extractor for STOOD-X.
    
    Extracts feature activations from a specific layer of a model.
    Optionally supports attribution-based feature extraction.
    
    Args:
        model: The neural network model
        device: Device to run the model on
        feature_name: Name of the layer to extract features from
        atribut: Whether to use attribution-based extraction (default: False)
        relative: Whether to normalize features relatively (default: True)
    """
    
    def __init__(self, model: nn.Module, device: torch.device, 
                 feature_name: str, atribut: bool = False, 
                 relative: bool = True):
        super(FeatureStractor, self).__init__()
        self.model = model.to(device)
        self.feature_name = feature_name
        self.device = device
        self.atribut = atribut
        self.relative = relative
        
        # Hook for capturing feature activations
        self.feature_hook = None
        self.captured_activation = None
        
    def _register_hook(self):
        """Register hook to capture feature activations."""
        def hook(module, input, output):
            self.captured_activation = output
        
        # Get the target layer
        layer = self._get_layer_by_name()
        if layer is not None:
            self.feature_hook = layer.register_forward_hook(hook)
    
    def _get_layer_by_name(self):
        """Get layer object by name."""
        layers = dict(self.model.named_modules())
        return layers.get(self.feature_name, None)
    
    def _capture_features(self, x: torch.Tensor) -> torch.Tensor:
        """Capture features using forward hook.
        
        Args:
            x: Input tensor
            
        Returns:
            Captured feature activations
        """
        self.captured_activation = None
        self._register_hook()
        
        with torch.no_grad():
            _ = self.model(x)
        
        if self.feature_hook:
            self.feature_hook.remove()
        
        if self.captured_activation is None:
            raise ValueError(f"Could not capture features from layer '{self.feature_name}'")
        
        return self.captured_activation
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass through the model.
        
        Args:
            x: Input tensor
            
        Returns:
            Model predictions
        """
        return self.model(x)
    
    def features(self, x: torch.Tensor) -> torch.Tensor:
        """Extract features from input.
        
        Args:
            x: Input tensor
            
        Returns:
            Extracted features
        """
        activations = self._capture_features(x)
        
        # Handle different layer types
        if isinstance(activations, tuple):
            activations = activations[0]
        
        # Flatten if needed
        if activations.dim() > 2:
            activations = activations.view(activations.size(0), -1)
        
        # Normalize if requested
        if self.relative and activations.dim() == 2:
            max_val = torch.max(torch.abs(activations), dim=1, keepdim=True)[0]
            max_val = torch.clamp(max_val, min=1e-8)
            activations = activations / max_val
        
        return activations
    
    def attribute(self, x: torch.Tensor) -> torch.Tensor:
        """Extract feature attributions (placeholder for future XAI integration).
        
        Note: Full attribution support requires zennit/crp integration.
        This is a simplified version that returns feature activations.
        
        Args:
            x: Input tensor
            
        Returns:
            Feature attributions
        """
        # For now, return normalized features
        # Full implementation would use zennit for relevance propagation
        return self.features(x)

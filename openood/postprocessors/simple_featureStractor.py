import torch

class SimpleFeatureStractor(torch.nn.Module):
    """Feature extractor simplificado para test rápidos.
    
    Esta versión no requiere CRP/Zennit y usa los activations directamente.
    """
    def __init__(self,
                 model: torch.nn.Module,
                 device: torch.device,
                 feature_name: str,
                 atribut: bool = False,
                 relative: bool = True):
        super(SimpleFeatureStractor, self).__init__()
        self.model = model.to(device)
        self.feature_name = feature_name
        self.device = device
        self.relative = relative
        self.atribut = atribut
        
        # Registrar hook para capturar features
        self._features = None
        self._register_hook()
    
    def _register_hook(self):
        """Registrar hook para capturar activations de la capa especificada."""
        def hook(module, input, output):
            self._features = output
        
        # Encontrar la capa
        layers = dict(self.model.named_modules())
        if self.feature_name in layers:
            layers[self.feature_name].register_forward_hook(hook)
        else:
            raise ValueError(f"Layer '{self.feature_name}' not found in model")
    
    def forward(self, x: torch.Tensor):
        """Forward pass through the model."""
        return self.model(x)
    
    def features(self, x: torch.Tensor):
        """Extract features from input."""
        self._features = None
        _ = self.model(x.to(self.device))
        
        if self._features is None:
            raise RuntimeError("Features not captured. Check layer name.")
        
        importance_matrix = self._features
        
        # Para ViT: usar solo CLS token
        if self.feature_name == "encoder" or self.feature_name == "features":
            if len(importance_matrix.shape) == 3:
                importance_matrix = importance_matrix[:, 0]
        
        # Normalizar
        if self.relative:
            max_abs = torch.max(torch.abs(importance_matrix), dim=1, keepdim=True)[0]
            max_abs = torch.clamp(max_abs, min=1e-8)
            importance_matrix = importance_matrix / max_abs
        
        return importance_matrix.flatten(start_dim=1)

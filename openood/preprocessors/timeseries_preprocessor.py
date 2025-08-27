import numpy as np
import torch
from sklearn.preprocessing import StandardScaler

class TimeSeriesPreprocessor:
    def __init__(self, normalize=True, window_size=None):
        self.normalize = normalize
        self.window_size = window_size
        self.scaler = StandardScaler() if normalize else None
        
    def setup(self, **kwargs):
        """Setup method called before processing"""
        pass
        
    def __call__(self, sequence):
        """
        Procesa una secuencia temporal
        Args:
            sequence: numpy array de forma (sequence_length, n_features)
        Returns:
            sequence procesada como tensor
        """
        # Convertir a numpy si es necesario
        if isinstance(sequence, torch.Tensor):
            sequence = sequence.numpy()
            
        # Normalizar si está configurado
        if self.normalize:
            # Reshape para normalizar por característica
            original_shape = sequence.shape
            sequence = sequence.reshape(-1, original_shape[-1])
            sequence = self.scaler.fit_transform(sequence)
            sequence = sequence.reshape(original_shape)
            
        # Aplicar ventana deslizante si está configurada
        if self.window_size is not None:
            sequence = self._sliding_windows(sequence, self.window_size)
            
        # Convertir a tensor
        return torch.FloatTensor(sequence)
    
    def _sliding_windows(self, sequence, window_size):
        """
        Crear ventanas deslizantes de la secuencia
        """
        shape = sequence.shape
        if len(shape) == 1:
            # Para secuencias univariadas
            return np.array([sequence[i:i+window_size] 
                           for i in range(len(sequence)-window_size+1)])
        else:
            # Para secuencias multivariadas
            return np.array([sequence[i:i+window_size, :] 
                           for i in range(len(sequence)-window_size+1)])

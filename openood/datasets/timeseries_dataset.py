import numpy as np
import torch
from .base_dataset import BaseDataset

class TimeSeriesDataset(BaseDataset):
    def __init__(self,
                 name,
                 data_path,
                 num_classes,
                 preprocessor,
                 data_aux_preprocessor=None,
                 sequence_length=None,
                 **kwargs):
        super(TimeSeriesDataset, self).__init__(**kwargs)
        
        self.name = name
        self.data_path = data_path
        self.num_classes = num_classes
        self.preprocessor = preprocessor
        self.transform_data = preprocessor
        self.transform_aux_data = data_aux_preprocessor
        self.sequence_length = sequence_length
        
        # Cargar los datos
        # Asumimos que los datos están en formato numpy
        # con forma (n_samples, sequence_length, n_features)
        self.data = np.load(data_path)
        if 'labels.npy' in data_path:
            # Cargar etiquetas y convertirlas a enteros
            self.labels = np.load(data_path.replace('data.npy', 'labels.npy')).astype(np.int64)
        else:
            self.labels = np.zeros(len(self.data), dtype=np.int64)

    def __len__(self):
        return len(self.data)

    def getitem(self, index):
        sample = dict()
        
        # Obtener la secuencia temporal
        sequence = self.data[index]
        label = self.labels[index]
        
        # Aplicar preprocesamiento si existe
        if self.transform_data:
            sequence = self.transform_data(sequence)
        
        # Convertir a tensor si no lo es y asegurar la forma correcta
        if not isinstance(sequence, torch.Tensor):
            sequence = torch.FloatTensor(sequence)
        
        # Asegurar que la secuencia tiene la forma correcta (sequence_length, n_features)
        if len(sequence.shape) == 3:  # Si tiene forma (1, sequence_length, features)
            sequence = sequence.squeeze(0)
        elif len(sequence.shape) > 3:
            raise ValueError(f"Unexpected sequence shape: {sequence.shape}")
        
        sample['data'] = sequence
        # Asegurarse de que la etiqueta es un entero
        label_int = int(label)
        sample['label'] = label_int
        
        # Generar etiqueta suave
        soft_label = torch.zeros(self.num_classes)
        if label_int < 0:
            soft_label.fill_(1.0 / self.num_classes)
        else:
            soft_label[label_int] = 1
        sample['soft_label'] = soft_label
        
        # Si hay transformación auxiliar
        if self.transform_aux_data:
            sample['data_aux'] = self.transform_aux_data(sequence)
            
        return sample

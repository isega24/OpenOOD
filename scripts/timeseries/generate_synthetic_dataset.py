import numpy as np
import os
from scipy import signal
import matplotlib.pyplot as plt

def create_directory_structure(base_path):
    """Crear estructura de directorios para los datasets"""
    dirs = ['train', 'val', 'test', 'test_ood']
    for dir_name in dirs:
        os.makedirs(os.path.join(base_path, dir_name), exist_ok=True)

def generate_sine_sequence(n_samples, sequence_length, n_features=3):
    """
    Genera secuencias sinusoidales con diferentes frecuencias y ruido
    """
    t = np.linspace(0, 10, sequence_length)
    sequences = []
    labels = []
    
    for _ in range(n_samples):
        # Generar secuencia multivariada con diferentes frecuencias
        sequence = np.zeros((sequence_length, n_features))
        
        # Clase 0: frecuencias bajas
        # Clase 1: frecuencias altas
        is_high_freq = np.random.choice([0, 1])
        
        for i in range(n_features):
            if is_high_freq:
                freq = np.random.uniform(2.0, 3.0)  # Frecuencias altas
                amplitude = np.random.uniform(0.8, 1.2)
            else:
                freq = np.random.uniform(0.5, 1.5)  # Frecuencias bajas
                amplitude = np.random.uniform(0.8, 1.2)
            
            # Añadir fase aleatoria
            phase = np.random.uniform(0, 2*np.pi)
            # Añadir ruido gaussiano
            noise = np.random.normal(0, 0.1, sequence_length)
            
            sequence[:, i] = amplitude * np.sin(2 * np.pi * freq * t + phase) + noise
        
        sequences.append(sequence)
        labels.append(is_high_freq)
    
    return np.array(sequences), np.array(labels)

def generate_ood_sequence(n_samples, sequence_length, n_features=3):
    """
    Genera secuencias OOD usando señales triangulares y dientes de sierra
    """
    t = np.linspace(0, 10, sequence_length)
    sequences = []
    labels = []
    
    for _ in range(n_samples):
        sequence = np.zeros((sequence_length, n_features))
        
        # Alternar entre triangular y dientes de sierra
        is_triangular = np.random.choice([0, 1])
        
        for i in range(n_features):
            freq = np.random.uniform(0.5, 2.0)
            amplitude = np.random.uniform(0.8, 1.2)
            phase = np.random.uniform(0, 2*np.pi)
            
            if is_triangular:
                # Señal triangular
                sequence[:, i] = amplitude * signal.sawtooth(2 * np.pi * freq * t + phase, width=0.5)
            else:
                # Señal dientes de sierra
                sequence[:, i] = amplitude * signal.sawtooth(2 * np.pi * freq * t + phase)
            
            # Añadir ruido gaussiano
            noise = np.random.normal(0, 0.1, sequence_length)
            sequence[:, i] += noise
        
        sequences.append(sequence)
        labels.append(is_triangular)
    
    return np.array(sequences), np.array(labels)

def plot_examples(base_path):
    """
    Genera gráficos de ejemplo de las señales generadas
    """
    # Cargar datos de ejemplo
    train_data = np.load(os.path.join(base_path, 'train/data.npy'))
    train_labels = np.load(os.path.join(base_path, 'train/labels.npy'))
    ood_data = np.load(os.path.join(base_path, 'test_ood/data.npy'))
    
    # Crear figura
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    
    # Plotear ejemplos de clase 0 (frecuencias bajas)
    idx_class0 = np.where(train_labels == 0)[0][0]
    axes[0, 0].plot(train_data[idx_class0])
    axes[0, 0].set_title('ID Clase 0 (Frecuencias Bajas)')
    
    # Plotear ejemplos de clase 1 (frecuencias altas)
    idx_class1 = np.where(train_labels == 1)[0][0]
    axes[0, 1].plot(train_data[idx_class1])
    axes[0, 1].set_title('ID Clase 1 (Frecuencias Altas)')
    
    # Plotear ejemplos OOD
    axes[1, 0].plot(ood_data[0])
    axes[1, 0].set_title('OOD (Triangular)')
    
    axes[1, 1].plot(ood_data[1])
    axes[1, 1].set_title('OOD (Dientes de Sierra)')
    
    plt.tight_layout()
    plt.savefig(os.path.join(base_path, 'examples.png'))
    plt.close()

def main():
    # Parámetros de configuración
    base_path = './data/timeseries_base'
    sequence_length = 100
    n_features = 3
    
    # Número de muestras para cada conjunto
    n_train = 1000
    n_val = 200
    n_test = 200
    n_ood = 200
    
    # Crear estructura de directorios
    create_directory_structure(base_path)
    
    # Generar datasets
    print("Generando datos de entrenamiento...")
    train_data, train_labels = generate_sine_sequence(n_train, sequence_length, n_features)
    
    print("Generando datos de validación...")
    val_data, val_labels = generate_sine_sequence(n_val, sequence_length, n_features)
    
    print("Generando datos de test...")
    test_data, test_labels = generate_sine_sequence(n_test, sequence_length, n_features)
    
    print("Generando datos OOD...")
    ood_data, ood_labels = generate_ood_sequence(n_ood, sequence_length, n_features)
    
    # Guardar datasets
    print("Guardando datasets...")
    np.save(os.path.join(base_path, 'train/data.npy'), train_data)
    np.save(os.path.join(base_path, 'train/labels.npy'), train_labels)
    
    np.save(os.path.join(base_path, 'val/data.npy'), val_data)
    np.save(os.path.join(base_path, 'val/labels.npy'), val_labels)
    
    np.save(os.path.join(base_path, 'test/data.npy'), test_data)
    np.save(os.path.join(base_path, 'test/labels.npy'), test_labels)
    
    np.save(os.path.join(base_path, 'test_ood/data.npy'), ood_data)
    np.save(os.path.join(base_path, 'test_ood/labels.npy'), ood_labels)
    
    # Generar gráficos de ejemplo
    print("Generando gráficos de ejemplo...")
    plot_examples(base_path)
    
    print("¡Dataset generado con éxito!")
    print(f"Forma de los datos:")
    print(f"Train: {train_data.shape}")
    print(f"Val: {val_data.shape}")
    print(f"Test: {test_data.shape}")
    print(f"OOD: {ood_data.shape}")

if __name__ == '__main__':
    main()

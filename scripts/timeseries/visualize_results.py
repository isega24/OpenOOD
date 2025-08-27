#!/usr/bin/env python

import argparse
import os
import numpy as np
import matplotlib.pyplot as plt
import torch
from sklearn.manifold import TSNE
from sklearn.metrics import roc_curve, precision_recall_curve

from openood.datasets.timeseries_dataset import TimeSeriesDataset
from openood.networks.lstm_net import LSTMNet
from openood.preprocessors.timeseries_preprocessor import TimeSeriesPreprocessor
from openood.utils import Config

def plot_sequences_examples(id_data, ood_data, save_path):
    """Plotea ejemplos de secuencias ID y OOD"""
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    
    # Plot ID examples
    for i in range(2):
        axes[0, i].plot(id_data[i])
        axes[0, i].set_title(f'ID Sequence Example {i+1}')
        axes[0, i].grid(True)
    
    # Plot OOD examples
    for i in range(2):
        axes[1, i].plot(ood_data[i])
        axes[1, i].set_title(f'OOD Sequence Example {i+1}')
        axes[1, i].grid(True)
    
    plt.tight_layout()
    plt.savefig(os.path.join(save_path, 'sequence_examples.png'))
    plt.close()

def plot_features_tsne(id_features, ood_features, save_path):
    """Visualiza las características extraídas usando t-SNE"""
    # Combinar características
    features = np.vstack([id_features, ood_features])
    labels = np.array([0] * len(id_features) + [1] * len(ood_features))
    
    # Aplicar t-SNE
    tsne = TSNE(n_components=2, random_state=42)
    features_2d = tsne.fit_transform(features)
    
    # Plotear resultados
    plt.figure(figsize=(10, 8))
    plt.scatter(features_2d[labels == 0, 0], features_2d[labels == 0, 1], 
                label='ID', alpha=0.6)
    plt.scatter(features_2d[labels == 1, 0], features_2d[labels == 1, 1], 
                label='OOD', alpha=0.6)
    plt.legend()
    plt.title('t-SNE visualization of features')
    plt.savefig(os.path.join(save_path, 'tsne_features.png'))
    plt.close()

def plot_detection_curves(y_true, scores, save_path):
    """Plotea curvas ROC y Precision-Recall"""
    # ROC Curve
    fpr, tpr, _ = roc_curve(y_true, scores)
    plt.figure(figsize=(10, 5))
    plt.subplot(1, 2, 1)
    plt.plot(fpr, tpr)
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title('ROC Curve')
    plt.grid(True)
    
    # Precision-Recall Curve
    precision, recall, _ = precision_recall_curve(y_true, scores)
    plt.subplot(1, 2, 2)
    plt.plot(recall, precision)
    plt.xlabel('Recall')
    plt.ylabel('Precision')
    plt.title('Precision-Recall Curve')
    plt.grid(True)
    
    plt.tight_layout()
    plt.savefig(os.path.join(save_path, 'detection_curves.png'))
    plt.close()

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config',
                       default='configs/datasets/timeseries/default.yml',
                       type=str,
                       help='config file path')
    parser.add_argument('--model_path',
                       default='best_model.pth',
                       type=str,
                       help='path to trained model')
    parser.add_argument('--output_dir',
                       default='results/timeseries',
                       type=str,
                       help='directory to save results')
    args = parser.parse_args()
    
    # Crear directorio de salida
    os.makedirs(args.output_dir, exist_ok=True)
    
    # Cargar configuración
    config = Config(args.config)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # Preparar datasets
    preprocessor = TimeSeriesPreprocessor(
        normalize=config.dataset.preprocessor.args.normalize,
        window_size=config.dataset.preprocessor.args.window_size
    )
    
    # Cargar datasets
    test_dataset = TimeSeriesDataset(
        name=config.dataset.name,
        data_path=os.path.join(config.dataset.data_dir, 'test/data.npy'),
        num_classes=config.dataset.num_classes,
        preprocessor=preprocessor
    )
    
    test_ood_dataset = TimeSeriesDataset(
        name=config.dataset.name,
        data_path=os.path.join(config.dataset.data_dir, 'test_ood/data.npy'),
        num_classes=config.dataset.num_classes,
        preprocessor=preprocessor
    )
    
    # Cargar modelo
    model = LSTMNet(
        input_size=config.net.args.input_size,
        hidden_size=config.net.args.hidden_size,
        num_layers=config.net.args.num_layers,
        num_classes=config.net.args.num_classes
    ).to(device)
    model.load_state_dict(torch.load(args.model_path))
    model.eval()
    
    # Plotear ejemplos de secuencias
    plot_sequences_examples(
        test_dataset.data[:2],
        test_ood_dataset.data[:2],
        args.output_dir
    )
    
    # Extraer características
    id_features = []
    ood_features = []
    
    with torch.no_grad():
        # Características ID
        for i in range(len(test_dataset)):
            data = test_dataset[i]['data'].unsqueeze(0).to(device)
            features = model.get_features(data).cpu().numpy()
            id_features.append(features)
        
        # Características OOD
        for i in range(len(test_ood_dataset)):
            data = test_ood_dataset[i]['data'].unsqueeze(0).to(device)
            features = model.get_features(data).cpu().numpy()
            ood_features.append(features)
    
    id_features = np.vstack(id_features)
    ood_features = np.vstack(ood_features)
    
    # Visualizar características con t-SNE
    plot_features_tsne(id_features, ood_features, args.output_dir)
    
    # Calcular puntuaciones de anomalía (distancia de Mahalanobis)
    mean = np.mean(id_features, axis=0)
    cov = np.cov(id_features.T)
    inv_covmat = np.linalg.inv(cov)
    
    def mahalanobis(x):
        diff = x - mean
        return np.sqrt(np.sum(np.dot(diff, inv_covmat) * diff, axis=1))
    
    id_scores = mahalanobis(id_features)
    ood_scores = mahalanobis(ood_features)
    
    # Preparar datos para las curvas de detección
    y_true = np.concatenate([np.zeros_like(id_scores), np.ones_like(ood_scores)])
    scores = np.concatenate([id_scores, ood_scores])
    
    # Plotear curvas de detección
    plot_detection_curves(y_true, scores, args.output_dir)
    
    # Calcular y mostrar métricas
    from sklearn.metrics import roc_auc_score, average_precision_score
    auroc = roc_auc_score(y_true, scores)
    aupr = average_precision_score(y_true, scores)
    
    print("\nResultados de la Evaluación:")
    print(f"AUROC: {auroc:.4f}")
    print(f"AUPR: {aupr:.4f}")
    
    # Guardar métricas
    with open(os.path.join(args.output_dir, 'metrics.txt'), 'w') as f:
        f.write(f"AUROC: {auroc:.4f}\n")
        f.write(f"AUPR: {aupr:.4f}\n")

if __name__ == '__main__':
    main()

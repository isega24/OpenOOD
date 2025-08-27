#!/usr/bin/env python

import argparse
import os
import numpy as np
from sklearn.metrics import roc_auc_score, precision_recall_curve, auc

import torch
from torch.utils.data import DataLoader

from openood.datasets.timeseries_dataset import TimeSeriesDataset
from openood.networks.lstm_net import LSTMNet
from openood.preprocessors.timeseries_preprocessor import TimeSeriesPreprocessor
from openood.utils import Config

def get_features(model, loader, device):
    features = []
    labels = []
    model.eval()
    with torch.no_grad():
        for batch in loader:
            data = batch['data'].to(device)
            feature = model.get_features(data)
            features.append(feature.cpu().numpy())
            labels.append(batch['label'].numpy())
    
    return np.concatenate(features), np.concatenate(labels)

def compute_scores(train_features, test_features):
    """Calcula puntuaciones de anomalía usando distancia de Mahalanobis"""
    # Calcular media y covarianza de características de entrenamiento
    mean = np.mean(train_features, axis=0)
    cov = np.cov(train_features.T)
    inv_covmat = np.linalg.inv(cov)
    
    # Calcular distancias de Mahalanobis para datos de prueba
    test_features_centered = test_features - mean
    left = np.dot(test_features_centered, inv_covmat)
    mahalanobis = np.sqrt(np.sum(left * test_features_centered, axis=1))
    
    return mahalanobis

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
    args = parser.parse_args()
    
    config = Config(args.config)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    # Cargar modelo
    model = LSTMNet(
        input_size=config.net.args.input_size,
        hidden_size=config.net.args.hidden_size,
        num_layers=config.net.args.num_layers,
        num_classes=config.net.args.num_classes
    ).to(device)
    model.load_state_dict(torch.load(args.model_path))

    # Configurar datasets
    preprocessor = TimeSeriesPreprocessor(
        normalize=config.dataset.preprocessor.args.normalize,
        window_size=config.dataset.preprocessor.args.window_size
    )

    # Dataset ID (in-distribution)
    train_id_dataset = TimeSeriesDataset(
        name=config.dataset.name,
        data_path=os.path.join(config.dataset.data_dir, 'train/data.npy'),
        num_classes=config.dataset.num_classes,
        preprocessor=preprocessor
    )

    test_id_dataset = TimeSeriesDataset(
        name=config.dataset.name,
        data_path=os.path.join(config.dataset.data_dir, 'test/data.npy'),
        num_classes=config.dataset.num_classes,
        preprocessor=preprocessor
    )

    # Dataset OOD (out-of-distribution)
    test_ood_dataset = TimeSeriesDataset(
        name=config.dataset.name,
        data_path=os.path.join(config.dataset.data_dir, 'test_ood/data.npy'),
        num_classes=config.dataset.num_classes,
        preprocessor=preprocessor
    )

    # DataLoaders
    train_loader = DataLoader(train_id_dataset, batch_size=32, shuffle=False)
    test_id_loader = DataLoader(test_id_dataset, batch_size=32, shuffle=False)
    test_ood_loader = DataLoader(test_ood_dataset, batch_size=32, shuffle=False)

    # Extraer características
    train_features, _ = get_features(model, train_loader, device)
    test_id_features, _ = get_features(model, test_id_loader, device)
    test_ood_features, _ = get_features(model, test_ood_loader, device)

    # Calcular puntuaciones de anomalía
    test_id_scores = compute_scores(train_features, test_id_features)
    test_ood_scores = compute_scores(train_features, test_ood_features)

    # Preparar etiquetas para evaluación (0: ID, 1: OOD)
    y_true = np.concatenate([np.zeros_like(test_id_scores),
                           np.ones_like(test_ood_scores)])
    y_scores = np.concatenate([test_id_scores, test_ood_scores])

    # Calcular métricas
    auroc = roc_auc_score(y_true, y_scores)
    precision, recall, _ = precision_recall_curve(y_true, y_scores)
    aupr = auc(recall, precision)

    print(f'AUROC: {auroc:.4f}')
    print(f'AUPR: {aupr:.4f}')

if __name__ == '__main__':
    main()

#!/usr/bin/env python

import argparse
import os
import numpy as np

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from openood.datasets.timeseries_dataset import TimeSeriesDataset
from openood.networks.lstm_net import LSTMNet
from openood.preprocessors.timeseries_preprocessor import TimeSeriesPreprocessor
from openood.utils import Config

def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config',
                       default='configs/datasets/timeseries/default.yml',
                       type=str,
                       help='config file path')
    args = parser.parse_args()
    return args

def main():
    args = parse_args()
    config = Config(args.config)

    # Configurar preprocessador
    preprocessor = TimeSeriesPreprocessor(
        normalize=config.dataset.preprocessor.args.normalize,
        window_size=config.dataset.preprocessor.args.window_size
    )

    # Cargar datasets
    train_dataset = TimeSeriesDataset(
        name=config.dataset.name,
        data_path=os.path.join(config.dataset.data_dir, 'train/data.npy'),
        num_classes=config.dataset.num_classes,
        preprocessor=preprocessor
    )

    val_dataset = TimeSeriesDataset(
        name=config.dataset.name,
        data_path=os.path.join(config.dataset.data_dir, 'val/data.npy'),
        num_classes=config.dataset.num_classes,
        preprocessor=preprocessor
    )

    # Crear dataloaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=32,
        shuffle=True,
        num_workers=4
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=32,
        shuffle=False,
        num_workers=4
    )

    # Inicializar modelo
    model = LSTMNet(
        input_size=config.net.args.input_size,
        hidden_size=config.net.args.hidden_size,
        num_layers=config.net.args.num_layers,
        num_classes=config.net.args.num_classes
    )

    # Configurar entrenamiento
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = model.to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=config.trainer.optimizer.lr)

    # Entrenamiento
    best_val_loss = float('inf')
    for epoch in range(config.trainer.epochs):
        model.train()
        train_loss = 0
        for batch_idx, batch in enumerate(train_loader):
            data = batch['data'].to(device)
            targets = batch['label'].to(device)

            optimizer.zero_grad()
            outputs = model(data)
            loss = criterion(outputs, targets)
            loss.backward()
            optimizer.step()

            train_loss += loss.item()

        # Validación
        model.eval()
        val_loss = 0
        correct = 0
        total = 0
        with torch.no_grad():
            for batch_idx, batch in enumerate(val_loader):
                data = batch['data'].to(device)
                targets = batch['label'].to(device)

                outputs = model(data)
                loss = criterion(outputs, targets)
                val_loss += loss.item()

                _, predicted = outputs.max(1)
                total += targets.size(0)
                correct += predicted.eq(targets).sum().item()

        # Imprimir métricas
        print(f'Epoch: {epoch}')
        print(f'Train Loss: {train_loss/len(train_loader):.4f}')
        print(f'Val Loss: {val_loss/len(val_loader):.4f}')
        print(f'Val Accuracy: {100.*correct/total:.2f}%')

        # Guardar mejor modelo
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save(model.state_dict(), 'best_model.pth')

if __name__ == '__main__':
    main()

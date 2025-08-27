import torch
import torch.nn as nn

class LSTMNet(nn.Module):
    def __init__(self, input_size, hidden_size, num_layers, num_classes):
        super(LSTMNet, self).__init__()
        
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        
        # LSTM layers
        self.lstm = nn.LSTM(input_size=input_size,
                           hidden_size=hidden_size,
                           num_layers=num_layers,
                           batch_first=True,
                           dropout=0.2 if num_layers > 1 else 0)
        
        # Attention layer
        self.attention = nn.Sequential(
            nn.Linear(hidden_size, hidden_size),
            nn.Tanh(),
            nn.Linear(hidden_size, 1)
        )
        
        # Fully connected layers
        self.fc = nn.Sequential(
            nn.Linear(hidden_size, hidden_size),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(hidden_size, num_classes)
        )

    def forward(self, x):
        # Asegurar que x tiene la forma correcta (batch_size, sequence_length, input_size)
        if len(x.shape) == 2:
            # Si x es (batch_size, sequence_length), añadir dimensión de características
            x = x.unsqueeze(-1)
        elif len(x.shape) == 3:
            # Si x es (batch_size, sequence_length, input_size), está bien
            pass
        else:
            raise ValueError(f"Input shape {x.shape} is not compatible. Expected (batch_size, sequence_length) or (batch_size, sequence_length, input_size)")
        
        # LSTM forward
        lstm_out, _ = self.lstm(x)
        # lstm_out shape: (batch_size, sequence_length, hidden_size)
        
        # Attention mechanism
        attention_weights = self.attention(lstm_out)
        attention_weights = torch.softmax(attention_weights, dim=1)
        
        # Apply attention
        context = torch.sum(attention_weights * lstm_out, dim=1)
        
        # Final classification
        out = self.fc(context)
        
        return out

    def get_features(self, x):
        """Método para extraer características para detección OOD"""
        lstm_out, _ = self.lstm(x)
        attention_weights = self.attention(lstm_out)
        attention_weights = torch.softmax(attention_weights, dim=1)
        context = torch.sum(attention_weights * lstm_out, dim=1)
        return context

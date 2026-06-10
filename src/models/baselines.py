import torch
import torch.nn as nn
from manet_secure_routing.src.models.classifier_head import ClassifierHead

class BaselineLSTM(nn.Module):
    def __init__(self, feature_dim, hidden_dim=64, dropout_prob=0.3):
        super(BaselineLSTM, self).__init__()
        self.lstm = nn.LSTM(
            input_size=feature_dim,
            hidden_size=hidden_dim,
            batch_first=True
        )
        self.classifier = ClassifierHead(
            input_dim=hidden_dim,
            dropout_prob=dropout_prob
        )
        
    def forward(self, x):
        # x: (batch_size, sequence_length, feature_dim)
        lstm_out, _ = self.lstm(x)  # (batch_size, sequence_length, hidden_dim)
        last_hidden = lstm_out[:, -1, :]  # (batch_size, hidden_dim)
        probs = self.classifier(last_hidden)
        return probs

class BaselineDNN(nn.Module):
    def __init__(self, feature_dim, sequence_length=20, hidden_dim=64, dropout_prob=0.3):
        super(BaselineDNN, self).__init__()
        input_dim = feature_dim * sequence_length
        self.fc1 = nn.Linear(input_dim, hidden_dim)
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(dropout_prob)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim // 2)
        self.fc3 = nn.Linear(hidden_dim // 2, 1)
        self.sigmoid = nn.Sigmoid()
        
    def forward(self, x):
        # x: (batch_size, sequence_length, feature_dim)
        x_flat = x.reshape(x.size(0), -1)  # Flatten sequence
        out = self.fc1(x_flat)
        out = self.relu(out)
        out = self.dropout(out)
        out = self.fc2(out)
        out = self.relu(out)
        out = self.fc3(out)
        out = self.sigmoid(out)
        return out

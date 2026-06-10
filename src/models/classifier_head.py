import torch
import torch.nn as nn

class ClassifierHead(nn.Module):
    def __init__(self, input_dim, dropout_prob=0.3):
        super(ClassifierHead, self).__init__()
        self.fc1 = nn.Linear(input_dim, input_dim // 2)
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(dropout_prob)
        self.fc2 = nn.Linear(input_dim // 2, 1)
        self.sigmoid = nn.Sigmoid()
        
    def forward(self, x):
        # Input shape: (batch_size, input_dim)
        out = self.fc1(x)
        out = self.relu(out)
        out = self.dropout(out)
        out = self.fc2(out)
        out = self.sigmoid(out)
        return out

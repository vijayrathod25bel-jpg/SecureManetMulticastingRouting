import torch
import torch.nn as nn
from manet_secure_routing.src.models.multiscale_conv import MultiScaleConv1D
from manet_secure_routing.src.models.dilated_lstm import DilatedLSTMLayer
from manet_secure_routing.src.models.classifier_head import ClassifierHead

class MDLSTM(nn.Module):
    def __init__(self, feature_dim, hidden_dim=64, conv_out_channels=16, dilation=2, dropout_prob=0.3):
        super(MDLSTM, self).__init__()
        self.multiscale_conv = MultiScaleConv1D(
            in_channels=feature_dim, 
            out_channels=conv_out_channels
        )
        
        # Concat output dim = 4 * conv_out_channels (due to kernel sizes 3, 5, 7, 9)
        self.dilated_lstm = DilatedLSTMLayer(
            input_dim=4 * conv_out_channels, 
            hidden_dim=hidden_dim, 
            dilation=dilation
        )
        
        self.classifier = ClassifierHead(
            input_dim=hidden_dim, 
            dropout_prob=dropout_prob
        )
        
    def forward(self, x):
        """
        x: (batch_size, sequence_length, feature_dim)
        """
        # 1. MultiScale Conv
        conv_out = self.multiscale_conv(x)  # (batch_size, sequence_length, 4 * conv_out_channels)
        
        # 2. Dilated LSTM
        lstm_out, _ = self.dilated_lstm(conv_out)  # (batch_size, sequence_length, hidden_dim)
        
        # 3. Use last hidden state for sequence classification
        last_hidden = lstm_out[:, -1, :]  # (batch_size, hidden_dim)
        
        # 4. Classification
        probs = self.classifier(last_hidden)  # (batch_size, 1)
        return probs

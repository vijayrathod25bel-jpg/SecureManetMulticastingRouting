import torch
import torch.nn as nn

class MultiScaleConv1D(nn.Module):
    def __init__(self, in_channels, out_channels):
        super(MultiScaleConv1D, self).__init__()
        # Four parallel convolutions with padding to keep sequence length constant (W=20)
        self.conv3 = nn.Conv1d(in_channels, out_channels, kernel_size=3, padding=1)
        self.conv5 = nn.Conv1d(in_channels, out_channels, kernel_size=5, padding=2)
        self.conv7 = nn.Conv1d(in_channels, out_channels, kernel_size=7, padding=3)
        self.conv9 = nn.Conv1d(in_channels, out_channels, kernel_size=9, padding=4)
        
        self.relu = nn.ReLU()
        
    def forward(self, x):
        # Input shape: (batch_size, sequence_length, feature_dim)
        # Conv1d expects: (batch_size, feature_dim, sequence_length)
        x = x.permute(0, 2, 1)
        
        out3 = self.relu(self.conv3(x))
        out5 = self.relu(self.conv5(x))
        out7 = self.relu(self.conv7(x))
        out9 = self.relu(self.conv9(x))
        
        # Concatenate along the channel dimension (dim=1)
        # Shape: (batch_size, 4 * out_channels, sequence_length)
        out = torch.cat([out3, out5, out7, out9], dim=1)
        
        # Restore to (batch_size, sequence_length, 4 * out_channels)
        out = out.permute(0, 2, 1)
        return out

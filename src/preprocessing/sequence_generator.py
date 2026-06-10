import numpy as np

class SequenceGenerator:
    def __init__(self, window_size=20):
        self.window_size = window_size
        
    def generate(self, X: np.ndarray, y: np.ndarray):
        """Converts tabular data [N, F] and labels [N] to sequential windows [N - W + 1, W, F] and [N - W + 1]."""
        num_samples = len(X)
        if num_samples < self.window_size:
            raise ValueError(f"Number of samples ({num_samples}) is less than sequence window size ({self.window_size})")
            
        seq_x = []
        seq_y = []
        
        for i in range(self.window_size - 1, num_samples):
            window = X[i - self.window_size + 1 : i + 1]
            seq_x.append(window)
            seq_y.append(y[i])
            
        return np.array(seq_x, dtype=np.float32), np.array(seq_y, dtype=np.float32)

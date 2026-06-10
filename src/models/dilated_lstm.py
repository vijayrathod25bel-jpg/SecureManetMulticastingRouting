import torch
import torch.nn as nn

class DilatedLSTMCell(nn.Module):
    def __init__(self, input_dim, hidden_dim):
        super(DilatedLSTMCell, self).__init__()
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        # Concatenated gate weight matrix for i, f, o, c' gates
        self.gates = nn.Linear(input_dim + hidden_dim, 4 * hidden_dim)
        
    def forward(self, x_t, h_prev, c_prev):
        """
        x_t: (batch_size, input_dim)
        h_prev: (batch_size, hidden_dim) - hidden state from t-d
        c_prev: (batch_size, hidden_dim) - cell state from t-d
        """
        combined = torch.cat([x_t, h_prev], dim=1)
        gate_outputs = self.gates(combined)  # (batch_size, 4 * hidden_dim)
        
        i_t, f_t, o_t, g_t = gate_outputs.chunk(4, dim=1)
        
        i_t = torch.sigmoid(i_t)
        f_t = torch.sigmoid(f_t)
        o_t = torch.sigmoid(o_t)
        g_t = torch.tanh(g_t)
        
        # Dilated memory update (Equation 05 & 06)
        c_t = f_t * c_prev + i_t * g_t
        h_t = o_t * torch.tanh(c_t)
        
        return h_t, c_t

class DilatedLSTMLayer(nn.Module):
    def __init__(self, input_dim, hidden_dim, dilation=2):
        super(DilatedLSTMLayer, self).__init__()
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.dilation = dilation
        self.cell = DilatedLSTMCell(input_dim, hidden_dim)
        
    def forward(self, x, init_states=None):
        """
        x: (batch_size, sequence_length, input_dim)
        """
        batch_size, seq_len, _ = x.size()
        h_states = []
        c_states = []
        
        if init_states is None:
            h_init = torch.zeros(batch_size, self.hidden_dim, device=x.device)
            c_init = torch.zeros(batch_size, self.hidden_dim, device=x.device)
        else:
            h_init, c_init = init_states
            
        for t in range(seq_len):
            x_t = x[:, t, :]
            t_dilated = t - self.dilation
            
            # Access state at t-d
            if t_dilated < 0:
                h_prev = h_init
                c_prev = c_init
            else:
                h_prev = h_states[t_dilated]
                c_prev = c_states[t_dilated]
                
            h_t, c_t = self.cell(x_t, h_prev, c_prev)
            h_states.append(h_t)
            c_states.append(c_t)
            
        out = torch.stack(h_states, dim=1)  # (batch_size, seq_len, hidden_dim)
        return out, (h_states[-1], c_states[-1])

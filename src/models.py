import torch.nn as nn

class BaselineLinear(nn.Module):
    """Logistic-regression-style baseline: one linear layer, no hidden
    layers, no nonlinearity. This is the sanity-check floor the custom
    model (added later) needs to beat."""
    def __init__(self, n_features):
        super().__init__()
        self.out = nn.Linear(n_features, 2)

    def forward(self, x):
        return self.out(x)

class CustomMLP(nn.Module):
    """MLP classifier for the flattened connectivity feature vector."""
    
    def __init__(self, n_features, hidden_size=500, dropout_rate=0.3, use_tanh=False):
        super().__init__()
        
        self.activation = nn.Tanh() if use_tanh else nn.ReLU()
        self.dropout_input = nn.Dropout(p=dropout_rate / 2)
        self.dropout = nn.Dropout(p=dropout_rate)
        self.norm1 = nn.LayerNorm(hidden_size)
        self.norm2 = nn.LayerNorm(hidden_size)

        self.h1 = nn.Linear(n_features, hidden_size)
        self.h2 = nn.Linear(hidden_size, hidden_size)
        self.out = nn.Linear(hidden_size, 2)

    def forward(self, x):
        x = self.dropout_input(x) # dropout on input
        
        x = self.h1(x)
        x = self.norm1(x)
        x = self.activation(x)

        x = self.h2(x)
        x = self.norm2(x)
        x = self.activation(x)
        x = self.dropout(x)

        x = self.out(x)
        
        return x
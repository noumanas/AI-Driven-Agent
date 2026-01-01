import torch
import torch.nn as nn

class AutoEncoder(nn.Module):
    def __init__(self, input_dim):
        super().__init__()
        # Using the bottleneck architecture suggested by the user
        # Linear(input_dim, 8) -> ReLU -> Linear(8, 3) 
        # Then Decoder: Linear(3, 8) -> ReLU -> Linear(8, input_dim)
        # bottleneck is 3 as specifically suggested for 4 inputs
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, 8),
            nn.ReLU(),
            nn.Linear(8, 3)
        )
        self.decoder = nn.Sequential(
            nn.Linear(3, 8),
            nn.ReLU(),
            nn.Linear(8, input_dim)
        )

    def forward(self, x):
        return self.decoder(self.encoder(x))
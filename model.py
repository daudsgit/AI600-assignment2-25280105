import torch
import torch.nn as nn

class ChampionMLP(nn.Module):
    def __init__(self, input_size=784, num_classes=15):
        super().__init__()
        
        self.model = nn.Sequential(
            nn.Flatten(),
            
            # Layer 1
            nn.Linear(input_size, 512), 
            nn.BatchNorm1d(512),
            nn.GELU(),
            nn.Dropout(0.2),

            # Layer 2
            nn.Linear(512, 256),
            nn.BatchNorm1d(256),
            nn.GELU(),
            nn.Dropout(0.2),

            # Layer 3
            nn.Linear(256, 128),
            nn.BatchNorm1d(128),
            nn.GELU(),
            nn.Dropout(0.1),

            # Layer 4
            nn.Linear(128, 64),
            nn.BatchNorm1d(64),
            nn.GELU(),
            
            # Output
            nn.Linear(64, num_classes)
        )

    def forward(self, x):
        return self.model(x)
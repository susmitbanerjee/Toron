from torch import nn
from toron.model.config import ModelConfig

class FeedForward(nn.Module):
    def __init__(self, config: ModelConfig):
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(config.hidden_size, config.intermediate_size), nn.GELU(),
            nn.Linear(config.intermediate_size, config.hidden_size), nn.Dropout()
        )

    def forward(self, x):
        return self.network(x)
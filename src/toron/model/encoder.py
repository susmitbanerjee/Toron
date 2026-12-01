from torch import nn
from toron.model.config import ModelConfig
from toron.model.attention import MultiHeadAttention
from toron.model.feedforward import FeedForward

class EncoderBlock(nn.Module):
    def __init__(self, config: ModelConfig):
        super().__init__()
        self.attention = MultiHeadAttention(config)
        self.feed_forward = FeedForward(config)
        self.norm1 = nn.LayerNorm(config.hidden_size)
        self.norm2 = nn.LayerNorm(config.hidden_size)
        self.dropout = nn.Dropout(config.dropout)

    def forward(self, x, attention_mask=None):
        attention_output = self.attention(x, attention_mask)
        x=self.norm1(x+self.dropout(attention_output))
        x= self.norm2(x+self.feed_forward(x))
        if attention_mask is not None:
            x= x*attention_mask.unsqueeze(-1)
        return x


class TransformerEncoder(nn.Module):
    def __init__(self, config: ModelConfig):
        super().__init__()
        self.layers = nn.ModuleList([EncoderBlock(config)
            for _ in range(config.num_layers)
        ])

    def forward(self, x, attention_mask=None):
        for layer in self.layers:
            x = layer(x, attention_mask)
        return x
from torch import nn
from toron.model.config import ModelConfig
from toron.model.embeddings import Embeddings
from toron.model.encoder import TransformerEncoder
from toron.model.heads import ClassificationHeads


class Toron(nn.Module):
    def __init__(self, config: ModelConfig, label_counts: dict[str, int]):
        super().__init__()
        self.embeddings = Embeddings(config)
        self.encoder = TransformerEncoder(config)
        self.dropout = nn.Dropout(config.dropout)
        self.heads = ClassificationHeads(config.hidden_size,label_counts)

    def pool(self, x, attention_mask):
        mask = attention_mask.unsqueeze(-1).to(x.dtype)
        summed = (x*mask).sum(dim = 1)
        count = mask.sum(dim = 1).clamp(min=1)
        return summed/ count

    def forward(self, input_ids, attention_mask):
        x = self.embeddings(input_ids)
        x = self.encoder(x, attention_mask)
        x = self.pool(x, attention_mask)
        return self.heads(self.dropout(x))
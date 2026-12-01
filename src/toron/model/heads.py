from torch import nn

class ClassificationHeads(nn.Module):
    def __init__(self, hidden_size: int, label_counts: dict[str, int]):
        super().__init__()
        self.heads = nn.ModuleDict({
            name: nn.Linear(hidden_size, count)
            for name, count in label_counts.items()
        })

    def forward(self, x):
        return {
            name: head(x)
            for name,head in self.heads.items()
        }
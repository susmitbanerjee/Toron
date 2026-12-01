import json
from pathlib import Path

import torch
from tokenizers import Tokenizer

from toron.model.config import ModelConfig
from toron.model.model import Toron


def test_model():

    tokenizer = Tokenizer.from_file(
        "../models/tokenizer/tokenizer.json"
    )

    config = ModelConfig(
        vocab_size=tokenizer.get_vocab_size(),
        pad_token_id=tokenizer.token_to_id("[PAD]")
    )

    taxonomy = Path("../datasets/taxonomy")

    label_counts = {
        name: len(json.loads(
            (taxonomy / filename).read_text()
        ))
        for name, filename in {
            "category": "categories.json",
            "component": "components.json",
            "cause": "causes.json"
        }.items()
    }

    model = Toron(config, label_counts)
    model.eval()

    encoded = tokenizer.encode(
        "Database connection refused"
    )

    input_ids = torch.tensor([encoded.ids])
    mask = torch.tensor([encoded.attention_mask])

    with torch.inference_mode():
        outputs = model(input_ids, mask)

    for name, logits in outputs.items():

        assert logits.shape == (1, label_counts[name])
        assert torch.isfinite(logits).all()

        print(name, logits.shape)

    params = sum(p.numel() for p in model.parameters())

    print("Total parameters:", params)
import torch
from toron.model.config import ModelConfig
from toron.model.encoder import TransformerEncoder


def test_encoder():
    config = ModelConfig()
    model = TransformerEncoder(config)
    model.eval()
    x = torch.randn(2, 8, config.hidden_size)
    mask = torch.tensor([
        [1, 1, 1, 1, 1, 1, 1, 1],
        [1, 1, 1, 1, 0, 0, 0, 0]
    ])
    with torch.inference_mode():
        output = model(x, mask)
        modified = x.clone()
        modified[1, 4:] = 100
        second_output = model(modified, mask)
    assert output.shape == x.shape
    assert torch.isfinite(output).all()
    assert torch.count_nonzero(output[1, 4:]) == 0
    torch.testing.assert_close(output[1, :4],second_output[1, :4])
    print("Shape:", output.shape)
    print("Parameters:", sum(p.numel() for p in model.parameters()))
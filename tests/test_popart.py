import numpy as np
import pytest
import torch

from onpolicy.algorithms.utils.popart import PopArt


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_popart_preserves_predictions_and_optimizer_references(dtype):
    original = torch.get_default_dtype()
    try:
        torch.set_default_dtype(dtype)
        head = PopArt(3, 2, beta=0.5)
    finally:
        torch.set_default_dtype(original)

    assert set(head.state_dict()) == {
        "weight", "bias", "mean", "mean_sq", "stddev", "debiasing_term"
    }
    optimizer = torch.optim.SGD(head.parameters(), lr=0.1)
    features = torch.eye(3)
    with torch.no_grad():
        before = head.denormalize(head(features))
        for targets in ([[1., 2.], [3., 8.]], [[-1., 3.], [4., 6.]]):
            head.update(torch.tensor(targets))
            np.testing.assert_allclose(head.denormalize(head(features)), before, atol=1e-6)

    weight = head.weight.detach().clone()
    head(features).sum().backward()
    optimizer.step()
    torch.testing.assert_close(head.weight, weight - 0.1)
    restored = PopArt(3, 2)
    restored.load_state_dict(head.state_dict())
    torch.testing.assert_close(restored(features), head(features))

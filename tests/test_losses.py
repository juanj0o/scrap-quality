import pytest

torch = pytest.importorskip("torch")

from scrap_quality.train import FocalLoss, build_loss


@pytest.fixture
def batch():
    generator = torch.Generator().manual_seed(0)
    logits = torch.randn(16, 9, generator=generator)
    target = torch.randint(0, 9, (16,), generator=generator)
    return logits, target


@pytest.mark.parametrize("use_weights", [False, True])
def test_gamma_zero_is_cross_entropy(batch, use_weights):
    logits, target = batch
    weights = torch.linspace(0.5, 2.0, 9) if use_weights else None
    focal = FocalLoss(gamma=0.0, weight=weights)(logits, target)
    ce = torch.nn.CrossEntropyLoss(weight=weights)(logits, target)
    assert torch.allclose(focal, ce, atol=1e-6)


def test_matches_formula_on_one_example():
    logits = torch.tensor([[2.0, 0.5, -1.0]])
    p_t = torch.softmax(logits, dim=1)[0, 0]
    expected = -(1 - p_t) ** 2 * torch.log(p_t)
    assert torch.allclose(FocalLoss(gamma=2.0)(logits, torch.tensor([0])), expected)


def test_downweights_easy_examples_more_than_hard_ones():
    easy = torch.tensor([[6.0, 0.0, 0.0]])  # p_t cercano a 1
    hard = torch.tensor([[0.0, 0.0, 0.0]])  # p_t = 1/3
    target = torch.tensor([0])
    ce, focal = torch.nn.CrossEntropyLoss(), FocalLoss(gamma=2.0)
    assert focal(easy, target) / ce(easy, target) < focal(hard, target) / ce(hard, target)
    assert focal(easy, target) < ce(easy, target)


def test_gradients_are_finite_for_confident_predictions():
    logits = torch.tensor([[50.0, -50.0, 0.0]], requires_grad=True)
    FocalLoss(gamma=2.0)(logits, torch.tensor([0])).backward()
    assert torch.isfinite(logits.grad).all()


def test_build_loss_and_device_move():
    weights = torch.ones(9)
    loss = build_loss("focal", weights, gamma=1.5)
    assert isinstance(loss, FocalLoss) and loss.gamma == 1.5
    assert "weight" in dict(loss.named_buffers())  # .to(device) mueve también los pesos
    with pytest.raises(ValueError):
        build_loss("nope", None)
    with pytest.raises(ValueError):
        FocalLoss(gamma=-1)

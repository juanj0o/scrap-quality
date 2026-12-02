import pytest

torch = pytest.importorskip("torch")

from scrap_quality.models import build_model


@pytest.mark.parametrize("name", ["preact_resnet18", "resnet18"])
def test_models_output_one_logit_per_class(name):
    model = build_model(name, num_classes=9)
    assert model(torch.randn(2, 3, 64, 64)).shape == (2, 9)

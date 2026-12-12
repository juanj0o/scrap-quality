import pytest

torch = pytest.importorskip("torch")

from scrap_quality.models import MODELS, build_model


@pytest.mark.parametrize("name", sorted(set(MODELS) - {"vit_b_16"}))  # vit_b_16 necesita 224
def test_models_output_one_logit_per_class(name):
    model = build_model(name, num_classes=9)
    assert model(torch.randn(2, 3, 64, 64)).shape == (2, 9)


def test_mini_convnext_ends_in_8x8_like_resnet_and_is_much_smaller():
    model = build_model("mini_convnext", num_classes=9)
    features = model.stages(model.stem(torch.randn(1, 3, 256, 256)))
    assert features.shape == (1, 256, 8, 8)
    params = sum(p.numel() for p in model.parameters())
    resnet = sum(p.numel() for p in build_model("resnet18", num_classes=9).parameters())
    assert params < resnet / 4


def test_mini_convnext_can_fit_a_tiny_batch():
    torch.manual_seed(0)
    model = build_model("mini_convnext", num_classes=9)
    x, y = torch.randn(8, 3, 64, 64), torch.arange(8) % 9
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    losses = []
    for _ in range(60):
        loss = torch.nn.functional.cross_entropy(model(x), y)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        losses.append(loss.item())
    assert losses[-1] < 0.1 * losses[0]


def test_mini_convnext_is_torchvision_convnext_without_layer_scale():
    # con los mismos pesos y layer scale fijo en 1, la ConvNeXt de torchvision da las mismas salidas
    from torchvision.models.convnext import CNBlockConfig, ConvNeXt

    torch.manual_seed(0)
    ours = build_model("mini_convnext", num_classes=9).eval()
    stages = [CNBlockConfig(32, 64, 2), CNBlockConfig(64, 128, 2), CNBlockConfig(128, 256, 6),
              CNBlockConfig(256, None, 2)]
    reference = ConvNeXt(stages, layer_scale=1.0, num_classes=9).eval()
    reference_params = [p for name, p in reference.named_parameters() if "layer_scale" not in name]
    with torch.no_grad():
        for a, b in zip(ours.parameters(), reference_params, strict=True):
            b.copy_(a.reshape(b.shape))
        x = torch.randn(2, 3, 64, 64)
        assert torch.allclose(ours(x), reference(x), atol=1e-5)

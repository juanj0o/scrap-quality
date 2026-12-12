import pytest

torch = pytest.importorskip("torch")

from torch.utils.data import DataLoader, TensorDataset

from scrap_quality.models import MODELS, NO_PRETRAINED, build_model, head_module, set_backbone_trainable
from scrap_quality.train import main, make_optimizer, run_epoch


def tiny_loader(n=8):
    x = torch.randn(n, 3, 64, 64)
    y = torch.randint(0, 9, (n,))
    return DataLoader(TensorDataset(x, y, torch.arange(n)), batch_size=4)


@pytest.mark.parametrize("name", ["preact_resnet18", "resnet18", "convnext_tiny", "regnet_y_400mf"])
def test_frozen_backbone_trains_only_the_head(name):
    model = build_model(name, num_classes=9)
    set_backbone_trainable(model, False)
    trainable = [n for n, p in model.named_parameters() if p.requires_grad]
    head = {f"{model.head_path}.{n}" for n, _ in head_module(model).named_parameters()}
    assert set(trainable) == head


def test_frozen_epoch_keeps_backbone_and_batchnorm_statistics_unchanged():
    model = build_model("resnet18", num_classes=9)
    set_backbone_trainable(model, False)
    before = {k: v.clone() for k, v in model.state_dict().items()}
    optimizer = make_optimizer(model, "adam", 1e-2, 0.0)
    run_epoch(model, tiny_loader(), torch.nn.CrossEntropyLoss(), torch.device("cpu"), optimizer, frozen=True)
    after = model.state_dict()
    changed = {k for k in before if not torch.equal(before[k], after[k])}
    assert changed == {"fc.weight", "fc.bias"}


def test_unfreezing_makes_every_parameter_trainable_again():
    model = build_model("resnet18", num_classes=9)
    set_backbone_trainable(model, False)
    set_backbone_trainable(model, True)
    assert all(p.requires_grad for p in model.parameters())


def test_frozen_epochs_require_pretrained_weights():
    with pytest.raises(SystemExit):
        main(["--run-id", "x", "--frozen-epochs", "3"])


@pytest.mark.parametrize("name", sorted(MODELS))
def test_every_model_exposes_a_linear_head_with_one_output_per_class(name):
    head = head_module(build_model(name, num_classes=9))
    assert isinstance(head, torch.nn.Linear) and head.out_features == 9


@pytest.mark.parametrize("name", sorted(NO_PRETRAINED))
def test_models_without_imagenet_weights_reject_pretrained(name):
    with pytest.raises(ValueError):
        build_model(name, num_classes=9, pretrained=True)


def test_adamw_decouples_weight_decay():
    model = build_model("resnet18", num_classes=9)
    optimizer = make_optimizer(model, "adamw", 1e-3, 0.05)
    assert isinstance(optimizer, torch.optim.AdamW) and optimizer.defaults["weight_decay"] == 0.05

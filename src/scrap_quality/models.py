"""Registro de modelos. Para sumar uno nuevo, agregar una función a MODELS que reciba
(num_classes, pretrained) y devuelva un nn.Module cuya salida sean logits, con el atributo
head_path apuntando a la capa de clasificación (la que se entrena cuando la red base está congelada)."""

import torch.nn as nn
import torch.nn.functional as F
import torchvision


class PreActBlock(nn.Module):
    """Bloque residual con preactivación (He et al. 2016, Identity Mappings)."""

    def __init__(self, in_planes: int, planes: int, stride: int = 1):
        super().__init__()
        self.bn1 = nn.BatchNorm2d(in_planes)
        self.conv1 = nn.Conv2d(in_planes, planes, 3, stride, 1, bias=False)
        self.bn2 = nn.BatchNorm2d(planes)
        self.conv2 = nn.Conv2d(planes, planes, 3, 1, 1, bias=False)
        self.shortcut = None
        if stride != 1 or in_planes != planes:
            self.shortcut = nn.Conv2d(in_planes, planes, 1, stride, bias=False)

    def forward(self, x):
        out = F.relu(self.bn1(x))
        shortcut = self.shortcut(out) if self.shortcut is not None else x
        out = self.conv1(out)
        out = self.conv2(F.relu(self.bn2(out)))
        return out + shortcut


class PreActResNet18(nn.Module):
    """stem="imagenet": conv 7x7 con stride 2 y maxpool. stem="cifar": conv 3x3 sin reducir
    (unas 16 veces más cómputo a 256 px). El artículo no aclara cuál usó."""

    def __init__(self, num_classes: int, stem: str = "imagenet"):
        super().__init__()
        if stem == "imagenet":
            self.stem = nn.Sequential(nn.Conv2d(3, 64, 7, 2, 3, bias=False), nn.MaxPool2d(3, 2, 1))
        else:
            self.stem = nn.Conv2d(3, 64, 3, 1, 1, bias=False)
        layers, in_planes = [], 64
        for planes, stride in ((64, 1), (128, 2), (256, 2), (512, 2)):
            layers += [PreActBlock(in_planes, planes, stride), PreActBlock(planes, planes, 1)]
            in_planes = planes
        self.layers = nn.Sequential(*layers)
        self.bn = nn.BatchNorm2d(512)
        self.fc = nn.Linear(512, num_classes)
        self.head_path = "fc"

    def forward(self, x):
        out = self.layers(self.stem(x))
        out = F.adaptive_avg_pool2d(F.relu(self.bn(out)), 1).flatten(1)
        return self.fc(out)


class TextureCNN(nn.Module):
    """CNN del TP para clasificar recortes RGB de chatarra desde cero."""

    def __init__(self, num_classes: int):
        super().__init__()
        blocks = []
        in_channels = 3
        for out_channels in (32, 64, 128, 256):
            blocks.append(nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
                nn.BatchNorm2d(out_channels),
                nn.ReLU(),
                nn.MaxPool2d(2),
            ))
            in_channels = out_channels

        self.features = nn.Sequential(*blocks)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.dropout = nn.Dropout(p=0.3)
        self.fc = nn.Linear(256, num_classes)
        self.head_path = "fc"

    def forward(self, x):
        x = self.features(x)
        x = self.pool(x).flatten(1)
        return self.fc(self.dropout(x))


def torchvision_model(name: str, head_path: str):
    """Modelo de torchvision con la última capa reemplazada por una de num_classes salidas."""

    def build(num_classes: int, pretrained: bool) -> nn.Module:
        model = torchvision.models.get_model(name, weights="DEFAULT" if pretrained else None)
        parent = model
        *path, last = head_path.split(".")
        for attr in path:
            parent = getattr(parent, attr)
        old = parent[int(last)] if last.isdigit() else getattr(parent, last)
        new = nn.Linear(old.in_features, num_classes)
        if last.isdigit():
            parent[int(last)] = new
        else:
            setattr(parent, last, new)
        model.head_path = head_path
        return model

    return build


MODELS = {
    "texture_cnn": lambda n, pretrained: TextureCNN(n),
    "preact_resnet18": lambda n, pretrained: PreActResNet18(n, "imagenet"),
    "preact_resnet18_cifar": lambda n, pretrained: PreActResNet18(n, "cifar"),
    "resnet18": torchvision_model("resnet18", "fc"),
    "resnet50": torchvision_model("resnet50", "fc"),
    "convnext_tiny": torchvision_model("convnext_tiny", "classifier.2"),
    "efficientnet_b0": torchvision_model("efficientnet_b0", "classifier.1"),
    "vit_b_16": torchvision_model("vit_b_16", "heads.head"),  # requiere --img-size 224
}


# modelos que solo se entrenan desde cero: no tienen pesos de ImageNet
NO_PRETRAINED = {"preact_resnet18", "preact_resnet18_cifar", "texture_cnn"}


def build_model(name: str, num_classes: int, pretrained: bool = False) -> nn.Module:
    if name not in MODELS:
        raise ValueError(f"modelo desconocido {name!r}; opciones: {sorted(MODELS)}")
    if pretrained and name in NO_PRETRAINED:
        raise ValueError(f"{name!r} no tiene pesos preentrenados: se entrena desde cero, sin --pretrained")
    return MODELS[name](num_classes, pretrained)


def head_module(model: nn.Module) -> nn.Module:
    """La capa de clasificación del modelo, según su head_path ('classifier.2' -> model.classifier[2])."""
    module = model
    for part in model.head_path.split("."):
        module = module[int(part)] if part.isdigit() else getattr(module, part)
    return module


def set_backbone_trainable(model: nn.Module, trainable: bool) -> None:
    """Congela o descongela todo salvo la capa de clasificación, que siempre se entrena."""
    for p in model.parameters():
        p.requires_grad = trainable
    for p in head_module(model).parameters():
        p.requires_grad = True


def train_head_only(model: nn.Module) -> None:
    """Modo de entrenamiento con la red base congelada: la red base queda en modo evaluación
    (BatchNorm usa sus estadísticas de ImageNet y no las actualiza, dropout apagado) y solo la
    capa de clasificación queda en modo entrenamiento."""
    model.eval()
    head_module(model).train()

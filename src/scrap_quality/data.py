"""Dataset de DOES a partir de los manifiestos, leyendo del ZIP o de la carpeta descomprimida."""

import csv
import io
import random
import zipfile
from collections import defaultdict
from pathlib import Path

import torch
from PIL import Image
from torch.utils.data import Dataset

GRADES = ["E1", "E2", "E3", "E5H", "E6", "E8", "E40", "EHRB"]
LABELS_WITH_BG = ["BG", *GRADES]


def read_manifest(path: str, split: str, labels: list[str], max_per_class: int | None = None,
                  seed: int = 0) -> list[dict]:
    """Filas de un split cuyas clases están en labels. max_per_class sirve para pruebas rápidas."""
    with open(path, encoding="utf-8") as handle:
        rows = [r for r in csv.DictReader(handle) if r["split"] == split and r["grade"] in labels]
    if max_per_class:
        by_grade = defaultdict(list)
        for row in rows:
            by_grade[row["grade"]].append(row)
        rng = random.Random(seed)
        rows = []
        for grade in sorted(by_grade):
            group = by_grade[grade]
            rng.shuffle(group)
            rows += group[:max_per_class]
    return rows


class DOESDataset(Dataset):
    """Devuelve (imagen, índice de clase, índice de fila) para recuperar el sample_id después."""

    def __init__(self, rows: list[dict], data_path: str, labels: list[str], transform):
        self.rows = rows
        self.data_path = Path(data_path)
        self.class_index = {label: i for i, label in enumerate(labels)}
        self.transform = transform
        self._zip = None  # cada worker abre su propio handle

    def __len__(self) -> int:
        return len(self.rows)

    def load(self, relative_path: str) -> Image.Image:
        if self.data_path.suffix == ".zip":
            if self._zip is None:
                self._zip = zipfile.ZipFile(self.data_path)
            return Image.open(io.BytesIO(self._zip.read(relative_path)))
        # carpeta descomprimida: data_path es la carpeta que contiene DOES/
        return Image.open(self.data_path / relative_path)

    def __getitem__(self, i: int):
        row = self.rows[i]
        image = self.load(row["relative_path"]).convert("RGB")
        return self.transform(image), self.class_index[row["grade"]], i

    def targets(self) -> list[int]:
        return [self.class_index[r["grade"]] for r in self.rows]


class RandomRot90:
    """Rotación aleatoria en múltiplos de 90 grados (la chatarra no tiene orientación fija)."""

    def __call__(self, image: torch.Tensor) -> torch.Tensor:
        return torch.rot90(image, random.randint(0, 3), dims=(1, 2))


def channel_stats(dataset: DOESDataset, n: int = 2000, seed: int = 0) -> tuple[list[float], list[float]]:
    """Media y desvío por canal sobre una muestra del entrenamiento (imágenes en [0, 1])."""
    from torchvision.transforms import functional as TF

    rng = random.Random(seed)
    idx = rng.sample(range(len(dataset)), min(n, len(dataset)))
    total = torch.zeros(3)
    total_sq = torch.zeros(3)
    pixels = 0
    for i in idx:
        x = TF.to_tensor(dataset.load(dataset.rows[i]["relative_path"]).convert("RGB"))
        total += x.sum(dim=(1, 2))
        total_sq += (x ** 2).sum(dim=(1, 2))
        pixels += x.shape[1] * x.shape[2]
    mean = total / pixels
    std = (total_sq / pixels - mean ** 2).sqrt()
    return mean.tolist(), std.tolist()

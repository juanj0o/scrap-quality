"""Evaluación con test-time augmentation (TTA) de una corrida ya entrenada, sin volver a entrenar.

Uso:
    python -m scrap_quality.tta experiments/<run_id>

Cada recorte se evalúa en sus 8 simetrías (giros de 0, 90, 180 y 270 grados, con y sin espejo) y
se promedian las probabilidades. La chatarra vista desde arriba no tiene orientación, así que las
8 versiones son igual de válidas y promediarlas reduce la varianza de la predicción. En la misma
pasada se guarda la predicción sin TTA (la versión original), así la comparación es sobre los
mismos recortes y el mismo modelo.

Deja experiments/<run_id>/tta/ con config.json, metrics.json y predictions.csv en el formato de
train.py: python -m scrap_quality.aggregate experiments/<run_id>/tta da la predicción por foto.
metrics.json incluye, por split, las métricas con y sin TTA y cuántos recortes pasan de error a
acierto y de acierto a error.
"""

import argparse
import json
import shutil
from pathlib import Path

import numpy as np
import torch
from torchvision import transforms

from scrap_quality.data import DOESDataset, read_manifest
from scrap_quality.models import build_model
from scrap_quality.train import pick_device, summarize, write_predictions


def dihedral_views(x: torch.Tensor) -> list[torch.Tensor]:
    """Las 8 simetrías de un lote (N, C, H, W): 4 giros de 90 grados, con y sin espejo horizontal."""
    views = []
    for flipped in (x, torch.flip(x, dims=(3,))):
        views += [torch.rot90(flipped, k, dims=(2, 3)) for k in range(4)]
    return views


@torch.no_grad()
def predict(model, loader, device) -> tuple[list[int], list[int], np.ndarray, np.ndarray]:
    """Índices de fila, etiquetas, probabilidades sin TTA y probabilidades promediando las 8 vistas."""
    model.eval()
    rows, targets, plain, averaged = [], [], [], []
    for x, y, idx in loader:
        views = [torch.softmax(model(v.to(device)), dim=1).float().cpu() for v in dihedral_views(x)]
        plain.append(views[0])
        averaged.append(torch.stack(views).mean(dim=0))
        rows += idx.tolist()
        targets += y.tolist()
    return rows, targets, torch.cat(plain).numpy(), torch.cat(averaged).numpy()


def tta(run_dir: str, data: str | None = None, manifest: str | None = None, device: str = "auto",
        batch_size: int = 64, workers: int = 2, splits: tuple[str, ...] = ("val", "test")) -> Path:
    run = Path(run_dir)
    config = json.loads((run / "config.json").read_text(encoding="utf-8"))
    labels = config["labels"]
    dev = pick_device(device)
    model = build_model(config["model"], len(labels), pretrained=False)
    model.load_state_dict(torch.load(run / "best.pt", map_location=dev, weights_only=True))
    model.to(dev)

    tf = transforms.Compose([transforms.Resize(config["img_size"]), transforms.ToTensor(),
                             transforms.Normalize(config["normalization"]["mean"], config["normalization"]["std"])])
    datasets, outputs = {}, {}
    metrics = {"run_id": f"{config['run_id']}-tta", "unit": "tile", "labels": labels,
               "best_epoch": json.loads((run / "metrics.json").read_text(encoding="utf-8")).get("best_epoch"),
               "tta": "8 simetrías (4 giros x espejo), promedio de probabilidades"}
    for split in splits:
        rows = read_manifest(manifest or config["manifest"], split, labels)
        datasets[split] = DOESDataset(rows, data or config["data"], labels, tf)
        loader = torch.utils.data.DataLoader(datasets[split], batch_size=batch_size, num_workers=workers)
        idx, targets, plain, averaged = predict(model, loader, dev)
        outputs[split] = (idx, targets, averaged)
        right_plain = plain.argmax(axis=1) == np.array(targets)
        right_tta = averaged.argmax(axis=1) == np.array(targets)
        metrics[split] = {"n": len(idx), **summarize(targets, averaged, labels),
                          "without_tta": summarize(targets, plain, labels),
                          "fixed_by_tta": int((~right_plain & right_tta).sum()),
                          "broken_by_tta": int((right_plain & ~right_tta).sum())}
        print(f"{split}: accuracy sin TTA {metrics[split]['without_tta']['accuracy']:.4f}, "
              f"con TTA {metrics[split]['accuracy']:.4f} (corrige {metrics[split]['fixed_by_tta']} recortes, "
              f"rompe {metrics[split]['broken_by_tta']})", flush=True)

    out = run / "tta"
    out.mkdir(exist_ok=True)
    shutil.copy(run / "config.json", out / "config.json")
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8")
    write_predictions(out / "predictions.csv", datasets, outputs, labels)
    return out


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("run_dir")
    parser.add_argument("--data", help="ZIP de DOES (por defecto, el de config.json)")
    parser.add_argument("--manifest", help="manifiesto (por defecto, el de config.json)")
    parser.add_argument("--device", default="auto", help="auto elige cuda, mps o cpu")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--splits", default="val,test")
    args = parser.parse_args(argv)
    out = tta(args.run_dir, args.data, args.manifest, args.device, args.batch_size, args.workers,
              tuple(args.splits.split(",")))
    print(f"Resultados en {out}. Predicción por foto: python -m scrap_quality.aggregate {out}")


if __name__ == "__main__":
    main()

"""Entrenamiento por recortes con salida estándar en experiments/<run_id>/.

Ejemplo (experimento I del artículo):
    python -m scrap_quality.train --run-id exp-I-s0 --model preact_resnet18 --class-weights inverse

Prueba rápida en una notebook (pocos recortes por clase, 1 época):
    python -m scrap_quality.train --run-id prueba --max-per-class 50 --epochs 1 --skip-test

Desbalance con data augmentation dirigida a las clases raras y sobremuestreo:
    --augment flip_rot90_crop --augment-classes E40,E5H --sampler sqrt
    (las clases raras salen más seguido y cada repetición llega con otro giro, espejo o recorte)

Transfer learning desde ImageNet, controlado con --frozen-epochs (épocas con la red base congelada):
    extracción de características:  --pretrained --frozen-epochs 50 --epochs 50
    fine-tuning en dos etapas:      --pretrained --frozen-epochs 5 --epochs 50
    (después de las épocas congeladas se descongela todo y el learning rate se multiplica por 0,1)

Si la corrida se corta (se apagó la máquina, cerraron el labo), relanzar el mismo comando con --resume:
sigue desde la última época completa. Mientras entrena guarda last.pt; al terminar bien lo borra.

Deja en experiments/<run_id>/: config.json, history.csv, metrics.json, predictions.csv y best.pt.
"""

import argparse
import csv
import json
import math
import platform
import random
import subprocess
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, WeightedRandomSampler
from torchvision import transforms

from scrap_quality.data import (GRADES, LABELS_WITH_BG, DOESDataset, RandomRot90, channel_stats, read_manifest,
                                sample_weights)
from scrap_quality.evaluation import classification_metrics
from scrap_quality.models import MODELS, NO_PRETRAINED, build_model, set_backbone_trainable, train_head_only

IMAGENET_STATS = ([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
AUGMENTS = ("none", "flip_rot90", "flip_rot90_crop")


def build_augment(name: str, img_size: int):
    """Transformaciones geométricas sobre el tensor ya normalizado. No se toca el color:
    el color y el óxido son parte de lo que distingue un grado de otro."""
    if name == "none":
        return None
    steps = [transforms.RandomHorizontalFlip(), transforms.RandomVerticalFlip(), RandomRot90()]
    if name == "flip_rot90_crop":
        # zoom moderado: un recorte del 60 % al 100 % del área, vuelto al tamaño original
        steps.append(transforms.RandomResizedCrop(img_size, scale=(0.6, 1.0), ratio=(1.0, 1.0), antialias=True))
    return transforms.Compose(steps)


def expected_draws(targets: list[int], weights: list[float] | None, labels: list[str]) -> dict[str, float]:
    """Cuántos recortes de cada clase se esperan por época con el muestreo elegido."""
    totals = {label: 0.0 for label in labels}
    for t, w in zip(targets, weights or [1.0] * len(targets)):
        totals[labels[t]] += w
    scale = len(targets) / sum(totals.values())
    return {label: round(v * scale, 1) for label, v in totals.items() if v}


class FocalLoss(nn.Module):
    """Focal loss multiclase (Lin et al., 2017, https://arxiv.org/abs/1708.02002).

    FL = -w_t (1 - p_t)^gamma log(p_t). El factor (1 - p_t)^gamma baja el peso de los
    ejemplos que el modelo ya clasifica bien, así el gradiente se concentra en los difíciles
    (en DOES, típicamente las clases raras como E5H y E40).

    `weights` cumple el papel de alpha por clase. El promedio se pondera igual que en
    nn.CrossEntropyLoss (dividiendo por la suma de los pesos del batch), de modo que con
    gamma = 0 da exactamente la cross-entropy, con o sin pesos.
    """

    def __init__(self, gamma: float = 2.0, weight: torch.Tensor | None = None):
        super().__init__()
        if gamma < 0:
            raise ValueError("gamma debe ser >= 0")
        self.gamma = gamma
        self.register_buffer("weight", weight)

    def forward(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        log_p = torch.log_softmax(logits, dim=1).gather(1, target[:, None]).squeeze(1)
        focal = (1 - log_p.exp()).clamp(min=0) ** self.gamma
        losses = -focal * log_p
        if self.weight is None:
            return losses.mean()
        w = self.weight[target]
        return (w * losses).sum() / w.sum()


def build_loss(name: str, weights: torch.Tensor | None, gamma: float = 2.0) -> nn.Module:
    """Punto de entrada para losses nuevas (p. ej. class-balanced): agregar una rama acá."""
    if name == "ce":
        return nn.CrossEntropyLoss(weight=weights)
    if name == "focal":
        return FocalLoss(gamma=gamma, weight=weights)
    raise ValueError(f"loss desconocida {name!r}")


def class_weights(targets: list[int], n_classes: int, mode: str) -> torch.Tensor | None:
    """Pesos inversos a la frecuencia, normalizados para que promedien 1 sobre las clases presentes."""
    if mode == "none":
        return None
    counts = torch.bincount(torch.tensor(targets), minlength=n_classes).float()
    weights = torch.where(counts > 0, counts.sum() / (n_classes * counts.clamp(min=1)), torch.zeros_like(counts))
    return weights / weights[counts > 0].mean()


def pick_device(name: str) -> torch.device:
    if name != "auto":
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def run_epoch(model, loader, loss_fn, device, optimizer=None, frozen=False):
    """Una pasada sobre loader. Con optimizer entrena; sin optimizer evalúa.
    frozen: la red base está congelada y solo se entrena la capa de clasificación.
    Devuelve loss media, índices de fila, etiquetas reales y probabilidades."""
    training = optimizer is not None
    if training and frozen:
        train_head_only(model)
    else:
        model.train(training)
    total_loss, rows, targets, probs = 0.0, [], [], []
    with torch.set_grad_enabled(training):
        for x, y, idx in loader:
            x, y = x.to(device), y.to(device)
            logits = model(x)
            loss = loss_fn(logits, y)
            if training:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
            batch_loss = loss.item()
            if not math.isfinite(batch_loss):
                phase = "entrenamiento" if training else "evaluación"
                raise FloatingPointError(f"Loss no finita durante {phase}, lote desde la posición {len(rows)}")
            total_loss += batch_loss * len(y)
            rows += idx.tolist()
            targets += y.tolist()
            probs.append(torch.softmax(logits.detach().float(), dim=1).cpu())
    return total_loss / len(rows), rows, targets, torch.cat(probs).numpy()


def make_optimizer(model, name, lr, weight_decay):
    """Optimizador solo sobre los parámetros que se entrenan (los congelados no reciben gradiente)."""
    params = [p for p in model.parameters() if p.requires_grad]
    if name == "adam":
        return torch.optim.Adam(params, lr=lr, weight_decay=weight_decay)
    if name == "adamw":
        # weight decay desacoplado (Loshchilov y Hutter, 2019), el optimizador con el que se entrena ConvNeXt
        return torch.optim.AdamW(params, lr=lr, weight_decay=weight_decay)
    return torch.optim.SGD(params, lr=lr, momentum=0.9, weight_decay=weight_decay)


def summarize(targets, probs, labels):
    y_true = [labels[t] for t in targets]
    y_pred = [labels[p] for p in probs.argmax(axis=1)]
    return classification_metrics(y_true, y_pred, labels)


def measure_latency(model, device, img_size, batch_size, repeats=30):
    """Milisegundos por imagen con batch 1 y con el batch de evaluación."""
    model.eval()
    result = {}
    for bs in (1, batch_size):
        x = torch.randn(bs, 3, img_size, img_size, device=device)
        with torch.no_grad():
            for _ in range(5):
                model(x)
            if device.type == "cuda":
                torch.cuda.synchronize()
            start = time.perf_counter()
            for _ in range(repeats):
                model(x)
            if device.type == "cuda":
                torch.cuda.synchronize()
        result[f"ms_per_image_batch{bs}"] = 1000 * (time.perf_counter() - start) / (repeats * bs)
    return result


def write_predictions(path, datasets, outputs, labels):
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(["sample_id", "split", "true_label", "pred_label", "confidence",
                         *[f"prob_{label}" for label in labels]])
        for split, (rows, targets, probs) in outputs.items():
            for i, t, p in zip(rows, targets, probs):
                writer.writerow([datasets[split].rows[i]["sample_id"], split, labels[t], labels[p.argmax()],
                                 f"{p.max():.5f}", *[f"{v:.5f}" for v in p]])


# Opciones que pueden cambiar al retomar: dónde están los archivos y en qué máquina corre.
RESUME_FREE = {"resume", "data", "manifest", "out", "device", "workers"}


def rng_state(sampler) -> dict:
    """Estado de todos los generadores al azar, en tipos que torch.load(weights_only=True) acepta."""
    name, keys, pos, has_gauss, cached = np.random.get_state()
    state = {"python": random.getstate(), "numpy": (name, torch.from_numpy(keys.copy()), pos, has_gauss, cached),
             "torch": torch.get_rng_state()}
    if torch.cuda.is_available():
        state["cuda"] = torch.cuda.get_rng_state_all()
    if sampler is not None:
        state["sampler"] = sampler.generator.get_state()
    return state


def set_rng_state(state: dict, sampler) -> None:
    random.setstate(state["python"])
    name, keys, pos, has_gauss, cached = state["numpy"]
    np.random.set_state((name, keys.numpy(), pos, has_gauss, cached))
    torch.set_rng_state(state["torch"])
    if "cuda" in state and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(state["cuda"])
    if sampler is not None and "sampler" in state:
        sampler.generator.set_state(state["sampler"])


def save_atomic(obj, path: Path) -> None:
    """Escribe a un archivo temporal y lo renombra: si se corta a mitad, queda el last.pt anterior entero."""
    tmp = path.with_name(path.name + ".tmp")
    torch.save(obj, tmp)
    tmp.replace(path)


def resume_mismatch(saved_args: dict, args: argparse.Namespace) -> list[str]:
    """Opciones que cambiaron respecto de la corrida guardada (las de RESUME_FREE pueden cambiar)."""
    return [f"{key}: antes {saved_args.get(key)!r}, ahora {value!r}" for key, value in vars(args).items()
            if key not in RESUME_FREE and saved_args.get(key) != value]


def git_commit() -> str | None:
    try:
        return subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--manifest", default="manifests/does-v1/tiles.csv")
    parser.add_argument("--unit", default="tile", choices=["tile", "raw"])
    parser.add_argument("--test-tiles-manifest", help="test adicional por recorte del checkpoint entrenado en raw")
    parser.add_argument("--data", default="data/does-v1/DOES.zip", help="DOES.zip o la carpeta que contiene DOES/")
    parser.add_argument("--out", default="experiments")
    parser.add_argument("--model", default="preact_resnet18", choices=sorted(MODELS))
    parser.add_argument("--pretrained", action="store_true", help="pesos de ImageNet (modelos de torchvision)")
    parser.add_argument("--labels", default="with_bg", choices=["with_bg", "grades"],
                        help="with_bg: 9 salidas como el artículo; grades: 8, sin recortes BG")
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--optimizer", default="adam", choices=["adam", "adamw", "sgd"],
                        help="adamw: weight decay desacoplado; usarlo con --weight-decay, p. ej. 0.05")
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=0.0)
    parser.add_argument("--loss", default="ce", choices=["ce", "focal"])
    parser.add_argument("--focal-gamma", type=float, default=2.0,
                        help="gamma de la focal loss (0 = cross-entropy); el artículo original usa 2")
    parser.add_argument("--frozen-epochs", type=int, default=0,
                        help="épocas iniciales con la red base congelada (solo con --pretrained); "
                             "si es igual a --epochs, es extracción de características")
    parser.add_argument("--finetune-lr-factor", type=float, default=0.1,
                        help="al descongelar la red base, el learning rate se multiplica por este factor")
    parser.add_argument("--class-weights", default="none", choices=["none", "inverse"])
    parser.add_argument("--augment", default="none", choices=AUGMENTS,
                        help="flip_rot90: espejos y giros de 90°; flip_rot90_crop: además un zoom aleatorio")
    parser.add_argument("--augment-classes",
                        help="clases a aumentar separadas por coma, p. ej. E40,E5H (por defecto, todas)")
    parser.add_argument("--sampler", default="shuffle", choices=["shuffle", "sqrt", "balanced"],
                        help="sqrt o balanced: sobremuestrear las clases raras en entrenamiento")
    parser.add_argument("--img-size", type=int, default=256)
    parser.add_argument("--select-by", default="accuracy", choices=["accuracy", "macro_f1_present", "loss"],
                        help="métrica de validación para elegir la mejor época")
    parser.add_argument("--max-per-class", type=int, help="recortes por clase y split, para pruebas")
    parser.add_argument("--skip-test", action="store_true", help="usar solo entrenamiento y validación")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--resume", action="store_true",
                        help="seguir una corrida cortada desde su last.pt (si no hay, empieza de cero)")
    args = parser.parse_args(argv)
    if args.test_tiles_manifest and (args.unit != "raw" or args.skip_test):
        parser.error("--test-tiles-manifest requiere --unit raw y evaluación de test")
    if args.pretrained and args.model in NO_PRETRAINED:
        parser.error(f"{args.model} no tiene pesos de ImageNet: se entrena desde cero, sin --pretrained")
    if args.frozen_epochs and not args.pretrained:
        parser.error("--frozen-epochs solo tiene sentido con --pretrained: congelar pesos aleatorios no aprende nada")

    labels = LABELS_WITH_BG if args.labels == "with_bg" else GRADES
    augment_labels = None
    if args.augment_classes:
        augment_labels = [c.strip() for c in args.augment_classes.split(",") if c.strip()]
        unknown = sorted(set(augment_labels) - set(labels))
        if unknown:
            parser.error(f"--augment-classes: clases desconocidas {unknown}; opciones: {labels}")
        if args.augment == "none":
            parser.error("--augment-classes necesita un --augment distinto de none")
    if args.sampler != "shuffle" and args.class_weights != "none":
        print("aviso: sobremuestreo y pesos inversos juntos corrigen el desbalance dos veces", flush=True)

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = pick_device(args.device)
    run_dir = Path(args.out) / args.run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    last_path = run_dir / "last.pt"
    checkpoint = None
    if args.resume and last_path.exists():
        saved_config = json.loads((run_dir / "config.json").read_text(encoding="utf-8"))
        changed = resume_mismatch(saved_config.get("args", {}), args)
        if changed:
            parser.error("--resume con otra configuración que la corrida guardada: " + "; ".join(changed))
        checkpoint = torch.load(last_path, map_location="cpu", weights_only=True)
        print(f"retomando {args.run_id} después de la época {checkpoint['epoch']}", flush=True)
    elif args.resume and (run_dir / "metrics.json").exists():
        parser.error(f"{run_dir} ya terminó (tiene metrics.json): no hay nada que retomar")
    elif last_path.exists():
        parser.error(f"{run_dir} tiene una corrida a medias: agregá --resume para seguirla o usá otro --run-id")

    # 1. Datos
    eval_splits = ("val",) if args.skip_test else ("val", "test")
    rows = {split: read_manifest(args.manifest, split, labels, args.max_per_class, args.seed)
            for split in ("train", *eval_splits)}
    if args.test_tiles_manifest:
        eval_splits += ("test_tiles",)
        rows["test_tiles"] = read_manifest(args.test_tiles_manifest, "test", labels, args.max_per_class, args.seed)
    plain = transforms.Compose([transforms.Resize(args.img_size), transforms.ToTensor()])
    stats_source = DOESDataset(rows["train"], args.data, labels, plain)
    mean, std = IMAGENET_STATS if args.pretrained else channel_stats(stats_source, seed=args.seed)
    base = [transforms.Resize(args.img_size), transforms.ToTensor(), transforms.Normalize(mean, std)]
    base_tf = transforms.Compose(base)
    augment = build_augment(args.augment, args.img_size)
    datasets = {split: DOESDataset(split_rows, args.data, labels, base_tf,
                                   augment if split == "train" else None, augment_labels)
                for split, split_rows in rows.items()}
    train_targets = datasets["train"].targets()
    draw_weights = sample_weights(train_targets, args.sampler)
    sampler = None
    if draw_weights is not None:
        # tantos sorteos por época como recortes hay: la época dura lo mismo que sin sobremuestreo
        sampler = WeightedRandomSampler(draw_weights, num_samples=len(train_targets), replacement=True,
                                        generator=torch.Generator().manual_seed(args.seed))
    loaders = {split: DataLoader(ds, batch_size=args.batch_size,
                                 shuffle=(split == "train" and sampler is None),
                                 sampler=sampler if split == "train" else None,
                                 num_workers=args.workers, persistent_workers=args.workers > 0)
               for split, ds in datasets.items()}

    # 2. Modelo, loss y optimizador
    model = build_model(args.model, len(labels), args.pretrained).to(device)
    weights = class_weights(train_targets, len(labels), args.class_weights)
    loss_fn = build_loss(args.loss, weights.to(device) if weights is not None else None, args.focal_gamma)
    if args.frozen_epochs:
        set_backbone_trainable(model, False)
    optimizer = make_optimizer(model, args.optimizer, args.lr, args.weight_decay)
    n_params = sum(p.numel() for p in model.parameters())
    n_trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)

    config = {**vars(args), "args": vars(args), "labels": labels, "device": str(device), "normalization": {"mean": mean, "std": std},
              "class_weights": weights.tolist() if weights is not None else None,
              "parameters": {"total": n_params, "trainable_at_start": n_trainable},
              "n_samples": {split: len(ds) for split, ds in datasets.items()},
              "train_draws_per_epoch": expected_draws(train_targets, draw_weights, labels),
              "git_commit": git_commit(),
              "torch": torch.__version__, "python": platform.python_version(),
              "hostname": platform.node(), "dtype": str(next(model.parameters()).dtype).removeprefix("torch."),
              "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
              "cuda": torch.version.cuda if device.type == "cuda" else None}
    if checkpoint is not None:
        # se conserva la configuración original y se anota dónde y desde qué época se retomó
        config = saved_config
        config.setdefault("resumed", []).append({
            "after_epoch": checkpoint["epoch"], "at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
            "hostname": platform.node(), "device": str(device), "git_commit": git_commit()})
    (run_dir / "config.json").write_text(json.dumps(config, indent=2, ensure_ascii=False), encoding="utf-8")

    # 3. Entrenamiento, eligiendo la mejor época con validación
    best_value, best_epoch, start_epoch, kept_history = None, None, 1, []
    if checkpoint is not None:
        done = checkpoint["epoch"]
        model.load_state_dict(checkpoint["model"])
        if args.frozen_epochs and done > args.frozen_epochs:
            # ya estaba en la segunda etapa: red descongelada y learning rate de fine-tuning
            set_backbone_trainable(model, True)
            optimizer = make_optimizer(model, args.optimizer, args.lr * args.finetune_lr_factor, args.weight_decay)
        optimizer.load_state_dict(checkpoint["optimizer"])
        set_rng_state(checkpoint["rng"], sampler)
        best_value, best_epoch, start_epoch = checkpoint["best_value"], checkpoint["best_epoch"], done + 1
        with open(run_dir / "history.csv", newline="", encoding="utf-8") as handle:
            # una época que se escribió en el historial pero no llegó al last.pt se vuelve a entrenar
            kept_history = [row for row in csv.reader(handle)][1:]
            kept_history = [row for row in kept_history if int(row[0]) <= done]
    with open(run_dir / "history.csv", "w", newline="", encoding="utf-8") as handle:
        history = csv.writer(handle, lineterminator="\n")
        history.writerow(["epoch", "train_loss", "train_accuracy", "val_loss", "val_accuracy",
                          "val_macro_f1_present", "val_balanced_accuracy", "seconds", "stage",
                          "train_seconds", "val_seconds"])
        history.writerows(kept_history)
        handle.flush()
        for epoch in range(start_epoch, args.epochs + 1):
            frozen = epoch <= args.frozen_epochs
            if args.frozen_epochs and epoch == args.frozen_epochs + 1:
                # segunda etapa: se descongela todo y se sigue con un learning rate menor
                set_backbone_trainable(model, True)
                optimizer = make_optimizer(model, args.optimizer, args.lr * args.finetune_lr_factor,
                                           args.weight_decay)
                print(f"época {epoch}: se descongela la red base, lr {args.lr * args.finetune_lr_factor:g}", flush=True)
            start = time.perf_counter()
            train_loss, _, train_t, train_p = run_epoch(model, loaders["train"], loss_fn, device, optimizer, frozen)
            val_start = time.perf_counter()
            val_loss, _, val_t, val_p = run_epoch(model, loaders["val"], loss_fn, device)
            train_seconds = val_start - start
            val_seconds = time.perf_counter() - val_start
            train_m, val_m = summarize(train_t, train_p, labels), summarize(val_t, val_p, labels)
            history.writerow([epoch, f"{train_loss:.5f}", f"{train_m['accuracy']:.5f}", f"{val_loss:.5f}",
                              f"{val_m['accuracy']:.5f}", f"{val_m['macro_f1_present']:.5f}",
                              f"{val_m['balanced_accuracy']:.5f}", f"{time.perf_counter() - start:.1f}",
                              "frozen" if frozen else "full", f"{train_seconds:.3f}", f"{val_seconds:.3f}"])
            handle.flush()
            value = -val_loss if args.select_by == "loss" else val_m[args.select_by]
            if best_value is None or value > best_value:
                best_value, best_epoch = value, epoch
                torch.save(model.state_dict(), run_dir / "best.pt")
            save_atomic({"epoch": epoch, "model": model.state_dict(), "optimizer": optimizer.state_dict(),
                         "best_value": best_value, "best_epoch": best_epoch, "rng": rng_state(sampler)}, last_path)
            print(f"época {epoch}: train loss {train_loss:.4f} acc {train_m['accuracy']:.4f} | "
                  f"val loss {val_loss:.4f} acc {val_m['accuracy']:.4f} "
                  f"macro F1 {val_m['macro_f1_present']:.4f} | "
                  f"train {train_seconds:.2f} s, val {val_seconds:.2f} s", flush=True)

    # 4. Evaluación final del mejor modelo
    model.load_state_dict(torch.load(run_dir / "best.pt", map_location=device, weights_only=True))
    outputs, metrics = {}, {"run_id": args.run_id, "unit": args.unit, "labels": labels, "best_epoch": best_epoch,
                            "select_by": args.select_by}
    for split in eval_splits:
        loss, idx, targets, probs = run_epoch(model, loaders[split], loss_fn, device)
        outputs[split] = (idx, targets, probs)
        metrics[split] = {"n": len(idx), "loss": loss, **summarize(targets, probs, labels)}
        if args.unit == "raw":
            metrics[split]["unit"] = "tile" if split == "test_tiles" else "raw"
    metrics["latency"] = measure_latency(model, device, args.img_size, args.batch_size)
    (run_dir / "metrics.json").write_text(json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8")
    write_predictions(run_dir / "predictions.csv", datasets, outputs, labels)
    last_path.unlink(missing_ok=True)  # la corrida terminó: ya no hay nada que retomar
    final_splits = eval_splits if args.skip_test else eval_splits[1:]
    for split in final_splits:
        final_label = {"val": "Validación", "test": "Test", "test_tiles": "Test de recortes"}[split]
        final_metrics = metrics[split]
        print(f"Mejor época {best_epoch}. {final_label}: accuracy {final_metrics['accuracy']:.4f}, "
              f"macro F1 {final_metrics['macro_f1_present']:.4f}, "
              f"accuracy balanceada {final_metrics['balanced_accuracy']:.4f}. Resultados en {run_dir}")


if __name__ == "__main__":
    main()

"""Mapas de explicación (Grad-CAM / LayerCAM) para una corrida de entrenamiento.

Uso:
    python -m scrap_quality.explain experiments/exp-I-s0 --method gradcam --per-class 2

Los ejemplos se eligen con una regla fija ANTES de calcular los mapas (no se eligen mirando
los mapas): para cada clase real del test, los `per-class` aciertos y los `per-class` errores
con mayor confianza, desempatando por sample_id. Quedan en explain/examples.csv.

Modo confusiones (qué mira cuando se equivoca):
    python -m scrap_quality.explain experiments/exp-I-s0 --method layercam --confusions --top-pairs 6

    Toma los pares real → predicha con más errores del test (o los de --pairs E1:E3,E40:E5H) y,
    para los errores de mayor confianza de cada par, dibuja dos mapas sobre la misma imagen:
    qué zonas empujaron a la clase que dijo y qué zonas eran evidencia de la clase real. Al
    principio de cada fila va un acierto de la clase predicha, como referencia de cómo la mira
    cuando acierta. Deja <method>_confusiones.png, <method>_confusiones/ y <method>_confusions.csv.

Deja en <run>/explain/:
    examples.csv               ejemplos elegidos, con predicción, confianza, método y capa
    <method>_grid.png          grilla: por clase, aciertos y errores con su mapa superpuesto
    <method>/<sample>.png      cada ejemplo por separado (imagen y mapa), para el informe o el póster

Los mapas son descriptivos: muestran qué zonas aumentan el puntaje de la clase predicha
según los gradientes, no prueban causalidad. Sirven para detectar atajos (fondo, contenedor,
iluminación). Para transformers (vit_b_16) corresponde attention rollout, no implementado acá.
"""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import transforms

from scrap_quality.data import DOESDataset
from scrap_quality.models import build_model

# Última etapa convolucional de cada modelo: resolución espacial baja pero máxima semántica.
TARGET_LAYERS = {
    "texture_cnn": "features.-1",
    "mini_convnext": "stages.-1",
    "preact_resnet18": "layers.-1",
    "preact_resnet18_cifar": "layers.-1",
    "resnet18": "layer4.-1",
    "resnet50": "layer4.-1",
    "convnext_tiny": "features.-1",
    "regnet_y_400mf": "trunk_output.-1",
}
METHODS = ("gradcam", "layercam")


def resolve_layer(model: nn.Module, path: str) -> nn.Module:
    """'layer4.-1' -> model.layer4[-1]."""
    module = model
    for part in path.split("."):
        module = module[int(part)] if part.lstrip("-").isdigit() else getattr(module, part)
    return module


class CAM:
    """Grad-CAM (Selvaraju et al., 2017) o LayerCAM (Jiang et al., 2021) sobre una capa.

    gradcam:  relu(sum_k mean(dY/dA_k) * A_k)    un peso por canal
    layercam: relu(sum_k relu(dY/dA_k) * A_k)    un peso por canal y posición (más detalle espacial)
    """

    def __init__(self, model: nn.Module, layer: nn.Module, method: str = "gradcam"):
        if method not in METHODS:
            raise ValueError(f"método desconocido {method!r}; opciones: {METHODS}")
        self.model, self.method = model, method
        self._activation = self._gradient = None
        layer.register_forward_hook(self._keep)

    def _keep(self, module, inputs, output):
        self._activation = output
        if output.requires_grad:
            output.register_hook(lambda grad: setattr(self, "_gradient", grad))

    def __call__(self, x: torch.Tensor, class_idx: torch.Tensor | None = None):
        """Mapas en [0, 1] del tamaño de la entrada (B, H, W) y probabilidades (B, C).

        Sin class_idx explica la clase predicha."""
        self.model.eval()
        with torch.enable_grad():
            logits = self.model(x)
            if class_idx is None:
                class_idx = logits.argmax(dim=1)
            self.model.zero_grad(set_to_none=True)
            logits.gather(1, class_idx[:, None]).sum().backward()
        activation, gradient = self._activation.detach(), self._gradient.detach()
        if self.method == "gradcam":
            cam = (gradient.mean(dim=(2, 3), keepdim=True) * activation).sum(dim=1)
        else:
            cam = (gradient.clamp(min=0) * activation).sum(dim=1)
        cam = F.relu(cam)[:, None]
        cam = F.interpolate(cam, size=x.shape[-2:], mode="bilinear", align_corners=False)[:, 0]
        return normalize_maps(cam), torch.softmax(logits.detach(), dim=1)


def normalize_maps(cam: torch.Tensor, rtol: float = 1e-4) -> torch.Tensor:
    """Lleva cada mapa a [0, 1]. Un mapa plano (sin contraste espacial, p. ej. si la capa
    quedó de 1x1) devuelve ceros: estirarlo convertiría el error de redondeo en zonas falsas."""
    flat = cam.flatten(1)
    low, high = flat.min(dim=1).values, flat.max(dim=1).values
    spread = high - low
    contrast = spread > rtol * high.abs().clamp(min=1e-12)
    scaled = (cam - low[:, None, None]) / spread.clamp(min=1e-12)[:, None, None]
    return torch.where(contrast[:, None, None], scaled, torch.zeros_like(cam))


def select_examples(predictions_csv: str, per_class: int, split: str = "test") -> list[dict]:
    """Regla fija: por clase real, los aciertos y los errores de mayor confianza."""
    with open(predictions_csv, encoding="utf-8") as handle:
        rows = [r for r in csv.DictReader(handle) if r["split"] == split]
    chosen = []
    for label in sorted({r["true_label"] for r in rows}):
        of_class = [r for r in rows if r["true_label"] == label]
        for kind, keep in (("acierto", lambda r: r["pred_label"] == r["true_label"]),
                           ("error", lambda r: r["pred_label"] != r["true_label"])):
            group = sorted((r for r in of_class if keep(r)), key=lambda r: (-float(r["confidence"]), r["sample_id"]))
            chosen += [{**r, "kind": kind} for r in group[:per_class]]
    return chosen


def overlay(image: np.ndarray, cam: np.ndarray, alpha: float = 0.45) -> np.ndarray:
    """Imagen RGB en [0, 1] con el mapa en la paleta 'jet' encima."""
    from matplotlib import colormaps

    heat = colormaps["jet"](cam)[..., :3]
    return (1 - alpha) * image + alpha * heat


def load_run(run: Path, method: str, layer: str | None, device: str):
    """Config, etiquetas, capa y CAM sobre el mejor checkpoint (best.pt) de la corrida."""
    config = json.loads((run / "config.json").read_text(encoding="utf-8"))
    labels = json.loads((run / "metrics.json").read_text(encoding="utf-8"))["labels"]
    layer = layer or TARGET_LAYERS.get(config["model"])
    if layer is None:
        raise ValueError(f"sin capa por defecto para {config['model']!r}: pasar --layer "
                         "(para vit_b_16 corresponde attention rollout)")
    model = build_model(config["model"], len(labels), pretrained=False)
    model.load_state_dict(torch.load(run / "best.pt", map_location=device, weights_only=True))
    model.to(device)
    return config, labels, layer, CAM(model, resolve_layer(model, layer), method)


def examples_dataset(examples: list[dict], config: dict, labels: list[str], manifest: str | None,
                     data: str | None):
    """Imágenes de los ejemplos sin normalizar (para dibujarlas) y la normalización del modelo."""
    with open(manifest or config["manifest"], encoding="utf-8") as handle:
        by_id = {r["sample_id"]: r for r in csv.DictReader(handle)}
    rows = [by_id[e["sample_id"]] for e in examples]
    plain = transforms.Compose([transforms.Resize(config["img_size"]), transforms.ToTensor()])
    normalize = transforms.Normalize(config["normalization"]["mean"], config["normalization"]["std"])
    return DOESDataset(rows, data or config["data"], labels, plain), normalize


def parse_pairs(text: str) -> list[tuple[str, str]]:
    """'E1:E3,E40:E5H' -> [('E1', 'E3'), ('E40', 'E5H')] (real : predicha)."""
    pairs = []
    for item in text.split(","):
        true, sep, pred = item.strip().partition(":")
        if not sep or not true or not pred or true == pred:
            raise ValueError(f"par inválido {item!r}: usar REAL:PREDICHA, p. ej. E1:E3")
        pairs.append((true.strip(), pred.strip()))
    return pairs


def select_confusions(predictions_csv: str, pairs: list[tuple[str, str]] | None = None, top_pairs: int = 6,
                      per_pair: int = 2, split: str = "test") -> list[dict]:
    """Regla fija, sin mirar los mapas. Sin pairs, los top_pairs pares real → predicha con más
    errores. Por par: un acierto de la clase predicha (referencia, el de mayor confianza) y los
    per_pair errores de mayor confianza. Desempata por sample_id."""
    with open(predictions_csv, encoding="utf-8") as handle:
        rows = [r for r in csv.DictReader(handle) if r["split"] == split]
    counts: dict[tuple[str, str], int] = {}
    for r in rows:
        if r["pred_label"] != r["true_label"]:
            key = (r["true_label"], r["pred_label"])
            counts[key] = counts.get(key, 0) + 1
    if pairs is None:
        pairs = sorted(counts, key=lambda k: (-counts[k], k))[:top_pairs]
    by_confidence = lambda r: (-float(r["confidence"]), r["sample_id"])
    chosen = []
    for true, pred in pairs:
        tag = {"pair": f"{true}→{pred}", "pair_errors": counts.get((true, pred), 0)}
        hits = sorted((r for r in rows if r["true_label"] == pred == r["pred_label"]), key=by_confidence)
        chosen += [{**r, **tag, "kind": "referencia"} for r in hits[:1]]
        errors = sorted((r for r in rows if r["true_label"] == true and r["pred_label"] == pred), key=by_confidence)
        chosen += [{**r, **tag, "kind": "error"} for r in errors[:per_pair]]
    return chosen


def map_correlation(a: torch.Tensor, b: torch.Tensor) -> float:
    """Correlación de Pearson entre dos mapas: cerca de 1, las dos clases se apoyan en las mismas zonas."""
    a, b = a.flatten() - a.mean(), b.flatten() - b.mean()
    denominator = (a.norm() * b.norm()).item()
    return float((a @ b).item() / denominator) if denominator > 0 else float("nan")


def explain_confusions(run_dir: str, method: str = "layercam", pairs: list[tuple[str, str]] | None = None,
                       top_pairs: int = 6, per_pair: int = 2, data: str | None = None, manifest: str | None = None,
                       layer: str | None = None, device: str = "cpu") -> Path:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    run = Path(run_dir)
    config, labels, layer, cam = load_run(run, method, layer, device)
    if pairs:
        unknown = sorted({c for pair in pairs for c in pair} - set(labels))
        if unknown:
            raise ValueError(f"clases desconocidas en --pairs: {unknown}; opciones: {labels}")
    examples = select_confusions(str(run / "predictions.csv"), pairs, top_pairs, per_pair)
    if not examples:
        raise ValueError("no hay errores en el test para los pares pedidos")
    dataset, normalize = examples_dataset(examples, config, labels, manifest, data)

    out = run / "explain"
    folder = f"{method}_confusiones"
    (out / folder).mkdir(parents=True, exist_ok=True)
    pair_names = list(dict.fromkeys(e["pair"] for e in examples))
    columns = 1 + 2 * per_pair
    fig, axes = plt.subplots(len(pair_names), columns, figsize=(2.2 * columns, 2.5 * len(pair_names)),
                             squeeze=False)
    for ax in axes.flat:
        ax.set_axis_off()
    next_column = {name: 1 for name in pair_names}

    for example, (image, _, _) in zip(examples, dataset):
        x = normalize(image)[None].to(device)
        picture = image.permute(1, 2, 0).numpy()
        true, pred = example["true_label"], example["pred_label"]
        row = pair_names.index(example["pair"])
        name = example["sample_id"].replace("/", "_")
        example.update({"method": method, "layer": layer})
        pred_map, probs = cam(x, torch.tensor([labels.index(pred)], device=device))
        if example["kind"] == "referencia":
            ax = axes[row, 0]
            ax.imshow(overlay(picture, pred_map[0].cpu().numpy()))
            ax.set_title(f"referencia: {pred} bien\nmapa de {pred}", fontsize=8, color="tab:green")
            continue

        true_map, _ = cam(x, torch.tensor([labels.index(true)], device=device))
        p_true = probs[0, labels.index(true)].item()
        example.update({"prob_true": f"{p_true:.5f}", "map_correlation": f"{map_correlation(pred_map, true_map):.3f}",
                        "file": f"{folder}/{name}.png"})
        maps = ((pred_map, f"dijo {pred} ({float(example['confidence']):.2f})"),
                (true_map, f"era {true} ({p_true:.2f})"))

        single, panels = plt.subplots(1, 3, figsize=(9, 3.3))
        panels[0].imshow(picture)
        panels[0].set_title(f"real {true}", fontsize=9)
        for panel, (m, title) in zip(panels[1:], maps):
            panel.imshow(overlay(picture, m[0].cpu().numpy()))
            panel.set_title(title, fontsize=9)
        for panel in panels:
            panel.set_axis_off()
        single.suptitle(f"{example['pair']} · {method} en {layer} · correlación entre mapas "
                        f"{example['map_correlation']}", fontsize=9)
        single.tight_layout()
        single.savefig(out / example["file"], dpi=150)
        plt.close(single)

        column = next_column[example["pair"]]
        next_column[example["pair"]] += 2
        for offset, (m, title) in enumerate(maps):
            ax = axes[row, column + offset]
            ax.imshow(overlay(picture, m[0].cpu().numpy()))
            ax.set_title(title, fontsize=8, color="tab:red" if offset == 0 else "tab:blue")
        if column == 1:  # nombre del par y cantidad de errores, a la izquierda de la fila
            axes[row, 0].text(-0.08, 0.5, f"{example['pair']}\n({example['pair_errors']} errores)", fontsize=8,
                              rotation=90, va="center", ha="right", transform=axes[row, 0].transAxes)

    fig.suptitle(f"{run.name} · {method} en {layer} · errores más confiados por par real → predicha\n"
                 "rojo: lo que empujó a la clase que dijo · azul: lo que era evidencia de la clase real",
                 fontsize=9)
    fig.tight_layout()
    fig.savefig(out / f"{method}_confusiones.png", dpi=150)
    plt.close(fig)

    fields = ["pair", "pair_errors", "kind", "sample_id", "true_label", "pred_label", "confidence", "prob_true",
              "map_correlation", "method", "layer", "file"]
    with open(out / f"{method}_confusions.csv", "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore", lineterminator="\n")
        writer.writeheader()
        writer.writerows(examples)
    return out


def explain_run(run_dir: str, method: str = "gradcam", per_class: int = 2, data: str | None = None,
                manifest: str | None = None, layer: str | None = None, device: str = "cpu") -> Path:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    run = Path(run_dir)
    config, labels, layer, cam = load_run(run, method, layer, device)
    examples = select_examples(str(run / "predictions.csv"), per_class)
    dataset, normalize = examples_dataset(examples, config, labels, manifest, data)

    out = run / "explain"
    (out / method).mkdir(parents=True, exist_ok=True)
    classes = sorted({e["true_label"] for e in examples}, key=labels.index)
    columns = 2 * per_class
    fig, axes = plt.subplots(len(classes), columns, figsize=(2.2 * columns, 2.4 * len(classes)), squeeze=False)
    for ax in axes.flat:
        ax.set_axis_off()
    filled = {label: {"acierto": 0, "error": 0} for label in classes}

    for example, (image, _, _) in zip(examples, dataset):
        class_idx = torch.tensor([labels.index(example["pred_label"])], device=device)
        maps, _ = cam(normalize(image)[None].to(device), class_idx)
        picture = overlay(image.permute(1, 2, 0).numpy(), maps[0].cpu().numpy())
        name = example["sample_id"].replace("/", "_")
        example.update({"method": method, "layer": layer, "file": f"{method}/{name}.png"})

        single, (left, right) = plt.subplots(1, 2, figsize=(6, 3.2))
        left.imshow(image.permute(1, 2, 0).numpy()); right.imshow(picture)
        for ax in (left, right):
            ax.set_axis_off()
        single.suptitle(f"real {example['true_label']} · predicha {example['pred_label']} "
                        f"({float(example['confidence']):.2f}) · {method} en {layer}", fontsize=9)
        single.tight_layout()
        single.savefig(out / example["file"], dpi=150)
        plt.close(single)

        row = classes.index(example["true_label"])
        slot = filled[example["true_label"]][example["kind"]]
        filled[example["true_label"]][example["kind"]] += 1
        ax = axes[row, slot + (per_class if example["kind"] == "error" else 0)]
        ax.imshow(picture)
        color = "tab:green" if example["kind"] == "acierto" else "tab:red"
        ax.set_title(f"{example['true_label']} → {example['pred_label']} ({float(example['confidence']):.2f})",
                     fontsize=8, color=color)

    fig.suptitle(f"{run.name} · {method} en {layer}\nizquierda: aciertos · derecha: errores "
                 "(los de mayor confianza)", fontsize=9)
    fig.tight_layout()
    fig.savefig(out / f"{method}_grid.png", dpi=150)
    plt.close(fig)

    fields = ["sample_id", "true_label", "pred_label", "confidence", "kind", "method", "layer", "file"]
    with open(out / "examples.csv", "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore", lineterminator="\n")
        writer.writeheader()
        writer.writerows(examples)
    return out


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("run_dir", help="carpeta de la corrida, p. ej. experiments/exp-I-s0")
    parser.add_argument("--method", default="gradcam", choices=METHODS)
    parser.add_argument("--per-class", type=int, default=2, help="aciertos y errores por clase")
    parser.add_argument("--data", help="DOES.zip o carpeta con DOES/ (por defecto, la de config.json)")
    parser.add_argument("--manifest", help="manifiesto de recortes (por defecto, el de config.json)")
    parser.add_argument("--layer", help="capa objetivo, p. ej. 'layer4.-1' (por defecto según el modelo)")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--confusions", action="store_true",
                        help="modo confusiones: por par real → predicha, mapas de las dos clases")
    parser.add_argument("--pairs", help="pares REAL:PREDICHA separados por coma, p. ej. E1:E3,E40:E5H")
    parser.add_argument("--top-pairs", type=int, default=6, help="sin --pairs, cuántos pares con más errores")
    parser.add_argument("--per-pair", type=int, default=2, help="errores por par")
    args = parser.parse_args(argv)
    if args.pairs and not args.confusions:
        parser.error("--pairs va con --confusions")
    if args.confusions:
        pairs = parse_pairs(args.pairs) if args.pairs else None
        out = explain_confusions(args.run_dir, args.method, pairs, args.top_pairs, args.per_pair, args.data,
                                 args.manifest, args.layer, args.device)
    else:
        out = explain_run(args.run_dir, args.method, args.per_class, args.data, args.manifest, args.layer,
                          args.device)
    print(f"Mapas en {out}")


if __name__ == "__main__":
    main()

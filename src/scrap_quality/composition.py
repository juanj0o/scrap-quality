"""Composición de cada foto según las predicciones de sus recortes: una segmentación gruesa.

Uso:
    python -m scrap_quality.composition experiments/<run_id>

La etiqueta de DOES es una por foto, pero una pila puede estar mezclada. Juntando las predicciones
de los recortes de cada foto se ve qué fracción del área el modelo asigna a cada clase:

- composition.csv: por foto, la clase real, la dominante, la fracción de recortes de cada clase
  predicha, la homogeneidad (fracción de la clase dominante), la entropía normalizada (0 si todos
  los recortes dicen lo mismo, 1 si se reparten por igual entre todas las clases) y la accuracy
  de sus recortes.
- composition_summary.json: lo mismo promediado por clase real.
- composition_maps.png: con links/positions.csv (python -m scrap_quality.positions), cada foto
  con un color por clase predicha en cada zona. Donde dos recortes se superponen se promedian sus
  probabilidades. Por clase, la foto más homogénea y la menos homogénea (regla fija); con --photos,
  las fotos pedidas (composition_maps_fotos.png).
"""

import argparse
import csv
import io
import json
import math
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from scrap_quality.positions import join_halves, number

COLORS = ["#7f7f7f", "#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd", "#8c564b", "#e377c2", "#17becf"]


def photo_composition(pred_labels: list[str], true_labels: list[str], labels: list[str]) -> dict:
    """Composición de una foto a partir de las clases predichas de sus recortes."""
    counts = Counter(pred_labels)
    n = len(pred_labels)
    fractions = {label: counts[label] / n for label in labels}
    dominant = max(labels, key=lambda label: (counts[label], -labels.index(label)))
    entropy = -sum(f * math.log(f) for f in fractions.values() if f > 0) / math.log(len(labels))
    return {"dominant": dominant, "homogeneity": fractions[dominant], "entropy": entropy,
            "tile_accuracy": sum(p == t for p, t in zip(pred_labels, true_labels)) / n, "n_tiles": n,
            **{f"frac_{label}": fractions[label] for label in labels}}


def probability_map(boxes: list[tuple[int, int, int]], probs: np.ndarray, height: int, width: int) -> np.ndarray:
    """Clase predicha en cada píxel de la foto: promedio de las probabilidades de los recortes que
    lo cubren, argmax. -1 donde no hay recorte."""
    total = np.zeros((height, width, probs.shape[1]))
    count = np.zeros((height, width))
    for (x, y, size), p in zip(boxes, probs):
        total[y:y + size, x:x + size] += p
        count[y:y + size, x:x + size] += 1
    return np.where(count > 0, total.argmax(axis=2), -1)


def select_photos(rows: list[dict]) -> list[str]:
    """Por clase real, la foto más homogénea y la menos homogénea (desempate por id)."""
    by_class = defaultdict(list)
    for r in rows:
        by_class[r["true_label"]].append(r)
    chosen = []
    for label in sorted(by_class):
        ordered = sorted(by_class[label], key=lambda r: (-r["homogeneity"], r["photo"]))
        chosen += list(dict.fromkeys([ordered[0]["photo"], ordered[-1]["photo"]]))
    return chosen


def composition(run_dir: str, manifest: str, raw_manifest: str, positions: str | None, data: str | None,
                split: str = "test", photos: list[str] | None = None) -> Path:
    run = Path(run_dir)
    labels = json.loads((run / "metrics.json").read_text(encoding="utf-8"))["labels"]
    config = json.loads((run / "config.json").read_text(encoding="utf-8"))
    with open(manifest, encoding="utf-8") as handle:
        tile_info = {r["sample_id"]: r for r in csv.DictReader(handle)}

    tiles_of = defaultdict(list)
    with open(run / "predictions.csv", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            info = tile_info.get(row["sample_id"])
            if row["split"] == split and info and info["capture_group"]:
                tiles_of[info["capture_group"]].append({**row, "path": info["relative_path"]})

    rows = []
    for photo in sorted(tiles_of):
        tiles = tiles_of[photo]
        stats = photo_composition([t["pred_label"] for t in tiles], [t["true_label"] for t in tiles], labels)
        rows.append({"photo": photo, "true_label": tiles[0]["true_label"], **stats})
    with open(run / "composition.csv", "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows({k: f"{v:.4f}" if isinstance(v, float) else v for k, v in r.items()} for r in rows)

    summary = {"split": split, "n_photos": len(rows), "per_class": {}}
    for label in labels:
        group = [r for r in rows if r["true_label"] == label]
        if group:
            summary["per_class"][label] = {
                "n_photos": len(group),
                "mean_homogeneity": float(np.mean([r["homogeneity"] for r in group])),
                "mean_entropy": float(np.mean([r["entropy"] for r in group])),
                "mean_tile_accuracy": float(np.mean([r["tile_accuracy"] for r in group])),
                "dominant_is_true": sum(r["dominant"] == label for r in group) / len(group)}
    if len(rows) > 2:
        h, a = [r["homogeneity"] for r in rows], [r["tile_accuracy"] for r in rows]
        summary["corr_homogeneity_tile_accuracy"] = float(np.corrcoef(h, a)[0, 1])
    (run / "composition_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False),
                                                  encoding="utf-8")

    if positions and Path(positions).exists():
        draw_maps(run, rows, tiles_of, labels, positions, raw_manifest, data or config["data"], photos)
    return run


def draw_maps(run: Path, rows: list[dict], tiles_of: dict, labels: list[str], positions: str,
              raw_manifest: str, data: str, photos: list[str] | None = None) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap
    from matplotlib.patches import Patch
    from PIL import Image

    with open(positions, encoding="utf-8") as handle:
        where = {r["tile"]: r for r in csv.DictReader(handle)}
    with open(raw_manifest, encoding="utf-8") as handle:
        raws_of = defaultdict(list)
        for r in csv.DictReader(handle):
            raws_of[r["capture_group"]].append(r["relative_path"])
    by_photo = {r["photo"]: r for r in rows}
    chosen = [p for p in (photos or select_photos(rows)) if p in by_photo and len(raws_of.get(p, [])) == 2]
    if not chosen:
        print("aviso: ninguna de las fotos pedidas tiene recortes ubicados y sus dos raw; no hay mapas")
        return
    cmap = ListedColormap(COLORS[:len(labels)])

    fig, axes = plt.subplots(len(chosen), 2, figsize=(7, 2.9 * len(chosen)), squeeze=False)
    with zipfile.ZipFile(data) as z:
        for (ax_photo, ax_map), photo in zip(axes, chosen):
            left, right = (np.asarray(Image.open(io.BytesIO(z.read(h))).convert("RGB"))
                           for h in sorted(raws_of[photo], key=number))
            located = [t for t in tiles_of[photo] if t["path"] in where]
            layout = where[located[0]["path"]].get("layout", "h") if located else "h"
            picture = np.dstack([join_halves(left[..., c], right[..., c], layout) for c in range(3)])
            boxes = [(int(where[t["path"]]["x"]), int(where[t["path"]]["y"]), int(where[t["path"]]["size"]))
                     for t in located]
            probs = np.array([[float(t[f"prob_{label}"]) for label in labels] for t in located])
            label_map = probability_map(boxes, probs, *picture.shape[:2])
            r = by_photo[photo]
            ax_photo.imshow(picture)
            ax_photo.set_xlabel(f"{photo} · real {r['true_label']}", fontsize=8)
            ax_map.imshow(picture)
            ax_map.imshow(np.ma.masked_less(label_map, 0), cmap=cmap, vmin=-0.5, vmax=len(labels) - 0.5,
                          alpha=0.55, interpolation="nearest")
            ax_map.set_xlabel(f"dominante {r['dominant']} · homogeneidad {r['homogeneity']:.2f}", fontsize=8)
            for ax in (ax_photo, ax_map):
                ax.set_xticks([])
                ax.set_yticks([])
    fig.legend(handles=[Patch(color=COLORS[i], label=label) for i, label in enumerate(labels)],
               loc="upper center", ncol=len(labels), fontsize=8, frameon=False)
    fig.tight_layout(rect=(0, 0, 1, 1 - 0.35 / (2.9 * len(chosen))))
    fig.savefig(run / ("composition_maps_fotos.png" if photos else "composition_maps.png"), dpi=150,
                bbox_inches="tight")
    plt.close(fig)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("run_dir")
    parser.add_argument("--manifest", default="manifests/does-v1/tiles.csv")
    parser.add_argument("--raw-manifest", default="manifests/does-v1/raw.csv")
    parser.add_argument("--positions", default="links/positions.csv",
                        help="sin este archivo solo se calcula la composición, sin mapas")
    parser.add_argument("--data", help="ZIP de DOES (por defecto, el de config.json)")
    parser.add_argument("--split", default="test", choices=["val", "test"])
    parser.add_argument("--photos", help="fotos a mapear separadas por coma, p. ej. TEST/E1/18,TEST/E3/8 "
                                         "(deja composition_maps_fotos.png en lugar de la selección fija)")
    args = parser.parse_args(argv)
    photos = [p.strip() for p in args.photos.split(",")] if args.photos else None
    run = composition(args.run_dir, args.manifest, args.raw_manifest, args.positions, args.data, args.split, photos)
    summary = json.loads((run / "composition_summary.json").read_text(encoding="utf-8"))
    for label, s in summary["per_class"].items():
        print(f"{label:5s} {s['n_photos']:3d} fotos · homogeneidad media {s['mean_homogeneity']:.2f} · "
              f"accuracy de recortes {s['mean_tile_accuracy']:.2f} · dominante = real en "
              f"{s['dominant_is_true']:.0%}")
    print(f"Resultados en {run}")


if __name__ == "__main__":
    main()

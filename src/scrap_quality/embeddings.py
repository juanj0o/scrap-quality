"""Proyección en 2D (PCA y t-SNE) de las características que la red extrae antes de clasificar.

Uso:
    python -m scrap_quality.embeddings experiments/<run_id>

Toma la entrada de la capa de clasificación (el vector que la red resume de cada recorte) para
los recortes de test, hasta --per-class por clase con una muestra fija. Los vectores se
normalizan a norma 1, así la distancia mide el ángulo entre ellos. Deja en la carpeta de la corrida:

- embeddings.png: PCA a la izquierda y t-SNE a la derecha, un color por clase real.
- embeddings.csv: coordenadas de cada recorte, con su clase real y la predicha.
- embeddings_summary.json: por clase, la pureza de vecinos (fracción de sus --neighbors vecinos
  más cercanos de otras fotos que son de la misma clase) y la clase vecina más frecuente. Es la
  versión numérica de lo que se ve en el gráfico: qué clases quedan separadas y cuáles se mezclan.
  Los vecinos de la misma foto no cuentan, porque en el gráfico los recortes de una foto suelen
  formar un grupo propio aunque la clase no se distinga.
"""

import argparse
import csv
import json
import random
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch
from torchvision import transforms

from scrap_quality.composition import COLORS
from scrap_quality.data import DOESDataset
from scrap_quality.models import build_model, head_module


def sample_rows(predictions_csv: str, split: str, per_class: int, seed: int) -> list[dict]:
    """Hasta per_class recortes por clase real, elegidos al azar con semilla fija."""
    by_class = defaultdict(list)
    with open(predictions_csv, encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            if row["split"] == split:
                by_class[row["true_label"]].append(row)
    rng = random.Random(seed)
    chosen = []
    for label in sorted(by_class):
        group = sorted(by_class[label], key=lambda r: r["sample_id"])
        rng.shuffle(group)
        chosen += group[:per_class]
    return chosen


@torch.no_grad()
def extract_features(model, loader, device) -> np.ndarray:
    """Entrada de la capa de clasificación para cada imagen del loader."""
    captured = []
    hook = head_module(model).register_forward_pre_hook(lambda module, inputs: captured.append(inputs[0].cpu()))
    model.eval()
    for x, _, _ in loader:
        model(x.to(device))
    hook.remove()
    return torch.cat(captured).flatten(1).numpy()


def neighbor_purity(features: np.ndarray, labels: list[str], k: int, photos: list[str] | None = None) -> dict:
    """Por clase, fracción de los k vecinos más cercanos (coseno) que son de la misma clase.

    Con photos, solo cuentan vecinos de otras fotos: los recortes de una misma foto se parecen
    entre sí por la luz y la pila, y contarlos inflaría la pureza sin decir nada de la clase."""
    unit = features / np.linalg.norm(features, axis=1, keepdims=True).clip(1e-12)
    similarity = unit @ unit.T
    np.fill_diagonal(similarity, -np.inf)
    if photos is not None:
        same = np.array(photos)[:, None] == np.array(photos)[None, :]
        similarity[same] = -np.inf
    neighbors = np.argsort(-similarity, axis=1)[:, :k]
    valid = np.take_along_axis(similarity, neighbors, axis=1) > -np.inf
    result = {}
    for label in sorted(set(labels)):
        rows = [i for i, l in enumerate(labels) if l == label]
        counts = Counter(labels[j] for i in rows for j, ok in zip(neighbors[i], valid[i]) if ok)
        others = [(c, n) for c, n in counts.most_common() if c != label]
        total = sum(counts.values())
        result[label] = {"n": len(rows), "purity": counts[label] / total if total else float("nan"),
                         "closest_other": others[0][0] if others else None}
    return result


def embeddings(run_dir: str, split: str = "test", per_class: int = 400, perplexity: float = 30,
               neighbors: int = 10, seed: int = 0, data: str | None = None, manifest: str | None = None,
               device: str = "cpu", batch_size: int = 64) -> Path:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from sklearn.decomposition import PCA
    from sklearn.manifold import TSNE

    run = Path(run_dir)
    config = json.loads((run / "config.json").read_text(encoding="utf-8"))
    labels = json.loads((run / "metrics.json").read_text(encoding="utf-8"))["labels"]
    model = build_model(config["model"], len(labels), pretrained=False)
    model.load_state_dict(torch.load(run / "best.pt", map_location=device, weights_only=True))
    model.to(device)

    chosen = sample_rows(str(run / "predictions.csv"), split, per_class, seed)
    with open(manifest or config["manifest"], encoding="utf-8") as handle:
        by_id = {r["sample_id"]: r for r in csv.DictReader(handle)}
    tf = transforms.Compose([transforms.Resize(config["img_size"]), transforms.ToTensor(),
                             transforms.Normalize(config["normalization"]["mean"], config["normalization"]["std"])])
    dataset = DOESDataset([by_id[r["sample_id"]] for r in chosen], data or config["data"], labels, tf)
    loader = torch.utils.data.DataLoader(dataset, batch_size=batch_size)
    features = extract_features(model, loader, device)
    unit = features / np.linalg.norm(features, axis=1, keepdims=True).clip(1e-12)

    pca = PCA(n_components=2, random_state=seed).fit(unit)
    pca_xy = pca.transform(unit)
    tsne_xy = TSNE(n_components=2, perplexity=min(perplexity, len(unit) - 1), init="pca",
                   random_state=seed).fit_transform(unit)
    true = [r["true_label"] for r in chosen]
    photos = [by_id[r["sample_id"]].get("capture_group") or r["sample_id"] for r in chosen]

    with open(run / "embeddings.csv", "w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(["sample_id", "true_label", "pred_label", "pca1", "pca2", "tsne1", "tsne2"])
        for r, (p1, p2), (t1, t2) in zip(chosen, pca_xy, tsne_xy):
            writer.writerow([r["sample_id"], r["true_label"], r["pred_label"],
                             f"{p1:.5f}", f"{p2:.5f}", f"{t1:.5f}", f"{t2:.5f}"])
    summary = {"split": split, "n": len(chosen), "feature_dim": int(features.shape[1]),
               "pca_explained_variance": [float(v) for v in pca.explained_variance_ratio_],
               "neighbors": neighbors, "neighbors_from_other_photos": True,
               "per_class": neighbor_purity(features, true, min(neighbors, len(true) - 1), photos)}
    (run / "embeddings_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    fig, (ax_pca, ax_tsne) = plt.subplots(1, 2, figsize=(11, 5))
    for i, label in enumerate(labels):
        mask = np.array([t == label for t in true])
        if mask.any():
            for ax, xy in ((ax_pca, pca_xy), (ax_tsne, tsne_xy)):
                ax.scatter(xy[mask, 0], xy[mask, 1], s=4, color=COLORS[i], label=label, alpha=0.7)
    variance = pca.explained_variance_ratio_
    ax_pca.set_xlabel(f"PC1 ({variance[0]:.0%} de la varianza)")
    ax_pca.set_ylabel(f"PC2 ({variance[1]:.0%} de la varianza)")
    ax_tsne.set_xlabel("t-SNE 1")
    ax_tsne.set_ylabel("t-SNE 2")
    ax_tsne.legend(markerscale=3, fontsize=8, frameon=False, loc="center left", bbox_to_anchor=(1, 0.5))
    fig.tight_layout()
    fig.savefig(run / "embeddings.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    return run


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("run_dir")
    parser.add_argument("--split", default="test", choices=["val", "test"])
    parser.add_argument("--per-class", type=int, default=400, help="recortes por clase como máximo")
    parser.add_argument("--perplexity", type=float, default=30)
    parser.add_argument("--neighbors", type=int, default=10, help="vecinos para la pureza por clase")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--data", help="ZIP de DOES (por defecto, el de config.json)")
    parser.add_argument("--manifest", help="manifiesto (por defecto, el de config.json)")
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args(argv)
    run = embeddings(args.run_dir, args.split, args.per_class, args.perplexity, args.neighbors, args.seed,
                     args.data, args.manifest, args.device)
    summary = json.loads((run / "embeddings_summary.json").read_text(encoding="utf-8"))
    for label, s in summary["per_class"].items():
        print(f"{label:5s} pureza de vecinos {s['purity']:.2f} · clase vecina más frecuente {s['closest_other']}")
    print(f"Resultados en {run}")


if __name__ == "__main__":
    main()

"""Ensamble de corridas ya entrenadas: promedio de las probabilidades de sus predicciones.

Uso:
    python -m scrap_quality.ensemble experiments/ensemble-convnext-ft \\
        <corrida_s0> <corrida_s1> <corrida_s2>

Pensado para semillas de una misma configuración: cada recorte recibe el promedio de las
probabilidades de todas las corridas y se predice la clase de mayor probabilidad. No necesita GPU
ni las imágenes, solo los predictions.csv. Deja en la carpeta de salida config.json,
metrics.json (con las métricas de cada corrida y su media, para comparar) y predictions.csv con
el formato de train.py, así que python -m scrap_quality.aggregate <salida> da la predicción por foto.
"""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from scrap_quality.train import summarize


def read_predictions(run: Path, labels: list[str]) -> dict:
    with open(run / "predictions.csv", encoding="utf-8") as handle:
        return {(r["split"], r["sample_id"]): (r["true_label"], np.array([float(r[f"prob_{l}"]) for l in labels]))
                for r in csv.DictReader(handle)}


def ensemble(out_dir: str, run_dirs: list[str]) -> Path:
    runs = [Path(r) for r in run_dirs]
    configs = [json.loads((r / "config.json").read_text(encoding="utf-8")) for r in runs]
    labels = configs[0]["labels"]
    if any(c["labels"] != labels for c in configs):
        raise ValueError("Las corridas no tienen las mismas clases")
    predictions = [read_predictions(r, labels) for r in runs]
    keys = sorted(set.intersection(*(set(p) for p in predictions)))
    if len(keys) != len(predictions[0]):
        raise ValueError("Las corridas no predicen los mismos recortes")

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    metrics = {"run_id": out.name, "unit": "tile", "labels": labels, "members": [c["run_id"] for c in configs],
               "ensemble": "promedio de probabilidades"}
    with open(out / "predictions.csv", "w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(["sample_id", "split", "true_label", "pred_label", "confidence",
                         *[f"prob_{label}" for label in labels]])
        for split in sorted({s for s, _ in keys}):
            split_keys = [k for k in keys if k[0] == split]
            targets = [labels.index(predictions[0][k][0]) for k in split_keys]
            members = [np.stack([p[k][1] for k in split_keys]) for p in predictions]
            mean = np.mean(members, axis=0)
            each = [summarize(targets, m, labels) for m in members]
            metrics[split] = {"n": len(split_keys), **summarize(targets, mean, labels),
                              "members_accuracy": [e["accuracy"] for e in each],
                              "members_mean_accuracy": float(np.mean([e["accuracy"] for e in each])),
                              "members_std_accuracy": float(np.std([e["accuracy"] for e in each], ddof=1))
                              if len(each) > 1 else 0.0}
            for (_, sample_id), t, p in zip(split_keys, targets, mean):
                writer.writerow([sample_id, split, labels[t], labels[p.argmax()], f"{p.max():.5f}",
                                 *[f"{v:.5f}" for v in p]])
    config = {**configs[0], "run_id": out.name, "members": metrics["members"]}
    (out / "config.json").write_text(json.dumps(config, indent=2, ensure_ascii=False), encoding="utf-8")
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8")
    return out


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("out_dir")
    parser.add_argument("run_dirs", nargs="+")
    args = parser.parse_args(argv)
    out = ensemble(args.out_dir, args.run_dirs)
    metrics = json.loads((out / "metrics.json").read_text(encoding="utf-8"))
    for split in ("val", "test"):
        if split in metrics:
            m = metrics[split]
            members = ", ".join(f"{a:.4f}" for a in m["members_accuracy"])
            print(f"{split}: ensamble {m['accuracy']:.4f} · corridas {members} "
                  f"(media {m['members_mean_accuracy']:.4f} ± {m['members_std_accuracy']:.4f})")
    print(f"Resultados en {out}. Predicción por foto: python -m scrap_quality.aggregate {out}")


if __name__ == "__main__":
    main()

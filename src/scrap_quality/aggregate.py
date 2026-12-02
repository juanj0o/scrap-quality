"""Predicción por foto completa a partir de las predicciones por recorte de una corrida.

Uso:
    python -m scrap_quality.aggregate experiments/<run_id>

Combina los recortes de cada foto (capture_group del manifiesto) por promedio de probabilidades
y por voto mayoritario. Deja pile_metrics.json y pile_predictions.csv en la carpeta de la corrida.
Los recortes sin foto conocida se ignoran.
"""

import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path

from scrap_quality.evaluation import classification_metrics


def aggregate(run_dir: str, manifest: str, split: str = "test") -> dict:
    run = Path(run_dir)
    labels = json.loads((run / "metrics.json").read_text(encoding="utf-8"))["labels"]
    with open(manifest, encoding="utf-8") as handle:
        photo_of = {r["sample_id"]: r["capture_group"] for r in csv.DictReader(handle)}

    probs, votes, truth = defaultdict(list), defaultdict(Counter), {}
    with open(run / "predictions.csv", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            photo = photo_of.get(row["sample_id"])
            if row["split"] != split or not photo:
                continue
            probs[photo].append([float(row[f"prob_{label}"]) for label in labels])
            votes[photo][row["pred_label"]] += 1
            truth[photo] = row["true_label"]

    photos = sorted(probs)
    mean_pred = {}
    for p in photos:
        mean = [sum(col) / len(col) for col in zip(*probs[p])]
        mean_pred[p] = labels[max(range(len(labels)), key=mean.__getitem__)]
    vote_pred = {p: votes[p].most_common(1)[0][0] for p in photos}
    y_true = [truth[p] for p in photos]
    result = {"unit": "pile", "split": split, "n_photos": len(photos), "labels": labels,
              "mean_probability": classification_metrics(y_true, [mean_pred[p] for p in photos], labels),
              "majority_vote": classification_metrics(y_true, [vote_pred[p] for p in photos], labels)}

    (run / "pile_metrics.json").write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    with open(run / "pile_predictions.csv", "w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(["photo", "true_label", "pred_mean_probability", "pred_majority_vote", "n_tiles"])
        for p in photos:
            writer.writerow([p, truth[p], mean_pred[p], vote_pred[p], len(probs[p])])
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("run_dir")
    parser.add_argument("--manifest", default="manifests/does-v1/tiles.csv")
    parser.add_argument("--split", default="test", choices=["val", "test"])
    args = parser.parse_args(argv)
    result = aggregate(args.run_dir, args.manifest, args.split)
    for method in ("mean_probability", "majority_vote"):
        m = result[method]
        print(f"{method}: {result['n_photos']} fotos, accuracy {m['accuracy']:.4f}, "
              f"accuracy balanceada {m['balanced_accuracy']:.4f}")


if __name__ == "__main__":
    main()

import csv
import io
import json
import zipfile

import pytest

torch = pytest.importorskip("torch")
np = pytest.importorskip("numpy")
pytest.importorskip("sklearn")
pytest.importorskip("matplotlib")

from PIL import Image

from scrap_quality.embeddings import embeddings, neighbor_purity, sample_rows
from scrap_quality.models import build_model


def test_neighbor_purity_is_one_for_separated_classes_and_names_the_closest_other():
    features = np.array([[1, 0], [0.9, 0.1], [0.95, 0.05], [0, 1], [0.1, 0.9], [0.6, 0.6]])
    result = neighbor_purity(features, ["a", "a", "a", "b", "b", "b"], k=2)
    assert result["a"]["purity"] == 1 and result["a"]["closest_other"] is None
    assert result["b"]["purity"] < 1 and result["b"]["closest_other"] == "a"


def test_neighbor_purity_ignores_neighbors_from_the_same_photo():
    # dos fotos de clases distintas, pero cada recorte es casi igual a los de su propia foto
    features = np.array([[1, 0], [0.99, 0.01], [0.7, 0.7], [0.69, 0.71]])
    labels, photos = ["a", "a", "b", "b"], ["p1", "p1", "p2", "p2"]
    assert neighbor_purity(features, labels, k=1)["a"]["purity"] == 1
    assert neighbor_purity(features, labels, k=1, photos=photos)["a"]["purity"] == 0


def test_sample_rows_caps_each_class_with_a_fixed_seed(tmp_path):
    path = tmp_path / "predictions.csv"
    with open(path, "w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["sample_id", "split", "true_label", "pred_label"])
        for i in range(10):
            writer.writerow([f"e1-{i}", "test", "E1", "E1"])
        writer.writerow(["e2-0", "test", "E2", "E1"])
        writer.writerow(["v", "val", "E2", "E2"])
    first = sample_rows(str(path), "test", 3, seed=0)
    assert [r["sample_id"] for r in first] == [r["sample_id"] for r in sample_rows(str(path), "test", 3, seed=0)]
    assert sum(r["true_label"] == "E1" for r in first) == 3 and [r["sample_id"] for r in first][-1] == "e2-0"


def test_embeddings_end_to_end(tmp_path):
    labels = ["E1", "E2", "E3"]
    manifest, archive, run = tmp_path / "tiles.csv", tmp_path / "DOES.zip", tmp_path / "run"
    run.mkdir()
    rng = np.random.default_rng(0)
    with zipfile.ZipFile(archive, "w") as z, open(manifest, "w", newline="") as m, \
            open(run / "predictions.csv", "w", newline="") as p:
        tiles, preds = csv.writer(m), csv.writer(p)
        tiles.writerow(["sample_id", "grade", "split", "relative_path"])
        preds.writerow(["sample_id", "split", "true_label", "pred_label"])
        for c, grade in enumerate(labels):
            for i in range(8):
                pixels = np.clip(rng.normal(60 + 70 * c, 10, (32, 32, 3)), 0, 255).astype(np.uint8)
                buffer = io.BytesIO()
                Image.fromarray(pixels).save(buffer, "PNG")
                z.writestr(f"DOES/{grade}_{i}.png", buffer.getvalue())
                tiles.writerow([f"{grade}-{i}", grade, "test", f"DOES/{grade}_{i}.png"])
                preds.writerow([f"{grade}-{i}", "test", grade, grade])
    torch.manual_seed(0)
    torch.save(build_model("texture_cnn", 3).state_dict(), run / "best.pt")
    (run / "config.json").write_text(json.dumps({
        "model": "texture_cnn", "img_size": 32, "manifest": str(manifest), "data": str(archive),
        "normalization": {"mean": [0.5] * 3, "std": [0.25] * 3}}))
    (run / "metrics.json").write_text(json.dumps({"labels": labels}))

    embeddings(str(run), per_class=8, perplexity=5, neighbors=3)
    summary = json.loads((run / "embeddings_summary.json").read_text())
    assert summary["n"] == 24 and summary["feature_dim"] == 256
    assert all(s["purity"] > 0.9 for s in summary["per_class"].values())  # colores bien distintos
    assert (run / "embeddings.png").exists()
    with open(run / "embeddings.csv") as handle:
        assert len(list(csv.DictReader(handle))) == 24

import csv
import io
import json
import zipfile

import pytest

torch = pytest.importorskip("torch")
np = pytest.importorskip("numpy")

from PIL import Image

from scrap_quality.models import build_model
from scrap_quality.tta import dihedral_views, tta


def test_dihedral_views_are_the_eight_distinct_symmetries():
    x = torch.arange(9.0).reshape(1, 1, 3, 3)
    views = dihedral_views(x)
    assert len(views) == 8 and torch.equal(views[0], x)
    assert len({tuple(v.flatten().tolist()) for v in views}) == 8


def test_tta_writes_a_run_folder_that_aggregate_can_read(tmp_path):
    labels = ["BG", "E1", "E2"]
    manifest, archive, run = tmp_path / "tiles.csv", tmp_path / "DOES.zip", tmp_path / "run"
    run.mkdir()
    rng = np.random.default_rng(0)
    with zipfile.ZipFile(archive, "w") as z, open(manifest, "w", newline="") as m:
        writer = csv.writer(m)
        writer.writerow(["sample_id", "grade", "split", "relative_path", "capture_group"])
        for split in ("val", "test"):
            for c, grade in enumerate(labels[1:], 1):
                for i in range(4):
                    pixels = np.clip(rng.normal(60 * c, 20, (32, 32, 3)), 0, 255).astype(np.uint8)
                    buffer = io.BytesIO()
                    Image.fromarray(pixels).save(buffer, "PNG")
                    path = f"DOES/{split}/{grade}_{i}.png"
                    z.writestr(path, buffer.getvalue())
                    writer.writerow([f"{split}-{grade}-{i}", grade, split, path, f"{split}/{grade}/1"])
    torch.manual_seed(0)
    torch.save(build_model("texture_cnn", 3).state_dict(), run / "best.pt")
    config = {"run_id": "r", "model": "texture_cnn", "labels": labels, "img_size": 32, "manifest": str(manifest),
              "data": str(archive), "normalization": {"mean": [0.5] * 3, "std": [0.25] * 3}}
    (run / "config.json").write_text(json.dumps(config))
    (run / "metrics.json").write_text(json.dumps({"labels": labels, "best_epoch": 3}))

    out = tta(str(run), device="cpu", workers=0)
    metrics = json.loads((out / "metrics.json").read_text())
    assert metrics["test"]["n"] == 8 and "without_tta" in metrics["test"]
    with open(out / "predictions.csv") as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == 16 and {r["split"] for r in rows} == {"val", "test"}

    from scrap_quality.aggregate import aggregate
    assert aggregate(str(out), str(manifest))["n_photos"] == 2

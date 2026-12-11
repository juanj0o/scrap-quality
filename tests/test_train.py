import csv
import io
import json
import math
import zipfile

import pytest

torch = pytest.importorskip("torch")
from PIL import Image

from scrap_quality.models import build_model
from scrap_quality.train import main


@pytest.mark.parametrize("skip_test, raw", [(True, False), (False, False), (False, True)])
def test_train_writes_predictions_for_requested_splits(tmp_path, skip_test, raw):
    archive = tmp_path / "DOES.zip"
    manifest = tmp_path / "tiles.csv"
    rows = []
    with zipfile.ZipFile(archive, "w") as zip_handle:
        for split in ("train", "val", "test"):
            for grade, pixel in (("E1", 32), ("E2", 224)):
                sample_id = f"{split}-{grade}"
                filename = f"{sample_id}.png"
                rows.append([sample_id, split, grade, filename])
                if split == "test" and skip_test:
                    continue
                image = Image.new("RGB", (32, 32), (pixel, pixel, pixel))
                with io.BytesIO() as buffer:
                    image.save(buffer, format="PNG")
                    zip_handle.writestr(filename, buffer.getvalue())
    with manifest.open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["sample_id", "split", "grade", "relative_path"])
        writer.writerows(rows)

    args = [
        "--run-id", "train-test", "--out", str(tmp_path),
        "--manifest", str(manifest), "--data", str(archive), "--device", "cpu",
        "--img-size", "32", "--batch-size", "2", "--epochs", "1", "--workers", "0",
        "--max-per-class", "1", "--class-weights", "inverse",
    ]
    if raw:
        tile_manifest = tmp_path / "extra-test.csv"
        tile_manifest.write_text(
            "sample_id,split,grade,relative_path\n"
            "tile-E1,test,E1,test-E1.png\n"
            "tile-E2,test,E2,test-E2.png\n"
        )
        args.extend(["--unit", "raw", "--test-tiles-manifest", str(tile_manifest)])
    main(args + (["--skip-test"] if skip_test else []))

    run = tmp_path / "train-test"
    metrics = json.loads((run / "metrics.json").read_text())
    config = json.loads((run / "config.json").read_text())
    assert config["dtype"] == "float32"
    expected_splits = {"val"} if skip_test else {"val", "test"}
    assert metrics["unit"] == ("raw" if raw else "tile")
    if raw:
        expected_splits.add("test_tiles")
        assert metrics["test_tiles"]["unit"] == "tile"
        rows.extend([["tile-E1", "test_tiles", "E1", ""], ["tile-E2", "test_tiles", "E2", ""]])
    assert config["n_samples"] == dict.fromkeys({"train", *expected_splits}, 2)
    assert metrics["best_epoch"] == 1
    assert ({"val", "test", "test_tiles"} & metrics.keys()) == expected_splits
    with (run / "predictions.csv").open() as handle:
        predictions = list(csv.DictReader(handle))
    assert sorted(row["sample_id"] for row in predictions) == sorted(
        sample_id for sample_id, split, _, _ in rows if split in expected_splits
    )
    with (run / "history.csv").open() as handle:
        [epoch] = list(csv.DictReader(handle))
    assert all(math.isfinite(float(epoch[key])) for key in ("train_loss", "val_loss"))
    assert all(float(epoch[key]) > 0 for key in ("train_seconds", "val_seconds"))

    model = build_model("preact_resnet18", 9)
    model.load_state_dict(torch.load(run / "best.pt", weights_only=True))

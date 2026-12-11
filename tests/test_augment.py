import csv
import io
import json
import zipfile

import pytest

torch = pytest.importorskip("torch")
from PIL import Image

from scrap_quality.data import DOESDataset, sample_weights
from scrap_quality.train import build_augment, expected_draws, main


def test_sample_weights_follow_the_chosen_rule():
    targets = [0, 0, 0, 0, 1]
    assert sample_weights(targets, "shuffle") is None
    assert sample_weights(targets, "balanced") == [0.25] * 4 + [1.0]
    assert sample_weights(targets, "sqrt") == pytest.approx([0.5] * 4 + [1.0])


def test_expected_draws_keep_epoch_length_and_balance_classes():
    targets, labels = [0] * 9 + [1], ["E1", "E40"]
    assert expected_draws(targets, None, labels) == {"E1": 9, "E40": 1}
    assert expected_draws(targets, sample_weights(targets, "balanced"), labels) == {"E1": 5, "E40": 5}


def test_augment_keeps_shape_and_does_not_touch_colors():
    x = torch.rand(3, 32, 32)
    for name in ("flip_rot90", "flip_rot90_crop"):
        y = build_augment(name, 32)(x)
        assert y.shape == x.shape
    flips = build_augment("flip_rot90", 32)(x)
    assert torch.allclose(flips.sum(dim=(1, 2)), x.sum(dim=(1, 2)), atol=1e-4)  # solo mueve píxeles
    assert build_augment("none", 32) is None


def write_zip(tmp_path, grades):
    archive, rows = tmp_path / "DOES.zip", []
    with zipfile.ZipFile(archive, "w") as z:
        for i, grade in enumerate(grades):
            image = Image.new("RGB", (8, 8))
            image.putpixel((0, 0), (255, 255, 255))  # un punto en la esquina, para ver si se movió
            buffer = io.BytesIO()
            image.save(buffer, "PNG")
            z.writestr(f"{i}.png", buffer.getvalue())
            rows.append({"sample_id": str(i), "grade": grade, "split": "train", "relative_path": f"{i}.png"})
    return archive, rows


def test_only_the_listed_classes_are_augmented(tmp_path):
    from torchvision import transforms

    archive, rows = write_zip(tmp_path, ["E1", "E40"])
    moved = lambda x: torch.flip(x, dims=(2,))
    dataset = DOESDataset(rows, str(archive), ["E1", "E40"], transforms.ToTensor(), moved, ["E40"])
    common, rare = dataset[0][0], dataset[1][0]
    assert common[0, 0, 0] == 1 and rare[0, 0, -1] == 1


def test_train_with_targeted_augment_and_sampler(tmp_path):
    archive = tmp_path / "DOES.zip"
    manifest = tmp_path / "tiles.csv"
    with zipfile.ZipFile(archive, "w") as z, manifest.open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["sample_id", "split", "grade", "relative_path"])
        for split in ("train", "val"):
            for grade, pixel, n in (("E1", 32, 3), ("E40", 224, 1)):
                for k in range(n):
                    name = f"{split}-{grade}-{k}.png"
                    buffer = io.BytesIO()
                    Image.new("RGB", (32, 32), (pixel, pixel, pixel)).save(buffer, "PNG")
                    z.writestr(name, buffer.getvalue())
                    writer.writerow([name, split, grade, name])
    main(["--run-id", "aug", "--out", str(tmp_path), "--manifest", str(manifest), "--data", str(archive),
          "--device", "cpu", "--img-size", "32", "--batch-size", "2", "--epochs", "1", "--workers", "0",
          "--skip-test", "--augment", "flip_rot90_crop", "--augment-classes", "E40", "--sampler", "balanced"])
    config = json.loads((tmp_path / "aug" / "config.json").read_text())
    assert config["augment_classes"] == "E40" and config["sampler"] == "balanced"
    assert config["train_draws_per_epoch"] == {"E1": 2.0, "E40": 2.0}


@pytest.mark.parametrize("extra", [["--augment-classes", "E99", "--augment", "flip_rot90"],
                                   ["--augment-classes", "E40"]])
def test_bad_augment_options_are_rejected(extra):
    with pytest.raises(SystemExit):
        main(["--run-id", "x", *extra])

import csv
import io
import json
import zipfile

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("matplotlib")

from PIL import Image

from scrap_quality.explain import (CAM, TARGET_LAYERS, explain_confusions, explain_run, map_correlation,
                                   normalize_maps, parse_pairs, resolve_layer, select_confusions, select_examples)
from scrap_quality.models import MODELS, build_model


class Spotlight(torch.nn.Module):
    """Logit de la clase 1 = suma de la activación dentro de una máscara; clase 0 = constante."""

    def __init__(self, mask):
        super().__init__()
        self.features = torch.nn.Conv2d(3, 1, 1, bias=False)
        torch.nn.init.ones_(self.features.weight)
        self.register_buffer("mask", mask)

    def forward(self, x):
        a = self.features(x)
        return torch.stack([torch.zeros(len(x)), (a[:, 0] * self.mask).sum(dim=(1, 2))], dim=1)


def bright(*corners):
    x = torch.zeros(1, 3, 8, 8)
    for r, c in corners:
        x[:, :, r:r + 2, c:c + 2] = 1.0
    return x


def test_layercam_follows_the_region_that_drives_the_class():
    mask = torch.zeros(8, 8)
    mask[6:, 6:] = 1.0  # solo la esquina inferior derecha suma a la clase 1
    model = Spotlight(mask)
    cam, _ = CAM(model, model.features, "layercam")(bright((0, 0), (6, 6)), torch.tensor([1]))
    assert cam[0, 6:, 6:].mean() > 0.9 and cam[0, :2, :2].max() < 0.1


def test_gradcam_highlights_the_bright_region():
    model = Spotlight(torch.ones(8, 8))
    cam, _ = CAM(model, model.features, "gradcam")(bright((0, 0)), torch.tensor([1]))
    assert cam[0, :2, :2].mean() > 0.9 and cam[0, 5:, 5:].max() < 0.1


@pytest.mark.parametrize("name", sorted(TARGET_LAYERS))
@pytest.mark.parametrize("method", ["gradcam", "layercam"])
def test_real_models_give_normalized_maps_of_input_size(name, method):
    model = build_model(name, num_classes=9)
    cam, probs = CAM(model, resolve_layer(model, TARGET_LAYERS[name]), method)(torch.randn(2, 3, 64, 64))
    assert cam.shape == (2, 64, 64) and probs.shape == (2, 9)
    assert cam.min() >= 0 and cam.max() <= 1 + 1e-6


def test_every_convolutional_model_has_a_default_layer():
    # vit_b_16 no tiene capa convolucional: le corresponde attention rollout
    assert set(TARGET_LAYERS) == set(MODELS) - {"vit_b_16"}


def test_flat_maps_stay_flat_instead_of_amplifying_rounding_noise():
    noisy_constant = 3.0 + 1e-7 * torch.randn(1, 16, 16)
    assert normalize_maps(noisy_constant).abs().max() == 0
    ramp = torch.linspace(0, 2, 16).repeat(16, 1)[None]
    assert normalize_maps(ramp).min() == 0 and normalize_maps(ramp).max() == 1


def test_one_by_one_feature_map_gives_flat_map():
    model = build_model("resnet18", num_classes=9)  # 32 px -> layer4 de 1x1
    cam, _ = CAM(model, resolve_layer(model, "layer4.-1"))(torch.randn(1, 3, 32, 32))
    assert cam.abs().max() == 0


def write_predictions(path, rows):
    labels = ["E1", "E2"]
    with open(path, "w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["sample_id", "split", "true_label", "pred_label", "confidence", *[f"prob_{l}" for l in labels]])
        for sid, split, true, pred, conf in rows:
            writer.writerow([sid, split, true, pred, conf, conf, 1 - conf])


def test_selection_rule_is_fixed_and_ignores_validation(tmp_path):
    path = tmp_path / "predictions.csv"
    write_predictions(path, [
        ("a", "test", "E1", "E1", 0.6), ("b", "test", "E1", "E1", 0.9), ("c", "test", "E1", "E2", 0.8),
        ("d", "test", "E1", "E2", 0.7), ("e", "val", "E1", "E1", 0.99), ("f", "test", "E2", "E2", 0.5),
    ])
    chosen = select_examples(str(path), per_class=1)
    assert [(e["sample_id"], e["kind"]) for e in chosen] == [("b", "acierto"), ("c", "error"), ("f", "acierto")]


def test_explain_run_end_to_end(tmp_path):
    labels = ["E1", "E2"]
    manifest, archive = tmp_path / "tiles.csv", tmp_path / "DOES.zip"
    with zipfile.ZipFile(archive, "w") as z, open(manifest, "w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["sample_id", "grade", "split", "relative_path"])
        for i, grade in enumerate(["E1", "E1", "E2"]):
            buffer = io.BytesIO()
            Image.new("RGB", (40, 40), (60 * i, 100, 200)).save(buffer, "PNG")
            z.writestr(f"DOES/{i}.png", buffer.getvalue())
            writer.writerow([f"test/tiles/{grade}/{i}", grade, "test", f"DOES/{i}.png"])
    run = tmp_path / "run"
    run.mkdir()
    torch.save(build_model("resnet18", 2).state_dict(), run / "best.pt")
    (run / "config.json").write_text(json.dumps({
        "model": "resnet18", "img_size": 32, "manifest": str(manifest), "data": str(archive),
        "normalization": {"mean": [0.5] * 3, "std": [0.25] * 3}}))
    (run / "metrics.json").write_text(json.dumps({"labels": labels}))
    write_predictions(run / "predictions.csv", [
        ("test/tiles/E1/0", "test", "E1", "E1", 0.8), ("test/tiles/E1/1", "test", "E1", "E2", 0.6),
        ("test/tiles/E2/2", "test", "E2", "E2", 0.7)])

    out = explain_run(str(run), "layercam", per_class=1)
    assert (out / "layercam_grid.png").exists()
    with open(out / "examples.csv") as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == 3 and all((out / r["file"]).exists() for r in rows)
    assert {r["layer"] for r in rows} == {"layer4.-1"}


def test_confusions_pick_the_pairs_with_most_errors_and_a_reference_hit(tmp_path):
    path = tmp_path / "predictions.csv"
    write_predictions(path, [
        ("a", "test", "E1", "E2", 0.6), ("b", "test", "E1", "E2", 0.9), ("c", "test", "E1", "E2", 0.7),
        ("d", "test", "E2", "E1", 0.8), ("e", "test", "E2", "E2", 0.5), ("f", "test", "E2", "E2", 0.95),
        ("g", "val", "E2", "E1", 0.99),
    ])
    chosen = select_confusions(str(path), top_pairs=1, per_pair=2)
    assert [(e["sample_id"], e["kind"], e["pair"]) for e in chosen] == [
        ("f", "referencia", "E1→E2"), ("b", "error", "E1→E2"), ("c", "error", "E1→E2")]
    assert chosen[0]["pair_errors"] == 3
    fixed = select_confusions(str(path), pairs=[("E2", "E1")], per_pair=5)
    assert [e["sample_id"] for e in fixed if e["kind"] == "error"] == ["d"]  # validación no cuenta


def test_parse_pairs_reads_real_colon_predicted():
    assert parse_pairs("E1:E3, E40:E5H") == [("E1", "E3"), ("E40", "E5H")]
    for bad in ("E1E3", "E1:", "E3:E3"):
        with pytest.raises(ValueError):
            parse_pairs(bad)


def test_map_correlation_is_one_for_same_regions_and_negative_for_opposite():
    left = torch.zeros(1, 4, 4)
    left[:, :, :2] = 1.0
    assert map_correlation(left, left) == pytest.approx(1.0)
    assert map_correlation(left, 1 - left) == pytest.approx(-1.0)


def make_run(tmp_path, predictions):
    labels = ["E1", "E2"]
    manifest, archive = tmp_path / "tiles.csv", tmp_path / "DOES.zip"
    with zipfile.ZipFile(archive, "w") as z, open(manifest, "w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["sample_id", "grade", "split", "relative_path"])
        for i, grade in enumerate(["E1", "E1", "E2"]):
            buffer = io.BytesIO()
            Image.new("RGB", (40, 40), (60 * i, 100, 200)).save(buffer, "PNG")
            z.writestr(f"DOES/{i}.png", buffer.getvalue())
            writer.writerow([f"test/tiles/{grade}/{i}", grade, "test", f"DOES/{i}.png"])
    run = tmp_path / "run"
    run.mkdir()
    torch.save(build_model("resnet18", 2).state_dict(), run / "best.pt")
    (run / "config.json").write_text(json.dumps({
        "model": "resnet18", "img_size": 64, "manifest": str(manifest), "data": str(archive),
        "normalization": {"mean": [0.5] * 3, "std": [0.25] * 3}}))
    (run / "metrics.json").write_text(json.dumps({"labels": labels}))
    write_predictions(run / "predictions.csv", predictions)
    return run


@pytest.mark.parametrize("method", ["gradcam", "layercam"])
def test_explain_confusions_end_to_end(tmp_path, method):
    run = make_run(tmp_path, [
        ("test/tiles/E1/0", "test", "E1", "E2", 0.8), ("test/tiles/E1/1", "test", "E1", "E2", 0.6),
        ("test/tiles/E2/2", "test", "E2", "E2", 0.7)])
    out = explain_confusions(str(run), method, per_pair=2)
    assert (out / f"{method}_confusiones.png").exists()
    with open(out / f"{method}_confusions.csv") as handle:
        rows = list(csv.DictReader(handle))
    assert [r["kind"] for r in rows] == ["referencia", "error", "error"]
    errors = [r for r in rows if r["kind"] == "error"]
    assert all((out / r["file"]).exists() for r in errors)
    assert all(0 <= float(r["prob_true"]) <= 1 for r in errors)


def test_explain_confusions_rejects_unknown_classes(tmp_path):
    run = make_run(tmp_path, [("test/tiles/E1/0", "test", "E1", "E2", 0.8)])
    with pytest.raises(ValueError, match="desconocidas"):
        explain_confusions(str(run), pairs=[("E1", "E99")])

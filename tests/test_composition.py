import csv
import io
import json
import zipfile

import pytest

np = pytest.importorskip("numpy")
pytest.importorskip("cv2")
pytest.importorskip("matplotlib")

from PIL import Image

from scrap_quality.composition import composition, photo_composition, probability_map, select_photos
from scrap_quality.positions import tile_positions

# foto chica con la misma geometría que DOES: recortes de 720 cada 339 px sobre 4032 x 3024
WIDTH, HEIGHT, TILE, STEP = 1344, 1008, 240, 113
RAW_HEIGHT = 256


def png(array):
    buffer = io.BytesIO()
    Image.fromarray(array).save(buffer, "PNG")
    return buffer.getvalue()


def write_csv(path, rows):
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def fake_does(tmp_path, rotation, layout="h"):
    """Una foto de test (E1) partida en dos raw y sus recortes; devuelve las posiciones reales.
    layout h: mitades izquierda y derecha; v: arriba y abajo."""
    rng = np.random.default_rng(0)
    noise = rng.random((HEIGHT // 8, WIDTH // 8, 3))
    photo = np.asarray(Image.fromarray((noise * 255).astype(np.uint8)).resize((WIDTH, HEIGHT), Image.BICUBIC))
    factor = RAW_HEIGHT / HEIGHT
    if layout == "h":
        parts = [photo[:, i * WIDTH // 2:(i + 1) * WIDTH // 2] for i in range(2)]
        size = (round(WIDTH / 2 * factor), RAW_HEIGHT)
    else:
        parts = [photo[i * HEIGHT // 2:(i + 1) * HEIGHT // 2] for i in range(2)]
        size = (round(WIDTH * factor), RAW_HEIGHT // 2)
    halves = [np.asarray(Image.fromarray(part).resize(size, Image.LANCZOS)) for part in parts]
    scale = round(TILE * factor)
    tiles, truth, links, manifest = [], {}, [], []
    for y in range(0, HEIGHT - TILE + 1, STEP):
        for x in range(0, WIDTH - TILE + 1, STEP):
            n = len(tiles) + 1
            path = f"DOES/TEST/E1/tiles/E1_{n}.png"
            crop = np.rot90(photo[y:y + TILE, x:x + TILE], -rotation // 90)  # como las fotos con EXIF girado
            tiles.append((path, np.asarray(Image.fromarray(np.ascontiguousarray(crop)).resize((256, 256)))))
            truth[path] = (x * factor, y * factor)
            links.append({"tile": path, "split": "TEST", "grade": "E1", "photo_id": "TEST/E1/1", "score": 0.99,
                          "scale": scale, "rotation": rotation})
            manifest.append({"sample_id": f"test/tiles/E1/E1_{n}", "grade": "E1", "split": "test",
                             "relative_path": path, "parent_image_id": "", "capture_group": "TEST/E1/1",
                             "link_rule": "match:phone"})
    data = tmp_path / "DOES.zip"
    with zipfile.ZipFile(data, "w") as z:
        for i, half in enumerate(halves, 1):
            z.writestr(f"DOES/TEST/E1/raw/E1_{i}.png", png(half))
        for path, tile in tiles:
            z.writestr(path, png(tile))
    (tmp_path / "links").mkdir()
    write_csv(tmp_path / "links" / "TEST_E1.csv", links)
    write_csv(tmp_path / "tiles.csv", manifest)
    write_csv(tmp_path / "raw.csv", [{"sample_id": f"test/raw/E1/E1_{i}", "grade": "E1", "split": "test",
                                      "relative_path": f"DOES/TEST/E1/raw/E1_{i}.png", "capture_group": "TEST/E1/1",
                                      "link_rule": "pair:phone"} for i in (1, 2)])
    return data, truth, manifest


@pytest.mark.parametrize("rotation, layout", [(0, "h"), (90, "h"), (90, "v")])
def test_positions_recover_where_each_tile_was_cut(tmp_path, rotation, layout):
    data, truth, _ = fake_does(tmp_path, rotation, layout)
    rows = tile_positions(str(data), str(tmp_path / "tiles.csv"), str(tmp_path / "raw.csv"),
                          str(tmp_path / "links"), ["test"])
    assert len(rows) == len(truth) == 70 and {r["layout"] for r in rows} == {layout}
    for r in rows:
        gx, gy = truth[r["tile"]]
        assert abs(r["x"] - gx) <= 1.5 and abs(r["y"] - gy) <= 1.5 and r["score"] > 0.85


def test_photo_composition_counts_fractions_homogeneity_and_entropy():
    labels = ["BG", "E1", "E3"]
    mixed = photo_composition(["E1", "E1", "E3", "E3"], ["E1"] * 4, labels)
    assert mixed["dominant"] == "E1" and mixed["homogeneity"] == 0.5 and mixed["tile_accuracy"] == 0.5
    assert mixed["frac_E3"] == 0.5 and mixed["frac_BG"] == 0
    pure = photo_composition(["E3"] * 4, ["E1"] * 4, labels)
    assert pure["homogeneity"] == 1 and pure["entropy"] == 0 and pure["tile_accuracy"] == 0


def test_probability_map_averages_overlapping_tiles():
    probs = np.array([[0.9, 0.1], [0.2, 0.8]])
    label_map = probability_map([(0, 0, 4), (2, 0, 4)], probs, 4, 8)
    assert (label_map[:, :2] == 0).all() and (label_map[:, 4:6] == 1).all() and (label_map[:, 6:] == -1).all()
    assert (label_map[:, 2:4] == 0).all()  # promedio 0,55 contra 0,45


def test_selection_takes_most_and_least_homogeneous_photo_per_class():
    rows = [{"photo": p, "true_label": "E1", "homogeneity": h} for p, h in (("a", 0.5), ("b", 0.9), ("c", 0.7))]
    assert select_photos(rows) == ["b", "a"]


def test_composition_end_to_end_marks_the_mixed_photo(tmp_path):
    data, truth, manifest = fake_does(tmp_path, 0)
    labels = ["BG", "E1", "E3"]
    run = tmp_path / "run"
    run.mkdir()
    (run / "metrics.json").write_text(json.dumps({"labels": labels}))
    (run / "config.json").write_text(json.dumps({"data": str(data)}))
    predictions = []
    for m in manifest:
        # la mitad izquierda de la pila parece E1 y la derecha E3
        left = truth[m["relative_path"]][0] < RAW_HEIGHT / HEIGHT * WIDTH / 2 - 30
        p = [0.0, 0.9, 0.1] if left else [0.0, 0.2, 0.8]
        predictions.append({"sample_id": m["sample_id"], "split": "test", "true_label": "E1",
                            "pred_label": "E1" if left else "E3", "confidence": max(p),
                            **{f"prob_{label}": v for label, v in zip(labels, p)}})
    write_csv(run / "predictions.csv", predictions)
    positions = tmp_path / "positions.csv"
    write_csv(positions, tile_positions(str(data), str(tmp_path / "tiles.csv"), str(tmp_path / "raw.csv"),
                                        str(tmp_path / "links"), ["test"]))
    composition(str(run), str(tmp_path / "tiles.csv"), str(tmp_path / "raw.csv"), str(positions), None)
    with open(run / "composition.csv", encoding="utf-8") as handle:
        (row,) = list(csv.DictReader(handle))
    assert row["dominant"] in ("E1", "E3") and 0.4 < float(row["homogeneity"]) < 0.65
    summary = json.loads((run / "composition_summary.json").read_text())
    assert summary["per_class"]["E1"]["n_photos"] == 1
    assert (run / "composition_maps.png").exists()
    composition(str(run), str(tmp_path / "tiles.csv"), str(tmp_path / "raw.csv"), str(positions), None,
                photos=["TEST/E1/1", "TEST/NO/EXISTE"])
    assert (run / "composition_maps_fotos.png").exists()

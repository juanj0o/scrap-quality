import csv
import json
import zipfile

from scrap_quality.manifests import assign_validation, build_manifests, build_rows, check, list_images, main


def make_zip(path, names):
    with zipfile.ZipFile(path, "w") as archive:
        for name in names:
            archive.writestr(name, b"x")
    return str(path)


def toy_does(tmp_path):
    names = []
    for photo in range(10):
        for side in "lr":
            names.append(f"DOES/E1/raw/p{photo}_{side}.png")
            names += [f"DOES/E1/tiles/p{photo}_{side}_{i}.png" for i in range(3)]
        names.append(f"DOES/E1/tiles/p{photo}_7.png")  # cut from the full photo
    names += ["DOES/E1/tiles/orphan.png", "DOES/Background/bg_1.png",
              "DOES/Test/E1/raw/t_l.png", "DOES/Test/E1/tiles/t_l_0.png",
              "DOES/misc/what.png", "__MACOSX/DOES/._x.png", "DOES/E1/notes.txt"]
    return make_zip(tmp_path / "DOES.zip", names)


def read(path):
    with open(path, encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def test_list_images_skips_junk_and_reports_unknown(tmp_path):
    images, unresolved = list_images(toy_does(tmp_path))
    paths = [p for p, _ in images]
    assert "DOES/E1/notes.txt" not in paths
    assert not any("__MACOSX" in p for p in paths)
    assert unresolved == ["DOES/misc/what.png"]


def test_rule_none_links_nothing(tmp_path):
    raw, tiles = build_rows(list_images(toy_does(tmp_path))[0], "none")
    assert all(r["capture_group"] == "" for r in raw)
    assert all(t["parent_image_id"] == "" and t["link_rule"] == "" for t in tiles)


def test_rule_name_links_halves_tiles_and_photo_tiles(tmp_path):
    raw, tiles = build_rows(list_images(toy_does(tmp_path))[0], "name")
    by_path = {t["relative_path"]: t for t in tiles}
    half_tile = by_path["DOES/E1/tiles/p3_l_1.png"]
    assert half_tile["parent_image_id"] == "train/raw/E1/p3_l"
    assert half_tile["capture_group"] == "train/E1/p3"
    photo_tile = by_path["DOES/E1/tiles/p3_7.png"]
    assert photo_tile["parent_image_id"] == "" and photo_tile["capture_group"] == "train/E1/p3"
    assert photo_tile["link_rule"] == "name:tile-photo"
    assert by_path["DOES/E1/tiles/orphan.png"]["link_rule"] == ""
    assert by_path["DOES/Test/E1/tiles/t_l_0.png"]["parent_image_id"] == "test/raw/E1/t_l"


def test_validation_keeps_photos_together_and_test_intact(tmp_path):
    raw, tiles = build_rows(list_images(toy_does(tmp_path))[0], "name")
    assign_validation(raw, tiles, val_fraction=0.2, seed=0)
    assert check(raw, tiles) == []
    splits = {}
    for row in raw + tiles:
        if row["capture_group"]:
            splits.setdefault(row["capture_group"], set()).add(row["split"])
    assert all(len(s) == 1 for s in splits.values())
    assert sum(s == {"val"} for s in splits.values()) == 2  # 20% of 10 photos
    assert {r["split"] for r in raw + tiles if "/Test/" in r["relative_path"]} == {"test"}


def test_validation_is_reproducible(tmp_path):
    archive = toy_does(tmp_path)
    picks = []
    for _ in range(2):
        raw, tiles = build_rows(list_images(archive)[0], "name")
        assign_validation(raw, tiles, 0.2, seed=7)
        picks.append(sorted(r["sample_id"] for r in raw if r["split"] == "val"))
    assert picks[0] == picks[1]


def test_check_catches_leaks_and_broken_test():
    raw = [{"sample_id": "train/raw/E1/a_l", "grade": "E1", "split": "train", "relative_path": "DOES/E1/raw/a_l.png",
            "capture_group": "train/E1/a", "link_rule": "name:half"},
           {"sample_id": "train/raw/E1/a_r", "grade": "E1", "split": "val", "relative_path": "DOES/E1/raw/a_r.png",
            "capture_group": "train/E1/a", "link_rule": "name:half"}]
    tiles = [{"sample_id": "t", "grade": "E9", "split": "test", "relative_path": "DOES/E1/tiles/x.png",
              "parent_image_id": "missing", "capture_group": "", "link_rule": ""}]
    problems = " | ".join(check(raw, tiles))
    assert "grupos en más de un split" in problems
    assert "clase desconocida" in problems
    assert "test oficial no está intacto" in problems
    assert "padre inexistente" in problems


def test_build_manifests_writes_files(tmp_path):
    meta = build_manifests(toy_does(tmp_path), str(tmp_path / "out"), "name", 0.2, 0, md5="abc")
    raw = read(tmp_path / "out" / "raw.csv")
    tiles = read(tmp_path / "out" / "tiles.csv")
    assert len(raw) == 21 and len(tiles) == 73
    assert list(tiles[0]) == ["sample_id", "grade", "split", "relative_path", "parent_image_id", "capture_group", "link_rule"]
    saved = json.loads((tmp_path / "out" / "meta.json").read_text(encoding="utf-8"))
    assert saved["zip_md5"] == "abc" and saved["problems"] == []
    assert meta["non_bg_tiles_without_group"] == 1  # the orphan
    assert meta["tile_links"] == {"name:tile": 61, "name:tile-photo": 10, "unknown": 2}


def test_cli_exit_code(tmp_path):
    assert main([toy_does(tmp_path), "--out", str(tmp_path / "out"), "--parent-rule", "none"]) == 0

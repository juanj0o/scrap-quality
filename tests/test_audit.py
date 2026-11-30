import struct
import zipfile

from scrap_quality.audit import audit_zip, classify, image_size, main, tiles_per_image


def png(width: int, height: int) -> bytes:
    return b"\x89PNG\r\n\x1a\n" + struct.pack(">I", 13) + b"IHDR" + struct.pack(">II", width, height) + b"\x08\x02\x00\x00\x00"


def jpeg(width: int, height: int) -> bytes:
    app0 = b"\xff\xe0" + struct.pack(">H", 16) + b"JFIF\x00" + bytes(9)
    sof0 = b"\xff\xc0" + struct.pack(">HBHH", 17, 8, height, width) + bytes(10)
    return b"\xff\xd8" + app0 + sof0 + b"\xff\xd9"


def make_zip(path, entries):
    with zipfile.ZipFile(path, "w") as archive:
        for name, data in entries.items():
            archive.writestr(name, data)
    return path


def test_image_size_reads_png_and_jpeg_headers():
    assert image_size(png(256, 256)) == (256, 256)
    assert image_size(jpeg(4032, 3024)) == (4032, 3024)
    assert image_size(b"not an image") is None


def test_classify_uses_directory_names():
    assert classify("DOES/E1/raw/E1_3_l.png") == {"grade": "E1", "split": "train", "unit": "raw"}
    assert classify("DOES/Test/EHRB/tiles/x_0.png") == {"grade": "EHRB", "split": "test", "unit": "tiles"}
    assert classify("DOES/Background/b.png")["unit"] == "tiles"
    assert classify("DOES/misc/a.png")["grade"] is None


def test_tiles_per_image_matches_tilecrop_range():
    # range(0, 3024 - 720, 339) -> 7 rows; range(0, 4032 - 720, 339) -> 10 columns
    assert tiles_per_image(4032, 3024, 339) == 70


def test_audit_counts_links_and_reports_unknowns(tmp_path):
    archive = make_zip(tmp_path / "DOES.zip", {
        "DOES/E1/raw/a.png": png(256, 256),
        "DOES/E1/tiles/a_0.png": png(256, 256),
        "DOES/E1/tiles/a_5.png": png(256, 256),
        "DOES/E1/tiles/orphan_1.png": png(256, 256),
        "DOES/Test/E1/tiles/t_0.jpg": jpeg(256, 256),
        "DOES/notes/readme.png": png(1, 1),
        "__MACOSX/DOES/._a.png": b"junk",
    })
    result = audit_zip(str(archive))

    by_key = {(r["split"], r["unit"], r["grade"]): r for r in result["table4_comparison"]}
    assert by_key["train", "raw", "E1"]["observed"] == 1
    assert by_key["train", "tiles", "E1"]["observed"] == 3
    assert by_key["test", "tiles", "E1"]["observed"] == 1
    assert by_key["train", "raw", "E1"]["difference"] == 1 - 1026
    assert result["junk_files"] == 1
    assert result["unresolved_images"] == 1
    assert result["sampled_sizes"]["train/tiles/E1"] == {"256x256": 3}

    links = result["tile_parents"]["train/E1"]
    assert links["name_matches_a_raw"] == 2
    assert links["unmatched_examples"] == ["DOES/E1/tiles/orphan_1.png"]
    assert links["max_index_plus_one"] == {6: 1}


def test_cli_writes_reports(tmp_path):
    archive = make_zip(tmp_path / "DOES.zip", {"DOES/E8/raw/a.png": png(256, 256)})
    main([str(archive), "--json", str(tmp_path / "a.json"), "--md", str(tmp_path / "a.md")])
    summary = (tmp_path / "a.md").read_text(encoding="utf-8")
    assert "NO coincide" in summary  # a toy ZIP cannot match the published MD5
    assert "| train | raw | E8 | 1 | 1466 | -1465 |" in summary

"""Manifests of DOES `raw` images and tiles, with a grouped validation split (stage 0.5-0.6).

Usage:
    python -m scrap_quality.manifests data/does-v1/DOES.zip --out manifests/does-v1 --parent-rule name

Reads the ZIP without extracting it and writes `raw.csv`, `tiles.csv` and `meta.json`.

Provenance is never guessed silently. `--parent-rule none` leaves every tile without a
parent; `--parent-rule name` applies the `tilecrop.py` hypothesis (`<raw_stem>_<index>`)
and the `image_crop.py` one (`<photo>_l` / `<photo>_r`), and labels each link with the
rule that produced it so stage 0.5 can confirm or discard it. Tiles without a known
parent form their own validation group; meta.json reports how many there are.

Path layout is the heuristic of `audit.classify`: adjust it once the real tree is known.
"""

import argparse
import csv
import json
import random
import re
import sys
import zipfile
from collections import Counter, defaultdict
from pathlib import Path, PurePosixPath

from scrap_quality.audit import IMAGE_EXTENSIONS, JUNK_PARTS, LABELS, TILE_NAME, classify

RAW_COLUMNS = ["sample_id", "grade", "split", "relative_path", "capture_group", "link_rule"]
TILE_COLUMNS = ["sample_id", "grade", "split", "relative_path", "parent_image_id", "capture_group", "link_rule"]
SPLITS = {"train", "val", "test"}
HALF_NAME = re.compile(r"^(?P<photo>.+)_(?P<side>[lr])$")


def list_images(zip_path: str) -> tuple[list[tuple[str, dict]], list[str]]:
    """(path, label) for every classifiable image in the ZIP, plus the unclassifiable paths."""
    with zipfile.ZipFile(zip_path) as archive:
        names = [info.filename for info in archive.infolist() if not info.is_dir()]
    images, unresolved = [], []
    for name in sorted(names):
        path = PurePosixPath(name)
        if JUNK_PARTS & set(path.parts) or path.name.startswith("._"):
            continue
        if path.suffix.lower() not in IMAGE_EXTENSIONS:
            continue
        label = classify(name)
        if label["grade"] is None or label["unit"] is None:
            unresolved.append(name)
        else:
            images.append((name, label))
    return images, unresolved


def sample_id(split: str, unit: str, grade: str, path: str) -> str:
    return f"{split}/{unit}/{grade}/{PurePosixPath(path).stem}"


def build_rows(images: list[tuple[str, dict]], parent_rule: str) -> tuple[list[dict], list[dict]]:
    """Rows for raw images and tiles. `split` is still the ZIP split (train/test)."""
    raw_rows, tile_rows = [], []
    for path, label in images:
        row = {"sample_id": sample_id(label["split"], label["unit"], label["grade"], path),
               "grade": label["grade"], "split": label["split"], "relative_path": path,
               "capture_group": "", "link_rule": ""}
        if label["unit"] == "raw":
            if parent_rule == "name" and (half := HALF_NAME.match(PurePosixPath(path).stem)):
                row["capture_group"] = f"{label['split']}/{label['grade']}/{half['photo']}"
                row["link_rule"] = "name:half"
            raw_rows.append(row)
        else:
            tile_rows.append({**row, "parent_image_id": ""})

    if parent_rule == "name":
        by_stem = {(r["split"], r["grade"], PurePosixPath(r["relative_path"]).stem): r for r in raw_rows}
        photos = {r["capture_group"] for r in raw_rows if r["capture_group"]}
        for tile in tile_rows:
            found = TILE_NAME.match(PurePosixPath(tile["relative_path"]).stem)
            if not found:
                continue
            parent = by_stem.get((tile["split"], tile["grade"], found["parent"]))
            photo = f"{tile['split']}/{tile['grade']}/{found['parent']}"
            if parent:
                tile["parent_image_id"] = parent["sample_id"]
                tile["capture_group"] = parent["capture_group"]
                tile["link_rule"] = "name:tile"
            elif photo in photos:  # tile cut from the full photo, not from one half
                tile["capture_group"] = photo
                tile["link_rule"] = "name:tile-photo"
    return raw_rows, tile_rows


def group_of(row: dict) -> str:
    """Validation group: the photo if known, else the parent raw image, else the sample itself."""
    return row["capture_group"] or row.get("parent_image_id") or row["sample_id"]


def assign_validation(raw_rows: list[dict], tile_rows: list[dict], val_fraction: float, seed: int) -> None:
    """Move whole groups of training rows to `val`, per grade; test stays untouched.

    Raw images and tiles share groups, so a photo lands in the same split in both manifests.
    """
    groups_by_grade = defaultdict(set)
    for row in raw_rows + tile_rows:
        if row["split"] == "train":
            groups_by_grade[row["grade"]].add(group_of(row))
    rng = random.Random(seed)
    val_groups = set()
    for grade in sorted(groups_by_grade):
        groups = sorted(groups_by_grade[grade])
        rng.shuffle(groups)
        n_val = round(len(groups) * val_fraction)
        if n_val == 0 and len(groups) >= 2 and val_fraction > 0:
            n_val = 1  # rare grades (E40, E5H) still get a validation example
        val_groups.update(groups[:n_val])
    for row in raw_rows + tile_rows:
        if row["split"] == "train" and group_of(row) in val_groups:
            row["split"] = "val"


def check(raw_rows: list[dict], tile_rows: list[dict]) -> list[str]:
    """Automatic controls of stage 0.6. Returns the problems found (empty when all pass)."""
    problems = []
    rows = raw_rows + tile_rows
    for field in ("sample_id", "relative_path"):
        repeated = [v for v, n in Counter(r[field] for r in rows).items() if n > 1]
        if repeated:
            problems.append(f"{field} repetido: {repeated[:5]}")
    for row in rows:
        if row["grade"] not in LABELS:
            problems.append(f"clase desconocida {row['grade']!r} en {row['relative_path']}")
        if row["split"] not in SPLITS:
            problems.append(f"split desconocido {row['split']!r} en {row['relative_path']}")
        if (row["split"] == "test") != (classify(row["relative_path"])["split"] == "test"):
            problems.append(f"el test oficial no está intacto: {row['relative_path']}")
        if PurePosixPath(row["relative_path"]).is_absolute():
            problems.append(f"ruta absoluta: {row['relative_path']}")
    raw_ids = {r["sample_id"]: r for r in raw_rows}
    for tile in tile_rows:
        parent = tile["parent_image_id"]
        if parent and parent not in raw_ids:
            problems.append(f"padre inexistente {parent} para {tile['sample_id']}")
        elif parent and (raw_ids[parent]["grade"], raw_ids[parent]["split"]) != (tile["grade"], tile["split"]):
            problems.append(f"recorte y padre con distinta clase o split: {tile['sample_id']}")
    splits_per_group = defaultdict(set)
    for row in rows:
        splits_per_group[group_of(row)].add(row["split"])
    leaking = [g for g, s in splits_per_group.items() if len(s) > 1]
    if leaking:
        problems.append(f"grupos en más de un split: {leaking[:5]}")
    return problems


def summary(raw_rows: list[dict], tile_rows: list[dict]) -> dict:
    counts = {}
    for unit, rows in (("raw", raw_rows), ("tiles", tile_rows)):
        for split in sorted(SPLITS):
            counts[f"{split}/{unit}"] = dict(sorted(Counter(r["grade"] for r in rows if r["split"] == split).items()))
    non_bg = [t for t in tile_rows if t["grade"] != "BG"]
    return {
        "counts": counts,
        "tile_links": dict(Counter(t["link_rule"] or "unknown" for t in tile_rows)),
        "non_bg_tiles_without_group": sum(1 for t in non_bg if group_of(t) == t["sample_id"]),
        "raw_links": dict(Counter(r["link_rule"] or "unknown" for r in raw_rows)),
    }


def write_csv(path: Path, columns: list[str], rows: list[dict]) -> None:
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns, extrasaction="ignore", lineterminator="\n")
        writer.writeheader()
        writer.writerows(sorted(rows, key=lambda r: r["sample_id"]))


def build_manifests(zip_path: str, out_dir: str, parent_rule: str = "none",
                    val_fraction: float = 0.15, seed: int = 0, md5: str | None = None) -> dict:
    images, unresolved = list_images(zip_path)
    raw_rows, tile_rows = build_rows(images, parent_rule)
    assign_validation(raw_rows, tile_rows, val_fraction, seed)
    problems = check(raw_rows, tile_rows)

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    write_csv(out / "raw.csv", RAW_COLUMNS, raw_rows)
    write_csv(out / "tiles.csv", TILE_COLUMNS, tile_rows)
    meta = {
        "source_zip": PurePosixPath(zip_path).name,
        "zip_md5": md5,
        "parent_rule": parent_rule,
        "val_fraction": val_fraction,
        "seed": seed,
        "unresolved_images": len(unresolved),
        "unresolved_examples": unresolved[:10],
        **summary(raw_rows, tile_rows),
        "problems": problems,
    }
    with open(out / "meta.json", "w", encoding="utf-8") as handle:
        json.dump(meta, handle, indent=2, ensure_ascii=False)
        handle.write("\n")
    return meta


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("zip_path")
    parser.add_argument("--out", default="manifests/does-v1")
    parser.add_argument("--parent-rule", choices=["none", "name"], required=True,
                        help="how to link tiles to raw images; 'name' is a hypothesis until 0.5 confirms it")
    parser.add_argument("--val-fraction", type=float, default=0.15)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--md5", help="checksum already computed by scrap_quality.audit, recorded in meta.json")
    args = parser.parse_args(argv)

    meta = build_manifests(args.zip_path, args.out, args.parent_rule, args.val_fraction, args.seed, args.md5)
    print(json.dumps({k: meta[k] for k in ("counts", "tile_links", "non_bg_tiles_without_group", "unresolved_images")},
                     indent=2, ensure_ascii=False))
    if meta["non_bg_tiles_without_group"]:
        print(f"Aviso: {meta['non_bg_tiles_without_group']} recortes sin foto conocida; "
              "la validación de recortes puede tener fuga.", file=sys.stderr)
    for problem in meta["problems"]:
        print(f"ERROR: {problem}", file=sys.stderr)
    return 1 if meta["problems"] else 0


if __name__ == "__main__":
    sys.exit(main())

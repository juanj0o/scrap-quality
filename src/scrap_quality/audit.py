"""Inventory of the DOES ZIP without extracting it (stage 0.3-0.4).

Usage:
    python -m scrap_quality.audit data/does-v1/DOES.zip --json audit.json --md audit.md

Classification of paths into class / split / unit is a heuristic over directory
names. Every path it cannot place is reported, so the real tree must be reviewed
before trusting the counts.
"""

import argparse
import hashlib
import json
import re
import struct
import zipfile
from collections import Counter, defaultdict
from pathlib import PurePosixPath

GRADES = ["E1", "E2", "E3", "E5H", "E6", "E8", "E40", "EHRB"]
LABELS = ["BG", *GRADES]
IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg"}
JUNK_PARTS = {"__MACOSX", ".DS_Store", "Thumbs.db"}
PUBLISHED_MD5 = "6dcaf015ec78b47e58d382bbd57a49e6"

# Table 4 of Schäfer et al. (2023): (split, unit) -> class -> count.
TABLE_4 = {
    ("train", "raw"): {"BG": 0, "E1": 1026, "E2": 232, "E3": 1358, "E5H": 16, "E6": 1170, "E8": 1466, "E40": 6, "EHRB": 746},
    ("train", "tiles"): {"BG": 1951, "E1": 18236, "E2": 10175, "E3": 21254, "E5H": 856, "E6": 8841, "E8": 39496, "E40": 317, "EHRB": 4397},
    ("test", "raw"): {"BG": 0, "E1": 36, "E2": 14, "E3": 38, "E5H": 14, "E6": 26, "E8": 20, "E40": 14, "EHRB": 14},
    ("test", "tiles"): {"BG": 0, "E1": 1628, "E2": 642, "E3": 1833, "E5H": 717, "E6": 1069, "E8": 927, "E40": 680, "EHRB": 635},
}

TILE_SIZE = 720
CAMERA_RESOLUTIONS = [(4032, 3024), (4624, 3468), (4000, 3000), (1920, 1080)]
TILE_NAME = re.compile(r"^(?P<parent>.+)_(?P<index>\d+)$")


def md5_of(path: str, chunk_size: int = 1 << 20) -> str:
    digest = hashlib.md5()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()


def tiles_per_image(width: int, height: int, step: int, tile: int = TILE_SIZE) -> int:
    """Grid size produced by does-utils tilecrop.py: range(0, side - tile, step)."""
    return len(range(0, height - tile, step)) * len(range(0, width - tile, step))


def image_size(header: bytes) -> tuple[int, int] | None:
    """Width and height from the first bytes of a PNG or JPEG, or None."""
    if header[:8] == b"\x89PNG\r\n\x1a\n" and len(header) >= 24:
        return struct.unpack(">II", header[16:24])
    if header[:2] != b"\xff\xd8":
        return None
    offset = 2
    while offset + 9 <= len(header):
        if header[offset] != 0xFF:
            offset += 1
            continue
        marker = header[offset + 1]
        if marker in (0xD8, 0x01) or 0xD0 <= marker <= 0xD7 or marker == 0xFF:
            offset += 1 if marker == 0xFF else 2
            continue
        length = struct.unpack(">H", header[offset + 2 : offset + 4])[0]
        if 0xC0 <= marker <= 0xCF and marker not in (0xC4, 0xC8, 0xCC):
            height, width = struct.unpack(">HH", header[offset + 5 : offset + 9])
            return width, height
        offset += 2 + length
    return None


def classify(path: str) -> dict:
    """Guess class, split and unit from directory names; None when unknown."""
    parts = PurePosixPath(path).parts[:-1]
    lowered = [part.lower() for part in parts]
    grade = None
    for part in parts:
        upper = part.upper()
        if upper in GRADES:
            grade = upper
        elif upper in {"BG", "BACKGROUND", "BACKGROUNDS"}:
            grade = "BG"
    split = "test" if any("test" in part for part in lowered) else "train"
    unit = None
    if any(part in {"raw", "raws"} for part in lowered):
        unit = "raw"
    elif any(part in {"tile", "tiles"} for part in lowered):
        unit = "tiles"
    elif grade == "BG":
        unit = "tiles"  # the paper: background holds only tiles
    return {"grade": grade, "split": split, "unit": unit}


def audit_zip(zip_path: str, sample_per_group: int = 25, examples: int = 10) -> dict:
    with zipfile.ZipFile(zip_path) as archive:
        infos = archive.infolist()
        names = [info.filename for info in infos]
        files = [info for info in infos if not info.is_dir()]

        junk = [info.filename for info in files if JUNK_PARTS & set(PurePosixPath(info.filename).parts)
                or PurePosixPath(info.filename).name.startswith("._")]
        junk_set = set(junk)
        real = [info for info in files if info.filename not in junk_set]

        directories = Counter(str(PurePosixPath(info.filename).parent) for info in real)
        extensions = Counter(PurePosixPath(info.filename).suffix.lower() for info in real)

        counts = defaultdict(Counter)
        unresolved = []
        groups = defaultdict(list)
        for info in real:
            if PurePosixPath(info.filename).suffix.lower() not in IMAGE_EXTENSIONS:
                continue
            label = classify(info.filename)
            if label["grade"] is None or label["unit"] is None:
                unresolved.append(info.filename)
                continue
            key = (label["split"], label["unit"])
            counts[key][label["grade"]] += 1
            groups[(*key, label["grade"])].append(info.filename)

        sizes = {}
        unreadable = []
        for key, members in sorted(groups.items()):
            observed = Counter()
            for name in sorted(members)[:sample_per_group]:
                with archive.open(name) as handle:
                    size = image_size(handle.read(1 << 16))
                if size is None:
                    unreadable.append(name)
                else:
                    observed[f"{size[0]}x{size[1]}"] += 1
            sizes["/".join(key)] = dict(observed)

    comparison = []
    for (split, unit), expected in TABLE_4.items():
        for grade in LABELS:
            got = counts[(split, unit)][grade]
            comparison.append({"split": split, "unit": unit, "grade": grade, "observed": got,
                               "published": expected[grade], "difference": got - expected[grade]})

    return {
        "zip": str(zip_path),
        "entries": len(names),
        "files": len(files),
        "duplicate_paths": sorted(name for name, n in Counter(names).items() if n > 1),
        "junk_files": len(junk),
        "junk_examples": junk[:examples],
        "extensions": dict(extensions),
        "directories": dict(sorted(directories.items())),
        "unresolved_images": len(unresolved),
        "unresolved_examples": unresolved[:examples],
        "table4_comparison": comparison,
        "sampled_sizes": sizes,
        "unreadable_samples": unreadable[:examples],
        "tile_parents": tile_parent_report(groups, examples),
        "expected_tiles_per_image": {
            f"{w}x{h}": {"step_339": tiles_per_image(w, h, 339), "overlap_339": tiles_per_image(w, h, TILE_SIZE - 339)}
            for w, h in CAMERA_RESOLUTIONS
        },
    }


def tile_parent_report(groups: dict, examples: int) -> dict:
    """Check the tilecrop.py naming hypothesis <raw_stem>_<index> against raw stems.

    A match on the name is a lead, not proof of provenance: stage 0.5 must confirm it.
    """
    report = {}
    for (split, unit, grade), members in sorted(groups.items()):
        if unit != "tiles" or grade == "BG":
            continue
        raw_stems = {PurePosixPath(n).stem for n in groups.get((split, "raw", grade), [])}
        matched, unmatched, grid = 0, [], defaultdict(int)
        for name in members:
            found = TILE_NAME.match(PurePosixPath(name).stem)
            if found and found["parent"] in raw_stems:
                matched += 1
                grid[found["parent"]] = max(grid[found["parent"]], int(found["index"]) + 1)
            else:
                unmatched.append(name)
        report[f"{split}/{grade}"] = {
            "tiles": len(members),
            "raw_images": len(raw_stems),
            "name_matches_a_raw": matched,
            "unmatched_examples": unmatched[:examples],
            "parents_with_tiles": len(grid),
            "max_index_plus_one": dict(Counter(grid.values()).most_common(examples)),
        }
    return report


def to_markdown(result: dict, md5: str | None = None) -> str:
    lines = [f"# Auditoría de `{PurePosixPath(result['zip']).name}`", ""]
    if md5:
        status = "coincide" if md5 == PUBLISHED_MD5 else "**NO coincide**"
        lines += [f"- MD5: `{md5}` ({status} con Zenodo `{PUBLISHED_MD5}`)"]
    lines += [
        f"- Entradas: {result['entries']}; archivos: {result['files']}; basura del SO: {result['junk_files']}",
        f"- Rutas duplicadas: {len(result['duplicate_paths'])}",
        f"- Extensiones: {result['extensions']}",
        f"- Imágenes sin clase/unidad asignada: {result['unresolved_images']}",
        "",
        "## Directorios (archivos por carpeta)",
        "",
        *[f"- `{d}`: {n}" for d, n in result["directories"].items()],
        "",
        "## Conteos contra la Tabla 4",
        "",
        "| Split | Unidad | Clase | Observado | Publicado | Diferencia |",
        "| --- | --- | --- | ---: | ---: | ---: |",
        *[f"| {r['split']} | {r['unit']} | {r['grade']} | {r['observed']} | {r['published']} | {r['difference']:+d} |"
          for r in result["table4_comparison"]],
        "",
        "## Tamaños en la muestra",
        "",
        *[f"- {k}: {v}" for k, v in result["sampled_sizes"].items()],
        "",
        "## Nombres de recortes contra imágenes `raw` (hipótesis `<raw>_<n>`)",
        "",
        "| Grupo | Recortes | `raw` | Nombre coincide | Grilla (max índice + 1: n fotos) |",
        "| --- | ---: | ---: | ---: | --- |",
        *[f"| {k} | {v['tiles']} | {v['raw_images']} | {v['name_matches_a_raw']} | {v['max_index_plus_one']} |"
          for k, v in result["tile_parents"].items()],
        "",
        "Grilla esperada por foto según `tilecrop.py`: "
        + "; ".join(f"{res}: {v['step_339']} con paso 339, {v['overlap_339']} con solapamiento 339"
                    for res, v in result["expected_tiles_per_image"].items()),
    ]
    if result["unresolved_examples"]:
        lines += ["", "## Ejemplos sin asignar", "", *[f"- `{n}`" for n in result["unresolved_examples"]]]
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("zip_path")
    parser.add_argument("--json", help="write the full result as JSON here")
    parser.add_argument("--md", help="write the Markdown summary here (default: stdout)")
    parser.add_argument("--skip-md5", action="store_true", help="skip hashing the 17.5 GB file")
    args = parser.parse_args(argv)

    result = audit_zip(args.zip_path)
    md5 = None if args.skip_md5 else md5_of(args.zip_path)
    result["md5"] = md5
    if args.json:
        with open(args.json, "w", encoding="utf-8") as handle:
            json.dump(result, handle, indent=2, ensure_ascii=False)
    summary = to_markdown(result, md5)
    if args.md:
        with open(args.md, "w", encoding="utf-8") as handle:
            handle.write(summary)
    else:
        print(summary)


if __name__ == "__main__":
    main()

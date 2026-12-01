import csv, json, random, zipfile, glob, os
from collections import Counter, defaultdict
from pathlib import PurePosixPath

ZIP = "data/does-v1/DOES.zip"
OUT = "manifests/does-v1"
THRESHOLD = 0.85
VAL_FRACTION = 0.15
SEED = 0
DRONE_SCALE = 171
RAW_COLUMNS = ["sample_id", "grade", "split", "relative_path", "capture_group", "link_rule"]
TILE_COLUMNS = ["sample_id", "grade", "split", "relative_path", "parent_image_id", "capture_group", "link_rule"]

def number(path):
    return int(path.rsplit("_", 1)[1].split(".")[0])

def sample_id(path, grade, unit):
    zip_split = "test" if "/TEST/" in path else "train"
    return f"{zip_split}/{unit}/{grade}/{PurePosixPath(path).stem}"

# 1. Vinculos tile -> foto calculados por link_all.py
links = []
for path in sorted(glob.glob("links/*.csv")):
    with open(path) as f:
        links += list(csv.DictReader(f))
groups = defaultdict(list)
for r in links:
    r["score"], r["scale"] = float(r["score"]), int(r["scale"])
    r["confident"], r["gap"] = r["score"] >= THRESHOLD, False
    groups[(r["split"], r["grade"])].append(r)

# 2. Rellenar huecos: un tile dudoso entre dos tiles seguros de la misma foto pasa a esa foto
for rows in groups.values():
    rows.sort(key=lambda r: number(r["tile"]))
    for i, r in enumerate(rows):
        if r["confident"]:
            continue
        prev = next((rows[j] for j in range(i - 1, -1, -1) if rows[j]["confident"]), None)
        nxt = next((rows[j] for j in range(i + 1, len(rows)) if rows[j]["confident"]), None)
        if prev and nxt and prev["photo_id"] == nxt["photo_id"]:
            r["photo_id"], r["scale"], r["gap"] = prev["photo_id"], prev["scale"], True

def rule(r):
    if not (r["confident"] or r["gap"]):
        return "unknown"
    if r["scale"] == DRONE_SCALE:
        return "match:drone"
    return "match:phone-gap" if r["gap"] else "match:phone"

for r in links:
    r["rule"] = rule(r)
phone_photos = {r["photo_id"] for r in links if r["rule"].startswith("match:phone")}
drone_photos = {r["photo_id"] for r in links if r["rule"] == "match:drone"} - phone_photos

# 3. Validacion: fotos de celular de train, por clase
rng = random.Random(SEED)
val_photos = set()
for grade in sorted({r["grade"] for r in links}):
    photos = sorted(p for p in phone_photos if p.startswith(f"TRAIN/{grade}/"))
    rng.shuffle(photos)
    n_val = max(1, round(len(photos) * VAL_FRACTION)) if len(photos) >= 2 else 0
    val_photos.update(photos[:n_val])

# 4. Manifiesto de tiles
tile_rows = []
for r in links:
    if r["split"] == "TEST":
        split = "test"
    elif r["rule"].startswith("match:phone") and r["photo_id"] in val_photos:
        split = "val"
    else:
        split = "train"
    linked = r["rule"] != "unknown"
    tile_rows.append({"sample_id": sample_id(r["tile"], r["grade"], "tiles"), "grade": r["grade"], "split": split,
                      "relative_path": r["tile"], "parent_image_id": "",
                      "capture_group": r["photo_id"] if linked else "", "link_rule": r["rule"]})

with zipfile.ZipFile(ZIP) as z:
    names = [n for n in z.namelist() if n.endswith(".png")]
for n in names:
    if n.startswith("DOES/BACKGROUND/"):
        tile_rows.append({"sample_id": sample_id(n, "BG", "tiles"), "grade": "BG", "split": "train", "relative_path": n,
                          "parent_image_id": "", "capture_group": "", "link_rule": "unknown"})

# 5. Manifiesto de raw: la foto k son las raw 2k-1 y 2k de su carpeta
raw_rows = []
for n in names:
    parts = PurePosixPath(n).parts
    if "raw" not in parts:
        continue
    split_name = "TEST" if parts[1] == "TEST" else "TRAIN"
    grade = parts[2] if split_name == "TEST" else parts[1]
    photo = f"{split_name}/{grade}/{(number(n) + 1) // 2}"
    split = "test" if split_name == "TEST" else ("val" if photo in val_photos else "train")
    kind = "phone" if photo in phone_photos else ("drone" if photo in drone_photos else "unknown")
    raw_rows.append({"sample_id": sample_id(n, grade, "raw"), "grade": grade, "split": split, "relative_path": n,
                     "capture_group": photo, "link_rule": f"pair:{kind}"})

# 6. Controles
problems = []
for rows in (raw_rows, tile_rows):
    ids = Counter(r["sample_id"] for r in rows)
    problems += [f"sample_id repetido: {k}" for k, v in ids.items() if v > 1]
splits_of = defaultdict(set)
for r in raw_rows + tile_rows:
    if r["capture_group"]:
        splits_of[r["capture_group"]].add(r["split"])
problems += [f"foto en mas de un split: {g} {s}" for g, s in splits_of.items() if len(s) > 1]
if len(raw_rows) != 6196 or len(tile_rows) != 113654:
    problems.append(f"conteos distintos a la Tabla 4: {len(raw_rows)} raw, {len(tile_rows)} tiles")

os.makedirs(OUT, exist_ok=True)
for name, cols, rows in (("raw.csv", RAW_COLUMNS, raw_rows), ("tiles.csv", TILE_COLUMNS, tile_rows)):
    with open(f"{OUT}/{name}", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols, lineterminator="\n")
        w.writeheader()
        w.writerows(sorted(rows, key=lambda r: r["sample_id"]))

counts = {f"{s}/{u}": dict(sorted(Counter(r["grade"] for r in rows if r["split"] == s).items()))
          for u, rows in (("raw", raw_rows), ("tiles", tile_rows)) for s in ("train", "val", "test")}
meta = {"source_zip": "DOES.zip", "zip_md5": "6dcaf015ec78b47e58d382bbd57a49e6", "threshold": THRESHOLD,
        "val_fraction": VAL_FRACTION, "seed": SEED, "counts": counts,
        "tile_link_rules": dict(Counter(r["link_rule"] for r in tile_rows)),
        "val_photos_per_grade": dict(sorted(Counter(p.split("/")[1] for p in val_photos).items())),
        "problems": problems}
with open(f"{OUT}/meta.json", "w") as f:
    json.dump(meta, f, indent=2, ensure_ascii=False)
print(json.dumps({k: meta[k] for k in ("counts", "tile_link_rules", "val_photos_per_grade", "problems")}, indent=2))

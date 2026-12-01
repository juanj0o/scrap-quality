import zipfile, csv, time, os
from collections import Counter, defaultdict
import numpy as np
import cv2

ZIP = "data/does-v1/DOES.zip"
OUT_DIR = "links"
SCALES = [53, 61, 171]
ROTATIONS = [0, 1, 2, 3]
GRADES = ["E1", "E2", "E3", "E5H", "E6", "E8", "E40", "EHRB"]
THRESHOLD = 0.85
BACK, AHEAD = 5, 15  # ventana de fotos donde buscar cuando falla la foto actual
CONFIGS = [(s, k) for s in SCALES for k in ROTATIONS]

def number(path):
    return int(path.rsplit("_", 1)[1].split(".")[0])

def load_gray(z, path):
    return cv2.imdecode(np.frombuffer(z.read(path), np.uint8), cv2.IMREAD_GRAYSCALE)

def variants(tile):
    out = {}
    for s in SCALES:
        small = cv2.resize(tile, (s, s), interpolation=cv2.INTER_AREA)
        for k in ROTATIONS:
            out[(s, k)] = np.ascontiguousarray(np.rot90(small, k))
    return out

def score_photo(var, imgs, photo, configs):
    halves = [imgs[i] for i in (2 * photo - 2, 2 * photo - 1) if i < len(imgs)]
    return max((cv2.matchTemplate(h, var[c], cv2.TM_CCOEFF_NORMED).max(), c) for h in halves for c in configs)

os.makedirs(OUT_DIR, exist_ok=True)
with zipfile.ZipFile(ZIP) as z:
    names = z.namelist()
    for split, prefix in (("TEST", "DOES/TEST/"), ("TRAIN", "DOES/")):
        for grade in GRADES:
            out = f"{OUT_DIR}/{split}_{grade}.csv"
            if os.path.exists(out):
                print(f"{split}/{grade}: ya estaba, lo salteo", flush=True)
                continue
            t0 = time.time()
            base = prefix + grade + "/"
            raws = sorted([n for n in names if n.startswith(base + "raw/") and n.endswith(".png")], key=number)
            tiles = sorted([n for n in names if n.startswith(base + "tiles/") and n.endswith(".png")], key=number)
            imgs = [load_gray(z, r) for r in raws]
            n_photos = (len(raws) + 1) // 2
            config_of, rows = {}, []
            current, n_window = 1, 0
            for i, t in enumerate(tiles, 1):
                var = variants(load_gray(z, t))
                score, cfg = -1, None
                if current in config_of:
                    score, cfg = score_photo(var, imgs, current, [config_of[current]])
                if score < THRESHOLD:
                    score, cfg = score_photo(var, imgs, current, CONFIGS)
                if score < THRESHOLD:
                    n_window += 1
                    window = range(max(1, current - BACK), min(n_photos, current + AHEAD) + 1)
                    score, cfg, current = max(score_photo(var, imgs, p, CONFIGS) + (p,) for p in window)
                config_of[current] = cfg
                rows.append({"tile": t, "split": split, "grade": grade, "photo_id": f"{split}/{grade}/{current}",
                             "score": round(float(score), 3), "scale": cfg[0], "rotation": 90 * cfg[1]})
                if i % 2000 == 0:
                    print(f"  {split}/{grade}: {i}/{len(tiles)} tiles, {time.time() - t0:.0f} s", flush=True)
            with open(out, "w", newline="") as f:
                w = csv.DictWriter(f, fieldnames=list(rows[0]))
                w.writeheader()
                w.writerows(rows)
            sizes = Counter(r["photo_id"] for r in rows)
            nums = defaultdict(list)
            for r in rows:
                nums[r["photo_id"]].append(number(r["tile"]))
            split_blocks = sum(1 for v in nums.values() if max(v) - min(v) + 1 != len(v))
            low = sum(1 for r in rows if r["score"] < THRESHOLD)
            print(f"{split}/{grade}: {len(tiles)} tiles, {n_photos} fotos, fotos con tiles {len(sizes)}, "
                  f"tamanos mas comunes {Counter(sizes.values()).most_common(3)}, bloques no consecutivos {split_blocks}, "
                  f"score bajo {low}, busquedas en ventana {n_window}, {time.time() - t0:.0f} s", flush=True)
print("Listo: un CSV por grupo en la carpeta links/")

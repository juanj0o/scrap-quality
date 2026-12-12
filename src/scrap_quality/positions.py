"""Posición de cada recorte dentro de su foto, para dibujar mapas por foto.

Uso (una vez, con el ZIP; tarda unos minutos):
    python -m scrap_quality.positions --data data/does-v1/DOES.zip

links/ ya dice de qué foto sale cada recorte y con qué escala y rotación coincide; acá se busca
dónde. Cada foto se arma pegando sus dos imágenes raw y el recorte, reducido a esa escala y
girado, se busca con el mismo template matching (TM_CCOEFF_NORMED). Las raw son la mitad
izquierda y la derecha de la foto, pero en las fotos con orientación EXIF girada podrían ser la de
arriba y la de abajo: se prueban las dos disposiciones y se queda la de mejor score mediano
(columna layout: h lado a lado, v una arriba de otra). La posición queda en píxeles de la foto
armada. Deja links/positions.csv.
"""

import argparse
import csv
import io
import zipfile
from collections import defaultdict
from glob import glob

import numpy as np


def number(path: str) -> int:
    return int(path.rsplit("_", 1)[1].split(".")[0])


def to_gray(data: bytes) -> np.ndarray:
    from PIL import Image

    return np.asarray(Image.open(io.BytesIO(data)).convert("L"))


def join_halves(first: np.ndarray, second: np.ndarray, layout: str = "h") -> np.ndarray:
    """Foto completa a partir de sus dos mitades, lado a lado (h) o una arriba de la otra (v).
    Si difieren en tamaño, se completa con negro."""
    axis = 1 if layout == "h" else 0
    size = max(first.shape[1 - axis], second.shape[1 - axis])
    pad = lambda h: np.pad(h, ((0, size - h.shape[0]), (0, 0)) if axis == 1 else ((0, 0), (0, size - h.shape[1])))
    return np.concatenate([pad(first), pad(second)], axis=axis)


def locate(tile: np.ndarray, photo: np.ndarray, scale: int, rotation: int) -> tuple[int, int, float]:
    """Esquina superior izquierda (x, y) del recorte en la foto y score de la coincidencia."""
    import cv2

    small = cv2.resize(tile, (scale, scale), interpolation=cv2.INTER_AREA)
    template = np.ascontiguousarray(np.rot90(small, rotation // 90))
    scores = cv2.matchTemplate(photo, template, cv2.TM_CCOEFF_NORMED)
    _, best, _, (x, y) = cv2.minMaxLoc(scores)
    return int(x), int(y), float(best)


def tile_positions(data: str, manifest: str, raw_manifest: str, links_dir: str, splits: list[str]) -> list[dict]:
    with open(manifest, encoding="utf-8") as handle:
        wanted = {r["relative_path"] for r in csv.DictReader(handle) if r["split"] in splits}
    links = []
    for path in sorted(glob(f"{links_dir}/*_*.csv")):
        with open(path, encoding="utf-8") as handle:
            links += [r for r in csv.DictReader(handle) if r["tile"] in wanted]
    tiles_of = defaultdict(list)
    for r in links:
        tiles_of[r["photo_id"]].append(r)
    with open(raw_manifest, encoding="utf-8") as handle:
        raws_of = defaultdict(list)
        for r in csv.DictReader(handle):
            raws_of[r["capture_group"]].append(r["relative_path"])

    rows = []
    with zipfile.ZipFile(data) as z:
        for i, (photo_id, tiles) in enumerate(sorted(tiles_of.items()), 1):
            halves = sorted(raws_of.get(photo_id, []), key=number)
            if len(halves) != 2:  # frames de dron sin raw: no hay foto donde ubicarlos
                continue
            first, second = (to_gray(z.read(h)) for h in halves)
            images = [to_gray(z.read(t["tile"])) for t in tiles]
            best = None
            for layout in ("h", "v"):
                photo = join_halves(first, second, layout)
                found = [locate(image, photo, int(t["scale"]), int(t["rotation"])) for image, t in zip(images, tiles)]
                median = float(np.median([f[2] for f in found]))
                if best is None or median > best[0]:
                    best = (median, layout, photo.shape, found)
            _, layout, shape, found = best
            for t, (x, y, score) in zip(tiles, found):
                rows.append({"tile": t["tile"], "photo_id": photo_id, "layout": layout, "x": x, "y": y,
                             "size": int(t["scale"]), "photo_width": shape[1], "photo_height": shape[0],
                             "score": round(score, 3)})
            if i % 50 == 0:
                print(f"  {i}/{len(tiles_of)} fotos", flush=True)
    return rows


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data", default="data/does-v1/DOES.zip")
    parser.add_argument("--manifest", default="manifests/does-v1/tiles.csv")
    parser.add_argument("--raw-manifest", default="manifests/does-v1/raw.csv")
    parser.add_argument("--links", default="links")
    parser.add_argument("--splits", default="val,test", help="splits del manifiesto, separados por coma")
    parser.add_argument("--out", default="links/positions.csv")
    args = parser.parse_args(argv)
    rows = tile_positions(args.data, args.manifest, args.raw_manifest, args.links, args.splits.split(","))
    with open(args.out, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    scores = sorted(r["score"] for r in rows)
    print(f"{len(rows)} recortes ubicados en {len({r['photo_id'] for r in rows})} fotos; "
          f"score mediano {scores[len(scores) // 2]:.3f}, por debajo de 0,85: {sum(s < 0.85 for s in scores)}; "
          f"fotos con las mitades una arriba de otra: {len({r['photo_id'] for r in rows if r['layout'] == 'v'})}. "
          f"Resultado en {args.out}")


if __name__ == "__main__":
    main()

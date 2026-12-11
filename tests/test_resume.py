import csv
import io
import json
import zipfile

import pytest

torch = pytest.importorskip("torch")
import numpy as np
from PIL import Image

import scrap_quality.train as train


def write_data(tmp_path):
    """ZIP y manifiesto chicos con imágenes de ruido (con imágenes lisas la desviación da 0)."""
    archive, manifest, rows = tmp_path / "DOES.zip", tmp_path / "tiles.csv", []
    rng = np.random.default_rng(0)
    with zipfile.ZipFile(archive, "w") as z:
        for split in ("train", "val", "test"):
            for grade in ("E1", "E2", "E40"):
                for i in range(4):  # 12 por split: lotes de 4 completos
                    name = f"{split}-{grade}-{i}.png"
                    buffer = io.BytesIO()
                    Image.fromarray(rng.integers(0, 256, (32, 32, 3), dtype=np.uint8)).save(buffer, "PNG")
                    z.writestr(name, buffer.getvalue())
                    rows.append([name, split, grade, name])
    with manifest.open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["sample_id", "split", "grade", "relative_path"])
        writer.writerows(rows)
    return archive, manifest


def args_for(tmp_path, archive, manifest, run_id, *extra):
    return ["--run-id", run_id, "--out", str(tmp_path), "--manifest", str(manifest), "--data", str(archive),
            "--device", "cpu", "--img-size", "32", "--batch-size", "4", "--epochs", "3", "--workers", "0",
            "--augment", "flip_rot90_crop", "--augment-classes", "E40", "--sampler", "sqrt", *extra]


def history(run):
    with (run / "history.csv").open() as handle:
        rows = list(csv.DictReader(handle))
    # los tiempos cambian de una corrida a otra; el resto tiene que coincidir
    return [{k: v for k, v in row.items() if "seconds" not in k} for row in rows]


def cut_at_epoch(monkeypatch, n):
    """Simula que se apaga la máquina en la época n de entrenamiento."""
    original, calls = train.run_epoch, {"train": 0}

    def run_epoch(model, loader, loss_fn, device, optimizer=None, frozen=False):
        if optimizer is not None:
            calls["train"] += 1
            if calls["train"] == n:
                raise KeyboardInterrupt("se cortó la luz")
        return original(model, loader, loss_fn, device, optimizer, frozen)

    monkeypatch.setattr(train, "run_epoch", run_epoch)


def test_resumed_run_matches_uninterrupted_run(tmp_path, monkeypatch):
    archive, manifest = write_data(tmp_path)
    train.main(args_for(tmp_path, archive, manifest, "seguida"))

    with monkeypatch.context() as m:
        cut_at_epoch(m, 3)
        with pytest.raises(KeyboardInterrupt):
            train.main(args_for(tmp_path, archive, manifest, "cortada"))
    cut = tmp_path / "cortada"
    assert torch.load(cut / "last.pt", weights_only=True)["epoch"] == 2
    assert not (cut / "metrics.json").exists()

    train.main(args_for(tmp_path, archive, manifest, "cortada", "--resume"))

    full = tmp_path / "seguida"
    assert history(cut) == history(full)
    a = torch.load(full / "best.pt", weights_only=True)
    b = torch.load(cut / "best.pt", weights_only=True)
    assert all(torch.equal(a[k], b[k]) for k in a)
    assert not (cut / "last.pt").exists()  # terminó: no queda nada para retomar
    config = json.loads((cut / "config.json").read_text())
    assert [r["after_epoch"] for r in config["resumed"]] == [2]
    metrics_full = json.loads((full / "metrics.json").read_text())
    metrics_cut = json.loads((cut / "metrics.json").read_text())
    assert metrics_cut["best_epoch"] == metrics_full["best_epoch"]
    assert metrics_cut["test"]["accuracy"] == metrics_full["test"]["accuracy"]


def test_resume_refuses_a_different_configuration(tmp_path, monkeypatch):
    archive, manifest = write_data(tmp_path)
    with monkeypatch.context() as m:
        cut_at_epoch(m, 2)
        with pytest.raises(KeyboardInterrupt):
            train.main(args_for(tmp_path, archive, manifest, "r"))
    with pytest.raises(SystemExit):
        train.main(args_for(tmp_path, archive, manifest, "r", "--resume", "--lr", "0.01"))
    # sin --resume no pisa la corrida a medias
    with pytest.raises(SystemExit):
        train.main(args_for(tmp_path, archive, manifest, "r"))
    assert (tmp_path / "r" / "last.pt").exists()


def test_resume_without_checkpoint_starts_from_scratch_and_finished_runs_are_kept(tmp_path):
    archive, manifest = write_data(tmp_path)
    train.main(args_for(tmp_path, archive, manifest, "nueva", "--resume"))
    assert (tmp_path / "nueva" / "metrics.json").exists()
    with pytest.raises(SystemExit):
        train.main(args_for(tmp_path, archive, manifest, "nueva", "--resume"))

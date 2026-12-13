import csv
import json

import pytest

np = pytest.importorskip("numpy")

from scrap_quality.ensemble import ensemble


def fake_run(path, probs, labels=("E1", "E3")):
    path.mkdir()
    (path / "config.json").write_text(json.dumps({"run_id": path.name, "labels": list(labels)}))
    with open(path / "predictions.csv", "w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["sample_id", "split", "true_label", "pred_label", "confidence",
                         *[f"prob_{l}" for l in labels]])
        for i, p in enumerate(probs):
            writer.writerow([f"t{i}", "test", "E1", labels[int(np.argmax(p))], max(p), *p])


def test_ensemble_averages_probabilities_and_reports_each_member(tmp_path):
    # cada corrida acierta un recorte distinto con poca confianza y erra el otro con mucha duda
    fake_run(tmp_path / "s0", [[0.9, 0.1], [0.45, 0.55]])
    fake_run(tmp_path / "s1", [[0.45, 0.55], [0.9, 0.1]])
    out = ensemble(str(tmp_path / "ens"), [str(tmp_path / "s0"), str(tmp_path / "s1")])
    metrics = json.loads((out / "metrics.json").read_text())
    assert metrics["test"]["members_accuracy"] == [0.5, 0.5]
    assert metrics["test"]["accuracy"] == 1.0
    with open(out / "predictions.csv") as handle:
        rows = list(csv.DictReader(handle))
    assert [r["pred_label"] for r in rows] == ["E1", "E1"] and float(rows[0]["prob_E1"]) == pytest.approx(0.675)


def test_ensemble_refuses_runs_with_different_tiles(tmp_path):
    fake_run(tmp_path / "s0", [[0.9, 0.1], [0.4, 0.6]])
    fake_run(tmp_path / "s1", [[0.9, 0.1]])
    with pytest.raises(ValueError):
        ensemble(str(tmp_path / "ens"), [str(tmp_path / "s0"), str(tmp_path / "s1")])

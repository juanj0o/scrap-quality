from scrap_quality.evaluation import classification_metrics


def test_macro_f1_includes_all_declared_classes():
    result = classification_metrics(["E1", "E1", "E2"], ["E1", "E1", "E1"], ["E1", "E2"])
    assert result["accuracy"] == 2 / 3
    assert result["macro_f1"] == 0.4
    assert result["per_class"]["E2"]["recall"] == 0


def test_rejects_unknown_label():
    try:
        classification_metrics(["E1"], ["E3"], ["E1", "E2"])
    except ValueError as error:
        assert "unknown labels" in str(error)
    else:
        raise AssertionError("expected ValueError")


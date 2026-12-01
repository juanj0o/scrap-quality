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



def test_balanced_accuracy_and_confusion_ignore_absent_classes():
    result = classification_metrics(["E1", "E1", "E2"], ["E1", "BG", "E2"], ["BG", "E1", "E2"])
    assert result["balanced_accuracy"] == (0.5 + 1.0) / 2
    assert result["confusion_matrix"] == [[0, 0, 0], [1, 1, 0], [0, 0, 1]]
    assert result["macro_f1_present"] == (2 / 3 + 1.0) / 2

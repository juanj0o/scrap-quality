"""Dependency-free classification metrics for experiment summaries."""

from collections import Counter


def classification_metrics(y_true: list[str], y_pred: list[str], labels: list[str]) -> dict:
    """Return accuracy, macro F1, and per-class precision/recall/F1/support."""
    if not y_true or len(y_true) != len(y_pred):
        raise ValueError("true and predicted labels must have equal, nonzero length")
    if not labels or len(set(labels)) != len(labels):
        raise ValueError("labels must be nonempty and unique")
    unknown = (set(y_true) | set(y_pred)) - set(labels)
    if unknown:
        raise ValueError(f"unknown labels: {sorted(unknown)}")
    counts = Counter(zip(y_true, y_pred))
    per_class = {}
    for label in labels:
        tp = counts[label, label]
        support = sum(counts[label, predicted] for predicted in labels)
        predicted_count = sum(counts[actual, label] for actual in labels)
        precision = tp / predicted_count if predicted_count else 0.0
        recall = tp / support if support else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        per_class[label] = {"precision": precision, "recall": recall, "f1": f1, "support": support}
    present = [label for label in labels if per_class[label]["support"]]
    return {
        "accuracy": sum(actual == predicted for actual, predicted in zip(y_true, y_pred)) / len(y_true),
        "macro_f1": sum(item["f1"] for item in per_class.values()) / len(labels),
        # promedios solo sobre clases con ejemplos: el test no tiene BG
        "macro_f1_present": sum(per_class[label]["f1"] for label in present) / len(present),
        "balanced_accuracy": sum(per_class[label]["recall"] for label in present) / len(present),
        "per_class": per_class,
        # filas: clase real; columnas: clase predicha, en el orden de labels
        "confusion_matrix": [[counts[actual, predicted] for predicted in labels] for actual in labels],
    }


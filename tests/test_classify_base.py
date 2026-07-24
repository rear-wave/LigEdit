from types import SimpleNamespace

import classify_module


def test_classify_batch_returns_base_labels(monkeypatch):
    predictions = [
        SimpleNamespace(label="IC", confidence=0.91),
        SimpleNamespace(label="NCG", confidence=0.82),
    ]
    monkeypatch.setattr(
        classify_module,
        "classify_batch_detailed",
        lambda *args, **kwargs: predictions,
    )

    labels = classify_module.classify_batch([[1, 2], [3, 4]])

    assert labels == ["IC", "NCG"]


def test_classify_batch_raw_returns_base_label_and_confidence(monkeypatch):
    predictions = [
        SimpleNamespace(label="PCG", confidence=0.75),
        SimpleNamespace(label="PNBE", confidence=0.66),
    ]
    monkeypatch.setattr(
        classify_module,
        "classify_batch_detailed",
        lambda *args, **kwargs: predictions,
    )

    results = classify_module.classify_batch_raw([[1], [2]])

    assert results == [("PCG", 0.75), ("PNBE", 0.66)]

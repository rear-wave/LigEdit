from types import SimpleNamespace

import numpy as np

from classify_module import BasePrediction
from feedback_store import FeedbackStore
from tools import import_feedback_folder as importer


def test_import_folder_labels_every_waveform_and_can_train(tmp_path, monkeypatch):
    input_dir = tmp_path / "input"
    input_dir.mkdir()
    lig_path = input_dir / "sample.lig"
    lig_path.touch()
    waveforms = [
        np.arange(32, dtype=np.uint16),
        np.arange(32, dtype=np.uint16) + 10,
    ]
    monkeypatch.setattr(
        importer,
        "collect_waveforms",
        lambda _path: (
            [lig_path],
            [
                (lig_path, index, str(index), waveform)
                for index, waveform in enumerate(waveforms)
            ],
        ),
    )
    monkeypatch.setattr(importer, "get_base_model_hash", lambda: "base-a")
    monkeypatch.setattr(
        importer,
        "classify_batch_detailed",
        lambda values, batch_size: [
            BasePrediction(
                "NCG", 0.8, (0.1, 0.8, 0.05, 0.03, 0.02),
                np.array([1.0, float(index)], dtype=np.float32),
            )
            for index, _value in enumerate(values)
        ],
    )
    monkeypatch.setattr(
        importer,
        "run_feedback_training",
        lambda _root: SimpleNamespace(status="activated", generation=1),
    )

    feedback_dir = tmp_path / "feedback"
    summary = importer.import_feedback_folder(
        input_dir,
        "IC",
        feedback_dir=feedback_dir,
        batch_size=2,
        train=True,
        progress=lambda _message: None,
    )

    records = FeedbackStore(feedback_dir / "feedback.sqlite3").list_records()
    assert summary.file_count == 1
    assert summary.imported_count == summary.database_count == 2
    assert summary.training_status == "activated"
    assert summary.training_generation == 1
    assert {record.corrected_label for record in records} == {"IC"}

from types import SimpleNamespace

import numpy as np

from classify_module import PredictionResult
from feedback_dialog import format_classification_text, format_training_status
from feedback_store import FeedbackStore
from feedback_training import run_feedback_training
import lig_editor


def _result(source="base", effective="NCG"):
    return PredictionResult(
        base_label="NCG",
        base_confidence=0.87,
        probabilities=(0.02, 0.87, 0.03, 0.06, 0.02),
        feature=np.array([1.0, 0.0], dtype=np.float32),
        effective_label=effective,
        source=source,
    )


def test_display_marks_manual_feedback():
    text, tooltip = format_classification_text(
        "白天", _result("manual_exact", "PCG"), with_tooltip=True
    )
    assert text == "白天 | PCG（人工纠正）"
    assert tooltip == "基础预测 NCG 87% → 人工标签 PCG"


def test_waveform_context_menu_contains_correction(qapp, tmp_path, monkeypatch):
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path))
    from main_window import MainWindow

    window = MainWindow()
    window.selected_piece = ("sample.lig", 0)
    window._classify_cache[window.selected_piece] = _result()
    labels = [action.text() for action in window._build_context_menu().actions()]
    assert "纠正分类..." in labels
    window.close()


def test_training_command_supports_source_and_frozen_modes():
    assert lig_editor.build_feedback_training_command(
        False, "python.exe", "C:/work/lig_editor.py"
    ) == ["python.exe", "C:/work/lig_editor.py", "--train-feedback"]
    assert lig_editor.build_feedback_training_command(
        True, "C:/app/LigEdit.exe", "ignored"
    ) == ["C:/app/LigEdit.exe", "--train-feedback"]
    assert lig_editor.build_feedback_training_command(
        True, "C:/app/LigEdit.exe", "ignored", "C:/feedback"
    ) == [
        "C:/app/LigEdit.exe", "--train-feedback",
        "--feedback-dir", "C:/feedback",
    ]


def test_queue_training_records_observable_state(tmp_path, monkeypatch):
    store = FeedbackStore(tmp_path / "feedback.sqlite3")
    store.upsert_feedback(
        np.arange(64, dtype=np.uint16),
        "a.lig", 0, "t", "base-a", "NCG", 0.7,
        (0.1, 0.7, 0.1, 0.05, 0.05), "PCG",
    )
    launched = []
    monkeypatch.setattr(
        lig_editor,
        "launch_feedback_training",
        lambda command: launched.append(command) or SimpleNamespace(pid=1234),
    )
    process = lig_editor.queue_feedback_training(
        store, True, "C:/app/LigEdit.exe", "ignored"
    )
    assert process.pid == 1234
    assert launched == [[
        "C:/app/LigEdit.exe", "--train-feedback",
        "--feedback-dir", str(tmp_path),
    ]]
    assert store.get_state("last_training_status") == "queued"
    assert store.get_state("last_training_pid") == "1234"
    assert format_training_status(store) == "训练状态：后台优化进程已提交"


def test_frozen_launcher_resets_pyinstaller_environment(monkeypatch):
    captured = {}
    monkeypatch.setattr(lig_editor.sys, "frozen", True, raising=False)
    monkeypatch.setattr(
        lig_editor.subprocess,
        "Popen",
        lambda command, **kwargs: captured.update(
            command=command, kwargs=kwargs
        ) or SimpleNamespace(pid=42),
    )
    process = lig_editor.launch_feedback_training(["LigEdit.exe", "--train-feedback"])
    assert process.pid == 42
    assert captured["kwargs"]["env"]["PYINSTALLER_RESET_ENVIRONMENT"] == "1"


def test_clean_feedback_store_is_noop(tmp_path):
    FeedbackStore(tmp_path / "feedback.sqlite3").mark_clean(0)
    outcome = run_feedback_training(tmp_path)
    assert outcome.status == "no_changes"


def test_clean_feedback_retrains_after_main_model_changes(tmp_path, monkeypatch):
    from classify_module import BasePrediction

    store = FeedbackStore(tmp_path / "feedback.sqlite3")
    waveform = np.arange(64, dtype=np.uint16)
    store.upsert_feedback(
        waveform, "a.lig", 0, "160101000000.0", "base-a", "NCG", 0.7,
        (0.1, 0.7, 0.1, 0.05, 0.05), "PCG",
    )
    store.mark_clean(1)
    monkeypatch.setattr("feedback_training.get_base_model_hash", lambda: "base-b")
    monkeypatch.setattr(
        "feedback_training.classify_batch_detailed",
        lambda _waveforms, daylights: [
            BasePrediction(
                "NCG", 0.7, (0.1, 0.7, 0.1, 0.05, 0.05),
                np.array([1.0, 0.0], dtype=np.float32),
            )
        ],
    )

    outcome = run_feedback_training(tmp_path)

    assert outcome.status != "no_changes"


def test_all_cancelled_feedback_builds_empty_generation(tmp_path, monkeypatch):
    store = FeedbackStore(tmp_path / "feedback.sqlite3")
    record = store.upsert_feedback(
        np.arange(64, dtype=np.uint16),
        "a.lig", 0, "t", "base-a", "NCG", 0.7,
        (0.1, 0.7, 0.1, 0.05, 0.05), "PCG",
    )
    store.cancel_feedback(record.waveform_hash)
    monkeypatch.setattr("feedback_training.get_base_model_hash", lambda: "base-a")
    outcome = run_feedback_training(tmp_path)
    assert outcome.status == "activated"
    assert outcome.record_count == 0
    assert store.is_dirty() is False


def test_hidden_training_cli_does_not_start_gui(tmp_path, monkeypatch):
    monkeypatch.setattr(
        "feedback_training.run_feedback_training",
        lambda path: SimpleNamespace(status="no_changes"),
    )
    assert lig_editor.main(
        ["--train-feedback", "--feedback-dir", str(tmp_path)]
    ) == 0


def test_enabled_feedback_rebuilds_with_bundled_onnx(tmp_path, monkeypatch):
    import classify_module

    monkeypatch.setattr(classify_module, "_session", None)
    monkeypatch.setattr(classify_module, "_class_names", None)
    monkeypatch.setattr(classify_module, "_model_hash", None)
    store = FeedbackStore(tmp_path / "feedback.sqlite3")
    waveforms = [
        (np.arange(16000, dtype=np.uint16) + offset).astype(np.uint16)
        for offset in range(4)
    ]
    predictions = classify_module.classify_batch_detailed(waveforms)
    for index, (waveform, prediction) in enumerate(zip(waveforms, predictions)):
        corrected = "PCG" if prediction.label != "PCG" else "NCG"
        store.upsert_feedback(
            waveform, "synthetic.lig", index, str(index),
            classify_module.get_base_model_hash(), prediction.label,
            prediction.confidence, prediction.probabilities, corrected,
        )
    outcome = run_feedback_training(tmp_path)
    assert outcome.status == "activated"
    assert outcome.record_count == 4
    assert (tmp_path / "active.json").is_file()

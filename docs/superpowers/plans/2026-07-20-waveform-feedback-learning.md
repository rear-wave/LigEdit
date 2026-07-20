# Waveform Feedback Learning Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add persistent five-class waveform corrections and a conservative, automatically rebuilt correction model that trains after LigEdit exits without PyTorch or the original training dataset on deployment machines.

**Architecture:** Export the confirmed `ligClassify/weights/old/model.pt` once at build time to an ONNX model that returns both five-class logits and encoder features. Keep that frozen model as the fallback, store human feedback in SQLite under `%LOCALAPPDATA%`, and build a versioned cosine-neighbor correction index after GUI shutdown. Exact human labels always win; generalized overrides pass strict similarity, vote, and leave-one-out gates.

**Tech Stack:** Python 3.11, PyQt5, NumPy, SciPy, ONNX Runtime, SQLite, pytest, PyInstaller; PyTorch and `onnx` are build-time-only dependencies.

## Global Constraints

- Labels are exactly `IC`, `NCG`, `NNBE`, `PCG`, `PNBE` in that order.
- Deployment inference and feedback training must not require PyTorch, GPU, or the original `train_data`.
- Persistent state belongs under `%LOCALAPPDATA%\LigEdit\feedback`, never `_MEIPASS`, the executable directory, or a source-data directory.
- Generalized correction requires at least 3 agreeing neighbors, weighted agreement at least `0.80`, and deterministic leave-one-out precision at least `0.90`.
- A candidate must not underperform the active adapter on the same validation rows.
- Corrupt feedback, failed training, and incompatible artifacts must fall back to the frozen base result.
- Preserve the user's existing edits in `analytics/analyse_dialog.py` and the merge-name change in `main_window.py`.
- Do not restore the user's deleted `checkpoints/resnet.*` or `runtime_hook_onnx.py`; use new artifact names.
- Tests use temporary directories and synthetic waveforms only.

## File Map

- Create `feedback_store.py`: feedback database, waveform serialization, state flags, and CSV export.
- Create `correction_model.py`: correction decisions, leave-one-out threshold selection, artifact versioning, and rollback.
- Create `feedback_training.py`: hidden trainer orchestration, locking, logging, and process launch helpers.
- Create `feedback_dialog.py`: correction chooser and record-management dialog.
- Create `tools/export_ligclassify_model.py`: build-time legacy-five-class PyTorch-to-ONNX export.
- Create `tests/conftest.py`, `tests/test_feedback_store.py`, `tests/test_correction_model.py`, `tests/test_classify_feedback.py`, `tests/test_feedback_training.py`, `tests/test_feedback_dialog.py`, `tests/test_feedback_entrypoint.py`, and `tests/test_model_export.py`.
- Modify `classify_module.py`: detailed base prediction contract, feature output, model metadata, and correction resolution.
- Modify `main_window.py`: context actions, display state, manager action, and dirty-training signal.
- Modify `lig_editor.py`: hidden training CLI and post-event-loop detached launch.
- Modify `build.bat`: bundle the new ONNX/metadata/modules and keep PyTorch excluded.
- Create `checkpoints/ligclassify_legacy.onnx` and `checkpoints/ligclassify_legacy.json` from the confirmed external checkpoint.

---

### Task 1: Persistent Feedback Store

**Files:**
- Create: `feedback_store.py`
- Create: `tests/conftest.py`
- Create: `tests/test_feedback_store.py`

**Interfaces:**
- Consumes: NumPy channel-0 waveforms and base prediction metadata.
- Produces: `FeedbackRecord`, `FeedbackStore`, `waveform_digest()`, `default_feedback_dir()`, and `reenable_feedback()` for every later task.

- [ ] **Step 1: Add shared test path setup and failing persistence tests**

```python
# tests/conftest.py
import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")


# tests/test_feedback_store.py
import csv
import numpy as np

from feedback_store import FeedbackStore, waveform_digest


PROBS = (0.05, 0.70, 0.05, 0.15, 0.05)


def test_upsert_deduplicates_and_preserves_created_time(tmp_path):
    store = FeedbackStore(tmp_path / "feedback.sqlite3")
    waveform = np.arange(16000, dtype=np.uint16)
    first = store.upsert_feedback(
        waveform=waveform,
        source_name="a.lig",
        piece_index=3,
        event_time="2026-07-20T01:02:03Z",
        base_model_hash="base-a",
        base_label="NCG",
        base_confidence=0.70,
        probabilities=PROBS,
        corrected_label="PCG",
    )
    second = store.upsert_feedback(
        waveform=waveform.copy(),
        source_name="copy.lig",
        piece_index=8,
        event_time="2026-07-20T01:02:03Z",
        base_model_hash="base-a",
        base_label="NCG",
        base_confidence=0.70,
        probabilities=PROBS,
        corrected_label="PNBE",
    )
    assert first.waveform_hash == waveform_digest(waveform)
    assert second.created_at == first.created_at
    assert second.corrected_label == "PNBE"
    assert len(store.list_records()) == 1
    np.testing.assert_array_equal(second.waveform, waveform)
    assert store.is_dirty()


def test_cancel_suppresses_then_upsert_reenables(tmp_path):
    store = FeedbackStore(tmp_path / "feedback.sqlite3")
    waveform = np.arange(32, dtype=np.uint16)
    record = store.upsert_feedback(
        waveform, "a.lig", 0, "t", "base-a", "NCG", 0.7, PROBS, "PCG"
    )
    assert store.cancel_feedback(record.waveform_hash)
    assert store.get_record(record.waveform_hash).enabled is False
    store.upsert_feedback(
        waveform, "a.lig", 0, "t", "base-a", "NCG", 0.7, PROBS, "IC"
    )
    assert store.get_record(record.waveform_hash).enabled is True


def test_export_omits_waveform_blob_and_absolute_path(tmp_path):
    store = FeedbackStore(tmp_path / "feedback.sqlite3")
    store.upsert_feedback(
        np.arange(8, dtype=np.uint16), "a.lig", 1, "t", "m", "NCG", 0.7,
        PROBS, "PCG"
    )
    output = tmp_path / "feedback.csv"
    store.export_csv(output)
    with output.open(encoding="utf-8", newline="") as handle:
        row = next(csv.DictReader(handle))
    assert row["source_name"] == "a.lig"
    assert "waveform_blob" not in row
```

- [ ] **Step 2: Run the tests and confirm the missing-module failure**

Run: `conda run -n lightning python -m pytest tests/test_feedback_store.py -q`

Expected: collection fails with `ModuleNotFoundError: No module named 'feedback_store'`.

- [ ] **Step 3: Implement the database and immutable record contract**

```python
# feedback_store.py — required public surface
from dataclasses import dataclass
from pathlib import Path
import csv
import hashlib
import json
import os
import sqlite3
import zlib

import numpy as np

CLASS_NAMES = ("IC", "NCG", "NNBE", "PCG", "PNBE")


@dataclass(frozen=True)
class FeedbackRecord:
    waveform_hash: str
    waveform: np.ndarray
    source_name: str
    piece_index: int
    event_time: str
    base_model_hash: str
    base_label: str
    base_confidence: float
    probabilities: tuple[float, float, float, float, float]
    corrected_label: str
    enabled: bool
    created_at: str
    updated_at: str
    trained_generation: int | None


def default_feedback_dir() -> Path:
    root = os.environ.get("LOCALAPPDATA")
    if not root:
        root = str(Path.home() / "AppData" / "Local")
    return Path(root) / "LigEdit" / "feedback"


def _canonical_waveform(waveform: np.ndarray) -> np.ndarray:
    values = np.asarray(waveform)
    if values.ndim != 1 or values.size == 0:
        raise ValueError("waveform must be a non-empty one-dimensional array")
    return np.ascontiguousarray(values, dtype="<u2")


def waveform_digest(waveform: np.ndarray) -> str:
    values = _canonical_waveform(waveform)
    payload = len(values).to_bytes(8, "little") + values.tobytes()
    return hashlib.sha256(payload).hexdigest()
```

Create `feedback_records` with `waveform_hash TEXT PRIMARY KEY`, compressed `<u2` bytes, the fields from `FeedbackRecord`, `enabled INTEGER NOT NULL`, and `trained_generation INTEGER`. Create `app_state(key TEXT PRIMARY KEY, value TEXT NOT NULL)` in the same `BEGIN IMMEDIATE` migration. `upsert_feedback()` must validate labels/probability length, preserve `created_at`, set `enabled=1`, and set `app_state.dirty` to `"1"` in the same transaction. `cancel_feedback()` sets `enabled=0` and dirty. `reenable_feedback(waveform_hash: str, corrected_label: str) -> FeedbackRecord` validates the label, reuses the stored waveform/metadata, enables the row, and marks dirty in one transaction. `mark_clean(generation)` updates enabled records' generation and dirty to `"0"` atomically. Use `zlib.compress()`/`zlib.decompress()` and reject a decoded byte count other than `sample_count * 2`.

- [ ] **Step 4: Add malformed-data isolation and dirty-state tests**

```python
def test_list_records_isolates_corrupt_blob(tmp_path):
    store = FeedbackStore(tmp_path / "feedback.sqlite3")
    record = store.upsert_feedback(
        np.arange(8, dtype=np.uint16), "a.lig", 0, "t", "m", "NCG", 0.7,
        PROBS, "PCG"
    )
    with store.connect() as connection:
        connection.execute(
            "UPDATE feedback_records SET waveform_blob=? WHERE waveform_hash=?",
            (b"broken", record.waveform_hash),
        )
    records, failures = store.list_records_with_failures()
    assert records == []
    assert failures == [(record.waveform_hash, "invalid compressed waveform")]


def test_mark_clean_records_generation(tmp_path):
    store = FeedbackStore(tmp_path / "feedback.sqlite3")
    store.mark_clean(4)
    assert store.is_dirty() is False
    assert store.get_state("active_generation") == "4"
```

- [ ] **Step 5: Run store tests and commit**

Run: `conda run -n lightning python -m pytest tests/test_feedback_store.py -q`

Expected: all feedback-store tests pass.

```bash
git add feedback_store.py tests/conftest.py tests/test_feedback_store.py
git commit -m "feat: add persistent waveform feedback store"
```

---

### Task 2: Conservative Correction Index

**Files:**
- Create: `correction_model.py`
- Create: `tests/test_correction_model.py`

**Interfaces:**
- Consumes: `CorrectionRow(feature, base_label, corrected_label)` and optional exact/suppressed state.
- Produces: `CorrectionIndex`, `CorrectionDecision`, `build_candidate()`, `resolve_correction()`, `is_candidate_acceptable()`, `save_generation()`, `load_active_index()`, and `activate_generation()`.

- [ ] **Step 1: Write failing decision-gate tests**

```python
# tests/test_correction_model.py
import numpy as np

from correction_model import (
    CorrectionIndex, CorrectionRow, build_candidate, resolve_correction,
)


def _unit(x, y):
    value = np.array([x, y], dtype=np.float32)
    return value / np.linalg.norm(value)


def test_exact_and_suppressed_states_precede_adapter():
    index = CorrectionIndex.empty("base-a", generation=1)
    exact = resolve_correction("NCG", _unit(1, 0), "PCG", False, index)
    suppressed = resolve_correction("NCG", _unit(1, 0), None, True, index)
    assert (exact.label, exact.source) == ("PCG", "manual_exact")
    assert (suppressed.label, suppressed.source) == ("NCG", "base")


def test_three_consistent_neighbors_override_matching_base_class():
    rows = [
        CorrectionRow(_unit(1, 0.00), "NCG", "PCG"),
        CorrectionRow(_unit(1, 0.01), "NCG", "PCG"),
        CorrectionRow(_unit(1, -0.01), "NCG", "PCG"),
        CorrectionRow(_unit(0.99, 0.02), "NCG", "PCG"),
    ]
    index = CorrectionIndex.from_rows(rows, "base-a", 1, threshold=0.95)
    decision = resolve_correction("NCG", _unit(1, 0), None, False, index)
    assert decision.label == "PCG"
    assert decision.source == "adapter"
    assert decision.support >= 3
    assert decision.agreement >= 0.80


def test_different_base_class_and_split_votes_fall_back():
    rows = [
        CorrectionRow(_unit(1, 0.00), "NCG", "PCG"),
        CorrectionRow(_unit(1, 0.01), "NCG", "PNBE"),
        CorrectionRow(_unit(1, -0.01), "NCG", "PCG"),
    ]
    index = CorrectionIndex.from_rows(rows, "base-a", 1, threshold=0.90)
    assert resolve_correction("NNBE", _unit(1, 0), None, False, index).source == "base"
    assert resolve_correction("NCG", _unit(1, 0), None, False, index).source == "base"
```

- [ ] **Step 2: Run the focused tests and confirm the missing-module failure**

Run: `conda run -n lightning python -m pytest tests/test_correction_model.py -q`

Expected: collection fails because `correction_model` does not exist.

- [ ] **Step 3: Implement normalization and deterministic weighted voting**

```python
# correction_model.py — core data types and constants
from dataclasses import dataclass
from pathlib import Path
import hashlib
import json
import os
import shutil

import numpy as np

MIN_SUPPORT = 3
MIN_AGREEMENT = 0.80
MIN_VALIDATION_PRECISION = 0.90


@dataclass(frozen=True)
class CorrectionRow:
    feature: np.ndarray
    base_label: str
    corrected_label: str


@dataclass(frozen=True)
class CorrectionDecision:
    label: str
    source: str
    similarity: float | None = None
    agreement: float | None = None
    support: int = 0


@dataclass(frozen=True)
class CorrectionIndex:
    features: np.ndarray
    base_labels: np.ndarray
    corrected_labels: np.ndarray
    base_model_hash: str
    generation: int
    threshold: float | None
    validation_precision: float
    validation_coverage: int

    @classmethod
    def empty(cls, base_model_hash: str, generation: int):
        return cls(
            np.empty((0, 0), np.float32), np.empty(0, dtype="U5"),
            np.empty(0, dtype="U5"), base_model_hash, generation, None, 1.0, 0
        )
```

Normalize every feature to unit L2 length and reject zero/non-finite rows. `resolve_correction()` handles exact and suppressed states first. Adapter voting filters rows by matching `base_label`, computes cosine similarity, retains at most the five highest rows above `threshold`, requires three votes for the winner, and uses non-negative similarity as vote weight. Break equal votes by `IC, NCG, NNBE, PCG, PNBE` order so results are reproducible.

- [ ] **Step 4: Add leave-one-out and artifact activation tests**

```python
def test_candidate_disables_generalization_when_precision_gate_fails():
    rows = [
        CorrectionRow(_unit(1, i / 100), "NCG", "PCG" if i % 2 else "PNBE")
        for i in range(8)
    ]
    candidate = build_candidate(rows, "base-a", generation=2)
    assert candidate.threshold is None
    assert candidate.validation_coverage == 0


def test_artifact_activation_keeps_backup(tmp_path):
    from correction_model import activate_generation, load_active_index, save_generation

    first = CorrectionIndex.empty("base-a", generation=1)
    second = CorrectionIndex.empty("base-a", generation=2)
    first_dir = save_generation(tmp_path, first)
    activate_generation(tmp_path, first_dir)
    second_dir = save_generation(tmp_path, second)
    activate_generation(tmp_path, second_dir)
    assert load_active_index(tmp_path).generation == 2
    assert json.loads((tmp_path / "backup.json").read_text())["generation"] == 1
```

- [ ] **Step 5: Implement threshold selection and versioned artifacts**

For each row, evaluate it against an index built from all other rows. Candidate thresholds are the descending unique finite pairwise similarities, clipped to `[0.0, 1.0]`. Retain thresholds with at least one covered row and precision `>= 0.90`; select maximum coverage, then maximum precision, then the highest threshold. If none qualify, create an exact-only index with `threshold=None`.

`is_candidate_acceptable(candidate, active, rows)` evaluates both indexes on the same leave-one-out rows. A generalized candidate must have precision at least `0.90`, make no more incorrect overrides than the active index, and make at least as many correct overrides. An exact-only candidate replaces the active index only when the active index is absent, incompatible, or falls below `0.90` on the current rows; otherwise retain the still-valid active generation. The explicit all-records-cancelled path may always activate an empty generation so removed feedback cannot survive.

Write each generation under `models/generation-000001.tmp`, using `adapter.npz` with `allow_pickle=False`-compatible arrays and `metadata.json` containing schema `ligedit_correction_v1`, model hash, generation, threshold, metrics, feature dimension, and SHA-256 of `adapter.npz`. Rename the completed directory to `generation-000001`. Atomically replace `active.json`; copy its previous contents to `backup.json` first. `load_active_index()` validates schema, checksum, labels, shapes, finiteness, and requested base-model hash.

- [ ] **Step 6: Run algorithm tests and commit**

Run: `conda run -n lightning python -m pytest tests/test_correction_model.py -q`

Expected: all correction-model tests pass.

```bash
git add correction_model.py tests/test_correction_model.py
git commit -m "feat: add guarded waveform correction index"
```

---

### Task 3: Detailed ONNX Inference Contract

**Files:**
- Modify: `classify_module.py:137-264,414-473`
- Create: `tests/test_classify_feedback.py`

**Interfaces:**
- Consumes: ONNX outputs `type_logits` and `features`, exact feedback state, and `CorrectionIndex`.
- Produces: `BasePrediction`, `PredictionResult`, `classify_batch_detailed()`, `apply_correction()`, `get_base_model_hash()`. Preserve existing `classify_batch_raw()` tuple output for callers outside `MainWindow`.

- [ ] **Step 1: Write failing result-contract tests with a fake ONNX session**

```python
# tests/test_classify_feedback.py
import numpy as np

import classify_module
from correction_model import CorrectionIndex


class FakeSession:
    def run(self, _outputs, inputs):
        count = len(inputs["waveform"])
        logits = np.tile(np.array([[0.0, 3.0, 1.0, 0.5, -1.0]], np.float32), (count, 1))
        features = np.tile(np.array([[3.0, 4.0]], np.float32), (count, 1))
        return [logits, features]


def test_detailed_batch_returns_probabilities_and_normalized_features(monkeypatch):
    monkeypatch.setattr(classify_module, "_session", FakeSession())
    monkeypatch.setattr(classify_module, "_class_names", list(classify_module.CLASS_NAMES))
    results = classify_module.classify_batch_detailed(
        [np.arange(16000, dtype=np.float32)]
    )
    assert results[0].label == "NCG"
    assert len(results[0].probabilities) == 5
    np.testing.assert_allclose(results[0].feature, [0.6, 0.8], atol=1e-6)


def test_apply_correction_preserves_base_confidence():
    base = classify_module.BasePrediction("NCG", 0.70, (0.1, 0.7, 0.1, 0.05, 0.05), np.array([1.0, 0.0]))
    result = classify_module.apply_correction(
        base, exact_label="PCG", suppressed=False,
        index=CorrectionIndex.empty("base-a", 1),
    )
    assert result.effective_label == "PCG"
    assert result.source == "manual_exact"
    assert result.base_confidence == 0.70
```

- [ ] **Step 2: Run focused tests and verify the missing-interface failure**

Run: `conda run -n lightning python -m pytest tests/test_classify_feedback.py -q`

Expected: failure reports missing `CLASS_NAMES`, `BasePrediction`, or `classify_batch_detailed`.

- [ ] **Step 3: Add immutable prediction types and two-output inference**

```python
CLASS_NAMES = ("IC", "NCG", "NNBE", "PCG", "PNBE")


@dataclass(frozen=True)
class BasePrediction:
    label: str
    confidence: float
    probabilities: tuple[float, float, float, float, float]
    feature: np.ndarray


@dataclass(frozen=True)
class PredictionResult:
    base_label: str
    base_confidence: float
    probabilities: tuple[float, float, float, float, float]
    feature: np.ndarray
    effective_label: str
    source: str
    correction_similarity: float | None
```

Change the default model path to `checkpoints/ligclassify_legacy.onnx` and metadata path to `checkpoints/ligclassify_legacy.json`. Validate metadata schema `ligedit_base_model_v1`, exact class order, feature dimension, ONNX SHA-256, and preprocessing schema `legacy_minmax_8000_v1` before creating the session. `classify_batch_detailed()` runs the existing legacy filter/crop/min-max pipeline, reads both outputs, applies softmax, normalizes each feature row, and returns one `BasePrediction` per input. A malformed output raises `ValueError` without changing `_session`.

Keep `classify_batch_raw()` as:

```python
def classify_batch_raw(waveforms, checkpoint_path=None, batch_size=256):
    return [
        (result.label, result.confidence)
        for result in classify_batch_detailed(waveforms, checkpoint_path, batch_size)
    ]
```

`apply_correction(base, exact_label, suppressed, index, base_model_hash=None)` delegates to `resolve_correction()` and constructs `PredictionResult`; when `base_model_hash` is omitted it calls `get_base_model_hash()`. No artificial confidence is assigned to manual or adapter labels.

- [ ] **Step 4: Add model-mismatch fallback tests**

```python
def test_apply_correction_ignores_index_for_other_base_model():
    base = classify_module.BasePrediction("NCG", 0.7, (0.1, 0.7, 0.1, 0.05, 0.05), np.array([1.0, 0.0]))
    index = CorrectionIndex.empty("other-model", 1)
    result = classify_module.apply_correction(
        base, exact_label=None, suppressed=False, index=index,
        base_model_hash="current-model",
    )
    assert (result.effective_label, result.source) == ("NCG", "base")
```

- [ ] **Step 5: Run inference-contract tests and commit**

Run: `conda run -n lightning python -m pytest tests/test_classify_feedback.py tests/test_correction_model.py -q`

Expected: all selected tests pass.

```bash
git add classify_module.py tests/test_classify_feedback.py
git commit -m "feat: expose base prediction features for feedback"
```

---

### Task 4: Exit-Time Training Orchestrator

**Files:**
- Create: `feedback_training.py`
- Create: `tests/test_feedback_training.py`

**Interfaces:**
- Consumes: `FeedbackStore`, `classify_batch_detailed()`, correction artifact functions.
- Produces: `TrainingOutcome`, `run_feedback_training()`, `training_lock()`, and status state for the next GUI launch.

- [ ] **Step 1: Write failing no-op, rebuild, and failure-preservation tests**

```python
# tests/test_feedback_training.py
import numpy as np

from feedback_store import FeedbackStore
from feedback_training import run_feedback_training


def test_clean_store_does_not_create_generation(tmp_path):
    store = FeedbackStore(tmp_path / "feedback.sqlite3")
    store.mark_clean(0)
    outcome = run_feedback_training(tmp_path)
    assert outcome.status == "no_changes"
    assert not (tmp_path / "models" / "active.json").exists()


def test_training_failure_preserves_active_pointer(tmp_path, monkeypatch):
    from correction_model import CorrectionIndex, activate_generation, save_generation

    store = FeedbackStore(tmp_path / "feedback.sqlite3")
    store.upsert_feedback(
        np.arange(64, dtype=np.uint16), "a.lig", 0, "t", "base-a", "NCG",
        0.7, (0.1, 0.7, 0.1, 0.05, 0.05), "PCG"
    )
    models = tmp_path / "models"
    generation_dir = save_generation(models, CorrectionIndex.empty("base-a", 7))
    activate_generation(models, generation_dir)
    before = (models / "active.json").read_bytes()
    monkeypatch.setattr("feedback_training.classify_batch_detailed", lambda *_args, **_kwargs: (_ for _ in ()).throw(RuntimeError("boom")))
    outcome = run_feedback_training(tmp_path)
    assert outcome.status == "failed"
    assert (models / "active.json").read_bytes() == before
    assert store.is_dirty()
```

- [ ] **Step 2: Run tests and verify the missing-module failure**

Run: `conda run -n lightning python -m pytest tests/test_feedback_training.py -q`

Expected: collection fails with missing `feedback_training`.

- [ ] **Step 3: Implement orchestration, comparison, and status persistence**

```python
@dataclass(frozen=True)
class TrainingOutcome:
    status: str
    generation: int
    record_count: int
    reason: str


def run_feedback_training(feedback_dir=None) -> TrainingOutcome:
    root = Path(feedback_dir) if feedback_dir else default_feedback_dir()
    store = FeedbackStore(root / "feedback.sqlite3")
    if not store.is_dirty():
        return TrainingOutcome("no_changes", int(store.get_state("active_generation") or 0), 0, "clean")
```

Within the process lock, load valid enabled records and isolate corrupt rows into `training.log`. Batch their raw waveforms through `classify_batch_detailed()`, construct `CorrectionRow` from freshly computed feature/base label and stored corrected label, and use the current base-model hash. Compare candidate and active adapters on the same deterministic rows. Activate when the candidate satisfies the 0.90 gate and is not worse; when every record is disabled, activate an empty exact-only generation so stale generalization disappears. Call `mark_clean()` only after successful activation. Persist `last_training_status`, `last_training_reason`, and ISO timestamp in `app_state`.

Use an exclusive `training.lock` created with `os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)`. Store PID and timestamp, reject a live lock, and remove a lock older than two hours before one retry. Always unlink a lock owned by the current process in `finally`.

- [ ] **Step 4: Add candidate-regression and cancellation-rebuild tests**

```python
def test_all_cancelled_records_activate_empty_generation(tmp_path, monkeypatch):
    store = FeedbackStore(tmp_path / "feedback.sqlite3")
    record = store.upsert_feedback(
        np.arange(64, dtype=np.uint16), "a.lig", 0, "t", "base-a", "NCG",
        0.7, (0.1, 0.7, 0.1, 0.05, 0.05), "PCG"
    )
    store.cancel_feedback(record.waveform_hash)
    monkeypatch.setattr("feedback_training.get_base_model_hash", lambda: "base-a")
    outcome = run_feedback_training(tmp_path)
    assert outcome.status == "activated"
    assert outcome.record_count == 0
    assert store.is_dirty() is False
```

- [ ] **Step 5: Run orchestrator tests and commit**

Run: `conda run -n lightning python -m pytest tests/test_feedback_training.py tests/test_feedback_store.py tests/test_correction_model.py -q`

Expected: all selected tests pass.

```bash
git add feedback_training.py tests/test_feedback_training.py
git commit -m "feat: add guarded exit-time feedback trainer"
```

---

### Task 5: Right-Click Correction and Immediate Display

**Files:**
- Create: `feedback_dialog.py`
- Modify: `main_window.py:20-61,296-305,475-543,614-705`
- Create: `tests/test_feedback_dialog.py`

**Interfaces:**
- Consumes: `PredictionResult`, `FeedbackStore`, active `CorrectionIndex`.
- Produces: `choose_correct_label()`, `format_classification_text()`, context actions, and immediate feedback-cache updates.

- [ ] **Step 1: Write failing chooser/display tests**

```python
# tests/test_feedback_dialog.py
from classify_module import PredictionResult
from feedback_dialog import format_classification_text


def _result(source="base", effective="NCG"):
    import numpy as np

    return PredictionResult(
        base_label="NCG", base_confidence=0.87,
        probabilities=(0.02, 0.87, 0.03, 0.06, 0.02),
        feature=np.array([1.0, 0.0], dtype=np.float32),
        effective_label=effective, source=source, correction_similarity=None,
    )


def test_display_distinguishes_base_and_manual_labels():
    assert format_classification_text("白天", _result()) == "白天 | NCG (87%)"
    text, tooltip = format_classification_text(
        "白天", _result("manual_exact", "PCG"), with_tooltip=True
    )
    assert text == "白天 | PCG（人工纠正）"
    assert tooltip == "基础预测 NCG 87% → 人工标签 PCG"
```

- [ ] **Step 2: Run the test and confirm the missing-module failure**

Run: `conda run -n lightning python -m pytest tests/test_feedback_dialog.py -q`

Expected: collection fails because `feedback_dialog` does not exist.

- [ ] **Step 3: Implement chooser helper and integrate feedback state**

```python
def choose_correct_label(parent, base_label, base_confidence, current_label=None):
    prompt = f"基础预测：{base_label} ({base_confidence * 100:.0f}%)\n请选择正确类别："
    initial = CLASS_NAMES.index(current_label) if current_label in CLASS_NAMES else 0
    label, accepted = QInputDialog.getItem(
        parent, "纠正分类", prompt, list(CLASS_NAMES), initial, False
    )
    return str(label) if accepted else None
```

Initialize `FeedbackStore(default_feedback_dir()/"feedback.sqlite3")` and load the active adapter once in `MainWindow.__init__`; failures set adapter to `None` and post one status message. Replace cache tuple values with `PredictionResult`. During `_classify_file_sync()`, compute `waveform_digest()`, read the record, pass enabled labels or suppression state to `apply_correction()`, and cache the final result.

Build context actions dynamically: `纠正分类…` for a base result, `修改纠错…` for an enabled record, and `取消纠错` for an enabled record. `ctx_correct_classification()` reads channel `0`, rejects a selected label equal to the base label, writes the database transaction, recomputes that cache entry, refreshes its tree row, and sets the training-dirty status. A failed transaction leaves the old cache/display unchanged. `ctx_cancel_correction()` marks the row disabled and immediately calls `apply_correction(..., suppressed=True)` so a stale adapter cannot reapply it.

- [ ] **Step 4: Add an offscreen context-menu smoke test**

```python
def test_context_menu_exposes_correction_action(qapp, monkeypatch):
    from main_window import MainWindow

    window = MainWindow()
    window.selected_piece = ("sample.lig", 0)
    window._classify_cache[("sample.lig", 0)] = _result()
    labels = [action.text() for action in window._build_context_menu().actions()]
    assert "纠正分类…" in labels
    window.close()
```

Add a session-scoped `qapp` fixture to `tests/conftest.py` that creates or reuses `QApplication([])`.

```python
@pytest.fixture(scope="session")
def qapp():
    from PyQt5.QtWidgets import QApplication

    app = QApplication.instance() or QApplication([])
    yield app
```

- [ ] **Step 5: Run UI integration tests and commit**

Run: `conda run -n lightning python -m pytest tests/test_feedback_dialog.py tests/test_classify_feedback.py -q`

Expected: all selected tests pass. If the full `MainWindow` smoke test cannot run because the model artifact is not created until Task 8, monkeypatch `main_window.load_model` and `load_active_index`; do not skip the assertion.

```bash
git add feedback_dialog.py main_window.py tests/conftest.py tests/test_feedback_dialog.py
git commit -m "feat: add waveform classification correction actions"
```

---

### Task 6: Feedback Record Manager

**Files:**
- Modify: `feedback_dialog.py`
- Modify: `main_window.py:94-119,1158-1166`
- Modify: `tests/test_feedback_dialog.py`

**Interfaces:**
- Consumes: `FeedbackStore` CRUD/export operations.
- Produces: `FeedbackManagerDialog.feedback_changed` signal and `MainWindow.open_feedback_manager()`.

- [ ] **Step 1: Write a failing table-population test**

```python
def test_manager_lists_enabled_and_cancelled_records(qapp, tmp_path):
    import numpy as np
    from feedback_dialog import FeedbackManagerDialog
    from feedback_store import FeedbackStore

    store = FeedbackStore(tmp_path / "feedback.sqlite3")
    record = store.upsert_feedback(
        np.arange(16, dtype=np.uint16), "a.lig", 2, "t", "m", "NCG", 0.7,
        (0.1, 0.7, 0.1, 0.05, 0.05), "PCG"
    )
    store.cancel_feedback(record.waveform_hash)
    dialog = FeedbackManagerDialog(store)
    assert dialog.table.rowCount() == 1
    assert dialog.table.item(0, 5).text() == "已取消"
```

- [ ] **Step 2: Run the test and verify the missing-class failure**

Run: `conda run -n lightning python -m pytest tests/test_feedback_dialog.py::test_manager_lists_enabled_and_cancelled_records -q`

Expected: failure reports missing `FeedbackManagerDialog`.

- [ ] **Step 3: Implement the bounded management dialog**

Use a `QTableWidget` with fixed columns `时间、文件、片段、基础预测、人工标签、状态、训练代次`; store `waveform_hash` in `Qt.UserRole`, disable direct cell edits, sort newest first, and provide `修改标签…`, `取消/重新启用`, `导出 CSV…`, and `关闭` buttons. Re-enable requires selecting a five-class label and calls `FeedbackStore.reenable_feedback(waveform_hash, corrected_label)`, which retains the stored waveform. Emit `feedback_changed` only after a successful database transaction. Errors use `QMessageBox.critical` and retain the current row.

Add `数据处理 > 纠错记录管理…` in `MainWindow`. On `feedback_changed`, reload exact feedback state, reapply results for loaded pieces by waveform hash, refresh affected rows, and leave the store dirty for exit training.

- [ ] **Step 4: Run manager tests and commit**

Run: `conda run -n lightning python -m pytest tests/test_feedback_dialog.py tests/test_feedback_store.py -q`

Expected: all selected tests pass.

```bash
git add feedback_dialog.py main_window.py tests/test_feedback_dialog.py
git commit -m "feat: add feedback record management dialog"
```

---

### Task 7: Hidden Training Entry Point and Detached Shutdown Launch

**Files:**
- Modify: `lig_editor.py:71-90`
- Modify: `main_window.py:44-66`
- Create: `tests/test_feedback_entrypoint.py`

**Interfaces:**
- Consumes: `FeedbackStore.is_dirty()` and `run_feedback_training()`.
- Produces: `build_feedback_training_command()`, `launch_feedback_training()`, and `main(argv=None)` with GUI/trainer branches.

- [ ] **Step 1: Write failing command and dispatch tests**

```python
# tests/test_feedback_entrypoint.py
from pathlib import Path

import lig_editor


def test_source_training_command_includes_script():
    command = lig_editor.build_feedback_training_command(
        frozen=False, executable="python.exe", script_path=Path("C:/work/lig_editor.py")
    )
    assert command == ["python.exe", "C:/work/lig_editor.py", "--train-feedback"]


def test_frozen_training_command_reuses_executable():
    command = lig_editor.build_feedback_training_command(
        frozen=True, executable="C:/app/LigEdit.exe", script_path=Path("ignored.py")
    )
    assert command == ["C:/app/LigEdit.exe", "--train-feedback"]


def test_training_cli_does_not_construct_qapplication(monkeypatch, tmp_path):
    called = []
    monkeypatch.setattr(lig_editor, "run_feedback_training", lambda path: called.append(path))
    assert lig_editor.main(["--train-feedback", "--feedback-dir", str(tmp_path)]) == 0
    assert called == [tmp_path]
```

- [ ] **Step 2: Run focused tests and confirm missing-interface failures**

Run: `conda run -n lightning python -m pytest tests/test_feedback_entrypoint.py -q`

Expected: failures report missing command builder or `main(argv)` support.

- [ ] **Step 3: Implement CLI parsing and Windows detached launch**

```python
def build_feedback_training_command(frozen, executable, script_path):
    if frozen:
        return [str(executable), "--train-feedback"]
    return [str(executable), str(script_path), "--train-feedback"]


def launch_feedback_training(command):
    flags = 0
    if os.name == "nt":
        flags = (
            subprocess.CREATE_NEW_PROCESS_GROUP
            | subprocess.DETACHED_PROCESS
            | subprocess.CREATE_NO_WINDOW
        )
    return subprocess.Popen(
        command, close_fds=True, creationflags=flags,
        stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
```

Parse only `--train-feedback` and optional `--feedback-dir` before importing PyQt. Trainer mode configures file logging and returns `0` for `activated`/`no_changes`, `2` for `locked`, and `1` for `failed`. GUI mode preserves `.lig` positional arguments. After `app.exec_()` returns, query the window store; if dirty, construct and detach the hidden command. Do not train inside `closeEvent` and do not wait for the process.

At startup, read `last_training_status`. Show one status-bar message for a previous failure, without a modal dialog or file-load block.

- [ ] **Step 4: Test the non-blocking launcher**

```python
def test_launcher_uses_detached_stdio(monkeypatch):
    captured = {}
    monkeypatch.setattr(lig_editor.subprocess, "Popen", lambda command, **kwargs: captured.update(command=command, kwargs=kwargs))
    lig_editor.launch_feedback_training(["LigEdit.exe", "--train-feedback"])
    assert captured["kwargs"]["stdin"] is lig_editor.subprocess.DEVNULL
    assert captured["kwargs"]["stdout"] is lig_editor.subprocess.DEVNULL
    assert captured["kwargs"]["close_fds"] is True
```

- [ ] **Step 5: Run entry-point tests and commit**

Run: `conda run -n lightning python -m pytest tests/test_feedback_entrypoint.py tests/test_feedback_training.py -q`

Expected: all selected tests pass.

```bash
git add lig_editor.py main_window.py tests/test_feedback_entrypoint.py
git commit -m "feat: train feedback model after GUI shutdown"
```

---

### Task 8: Export Confirmed Five-Class Model and Package Artifacts

**Files:**
- Create: `tools/export_ligclassify_model.py`
- Create: `tests/test_model_export.py`
- Create: `checkpoints/ligclassify_legacy.onnx`
- Create: `checkpoints/ligclassify_legacy.json`
- Modify: `build.bat:7-40`

**Interfaces:**
- Consumes: external `ligClassify/weights/old/model.pt` and its local `models.py`/`checkpoints.py`.
- Produces: ONNX input `waveform`; outputs `type_logits` and `features`; metadata schema `ligedit_base_model_v1`.

- [ ] **Step 1: Write exporter metadata and parity tests**

```python
# tests/test_model_export.py
import json
import os
import numpy as np
from pathlib import Path
import pytest

from tools.export_ligclassify_model import export_model


@pytest.fixture
def ligclassify_root():
    value = os.environ.get("LIGCLASSIFY_ROOT")
    if not value or not Path(value).is_dir():
        pytest.skip("LIGCLASSIFY_ROOT does not point to the external source checkout")
    return Path(value)


def test_export_writes_fixed_contract(tmp_path, ligclassify_root):
    output = tmp_path / "model.onnx"
    metadata = tmp_path / "model.json"
    export_model(
        ligclassify_root / "weights" / "old" / "model.pt",
        output, metadata, ligclassify_root,
    )
    value = json.loads(metadata.read_text(encoding="utf-8"))
    assert value["schema"] == "ligedit_base_model_v1"
    assert value["class_names"] == ["IC", "NCG", "NNBE", "PCG", "PNBE"]
    assert value["preprocess_schema"] == "legacy_minmax_8000_v1"
    assert value["feature_dim"] > 0
    assert len(value["onnx_sha256"]) == 64
```

Make `ligclassify_root` read `LIGCLASSIFY_ROOT` and skip with an explicit reason only when the external source checkout is absent. In the normal workspace command, set it to `C:\Users\Administrator\Desktop\ligClassify`; do not copy or modify files in that repository.

- [ ] **Step 2: Install the build-only exporter dependency and verify the initial failure**

Run: `conda run -n ligclassify python -m pip install onnx onnxruntime pytest`

Expected: `onnx`, `onnxruntime`, and `pytest` install into the `ligclassify` environment; no LigEdit runtime dependency changes.

Run: `set LIGCLASSIFY_ROOT=C:\Users\Administrator\Desktop\ligClassify && conda run -n ligclassify python -m pytest tests/test_model_export.py -q`

Expected: collection fails because the exporter does not exist.

- [ ] **Step 3: Implement strict legacy checkpoint export**

```python
class LegacyFeatureExport(torch.nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, waveform):
        features = self.model._encode(waveform)
        return self.model.type_head(features), features
```

`export_model()` temporarily prepends `ligclassify_root` to `sys.path`, calls `load_model_checkpoint()`, requires schema `legacy_five_class` and exact type order, and wraps the loaded model in `eval()` mode. Export with sample shape `[2, 1, 8000]`, opset 17, input name `waveform`, output names `type_logits`/`features`, and a dynamic batch axis only. Compute ONNX SHA-256 after writing. Load the exported file with ONNX Runtime and compare logits/features against PyTorch for a fixed synthetic tensor using `rtol=1e-4, atol=1e-5`; delete both output files on parity failure.

- [ ] **Step 4: Generate the repository artifacts**

Run:

```cmd
set LIGCLASSIFY_ROOT=C:\Users\Administrator\Desktop\ligClassify
conda run -n ligclassify python tools\export_ligclassify_model.py --checkpoint C:\Users\Administrator\Desktop\ligClassify\weights\old\model.pt --output checkpoints\ligclassify_legacy.onnx --metadata checkpoints\ligclassify_legacy.json --ligclassify-root C:\Users\Administrator\Desktop\ligClassify
```

Expected: the command prints the five labels, feature dimension, ONNX hash, and `PyTorch/ONNX parity: PASS`.

- [ ] **Step 5: Update the Windows build without restoring deleted artifacts**

Remove `--runtime-hook runtime_hook_onnx.py`, replace `checkpoints/resnet.onnx` with both new checkpoint files, add hidden imports for `feedback_store`, `correction_model`, `feedback_training`, and `feedback_dialog`, retain `--collect-binaries onnxruntime`, and retain `--exclude-module=torch`. Change the final PyInstaller entry script from `main_window.py` to `lig_editor.py`; otherwise `LigEdit.exe --train-feedback` would launch the GUI instead of the hidden trainer. Do not add the `.pt` checkpoint to PyInstaller.

- [ ] **Step 6: Run export/runtime tests and commit**

Run: `set LIGCLASSIFY_ROOT=C:\Users\Administrator\Desktop\ligClassify && conda run -n ligclassify python -m pytest tests/test_model_export.py -q`

Expected: exporter metadata and parity tests pass.

Run: `conda run -n lightning python -m pytest tests/test_classify_feedback.py -q`

Expected: detailed ONNX inference tests pass using the generated runtime artifact.

```bash
git add tools/export_ligclassify_model.py tests/test_model_export.py checkpoints/ligclassify_legacy.onnx checkpoints/ligclassify_legacy.json build.bat
git commit -m "build: bundle five-class feedback feature model"
```

---

### Task 9: Full Verification and Manual Acceptance

**Files:**
- Modify only if verification reveals a scoped defect in files from Tasks 1-8.

**Interfaces:**
- Consumes: the complete feedback-learning flow.
- Produces: verified source runtime and Windows executable with no regression to base classification.

- [ ] **Step 1: Run the entire automated suite**

Run: `conda run -n lightning python -m pytest -q`

Expected: every runtime test passes with zero failures. The exporter test has one documented skip when `LIGCLASSIFY_ROOT` is unset and is executed separately under `ligclassify`; no other skip is expected.

- [ ] **Step 2: Compile every runtime module**

Run:

```cmd
conda run -n lightning python -m compileall -q analytics tests tools lig_editor.py lig_parser.py main_window.py pipeline.py pipeline_dialog.py waveform_widget.py classify_module.py classify_dialog.py feedback_store.py correction_model.py feedback_training.py feedback_dialog.py
```

Expected: exit code `0` and no syntax errors.

- [ ] **Step 3: Exercise the source workflow with an isolated feedback directory**

Set `LOCALAPPDATA` to a new temporary directory for this manual run, start `python lig_editor.py`, open a representative `.lig`, correct one leaf item, verify the `（人工纠正）` marker and manager row, then close the GUI. Confirm `feedback.sqlite3`, `training.log`, and an active generation appear below the temporary `LigEdit\feedback` directory. Restart, reopen the file, and confirm the exact waveform uses the human label. Cancel the record, confirm immediate base fallback, close, and confirm the rebuilt generation excludes it.

- [ ] **Step 4: Build and smoke-test the packaged executable**

Run: `build.bat`

Expected: `dist\LigEdit.exe` exists and the build log contains no missing hidden import or missing checkpoint error.

Run: `dist\LigEdit.exe`

Expected: the GUI loads a `.lig`, displays one of the five labels, persists a correction, exits without waiting for training, and a hidden `--train-feedback` process writes `training.log`. Task Manager must not show a persistent trainer after the log reports completion.

- [ ] **Step 5: Inspect the final diff and commit verification-only fixes**

Run: `git status --short` and `git diff --check`.

Expected: no generated local feedback database, logs, `build/`, `dist/`, external waveforms, or unrelated user edits are staged. If Task 9 required a scoped fix, stage only its code/test files and commit:

```bash
git commit -m "fix: harden waveform feedback integration"
```

If no fix was required, do not create an empty commit.

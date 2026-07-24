# LigEdit Desktop Simplification Implementation Plan

> **Execution:** Implement inline in the current repository. Do not dispatch subagents and do not modify host datasets.

**Goal:** Remove all Web and correction-model functionality from LigEdit, retain a stable base-model desktop editor, and produce a verified one-file Windows executable.

**Architecture:** The PyQt main window will depend only on `.lig` editing, analysis, and base ONNX classification. `classify_module.py` will expose base predictions without feedback overlays; `lig_editor.py` will only launch the desktop application. Correction and feedback modules, tools, tests, UI actions, and packaging imports will be deleted.

**Tech Stack:** Python 3.11, PyQt5, NumPy/SciPy, ONNX Runtime, pytest, PyInstaller.

## Global Constraints

- Keep waveform viewing, editing, import/export, analysis, saving, and base-model classification.
- Remove manual correction, feedback persistence, correction inference, and correction training completely.
- Do not modify `Desktop\train_data`, `Desktop\correct_data`, or `.ligedit` runtime data.
- Keep `LigEdit.spec` and `build.bat` aligned.
- Build `dist\LigEdit.exe` as a one-file windowed executable.

---

### Task 1: Protect the retained desktop core

**Files:**
- Create: `tests/test_lig_editor_core.py`
- Create: `tests/test_classify_base.py`
- Modify: `classify_module.py`
- Modify: `lig_editor.py`

**Interfaces:**
- `SaveLigFile(output_path, raw_data, header_size, piece_offsets, deleted_indices) -> None`
- `MergeLigFiles(filepaths, output_path) -> int`
- `classify_batch(waveforms, checkpoint_path=None, batch_size=256, daylights=None) -> list[str]`

- [ ] Add a test that builds a synthetic header plus two byte ranges, calls `SaveLigFile`, and asserts the piece count becomes one and only the undeleted bytes remain.
- [ ] Add a test that stubs `ReadLigFileWithOffsets`, calls `MergeLigFiles`, and asserts pieces are sorted by time and the returned count is correct.
- [ ] Add a test that stubs `classify_batch_detailed` with base `PredictionResult` values and asserts `classify_batch` returns their labels without loading feedback state.
- [ ] Run `python -m pytest -q tests/test_lig_editor_core.py tests/test_classify_base.py` and verify the retained interfaces pass before and after pruning.

### Task 2: Remove correction behavior from runtime code

**Files:**
- Modify: `main_window.py`
- Modify: `classify_module.py`
- Modify: `classify_dialog.py`
- Modify: `lig_editor.py`

**Interfaces:**
- `MainWindow` caches and displays the `PredictionResult` returned by `classify_batch_detailed`.
- Folder classification writes base `label`, `confidence`, and probability fields only.
- Program exit returns the Qt exit code without spawning another process.

- [ ] Remove feedback/correction imports, state initialization, startup training status, menu actions, context-menu actions, correction handlers, and correction display suffixes from `main_window.py`.
- [ ] Replace every correction overlay in the waveform refresh path with the corresponding base prediction already returned by `classify_batch_detailed`.
- [ ] Remove `CorrectionContext`, `apply_correction`, feedback batch functions, correction metadata, and feedback-adjusted classification paths from `classify_module.py`.
- [ ] Make `classify_batch` a thin label projection over `classify_batch_detailed`; retain ONNX preprocessing, confidence, class probabilities, model metadata, and folder classification.
- [ ] Remove correction-model status text from `classify_dialog.py`.
- [ ] Remove `--train-feedback`, detached subprocess helpers, and exit-time training from `lig_editor.py`.
- [ ] Run `python -m compileall -q lig_editor.py main_window.py classify_module.py classify_dialog.py` and the focused tests.

### Task 3: Delete obsolete correction files and tests

**Files:**
- Delete: `correction_dataset.py`
- Delete: `correction_model.py`
- Delete: `feedback_dialog.py`
- Delete: `feedback_store.py`
- Delete: `feedback_training.py`
- Delete: `tools/import_feedback_folder.py`
- Delete: `tools/deduplicate_correction_dataset.py`
- Delete: `tools/restore_correction_dataset.py`
- Delete: `tests/test_classify_feedback.py`
- Delete: `tests/test_correction_dataset.py`
- Delete: `tests/test_correction_model.py`
- Delete: `tests/test_feedback_integration.py`
- Delete: `tests/test_feedback_store.py`
- Delete: `tests/test_import_feedback_folder.py`

**Interfaces:**
- No production or test file imports a module whose name begins with `feedback_` or `correction_`.

- [ ] Delete the obsolete files listed above.
- [ ] Run `rg -n "feedback|correction|纠错|反馈" -g "*.py" -g "*.spec" -g "*.bat" .` and remove all remaining runtime and packaging references.
- [ ] Run `python -m pytest -q`; expected result is all retained core tests passing.

### Task 4: Simplify packaging and documentation

**Files:**
- Modify: `LigEdit.spec`
- Modify: `build.bat`
- Modify: `README.md`
- Modify: `AGENTS.md`

**Interfaces:**
- Both packaging entry points include the same application modules and model assets.
- Documentation describes LigEdit as desktop-only and directs correction workflows to LigWeb.

- [ ] Remove correction hidden imports from `LigEdit.spec` and `build.bat`.
- [ ] Remove correction behavior from README and contributor guidance; add the LigWeb repository link for Web and correction workflows.
- [ ] Run `git diff --check` and `python -m compileall -q .`.
- [ ] Run `python -m pytest -q` and record the passing test count.

### Task 5: Rebuild and smoke-test LigEdit

**Files:**
- Replace generated artifact: `dist/LigEdit.exe`

**Interfaces:**
- `dist\LigEdit.exe` starts as a windowed desktop application and does not launch a correction trainer when closed.

- [ ] Run `pyinstaller --clean --noconfirm LigEdit.spec`.
- [ ] Verify `dist\LigEdit.exe` exists and record its size and SHA-256 hash.
- [ ] Launch the executable, wait for the process to remain alive long enough to create the main window, then close only the smoke-test process.
- [ ] Confirm no child command line contains `--train-feedback`.
- [ ] Run `git status --short` and ensure generated output remains ignored.

# LigEdit Desktop Simplification Design

## Goal

Reduce LigEdit to a standalone desktop editor for `.lig` files. LigEdit will keep waveform viewing, editing, import/export, analysis, saving, and base-model classification. Web services and all correction-model behavior belong exclusively to LigWeb.

## Scope

Remove the complete correction chain:

- manual correction actions and correction-management UI;
- feedback database access and correction state caching;
- correction-model loading, inference overrides, and exit-time training;
- correction dataset/import/maintenance tools;
- correction-specific tests, documentation, and PyInstaller imports.

Historical datasets and runtime data under `Desktop\correct_data` are not modified.

## Architecture

`main_window.py` consumes only base predictions from `classify_module.py`. The classification module exposes base-model batch and file classification without consulting feedback state. `lig_editor.py` only launches the PyQt application and no longer supports background correction training.

Core `.lig` parsing remains in `lig_parser.py`; saving and merging remain in `lig_editor.py`. Existing pipeline and analytics modules stay unchanged.

## Packaging

Keep `LigEdit.spec` and `build.bat` aligned. Remove correction modules from hidden imports while retaining the bundled ONNX model and ONNX Runtime binaries. Build a one-file, windowed `dist\LigEdit.exe`.

## Verification

Retain portable parser tests and add focused tests for save/merge behavior and base-classification interfaces. Run:

```powershell
python -m compileall -q .
python -m pytest -q
pyinstaller --clean --noconfirm LigEdit.spec
```

Finally launch the packaged executable, confirm it remains running without an immediate startup error, and close the smoke-test process.

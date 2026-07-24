# Repository Guidelines

## Project Structure & Module Organization

LigEdit is the Python 3.11 PyQt5 desktop application for viewing and processing `.lig` lightning-waveform files. `lig_editor.py` is the entry point; `main_window.py` and `waveform_widget.py` implement the desktop interface. Keep binary parsing, signal processing, station matching, and shared time utilities in `lig_parser.py`. Batch workflows belong in `pipeline.py`, with Qt wrappers in `pipeline_dialog.py`. The `analytics/` package separates core analysis from dialogs. Desktop ONNX compatibility remains in `classify_module.py`.

The LAN web application, correction workflows, dataset synchronization, and
scheduled model training are maintained independently in
`C:\Users\Administrator\Desktop\LigWeb` and
`https://github.com/rear-wave/LigWeb`. Do not add Web, feedback persistence, or
correction-model code to this repository.

## Build, Test, and Development Commands

```powershell
conda activate lightning
python lig_editor.py
python lig_editor.py sample.lig
python -m compileall -q analytics lig_editor.py lig_parser.py main_window.py pipeline.py classify_module.py
python -m pytest -q
build.bat
```

## Coding Style & Testing

Use four-space indentation and PEP 8 spacing. Use `snake_case` for functions and variables, `PascalCase` for Qt widgets and workers, and `UPPER_SNAKE_CASE` for constants. Keep computation outside dialogs and preserve established public names where compatibility requires them.

Add `pytest` coverage under `tests/` using `test_<module>.py` and `test_<behavior>()`. For GUI changes, exercise representative `.lig` files manually and verify malformed or empty input.

## Commits & Pull Requests

Use concise Conventional Commit subjects such as `fix: preserve waveform scale`. Keep commits focused. Pull requests should describe visible behavior, affected modules, validation, and screenshots for GUI changes. Never commit datasets, runtime databases, generated models, build output, logs, secrets, or local IDE settings.

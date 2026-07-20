# Repository Guidelines

## Project Structure & Module Organization

LigEdit is a Python 3.11 desktop application for viewing and processing `.lig` lightning-waveform files. `lig_editor.py` is the primary entry point, while `main_window.py` and `waveform_widget.py` implement the PyQt5/pyqtgraph interface. Keep binary parsing, signal processing, station matching, and shared time utilities in `lig_parser.py`. Batch workflows belong in `pipeline.py`; their Qt wrappers live in `pipeline_dialog.py`. The `analytics/` package separates core trace, clustering, and analysis logic (`*_core.py`) from dialogs (`*_dialog.py`). Runtime assets such as `LigHead.lig`, `Limitbyt`, `站点经纬度.txt`, and `checkpoints/` are bundled by PyInstaller.

## Build, Test, and Development Commands

Activate the expected environment before development:

```powershell
conda activate lightning
python lig_editor.py                 # launch the GUI
python lig_editor.py sample.lig      # launch and open a file
python -m compileall -q analytics lig_editor.py lig_parser.py main_window.py pipeline.py
build.bat                            # create dist\LigEdit.exe on Windows
```

The environment requires PyQt5, pyqtgraph, NumPy, SciPy, pandas, scikit-learn, openpyxl, and ONNX Runtime. `build.bat` installs PyInstaller if necessary.

## Coding Style & Naming Conventions

Use four-space indentation and PEP 8 spacing. Prefer `snake_case` for functions, methods, and variables; `PascalCase` for Qt widgets and worker classes; and `UPPER_SNAKE_CASE` for constants. Prefix private helpers and callbacks with `_`. Preserve established public names such as `ReadLigFile` when compatibility matters. Keep computation in parser/core modules and UI/thread orchestration in dialog modules. No formatter or linter is currently configured, so match nearby code and keep imports grouped by standard library, third-party, and local modules.

## Testing Guidelines

There is no automated test suite or coverage threshold. At minimum, run the compile command above and manually exercise affected GUI paths with representative `.lig` files. For parser or analytics changes, verify malformed/empty input and output-file behavior. New automated tests should use `pytest`, live under `tests/`, and follow `test_<module>.py` and `test_<behavior>()` naming.

## Commit & Pull Request Guidelines

History follows concise Conventional Commit-style subjects, commonly `feat:`, `fix:`, and `chore:` (often followed by a Chinese summary). Keep each commit focused. Pull requests should explain the user-visible change, affected modules, and manual validation; link relevant issues and include screenshots for GUI changes. Call out changes to binary assets, model checkpoints, or PyInstaller resource lists explicitly. Do not commit `build/`, `dist/`, virtual environments, logs, or local IDE settings.

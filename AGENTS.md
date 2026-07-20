# Repository Guidelines

## Project Structure & Module Organization

LigEdit is a Python 3.11 LAN web application for `.lig` lightning waveforms. `webapp/app.py` defines the FastAPI routes, `webapp/service.py` owns file access and classification workflows, and `webapp/static/` contains the browser UI. Keep binary parsing and signal utilities in `lig_parser.py`, ONNX inference in `classify_module.py`, and feedback persistence/training in `feedback_store.py`, `correction_model.py`, and `feedback_training.py`. The older PyQt entry points remain available for compatibility, but new user-facing work should target the Web application. Tests live in `tests/`; model assets live in `checkpoints/`.

## Data & Configuration

Large datasets are host data, never repository content. Defaults are `Desktop\train_data` (read-only training data) and `Desktop\correct_data` (writable corrections). The latter stores runtime state in `.ligedit/` and exports in `exports/`. Override locations with the `LIGEDIT_*` variables documented in `.env.example`. API file access must remain confined to these configured roots.

## Build, Test, and Development Commands

```powershell
pip install -r requirements-web.txt
run_web.bat                         # local server on 0.0.0.0:8088
run_web_docker.bat                  # build and run the recommended container
python -m compileall -q webapp lig_parser.py classify_module.py
python -m pytest -q
```

Use one Uvicorn worker because the ONNX session and correction trainer are process-local. Do not restore PyInstaller as the primary deployment path.

## Coding Style & Testing

Use four-space indentation, PEP 8 spacing, `snake_case` for functions and variables, `PascalCase` for classes, and `UPPER_SNAKE_CASE` for constants. Keep HTTP handlers thin and place synchronous business logic in `LigEditService`. Frontend code uses dependency-free HTML, CSS, and JavaScript so LAN clients require only a browser.

Add `pytest` coverage for API service behavior, path confinement, binary portability, feedback persistence, and malformed input. Run tests plus a Docker health check with a representative `.lig` file before merging.

## Commit & Pull Request Guidelines

Use concise Conventional Commit subjects such as `feat: add LAN waveform API` or `fix: use fixed-width LIG fields`. Pull requests must describe user-visible behavior, external-data impacts, validation commands, and screenshots for frontend changes. Never commit datasets, SQLite feedback files, generated exports, build output, logs, secrets, or local IDE settings.

# LigEdit

LigEdit 是用于查看和处理 `.lig` 雷电波形文件的 Python 3.11 / PyQt5 桌面应用。局域网网页版本已独立迁移到：

```text
C:\Users\Administrator\Desktop\LigWeb
```

新的 Web 功能、Docker 部署、IC 自动同步和每日 22:00 主模型训练均在 LigWeb 中维护；LigEdit 不再提供 Web 启动脚本。

## 桌面端运行

激活包含 PyQt5、pyqtgraph、NumPy、SciPy 和 ONNX Runtime 的环境：

```powershell
conda activate lightning
python lig_editor.py
python lig_editor.py sample.lig
```

## 项目结构

- `lig_editor.py`：桌面程序入口和 LIG 写入兼容函数。
- `main_window.py`、`waveform_widget.py`：PyQt5/pyqtgraph 界面。
- `lig_parser.py`：二进制解析、滤波、站点和时间工具。
- `pipeline.py`、`pipeline_dialog.py`：批处理流程。
- `analytics/`：轨迹、聚类和分析模块。
- `classify_module.py`：桌面端 ONNX 分类兼容接口。
- `feedback_store.py`、`correction_model.py`：桌面端纠错记录与模型兼容逻辑。

## 验证

```powershell
python -m compileall -q analytics lig_editor.py lig_parser.py main_window.py pipeline.py
python -m pytest -q
```

桌面端仍可通过 `build.bat` 构建旧式 Windows 可执行文件，但服务器部署请使用 LigWeb。

# LigEdit

LigEdit 是用于查看和处理 `.lig` 雷电波形文件的 Python 3.11 / PyQt5
桌面应用。Web、人工纠错、纠错数据管理及模型训练统一由
[LigWeb](https://github.com/rear-wave/LigWeb) 提供。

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
- `classify_module.py`：主模型 ONNX 分类接口。
- `checkpoints/ligclassify_main.onnx`：从 LigWeb 训练目录复制的当前主模型。
- `tests/`：LIG 解析、保存/合并和主模型分类测试。

## 验证

```powershell
python -m compileall -q analytics lig_editor.py lig_parser.py main_window.py pipeline.py classify_module.py
python -m pytest -q
pyinstaller --clean --noconfirm LigEdit.spec
```

也可运行 `build.bat` 生成单文件 Windows 应用 `dist\LigEdit.exe`。

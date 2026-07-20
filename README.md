# LigEdit Web

LigEdit 是面向 `.lig` 雷电波形的局域网 Web 工作台。后端负责读取服务器上的波形、ONNX 分类、纠错记录和自动训练；前端由后端直接提供，局域网其他主机只需浏览器，无需安装 Python 或打包 EXE。

## 数据目录

数据不进入 Git 仓库，默认使用本机桌面的两个目录：

- `C:\Users\Administrator\Desktop\train_data`：训练集，只读挂载，按 `IC/NCG/NNBE/PCG/PNBE` 分类。
- `C:\Users\Administrator\Desktop\correct_data`：纠错数据，可写。纠错库、训练状态和模型保存在 `.ligedit/`，导出文件保存在 `exports/`。

可通过 `.env.example` 中的环境变量覆盖路径。API 只允许访问这两个根目录内的 `.lig` 文件，并拒绝路径穿越。

## 推荐部署：Docker

安装并启动 Docker Desktop，然后运行：

```powershell
cd C:\Users\Administrator\Desktop\LigEdit
.\run_web_docker.bat
```

启动脚本优先注册 `LigEditMainModelTraining` 计划任务；若系统不允许创建计划任务，则自动写入当前用户的登录启动项并运行一个轻量调度进程。两种方式均在每天 22:00 启动训练。

本机打开 `http://127.0.0.1:8088`。其他主机使用 `http://<服务器局域网IP>:8088`。如 Windows 防火墙未放行，可在管理员 PowerShell 执行：

```powershell
New-NetFirewallRule -DisplayName "LigEdit Web 8088" -Direction Inbound -Action Allow -Protocol TCP -LocalPort 8088 -Profile Private
```

查看与停止服务：

```powershell
docker logs -f ligedit-web
.\stop_web_docker.bat
```

## 本机 Python 运行

```powershell
pip install -r requirements-web.txt
.\run_web.bat
```

服务固定使用一个进程，避免多个进程同时加载 ONNX 模型或重复启动纠错训练。交互式 API 文档位于 `/api/docs`。

## 浏览器功能

- 浏览、搜索训练集和纠错集中的 `.lig` 文件。
- 批量分类片段，并列显示主模型和纠错模型的结果与来源。
- 绘制原始及滤波波形，查看概率和采集元数据。
- 右键片段纠正类别并写入纠错库。
- 数据文件栏可收起为左侧悬浮球；“关闭 LIG”会清空工作区并释放服务器解析缓存。
- 可将勾选的人工纠错片段按类别加入纠错数据集。
- 在波形片段栏选择或拖拽多个 `.lig` 文件时，仅上传到“待处理”区；完成纠错并点击“添加到纠错集”后，数据才进入正式纠错集。
- 勾选、标记删除并导出新的 `.lig` 文件。
- 上传 `.lig` 文件到服务器纠错集。

## 自动训练

- 纠错模型由 Web 服务在北京时间每逢整点检查并训练；没有新增纠错时安全跳过。
- 主模型由 Windows 计划任务每天 22:00 启动。训练视图使用硬链接合并 `train_data`、按类别存放的 `correct_data`，并加入能定位回源文件的人工纠错片段，不复制 15 GB 原始训练集。
- 主模型调用桌面 `ligClassify` 的最新五分类网络，使用本机 `miniconda3` Python 和 GPU。通过验证的新 ONNX 模型原子写入 `correct_data\.ligedit\main_model\current.onnx`，网页会自动热加载。

手动检查或立即执行主模型任务：

```powershell
schtasks /Query /TN LigEditMainModelTraining
.\run_main_training.bat
```

完整训练默认 50 轮；日志位于 `correct_data\.ligedit\main_model\scheduled-training.log`。网页顶部显示两种模型的训练状态和下一次时间。

## 开发与测试

```powershell
python -m compileall -q webapp
python -m pytest -q
```

Web 后端入口是 `webapp/app.py`，业务逻辑位于 `webapp/service.py`，无构建步骤的前端资源位于 `webapp/static/`。

# LigEdit Web

LigEdit 是面向 `.lig` 雷电波形的局域网 Web 工作台。后端负责读取服务器上的波形、ONNX 分类、纠错记录和模型训练；前端由后端直接提供，局域网其他主机只需浏览器，无需安装 Python 或打包 EXE。

## 数据目录

数据不进入 Git 仓库，默认使用本机桌面的两个目录：

- `C:\Users\Administrator\Desktop\train_data`：训练集，只读挂载，按 `IC/NCG/NNBE/PCG/PNBE` 分类。
- `C:\Users\Administrator\Desktop\correct_data`：纠错数据，可写。纠错库和模型保存在 `.ligedit/`，导出文件保存在 `exports/`。

可通过 `.env.example` 中的环境变量覆盖路径。API 只允许访问这两个根目录内的 `.lig` 文件，并拒绝路径穿越。

## 推荐部署：Docker

安装并启动 Docker Desktop，然后运行：

```powershell
cd C:\Users\Administrator\Desktop\LigEdit
.\run_web_docker.bat
```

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
- 批量分类片段并显示基础模型、人工纠正或纠错模型来源。
- 绘制原始及滤波波形，查看概率和采集元数据。
- 右键片段纠正类别，后台重训并激活纠错模型。
- 勾选、标记删除并导出新的 `.lig` 文件。
- 上传 `.lig` 文件到服务器纠错集。

## 开发与测试

```powershell
python -m compileall -q webapp
python -m pytest -q
```

Web 后端入口是 `webapp/app.py`，业务逻辑位于 `webapp/service.py`，无构建步骤的前端资源位于 `webapp/static/`。

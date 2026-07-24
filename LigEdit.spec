# -*- mode: python ; coding: utf-8 -*-
from PyInstaller.utils.hooks import collect_dynamic_libs

binaries = []
binaries += collect_dynamic_libs('onnxruntime')


a = Analysis(
    ['lig_editor.py'],
    pathex=[],
    binaries=binaries,
    datas=[('LigHead.lig', '.'), ('Limitbyt', '.'), ('站点经纬度.txt', '.'), ('checkpoints/ligclassify_legacy.onnx', 'checkpoints'), ('checkpoints/ligclassify_legacy.json', 'checkpoints')],
    hiddenimports=['PyQt5', 'PyQt5.QtCore', 'PyQt5.QtGui', 'PyQt5.QtWidgets', 'PyQt5.sip', 'pyqtgraph', 'numpy', 'scipy', 'scipy.signal', 'scipy.stats', 'scipy.ndimage', 'pandas', 'pandas._libs', 'sklearn', 'sklearn.cluster', 'sklearn.mixture', 'sklearn.manifold', 'sklearn.preprocessing', 'sklearn.decomposition', 'sklearn.neighbors', 'sklearn.metrics', 'lig_parser', 'pipeline', 'pipeline_dialog', 'waveform_widget', 'main_window', 'analytics', 'analytics.trace_core', 'analytics.trace_dialog', 'analytics.cluster_core', 'analytics.cluster_dialog', 'analytics.analyse_core', 'analytics.analyse_dialog', 'classify_module', 'classify_dialog'],
    hookspath=[],
    hooksconfig={},
    runtime_hooks=['runtime_hook_onnx.py'],
    excludes=[
        'matplotlib', 'tkinter', 'torch', 'torchvision', 'torchaudio',
        'tensorflow', 'h5py', 'numba', 'llvmlite', 'OpenGL',
        'pyqtgraph.opengl', 'IPython', 'PIL', 'pytest', 'setuptools',
    ],
    noarchive=False,
    optimize=0,
)
pyz = PYZ(a.pure)

exe = EXE(
    pyz,
    a.scripts,
    a.binaries,
    a.datas,
    [],
    name='LigEdit',
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=True,
    upx_exclude=[],
    runtime_tmpdir=None,
    console=False,
    disable_windowed_traceback=False,
    argv_emulation=False,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
)

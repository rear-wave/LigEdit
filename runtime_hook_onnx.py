"""Load ONNX Runtime before Qt in frozen Windows builds.

Both libraries ship native C/C++ dependencies.  Registering the extraction
directories and importing ONNX Runtime first prevents Windows from resolving
its DLLs against incompatible copies that Qt or another extension loaded.
"""

import os
import sys


if sys.platform == "win32" and getattr(sys, "frozen", False):
    extraction_dir = os.path.abspath(sys._MEIPASS)
    onnxruntime_dir = os.path.join(extraction_dir, "onnxruntime", "capi")
    dll_dirs = [path for path in (onnxruntime_dir, extraction_dir)
                if os.path.isdir(path)]

    # add_dll_directory handles must stay alive for the lifetime of the process.
    handles = []
    for directory in dll_dirs:
        handles.append(os.add_dll_directory(directory))
    sys._ligedit_dll_directory_handles = handles

    current_path = os.environ.get("PATH", "")
    os.environ["PATH"] = os.pathsep.join(dll_dirs + [current_path])

    try:
        import onnxruntime  # noqa: F401
    except Exception as error:
        # Let classify_module show the actionable error in the application UI.
        sys._ligedit_onnxruntime_preload_error = repr(error)

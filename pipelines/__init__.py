import os
import sys
from pathlib import Path

# Add NVIDIA CUDA DLL search paths on Windows so ONNX Runtime can find CUDA 13/12 libraries
if sys.platform == "win32":
    _site_packages = Path(sys.prefix) / "Lib" / "site-packages" / "nvidia"
    if _site_packages.exists():
        for _p in list(_site_packages.glob("**/bin/x86_64")) + list(_site_packages.glob("**/bin")):
            if _p.is_dir():
                try:
                    os.add_dll_directory(str(_p))
                except Exception:
                    pass
                os.environ["PATH"] = str(_p) + os.pathsep + os.environ.get("PATH", "")

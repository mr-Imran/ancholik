"""Windows workaround, applied on import.

With the CUDA build of PyTorch on Windows (seen with torch 2.11.0+cu128 on
Python 3.14), cuDNN's main DLL cannot find its companion DLLs, and the process
dies with "Cannot load symbol cudnnGetVersion" the first time the model runs
attention on the GPU. Putting torch's lib folder on PATH lets Windows find them.
"""
import os
import sys

if sys.platform == "win32":
    import torch

    _lib = os.path.join(os.path.dirname(torch.__file__), "lib")
    if _lib not in os.environ.get("PATH", "").split(os.pathsep):
        os.environ["PATH"] = _lib + os.pathsep + os.environ.get("PATH", "")

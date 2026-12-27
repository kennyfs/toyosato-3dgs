"""Copied to gsplat/csrc.py by gsplat_cache.sh: loads the gsplat_cuda.so that an earlier VM compiled. gsplat tries this module first and
compiles by itself when it raises ImportError (another torch or Python version). The build folder alone did not help: ninja sees that
gsplat's sources (fresh from pip) and torch's headers (new Colab image) are newer than the cached objects and compiles everything again."""
import glob, importlib.util, sys

_f = glob.glob("/root/.cache/torch_extensions/*/gsplat_cuda/gsplat_cuda.so")
if not _f: raise ImportError("no compiled gsplat_cuda.so")
_s = importlib.util.spec_from_file_location("gsplat_cuda", _f[0]); _m = importlib.util.module_from_spec(_s); _s.loader.exec_module(_m)
sys.modules[__name__] = _m

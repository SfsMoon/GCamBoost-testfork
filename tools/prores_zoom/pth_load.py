"""Minimal torch-free loader for PyTorch .pth checkpoints (zip format) -> dict of numpy arrays.

Only handles plain tensor state dicts (float32/float16), which is all we need for
Real-ESRGAN compact weights. Uses a restricted unpickler: nothing outside the
handful of torch rebuild helpers is ever resolved.
"""
import pickle
import zipfile

import numpy as np

_DT = {"FloatStorage": np.float32, "HalfStorage": np.float16, "DoubleStorage": np.float64,
       "LongStorage": np.int64, "IntStorage": np.int32}


class _Storage:
    def __init__(self, dtype):
        self.dtype = dtype


def _rebuild_tensor_v2(storage, offset, size, stride, *_):
    raw, dt = storage
    a = np.frombuffer(raw, dtype=dt)
    if not size:
        return a[offset:offset + 1].reshape(()).copy()
    item = a.itemsize
    return np.lib.stride_tricks.as_strided(a[offset:], shape=tuple(size),
                                           strides=tuple(s * item for s in stride)).copy()


def load(path):
    z = zipfile.ZipFile(path)
    names = z.namelist()
    pkl = next(n for n in names if n.endswith("data.pkl"))
    root = pkl[: -len("data.pkl")]

    class U(pickle.Unpickler):
        def find_class(self, mod, name):
            if mod == "torch._utils" and name == "_rebuild_tensor_v2":
                return _rebuild_tensor_v2
            if mod == "torch" and name in _DT:
                return _Storage(_DT[name])
            if mod == "collections" and name == "OrderedDict":
                import collections
                return collections.OrderedDict
            raise pickle.UnpicklingError(f"refusing {mod}.{name}")

        def persistent_load(self, pid):
            _, st, key, _loc, _n = pid
            return (z.read(f"{root}data/{key}"), st.dtype)

    obj = U(z.open(pkl)).load()
    for k in ("params_ema", "params", "state_dict"):
        if isinstance(obj, dict) and k in obj:
            obj = obj[k]
    return {k: np.asarray(v, dtype=np.float32) for k, v in obj.items()}


if __name__ == "__main__":
    import sys
    for k, v in load(sys.argv[1]).items():
        print(k, v.shape)

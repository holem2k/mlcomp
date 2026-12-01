from pathlib import Path
import ctypes
import json
import os
import subprocess
import sys
import tempfile

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

import numpy as np

HERE = Path(__file__).resolve().parent


def _cpu_has(*flags):
    try:
        text = Path("/proc/cpuinfo").read_text()
    except Exception:
        return False
    have = set()
    for line in text.splitlines():
        if line.startswith("flags"):
            have = set(line.split(":", 1)[1].split())
            break
    return all(f in have for f in flags)


def _load(path, bucket=False):
    lib = ctypes.CDLL(str(path))
    p = ctypes.c_void_p
    for f in ("tf_size_mats", "tf_size_vecs", "tf_size_state"):
        getattr(lib, f).restype = ctypes.c_long
    lib.tf_config.argtypes = [p]
    lib.tf_config.restype = ctypes.c_long
    lib.tf_init.argtypes = [p, p, p, p, p, ctypes.c_int, ctypes.c_int, ctypes.c_float]
    lib.tf_init.restype = ctypes.c_long
    lib.tf_net.argtypes = lib.tf_step.argtypes = [p, p, ctypes.c_int, p]
    lib.tf_net.restype = lib.tf_step.restype = None
    if bucket:
        lib.tf_bucket.restype = ctypes.c_int
    return lib


def _compile(cflags, name):
    err = None
    for d in (tempfile.gettempdir(), str(HERE), os.path.expanduser("~"), "/app/.cache"):
        try:
            os.makedirs(d, exist_ok=True)
            out = os.path.join(d, f"wnn_{name}_{os.getpid()}.so")
            subprocess.run(["cc", "-O3", "-shared", "-fPIC", "-march=native", *cflags,
                            str(HERE / "wnn_tf.c"), "-o", out, "-lm"], check=True, capture_output=True, timeout=300)
            return _load(out, bucket=name == "base")
        except Exception as e:
            err = e
    raise RuntimeError(f"wnn_tf.c для {name} не компилируется: {err}")


class _Native:
    def __init__(self, lib, name, config):
        self.lib, self.name = lib, name
        cfg = np.zeros(10, np.int64)
        lib.tf_config(cfg.ctypes.data)
        if [int(c) for c in cfg[[0, 1, 2, 3, 4, 6, 7, 8, 9]]] != config:
            raise RuntimeError(f"устройство библиотеки {name} не то")
        self.mats = np.load(HERE / f"mats_{name}.npy")
        self.vecs = np.load(HERE / f"vecs_{name}.npy")
        self.nodes = np.zeros(1, np.dtype([("feat", "<i4"), ("thr", "<f4"), ("left", "<i4"), ("right", "<i4")]))
        self.leaves = np.zeros(1, np.float64)
        self.roots = np.zeros(1, np.int32)
        got = lib.tf_init(self.mats.ctypes.data, self.vecs.ctypes.data, self.nodes.ctypes.data,
                          self.leaves.ctypes.data, self.roots.ctypes.data, 0, 0, 0.0)
        if got != len(self.mats) or lib.tf_size_vecs() != len(self.vecs):
            raise RuntimeError(f"размер весов {name} не тот")
        self.state = np.zeros(lib.tf_size_state(), np.float32)
        self.x = np.zeros(112, np.float32)
        self.out = np.zeros(2, np.float32)
        self.px, self.ps, self.po = self.x.ctypes.data, self.state.ctypes.data, self.out.ctypes.data
        self.fn = lib.tf_step
        self.t = 0

    def reset(self):
        self.t = 0

    def step(self, row):
        self.x[:] = row
        self.fn(self.px, self.ps, self.t, self.po)
        self.t += 1
        return self.out


class PredictionModel:
    def __init__(self):
        meta = json.loads((HERE / "meta.json").read_text())
        self.backends = {}
        kinds = []
        for name in ("base", "event"):
            errors = []
            candidates = [("собрана заранее", lambda name=name: _load(HERE / f"wnn_{name}.so", bucket=name == "base")),
                          ("скомпилирована на месте", lambda name=name: _compile(meta[f"{name}_cflags"], name))]
            for kind, make in candidates:
                try:
                    self.backends[name] = _Native(make(), name, meta["config"])
                    kinds.append(f"{name}: {kind}")
                    break
                except Exception as e:
                    errors.append(f"{kind}: {e}")
            if name not in self.backends:
                raise RuntimeError(f"модель {name} на C не загрузилась — " + "; ".join(errors))
        print("v85: " + ", ".join(kinds), file=sys.stderr, flush=True)
        self.current_seq_ix = None
        self.previous_step = None
        self._selftest()

    def _reset(self, seq_ix):
        self.current_seq_ix = seq_ix
        self.previous_step = None
        self.t = 0
        self.calm = None
        self.warm = []
        self.base.reset()
        self.event.reset()

    @property
    def base(self):
        return self.backends["base"]

    @property
    def event(self):
        return self.backends["event"]

    def _selftest(self):
        X = np.load(HERE / "test_x.npy")
        want = np.load(HERE / "test_out.npy")
        got = np.zeros((len(X), 2), np.float32)
        self._reset(-1)
        for i, row in enumerate(X):
            got[i] = self._step(row)
        d = np.abs(got - want)
        if not (d.max() <= 0.2 * want.std() and np.sqrt((d ** 2).mean()) <= 0.05 * want.std()):
            raise RuntimeError(f"самопроверка не прошла: max {d.max():.4g}, rms {np.sqrt((d ** 2).mean()):.4g}, "
                               f"std {want.std():.4g}, calm {self.calm}")
        self.current_seq_ix = None
        self.previous_step = None

    def _step(self, row):
        if self.t < 100:
            self.warm.append(row.copy())
            out = self.base.step(row)
            if self.t == 99:
                self.calm = self.base.lib.tf_bucket() == 3
                if self.calm:
                    self.event.reset()
                    for old in self.warm:
                        self.event.step(old)
        else:
            out = self.event.step(row) if self.calm else self.base.step(row)
        self.t += 1
        return out

    def predict(self, data_point):
        seq_ix = int(data_point.seq_ix)
        step = int(data_point.step_in_seq)
        if self.current_seq_ix != seq_ix:
            self._reset(seq_ix)
        elif self.previous_step is not None and step != self.previous_step + 1:
            self._reset(seq_ix)
        self.previous_step = step
        out = self._step(data_point.state)
        if not data_point.need_prediction:
            return None
        return out.copy()

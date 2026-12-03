"""ML backend: LaMa inpainting (Resolution-robust Large Mask Inpainting).

The traditional pipeline fills defects by diffusing the surrounding colours
inwards (Telea), which is exact on flat colour but smears texture.  LaMa is
a neural network trained to continue texture and structure through a hole,
so repairs inside photos, hair, fabric or patterns look natural.

The model file comes from OpenCV's model zoo
(huggingface.co/opencv/inpainting_lama, Apache-2.0).  With onnxruntime-gpu
installed it runs on an NVIDIA GPU (CUDA), from a float32 copy of the model
written once next to the original (its weights are block-quantized, which
the CUDA provider cannot run); otherwise it runs on the CPU with OpenCV's
DNN module.  Set COVERCLEANER_DEVICE=cpu to force the CPU.  It works on
512x512 windows; each window is cut at native resolution around a defect
so no detail is lost to resizing.
"""
from __future__ import annotations

import os
import queue
import threading
from typing import Callable, Optional

import cv2
import numpy as np

MODEL_FILE = "inpainting_lama_2025jan.onnx"
MODEL_URL = "https://huggingface.co/opencv/inpainting_lama/resolve/main/" + MODEL_FILE
SIZE = 512

_net = None          # cv2.dnn.Net, or an onnxruntime InferenceSession on the GPU
_gpu = False
_lock = threading.Lock()


def model_path() -> str:
    env = os.environ.get("COVERCLEANER_MODELS")
    root = env or os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "models")
    return os.path.join(root, MODEL_FILE)


def available() -> bool:
    return os.path.isfile(model_path())


def float_model_path() -> str:
    return os.path.splitext(model_path())[0] + ".float.onnx"


_use_gpu = True


def set_use_gpu(flag: bool) -> None:
    """Allow or forbid the GPU (Options > Use GPU); takes effect for models
    loaded afterwards."""
    global _use_gpu, _net, _gpu
    if bool(flag) != _use_gpu:
        _use_gpu = bool(flag)
        _net, _gpu = None, False          # reload on next use with the new choice


def gpu_usable() -> bool:
    """Whether LaMa can run on the GPU here (without loading it)."""
    if not _use_gpu or os.environ.get("COVERCLEANER_DEVICE", "").lower() == "cpu":
        return False
    try:
        import onnxruntime as ort
    except ImportError:
        return False
    return "CUDAExecutionProvider" in ort.get_available_providers()


def gpu_free_mb() -> int:
    """Free memory on the first NVIDIA GPU in MB, or 0 if unknown."""
    import subprocess
    try:
        flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)    # no console flash (pythonw)
        out = subprocess.run(["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=10,
                             creationflags=flags).stdout
        return int(out.split()[0])
    except Exception:
        return 0


def prepare_gpu_model() -> bool:
    """Write the GPU copy of the model if it is missing; True when it exists.

    Called once by a batch before starting workers, so they do not all
    convert it at the same time.  Each process writes its own temporary
    file, and the first to finish wins.
    """
    path = float_model_path()
    if os.path.isfile(path):
        return True
    if not available():
        return False
    tmp = f"{path}.{os.getpid()}.tmp"
    try:
        import sys
        sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
        from tools.lama_float import convert  # needs the 'onnx' package
        convert(model_path(), tmp)
        try:
            os.replace(tmp, path)
        except OSError:
            pass                              # another process got there first
    except Exception:
        return os.path.isfile(path)
    finally:
        if os.path.exists(tmp):
            try:
                os.remove(tmp)
            except OSError:
                pass
    return os.path.isfile(path)


class _GpuThread:
    """One long-lived thread that owns the CUDA session: it creates it and
    runs every inference, and does nothing else.

    Creating the session on a worker thread that had already processed other
    scans crashed inside onnxruntime (access violation on the first run),
    while a session created on a fresh thread was fine. Keeping all CUDA work
    on a thread of its own avoids that, whichever thread asks."""

    def __init__(self):
        self._q: queue.Queue = queue.Queue()
        self._thread = threading.Thread(target=self._loop, name="ml-gpu", daemon=True)
        self._thread.start()

    def _loop(self):
        while True:
            fn, box, done = self._q.get()
            try:
                box["result"] = fn()
            except BaseException as exc:            # handed back to the caller
                box["error"] = exc
            done.set()

    def call(self, fn):
        if threading.current_thread() is self._thread:
            return fn()
        box: dict = {}
        done = threading.Event()
        self._q.put((fn, box, done))
        done.wait()
        if "error" in box:
            raise box["error"]
        return box.get("result")


_gpu_thread: Optional[_GpuThread] = None
_gpu_thread_lock = threading.Lock()


def _on_gpu_thread(fn):
    global _gpu_thread
    with _gpu_thread_lock:
        if _gpu_thread is None:
            _gpu_thread = _GpuThread()
    return _gpu_thread.call(fn)


def _gpu_session():
    """An onnxruntime CUDA session for the float model, or None (created on
    the dedicated GPU thread)."""
    if not gpu_usable() or not prepare_gpu_model():   # model conversion: not on the GPU thread
        return None
    return _on_gpu_thread(_make_gpu_session)


gpu_problem = ""            # why the GPU is not used although CUDA is installed


def _make_gpu_session():
    """The CUDA session, checked with one real inference. onnxruntime quietly
    switches a session to the CPU when a CUDA kernel cannot run (e.g. with a
    cuDNN version it does not work with) - about ten times slower while still
    looking like the GPU. That is switched off here: if the GPU cannot run the
    model, this returns None and the ordinary CPU path is used, honestly."""
    global gpu_problem
    import onnxruntime as ort
    try:
        if hasattr(ort, "preload_dlls"):
            ort.preload_dlls()                  # CUDA / cuDNN from the nvidia-* wheels
        path = float_model_path()
        so = ort.SessionOptions()
        so.log_severity_level = 3
        cuda = {"arena_extend_strategy": "kSameAsRequested"}
        sess = ort.InferenceSession(path, so, providers=[("CUDAExecutionProvider", cuda)])
        if hasattr(sess, "disable_fallback"):
            sess.disable_fallback()
        if "CUDAExecutionProvider" not in sess.get_providers():
            gpu_problem = "onnxruntime could not start CUDA"
            return None
        sess.run(None, {"image": np.zeros((1, 3, SIZE, SIZE), np.float32),
                        "mask": np.zeros((1, 1, SIZE, SIZE), np.float32)})
        if "CUDAExecutionProvider" not in sess.get_providers():
            gpu_problem = "the model fell back to the CPU"
            return None
        gpu_problem = ""
        return sess
    except Exception as exc:
        gpu_problem = f"{type(exc).__name__}: {str(exc).strip().splitlines()[0][:200]}"
        return None


def _load():
    global _net, _gpu
    if _net is None:
        if not available():
            raise FileNotFoundError(
                f"ML model not found: {model_path()}\nDownload {MODEL_URL} into that folder.")
        sess = _gpu_session()
        if sess is not None:
            _net, _gpu = sess, True
        else:
            if gpu_problem:
                import logging
                logging.getLogger("covercleaner").warning(
                    "GPU not used for ML inpainting (CPU instead): %s", gpu_problem)
            _net, _gpu = cv2.dnn.readNetFromONNX(model_path()), False
    return _net


def _infer(patch: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Inpaint one 512x512 float BGR patch (0..1). mask: uint8, >0 = hole."""
    net = _load()
    rgb = np.ascontiguousarray(patch[:, :, ::-1])
    hole = (mask > 0).astype(np.float32)
    # the network expects the hole to be blanked out
    blob = (rgb * (1.0 - hole[:, :, None])).transpose(2, 0, 1)[None].astype(np.float32)
    if _gpu:
        feed = {"image": blob, "mask": np.ascontiguousarray(hole[None, None])}
        out = _on_gpu_thread(lambda: net.run(None, feed))[0][0].transpose(1, 2, 0)
    else:
        net.setInput(blob, "image")
        net.setInput(hole[None, None], "mask")
        out = net.forward()[0].transpose(1, 2, 0)        # RGB, 0..255
    return np.clip(out[:, :, ::-1] / 255.0, 0.0, 1.0).astype(np.float32)


def _window(lo: int, hi: int, limit: int, size: int) -> int:
    """Start of a `size` window covering [lo, hi) as centrally as possible."""
    start = (lo + hi) // 2 - size // 2
    return int(np.clip(start, 0, max(0, limit - size)))


def inpaint(img: np.ndarray, mask: np.ndarray,
            progress: Optional[Callable[[str, float], None]] = None) -> np.ndarray:
    """Fill masked pixels of a float BGR image with LaMa."""
    if mask is None or not mask.any():
        return img
    h, w = img.shape[:2]
    todo = (mask > 0).astype(np.uint8)
    # Holes surrounded by flat colour are filled exactly by plain diffusion;
    # the network is only better where there is texture or structure.
    n, labels, stats, _ = cv2.connectedComponentsWithStats(todo, 8)
    near = cv2.dilate(labels.astype(np.float32), np.ones((13, 13), np.uint8))
    ring = (labels == 0) & (near > 0)
    ids = near[ring].astype(np.int64)
    cnt = np.maximum(np.bincount(ids, minlength=n), 1).astype(np.float64)
    spread = np.zeros(n)
    for c in range(3):
        v = img[:, :, c][ring].astype(np.float64)
        mean = np.bincount(ids, v, minlength=n) / cnt
        var = np.bincount(ids, v * v, minlength=n) / cnt - mean * mean
        spread = np.maximum(spread, np.sqrt(np.maximum(var, 0)))
    simple = spread < 0.012
    simple[0] = False
    out = img
    if simple.any():
        from .defects import inpaint as diffuse
        easy = (simple[labels]).astype(np.uint8) * 255
        out = diffuse(img, easy)
        todo[easy > 0] = 0
    if out is img:
        out = img.copy()
    total = int(todo.sum())
    if total == 0:
        return out
    with _lock:                                          # the net is not re-entrant
        while True:
            n, _, stats, _ = cv2.connectedComponentsWithStats(todo, 8)
            if n <= 1:
                break
            i = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
            x, y, bw, bh = (int(v) for v in stats[i, :4])
            # Context: at least as much surrounding picture as hole.
            need = int(max(bw, bh) * 2.0) + 64
            win = max(SIZE, need)
            win = min(win, max(h, w))
            x0 = _window(x, x + bw, w, win)
            y0 = _window(y, y + bh, h, win)
            x1, y1 = min(w, x0 + win), min(h, y0 + win)
            patch = out[y0:y1, x0:x1]
            pm = todo[y0:y1, x0:x1] * 255
            ph, pw = patch.shape[:2]
            if (ph, pw) != (SIZE, SIZE):
                small = cv2.resize(patch, (SIZE, SIZE), interpolation=cv2.INTER_AREA)
                sm = cv2.resize(pm, (SIZE, SIZE), interpolation=cv2.INTER_NEAREST)
                sm = cv2.dilate(sm, np.ones((3, 3), np.uint8))
                fill = cv2.resize(_infer(small, sm), (pw, ph), interpolation=cv2.INTER_CUBIC)
            else:
                fill = _infer(patch, pm)
            # feather the paste so there is no visible seam
            soft = cv2.GaussianBlur((pm > 0).astype(np.float32), (0, 0), 1.0)
            soft = np.maximum(soft, (pm > 0).astype(np.float32))[:, :, None]
            patch[:] = patch + soft * (fill - patch)
            todo[y0:y1, x0:x1] = 0
            if progress:
                progress("ML inpainting", 1.0 - float(todo.sum()) / max(total, 1))
    return np.clip(out, 0.0, 1.0)

"""Native TensorRT `.engine` detector.

Drop-in replacement for ``autoaim.detector.OnnxDetector``: loads a prebuilt
FP16 serialized TensorRT engine and reuses OnnxDetector's unchanged
preprocessing, postprocessing, validation and warmup code.

Engine resolution order:
  1. env AA_TRT_ENGINE (explicit path)
  2. model_path if it ends with .engine
  3. weights/rm4pt_best_fp16_*.engine (first one that deserializes on this GPU)

A serialized engine is tied to GPU architecture / TensorRT version; rebuild
with tools/build_trt_engine.py if deserialization fails.
"""
from __future__ import annotations

import ctypes
import glob
import os

import numpy as np

from .detector import OnnxDetector


def _candidate_engines(model_path):
    env = (os.environ.get("AA_TRT_ENGINE") or "").strip()
    if env:
        return [env]
    mp = str(model_path or "")
    if mp.lower().endswith(".engine"):
        return [mp]
    here = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    cands = []
    for pat in (os.path.join(here, "weights", "rm4pt_best_fp16_*.engine"),
                os.path.join("weights", "rm4pt_best_fp16_*.engine")):
        for p in sorted(glob.glob(pat)):
            if p not in cands:
                cands.append(p)
    return cands


class _TensorMeta:
    def __init__(self, name, shape, dtype_str):
        self.name = name
        self.shape = list(shape)
        self.type = dtype_str


class _CudaDriver:
    """Minimal CUDA driver API wrapper (no pycuda/cupy dependency)."""

    def __init__(self):
        self.cu = ctypes.CDLL("libcuda.so.1")
        self._bind()
        self._ck(self.cu.cuInit(0))
        self.dev = ctypes.c_int()
        self._ck(self.cu.cuDeviceGet(ctypes.byref(self.dev), 0))
        self.ctx = ctypes.c_void_p()
        self._ck(self.cu.cuDevicePrimaryCtxRetain(ctypes.byref(self.ctx), self.dev))
        self._ck(self.cu.cuCtxSetCurrent(self.ctx))
        self.stream = ctypes.c_void_p()
        self._ck(self.cu.cuStreamCreate(ctypes.byref(self.stream), 0))

    def _bind(self):
        c = self.cu
        c.cuMemAlloc_v2.argtypes = [ctypes.POINTER(ctypes.c_uint64), ctypes.c_size_t]
        c.cuMemAlloc_v2.restype = ctypes.c_int
        c.cuMemcpyHtoDAsync_v2.argtypes = [ctypes.c_uint64, ctypes.c_void_p,
                                           ctypes.c_size_t, ctypes.c_void_p]
        c.cuMemcpyHtoDAsync_v2.restype = ctypes.c_int
        c.cuMemcpyDtoHAsync_v2.argtypes = [ctypes.c_void_p, ctypes.c_uint64,
                                           ctypes.c_size_t, ctypes.c_void_p]
        c.cuMemcpyDtoHAsync_v2.restype = ctypes.c_int
        c.cuStreamCreate.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_uint]
        c.cuStreamCreate.restype = ctypes.c_int
        c.cuStreamSynchronize.argtypes = [ctypes.c_void_p]
        c.cuStreamSynchronize.restype = ctypes.c_int
        c.cuCtxSetCurrent.argtypes = [ctypes.c_void_p]
        c.cuCtxSetCurrent.restype = ctypes.c_int

    def _ck(self, rc, what="cuda"):
        if int(rc) != 0:
            msg = ctypes.c_char_p()
            try:
                self.cu.cuGetErrorString(ctypes.c_int(int(rc)), ctypes.byref(msg))
            except Exception:
                pass
            raise RuntimeError("%s failed rc=%s %s" % (
                what, int(rc), msg.value.decode() if msg.value else ""))

    def alloc(self, nbytes, what="cudaMalloc"):
        p = ctypes.c_uint64(0)
        self._ck(self.cu.cuMemAlloc_v2(ctypes.byref(p), ctypes.c_size_t(int(nbytes))), what)
        return p

    def h2d(self, dst_dev, src_np):
        self._ck(self.cu.cuMemcpyHtoDAsync_v2(
            ctypes.c_uint64(int(dst_dev)), src_np.ctypes.data_as(ctypes.c_void_p),
            ctypes.c_size_t(src_np.nbytes), self.stream), "cuMemcpyHtoDAsync")

    def d2h(self, dst_np, src_dev):
        self._ck(self.cu.cuMemcpyDtoHAsync_v2(
            dst_np.ctypes.data_as(ctypes.c_void_p), ctypes.c_uint64(int(src_dev)),
            ctypes.c_size_t(dst_np.nbytes), self.stream), "cuMemcpyDtoHAsync")

    def sync(self):
        self._ck(self.cu.cuStreamSynchronize(self.stream), "cuStreamSynchronize")


class _EngineSession:
    """Mimics the subset of ort.InferenceSession used by OnnxDetector."""

    def __init__(self, engine_path):
        import tensorrt as trt
        self.engine_path = str(engine_path)
        self._trt = trt
        logger = trt.Logger(trt.Logger.WARNING)
        with open(self.engine_path, "rb") as f:
            blob = f.read()
        self._runtime = trt.Runtime(logger)
        self._engine = self._runtime.deserialize_cuda_engine(blob)
        if self._engine is None:
            raise RuntimeError("TensorRT failed to deserialize engine (wrong GPU arch/TRT version?): %s"
                               % self.engine_path)
        self._ctx = self._engine.create_execution_context()
        self._cu = _CudaDriver()
        self.input_name = None
        self.output_name = None
        metas = {}
        for i in range(self._engine.num_io_tensors):
            name = self._engine.get_tensor_name(i)
            shape = tuple(int(d) for d in self._engine.get_tensor_shape(name))
            dt = self._engine.get_tensor_dtype(name)
            meta = _TensorMeta(name, shape, str(dt))
            metas[name] = meta
            if self._engine.get_tensor_mode(name) == trt.TensorIOMode.INPUT:
                self.input_name = name
            else:
                self.output_name = name
        if self.input_name is None or self.output_name is None:
            raise RuntimeError("engine has no input/output tensor: %s" % self.engine_path)
        self._in_meta = metas[self.input_name]
        self._out_meta = metas[self.output_name]
        self._np_dtype = {trt.DataType.FLOAT: np.float32, trt.DataType.HALF: np.float16,
                          trt.DataType.INT32: np.int32, trt.DataType.INT8: np.int8}
        self.in_dtype = self._np_dtype.get(self._engine.get_tensor_dtype(self.input_name), np.float32)
        self.out_dtype = self._np_dtype.get(self._engine.get_tensor_dtype(self.output_name), np.float32)
        nelem_in = int(np.prod([max(1, d) for d in self._in_meta.shape]))
        nelem_out = int(np.prod([max(1, d) for d in self._out_meta.shape]))
        self.d_in = self._cu.alloc(nelem_in * np.dtype(self.in_dtype).itemsize, "alloc input")
        self.d_out = self._cu.alloc(nelem_out * np.dtype(self.out_dtype).itemsize, "alloc output")
        self._out = np.empty(shape=[max(1, d) for d in self._out_meta.shape], dtype=self.out_dtype)
        self._ctx.set_tensor_address(self.input_name, int(self.d_in.value))
        self._ctx.set_tensor_address(self.output_name, int(self.d_out.value))

    def get_inputs(self):
        return [self._in_meta]

    def get_outputs(self):
        return [self._out_meta]

    def run(self, _output_names, feed_dict):
        blob = next(iter(feed_dict.values()))
        if blob.dtype != self.in_dtype:
            blob = blob.astype(self.in_dtype)
        if not blob.flags.c_contiguous:
            blob = np.ascontiguousarray(blob)
        self._cu.h2d(self.d_in.value, blob)
        ok = self._ctx.execute_async_v3(self._cu.stream.value)
        if not ok:
            raise RuntimeError("TensorRT execute_async_v3 failed")
        self._cu.d2h(self._out, self.d_out.value)
        self._cu.sync()
        return [self._out]


class EngineDetector(OnnxDetector):
    """Same external behavior as OnnxDetector, inference from a .engine file."""

    def __init__(self, model_path, imgsz=640, conf=0.25, iou=0.45, color=None,
                 threads=0, validate=True, device="cpu", trt_cache_dir=None, warmup=None):
        cands = _candidate_engines(model_path)
        if not cands:
            raise RuntimeError(
                "no TensorRT .engine found (set AA_TRT_ENGINE or build weights/rm4pt_best_fp16_*.engine "
                "with tools/build_trt_engine.py)")
        sess = None
        errs = []
        for ep in cands:
            try:
                if not os.path.exists(ep):
                    raise RuntimeError("missing file")
                sess = _EngineSession(ep)
                break
            except Exception as e:  # try next candidate
                errs.append("%s: %s" % (ep, e))
        if sess is None:
            raise RuntimeError("failed to load TensorRT engine: " + " | ".join(errs))
        self.sess = sess
        self.inp = sess.input_name
        self.providers_active = ["TensorrtEngine"]
        self.device_requested = "trt-engine"
        self.device_effective = "trt"
        self.imgsz, self.conf, self.iou = int(imgsz), float(conf), float(iou)
        self.color = color
        self.classes = list(self.CLASSES)
        self.nums = list(self.NUMS)
        self.model_path = sess.engine_path
        self.last_infer_ms = 0.0
        self.threads = int(threads)
        self.warmup_ms = None
        self._blob = np.empty((1, 3, self.imgsz, self.imgsz), np.float32)
        self._inv255 = np.float32(1.0 / 255.0)
        self.version_info = {
            "backend": "tensorrt-engine:fp16",
            "device_requested": "trt-engine",
            "device": "trt",
            "providers": self.providers_active,
            "model": self.model_path,
            "engine": self.model_path,
            "trt_version": getattr(sess._trt, "__version__", "?"),
            "imgsz": self.imgsz,
            "normalize": self.NORMALIZE,
            "letterbox_pad": self.LETTERBOX_PAD,
            "corners": self.CORNER_ASSUMPTION,
            "conf": self.conf,
            "iou": self.iou,
            "threads": self.threads,
            "input": [str(d) for d in sess.get_inputs()[0].shape],
            "output": [str(d) for d in sess.get_outputs()[0].shape],
        }
        if validate:
            self.validate()
        n_warm = (5 if warmup is None else int(warmup))
        if n_warm > 0:
            dummy = np.zeros((1, 3, self.imgsz, self.imgsz), np.float32)
            import time
            t0 = time.perf_counter()
            for _ in range(n_warm):
                self.sess.run(None, {self.inp: dummy})
            self.warmup_ms = (time.perf_counter() - t0) * 1000.0

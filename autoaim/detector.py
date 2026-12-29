from __future__ import annotations
import os
import time
import numpy as np
import cv2
from .types import Frame, Detection
from .real_vision import maybe_wrap_detector


def _letterbox(img, size=640, pad=114):
    h, w = img.shape[:2]
    s = min(size / w, size / h)
    nw, nh = int(round(w * s)), int(round(h * s))
    canvas = np.full((size, size, 3), pad, np.uint8)
    px, py = (size - nw) // 2, (size - nh) // 2
    canvas[py:py + nh, px:px + nw] = cv2.resize(img, (nw, nh))
    return canvas, s, px, py


def _nms(dets, iou_thr):
    if not dets:
        return []
    # cv2.dnn.NMSBoxes 要求 (x, y, w, h)；此前误传 (x, y, x2, y2) 会把框放大到
    # 数倍面积，导致同一帧里相邻的第二块装甲板被错误抑制（真实视频实测 2 板帧只剩 1 板）。
    boxes = np.array([[d.bbox[0], d.bbox[1], d.bbox[2], d.bbox[3]] for d in dets], np.float32)
    scores = np.array([d.conf for d in dets], np.float32)
    idx = cv2.dnn.NMSBoxes(boxes.tolist(), scores.tolist(), 0.0, iou_thr)
    return [dets[int(i)] for i in np.array(idx).reshape(-1)]


class OnnxDetector:
    """rm4pt：output [1,25200,49] = bbox4+obj+8corners+36classes；权重不进包。

    启动校验（教科书 7.7.9）：构造后立即 validate()，输入尺寸/输出形状不符即抛错；
    同时把模型/输入尺寸/归一化/letterbox 填充/四点假设写入 self.version_info。

    device: cpu | cuda | trt（默认 cpu；cuda/trt 在 ORT 不支持该 provider 时自动回退 CPU）。
      - cuda: CUDAExecutionProvider → CPUExecutionProvider
      - trt : TensorrtExecutionProvider(FP16 + engine cache) → CUDA EP → CPU EP
    """
    CLASSES = ["blue", "red", "extinguish", "purple"]
    NUMS = ["sentry", "one", "two", "three", "four", "five", "outpost", "base", "not_armor"]
    NORMALIZE = "1/255"
    LETTERBOX_PAD = 114
    CORNER_ASSUMPTION = "model_corners_p0_tr_p1_tl_p2_bl_p3_br"

    @staticmethod
    def _build_providers(ort, device, trt_cache_dir):
        """按 device 构造 ORT providers 列表；不支持时回退 CPU。"""
        avail = set(ort.get_available_providers())
        dev = (device or "cpu").lower()
        if dev in ("gpu", "cuda"):
            dev = "cuda"
        elif dev in ("tensorrt", "trt"):
            dev = "trt"
        else:
            dev = "cpu"
        if dev in ("cuda", "trt") and "CUDAExecutionProvider" not in avail:
            return [("CPUExecutionProvider", {})], "cpu"
        if dev == "trt" and "TensorrtExecutionProvider" in avail:
            # 引擎缓存必须持久化（构建一次约 3-5 分钟；/tmp 重启即丢）
            cache = (trt_cache_dir or os.environ.get("AA_TRT_CACHE")
                     or os.path.expanduser("~/.cache/autoaim_trt"))
            try:
                os.makedirs(cache, exist_ok=True)
            except Exception:
                pass
            trt_opts = {
                "trt_fp16_enable": True,
                "trt_engine_cache_enable": True,
                "trt_engine_cache_path": cache,
                "trt_max_workspace_size": 1 << 30,
                "trt_min_subgraph_size": 3,
            }
            cuda_opts = {
                "device_id": 0,
                "arena_extend_strategy": "kSameAsRequested",
                "cudnn_conv_algo_search": "HEURISTIC",
                "do_copy_in_default_stream": True,
            }
            return ([("TensorrtExecutionProvider", trt_opts),
                     ("CUDAExecutionProvider", cuda_opts),
                     ("CPUExecutionProvider", {})], "trt")
        if dev in ("cuda", "trt"):
            cuda_opts = {
                "device_id": 0,
                "arena_extend_strategy": "kSameAsRequested",
                "cudnn_conv_algo_search": "HEURISTIC",
                "do_copy_in_default_stream": True,
            }
            return ([("CUDAExecutionProvider", cuda_opts), ("CPUExecutionProvider", {})], "cuda")
        return [("CPUExecutionProvider", {})], "cpu"

    def __init__(self, model_path, imgsz=640, conf=0.25, iou=0.45, color=None,
                 threads=0, validate=True, device="cpu", trt_cache_dir=None, warmup=None):
        import onnxruntime as ort
        so = ort.SessionOptions()
        if int(threads) > 0:
            so.intra_op_num_threads = int(threads)
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        providers, want_dev = self._build_providers(ort, device, trt_cache_dir)
        self.sess = ort.InferenceSession(model_path, sess_options=so, providers=providers)
        self.inp = self.sess.get_inputs()[0].name
        self.providers_active = list(self.sess.get_providers())
        self.device_requested = str(device)
        # 注意顺序：TRT EP 的 provider 列表通常 = [TensorRT, CUDA, CPU]，
        # 必须先判断 TensorRT，否则会被误报成 cuda（实际由 TRT 执行）。
        self.device_effective = ("trt" if "TensorrtExecutionProvider" in self.providers_active
                                 else ("cuda" if "CUDAExecutionProvider" in self.providers_active
                                       else "cpu"))
        self.imgsz, self.conf, self.iou = int(imgsz), float(conf), float(iou)
        self.color = color
        self.classes = list(self.CLASSES)
        self.nums = list(self.NUMS)
        self.model_path = str(model_path)
        self.last_infer_ms = 0.0
        self.threads = int(threads)
        self.warmup_ms = None
        # 预处理缓冲复用：640×640 真机 ROI 免 letterbox（0.2 ms vs blobFromImage 3-4 ms）
        self._blob = np.empty((1, 3, self.imgsz, self.imgsz), np.float32)
        self._inv255 = np.float32(1.0 / 255.0)
        self.version_info = {
            "backend": ("onnxruntime-gpu:" + ",".join(self.providers_active)
                        if self.device_effective != "cpu" else "onnxruntime-cpu"),
            "device_requested": self.device_requested,
            "device": self.device_effective,
            "providers": self.providers_active,
            "model": self.model_path,
            "imgsz": self.imgsz,
            "normalize": self.NORMALIZE,
            "letterbox_pad": self.LETTERBOX_PAD,
            "corners": self.CORNER_ASSUMPTION,
            "conf": self.conf,
            "iou": self.iou,
            "threads": self.threads,
            "input": [str(d) for d in self.sess.get_inputs()[0].shape],
            "output": [str(d) for d in self.sess.get_outputs()[0].shape],
        }
        if validate:
            self.validate()
        # GPU/TRT 首次前向较重（TRT 构建 engine），启动时多跑几次预热，避免第一帧背锅；
        # 5 次也顺便把笔记本 GPU 从 idle 频率（210 MHz）拉到 boost 档，压低首几帧延迟。
        n_warm = (5 if self.device_effective != "cpu" else 0) if warmup is None else int(warmup)
        if n_warm > 0:
            dummy = np.zeros((1, 3, self.imgsz, self.imgsz), np.float32)
            t0 = time.perf_counter()
            for _ in range(n_warm):
                self.sess.run(None, {self.inp: dummy})
            self.warmup_ms = (time.perf_counter() - t0) * 1000.0

    def validate(self):
        """启动硬校验：输入尺寸可喂入 + 输出最后一维必须为 49。失败抛 RuntimeError。"""
        inp_meta = self.sess.get_inputs()[0]
        shape = inp_meta.shape
        if len(shape) == 4:
            for idx, want in ((2, self.imgsz), (3, self.imgsz)):
                v = shape[idx]
                if isinstance(v, int) and v > 0 and v != want:
                    raise RuntimeError(
                        f"detector input mismatch: model expects {shape}, imgsz={self.imgsz}")
            if isinstance(shape[1], int) and shape[1] != 3:
                raise RuntimeError(f"detector input channels {shape[1]} != 3 (BGR)")
        dummy = np.zeros((1, 3, self.imgsz, self.imgsz), np.float32)
        try:
            out = self.sess.run(None, {self.inp: dummy})[0]
        except Exception as e:
            raise RuntimeError(f"detector dummy forward failed: {e}") from e
        if out.ndim == 3:
            ok = (out.shape[2] == 49) or (out.shape[1] == 49)
        elif out.ndim == 2:
            ok = out.shape[1] == 49
        else:
            ok = False
        if not ok:
            raise RuntimeError(
                f"detector output shape mismatch: got {tuple(out.shape)}, expected [1,N,49]")
        return True

    def detect(self, frame: Frame):
        t0 = time.perf_counter()
        img = frame.image
        if (img.ndim == 3 and img.shape[0] == self.imgsz and img.shape[1] == self.imgsz
                and img.shape[2] == 3 and img.dtype == np.uint8):
            # 真机 640×640 ROI 快路径：无缩放/无画布拷贝，RGB 归一化直接写入复用 blob
            b, g, r = cv2.split(img)
            blob = self._blob
            np.multiply(r, self._inv255, out=blob[0, 0], casting="unsafe")
            np.multiply(g, self._inv255, out=blob[0, 1], casting="unsafe")
            np.multiply(b, self._inv255, out=blob[0, 2], casting="unsafe")
            s, px, py = 1.0, 0, 0
        else:
            canvas, s, px, py = _letterbox(img, self.imgsz, self.LETTERBOX_PAD)
            # 2026-12-28 D-1：blobFromImage 实测 1.9-5.3 ms/帧，改为复用 self._blob 的手动归一化，
            # 与 blobFromImage(scale=1/255, swapRB=True) 逐位一致（1280x1024/640x480/640x640 max diff = 0.0）。
            b, g, r = cv2.split(canvas)
            blob = self._blob
            np.multiply(r, self._inv255, out=blob[0, 0], casting="unsafe")
            np.multiply(g, self._inv255, out=blob[0, 1], casting="unsafe")
            np.multiply(b, self._inv255, out=blob[0, 2], casting="unsafe")
        out = self.sess.run(None, {self.inp: blob})[0]
        rows = out[0] if out.ndim == 3 else out
        if rows.shape[1] == 49:
            pass
        elif rows.shape[0] == 49:
            rows = rows.T
        else:
            raise RuntimeError(f"unexpected detector output {out.shape} (expected 49 cols)")
        # 向量化后处理：先按 obj 列掩码筛出极少数候选（原 Python 遍历 25200 行 ~3.8 ms/帧）
        t_now = time.perf_counter()
        obj_col = rows[:, 4]
        cand_idx = np.flatnonzero(obj_col >= self.conf)
        n_cols = rows.shape[1]
        cls_arr = np.full(cand_idx.shape[0], -1, np.int32)
        if n_cols >= 49 and cand_idx.size:
            cls_arr = np.argmax(rows[cand_idx, 13:], axis=1).astype(np.int32)
        if self.color is not None and cand_idx.size:
            keep = (cls_arr >= 0) & ((cls_arr // 9) == int(self.color))
            cand_idx = cand_idx[keep]
            cls_arr = cls_arr[keep]
        dets = []
        inv = 1.0 / s
        for idx, cls in zip(cand_idx, cls_arr):
            r = rows[idx]
            obj = float(r[4])
            cx, cy, w, h = [float(v) * inv for v in r[:4]]
            x, y = cx - w / 2 - px * inv, cy - h / 2 - py * inv
            corners = np.column_stack((r[5:13:2] * inv - px * inv,
                                       r[6:13:2] * inv - py * inv)).astype(np.float32)
            cls_i = int(cls)
            color = self.classes[cls_i // 9] if 0 <= cls_i < 36 else "unknown"
            num = self.nums[cls_i % 9] if 0 <= cls_i < 36 else "unknown"
            dets.append(Detection((x, y, w, h), obj, cls_i, corners, frame.stamp,
                                  t_now, -1, color, num))
        out_dets = _nms(dets, self.iou)
        self.last_infer_ms = (time.perf_counter() - t0) * 1000.0
        return out_dets


class ThresholdDetector:
    """无权重回退：红/蓝块阈值（用于合成/视频调试）。"""
    version_info = {
        "backend": "threshold",
        "normalize": "none",
        "letterbox_pad": 0,
        "corners": "bbox_corners_tl_tr_br_bl",
    }

    def __init__(self, color="red", min_area=80):
        self.color, self.min_area = color, min_area
        self.last_infer_ms = 0.0

    def validate(self):
        return True

    def detect(self, frame: Frame):
        t0 = time.perf_counter()
        img = frame.image
        b, g, r = img[:, :, 0].astype(int), img[:, :, 1].astype(int), img[:, :, 2].astype(int)
        if self.color == "red":
            mask = ((r > 140) & (r > g + 40) & (r > b + 40)).astype(np.uint8) * 255
        else:
            mask = ((b > 140) & (b > g + 40) & (b > r + 40)).astype(np.uint8) * 255
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        n, labels, stats, cents = cv2.connectedComponentsWithStats(mask, 8)
        dets = []
        for i in range(1, n):
            if stats[i, cv2.CC_STAT_AREA] < self.min_area:
                continue
            x, y, w, h = (stats[i, cv2.CC_STAT_LEFT], stats[i, cv2.CC_STAT_TOP],
                          stats[i, cv2.CC_STAT_WIDTH], stats[i, cv2.CC_STAT_HEIGHT])
            corners = np.array([[x, y], [x + w, y], [x + w, y + h], [x, y + h]], np.float32)
            dets.append(Detection((x, y, w, h), 1.0, 0, corners, frame.stamp,
                                  time.perf_counter(), -1, self.color, "unknown"))
        self.last_infer_ms = (time.perf_counter() - t0) * 1000.0
        return dets


def build_detector(cfg):
    backend = cfg.get("backend", "onnx")
    if backend == "onnx":
        det = OnnxDetector(cfg["model_path"], cfg.get("imgsz", 640),
                           cfg.get("conf", 0.25), cfg.get("iou", 0.45), cfg.get("color"),
                           cfg.get("threads", 0), cfg.get("validate", True),
                           device=cfg.get("device", "cpu"),
                           trt_cache_dir=cfg.get("trt_cache_dir"))
    elif backend == "threshold":
        det = ThresholdDetector(cfg.get("color", "red"), cfg.get("min_area", 80))
    else:
        raise ValueError(f"unknown detector backend: {backend}")
    # 真机视觉前端（曝光感知 ROI 去模糊 + 角点精修）：只有 detector.live_deblur.enable=true 才包装
    return maybe_wrap_detector(det, cfg)

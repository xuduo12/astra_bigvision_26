from __future__ import annotations
import threading
import time
import numpy as np
import cv2
from .types import Frame


class CameraBase:
    def open(self): ...
    def read(self) -> Frame | None: ...
    def close(self): ...


class VideoCamera(CameraBase):
    def __init__(self, source, loop=True):
        self.source, self.loop = source, loop
        self.cap = None

    def open(self):
        self.cap = cv2.VideoCapture(self.source)
        if not self.cap.isOpened():
            raise RuntimeError(f"cannot open video: {self.source}")
        return self

    def read(self):
        ok, img = self.cap.read()
        if not ok:
            if not self.loop:
                return None
            self.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            ok, img = self.cap.read()
            if not ok:
                return None
        now = time.time()
        return Frame(img, now, now, now)

    def close(self):
        if self.cap:
            self.cap.release()


class OpenCVCamera(CameraBase):
    def __init__(self, index=0, width=1280, height=1024):
        self.index, self.width, self.height = index, width, height
        self.cap = None

    def open(self):
        self.cap = cv2.VideoCapture(self.index)
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
        if not self.cap.isOpened():
            raise RuntimeError(f"cannot open camera index {self.index}")
        return self

    def read(self):
        ok, img = self.cap.read()
        if not ok:
            return None
        now = time.time()
        return Frame(img, now, now, now)

    def close(self):
        if self.cap:
            self.cap.release()


class DahengCamera(CameraBase):
    """大恒 MER-139-210U3C（USB3，彩色 Bayer，原生 1280×1024）经 gxipy 取流。

    彩色相机注意：data_stream 取出的 raw 是单通道 Bayer 马赛克，直接当灰度用会得到
    棋盘格图案；必须先 raw.convert("RGB")，再转成内部约定的 BGR（与实机验证过的
    gxipy 采集脚本 capture_once.py 同一顺序）。ROI 由 OffsetX/OffsetY + Width/Height 设定。
    """
    def __init__(self, cfg):
        self.cfg = cfg
        self.cam = None
        self.dm = None          # 必须持有 DeviceManager：临时对象被 GC 会 CloseLib，stream_on 报 NotInitApi
        self.dev = None
        self._color = None

    def _is_color(self):
        if self._color is None:
            try:
                self._color = bool(self.cam.PixelColorFilter.is_implemented())
            except Exception:
                self._color = False
        return self._color

    def open(self):
        try:
            import gxipy as gx
        except ImportError as e:
            raise RuntimeError("gxipy not installed; install Galaxy SDK python binding or use driver=opencv/video") from e
        self.gx = gx
        self.dm = gx.DeviceManager()
        self.dm.update_all_device_list(timeout=1000)
        self.cam = self.dm.open_device_by_index(1)
        if self.cam is None:
            raise RuntimeError("no Daheng device found")
        fc = self.cam.get_remote_device_feature_control()
        for k, v in (("Width", self.cfg.get("width", 640)), ("Height", self.cfg.get("height", 640)),
                     ("OffsetX", self.cfg.get("offset_x", 0)), ("OffsetY", self.cfg.get("offset_y", 0))):
            try:
                fc.get_int_feature(k).set(v)
            except Exception:
                pass

        def _set(name, value):  # 高层特征：与 capture_once.py 一致（实机验证过）
            try:
                feat = getattr(self.cam, name)
                if feat.is_implemented():
                    feat.set(value)
            except Exception:
                pass

        # 先关自动曝光/自动增益，再写死曝光与增益；否则 ExposureTime 会被自动曝光覆盖
        _set("ExposureAuto", gx.GxAutoEntry.OFF)
        _set("GainAuto", gx.GxAutoEntry.OFF)
        _set("ExposureTime", float(self.cfg.get("exposure_us", 5000)))
        _set("Gain", float(self.cfg.get("gain", 8)))
        if self.cfg.get("awb_auto", False):
            _set("BalanceWhiteAuto", gx.GxAutoEntry.CONTINUOUS)
        # 采集帧率：曝光 80ms 时物理上限 12.5fps；要更高必须同时降曝光（补光）
        # 2026-12-22 修复：AcquisitionFrameRateMode=Off 时写 AcquisitionFrameRate 无效
        # （请求 60 实测仍 65.5fps）；先置 On 并保留 On 再写帧率（实测 60 → 60.4fps 稳）。
        fps = float(self.cfg.get("fps", 0) or 0)
        if fps > 0:
            mode_ok = False
            try:
                fc.get_enum_feature("AcquisitionFrameRateMode").set("On")
                mode_ok = True
            except Exception:
                pass
            if not mode_ok:
                try:
                    self.cam.AcquisitionFrameRateMode.set("On")
                except Exception:
                    pass
            try:
                fc.get_float_feature("AcquisitionFrameRate").set(fps)
            except Exception:
                try:
                    self.cam.AcquisitionFrameRate.set(fps)
                except Exception:
                    pass
        self.cam.stream_on()
        return self

    def read(self):
        raw = self.cam.data_stream[0].get_image(timeout=1000)
        if raw is None:
            return None
        t_grab = time.time()                  # 曝光+读出+USB 传输完成，帧到达主机缓冲
        img = None
        if self._is_color():
            # 2026-12-26 提速：直接用 OpenCV SIMD 一次完成 Bayer→BGR，替代 gxipy convert('RGB')
            # + cv2.cvtColor(RGB2BGR) 双重转换（实测旧路径在主循环占 3–5ms/帧，拖低帧率到 ~75Hz）。
            # 按相机实际 PixelFormat 动态映射 Bayer 排列，读不到/异常自动回退原 gxipy 路径保颜色。
            try:
                b_arr = raw.get_numpy_array()
                if b_arr is not None and b_arr.ndim == 2:
                    fmt_s = str(self.cam.PixelFormat.get()).upper() if hasattr(self.cam, 'PixelFormat') else ''
                    # 经实测校准（OpenCV 后缀参考点与 GenICam 相差半格）：GenICam RG 对应 OpenCV BayerBG2BGR
                    _map = {'BAYER_RG': cv2.COLOR_BayerBG2BGR, 'BAYER_BG': cv2.COLOR_BayerRG2BGR,
                            'BAYER_GB': cv2.COLOR_BayerGR2BGR, 'BAYER_GR': cv2.COLOR_BayerGB2BGR,
                            'BAYERRG': cv2.COLOR_BayerBG2BGR, 'BAYERBG': cv2.COLOR_BayerRG2BGR}
                    code = None
                    for k, v in _map.items():
                        if k in fmt_s:
                            code = v
                            break
                    if code is not None:
                        img = cv2.cvtColor(b_arr, code)
            except Exception:
                img = None
            if img is None:
                rgb = raw.convert("RGB")          # 回退：gxipy Bayer → RGB 再转 BGR
                if rgb is not None:
                    arr = rgb.get_numpy_array()
                    if arr is not None and arr.ndim == 3:
                        img = cv2.cvtColor(arr, cv2.COLOR_RGB2BGR)
        if img is None:                       # 黑白相机或 convert 失败：按原始数组走
            arr = raw.get_numpy_array()
            if arr is None:
                return None
            img = cv2.cvtColor(arr, cv2.COLOR_GRAY2BGR) if arr.ndim == 2 else arr
        now = time.time()
        # 曝光窗口 [t_grab−exp, t_grab]，全局快门下运动目标像质心 ≈ 曝光中点；
        # t_capture 用于 PnP 云台角对齐（state_at(t_capture)）与前馈 lead 计时。
        try:
            exp_s = max(0.0, float(self.cfg.get("exposure_us", 0) or 0) * 1e-6)
        except (TypeError, ValueError):
            exp_s = 0.0
        return Frame(img, now, now, now, t_capture=t_grab - 0.5 * exp_s, exposure_s=exp_s)

    def close(self):
        if self.cam:
            try:
                self.cam.stream_off()
                self.cam.close_device()
            except Exception:
                pass
            self.cam = None
        self.dm = None


class SyntheticCamera(CameraBase):
    """合成装甲板：按世界目标/云台角/距离画在图上（dry/CI 用）。"""
    def __init__(self, intr, width=1280, height=1024):
        self.intr, self.width, self.height = intr, width, height
        self.world_yaw = 0.0
        self.world_pitch = 0.0
        self.distance = 4.0
        self.gimbal_yaw = 0.0
        self.gimbal_pitch = 0.0
        self.counter = 0

    def set_world(self, world_yaw, distance):
        self.world_yaw, self.distance = world_yaw, distance

    def set_gimbal(self, yaw, pitch):
        self.gimbal_yaw, self.gimbal_pitch = yaw, pitch

    def open(self):
        return self

    def read(self):
        import math
        time.sleep(0.008)                    # 模拟 ~120 Hz 取流，避免空转占满 CPU
        img = np.full((self.height, self.width, 3), 28, np.uint8)
        # 与 PnP 同一相机模型（含畸变）：把目标中心按 3D 方向投影到像素
        dyaw = math.radians(self.world_yaw - self.gimbal_yaw)
        dp = math.radians(self.gimbal_pitch - self.world_pitch)
        d = max(0.5, self.distance)
        pc = np.array([[d * math.sin(dyaw) * math.cos(dp), d * math.sin(dp),
                        d * math.cos(dyaw) * math.cos(dp)]], np.float64)
        K = np.array([[self.intr["fx"], 0, self.intr["cx"]],
                      [0, self.intr["fy"], self.intr["cy"]], [0, 0, 1]], np.float64)
        D = np.array([self.intr.get("k1", 0), self.intr.get("k2", 0),
                      self.intr.get("p1", 0), self.intr.get("p2", 0), 0], np.float64)
        uv, _ = cv2.projectPoints(pc, np.zeros(3), np.zeros(3), K, D)
        u, v = float(uv[0, 0, 0]), float(uv[0, 0, 1])
        w = self.intr["fx"] * 0.133797 / d
        h = self.intr["fx"] * 0.052081 / d
        x0, y0 = int(round(u - w / 2)), int(round(v - h / 2))
        cv2.rectangle(img, (x0, y0), (int(round(u + w / 2)), int(round(v + h / 2))),
                      (40, 40, 220), -1)
        self.counter += 1
        now = time.time()
        return Frame(img, now, now, now)

    def close(self):
        pass


class CameraThread:
    def __init__(self, cam, warmup=0.2):
        self.cam, self.warmup = cam, warmup
        self._frame = None
        self._stamp = 0.0
        self._stop = threading.Event()
        self._th = None
        self.dropped = 0
        self._consumed = True

    def start(self):
        self.cam.open()
        self._th = threading.Thread(target=self._loop, daemon=True)
        self._th.start()
        return self

    def _loop(self):
        while not self._stop.is_set():
            f = self.cam.read()
            if f is None:
                time.sleep(0.005)
                continue
            if self._frame is not None and not self._consumed:
                self.dropped += 1
            self._frame = f
            self._stamp = f.stamp
            self._consumed = False

    def latest(self):
        f = self._frame
        self._consumed = True
        return f

    def stop(self):
        self._stop.set()
        if self._th:
            self._th.join(timeout=2)
        self.cam.close()

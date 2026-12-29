"""真机视觉前端：把“写实装甲板/去模糊”研究期的两项成果安全接入真实检测链路。

包装在现有检测器（ONNX / Threshold）外层，**不改 PnP、跟踪、安全门与开火逻辑**：

1. **曝光感知 ROI 去模糊**：用最近两帧检测到的四边形中心估图像内运动速度
   ``v (px/s)``，由 ``blur_len = |v| · exposure_s`` 与方向 ``atan2(vy, vx)``
   生成 PSF（``uniform`` 盒式 / ``coded`` 编码曝光），只对以预测目标为中心的
   ROI 裁剪做 RL / Wiener 反卷积，再送底层检测器；ROI 外不处理以控时延。
2. **亮度域直线拟合角点精修**（可选）：对每个检测框的 4 角点调用
   ``deblur.refine_quad_lines``（50% 上升沿 + TLS 直线拟合求交，模糊不变），
   带位移/面积/凸性守卫，失败保留原检测角点。
3. **安全默认与可回退**：配置 ``detector.live_deblur.enable`` 默认 false；
   关闭时 ``maybe_wrap_detector`` 直接返回原检测器（零开销、行为等价）。
   运行期任何异常（PSF/反卷积/底层检测）一律回退到未处理帧的底层检测，
   并把门控原因/耗时/错误计数写入 ``last_meta`` 与 ``stats`` 供日志核对。

依赖：``autoaim/deblur.py``（PSF、RL/Wiener、直线角点精修）与 OpenCV；不需要
任何相机/串口硬件。编码曝光仅生成对应 PSF，真实频闪快门硬件迁移前不要启用。
"""
from __future__ import annotations

import math
import time
from dataclasses import dataclass, replace
from typing import Any, Optional

import numpy as np

from .types import Detection, Frame
from . import deblur as _DB


def _as_bool(v: Any, default: bool = False) -> bool:
    if isinstance(v, str):
        return v.strip().lower() in ("1", "true", "yes", "on")
    if v is None:
        return default
    return bool(v)


def _as_float(v: Any, default: float) -> float:
    try:
        f = float(v)
    except (TypeError, ValueError):
        return float(default)
    return f if math.isfinite(f) else float(default)


def _as_int(v: Any, default: int) -> int:
    try:
        return int(float(v))
    except (TypeError, ValueError):
        return int(default)


@dataclass
class LiveVisionConfig:
    """真机视觉前端参数（对应 YAML ``detector.live_deblur``）。"""

    enable: bool = False
    deblur: bool = True                # false = 只做角点精修（分级放量 A 档）
    mode: str = "rl"                  # rl | wiener
    nsr: float = 0.02                 # Wiener 正则（噪声/信号功率比）
    rl_iters: int = 6                 # RL 迭代次数（ROI 上 6 次控时延）
    exposure: str = "uniform"         # uniform | coded（coded 需真实频闪快门验证）
    code: str = "c21"                 # 编码码型（deblur.CODED_PATTERNS 键或 0/1 串）
    min_blur_px: float = 1.2          # 低于此残余模糊不值得复原（门控）
    max_blur_px: float = 12.0         # 高于此认为先验失真/换目标，不做（回退原检测）
    max_age_s: float = 0.20           # 速度先验两帧间隔上限
    max_speed_px_s: float = 6000.0    # 速度上限（离群/换目标判定）
    roi_margin: float = 0.65          # ROI 边距 = margin * max(w, h)
    roi_pad_px: float = 20.0          # ROI 额外像素边距
    min_roi_px: int = 40              # ROI 任一边小于此值则放弃
    refine_corners: bool = True       # 启用角点直线拟合精修
    refine_after_deblur: bool = False # 反卷积后不再做 50% 上升沿精修（RL 振铃会偏置交点）
    refine_min_edge_px: float = 24.0  # 边太短的检测跳过精修
    refine_half_width: float = 6.0    # 剖面半宽下限（随边长自适应放大）
    refine_max_shift_px: float = 6.0  # 单角点最大允许位移（守卫）
    refine_max_area_ratio: float = 1.25  # 精修后面积比上限（守卫）
    default_exposure_s: float = 0.0   # 帧未携带曝光时的兜底（0=未知则跳过）

    @classmethod
    def from_dict(cls, d: Optional[dict]) -> "LiveVisionConfig":
        c = cls()
        if not isinstance(d, dict):
            return c
        c.enable = _as_bool(d.get("enable", c.enable), c.enable)
        c.deblur = _as_bool(d.get("deblur", c.deblur), c.deblur)
        m = str(d.get("mode", c.mode) or c.mode).strip().lower()
        c.mode = m if m in ("rl", "wiener") else "rl"
        c.nsr = max(0.0, _as_float(d.get("nsr", c.nsr), c.nsr))
        c.rl_iters = max(1, _as_int(d.get("rl_iters", c.rl_iters), c.rl_iters))
        e = str(d.get("exposure", c.exposure) or c.exposure).strip().lower()
        c.exposure = e if e in ("uniform", "coded") else "uniform"
        c.code = str(d.get("code", c.code) or c.code)
        c.min_blur_px = max(0.0, _as_float(d.get("min_blur_px", c.min_blur_px), c.min_blur_px))
        c.max_blur_px = max(c.min_blur_px, _as_float(d.get("max_blur_px", c.max_blur_px), c.max_blur_px))
        c.max_age_s = max(1e-3, _as_float(d.get("max_age_s", c.max_age_s), c.max_age_s))
        c.max_speed_px_s = max(1.0, _as_float(d.get("max_speed_px_s", c.max_speed_px_s), c.max_speed_px_s))
        c.roi_margin = max(0.0, _as_float(d.get("roi_margin", c.roi_margin), c.roi_margin))
        c.roi_pad_px = max(0.0, _as_float(d.get("roi_pad_px", c.roi_pad_px), c.roi_pad_px))
        c.min_roi_px = max(8, _as_int(d.get("min_roi_px", c.min_roi_px), c.min_roi_px))
        c.refine_corners = _as_bool(d.get("refine_corners", c.refine_corners), c.refine_corners)
        c.refine_after_deblur = _as_bool(d.get("refine_after_deblur", c.refine_after_deblur),
                                         c.refine_after_deblur)
        c.refine_min_edge_px = max(4.0, _as_float(d.get("refine_min_edge_px", c.refine_min_edge_px),
                                                  c.refine_min_edge_px))
        c.refine_half_width = max(1.5, _as_float(d.get("refine_half_width", c.refine_half_width),
                                                 c.refine_half_width))
        c.refine_max_shift_px = max(0.5, _as_float(d.get("refine_max_shift_px", c.refine_max_shift_px),
                                                   c.refine_max_shift_px))
        c.refine_max_area_ratio = max(1.02, _as_float(d.get("refine_max_area_ratio", c.refine_max_area_ratio),
                                                      c.refine_max_area_ratio))
        c.default_exposure_s = max(0.0, _as_float(d.get("default_exposure_s", c.default_exposure_s),
                                                  c.default_exposure_s))
        return c


def _quad_area(q: np.ndarray) -> float:
    x, y = q[:, 0], q[:, 1]
    return 0.5 * abs(float(np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y)))


def refine_corners_line_fit(img: np.ndarray, corners: np.ndarray,
                            cfg: Optional[LiveVisionConfig] = None):
    """用 ``deblur.refine_quad_lines``（50% 交点 + TLS）精修 4 角点。

    Parameters
    ----------
    img : 检测所用图像（BGR/gray，角点坐标在该图坐标系下）
    corners : (4,2) 检测角点（顺序与底层模型一致，保序返回）

    Returns
    -------
    (new_corners | None, reason) : 守卫失败/无变化返回 ``(None, reason)``；
        ``reason`` ∈ ok / no_cv2 / small / invalid / no_change / shift_guard /
        area_guard / convex_guard。
    """
    cfg = cfg or LiveVisionConfig()
    if _DB.cv2 is None:                    # pragma: no cover - 无 OpenCV 环境
        return None, "no_cv2"
    q = np.asarray(corners, np.float64).reshape(4, 2)
    if not np.all(np.isfinite(q)):
        return None, "invalid"
    e = np.roll(q, -1, axis=0) - q
    lens = np.hypot(e[:, 0], e[:, 1])
    if float(lens.min()) < max(2.0, float(cfg.refine_min_edge_px)):
        return None, "small"
    hw = max(float(cfg.refine_half_width), min(10.0, 0.10 * float(lens.min())))
    q2 = np.asarray(_DB.refine_quad_lines(img, q, half_width=hw), np.float64).reshape(4, 2)
    if not np.all(np.isfinite(q2)):
        return None, "invalid"
    shift = float(np.max(np.linalg.norm(q2 - q, axis=1)))
    if shift < 0.02:
        return None, "no_change"
    if shift > float(cfg.refine_max_shift_px):
        return None, "shift_guard"
    a0, a1 = _quad_area(q), _quad_area(q2)
    if a0 < 1e-6:
        return None, "invalid"
    ratio = a1 / a0
    if not (1.0 / float(cfg.refine_max_area_ratio) <= ratio <= float(cfg.refine_max_area_ratio)):
        return None, "area_guard"
    e2 = np.roll(q2, -1, axis=0) - q2
    cr = e2[:, 0] * np.roll(e2, -1, axis=0)[:, 1] - e2[:, 1] * np.roll(e2, -1, axis=0)[:, 0]
    if not (bool(np.all(cr > 0)) or bool(np.all(cr < 0))):
        return None, "convex_guard"
    return q2, "ok"


class DeblurDetector:
    """检测器包装层：曝光感知 ROI 去模糊 + 角点精修（默认由 YAML 开关控制）。"""

    def __init__(self, base: Any, cfg: Optional[LiveVisionConfig] = None):
        self.base = base
        self.cfg = cfg or LiveVisionConfig()
        vi = dict(getattr(base, "version_info", {}) or {})
        vi["live_deblur"] = {
            "enable": bool(self.cfg.enable),
            "deblur": bool(self.cfg.deblur),
            "mode": self.cfg.mode,
            "exposure": self.cfg.exposure,
            "code": self.cfg.code if self.cfg.exposure == "coded" else None,
            "refine_corners": bool(self.cfg.refine_corners),
            "refine_after_deblur": bool(self.cfg.refine_after_deblur),
            "min_blur_px": float(self.cfg.min_blur_px),
            "max_blur_px": float(self.cfg.max_blur_px),
        }
        self.version_info = vi
        self._snaps: list[tuple[float, list[dict]]] = []
        self._last_exposure_s = 0.0
        self._last_exposure_wall = 0.0
        self._sum_deblur_ms = 0.0
        self._sum_total_ms = 0.0
        self.stats: dict[str, Any] = {
            "frames": 0, "applied": 0, "errors": 0, "refined": 0,
            "refine_rejected": 0, "skipped": {},
        }
        self.last_meta: dict[str, Any] = {"applied": False, "reason": "init", "blur_px": 0.0,
                                          "angle_deg": 0.0, "roi": None, "deblur_ms": 0.0,
                                          "detect_ms": 0.0, "total_ms": 0.0,
                                          "refined": 0, "refine_rejected": 0}

    def __getattr__(self, name: str):
        base = self.__dict__.get("base")
        if base is None:
            raise AttributeError(name)
        return getattr(base, name)

    @property
    def last_infer_ms(self) -> float:
        return float(getattr(self.base, "last_infer_ms", 0.0) or 0.0)

    # ---- 内部状态 -----------------------------------------------------------
    def _count_skip(self, why: str) -> None:
        sk = self.stats["skipped"]
        sk[why] = int(sk.get(why, 0)) + 1

    def _update_snaps(self, dets: list, frame: Frame, t_img: float) -> None:
        if not dets:
            return
        ox, oy = self._frame_origin(frame)
        items = []
        for d in dets:
            try:
                x, y, w, h = [float(v) for v in d.bbox]
            except Exception:
                continue
            if not all(math.isfinite(v) for v in (x, y, w, h)) or w <= 1 or h <= 1:
                continue
            c = getattr(d, "corners", None)
            if c is not None and len(c) == 4:
                cf = np.asarray(c, np.float64).reshape(4, 2) + np.array([ox, oy], float)
                cx, cy = (float(cf[:, 0].mean()), float(cf[:, 1].mean()))
            else:
                cx, cy = x + ox + w / 2.0, y + oy + h / 2.0
            items.append({"c": (cx, cy), "bbox": (x + ox, y + oy, w, h),
                          "conf": float(getattr(d, "conf", 0.0) or 0.0)})
        if not items:
            return
        items.sort(key=lambda it: -it["conf"])
        items = items[:4]
        if self._snaps and abs(self._snaps[-1][0] - t_img) < 1e-9:
            self._snaps[-1] = (t_img, items)
        else:
            self._snaps.append((t_img, items))
            if len(self._snaps) > 4:
                self._snaps = self._snaps[-4:]

    @staticmethod
    def _frame_origin(frame: Frame) -> tuple[float, float]:
        o = getattr(frame, "origin", (0.0, 0.0)) or (0.0, 0.0)
        try:
            return float(o[0]), float(o[1])
        except Exception:
            return 0.0, 0.0

    def _motion_prior(self, t_img: float):
        """返回 (prior|None, reason)。

        先验 = 最近最多 4 帧中最高置信目标的匹配轨迹做线性回归得到的像素速度
        （多点回归抑制单帧角点噪声对 ``blur_len = |v|·exposure`` 的放大）。
        """
        if len(self._snaps) < 2:
            return None, "no_prior"
        snaps = self._snaps[-4:]
        t2, items2 = snaps[-1]
        dt_last = float(t2 - snaps[-2][0])
        if not (1e-3 <= dt_last <= float(self.cfg.max_age_s)):
            return None, "stale_prior"
        age = float(t_img - t2)
        if age < -0.05 or age > float(self.cfg.max_age_s):
            return None, "stale_prior"
        max_speed = float(self.cfg.max_speed_px_s)
        best = None
        for it2 in items2:
            c2 = np.asarray(it2["c"], float)
            track = [(float(t2), c2)]
            ok = True
            prev_c = c2
            for t_i, items_i in reversed(snaps[:-1]):
                c_i = min((np.asarray(it["c"], float) for it in items_i),
                          key=lambda p: float(np.hypot(*(p - prev_c))))
                if float(np.hypot(*(prev_c - c_i))) > max_speed * max(1e-3, float(t2 - t_i)):
                    ok = False
                    break
                track.append((float(t_i), c_i))
                prev_c = c_i
            if not ok or len(track) < 2:
                continue
            track.reverse()
            ts = np.array([p[0] for p in track], float)
            cs = np.array([p[1] for p in track], float)
            tm, cm = float(ts.mean()), cs.mean(axis=0)
            den = float(((ts - tm) ** 2).sum())
            if den <= 1e-12:
                continue
            v = ((ts - tm)[:, None] * (cs - cm)).sum(axis=0) / den
            speed = float(np.hypot(v[0], v[1]))
            if not math.isfinite(speed) or speed > max_speed:
                continue
            score = (float(it2.get("conf", 0.0)), len(track), -float(age))
            if best is None or score > best[0]:
                best = (score, v, it2, t2)
        if best is None:
            return None, "prior_outlier"
        _, v, it2, t_last = best
        dtp = float(np.clip(t_img - t_last, 0.0, float(self.cfg.max_age_s)))
        bx, by, bw, bh = it2["bbox"]
        cx = float(it2["c"][0] + v[0] * dtp)
        cy = float(it2["c"][1] + v[1] * dtp)
        return {
            "v": (float(v[0]), float(v[1])),
            "speed": float(np.hypot(v[0], v[1])),
            "pred_bbox": (cx - bw / 2.0, cy - bh / 2.0, float(bw), float(bh)),
        }, "ok"

    def _plan(self, frame: Frame, t_img: float, exp_s: float):
        if _DB.cv2 is None:
            return None, "no_cv2"
        if exp_s <= 0.0:
            return None, "no_exposure"
        prior, why = self._motion_prior(t_img)
        if prior is None:
            return None, why
        blur_len = prior["speed"] * exp_s
        if blur_len < float(self.cfg.min_blur_px):
            return None, "too_sharp"
        if blur_len > float(self.cfg.max_blur_px):
            return None, "too_blur"
        img = frame.image
        H, W = img.shape[:2]
        ox, oy = self._frame_origin(frame)
        bx, by, bw, bh = prior["pred_bbox"]
        m = float(self.cfg.roi_margin) * max(bw, bh) + float(self.cfg.roi_pad_px)
        fx0, fy0, fx1, fy1 = bx - m, by - m, bx + bw + m, by + bh + m
        pcx, pcy = bx + bw / 2.0, by + bh / 2.0
        if not (ox <= pcx < ox + W and oy <= pcy < oy + H):
            return None, "prior_out_of_frame"
        lx0 = int(max(0, math.floor(fx0 - ox)))
        ly0 = int(max(0, math.floor(fy0 - oy)))
        lx1 = int(min(W, math.ceil(fx1 - ox)))
        ly1 = int(min(H, math.ceil(fy1 - oy)))
        if (lx1 - lx0) < int(self.cfg.min_roi_px) or (ly1 - ly0) < int(self.cfg.min_roi_px):
            return None, "roi_small"
        ang = math.degrees(math.atan2(prior["v"][1], prior["v"][0]))
        return {"roi": (lx0, ly0, lx1, ly1), "blur_px": float(blur_len),
                "angle_deg": float(ang)}, "ok"

    def _psf(self, length_px: float, angle_deg: float):
        if self.cfg.exposure == "coded":
            return _DB.coded_motion_psf(length_px, angle_deg, self.cfg.code)
        return _DB.motion_psf(length_px, angle_deg)

    def _deconvolve(self, crop: np.ndarray, psf: np.ndarray) -> np.ndarray:
        if self.cfg.mode == "wiener":
            out = _DB.wiener_deconv(crop, psf, nsr=float(self.cfg.nsr))
        else:
            out = _DB.richardson_lucy(crop, psf, iters=int(self.cfg.rl_iters))
        return np.clip(np.asarray(out, np.float64), 0.0, 255.0).astype(np.uint8)

    @staticmethod
    def _shift_det(d: Detection, dx: float, dy: float) -> Detection:
        x, y, w, h = d.bbox
        corners = getattr(d, "corners", None)
        new_c = None
        if corners is not None and len(corners) == 4:
            new_c = (np.asarray(corners, np.float64).reshape(4, 2)
                     + np.array([dx, dy], float)).astype(np.float32)
        try:
            return replace(d, bbox=(x + dx, y + dy, w, h), corners=new_c)
        except Exception:
            return Detection((x + dx, y + dy, w, h), d.conf, d.cls, new_c,
                             getattr(d, "stamp", 0.0), getattr(d, "t_proc", 0.0),
                             getattr(d, "target_id", -1), getattr(d, "color", "unknown"),
                             getattr(d, "num", "unknown"))

    # ---- 主入口 -------------------------------------------------------------
    def detect(self, frame: Frame) -> list:
        t0 = time.perf_counter()
        img = frame.image
        if img is None or getattr(img, "ndim", 0) < 2 or img.size == 0:
            return self.base.detect(frame)
        H, W = img.shape[:2]
        ox, oy = self._frame_origin(frame)
        t_img = float(getattr(frame, "t_capture", 0.0) or getattr(frame, "stamp", 0.0) or 0.0)
        wall = time.time()
        fexp = float(getattr(frame, "exposure_s", 0.0) or 0.0)
        if fexp > 0.0:
            self._last_exposure_s = fexp
            self._last_exposure_wall = wall
        exp_s = fexp
        if exp_s <= 0.0 and (wall - self._last_exposure_wall) <= 1.0:
            exp_s = self._last_exposure_s
        if exp_s <= 0.0:
            exp_s = float(self.cfg.default_exposure_s)

        meta: dict[str, Any] = {
            "applied": False, "reason": "disabled", "exposure_s": round(exp_s, 6),
            "blur_px": 0.0, "angle_deg": 0.0, "roi": None,
            "deblur_ms": 0.0, "detect_ms": 0.0, "total_ms": 0.0,
            "refined": 0, "refine_rejected": 0,
        }
        dets = None
        used_img = img
        det_dx = det_dy = 0.0

        if not self.cfg.enable:
            meta["reason"] = "disabled"
            self._count_skip("disabled")
        elif not self.cfg.deblur:
            meta["reason"] = "deblur_off"
            self._count_skip("deblur_off")
        else:
            plan, why = self._plan(frame, t_img, exp_s)
            if plan is None:
                meta["reason"] = why
                self._count_skip(why)
            else:
                lx0, ly0, lx1, ly1 = plan["roi"]
                crop = img[ly0:ly1, lx0:lx1]
                try:
                    psf = self._psf(plan["blur_px"], plan["angle_deg"])
                    td = time.perf_counter()
                    proc = self._deconvolve(crop, psf)
                    dms = (time.perf_counter() - td) * 1000.0
                    sub = Frame(proc, frame.stamp, frame.t_exp, frame.t_recv,
                                frame.t_capture, frame.exposure_s, (ox + lx0, oy + ly0))
                    sub_dets = self.base.detect(sub) or []
                    dets = [self._shift_det(d, float(lx0), float(ly0)) for d in sub_dets]
                    used_img = proc
                    det_dx, det_dy = float(lx0), float(ly0)
                    meta.update(applied=True, reason="applied",
                                blur_px=round(plan["blur_px"], 3),
                                angle_deg=round(plan["angle_deg"], 2),
                                roi=[lx0, ly0, lx1, ly1],
                                deblur_ms=round(dms, 2))
                    self.stats["applied"] += 1
                except Exception as e:                  # 任何异常 → 回退未处理帧检测
                    self.stats["errors"] += 1
                    meta["reason"] = "error"
                    meta["error"] = f"{type(e).__name__}: {e}"[:160]
                    dets = None
                    used_img = img
                    det_dx = det_dy = 0.0

        if dets is None or (bool(meta.get("applied")) and not dets):
            # 2026-12-26：deblur 小 crop 因先验框偏移/反卷积振铃检出为空时，回退对原图做一次完整检测，
            # 避免把“空 crop 的 0 框”直接当最终结果返回、逼迫外层再跑一次全图双推理（保持 applied 计数语义不变）。
            was_applied_empty = bool(meta.get("applied")) and dets is not None and not dets
            td = time.perf_counter()
            orig_dets = list(self.base.detect(frame) or [])
            meta["detect_ms"] = round((time.perf_counter() - td) * 1000.0, 2)
            if dets is None or orig_dets:
                dets = orig_dets
            if was_applied_empty:
                used_img = img
                det_dx = det_dy = 0.0
                meta["empty_crop_fallback"] = True

        # 角点精修（保序；守卫失败保留原角点）
        do_refine = (self.cfg.refine_corners
                     and (not bool(meta.get("applied")) or self.cfg.refine_after_deblur))
        if self.cfg.enable and do_refine and dets:
            out = []
            refined = rejected = 0
            for d in dets:
                c = getattr(d, "corners", None)
                if c is None or len(c) != 4:
                    out.append(d)
                    continue
                q_local = (np.asarray(c, np.float64).reshape(4, 2)
                           - np.array([det_dx, det_dy], float))
                q2, r = refine_corners_line_fit(used_img, q_local, self.cfg)
                if q2 is not None:
                    q_new = (q2 + np.array([det_dx, det_dy], float)).astype(np.float32)
                    out.append(replace(d, corners=q_new))
                    refined += 1
                else:
                    if r not in ("small", "no_corners", "no_cv2"):
                        rejected += 1
                    out.append(d)
            dets = out
            meta["refined"] = refined
            meta["refine_rejected"] = rejected
            self.stats["refined"] += refined
            self.stats["refine_rejected"] += rejected

        if meta["detect_ms"] == 0.0:
            meta["detect_ms"] = round(float(getattr(self.base, "last_infer_ms", 0.0) or 0.0), 2)
        meta["total_ms"] = round((time.perf_counter() - t0) * 1000.0, 2)
        self.stats["frames"] += 1
        self._sum_deblur_ms += float(meta["deblur_ms"])
        self._sum_total_ms += float(meta["total_ms"])
        self.last_meta = meta
        try:
            self._update_snaps(dets, frame, t_img)
        except Exception:
            pass
        return dets

    def summary(self) -> dict:
        n = max(1, int(self.stats["frames"]))
        return {
            **{k: (dict(v) if isinstance(v, dict) else v) for k, v in self.stats.items()},
            "mean_total_ms": round(self._sum_total_ms / n, 3),
            "mean_deblur_ms": round(self._sum_deblur_ms / n, 3),
            "last": dict(self.last_meta),
        }


def apply_cli_override(det_cfg: dict, mode: str) -> None:
    """命令行分级覆盖 ``detector.live_deblur``（现场 A/B 放量用）。

    mode: ``off``（关闭，原链路）| ``refine``（只做角点直线精修，不改图像）|
    ``deblur``（ROI 去模糊 + 精修）。空串不修改配置。
    """
    m = str(mode or "").strip().lower()
    if not m:
        return
    if m not in ("off", "refine", "deblur"):
        raise ValueError(f"unknown live_deblur mode: {mode}")
    if not isinstance(det_cfg, dict):
        raise TypeError("det_cfg must be a dict")
    ld = det_cfg.get("live_deblur")
    if not isinstance(ld, dict):
        ld = {}
        det_cfg["live_deblur"] = ld
    ld["enable"] = (m != "off")
    ld["deblur"] = (m == "deblur")
    if m == "refine":
        ld["refine_corners"] = True
    else:
        ld.setdefault("refine_corners", True)


def maybe_wrap_detector(det: Any, det_cfg: Optional[dict]) -> Any:
    """按配置 ``detector.live_deblur`` 决定是否包装检测器；默认关闭直接返回原对象。"""
    if not isinstance(det_cfg, dict):
        return det
    lc = det_cfg.get("live_deblur")
    if not isinstance(lc, dict) or not _as_bool(lc.get("enable", False), False):
        return det
    if _DB.cv2 is None:                                  # pragma: no cover
        return det
    cfg = LiveVisionConfig.from_dict(lc)
    if not cfg.enable:
        return det
    return DeblurDetector(det, cfg)

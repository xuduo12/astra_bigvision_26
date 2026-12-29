"""图像域**运动模糊建模 + 卷积复原**（离线仿真用，纯软件、不连任何硬件）。

为什么需要它
------------
联盟赛仿真里"相机"是一个**解析模型**：每帧直接给出装甲板四角的像素投影，
再用实测标定的概率/噪声模型（``autoaim/detection_model.py``）模拟检出与角点误差。
但真机上靶机高速旋转时，**曝光窗口内目标在图像上一直在动**，采集到的是一段
拖尾（运动模糊），角点定位精度随模糊长度急剧下降——这正是"高速旋转目标打不中"
的物理根源之一。解析模型只能给出一个*平均*的角点噪声，无法回答：

* 模糊到底把角点拉偏了多少像素？
* 如果在检出之前**先做一次卷积复原**（去模糊预处理），角点误差能降多少？
* 复原后 PnP 位姿误差、闭环命中率能改善多少？

本模块提供一条**真实图像域**的处理链，用来回答上面三个问题：

1. :func:`motion_psf`      —— 按曝光窗口内的图像速度生成**线状运动模糊核**（PSF）；
2. :func:`apply_blur`      —— 用该 PSF 做卷积（等价于相机成像时的拖尾）；
3. :func:`wiener_deconv`  —— **Wiener 正则化反卷积**（零相位，无整体平移）；
4. :func:`richardson_lucy`—— Richardson-Lucy 迭代反卷积（非负约束更强）；
5. :func:`render_motion_blur` —— 把曝光窗口内多个时刻的四边形**平均**，
   得到与"运动 PSF 卷积"等价的真实拖尾图（比线性核近似更贴近旋转目标）；
6. :func:`detect_plate_quad`  —— 图像域角点检测（红色掩膜 → 轮廓 → 4 角点），
   用来在**模糊图**和**复原图**上分别做一次检出，直接比较两者角点误差；
7. :func:`sharpness` / :func:`quad_rms_error` —— 清晰度与角点误差指标。

典型用法（见 ``autoaim/league_sim.py`` 的 ``_deblur_pipeline``）::

    quads  = [曝光窗口内各时刻的四边形投影]      # (k, 4, 2)
    truth  = 曝光中心时刻的四边形投影             # (4, 2)
    res    = DeburPipeline(DeburConfig(mode="wiener")).process(quads, truth)
    # res["rms_blur_px"] > res["rms_restore_px"]  →  复原有效

图像统一用 **BGR uint8**（OpenCV 约定），内部计算转 float64 / [0,1]。
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional, Sequence

import numpy as np

try:                                        # pragma: no cover - 环境相关
    import cv2
except Exception:                           # pragma: no cover
    cv2 = None


# ---------------------------------------------------------------------------
# 颜色（BGR）
# ---------------------------------------------------------------------------
PLATE_BGR = (34, 42, 196)      # 装甲板红
LED_BGR = (236, 240, 244)      # LED 白条
BG_BGR = (26, 30, 38)          # 夜场背景


# ---------------------------------------------------------------------------
# 1. 运动模糊核（PSF）
# ---------------------------------------------------------------------------
def motion_psf(length_px: float, angle_deg: float) -> np.ndarray:
    """生成线状运动模糊核。

    Parameters
    ----------
    length_px : float
        曝光窗口内的图像位移长度（像素）。0 → 返回 1×1 单位核。
    angle_deg : float
        运动方向（图像坐标系：x 向右、y 向下；0° = 向右，90° = 向下）。

    Returns
    -------
    (n, n) float64 核，元素和为 1。
    """
    L = max(0.0, float(length_px))
    if L < 0.5:
        return np.ones((1, 1), np.float64)
    n = int(max(3, min(201, (int(round(L)) | 1))))   # 奇数核（上限 201 px，防内存爆炸）
    half = n // 2
    th = math.radians(float(angle_deg))
    dx, dy = math.cos(th), math.sin(th)
    step = L / max(n - 1, 1)
    k = np.zeros((n, n), np.float64)
    for i in range(n):
        s = (i - half) * step
        x = half + s * dx
        y = half + s * dy
        x0, y0 = int(math.floor(x)), int(math.floor(y))
        fx, fy = x - x0, y - y0
        for xx, yy, w in ((x0, y0, (1 - fx) * (1 - fy)),
                          (x0 + 1, y0, fx * (1 - fy)),
                          (x0, y0 + 1, (1 - fx) * fy),
                          (x0 + 1, y0 + 1, fx * fy)):
            if 0 <= xx < n and 0 <= yy < n:
                k[yy, xx] += w
    total = float(k.sum())
    if total <= 1e-12:
        k[half, half] = 1.0
        total = 1.0
    return k / total


def _convolve_same(img: np.ndarray, psf: np.ndarray) -> np.ndarray:
    """同尺寸线性**卷积**（边界复制）。

    注意：必须是卷积（核翻转），不能直接用 ``cv2.filter2D`` 的相关语义——
    对称的运动核看不出差别，但**编码曝光**的 PSF 是非对称的，核不翻转会让
    反卷积方向错位（拖尾被当成镜像拖尾去拆）。
    """
    x = np.asarray(img)
    if x.ndim == 2:
        x = x[:, :, None]
    k = np.asarray(psf, np.float64)
    kh, kw = k.shape
    # 运动/编码 PSF 是稀疏线核：按非零抽头移位累加，比通用 filter2D 快数倍
    nz = np.argwhere(np.abs(k) > 1e-7)
    if x.size and kh * kw > 4 and len(nz) <= 160:
        half_y, half_x = kh // 2, kw // 2
        xf = np.ascontiguousarray(x, np.float32)
        xp = np.pad(xf, ((half_y, kh - 1 - half_y), (half_x, kw - 1 - half_x), (0, 0)),
                    mode="edge")
        H, W = xf.shape[:2]
        out = np.zeros_like(xf)
        for (dy, dx), v in zip(nz, k[nz[:, 0], nz[:, 1]].astype(np.float32)):
            out += float(v) * xp[dy:dy + H, dx:dx + W]
        return out.astype(x.dtype if x.dtype.kind == "f" else np.float64)
    if cv2 is not None:
        xf = np.ascontiguousarray(x, np.float32)
        kf = np.ascontiguousarray(k[::-1, ::-1], np.float32)
        out = cv2.filter2D(xf, -1, kf, borderType=cv2.BORDER_REPLICATE)
        return out.astype(x.dtype if x.dtype.kind == "f" else np.float64)
    x = x.astype(np.float64)
    # numpy 兜底：FFT 卷积
    H, W = x.shape[:2]
    kh, kw = k.shape
    xp = np.pad(x, ((kh, kh), (kw, kw), (0, 0)), mode="edge")
    F = np.fft.rfft2(xp, axes=(0, 1))
    K = np.fft.rfft2(np.pad(k, ((kh, kh), (kw, kw))), axes=(0, 1))
    out = np.fft.irfft2(F * K, s=xp.shape[:2], axes=(0, 1))
    return out[kh:kh + H, kw:kw + W]


def apply_blur(img: np.ndarray, psf: np.ndarray) -> np.ndarray:
    """用 PSF 对图像做运动模糊（模拟相机成像拖尾）。"""
    return _convolve_same(img, psf)


# ---------------------------------------------------------------------------
# 2. 反卷积复原
# ---------------------------------------------------------------------------
def _fft_kernel(k: np.ndarray, shape) -> np.ndarray:
    """核的频域响应（把核中心放到原点，零相位，支持非对称/编码核）。

    旧实现把核左上角对齐再 ``ifftshift``：对偶尺寸填充画布会差半个像素，
    对非对称编码核则会直接把原点算错。这里显式把 ``(kh//2, kw//2)`` 滚到
    ``(0, 0)``，得到精确的零相位频率响应。
    """
    k = np.asarray(k, np.float64)
    kh, kw = k.shape
    kp = np.zeros((int(shape[0]), int(shape[1])), np.float64)
    kp[:kh, :kw] = k
    kp = np.roll(np.roll(kp, -(kh // 2), axis=0), -(kw // 2), axis=1)
    return np.fft.rfft2(kp)


def wiener_deconv(img: np.ndarray, psf: np.ndarray, nsr: float = 0.01) -> np.ndarray:
    """Wiener 正则化反卷积（零相位，输出与输入同尺寸、灰度或彩色）。

    ``nsr`` = 噪声/信号功率比；越大越保守（去振铃更强但更模糊）。
    """
    x = np.asarray(img, np.float64)
    if x.ndim == 2:
        x = x[:, :, None]
    H, W = x.shape[:2]
    k = np.asarray(psf, np.float64)
    kh, kw = k.shape
    py, px = kh // 2 + 2, kw // 2 + 2
    xp = np.pad(x, ((py, py), (px, px), (0, 0)), mode="edge")
    K = _fft_kernel(k, xp.shape[:2])
    denom = np.abs(K) ** 2 + max(float(nsr), 1e-9)
    out = np.empty_like(xp)
    for c in range(xp.shape[2]):
        F = np.fft.rfft2(xp[:, :, c])
        out[:, :, c] = np.fft.irfft2(np.conj(K) * F / denom, s=xp.shape[:2])
    return out[py:py + H, px:px + W]


def richardson_lucy(img: np.ndarray, psf: np.ndarray, iters: int = 12) -> np.ndarray:
    """Richardson-Lucy 迭代反卷积（非负约束，对椒盐噪声更稳）。"""
    x = np.asarray(img)
    scale = 255.0 if float(np.nanmax(x) if x.size else 0.0) > 1.5 else 1.0
    x = (x / scale).astype(np.float32)
    if x.ndim == 2:
        x = x[:, :, None]
    k = np.ascontiguousarray(psf, np.float32)
    kf = np.ascontiguousarray(k[::-1, ::-1])
    est = np.clip(x, 1e-3, None).astype(np.float32)
    for _ in range(max(1, int(iters))):
        conv = _convolve_same(est, k)
        ratio = x / np.maximum(conv, 1e-6)
        est = est * _convolve_same(ratio, kf)
        np.clip(est, 0.0, 1.0, out=est)
    out = est * scale
    return out.astype(np.float64) if img.dtype == np.float64 else out


# ---------------------------------------------------------------------------
# 3. 合成装甲板图像
# ---------------------------------------------------------------------------
def render_plate(canvas: np.ndarray, quad: np.ndarray, idx: Optional[int] = None) -> None:
    """在 canvas（BGR uint8）上绘制一块**写实装甲板**（见 :mod:`autoaim.armor_art`）。

    ``quad`` 顺序与 PnP 物点一致（左上/右上/右下/左下 或 左下/右下/右上/左上 均可，
    绘制时按图像几何自动摆正）。写实风格：深灰磨砂面板 + 中央白色编号 +
    左右竖向 LED 灯条（含灯珠与光晕）+ 四角内六角螺丝 + 倒角金属边。
    cv2 不可用或渲染异常时退回简化矢量画法。
    """
    if cv2 is None:                      # pragma: no cover
        return
    try:
        from . import armor_art as _AA
        if _AA.draw_plate(canvas, quad, idx=idx):
            return
    except Exception:                    # pragma: no cover - 兜底到旧画法
        pass
    pts = np.asarray(quad, np.float64).reshape(4, 2)
    poly = np.round(pts).astype(np.int32)
    cv2.fillConvexPoly(canvas, poly, PLATE_BGR, lineType=cv2.LINE_AA)
    cv2.polylines(canvas, [poly], True, (18, 22, 120), 1, lineType=cv2.LINE_AA)
    for a, b in ((1, 2), (3, 0)):
        p0, p1 = pts[a], pts[b]
        d = p1 - p0
        L = float(np.hypot(d[0], d[1]))
        if L < 4:
            continue
        u = d / L
        q0 = p0 + d * 0.28
        q1 = p0 + d * 0.72
        w = max(1.0, min(4.0, 0.055 * L))
        cv2.line(canvas, tuple(np.round(q0).astype(int)), tuple(np.round(q1).astype(int)),
                 LED_BGR, int(round(w)), lineType=cv2.LINE_AA)
    if idx is not None:
        c = pts.mean(axis=0)
        fs = max(0.32, min(1.1, float(np.hypot(pts[1][0] - pts[0][0],
                                                pts[1][1] - pts[0][1])) / 90.0))
        cv2.putText(canvas, str(int(idx)), (int(round(c[0] - 10 * fs)),
                                             int(round(c[1] + 12 * fs))),
                    cv2.FONT_HERSHEY_SIMPLEX, fs, LED_BGR, max(1, int(round(fs * 2))),
                    lineType=cv2.LINE_AA)


def render_motion_blur(quads: Sequence[np.ndarray], truth_quad: Optional[np.ndarray] = None,
                       margin: int = 8, noise_sigma: float = 1.5,
                       idx: Optional[int] = None,
                       rng: Optional[np.random.Generator] = None) -> dict:
    """把曝光窗口内各时刻的四边形**平均** → 真实运动模糊图。

    这与"用线状 PSF 卷积"在物理上等价（小位移近似），但对**旋转目标**更准确
    （目标的形状本身在变，不只是平移）。

    Returns
    -------
    dict: ``blur``（模糊图）、``sharp``（曝光中心时刻的清晰图）、
    ``crop`` = (x0, y0, w, h)（裁剪框，图像系）、``quads_crop``（裁剪系四边形）。
    """
    arr = [np.asarray(q, np.float64).reshape(4, 2) for q in quads]
    if not arr:
        raise ValueError("quads 为空")
    allp = np.concatenate(arr, axis=0)
    x0 = int(np.floor(allp[:, 0].min())) - int(margin)
    y0 = int(np.floor(allp[:, 1].min())) - int(margin)
    x1 = int(np.ceil(allp[:, 0].max())) + int(margin)
    y1 = int(np.ceil(allp[:, 1].max())) + int(margin)
    w = max(4, x1 - x0)
    h = max(4, y1 - y0)
    acc = np.zeros((h, w, 3), np.float64)
    for q in arr:
        canvas = np.zeros((h, w, 3), np.uint8)
        canvas[:] = BG_BGR
        render_plate(canvas, q - np.array([x0, y0], float), idx=idx)
        acc += canvas.astype(np.float64)
    blur = acc / len(arr)
    if noise_sigma > 0:
        rng = rng or np.random.default_rng(12345)
        blur += rng.normal(0.0, float(noise_sigma), blur.shape)
    blur = np.clip(blur, 0, 255).astype(np.uint8)
    sharp = None
    if truth_quad is not None:
        canvas = np.zeros((h, w, 3), np.uint8)
        canvas[:] = BG_BGR
        render_plate(canvas, np.asarray(truth_quad, np.float64).reshape(4, 2)
                     - np.array([x0, y0], float), idx=idx)
        sharp = canvas
    return {"blur": blur, "sharp": sharp, "crop": (x0, y0, w, h),
            "quads_crop": [q - np.array([x0, y0], float) for q in arr]}


def parse_code(code) -> np.ndarray:
    """把码型（字符串 ``'10110'`` 或 0/1 序列）标准化为 int 数组。"""
    if isinstance(code, str):
        s = "".join(ch for ch in code if ch in "01")
        if not s:
            raise ValueError("code 为空")
        arr = np.array([1 if ch == "1" else 0 for ch in s], np.int64)
    else:
        arr = np.asarray(code, np.int64).reshape(-1)
        arr = (arr > 0).astype(np.int64)
    if arr.size < 2 or int(arr.sum()) < 1:
        raise ValueError("code 至少 2 位且至少有 1 位为 1")
    return arr


# 编码曝光码型（离线用 PSF 可逆性指标搜索得到，见 docs/DEBLUR_RESEARCH_20261223.md）
CODED_PATTERNS = {
    "c21": "010011000101000011111",       # 21 位、占空 0.48：PSNR/SSIM/RMS 均衡默认
    "a25": "1100100010000110000111111",   # 25 位、占空 0.48：PSNR/角点最优
    "lit15": "111101011001000",           # 文献风格 15 位码，作对照
    "r25": "0010110101001011111101100",   # 随机 25 位码，作对照
}
DEFAULT_CODE_KEY = "c21"


def coded_motion_psf(length_px: float, angle_deg: float, code) -> np.ndarray:
    """**编码曝光（频闪/颤振快门）**的运动 PSF。

    曝光被切成 K 个等宽时间窗，``code[i]=1`` 的窗打开、0 的窗关闭。
    与 :func:`motion_psf`（全开＝盒式积分）相比，频域里没有成片的零点，
    反卷积更可逆；代价是进光量只有占空比 d，散粒噪声按 ``1/sqrt(d)`` 上升。
    核内各采样点按时间顺序放置（位置 ``s=(i+0.5)/K - 0.5``），**非对称**，
    调用 :func:`richardson_lucy` / :func:`wiener_deconv` 时必须走卷积（已修正）。
    """
    c = parse_code(code).astype(np.float64)
    K = c.size
    L = max(0.0, float(length_px))
    if L < 0.5:
        return np.ones((1, 1), np.float64)
    n = int(max(3, min(241, int(math.ceil(L)) + 2))) | 1
    half = n // 2
    th = math.radians(float(angle_deg))
    dx, dy = math.cos(th), math.sin(th)
    k = np.zeros((n, n), np.float64)
    sw = float(c.sum())
    for i in range(K):
        if c[i] <= 0:
            continue
        s = (i + 0.5) / K - 0.5
        x = half + L * s * dx
        y = half + L * s * dy
        x0, y0 = int(math.floor(x)), int(math.floor(y))
        fx, fy = x - x0, y - y0
        w = c[i] / sw
        for xx, yy, ww in ((x0, y0, (1 - fx) * (1 - fy)),
                           (x0 + 1, y0, fx * (1 - fy)),
                           (x0, y0 + 1, (1 - fx) * fy),
                           (x0 + 1, y0 + 1, fx * fy)):
            if 0 <= xx < n and 0 <= yy < n:
                k[yy, xx] += w * ww
    tot = float(k.sum())
    if tot <= 1e-12:
        k[half, half] = 1.0
        tot = 1.0
    return k / tot


def render_coded_motion_blur(quads_bins: Sequence[np.ndarray], code,
                             truth_quad: Optional[np.ndarray] = None,
                             margin: int = 8, noise_sigma: float = 1.5,
                             idx: Optional[int] = None,
                             rng: Optional[np.random.Generator] = None,
                             iso_noise: bool = True) -> dict:
    """渲染**编码曝光**下的运动模糊帧（曝光窗按 code 开关采样）。

    Parameters
    ----------
    quads_bins : 长度 K 的四边形序列，对应 K 个等宽时间窗中心的位姿
    code       : 长度 K 的 0/1 码（字符串或序列）
    truth_quad : 曝光中心的真值四边形（用于清晰参考图与误差评估）
    iso_noise  : True 时按等光子噪声把噪声 σ 放大 ``1/sqrt(duty)``（公平比较）
    """
    c = parse_code(code)
    arr = [np.asarray(q, np.float64).reshape(4, 2) for q in quads_bins]
    if len(arr) != len(c):
        raise ValueError(f"quads_bins 数量({len(arr)}) 与 code 长度({len(c)}) 不一致")
    open_idx = [i for i in range(len(c)) if c[i] > 0]
    allp = np.concatenate(arr, axis=0)
    x0 = int(np.floor(allp[:, 0].min())) - int(margin)
    y0 = int(np.floor(allp[:, 1].min())) - int(margin)
    x1 = int(np.ceil(allp[:, 0].max())) + int(margin)
    y1 = int(np.ceil(allp[:, 1].max())) + int(margin)
    w = max(4, x1 - x0)
    h = max(4, y1 - y0)
    acc = np.zeros((h, w, 3), np.float64)
    for i in open_idx:
        canvas = np.zeros((h, w, 3), np.uint8)
        canvas[:] = BG_BGR
        render_plate(canvas, arr[i] - np.array([x0, y0], float), idx=idx)
        acc += canvas.astype(np.float64)
    blur = acc / float(len(open_idx))
    duty = float(len(open_idx)) / float(len(c))
    if noise_sigma > 0:
        rng = rng or np.random.default_rng(12345)
        sig = float(noise_sigma) * (1.0 / math.sqrt(max(duty, 1e-3)) if iso_noise else 1.0)
        blur += rng.normal(0.0, sig, blur.shape)
    blur = np.clip(blur, 0, 255).astype(np.uint8)
    sharp = None
    if truth_quad is not None:
        canvas = np.zeros((h, w, 3), np.uint8)
        canvas[:] = BG_BGR
        render_plate(canvas, np.asarray(truth_quad, np.float64).reshape(4, 2)
                     - np.array([x0, y0], float), idx=idx)
        sharp = canvas
    return {"blur": blur, "sharp": sharp, "crop": (x0, y0, w, h),
            "duty": round(duty, 4), "code": "".join(str(int(b)) for b in c),
            "quads_crop": [arr[i] - np.array([x0, y0], float) for i in open_idx]}


def densify_quads(quads: Sequence[np.ndarray], n: int) -> np.ndarray:
    """把曝光窗内稀疏采样（如 6 个时刻）的四边形线性插值到 n 个等分中心。

    用于从仿真/跟踪器给的少量时刻，重建编码曝光所需的 K 个时间窗姿态。
    """
    arr = np.asarray(quads, np.float64)
    if arr.ndim != 3 or arr.shape[1:] != (4, 2):
        raise ValueError("quads 需为 (m,4,2)")
    m = arr.shape[0]
    if m < 2:
        return np.repeat(arr[:1], int(n), axis=0)
    t_in = np.linspace(0.0, 1.0, m)
    t_out = (np.arange(int(n), dtype=np.float64) + 0.5) / float(n)
    flat = arr.reshape(m, 8)
    out = np.stack([np.interp(t_out, t_in, flat[:, k]) for k in range(8)], axis=1)
    return out.reshape(int(n), 4, 2)


## 4. 图像域角点检测
# ---------------------------------------------------------------------------
def order_quad(pts: np.ndarray, truth: Optional[np.ndarray] = None) -> np.ndarray:
    """把 4 个点排成"左下、右下、右上、左上"（与 PnP 物点一致）。

    有真值时用真值做最近邻配对（更稳）；没有真值时按角度排序。
    """
    p = np.asarray(pts, np.float64).reshape(4, 2)
    if truth is not None:
        t = np.asarray(truth, np.float64).reshape(4, 2)
        best, best_cost = p.copy(), None
        for flip in (False, True):
            q = p[::-1].copy() if flip else p.copy()
            for k in range(4):
                cand = np.roll(q, -k, axis=0)
                cost = float(np.sum((cand - t) ** 2))
                if best_cost is None or cost < best_cost:
                    best_cost, best = cost, cand
        return best
    c = p.mean(axis=0)
    ang = np.arctan2(p[:, 1] - c[1], p[:, 0] - c[0])
    order = np.argsort(-ang)                 # 顺时针（图坐标 y 向下）
    q = p[order]
    idx = int(np.argmin(q[:, 0] - q[:, 1]))  # 左下角
    return np.roll(q, -idx, axis=0)


def _redness(img: np.ndarray) -> np.ndarray:
    """红色显著度图（R - (G+B)/2），对白条不敏感。"""
    im = np.asarray(img, np.float64)
    if im.ndim == 2:
        return im
    return im[:, :, 2] - 0.5 * (im[:, :, 1] + im[:, :, 0])


def edge_profiles(img: np.ndarray, quad: np.ndarray, half_width: float = 5.0,
                  samples: int = 25, fracs: Sequence[float] = (0.2, 0.8)) -> list:
    """沿四条边的法线方向采样亮度剖面（写实装甲板/旧红板均适用）。

    每条边取 ``fracs`` 个位置（默认 0.2 / 0.8，避开 LED 灯条与板面数字）。
    剖面用**双线性插值**在 0.25 px 步长上采样并轻微平滑（不再最近邻取整），
    边缘宽度只统计**穿过几何边界的那一个正梯度连通瓣**：盒式模糊下
    该瓣的 10%–90% 宽度 = 0.8×核长，故 ``w50 = (q90-q10)/0.8`` 即等效模糊
    长度。只取单瓣可避免写实板内部编号/灯条/倒角纹理与 RL 振铃把宽度算大。

    Returns
    -------
    list[dict]: ``{"edge": i, "frac": f, "t": [...], "v": [...], "off50": float|None,
    "w1090": float|None, "w50": float|None, "contrast": float}``
    ``off50`` = 50% 交点相对采样点的外法向偏移（px），
    ``w1090`` = 边界上升沿 10%–90% 宽度（px），``w50`` = 盒式等效模糊长度（px）。
    """
    # 用亮度作图（写实装甲板轮廓/灯条/数字在亮度域都有清晰对比；旧的红色板同样适用）
    im = np.asarray(img, np.float64)
    red = (im @ np.array([0.114, 0.587, 0.299])) if im.ndim == 3 else im
    H, W = red.shape[:2]
    q = np.asarray(quad, np.float64).reshape(4, 2)
    c = q.mean(axis=0)
    hw = float(half_width)
    step = 0.25
    n_s = int(max(9, round(2.0 * hw / step) + 1))
    ss = np.linspace(-hw, hw, n_s)                 # 向内为正（外 → 板内）
    ts = -ss                                        # 旧字段方向：+hw 在板外
    # 平滑核（σ≈0.8 px，抑制像素化/采样噪声，不抹掉 ≥2 px 的模糊）
    sig = 0.8 / step
    kr = max(1, int(round(3.0 * sig)))
    kk = np.exp(-0.5 * (np.arange(-kr, kr + 1) / sig) ** 2)
    kk /= kk.sum()
    out = []
    for i in range(4):
        a, b = q[i], q[(i + 1) % 4]
        e = b - a
        L = float(np.hypot(e[0], e[1]))
        if L < 3:
            out.append({"edge": i, "frac": 0.0, "t": [], "v": [], "off50": None,
                        "w1090": None, "w50": None, "contrast": 0.0})
            continue
        tang = e / L
        nrm = np.array([tang[1], -tang[0]])
        if float(np.dot(nrm, 0.5 * (a + b) - c)) < 0:
            nrm = -nrm                      # 指向板外
        for fr in fracs:
            base = a + e * float(fr)
            pts = base[None, :] - ss[:, None] * nrm[None, :]
            vx = np.clip(pts[:, 0], 0, W - 1)
            vy = np.clip(pts[:, 1], 0, H - 1)
            x0 = np.floor(vx).astype(np.int64)
            y0 = np.floor(vy).astype(np.int64)
            x1 = np.minimum(x0 + 1, W - 1)
            y1 = np.minimum(y0 + 1, H - 1)
            fx = vx - x0
            fy = vy - y0
            v = (red[y0, x0] * (1 - fx) * (1 - fy) + red[y0, x1] * fx * (1 - fy)
                 + red[y1, x0] * (1 - fx) * fy + red[y1, x1] * fx * fy)
            if len(v) > len(kk):
                v = np.convolve(v, kk, mode="same")
            srt = np.sort(v)
            lo = float(srt[max(0, int(0.10 * (len(srt) - 1)))])
            hi = float(srt[max(0, int(0.90 * (len(srt) - 1)))])
            half = 0.5 * (lo + hi)
            off50, w1090, w50 = None, None, None
            if hi - lo > 8.0:
                for k in range(len(v) - 1):
                    if v[k] <= half <= v[k + 1] and v[k + 1] != v[k]:
                        # ss 递减（外→内），交点位置为负的 ss，即旧 t 方向
                        u10 = (half - v[k]) / (v[k + 1] - v[k])
                        off50 = float(ts[k] + u10 * (ts[k + 1] - ts[k]))
                        break
                # 正梯度（向内变亮）连通瓣；取包含/最接近 s=0 的边界瓣
                u = np.gradient(v, ss)
                runs = []
                k = 0
                while k < len(u):
                    if u[k] > 0:
                        l = k
                        while k + 1 < len(u) and u[k + 1] > 0:
                            k += 1
                        r = k
                        seg = u[l:r + 1]
                        if len(seg) >= 2 and float(seg.max()) > 0.12:
                            cs = np.concatenate([[0.0], np.cumsum(
                                0.5 * (seg[:-1] + seg[1:]) * step)])
                            mass = float(cs[-1])
                            if mass >= 4.0:
                                g10 = float(np.interp(0.10 * mass, cs, ss[l:r + 1]))
                                g90 = float(np.interp(0.90 * mass, cs, ss[l:r + 1]))
                                dist = 0.0 if ss[l] <= 0.0 <= ss[r] else min(
                                    abs(ss[l]), abs(ss[r]))
                                runs.append((dist, -mass, float(g90 - g10)))
                    k += 1
                if runs:
                    runs.sort()
                    width = runs[0][2]
                    if width > 0:
                        w1090 = float(width)
                        w50 = float(width / 0.8)
            out.append({"edge": i, "frac": float(fr), "t": ts.tolist(),
                        "v": v.tolist(), "off50": off50, "w1090": w1090,
                        "w50": w50, "contrast": float(hi - lo)})
    return out


def refine_quad_subpixel(img: np.ndarray, quad: np.ndarray,
                         profiles: Optional[list] = None) -> np.ndarray:
    """用 50% 交点把四边拉回真实边缘（亚像素）。"""
    q = np.asarray(quad, np.float64).reshape(4, 2)
    profs = profiles if profiles is not None else edge_profiles(img, q)
    c = q.mean(axis=0)
    out = q.copy()
    for i in range(4):
        offs = [p["off50"] for p in profs
                if p.get("edge") == i and p.get("off50") is not None]
        if not offs:
            continue
        off = float(np.median(offs))
        a, b = q[i], q[(i + 1) % 4]
        e = b - a
        L = float(np.hypot(e[0], e[1]))
        if L < 3:
            continue
        tang = e / L
        nrm = np.array([tang[1], -tang[0]])
        if float(np.dot(nrm, 0.5 * (a + b) - c)) < 0:
            nrm = -nrm
        out[i] = a + nrm * off
        out[(i + 1) % 4] = b + nrm * off
    return out


def _line_intersection(l1, l2) -> Optional[np.ndarray]:
    (p1, d1), (p2, d2) = l1, l2
    A = np.array([[d1[0], -d2[0]], [d1[1], -d2[1]]], np.float64)
    det = float(np.linalg.det(A))
    if abs(det) < 1e-9:
        return None
    t = np.linalg.solve(A, p2 - p1)
    return p1 + t[0] * d1


def _quad_ok(q: np.ndarray, coarse: np.ndarray, hw: float) -> bool:
    """检查直线交点重建的四边形是否几何合理（防噪声导致的离群解）。"""
    q = np.asarray(q, np.float64).reshape(4, 2)
    c0 = np.asarray(coarse, np.float64).reshape(4, 2)
    if not np.all(np.isfinite(q)):
        return False
    e = np.roll(q, -1, axis=0) - q
    cr = e[:, 0] * np.roll(e, -1, axis=0)[:, 1] - e[:, 1] * np.roll(e, -1, axis=0)[:, 0]
    if not (np.all(cr > 0) or np.all(cr < 0)):
        return False
    area_new = abs(float(np.sum(q[:, 0] * np.roll(q[:, 1], -1) -
                                  q[:, 1] * np.roll(q[:, 0], -1)))) * 0.5
    area_old = abs(float(np.sum(c0[:, 0] * np.roll(c0[:, 1], -1) -
                                  c0[:, 1] * np.roll(c0[:, 0], -1)))) * 0.5
    if area_old < 1e-6 or area_new < 1e-6:
        return False
    ratio = area_new / area_old
    if not (0.35 <= ratio <= 2.5):
        return False
    min_edge = float(np.min(np.hypot(*(c0 - np.roll(c0, -1, axis=0)).T)))
    max_shift = max(2.0 * float(hw) + 2.0, 0.45 * max(min_edge, 1.0))
    if float(np.max(np.linalg.norm(q - c0, axis=1))) > max_shift:
        return False
    return True


def refine_quad_lines(img: np.ndarray, quad: np.ndarray, half_width: float = 5.0,
                      fracs: Sequence[float] = (0.12, 0.25, 0.38, 0.5, 0.62, 0.75, 0.88),
                      samples: int = 41, min_pts: int = 3,
                      fallback: Optional[np.ndarray] = None) -> np.ndarray:
    """**模糊不变**的亚像素角点重建：每条边多采样 50% 交点 → 鲁棒直线拟合 → 邻边求交。

    与旧的 :func:`refine_quad_subpixel`（整条边平移）相比：
    1. 每条边取 7 个横向剖面、每个剖面求 50% 亮度交点（对称模糊下 50% 上升沿
       位置不变），对噪声/模糊更稳；
    2. 用 Cauchy IRLS 做总体最小二乘直线拟合（抵抗个别剖面被 LED/数字纹理干扰）；
    3. 角点 = 相邻两条拟合直线的交点（旧方法只平移边、不复用两条边的信息）。
    形变异常（非凸/面积突变/位移超界）时退回 ``fallback``（默认原四边形）。
    """
    q = np.asarray(quad, np.float64).reshape(4, 2)
    fb = q if fallback is None else np.asarray(fallback, np.float64).reshape(4, 2)
    if cv2 is None:                                # pragma: no cover
        return fb
    profs = edge_profiles(img, q, half_width=float(half_width), samples=int(samples),
                          fracs=tuple(float(f) for f in fracs))
    c = q.mean(axis=0)
    lines = []
    for i in range(4):
        a, b = q[i], q[(i + 1) % 4]
        e = b - a
        L = float(np.hypot(e[0], e[1]))
        if L < 3.0:
            return fb
        tang = e / L
        nrm = np.array([tang[1], -tang[0]])
        if float(np.dot(nrm, 0.5 * (a + b) - c)) < 0:
            nrm = -nrm
        pts = []
        for p in profs:
            if p.get("edge") == i and p.get("off50") is not None:
                base = a + e * float(p["frac"])
                pts.append(base + nrm * float(p["off50"]))
        pts = np.asarray(pts, np.float64)
        if len(pts) < int(min_pts):
            return fb
        mu = pts.mean(axis=0)
        Q = pts - mu
        w = np.ones(len(pts), np.float64)
        d = np.array([1.0, 0.0])
        for _ in range(3):
            C = (Q * w[:, None]).T @ Q / max(float(w.sum()), 1e-9)
            if C.shape == (2, 2):
                wv, vv = np.linalg.eigh(C)
                d = vv[:, int(np.argmax(wv))]
            n = np.array([-d[1], d[0]])
            dist = np.abs(Q @ n)
            mad = float(np.median(dist)) + 1e-6
            w = 1.0 / (1.0 + (dist / (2.5 * mad)) ** 2)
        # 若退化（点全重合），回退
        if float(np.max(np.abs(Q @ np.array([-d[1], d[0]])))) < 1e-6 and len(pts) < 4:
            return fb
        lines.append((mu, d))
    new = []
    for i in range(4):
        p = _line_intersection(lines[(i - 1) % 4], lines[i])
        if p is None:
            return fb
        new.append(p)
    new = np.asarray(new, np.float64)
    if not _quad_ok(new, fb, half_width) and not _quad_ok(new, q, half_width):
        return fb
    return new


def _fit_line_tls(pts: np.ndarray, iters: int = 3) -> tuple:
    """Cauchy IRLS 总体最小二乘直线拟合 → (均值点, 单位方向)。"""
    p = np.asarray(pts, np.float64).reshape(-1, 2)
    mu = p.mean(axis=0)
    Q = p - mu
    w = np.ones(len(p), np.float64)
    d = np.array([1.0, 0.0])
    for _ in range(int(iters)):
        C = (Q * w[:, None]).T @ Q / max(float(w.sum()), 1e-9)
        wv, vv = np.linalg.eigh(C)
        d = vv[:, int(np.argmax(wv))]
        n = np.array([-d[1], d[0]])
        dist = np.abs(Q @ n)
        mad = float(np.median(dist)) + 1e-6
        w = 1.0 / (1.0 + (dist / (2.5 * mad)) ** 2)
    return mu, d / (float(np.linalg.norm(d)) or 1.0)


def _fit_quad_from_contour(contour: np.ndarray, q0: np.ndarray,
                           min_t: float = 0.10, max_t: float = 0.90) -> Optional[np.ndarray]:
    """用轮廓边界点拟合四条边直线再求交（写实装甲板的轮廓/倒角不受内部纹理影响）。"""
    pts = np.asarray(contour, np.float64).reshape(-1, 2)
    q = np.asarray(q0, np.float64).reshape(4, 2)
    lines = []
    min_edge = float(np.min(np.hypot(*(np.roll(q, -1, axis=0) - q).T)))
    tol = max(2.5, 0.10 * min_edge)
    for i in range(4):
        a, b = q[i], q[(i + 1) % 4]
        e = b - a
        L = float(np.hypot(e[0], e[1]))
        if L < 3.0:
            return None
        t = e / L
        n = np.array([t[1], -t[0]])
        rel = pts - a
        nd = rel @ n
        td = (rel @ t) / L
        m = (np.abs(nd) <= tol) & (td >= min_t) & (td <= max_t)
        if int(m.sum()) < 6:
            return None
        mu, d = _fit_line_tls(pts[m])
        lines.append((mu, d))
    new = []
    for i in range(4):
        p = _line_intersection(lines[(i - 1) % 4], lines[i])
        if p is None:
            return None
        new.append(p)
    return np.asarray(new, np.float64)


def _legacy_red_quad(im: np.ndarray, min_area: float, truth=None):
    """旧版红板检出（回退路径：写实贴图失败或纯色红板）。"""
    b, g, r = im[:, :, 0], im[:, :, 1], im[:, :, 2]
    mask = ((r > 74) & ((r - g) > 26) & ((r - b) > 26)).astype(np.uint8) * 255
    if mask.max() == 0:
        return None
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    best, best_area = None, 0.0
    for c in cnts:
        a = float(cv2.contourArea(c))
        if a > best_area:
            best, best_area = c, a
    if best is None or best_area < float(min_area):
        return None
    peri = cv2.arcLength(best, True)
    approx = cv2.approxPolyDP(best, 0.02 * peri, True)
    if len(approx) != 4:
        approx = cv2.boxPoints(cv2.minAreaRect(best)).reshape(-1, 1, 2)
    return order_quad(approx.reshape(4, 2), truth)


def detect_plate_quad(img: np.ndarray, min_area: float = 14.0,
                       truth: Optional[np.ndarray] = None,
                       refine: bool = True,
                       profiles: Optional[list] = None,
                       line_fit: bool = True,
                       half_width: Optional[float] = None) -> Optional[np.ndarray]:
    """图像域装甲板角点检测（适配写实装甲板与旧版纯色红板）。

    写实装甲板为深灰面板 + 白色编号 + 两侧 LED 灯条：在亮度域对**板体轮廓**做
    阈值分割（背景中值 + 噪声裕量）→ 最大连通域 → 粗四边形（四边形逼近 /
    最小外接旋转矩形）→ 用轮廓边界点鲁棒拟合四条边直线求交（亚像素、抗倒角与
    内部灯条/数字纹理干扰）→ 可选亮度剖面修边。旧版纯色红板自动走回退路径。

    Parameters
    ----------
    profiles : 已算好的边缘剖面（与 ``edge_profiles`` 同结构），仅旧回退/指标路径用
    line_fit : True = 边缘直线拟合（默认）；False = 仅粗四边形（消融对照）
    half_width : 边缘剖面半宽（px）；未给时自动推断
    """
    if cv2 is None:                          # pragma: no cover
        return None
    im = np.asarray(img)
    if im.ndim == 2:
        im = np.dstack([im] * 3)
    im = np.clip(im, 0, 255).astype(np.uint8)
    imf = im.astype(np.float64)
    lum = imf @ np.array([0.114, 0.587, 0.299])
    H, W = lum.shape
    # 背景亮度（四周边框带中值）与噪声（MAD）
    bw = max(2, min(4, min(H, W) // 24))
    border = np.concatenate([lum[:bw, :].ravel(), lum[-bw:, :].ravel(),
                             lum[:, :bw].ravel(), lum[:, -bw:].ravel()])
    bg = float(np.median(border))
    mad = float(np.median(np.abs(border - bg)))
    noise = max(1.4826 * mad, 0.8)
    thr0 = bg + max(5.5, min(16.0, 2.4 * noise + 3.5))
    mask0 = (lum > thr0).astype(np.uint8) * 255
    mask0 = cv2.morphologyEx(mask0, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    mask0 = cv2.morphologyEx(mask0, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    # 自适应阈值：取板外缘材料亮度的一半（模糊核下 50% 交点无偏）
    thr = thr0
    try:
        dt = cv2.distanceTransform(mask0, cv2.DIST_L2, 3)
        band = (dt >= 1.5) & (dt <= 4.0)
        if int(band.sum()) >= 12:
            edge_level = float(np.median(lum[band]))
            if edge_level - bg >= 8.0:
                thr_mid = bg + 0.5 * (edge_level - bg)
                # 只在阈值合理时采用（避免把内部亮数字/灯条当成外缘）
                thr = float(np.clip(thr_mid, thr0, bg + 0.75 * (edge_level - bg)))
    except Exception:
        thr = thr0
    mask = (lum > thr).astype(np.uint8) * 255
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    best, best_area = None, 0.0
    for c in cnts:
        a = float(cv2.contourArea(c))
        if a > best_area:
            best, best_area = c, a
    if best is None or best_area < max(float(min_area), 12.0):
        return _legacy_red_quad(im, min_area, truth)
    hull = cv2.convexHull(best)
    peri = float(cv2.arcLength(hull, True))
    if peri < 8.0:
        return _legacy_red_quad(im, min_area, truth)
    # 写实板是四角倒角八边形：直接用最小外接旋转矩形作粗四边形（倒角不内缩）
    q0 = cv2.boxPoints(cv2.minAreaRect(best)).astype(np.float64)
    # 轮廓面积过小或形状明显不像板（细长率过极端）→ 尝试旧红板检出
    rect = cv2.minAreaRect(best)
    rw, rh = sorted([float(rect[1][0]), float(rect[1][1])])
    if rw < 3.0 or rh / max(rw, 1e-6) > 8.0:
        leg = _legacy_red_quad(im, min_area, truth)
        if leg is not None:
            return leg
    q0 = order_quad(q0, truth)
    if not refine:
        return q0
    quad = None
    if line_fit:
        quad = _fit_quad_from_contour(best, q0)
        if quad is not None:
            hw = float(half_width) if half_width is not None else max(3.0, 0.12 * rh)
            if not (_quad_ok(quad, q0, hw) or _quad_ok(quad, q0, max(hw, 6.0))):
                quad = None
    if quad is None:
        # 回退：亮度剖面整边修边（与旧流程一致）
        quad = q0
        if profiles is not None and len(profiles):
            hw2 = half_width
            if hw2 is None:
                try:
                    t = profiles[0].get("t") or []
                    if len(t) >= 2:
                        hw2 = max(abs(float(t[0])), abs(float(t[-1])))
                except Exception:
                    hw2 = None
            if hw2 is None:
                hw2 = 5.0
            if line_fit:
                quad = refine_quad_lines(im, quad, half_width=float(hw2), fallback=quad)
            else:
                quad = refine_quad_subpixel(im, quad, profiles)
    return order_quad(quad, truth)


# ---------------------------------------------------------------------------
# 5. 指标
# ---------------------------------------------------------------------------
def sharpness(img: np.ndarray) -> float:
    """清晰度指标：拉普拉斯算子方差（越大越锐）。"""
    im = np.asarray(img, np.float64)
    if im.ndim == 3:
        im = im @ np.array([0.114, 0.587, 0.299])
    if cv2 is not None:
        return float(np.var(cv2.Laplacian(im, cv2.CV_64F)))
    return float(np.var(im[1:, :] + im[:-1, :] + im[:, 1:] + im[:, :-1] - 4 * im))


def quad_rms_error(det: Optional[np.ndarray], truth: Optional[np.ndarray]) -> Optional[float]:
    """角点 RMS 误差（像素）；任一为空返回 None。"""
    if det is None or truth is None:
        return None
    d = np.asarray(det, np.float64).reshape(4, 2)
    t = np.asarray(truth, np.float64).reshape(4, 2)
    return float(np.sqrt(np.mean(np.sum((d - t) ** 2, axis=1))))


def _median_width(profiles: list, key: str = "w1090") -> Optional[float]:
    """取各采样点宽度量的中位数（px）。"""
    vals = [p[key] for p in profiles if p.get(key) is not None]
    if not vals:
        return None
    return float(np.median(vals))


# ---------------------------------------------------------------------------
# 7. 多帧配准 + 联合复原（帧间光流 / 角点配准）
# ---------------------------------------------------------------------------
def estimate_similarity(src_quad: np.ndarray, dst_quad: np.ndarray,
                        rotation: bool = True, scale: bool = True) -> dict:
    """由两组对应角点估计相似变换（缩放 + 旋转 + 平移），把 src 映射到 dst。

    这是"用检出结果做配准"的标准做法：单帧复原只能压掉平移型拖尾，
    多帧则先把各帧按目标运动对齐，再联合反卷积。
    """
    s = np.asarray(src_quad, np.float64).reshape(4, 2)
    d = np.asarray(dst_quad, np.float64).reshape(4, 2)
    cs = s.mean(axis=0)
    cd = d.mean(axis=0)
    a = s - cs
    b = d - cd
    if rotation:
        num = float((a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]).sum())
        den = float((a[:, 0] * b[:, 0] + a[:, 1] * b[:, 1]).sum())
        theta = math.atan2(num, den)
    else:
        theta = 0.0
    c, sn = math.cos(theta), math.sin(theta)
    rot = np.array([[c, -sn], [sn, c]])
    sa = a @ rot.T
    sc = float((sa * b).sum() / max(float((a * a).sum()), 1e-9)) if scale else 1.0
    t = cd - sc * (rot @ cs)
    return {"scale": sc, "theta_deg": math.degrees(theta),
            "t": (float(t[0]), float(t[1])), "R": rot}


def similarity_matrix(S: dict) -> np.ndarray:
    """相似变换 → 3×3 齐次矩阵（src → dst）。"""
    s = float(S["scale"])
    th = math.radians(float(S["theta_deg"]))
    c, sn = math.cos(th), math.sin(th)
    return np.array([[s * c, -s * sn, S["t"][0]],
                     [s * sn, s * c, S["t"][1]],
                     [0.0, 0.0, 1.0]])


def warp_similarity(img: np.ndarray, M: np.ndarray, out_wh) -> np.ndarray:
    """按相似变换把 img 变换到 out_wh（dst 画布），M 为 src→dst。"""
    if cv2 is None:                              # pragma: no cover
        return img
    w, h = int(out_wh[0]), int(out_wh[1])
    Minv = cv2.invertAffineTransform(np.asarray(M[:2], float), (w, h))
    return cv2.warpAffine(np.asarray(img), Minv, (w, h), flags=cv2.INTER_LINEAR,
                          borderMode=cv2.BORDER_REPLICATE)


def flow_align(img: np.ndarray, ref: np.ndarray) -> tuple:
    """用 Farneback 稠密光流把 img 对齐到 ref（帧间光流复原的配准方式）。

    Returns
    -------
    (aligned_img, flow) —— flow 为 ref→img 的流场（单位：px）。
    """
    if cv2 is None:                              # pragma: no cover
        return img, None
    g1 = cv2.cvtColor(np.asarray(img), cv2.COLOR_BGR2GRAY)
    g2 = cv2.cvtColor(np.asarray(ref), cv2.COLOR_BGR2GRAY)
    flow = cv2.calcOpticalFlowFarneback(g1, g2, None, 0.5, 3, 21, 3, 5, 1.2, 0)
    h, w = g2.shape[:2]
    gx, gy = np.meshgrid(np.arange(w, dtype=np.float32),
                         np.arange(h, dtype=np.float32))
    # Farneback 给出的是 img→ref 的位移；重映射到 ref 坐标系需取反向采样
    mx = gx - flow[..., 0]
    my = gy - flow[..., 1]
    aligned = cv2.remap(np.asarray(img), mx, my, cv2.INTER_LINEAR,
                        borderMode=cv2.BORDER_REPLICATE)
    return aligned, flow


def _psf_fft(psf: np.ndarray, shape) -> np.ndarray:
    """零相位 PSF 的频域表示（核中心滚到原点，支持非对称编码核）。"""
    return _fft_kernel(psf, shape)


def multi_frame_wiener(frames: list, psfs: list, nsr: float = 0.02) -> np.ndarray:
    """**多帧联合 Wiener 反卷积**（帧间配准后使用）。

        F = Σ_j conj(H_j)·Y_j / (Σ_j |H_j|² + nsr)

    与单帧 Wiener 的区别：分子分母都对**所有帧**求和。不同帧的模糊核不同
    （目标在帧间持续运动 → 拖尾方向/长度不同），某一帧频域里的零点会被
    其它帧的信息填上，因此联合解比单帧解更锐利（去模糊更彻底、振铃更小）。
    """
    if not frames:
        raise ValueError("frames 为空")
    x0 = np.asarray(frames[0], np.float64)
    if x0.ndim == 2:
        x0 = x0[:, :, None]
    H, W = x0.shape[:2]
    C = x0.shape[2]
    pad = max((int(np.asarray(pp).shape[0]) // 2 + 2) for pp in psfs) if psfs else 4
    HP, WP = H + 2 * pad, W + 2 * pad
    FH = WP // 2 + 1                      # rfft2 的半谱长度
    acc_num = np.zeros((C, HP, FH), np.complex128)
    acc_den = np.zeros((HP, FH), np.complex128)
    for img, psf in zip(frames, psfs):
        x = np.asarray(img, np.float64)
        if x.ndim == 2:
            x = x[:, :, None]
        xp = np.pad(x, ((pad, pad), (pad, pad), (0, 0)), mode="edge")
        K = _psf_fft(psf, xp.shape[:2])
        acc_den += np.abs(K) ** 2
        for c in range(C):
            Y = np.fft.rfft2(xp[:, :, c])
            acc_num[c] += np.conj(K) * Y
    denom = acc_den + max(float(nsr), 1e-9)
    out = np.empty((C, HP, WP), np.float64)
    for c in range(C):
        out[c] = np.fft.irfft2(acc_num[c] / denom, s=(HP, WP))
    res = out.transpose(1, 2, 0)[pad:pad + H, pad:pad + W]
    return np.clip(res, 0, 255).astype(np.uint8)


def align_and_fuse(frames: list, quads: list, psf_params: list, ref: int = -1,
                   nsr: float = 0.02, mode: str = "wiener",
                   flow: bool = False, reg: str = "sim",
                   max_scale_dev: float = 0.08,
                   max_resid_px: float = 2.5,
                   quads_abs=None, crops=None, map_scale: float = 0.5) -> dict:
    """多帧配准 → 融合（带**离群帧剔除**）。

    Parameters
    ----------
    frames     : 各帧图像（uint8 BGR，尺寸可不同）
    quads      : 各帧检出的四边形（裁剪系坐标）
    psf_params : 各帧自身运动模糊的 **(长度 px, 方向 °)**
    ref        : 参考帧下标（默认最后一帧）
    mode       : ``wiener`` = 配准后联合反卷积；``mean`` = 配准后直接平均
    flow       : True = 用 Farneback 稠密光流精配准（粗对齐仍用相似变换）
    reg        : 粗配准模型：``sim`` / ``nos``（仅缩放）/ ``trans``（仅平移）
    max_scale_dev / max_resid_px : 离群帧阈值（缩放偏差 / 配准残差）——
                 高速旋转目标帧间形状变化大，配不上的帧直接丢掉，避免把边缘抹糊。

    Returns
    -------
    dict: ``fused``、``aligned``、``psfs_warped``、``regs``、``kept``
    """
    n = len(frames)
    if n == 0:
        raise ValueError("frames 为空")
    ref = ref % n
    ref_img = np.asarray(frames[ref])
    oh, ow = ref_img.shape[:2]
    quad_ref = np.asarray(quads[ref], np.float64).reshape(4, 2)

    # ---- 第一遍：粗配准参数 + 残差 ----
    sims, resids = {}, {}
    for j in range(n):
        if j == ref:
            continue
        qj = np.asarray(quads[j], np.float64).reshape(4, 2)
        if reg == "trans":
            S = estimate_similarity(qj, quad_ref, rotation=False, scale=False)
        elif reg == "nos":
            S = estimate_similarity(qj, quad_ref, rotation=False, scale=True)
        else:
            S = estimate_similarity(qj, quad_ref)
        M = similarity_matrix(S)
        mapped = (M[:2, :2] @ qj.T).T + np.asarray(M[:2, 2])[None, :]
        resids[j] = float(np.sqrt(np.mean(np.sum((mapped - quad_ref) ** 2, axis=1))))
        sims[j] = S
    # ---- 离群帧剔除（形状变化太大 / 配准残差大）----
    kept = [ref]
    for j in range(n):
        if j == ref:
            continue
        S = sims[j]
        if (abs(S["scale"] - 1.0) <= float(max_scale_dev)
                and resids[j] <= float(max_resid_px)):
            kept.append(j)
    if len(kept) == 1:
        kept = [ref, max(0, ref - 1)] if n > 1 else [ref]

    aligned, regs, psfs_w = [], [], []
    for j in range(n):
        if j == ref:
            aligned.append(ref_img)
            regs.append({"scale": 1.0, "theta_deg": 0.0, "resid_px": 0.0,
                         "method": "ref", "kept": True})
            psfs_w.append(motion_psf(float(psf_params[j][0]), float(psf_params[j][1])))
            continue
        S = sims[j]
        ok = j in kept
        regs.append({"scale": round(S["scale"], 5),
                     "theta_deg": round(S["theta_deg"], 3),
                     "resid_px": round(resids[j], 3),
                     "method": ("flow+" if flow else "") + reg,
                     "kept": bool(ok)})
        if not ok:
            continue
        if reg == "tps" and quads_abs is not None and crops is not None:
            # 薄板样条非刚性配准：角点 + 边缘采样点作为控制点
            src_cp = quad_control_points(np.asarray(quads_abs[j], float), 4)
            dst_cp = quad_control_points(np.asarray(quads_abs[ref], float), 4)
            al = tps_warp(np.asarray(frames[j]), src_cp, dst_cp,
                          out_wh=(ow, oh),
                          origin=(float(crops[ref][0]), float(crops[ref][1])),
                          src_origin=(float(crops[j][0]), float(crops[j][1])),
                          map_scale=float(map_scale))
        elif flow:
            coarse = warp_similarity(np.asarray(frames[j]), similarity_matrix(S), (ow, oh))
            al, _fl = flow_align(coarse, ref_img)
        else:
            al = warp_similarity(np.asarray(frames[j]), similarity_matrix(S), (ow, oh))
        aligned.append(al)
        ln = float(psf_params[j][0]) * float(S["scale"])
        ang = float(psf_params[j][1]) + float(S["theta_deg"])
        psfs_w.append(motion_psf(ln, ang))
    if mode == "mean":
        fused = np.mean(np.stack(aligned, axis=0), axis=0)
    else:
        fused = multi_frame_wiener(aligned, psfs_w, nsr)
    return {"fused": np.clip(fused, 0, 255).astype(np.uint8),
            "aligned": aligned, "psfs_warped": psfs_w, "regs": regs,
            "ref": ref, "kept": kept}


# ---------------------------------------------------------------------------
# 8. 完整流水线
# ---------------------------------------------------------------------------
@dataclass
class DeburConfig:
    """去模糊预处理配置。"""
    mode: str = "wiener"          # wiener | rl | none
    nsr: float = 0.01             # Wiener 正则化系数（噪声/信号功率比）
    rl_iters: int = 10            # Richardson-Lucy 迭代次数
    noise_sigma: float = 1.5      # 传感器噪声 σ（灰度级）
    margin_px: int = 8            # 裁剪留边
    min_area: float = 14.0        # 检出最小连通域面积
    reg: str = "sim"              # 配准方式：sim（相似变换）/ nos（无旋转）/ trans（仅平移）/ tps（薄板样条）
    st_samples: int = 5           # 时空反卷积的曝光内采样数
    st_iters: int = 4             # 时空反卷积迭代次数
    exposure: str = "uniform"     # uniform（全开积分）| coded（编码曝光：频闪/颤振快门）
    code: str = "c21"             # 编码曝光码型：CODED_PATTERNS 键或 0/1 串
    prior: str = "none"           # 跟踪先验：none | traj（仿射轨迹时空反卷积，支持编码曝光）
    prior_iters: int = 8          # 轨迹时空反卷积迭代次数


class DeburPipeline:
    """运动模糊 → 卷积复原 → 双路检出（原始/复原）→ 指标对比。"""

    def __init__(self, cfg: Optional[DeburConfig] = None):
        self.cfg = cfg or DeburConfig()

    # -- 内部：把图像坐标的四边形换算到裁剪系 --------------------------
    @staticmethod
    def _to_crop(quads, crop):
        x0, y0 = crop[0], crop[1]
        return [np.asarray(q, np.float64).reshape(4, 2) - np.array([x0, y0], float)
                for q in quads]

    def process(self, quads: Sequence[np.ndarray], truth_quad: Optional[np.ndarray] = None,
                idx: Optional[int] = None, want_images: bool = False,
                rng: Optional[np.random.Generator] = None) -> dict:
        """执行一次完整处理。

        Parameters
        ----------
        quads : 曝光窗口内各时刻的四边形投影（图像系，(k, 4, 2)）
        truth_quad : 曝光中心时刻的真值四边形（图像系），用于误差评估
        want_images : 是否返回渲染出的图像（供前端展示）
        """
        cfg = self.cfg
        arr = [np.asarray(q, np.float64).reshape(4, 2) for q in quads]
        if len(arr) < 2:
            return {"ok": False, "reason": "quads_too_few"}
        exposure = str(getattr(cfg, "exposure", "uniform") or "uniform").lower()
        code_str = None
        duty = None
        bins = None
        if exposure == "coded":
            # 曝光窗切成 K 个等宽时间窗，按码型只开窗采样；稀疏四边形线性增密到 K 个窗中心
            code_str = CODED_PATTERNS.get(str(cfg.code), str(cfg.code))
            bins = densify_quads(arr, len(parse_code(code_str)))
            rend = render_coded_motion_blur(
                bins, code_str, truth_quad=truth_quad, margin=cfg.margin_px,
                noise_sigma=cfg.noise_sigma, idx=idx, rng=rng, iso_noise=True)
            duty = float(rend["duty"])
        else:
            rend = render_motion_blur(arr, truth_quad, margin=cfg.margin_px,
                                      noise_sigma=cfg.noise_sigma, idx=idx, rng=rng)
        blur_img = rend["blur"]
        crop = rend["crop"]
        truth_crop = None
        if truth_quad is not None:
            truth_crop = np.asarray(truth_quad, np.float64).reshape(4, 2) \
                - np.array([crop[0], crop[1]], float)

        # 运动方向与长度：首末四边形质心位移
        c0 = arr[0].mean(axis=0)
        c1 = arr[-1].mean(axis=0)
        d = c1 - c0
        blur_len = float(np.hypot(d[0], d[1]))
        psf_deg = float(math.degrees(math.atan2(d[1], d[0])))

        # 复原：PSF 在均匀曝光下是盒式积分，编码曝光下按码型开窗采样（非对称、可逆）
        mode = (cfg.mode or "wiener").lower()
        prior = str(getattr(cfg, "prior", "none") or "none").lower()
        psf = (coded_motion_psf(blur_len, psf_deg, code_str) if code_str is not None
               else motion_psf(blur_len, psf_deg))
        if prior == "traj":
            # 跟踪先验（中心四边形 + 轨迹四边形）驱动的仿射时空反卷积：
            # 每像素按各自的仿射轨迹展开拖尾；编码曝光时只对开窗时刻求和
            qc = truth_quad if truth_quad is not None else arr[len(arr) // 2]
            if bins is not None:
                bits = parse_code(code_str)
                times_q = [b for b, bit in zip(bins, bits) if bit > 0]
            else:
                times_q = arr
            restore_img = trajectory_spacetime_deconv(
                blur_img, np.asarray(qc, np.float64), times_q,
                iters=int(getattr(cfg, "prior_iters", 8)),
                origin=(crop[0], crop[1]))
            restore_img = np.clip(restore_img, 0, 255).astype(np.uint8)
        elif mode == "none":
            restore_img = blur_img
        elif mode == "rl":
            restore_img = richardson_lucy(blur_img, psf, cfg.rl_iters)
            restore_img = np.clip(restore_img, 0, 255).astype(np.uint8)
        else:
            restore_img = wiener_deconv(blur_img, psf, cfg.nsr)
            restore_img = np.clip(restore_img, 0, 255).astype(np.uint8)

        # 双路检出（剖面只算一次：真值四边形处）
        hw = float(np.clip(0.9 * blur_len + 4.0, 5.0, 26.0))
        prof_blur = edge_profiles(blur_img, truth_crop, half_width=hw) \
            if truth_crop is not None else None
        prof_rest = edge_profiles(restore_img, truth_crop, half_width=hw) \
            if truth_crop is not None else None
        det_blur_c = detect_plate_quad(blur_img, cfg.min_area, truth_crop, profiles=prof_blur)
        det_rest_c = detect_plate_quad(restore_img, cfg.min_area, truth_crop, profiles=prof_rest)
        off = np.array([crop[0], crop[1]], float)
        det_blur = None if det_blur_c is None else det_blur_c + off
        det_rest = None if det_rest_c is None else det_rest_c + off

        # 残余模糊度量：10%–90% 上升沿宽度 / 0.8（箱式核等价）
        w_blur = _median_width(prof_blur, "w1090") if prof_blur is not None else None
        w_rest = _median_width(prof_rest, "w1090") if prof_rest is not None else None
        b50_blur = _median_width(prof_blur, "w50") if prof_blur is not None else None
        b50_rest = _median_width(prof_rest, "w50") if prof_rest is not None else None

        out = {
            "ok": True,
            "mode": mode,
            "exposure": exposure,
            "code": code_str,
            "duty": duty,
            "prior": prior,
            "blur_len_px": round(blur_len, 3),
            "psf_deg": round(psf_deg, 2),
            "found_blur": det_blur is not None,
            "found_restore": det_rest is not None,
            "rms_blur_px": None,
            "rms_restore_px": None,
            "sharp_blur": round(sharpness(blur_img), 3),
            "sharp_restore": round(sharpness(restore_img), 3),
            "edge_w_blur": None if w_blur is None else round(w_blur, 3),
            "edge_w_restore": None if w_rest is None else round(w_rest, 3),
            "blur_equiv_blur": None if w_blur is None else round(w_blur / 0.8, 3),
            "blur_equiv_restore": None if w_rest is None else round(w_rest / 0.8, 3),
            "blur50_blur": None if b50_blur is None else round(b50_blur, 3),
            "blur50_restore": None if b50_rest is None else round(b50_rest, 3),
            "crop": [int(crop[0]), int(crop[1]), int(crop[2]), int(crop[3])],
            "det_blur": None if det_blur is None else [[round(float(a), 2), round(float(b), 2)]
                                                      for a, b in det_blur],
            "det_restore": None if det_rest is None else [[round(float(a), 2), round(float(b), 2)]
                                                          for a, b in det_rest],
        }
        if truth_quad is not None:
            e1 = quad_rms_error(det_blur, truth_quad)
            e2 = quad_rms_error(det_rest, truth_quad)
            out["rms_blur_px"] = None if e1 is None else round(e1, 3)
            out["rms_restore_px"] = None if e2 is None else round(e2, 3)
        if want_images:
            out["img_blur"] = blur_img
            out["img_restore"] = restore_img
        return out

    # ------------------------------------------------------------------
    # 多帧配准 + 融合（burst）
    # ------------------------------------------------------------------
    def process_burst(self, burst: list, truth_quad: Optional[np.ndarray] = None,
                      idx: Optional[int] = None, want_images: bool = False,
                      rng: Optional[np.random.Generator] = None,
                      mode: str = "multi", flow: bool = False,
                      exposure_ratio: float = 1.0,
                      max_scale_dev: float = 0.04,
                      max_resid_px: float = 1.2) -> dict:
        """多帧（burst）配准 + 融合复原。

        Parameters
        ----------
        burst : list[dict]，每项可以是
                ``{"quads": [(k,4,2) 图像系四边形序列], "truth": (4,2)}``
                （内部渲染），或直接给 ``{"img": ndarray, "det": quad|None,
                "crop": (x0,y0,w,h)}``（已渲染好的帧，便于仿真里做滑窗缓存）。
        truth_quad : 参考帧曝光中心的真值四边形（图像系），用于误差评估。
        mode : ``multi`` = 配准→平均→反卷积（默认）；``joint`` = 配准→多帧联合
               反卷积；``mean`` = 只做配准平均（对照，不做反卷积）。
        flow : True = 用 Farneback 稠密光流配准；False = 用角点相似变换配准。
        exposure_ratio : 曝光时间 / 帧间隔（把帧间位移折算成曝光内位移）。
        """
        cfg = self.cfg
        if not burst:
            return {"ok": False, "reason": "empty_burst"}
        imgs, dets, crops, truths = [], [], [], []
        for j, b in enumerate(burst):
            if "img" in b:
                imgs.append(np.asarray(b["img"]))
                dets.append(None if b.get("det") is None
                            else np.asarray(b["det"], float).reshape(4, 2))
                crops.append(tuple(b.get("crop", (0, 0, imgs[-1].shape[1],
                                                  imgs[-1].shape[0]))))
                truths.append(b.get("truth"))
                continue
            quads = [np.asarray(q, float).reshape(4, 2) for q in b["quads"]]
            truth_j = b.get("truth")
            r = render_motion_blur(quads, truth_j, margin=cfg.margin_px,
                                   noise_sigma=cfg.noise_sigma, idx=idx,
                                   rng=(np.random.default_rng(
                                       (int(rng.integers(0, 2 ** 31 - 1))
                                        + j * 7919) % (2 ** 32))
                                       if rng is not None else None))
            imgs.append(r["blur"])
            crops.append(r["crop"])
            truths.append(truth_j)
            dets.append(detect_plate_quad(r["blur"], cfg.min_area))
        n = len(burst)
        ref = n - 1
        if dets[ref] is None:
            for j in range(n - 1, -1, -1):
                if dets[j] is not None:
                    ref = j
                    break
            else:
                return {"ok": False, "reason": "no_detection_in_burst"}
        # 统一角点顺序（以参考帧的检出为基准，纯图像域信息）
        quad_ref = dets[ref]
        dets_img = []
        for j in range(n):
            if dets[j] is None:
                dets_img.append(None)
                continue
            dets[j] = order_quad(dets[j], quad_ref)
            dets_img.append(dets[j] + np.array([crops[j][0], crops[j][1]], float))
        # 各帧自身的运动模糊参数（由帧间位移估计：位移 ≈ 一个帧间隔内的运动，
        # 曝光内位移 ≈ 位移 × exposure_ratio）
        psf_params = []
        for j in range(n):
            if j + 1 < n:
                a, b = dets_img[j], dets_img[j + 1]
            else:
                a, b = dets_img[j - 1], dets_img[j]
            if a is None or b is None:
                psf_params.append((0.0, 0.0))
                continue
            d = b.mean(axis=0) - a.mean(axis=0)
            ln = float(np.hypot(d[0], d[1])) * float(max(exposure_ratio, 0.0))
            ln = float(min(max(ln, 0.0), 80.0))     # 上限 80 px，避免异常核
            ang = math.degrees(math.atan2(d[1], d[0]))
            psf_params.append((ln, ang))
        quads_for_reg = [d if d is not None else np.zeros((4, 2)) for d in dets]
        fus_mean = align_and_fuse(imgs, quads_for_reg, psf_params, ref=ref,
                                  nsr=cfg.nsr, mode="mean", flow=flow,
                                  reg=cfg.reg or "sim",
                                  max_scale_dev=float(max_scale_dev),
                                  max_resid_px=float(max_resid_px),
                                  quads_abs=dets_img, crops=crops)
        aligned = fus_mean["aligned"]
        mean_img = fus_mean["fused"]
        # 平均 PSF（各帧对齐到参考系后的核取平均）
        vecs = [(ln * math.cos(math.radians(ang)), ln * math.sin(math.radians(ang)))
                for ln, ang in psf_params]
        mx = float(np.mean([v[0] for v in vecs])) if vecs else 0.0
        my = float(np.mean([v[1] for v in vecs])) if vecs else 0.0
        psf_mean = motion_psf(float(np.hypot(mx, my)),
                              math.degrees(math.atan2(my, mx)))
        if mode == "multi_wiener":
            restored = np.clip(wiener_deconv(mean_img, psf_mean, cfg.nsr), 0, 255).astype(np.uint8)
        else:
            restored = np.clip(richardson_lucy(mean_img, psf_mean, cfg.rl_iters),
                               0, 255).astype(np.uint8)
        # 曝光内 dense flow 重建 → 时空反卷积（处理非平移拖尾）
        flow_info = None
        st_img = None
        if mode in ("st", "st_multi"):
            try:
                flow_info = estimate_intra_exposure_flow(imgs, crops, exposure_ratio, ref=ref)
                st_img = spacetime_deconv(imgs[ref], flow_info["flow"],
                                          samples=cfg.st_samples, iters=cfg.st_iters)
            except Exception:      # pragma: no cover
                flow_info, st_img = None, None
        joint = multi_frame_wiener(aligned, fus_mean["psfs_warped"], cfg.nsr)
        if mode == "mean":
            primary = mean_img
        elif mode == "joint":
            primary = joint
        elif mode == "st":
            primary = st_img if st_img is not None else restored
        elif mode == "st_multi":
            primary = (np.clip(spacetime_deconv(mean_img, flow_info["flow"],
                                               samples=cfg.st_samples,
                                               iters=cfg.st_iters), 0, 255).astype(np.uint8)
                       if st_img is not None else restored)
        else:
            primary = restored
        crop_ref = crops[ref]
        truth_crop = None
        if truth_quad is not None:
            truth_crop = np.asarray(truth_quad, float).reshape(4, 2) \
                - np.array([crop_ref[0], crop_ref[1]], float)
        off = np.array([crop_ref[0], crop_ref[1]], float)

        def _detect(img):
            prof = edge_profiles(img, truth_crop, half_width=10.0) \
                if truth_crop is not None else None
            q = detect_plate_quad(img, cfg.min_area, truth_crop, profiles=prof)
            return q, prof

        q_mean, _ = _detect(mean_img)
        q_rest, prof_rest = _detect(restored)
        q_joint, _ = _detect(joint)
        q_st, prof_st = (None, None)
        if st_img is not None:
            q_st, prof_st = _detect(st_img)
        out = {
            "ok": True,
            "mode": ("burst-" + mode) + ("-flow" if flow else "-quad"),
            "burst": n,
            "ref": ref,
            "found_mean": q_mean is not None,
            "found_fused": q_rest is not None,
            "found_joint": q_joint is not None,
            "rms_mean_px": None,
            "rms_fused_px": None,
            "rms_joint_px": None,
            "blur50_mean": _median_width(edge_profiles(mean_img, truth_crop, half_width=10.0),
                                         "w50") if truth_crop is not None else None,
            "blur50_fused": _median_width(prof_rest, "w50") if prof_rest else None,
            "found_st": q_st is not None,
            "rms_st_px": None,
            "blur50_st": _median_width(prof_st, "w50") if prof_st else None,
            "sharp_st": round(sharpness(st_img), 3) if st_img is not None else None,
            "flow_mean_len": (round(float(flow_info["stats"]["mean"]), 3)
                              if flow_info is not None else None),
            "flow_median_len": (round(float(flow_info["stats"]["median"]), 3)
                                 if flow_info is not None else None),
            "flow_max_len": (round(float(flow_info["stats"]["max"]), 3)
                             if flow_info is not None else None),
            "flow_p90_len": (round(float(flow_info["stats"]["p90"]), 3)
                             if flow_info is not None else None),
            "sharp_mean": round(sharpness(mean_img), 3),
            "sharp_fused": round(sharpness(restored), 3),
            "sharp_joint": round(sharpness(joint), 3),
            "regs": fus_mean["regs"],
            "burst_kept": len(fus_mean.get("kept", [])),
            "psf_params": [[round(float(a), 3), round(float(b), 2)] for a, b in psf_params],
            "crop": [int(crop_ref[0]), int(crop_ref[1]), int(crop_ref[2]), int(crop_ref[3])],
            "det_fused": None if q_rest is None
            else [[round(float(a), 2), round(float(b), 2)] for a, b in (q_rest + off)],
        }
        if truth_quad is not None:
            for key, q in (("rms_mean_px", q_mean), ("rms_fused_px", q_rest),
                           ("rms_joint_px", q_joint), ("rms_st_px", q_st)):
                e = quad_rms_error(None if q is None else (q + off), truth_quad)
                out[key] = None if e is None else round(e, 3)
        if want_images:
            out["img_fused"] = primary
            out["img_mean"] = mean_img
            out["img_joint"] = joint
            out["img_ref"] = imgs[ref]
            out["img_aligned"] = aligned
            if st_img is not None:
                out["img_st"] = st_img
            if flow_info is not None:
                out["flow"] = flow_info["flow"]
                out["flow_len"] = flow_info["length"]
        return out


# ---------------------------------------------------------------------------
# 9. 薄板样条（TPS）非刚性配准
# ---------------------------------------------------------------------------
def quad_control_points(quad: np.ndarray, n_edge: int = 4) -> np.ndarray:
    """四边形 → TPS 控制点（每条边上取 n_edge 个点，端点不重复）。

    顺序固定：边 0 的 n_edge 个点 → 边 1 → …，因此源/目标的对应关系天然已知
    （角点 + 边缘采样点一一对应）。
    """
    q = np.asarray(quad, np.float64).reshape(4, 2)
    pts = []
    for i in range(4):
        a, b = q[i], q[(i + 1) % 4]
        for k in range(int(n_edge)):
            t = float(k) / float(max(n_edge, 1))
            pts.append(a + (b - a) * t)
    return np.asarray(pts, np.float64)


def tps_fit(src_pts: np.ndarray, dst_pts: np.ndarray) -> dict:
    """拟合薄板样条（最小弯曲能），把 src 控制点映射到 dst 控制点。

    解 (n+3)×(n+3) 线性方程组：``[K P; Pᵀ 0][w; a] = [dst; 0]``，
    其中 ``K_ij = r² log r``、``P = [1, x, y]``。
    """
    src = np.asarray(src_pts, np.float64).reshape(-1, 2)
    dst = np.asarray(dst_pts, np.float64).reshape(-1, 2)
    n = len(src)
    if n < 3:
        raise ValueError("TPS 至少需要 3 个控制点")
    # 坐标归一化（像素坐标下 K=r²log r 会让矩阵严重病态）
    center = src.mean(axis=0)
    scale = float(np.sqrt(np.mean(np.sum((src - center) ** 2, axis=1)))) or 1.0
    sn = (src - center) / scale
    dn = (dst - center) / scale
    d = np.linalg.norm(sn[:, None, :] - sn[None, :, :], axis=2)
    K = np.where(d > 1e-12, d * d * np.log(np.maximum(d, 1e-12)), 0.0)
    P = np.hstack([np.ones((n, 1)), sn])
    L = np.zeros((n + 3, n + 3), np.float64)
    L[:n, :n] = K
    L[:n, n:] = P
    L[n:, :n] = P.T
    Y = np.zeros((n + 3, 2), np.float64)
    Y[:n] = dn
    # 边缘共线的控制点会让 K 接近奇异 → 加极小的岭正则（弯曲能先验），
    # 并用最小二乘（伪逆）求解，保证数值稳定
    ridge = 1e-6 * max(float(np.trace(K)) / max(n, 1), 1e-12)
    Lr = L.copy()
    Lr[:n, :n] += ridge * np.eye(n)
    sol, *_ = np.linalg.lstsq(Lr, Y, rcond=None)
    return {"src": sn, "w": sol[:n], "a": sol[n:],
            "center": center, "scale": scale, "ridge": ridge}


def tps_apply(fit: dict, pts: np.ndarray) -> np.ndarray:
    """按 TPS 映射任意点集。"""
    src = fit["src"]
    w = fit["w"]
    a = fit["a"]
    center = fit.get("center", np.zeros(2))
    scale = float(fit.get("scale", 1.0)) or 1.0
    p = (np.asarray(pts, np.float64).reshape(-1, 2) - center) / scale
    d = np.linalg.norm(p[:, None, :] - src[None, :, :], axis=2)
    U = np.where(d > 1e-12, d * d * np.log(np.maximum(d, 1e-12)), 0.0)
    out = a[0][None, :] + p @ a[1:3] + U @ w      # 仿射部分：a0 + x·a1 + y·a2
    return out * scale + center[None, :]


def tps_warp(img: np.ndarray, src_pts: np.ndarray, dst_pts: np.ndarray,
             out_wh=None, origin=None, src_origin=(0.0, 0.0),
             iters: int = 4, margin: int = 6, map_scale: float = 1.0) -> np.ndarray:
    """用 TPS 把 img 变形到目标控制点的位置（非刚性配准）。

    ``src_pts`` / ``dst_pts`` 都是**绝对图像坐标**；``origin`` = 输出画布在绝对
    坐标系中的原点，``src_origin`` = 输入图在绝对坐标系中的原点（重映射时需减去）。
    TPS 不可逆，这里用**牛顿迭代**求逆映射（雅可比解析给出，迭代 3–5 次即收敛）。
    """
    if cv2 is None:                              # pragma: no cover
        return img
    src = np.asarray(src_pts, np.float64).reshape(-1, 2)
    dst = np.asarray(dst_pts, np.float64).reshape(-1, 2)
    fit = tps_fit(src, dst)
    if origin is None:
        x0 = int(np.floor(dst[:, 0].min())) - margin
        y0 = int(np.floor(dst[:, 1].min())) - margin
    else:
        x0, y0 = int(origin[0]), int(origin[1])
    if out_wh is None:
        x1 = int(np.ceil(dst[:, 0].max())) + margin
        y1 = int(np.ceil(dst[:, 1].max())) + margin
        out_wh = (max(4, x1 - x0), max(4, y1 - y0))
    w, h = int(out_wh[0]), int(out_wh[1])
    ms = float(max(map_scale, 0.05))
    mw = max(4, int(round(w * ms)))
    mh = max(4, int(round(h * ms)))
    gx, gy = np.meshgrid(np.arange(mw, dtype=np.float64) / ms,
                         np.arange(mh, dtype=np.float64) / ms)
    grid = np.stack([(gx.ravel() + x0), (gy.ravel() + y0)], axis=1)
    grid_n = (grid - fit.get("center", np.zeros(2))[None, :]) \
        / (float(fit.get("scale", 1.0)) or 1.0)
    x = grid_n.copy()
    src_n = fit["src"]
    wts = fit["w"]
    aff = fit["a"][1:3]
    ctr = fit.get("center", np.zeros(2))
    scl = float(fit.get("scale", 1.0)) or 1.0
    x = (x - ctr[None, :]) / scl          # 归一化空间（与 fit 的约定一致）
    for _ in range(max(1, int(iters))):
        # T(x) 与其雅可比 J = Aᵀ + Σ w_i (2 ln r_i + 1) (x-p_i)ᵀ
        d = x[:, None, :] - src_n[None, :, :]
        r = np.linalg.norm(d, axis=2)
        safe = np.maximum(r, 1e-12)
        U = np.where(r > 1e-12, safe * safe * np.log(safe), 0.0)
        tx = fit["a"][0][None, :] + x @ aff + U @ wts
        coef = np.where(r > 1e-12, 2.0 * np.log(safe) + 1.0, 0.0)
        # 仿射部分 T_aff = a0 + x·A ⇒ 其雅可比为 Aᵀ
        J = np.broadcast_to(aff.T, (len(x), 2, 2)).copy()
        J += np.einsum("ni,ik,nij->nkj", coef, wts, d)
        res = grid_n - tx
        # 2×2 批量求逆（比 np.linalg.solve 快很多）
        det = J[:, 0, 0] * J[:, 1, 1] - J[:, 0, 1] * J[:, 1, 0]
        det = np.where(np.abs(det) < 1e-12, 1e-12, det)
        dx = (J[:, 1, 1] * res[:, 0] - J[:, 0, 1] * res[:, 1]) / det
        dy = (-J[:, 1, 0] * res[:, 0] + J[:, 0, 0] * res[:, 1]) / det
        x = x + np.stack([dx, dy], axis=1)
    x_abs = x * scl + ctr[None, :] - np.asarray(src_origin, float)[None, :]
    mx = x_abs[:, 0].reshape(mh, mw).astype(np.float32)
    my = x_abs[:, 1].reshape(mh, mw).astype(np.float32)
    if (mh, mw) != (h, w):
        mx = cv2.resize(mx, (w, h), interpolation=cv2.INTER_LINEAR)
        my = cv2.resize(my, (w, h), interpolation=cv2.INTER_LINEAR)
    return cv2.remap(np.asarray(img), mx, my, cv2.INTER_LINEAR,
                     borderMode=cv2.BORDER_REPLICATE)


# ---------------------------------------------------------------------------
# 9b. 跟踪先验驱动的仿射轨迹时空反卷积（单帧；支持均匀/编码曝光）
# ---------------------------------------------------------------------------
def affine_from_quads(q_from: np.ndarray, q_to: np.ndarray) -> tuple:
    """由两组对应角点估仿射变换 ``x_to = A @ x_from + b``（最小二乘）。"""
    f = np.asarray(q_from, np.float64).reshape(4, 2)
    t = np.asarray(q_to, np.float64).reshape(4, 2)
    X = np.hstack([f, np.ones((4, 1), np.float64)])
    M, *_ = np.linalg.lstsq(X, t, rcond=None)
    A = M[:2].T.copy()
    b = M[2].copy()
    if abs(float(np.linalg.det(A))) < 1e-6:
        raise ValueError("仿射变换退化")
    return A, b


def prior_flow_from_quads(q_start: np.ndarray, q_center: np.ndarray, q_end: np.ndarray,
                          h: int, w: int, origin=(0.0, 0.0)) -> np.ndarray:
    """从曝光首/中/末三个四边形构造曝光内**空间变化位移场** (h,w,2)。

    对中心时刻的每个像素 x，先由中心→首/末的仿射映射求逆像
    ``Φ_s(x)=A_s^{-1}(x-b_s)``，则完整曝光内位移场
    ``d(x)=Φ_start(x)-Φ_end(x)``。它比全局线状 PSF 多描述了旋转/缩放
    （靶板不同部位的位移方向不同），可用于流场加权时空反卷积。
    """
    ox, oy = float(origin[0]), float(origin[1])
    gx, gy = np.meshgrid(np.arange(int(w), dtype=np.float64) + ox,
                         np.arange(int(h), dtype=np.float64) + oy)
    pts = np.stack([gx.ravel(), gy.ravel()], axis=1)

    def inv(qs):
        A, b = affine_from_quads(q_center, qs)
        return (pts - b) @ np.linalg.inv(A).T

    p0 = inv(q_start)
    p1 = inv(q_end)
    return (p0 - p1).reshape(int(h), int(w), 2).astype(np.float32)


def trajectory_spacetime_deconv(img: np.ndarray, q_center: np.ndarray,
                                quads_times: Sequence[np.ndarray],
                                weights: Optional[Sequence[float]] = None,
                                iters: int = 8,
                                origin=(0.0, 0.0)) -> np.ndarray:
    """**仿射轨迹时空 Richardson-Lucy**（跟踪先验/单帧、支持编码曝光）。

    成像模型：曝光窗内每个时刻 s 的瞬时图是清晰中心图的仿射变形
    ``I_s(x) = S(Φ_s(x))``，``Φ_s = T_s^{-1}``，``T_s`` 为中心四边形到时刻 s
    四边形的仿射映射。观测 ``y(x)=Σ_k w_k S(Φ_k(x))``（编码曝光只对开窗求和）。
    用 RL 迭代求 S：正向按 Φ 采样、伴随按 T 采样并乘 ``|det A_k|`` 做雅可比修正。

    与全局线状 PSF 的区别：允许每个像素位移方向/大小不同（旋转/缩放/透视），
    因此旋转靶机的拖尾不再被近似成单一方向的直线；与通用 Farneback 流场
    的区别：位移场来自跟踪先验（少量四边形），无光流噪声。
    """
    if cv2 is None:                              # pragma: no cover
        return np.asarray(img, np.float64)
    qs = [np.asarray(q, np.float64).reshape(4, 2) for q in quads_times]
    if not qs:
        raise ValueError("quads_times 为空")
    if weights is None:
        ws = np.ones(len(qs), np.float64)
    else:
        ws = np.asarray(weights, np.float64).reshape(-1)
        if ws.size != len(qs):
            raise ValueError("weights 长度需与 quads_times 一致")
    keep = ws > 0
    if not np.any(keep):
        raise ValueError("至少需要一个正权重时刻")
    qs = [q for q, k in zip(qs, keep) if k]
    ws = ws[keep]
    ws = ws / float(ws.sum())

    x = np.asarray(img, np.float64)
    scale = 255.0 if (x.size and float(np.max(x)) > 1.5) else 1.0
    x = x / scale
    if x.ndim == 2:
        x = x[:, :, None]
    H, W = x.shape[:2]
    C = x.shape[2]
    ox, oy = float(origin[0]), float(origin[1])
    gx, gy = np.meshgrid(np.arange(W, dtype=np.float64) + ox,
                         np.arange(H, dtype=np.float64) + oy)
    pts = np.stack([gx.ravel(), gy.ravel()], axis=1)
    qc = np.asarray(q_center, np.float64).reshape(4, 2)
    maps = []
    for qt in qs:
        A, b = affine_from_quads(qc, qt)
        Ai = np.linalg.inv(A)
        # 正向：中心像素 x → 时刻 s 图的采样坐标 Φ_s(x)=A^{-1}(x-b)
        phi = ((pts - b) @ Ai.T - np.array([ox, oy], float)).reshape(H, W, 2)
        # 伴随：x 时刻图坐标 → 中心坐标 T_s(x)=A x + b
        T = (pts @ A.T + b - np.array([ox, oy], float)).reshape(H, W, 2)
        maps.append((phi.astype(np.float32), T.astype(np.float32),
                     abs(float(np.linalg.det(A)))))
    est = np.clip(x.copy(), 1e-3, None)
    for _ in range(max(1, int(iters))):
        model = np.zeros_like(est)
        for (phi, T, detT), wk in zip(maps, ws):
            for c in range(C):
                model[:, :, c] += float(wk) * cv2.remap(
                    est[:, :, c], phi[:, :, 0], phi[:, :, 1], cv2.INTER_LINEAR,
                    borderMode=cv2.BORDER_REPLICATE)
        ratio = x / np.maximum(model, 1e-6)
        adj = np.zeros_like(est)
        for (phi, T, detT), wk in zip(maps, ws):
            for c in range(C):
                adj[:, :, c] += float(wk) * detT * cv2.remap(
                    ratio[:, :, c], T[:, :, 0], T[:, :, 1], cv2.INTER_LINEAR,
                    borderMode=cv2.BORDER_REPLICATE)
        est = np.clip(est * adj, 0.0, 1.0)
    return est * scale


# ---------------------------------------------------------------------------
# 10. 曝光内 dense flow 重建 + 时空反卷积
# ---------------------------------------------------------------------------
def estimate_burst_flow(frames: list, exposure_ratio: float = 0.9,
                        ref: int = -1) -> dict:
    """用 burst 的**帧间光流**重建"曝光内"的稠密运动场。

    原理：曝光内的运动 ≈ 帧间运动 × (曝光 / 帧间隔)。把相邻帧的光流沿 burst
    累加到参考帧，再乘以曝光占比，就得到曝光窗口内的像素级位移场。

    Returns
    -------
    dict: ``flow`` (H, W, 2) 曝光内位移 px、``length`` (H, W) 位移长度 px、
    ``angle`` (H, W) 位移方向（度）、``raw`` 帧间位移场。
    """
    n = len(frames)
    if n < 2:
        raise ValueError("至少需要 2 帧")
    ref = ref % n
    base = np.asarray(frames[ref])
    h, w = base.shape[:2]
    if cv2 is None:                              # pragma: no cover
        return {"flow": np.zeros((h, w, 2)), "length": np.zeros((h, w)),
                "angle": np.zeros((h, w)), "raw": np.zeros((h, w, 2))}
    gref = cv2.cvtColor(base, cv2.COLOR_BGR2GRAY)
    raw = np.zeros((h, w, 2), np.float32)
    for j in range(n):
        if j == ref:
            continue
        gj = cv2.cvtColor(np.asarray(frames[j]), cv2.COLOR_BGR2GRAY)
        fl = cv2.calcOpticalFlowFarneback(gj, gref, None, 0.5, 3, 21, 3, 5, 1.2, 0)
        raw += fl
    raw /= max(n - 1, 1)
    flow = raw * float(max(exposure_ratio, 0.0))
    length = np.linalg.norm(flow, axis=2)
    angle = np.degrees(np.arctan2(flow[..., 1], flow[..., 0]))
    return {"flow": flow, "length": length, "angle": angle, "raw": raw}


def estimate_intra_exposure_flow(frames: list, crops: list, exposure_ratio: float = 0.9,
                                 ref: int = -1) -> dict:
    """**曝光内 dense flow 重建**：由 burst 的帧间光流推算曝光窗口内的像素级运动。

    做法：把各帧的裁剪图按其**绝对位置**贴到同一张画布（画布只比参考帧大一圈，
    以控制 Farneback 的开销）→ 在画布上求帧间光流 → 取平均帧间位移 → 乘以
    曝光/帧间隔 → 得到**曝光内**位移场（已裁回参考帧的坐标系）。

    Returns
    -------
    dict: ``flow`` (H, W, 2)、``length``、``angle``、``canvas``（画布尺寸）
    """
    n = len(frames)
    ref = ref % n
    rx0, ry0, rw, rh = [int(v) for v in crops[ref]]
    offs = []
    for j in range(n):
        x0, y0, w, h = [int(v) for v in crops[j]]
        offs.append(((x0 + w / 2.0) - (rx0 + rw / 2.0),
                     (y0 + h / 2.0) - (ry0 + rh / 2.0)))
    m = int(np.ceil(max(max(abs(o[0]), abs(o[1])) for o in offs))) + 3
    ox0, oy0 = rx0 - m, ry0 - m
    ow, oh = rw + 2 * m, rh + 2 * m
    canvas = []
    for j in range(n):
        c = np.zeros((oh, ow, 3), np.uint8)
        x0, y0, w, h = [int(v) for v in crops[j]]
        px, py = x0 - ox0, y0 - oy0
        hh = min(h, oh - py)
        ww = min(w, ow - px)
        if hh > 0 and ww > 0:
            c[py:py + hh, px:px + ww] = frames[j][:hh, :ww]
        canvas.append(c)
    if cv2 is None:                              # pragma: no cover
        z = np.zeros((rh, rw, 2), np.float32)
        return {"flow": z, "length": np.zeros((rh, rw)), "angle": np.zeros((rh, rw)),
                "canvas": (ow, oh)}
    gref = cv2.cvtColor(canvas[ref], cv2.COLOR_BGR2GRAY)
    acc = np.zeros((oh, ow, 2), np.float32)
    cnt = 0
    for j in range(n):
        if j == ref:
            continue
        gj = cv2.cvtColor(canvas[j], cv2.COLOR_BGR2GRAY)
        fl = cv2.calcOpticalFlowFarneback(gj, gref, None, 0.5, 3, 21, 3, 5, 1.2, 0)
        acc += fl
        cnt += 1
    if cnt:
        acc /= cnt
    acc *= float(max(exposure_ratio, 0.0))
    fx0, fy0 = rx0 - ox0, ry0 - oy0
    flow = acc[fy0:fy0 + rh, fx0:fx0 + rw].copy()
    # Farneback 在无纹理（纯背景）区域的流场是噪声 → 幅值限幅
    max_len = float(max(6.0 * max(exposure_ratio, 0.0) * 8.0, 12.0))
    mag = np.linalg.norm(flow, axis=2)
    over = mag > max_len
    if np.any(over):
        flow[over] *= (max_len / mag[over])[:, None]
    length = np.linalg.norm(flow, axis=2)
    angle = np.degrees(np.arctan2(flow[..., 1], flow[..., 0]))
    # 统计只用"目标区域"（参考帧的红色显著像素），避免背景噪声拉偏
    ref_img = np.asarray(frames[ref])
    if ref_img.ndim == 3:
        red = _redness(ref_img)
        fg = red > 40
    else:
        fg = np.ones(ref_img.shape[:2], bool)
    if fg.sum() < 8:
        fg = np.ones_like(fg)
    sel_len = length[fg]
    stats = {"mean": float(np.mean(sel_len)), "median": float(np.median(sel_len)),
             "max": float(np.max(sel_len)), "p90": float(np.percentile(sel_len, 90))}
    return {"flow": flow, "length": length, "angle": angle, "canvas": (ow, oh),
            "canvas_origin": (ox0, oy0), "stats": stats}


def spacetime_deconv(img: np.ndarray, flow: np.ndarray, samples: int = 5,
                     iters: int = 4, keep_dark: bool = True) -> np.ndarray:
    """**时空反卷积**：按重建出的曝光内稠密运动场，把拖尾沿轨迹拆开。

    成像模型：``y(x) = (1/T)∫ S(x − v(x)·τ)dτ``，其中 ``v(x)`` 是曝光内位移场。
    用 Richardson-Lucy 迭代求解 ``S``：正向算子按流场回溯采样，伴随算子按流场
    前向采样。适用于**非平移**的拖尾（旋转靶机的形状渐变）。
    """
    if cv2 is None:                              # pragma: no cover
        return img
    x = np.asarray(img, np.float64)
    scale = 255.0 if float(np.nanmax(x) if x.size else 0.0) > 1.5 else 1.0
    x = x / scale
    if x.ndim == 2:
        x = x[:, :, None]
    H, W = x.shape[:2]
    C = x.shape[2]
    gx, gy = np.meshgrid(np.arange(W, dtype=np.float32),
                         np.arange(H, dtype=np.float32))
    taus = np.linspace(-0.5, 0.5, max(int(samples), 2))
    est = np.clip(x.copy(), 1e-3, None)
    fx = np.asarray(flow, np.float32)[..., 0]
    fy = np.asarray(flow, np.float32)[..., 1]
    for _ in range(max(1, int(iters))):
        model = np.zeros_like(est)
        for tk in taus:
            mx = gx - fx * float(tk)
            my = gy - fy * float(tk)
            for c in range(C):
                model[:, :, c] += cv2.remap(est[:, :, c], mx, my, cv2.INTER_LINEAR,
                                            borderMode=cv2.BORDER_REPLICATE)
        model /= len(taus)
        ratio = np.zeros_like(est)
        for tk in taus:
            mx = gx + fx * float(tk)
            my = gy + fy * float(tk)
            for c in range(C):
                ratio[:, :, c] += cv2.remap((x[:, :, c] / np.maximum(model[:, :, c], 1e-6)),
                                            mx, my, cv2.INTER_LINEAR,
                                            borderMode=cv2.BORDER_REPLICATE)
        ratio /= len(taus)
        est = np.clip(est * ratio, 0.0, 1.0)
    out = est * scale
    if not keep_dark:
        out = np.clip(out, 0, 255)
    return np.clip(out, 0, 255).astype(np.uint8)

#!/usr/bin/env python3
"""实时自瞄跟随：相机流 + 检测框 + 可选 yaw 串口跟随。

- 纯检测（每帧 PnP），不做提前量预测；快速目标用 --fast（短曝光 + ROI）改善。
- 不发 fire；pitch 由遥控器控制（v1.3 固件）。
- 录制（--record）时按**实测控制环帧率**写视频；--trace 写逐帧 JSONL
  （契约见 docs/plan/SESSION_PIPELINE_CONTRACT.md §3，首行 meta，之后每帧一行）。
"""
from __future__ import annotations
import argparse, datetime, hashlib, json, math, os, queue, subprocess, sys, threading, time, traceback
import cv2
import yaml

from .camera import DahengCamera, SyntheticCamera, VideoCamera, OpenCVCamera
from .detector import OnnxDetector, ThresholdDetector, maybe_wrap_detector
from .pnp import PnPSolver
from .serial_link import SerialLink
from .yaw_filter import YawSmoother, KalmanSmoother
from .command_tx import CommandSender
from .target_lock import TargetLock
from .types import Frame, Detection

_AA_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TRACE_V = 1
RECORD_FPS_MIN = 5.0
RECORD_FPS_MAX = 120.0
# __main__ 兜底写 FATAL 位置（--log 定制时跟随定制路径，默认仍是旧行为）
_ACTIVE_LOG_PATH = "~/live_follow_detail.log"


def _map_det(det, ox, oy):
    x, y, w, h = det.bbox
    corners = det.corners + [ox, oy] if det.corners is not None else None
    return Detection((x + ox, y + oy, w, h), det.conf, det.cls, corners, det.stamp,
                     color=getattr(det, "color", "unknown"),
                     num=getattr(det, "num", "unknown"))


def _num(v, nd=None):
    """转 float；非法/NaN/inf → None（JSON 里是 null，不是 "None" 字符串）。"""
    if v is None:
        return None
    try:
        f = float(v)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(f):
        return None
    return round(f, nd) if nd is not None else f


def _int(v):
    if v is None:
        return None
    try:
        f = float(v)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(f):
        return None
    return int(round(f))


def _wrap180(a):
    return (a + 180.0) % 360.0 - 180.0


def _sha256_file(path):
    try:
        h = hashlib.sha256()
        with open(path, "rb") as fh:
            for chunk in iter(lambda: fh.read(1 << 20), b""):
                h.update(chunk)
        return h.hexdigest()
    except Exception:
        return None


def _git_rev(root):
    try:
        p = subprocess.run(["git", "-C", root, "rev-parse", "--short", "HEAD"],
                           capture_output=True, text=True, timeout=3)
        rev = (p.stdout or "").strip()
        return rev if p.returncode == 0 and rev else None
    except Exception:
        return None


def _ascii(s):
    """cv2.putText 只能画 ASCII；中文会变成问号。"""
    return str(s).encode("ascii", "replace").decode("ascii")


def _wall_clock(wall):
    lt = time.localtime(wall)
    return time.strftime("%H:%M:%S", lt) + f".{int((wall % 1.0) * 1000):03d}"


class TraceWriter:
    """契约 §3 逐帧 JSONL：首行 meta，之后 frame 行。

    meta 延迟到第一条 frame 前落盘，这样 record_fps_used（实测帧率）已经确定；
    即使一帧都没跑完，close() 也会补写 meta（异常退出也尽量留 trace）。
    """

    def __init__(self, path, meta):
        self.path = path
        self.meta = dict(meta)
        self.fh = None
        self.n_frames = 0

    def _open(self):
        if self.fh is not None or not self.path:
            return
        d = os.path.dirname(os.path.abspath(self.path))
        if d:
            os.makedirs(d, exist_ok=True)
        self.fh = open(self.path, "w", encoding="utf-8", buffering=1 << 16)  # 64KB 缓冲：避免每帧 flush syscall 拖慢 60fps 环；frame() 每 16 行 flush
        self.fh.write(json.dumps({"type": "meta", **self.meta}, ensure_ascii=False,
                                 default=str) + "\n")
        self.fh.flush()

    def set_record_fps(self, used, mode=None):
        self.meta["record_fps_used"] = _num(used, 3)
        if mode:
            self.meta["record_fps_mode"] = mode

    def frame(self, row):
        self._open()
        if self.fh is None:
            return
        self.fh.write(json.dumps(row, ensure_ascii=False, default=str) + "\n")
        self.n_frames += 1
        if (self.n_frames & 15) == 0:
            self.fh.flush()

    def flush(self):
        if self.fh is not None:
            try:
                self.fh.flush()
            except Exception:
                pass

    def close(self):
        if self.fh is None:
            try:
                self._open()          # 零帧也留 meta
            except Exception:
                pass
        if self.fh is not None:
            try:
                self.fh.flush()
            except Exception:
                pass
            try:
                self.fh.close()
            except Exception:
                pass
            self.fh = None

    def rewrite_meta(self):
        """用 self.meta 重写首行（结束时实测 fps 校正用）；失败保持原文件。"""
        if not self.path or not os.path.isfile(self.path):
            return False
        try:
            with open(self.path, encoding="utf-8") as fh:
                lines = fh.readlines()
            if not lines:
                return False
            lines[0] = json.dumps({"type": "meta", **self.meta}, ensure_ascii=False,
                                  default=str) + "\n"
            tmp = self.path + ".tmp"
            with open(tmp, "w", encoding="utf-8") as fh:
                fh.writelines(lines)
            os.replace(tmp, self.path)
            return True
        except Exception:
            return False


def _build_trace_meta(a, cfg, argv_list, started_wall, started_iso, actual_fps):
    cam_cfg = cfg.get("camera", {}) or {}
    intr = cfg.get("intrinsics", {}) or {}
    armor = cfg.get("armor", {}) or {}
    ball = cfg.get("ballistics", {}) or {}
    ser_cfg = cfg.get("serial", {}) or {}
    profile = a.profile or os.environ.get("AA_PROFILE", "") or ""
    return {
        "trace_v": TRACE_V,
        "session_id": a.session_id or None,
        "started_wall": _num(started_wall, 3),
        "started_iso": started_iso,
        "argv": argv_list,
        "config": a.config,
        "config_sha256": _sha256_file(a.config) if os.path.exists(a.config) else None,
        "source": a.source,
        "profile": profile or None,
        "camera": {
            "width": _int(cam_cfg.get("width")),
            "height": _int(cam_cfg.get("height")),
            "offset_x": _int(cam_cfg.get("offset_x", 0)),
            "offset_y": _int(cam_cfg.get("offset_y", 0)),
            "exposure_us": _num(cam_cfg.get("exposure_us")),
            "gain": _num(cam_cfg.get("gain")),
            "fps_requested": _num(cam_cfg.get("fps", 0)),
            "fps_actual": _num(actual_fps, 3),
        },
        "intrinsics": {k: _num(intr.get(k)) for k in ("fx", "fy", "cx", "cy",
                                                      "k1", "k2", "p1", "p2")},
        "armor": {"width_m": _num(armor.get("width")), "height_m": _num(armor.get("height"))},
        "ballistics": {k: _num(ball.get(k)) for k in ("v0", "k_drag", "g",
                                                      "launch_delay_s", "pre_fire_s")},
        # 链路角度编码口径：plot_session/live_timeline 据此判断 trace 内 pitch 是否已按
        # C 板 deg×1000→rad×1e-4 还原（state_pitch_scale=1/5.72958），避免出图把旧协议
        # 放大 5.73× 的反馈误画成稳态误差。trace 记录的 state_pitch/tx_pitch 为换算后角度。
        "link": {
            "angle_unit": ser_cfg.get("angle_unit", "rad"),
            "angle_mode": ser_cfg.get("angle_mode", "delta"),
            "state_pitch_scale": _num(ser_cfg.get("state_pitch_scale", 1.0)),
            "pitch_tx_scale": _num(ser_cfg.get("pitch_tx_scale", 1.0)),
            "double_send": bool(ser_cfg.get("double_send", False)),
        },
        "git_rev": _git_rev(_AA_ROOT) or os.environ.get("AA_GIT_REV") or None,
        "record_fps_mode": "fixed" if a.record_fps > 0 else "measured",
        "record_fps_used": _num(a.record_fps, 3) if a.record_fps > 0 else None,
    }


_REC_OVERLAY_SCALE = 0.42


def _draw_recording_overlay(img, session_id, video_frame, t_s, wall, mode, ndets,
                            lock_id, lat_ms, exp_us, mean, fps, lock_bbox=None):
    """烧录契约 §5 要求的录制 overlay（**只用 ASCII**）；不遮挡中心十字与锁定框。"""
    sid = _ascii(session_id or "no-session")
    lock_s = f"T{lock_id}" if lock_id is not None else "NONE"
    lat_s = f"{lat_ms:.1f}ms" if lat_ms is not None else "null"
    exp_s = f"{int(round(exp_us))}us" if exp_us is not None else "null"
    mean_s = f"{mean:.0f}" if mean is not None else "null"
    fps_s = f"{fps:.1f}" if fps is not None else "null"
    lines = [
        f"SESSION {sid}",
        f"#{video_frame} t={t_s:.2f}s {_wall_clock(wall)}",
        f"{mode} dets={ndets} lock={lock_s} lat={lat_s}",
        f"exp={exp_s} mean={mean_s} fps={fps_s}",
    ]
    H, W = img.shape[:2]
    scale, thick = _REC_OVERLAY_SCALE, 1
    (tw, th), _ = cv2.getTextSize(max(lines, key=len), cv2.FONT_HERSHEY_SIMPLEX, scale, thick)
    bw = int(tw) + 12
    bh = int(th) * len(lines) + 8 * (len(lines) - 1) + 12
    cand = [(6, 6), (W - bw - 6, 6), (6, H - bh - 44), (W - bw - 6, H - bh - 44)]
    cx0, cy0 = W // 2 - 18, H // 2 - 18
    cx1, cy1 = cx0 + 36, cy0 + 36

    def _rect_hits(x, y):
        x1, y1 = x + bw, y + bh
        if not (x1 < 0 or y1 < 0 or x > W or y > H):
            if lock_bbox is not None:
                lx, ly, lw, lh = [float(v) for v in lock_bbox[:4]]
                if not (x1 < lx or x > lx + lw or y1 < ly or y > ly + lh):
                    return True
            if not (x1 < cx0 or x > cx1 or y1 < cy0 or y > cy1):
                return True
        return False

    ox, oy = cand[0]
    for c in cand:
        if 0 <= c[0] and 0 <= c[1] and not _rect_hits(c[0], c[1]):
            ox, oy = c
            break
    ov = img.copy()
    cv2.rectangle(ov, (ox - 2, oy - 2), (ox + bw, oy + bh), (0, 0, 0), -1)
    cv2.addWeighted(ov, 0.45, img, 0.55, 0, img)
    for i, line in enumerate(lines):
        cv2.putText(img, line, (ox + 4, oy + 11 + i * (int(th) + 8)),
                    cv2.FONT_HERSHEY_SIMPLEX, scale, (235, 235, 235), thick, cv2.LINE_AA)


def _rewrite_video_fps(path, fps):
    """把已录视频按新 fps 重新封装（cv2 解码+编码，无 ffmpeg 依赖）。

    录制帧率只能在建 writer 时确定；若启动 1 s 的实测值与全程平均偏差较大
    （机器负载波动），结束时用它把容器 fps 校正为「全程帧数 / wall 跨度」，
    保证契约 §7.2 的「视频时长 vs wall 跨度 ≤5%」稳定成立。
    """
    tmp = path + ".reencode.mp4"
    cap = None
    vw = None
    try:
        cap = cv2.VideoCapture(path)
        if not cap.isOpened():
            return False
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
        if w <= 0 or h <= 0:
            return False
        vw = cv2.VideoWriter(tmp, cv2.VideoWriter_fourcc(*"mp4v"), float(fps), (w, h))
        if not vw.isOpened():
            return False
        n = 0
        while True:
            ok, img = cap.read()
            if not ok:
                break
            vw.write(img)
            n += 1
        vw.release()
        vw = None
        cap.release()
        cap = None
        if n <= 0:
            return False
        os.replace(tmp, path)
        return True
    except Exception:
        return False
    finally:
        try:
            if cap is not None:
                cap.release()
        except Exception:
            pass
        try:
            if vw is not None:
                vw.release()
        except Exception:
            pass
        if os.path.exists(tmp):
            try:
                os.remove(tmp)
            except Exception:
                pass


def _container_fps(fps):
    """mp4v/mpeg4 的 timebase 分母上限 65535：fps 精度取 2 位小数，
    使 1/fps 的分母（≤100 的约分后分子）必然 ≤12000，不会被 FFmpeg 拒绝。"""
    try:
        return max(0.01, round(float(fps), 2))
    except (TypeError, ValueError):
        return 0.01


def _new_writer(path, fps, size):
    d = os.path.dirname(os.path.abspath(path))
    if d:
        os.makedirs(d, exist_ok=True)
    w = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"), _container_fps(fps), size)
    if not w.isOpened():
        raise RuntimeError(f"cannot open video writer: {path}")
    return w


class AsyncVideoWriter:
    """后台线程写 mp4v：编码不阻塞控制环，保证「视频时长 ≈ 实测控制环耗时」。

    同步写 640×640 mp4v 每帧约 2–3 ms；合成相机循环仅 ~12 ms/帧时会把实测帧率
    从 85 fps 拖到 75 fps，video = frames/fps 会比实际录制时长短 10%（契约要求 ≤5%）。
    write() 只入队，release() 等在 finally 里排空并释放。
    """

    def __init__(self, path, fps, size):
        self.path = path
        self.fps = _container_fps(fps)
        self.size = tuple(int(v) for v in size)
        self.err = None
        self.written = 0
        self._q = queue.Queue()
        self._cap = None
        self._th = threading.Thread(target=self._run, name="video-writer", daemon=True)
        self._th.start()

    def _run(self):
        try:
            self._cap = _new_writer(self.path, self.fps, self.size)
        except Exception as e:          # 打不开 writer：标记错误并停止消费
            self.err = e
            return
        while True:
            img = self._q.get()
            if img is None:
                break
            try:
                self._cap.write(img)
                self.written += 1
            except Exception as e:
                self.err = e
                break
        try:
            self._cap.release()
        except Exception:
            pass

    def write(self, img):
        if self.err is not None:
            raise RuntimeError(f"video writer failed: {self.err}")
        self._q.put(img)

    def release(self):
        self._q.put(None)
        self._th.join(timeout=30)
        if self.err is not None:
            raise RuntimeError(f"video writer failed: {self.err}")


def main(argv=None):
    ap = argparse.ArgumentParser("live_follow")
    ap.add_argument("--config", default="config/competition_live.yaml")
    ap.add_argument("--source", default="daheng", help="daheng|synthetic|video:<path>|opencv:<idx>")
    ap.add_argument("--detector", default="", help="onnx|threshold（默认按配置）")
    ap.add_argument("--onnx-threads", type=int, default=0,
                    help="ONNX Runtime intra_op_num_threads（0=ORT 默认；4 vCPU VM 建议 2–4）")
    ap.add_argument("--detector-device", default="",
                    help="ONNX Runtime 执行设备：cpu|cuda|trt（默认取配置 detector.device，缺省 cpu；不支持时自动回退 CPU）")
    ap.add_argument("--serial", action="store_true", help="发送 yaw 目标（不发 fire）")
    ap.add_argument("--fast", action="store_true", help="快速目标：短曝光 + ROI 跟踪")
    ap.add_argument("--exposure", type=float, default=0.0, help="曝光 us（覆盖配置）")
    ap.add_argument("--gain", type=float, default=0.0, help="增益（覆盖配置，最大 16）")
    ap.add_argument("--no-roi", action="store_true", help="关闭 ROI 跟踪")
    ap.add_argument("--live-deblur", dest="live_deblur", choices=("off", "refine", "deblur"),
                    default="", help="覆盖 detector.live_deblur：off|refine(仅角点精修)|deblur(ROI 去模糊+精修)")
    ap.add_argument("--adaptive-exposure", action="store_true", help="按画面亮度自动升降曝光")
    ap.add_argument("--no-adaptive", action="store_true", help="fast 模式也关闭自适应曝光")
    ap.add_argument("--exposure-min", type=float, default=15000.0)
    ap.add_argument("--exposure-max", type=float, default=80000.0)
    ap.add_argument("--target-mean", type=float, default=110.0, help="自适应曝光目标亮度")
    ap.add_argument("--exposure-calib", dest="exposure_calib", action="store_true", default=None,
                    help="启动前自动调曝光一次（真机大恒）：画面平均亮度迭代到 --target-mean 后固定")
    ap.add_argument("--no-exposure-calib", dest="exposure_calib", action="store_false", default=None,
                    help="关闭启动前自动调曝光（沿用固定曝光）")
    ap.add_argument("--exposure-calib-min", type=float, default=2000.0,
                    help="启动前调曝光下限 us（默认 2000）")
    ap.add_argument("--exposure-calib-max", type=float, default=80000.0,
                    help="启动前调曝光上限 us（默认 80000）")
    ap.add_argument("--exposure-calib-tol", type=float, default=10.0,
                    help="启动前调曝光亮度容差（默认 ±10）")
    ap.add_argument("--fps", type=float, default=0.0, help="相机目标帧率（曝光需 <=1e6/fps，否则物理上限更低）")
    ap.add_argument("--lead-ms", type=float, default=60.0,
                    help="yaw 前馈下限 ms；实际 lead=max(下限, 曝光中点→检测完成 age + --link-delay-ms)")
    ap.add_argument("--pitch-lead-ms", type=float, default=40.0)
    ap.add_argument("--link-delay-ms", type=float, default=10.0,
                    help="指令生效残余延迟 ms（串口发送+固件100Hz周期+读出/传输），计入 lead")
    ap.add_argument("--hold-ms", type=float, default=250.0,
                    help="丢目标后保持最后指令的最长时间 ms（须<300ms固件看门狗；0=关闭）")
    ap.add_argument("--no-smooth", action="store_true", help="关闭 yaw 平滑（默认开启）")
    ap.add_argument("--smooth-alpha", type=float, default=0.35)
    ap.add_argument("--smooth-beta", type=float, default=0.08)
    ap.add_argument("--rate-gate", type=float, default=5.0,
                    help="lead_rate_gate_dps：角速度低于该值不加 lead（°/s，见 REAL_FOLLOW_PARETO_PARAMS）")
    ap.add_argument("--filter", choices=("kf", "ab"), default="kf",
                    help="目标角平滑器：kf=CV 卡尔曼（默认）；ab=旧 alpha-beta")
    ap.add_argument("--kf-q", type=float, default=250.0,
                    help="KF 过程噪声加速度谱密度 (deg/s²)：越大跟得越快、抖动越多")
    ap.add_argument("--kf-r", type=float, default=0.20,
                    help="KF 测量噪声标准差 (deg)：PnP 角度噪声，越大越平滑")
    ap.add_argument("--kf-gate", type=float, default=16.0,
                    help="KF 新息 NIS 门限（卡方 1 自由度；超过视为离群）")
    ap.add_argument("--pitch-kf-q", type=float, default=6.0,
                    help="pitch 轴 KF 过程噪声加速度谱密度 (deg/s²)；默认 6")
    ap.add_argument("--pitch-kf-r", type=float, default=0.9,
                    help="pitch 轴 KF 测量噪声标准差 (deg)；默认 0.9")
    ap.add_argument("--pitch-kf-gate", type=float, default=9.0,
                    help="pitch 轴 KF 新息 NIS 门限；默认 9")
    ap.add_argument("--pitch-rate-gate", type=float, default=3.0,
                    help="pitch 轴 lead 外推角速度门限 (deg/s)；默认 3")
    ap.add_argument("--send-hz", type=float, default=0.0,
                    help="上位机→C 板指令下发频率 Hz（0=取配置 serial.send_hz，默认 100，≥60 匹配检测）")
    ap.add_argument("--max-slew-dps", type=float, default=540.0,
                    help="下发指令斜率上限 °/s（0=关闭；抑制换板/重捕瞬间阶跃）")
    ap.add_argument("--tx-trigger", choices=("frame", "timer"), default="frame",
                    help="下发触发：frame=来一帧新后验立刻发（默认，消拍频）；timer=固定 send_hz 节拍")
    ap.add_argument("--tx-deadband", type=float, default=0.03,
                    help="静止微抖死区 °：相对上一帧下发值变化小于该值则沿用旧值（0=关）")
    ap.add_argument("--tx-max-step", type=float, default=1.4,
                    help="逐帧下发步进限幅 °（60Hz 折算为 84°/s；0=关）：重捕/换板时把阶跃摊成平滑斜坡")
    ap.add_argument("--tx-pitch-deadband", type=float, default=0.12,
                    help="pitch 轴静止死区 °（默认 0.12；yaw 用 --tx-deadband 0.03）")
    ap.add_argument("--tx-pitch-tau-ms", type=float, default=50.0,
                    help="pitch 轴下发一阶低通时间常数 ms（默认 50；0=关）")
    ap.add_argument("--tx-yaw-tau-ms", type=float, default=0.0,
                    help="yaw 轴下发一阶低通时间常数 ms（默认 0=关）")
    ap.add_argument("--tx-double-send", dest="tx_double_send", action="store_true", default=None,
                    help="下行双帧冲刷：每帧连续写两遍同一帧（28B 单次 write），覆盖 C 板 DMA offset14 残留旧帧；默认取 serial.double_send")
    ap.add_argument("--no-tx-double-send", dest="tx_double_send", action="store_false", default=None,
                    help="关闭下行双帧冲刷（单帧 14B）")
    ap.add_argument("--max-jump", type=float, default=12.0, help="超过该角度视为跳变，先拒绝")
    ap.add_argument("--max-step", type=float, default=4.0, help="每帧最大角度变化")
    ap.add_argument("--no-smooth-pitch", action="store_true", help="关闭 pitch 平滑")
    ap.add_argument("--pitch-alpha", type=float, default=0.40)
    ap.add_argument("--pitch-beta", type=float, default=0.08)
    ap.add_argument("--pitch-max-jump", type=float, default=6.0)
    ap.add_argument("--pitch-max-step", type=float, default=2.0)
    ap.add_argument("--no-lock", action="store_true", help="关闭双装甲板锁定/ID，回到每帧选最近检测")
    ap.add_argument("--lock-grace", type=float, default=0.25, help="锁定目标短暂丢失的保持时间 s")
    ap.add_argument("--yaw-damp", type=float, default=0.0,
                    help="主机侧 yaw 速度阻尼 s（目标 - damp×实测角速度），抑制 C 板位置环超调")
    ap.add_argument("--reacquire-reset-s", type=float, default=0.40,
                    help="断检超过该时间后重新捕获，软重置平滑器")
    ap.add_argument("--edge-margin", type=int, default=4,
                    help="bbox 贴边(<=Npx)时 PnP 角点不可信，拒绝该检测")
    ap.add_argument("--seconds", type=float, default=0.0)
    ap.add_argument("--record", default="", help="视频输出路径（mp4v；帧率=实测控制环 fps）")
    ap.add_argument("--record-fps", type=float, default=0.0,
                    help="视频写入帧率（0=实测控制环 fps，>0 强制该值）")
    ap.add_argument("--trace", default="", help="逐帧 trace JSONL 路径（留空=不写，契约 §3）")
    ap.add_argument("--session-id", default="", help="session_id（写入 trace meta；留空=null）")
    ap.add_argument("--profile", default="", help="参数组名 static|dynamic|balanced（写入 trace meta）")
    ap.add_argument("--no-display", action="store_true")
    ap.add_argument("--log", default="~/live_follow_detail.log")
    a = ap.parse_args(argv)
    if a.record_fps < 0:
        ap.error("--record-fps must be >= 0")

    global _ACTIVE_LOG_PATH
    started_wall = time.time()
    started_iso = datetime.datetime.fromtimestamp(started_wall).astimezone().isoformat(
        timespec="milliseconds")
    log_path = os.path.expanduser(a.log)
    _ACTIVE_LOG_PATH = log_path
    log_dir = os.path.dirname(os.path.abspath(log_path))
    if log_dir:
        os.makedirs(log_dir, exist_ok=True)
    logf = open(log_path, "w", encoding="utf-8", buffering=1)

    def log(*x):
        line = " ".join(str(v) for v in x)
        print(line, flush=True)
        logf.write(line + "\n")

    argv_list = ["-m", "autoaim.live_follow"] + [
        str(v) for v in (argv if argv is not None else sys.argv[1:])]

    cam = None
    link = None
    writer = None
    trace = None
    pending = []             # [(img, row, lock_bbox)]：实测帧率确定前缓存的视频帧
    video_size = (640, 640)
    video_frames = 0
    vf_idx = 0
    rec_fps_used = None
    first_frame_wall = None
    last_frame_wall = None
    rec_fps_fixed = float(a.record_fps) if a.record_fps > 0 else None
    cmd_tx = None   # 2026-12-24：必须在 try 前初始化，否则启动期异常时 finally 引用会抛 UnboundLocalError

    def write_video_frame(img_, row_, lock_bbox_, draw_overlay=True):
        """写一帧视频（先烧 overlay）+ 对应 trace frame 行。"""
        nonlocal vf_idx, video_frames, first_frame_wall, last_frame_wall
        row_["video_frame"] = vf_idx
        if first_frame_wall is None:
            first_frame_wall = row_["wall"]
        last_frame_wall = row_["wall"]
        if draw_overlay:
            _draw_recording_overlay(
                img_, a.session_id, vf_idx, row_["t"], row_["wall"], row_["mode"],
                row_["dets"], row_["lock"], row_["lat_ms"], row_["exp_us"], row_["mean"],
                row_["fps"], lock_bbox=lock_bbox_)
        writer.write(img_)
        video_frames += 1
        if trace is not None:
            trace.frame(row_)
        vf_idx += 1

    try:
        cfg = yaml.safe_load(open(a.config, encoding="utf-8"))
        if getattr(a, "tx_double_send", None) is not None:
            cfg.setdefault("serial", {})["double_send"] = bool(a.tx_double_send)
        adaptive = (a.adaptive_exposure or a.fast) and not a.no_adaptive
        if a.fps > 0:
            cfg["camera"]["fps"] = float(a.fps)
        if a.exposure > 0:
            cfg["camera"]["exposure_us"] = float(a.exposure)
        if a.gain > 0:
            cfg["camera"]["gain"] = min(16.0, float(a.gain))
        if a.fast:
            cfg["camera"]["exposure_us"] = float(a.exposure or 40000.0)
            cfg["camera"]["gain"] = min(16.0, float(a.gain or 16.0))
        if getattr(a, "live_deblur", ""):
            from .real_vision import apply_cli_override
            apply_cli_override(cfg.setdefault("detector", {}), a.live_deblur)
        intr = cfg["intrinsics"]

        if a.trace:
            trace = TraceWriter(a.trace,
                                _build_trace_meta(a, cfg, argv_list, started_wall,
                                                  started_iso, None))

        if a.source.startswith("video:"):
            cam = VideoCamera(a.source.split(":", 1)[1])
        elif a.source.startswith("opencv:"):
            cam = OpenCVCamera(int(a.source.split(":", 1)[1]))
        elif a.source == "synthetic":
            cam = SyntheticCamera(intr, cfg["camera"].get("width", 1280),
                                  cfg["camera"].get("height", 1024))
        else:
            cam = DahengCamera(cfg["camera"])

        if a.detector == "threshold":
            det = ThresholdDetector("red", min_area=60)
        else:
            mp = cfg["detector"]["model_path"]
            for c in (mp, "weights/rm4pt_best.onnx", "../../models/rm4pt/rm4pt_best.onnx"):
                if c and os.path.exists(c):
                    mp = c
                    break
            det_dev = a.detector_device or cfg["detector"].get("device", "cpu")
            det = OnnxDetector(mp, color=cfg["detector"].get("color"),
                               threads=a.onnx_threads, device=det_dev)
        # 真机视觉前端（detector.live_deblur.enable=false 时原样返回）
        det = maybe_wrap_detector(det, cfg.get("detector", {}))

        _ext = cfg["extrinsics"]
        pnp = PnPSolver(intr, _ext, cfg["armor"]["width"], cfg["armor"]["height"],
                        boresight_yaw=float(_ext.get("boresight_yaw_deg", 0.0)),
                        boresight_pitch=float(_ext.get("boresight_pitch_deg", 0.0)),
                        yaw_sign=cfg.get("pnp", {}).get("yaw_sign", 1.0))
        link = SerialLink(cfg["serial"]).open() if a.serial else None
        use_kf = (a.filter == "kf")
        if link and not a.no_smooth:
            if use_kf:
                smoother = KalmanSmoother(q_acc_dps2=a.kf_q, r_meas_deg=a.kf_r,
                                          max_jump_deg=a.max_jump,
                                          lead_rate_gate_dps=a.rate_gate,
                                          gate_chi2=a.kf_gate)
            else:
                smoother = YawSmoother(alpha=a.smooth_alpha, beta=a.smooth_beta,
                                       max_jump_deg=a.max_jump, max_step_deg=a.max_step,
                                       lead_s=a.lead_ms / 1000.0,
                                       lead_rate_gate_dps=a.rate_gate)
        else:
            smoother = None
        if link and not a.no_smooth_pitch and not a.no_smooth:
            if use_kf:
                pitch_sm = KalmanSmoother(q_acc_dps2=a.pitch_kf_q, r_meas_deg=a.pitch_kf_r,
                                          max_jump_deg=a.pitch_max_jump,
                                          lead_rate_gate_dps=a.pitch_rate_gate,
                                          gate_chi2=a.pitch_kf_gate)
            else:
                pitch_sm = YawSmoother(alpha=a.pitch_alpha, beta=a.pitch_beta,
                                       max_jump_deg=a.pitch_max_jump,
                                       max_step_deg=a.pitch_max_step,
                                       lead_s=a.pitch_lead_ms / 1000.0,
                                       lead_rate_gate_dps=a.rate_gate)
        else:
            pitch_sm = None
        locker = TargetLock(grace_s=a.lock_grace) if not a.no_lock else None
        # 上位机→C 板 高频指令线程：默认 100 Hz（配置 serial.send_hz），与检测解耦
        cmd_tx = None
        cmd_hz = float(a.send_hz if a.send_hz > 0 else cfg["serial"].get("send_hz", 100.0))
        if link is not None:
            cmd_tx = CommandSender(link, send_hz=cmd_hz,
                                   link_delay_s=a.link_delay_ms / 1000.0,
                                   max_extrap_s=0.12, slew_dps=a.max_slew_dps,
                                   pitch_limits=(-14.0, 23.0), log=log,
                                   frame_sync=(a.tx_trigger == "frame"),
                                   deadband_deg=a.tx_deadband,
                                   max_step_deg=a.tx_max_step,
                                   pitch_deadband_deg=a.tx_pitch_deadband,
                                   yaw_lowpass_tau_s=a.tx_yaw_tau_ms / 1000.0,
                                   pitch_lowpass_tau_s=a.tx_pitch_tau_ms / 1000.0)
        log("smoother", ("kf q=%.1f r=%.3f gate=%.1f" % (a.kf_q, a.kf_r, a.kf_gate)) +
            ((" pitch_kf q=%.1f r=%.3f gate=%.1f rate_gate=%.1f"
              % (a.pitch_kf_q, a.pitch_kf_r, a.pitch_kf_gate, a.pitch_rate_gate))
             if use_kf else "alpha-beta"),
            "cmd_tx_hz", cmd_hz if link else 0,
            "slew_dps", a.max_slew_dps, "tx_max_step_deg", a.tx_max_step,
            "tx_pitch_tau_ms", a.tx_pitch_tau_ms,
            "tx_pitch_deadband", a.tx_pitch_deadband,
            "tx_double_send", bool(cfg["serial"].get("double_send", False)))
        cam.open()
        if a.exposure_calib and isinstance(cam, DahengCamera):
            from .exposure_calib import calibrate_exposure
            _exp_cal = calibrate_exposure(
                cam, cfg["camera"], target_mean=a.target_mean,
                exp_min=a.exposure_calib_min, exp_max=a.exposure_calib_max,
                tol=a.exposure_calib_tol, log=log)
            if trace is not None:
                trace.meta.setdefault("camera", {})["exposure_us"] = _exp_cal["exposure_us"]
                trace.meta["camera"]["exposure_mean"] = _exp_cal["mean"]
                trace.meta["camera"]["exposure_calib"] = _exp_cal
        try:
            actual_fps = cam.cam.CurrentAcquisitionFrameRate.get() if hasattr(cam, "cam") else None
        except Exception:
            actual_fps = None
        if trace is not None:
            trace.meta["camera"]["fps_actual"] = _num(actual_fps, 3)
            trace.meta["smoother"] = ({"mode": "kalman_cv", "q_acc_dps2": a.kf_q,
                                       "r_meas_deg": a.kf_r, "gate_chi2": a.kf_gate,
                                       "lead_rate_gate_dps": a.rate_gate,
                                       "pitch_kf_q_acc_dps2": a.pitch_kf_q,
                                       "pitch_kf_r_meas_deg": a.pitch_kf_r,
                                       "pitch_kf_gate_chi2": a.pitch_kf_gate,
                                       "pitch_rate_gate": a.pitch_rate_gate}
                                      if use_kf else {"mode": "alpha_beta",
                                                      "alpha": a.smooth_alpha,
                                                      "beta": a.smooth_beta})
            trace.meta["command_tx"] = {"send_hz": cmd_hz if link else 0.0,
                                        "link_delay_ms": a.link_delay_ms,
                                        "max_extrap_s": 0.12,
                                        "max_slew_dps": a.max_slew_dps,
                                        "tx_trigger": a.tx_trigger,
                                        "tx_deadband_deg": a.tx_deadband,
                                        "tx_pitch_deadband_deg": a.tx_pitch_deadband,
                                        "tx_yaw_lowpass_tau_ms": a.tx_yaw_tau_ms,
                                        "tx_pitch_lowpass_tau_ms": a.tx_pitch_tau_ms,
                                        "tx_max_step_deg": a.tx_max_step,
                                        "double_send": bool(cfg["serial"].get("double_send", False)),
                "heartbeat_ms": 50.0}
        log("camera actual_fps", actual_fps, "requested_fps", cfg["camera"].get("fps", 0))
        log("source", a.source, "serial", bool(link), "fast", a.fast,
            "exposure", cfg["camera"].get("exposure_us"), "gain", cfg["camera"].get("gain"),
            "yaw_sign", cfg.get("pnp", {}).get("yaw_sign", 1.0))
        if hasattr(det, "version_info"):
            log("detector", det.version_info.get("backend"),
                "device", det.version_info.get("device"),
                "providers", det.version_info.get("providers"),
                "warmup_ms", getattr(det, "warmup_ms", None))
            if trace is not None:
                trace.meta["detector"] = {
                    "backend": det.version_info.get("backend"),
                    "device": det.version_info.get("device"),
                    "providers": det.version_info.get("providers"),
                    "imgsz": det.version_info.get("imgsz"),
                    "live_deblur": det.version_info.get("live_deblur"),
                }
        log("注意：yaw/pitch 自瞄需【左拨杆上档 s0=1，小陀螺】；中/下档走遥控/关闭，"
            "本程序串口发目标也不会让云台跟随")
        if cmd_tx is not None:
            cmd_tx.start()

        last_bbox = None
        last_center = None
        last_t = 0.0
        vel = (0.0, 0.0)
        miss = 0
        last_cmd = None            # 最近一次实际下发的 (yaw,pitch)，丢目标保持用
        last_valid_wall = None     # 最近一次有效 pose 完成时刻（保持窗口计时）
        reacquire_pending = False  # 保持窗口结束后重捕：软复位平滑器（限速滑移，不猛拉）
        bbox_h_ema = None          # bbox 高度 EMA（pitch 测量质量门控用）
        pitch_hist = []            # 最近 3 帧 pitch_raw（质量差时取中值）
        pitch_hist_t = None
        frames = 0
        hits = 0
        mean_acc = 0.0
        mean_n = 0
        prev_wall = None
        last_log = time.time()
        last_start = time.time()
        last_pose_t = None
        lock_prev_state = None     # 上一帧曝光时刻的云台角 (yaw,pitch)，用于航迹图像平移补偿
        yaw_rate_ema = 0.0         # 云台 yaw 实测角速度 EMA（deg/s，P3 阻尼用）
        prev_yaw_state = None
        prev_yaw_t = 0.0
        _fx = float(intr.get("fx", 0) or 0)
        lock_ppd = _fx * math.pi / 180.0 if _fx > 0 else 0.0
        while True:
            f = None
            for _ in range(5):
                f = cam.read()
                if f is not None:
                    break
            if f is None:
                continue
            img = f.image.copy()
            H, W = img.shape[:2]
            video_size = (W, H)
            now = time.time()
            t_cap = float(getattr(f, "t_capture", 0.0) or f.stamp)  # 曝光中点（真机）；合成/视频=stamp
            exp_s = float(getattr(f, "exposure_s", 0.0) or 0.0)
            ds = []
            mode = "full"

            # ROI 跟踪：按上一帧位置 + 像素速度预测 ROI，裁剪后送检测器
            if not a.no_roi and last_center is not None and (now - last_t) < 0.6:
                dt = max(1e-3, now - last_t)
                cx = last_center[0] + vel[0] * dt
                cy = last_center[1] + vel[1] * dt
                bw, bh = (last_bbox[2], last_bbox[3]) if last_bbox else (120, 60)
                margin = max(80, int(2.5 * max(bw, bh)))
                x0 = max(0, int(cx - margin))
                y0 = max(0, int(cy - margin))
                x1 = min(W, int(cx + margin))
                y1 = min(H, int(cy + margin))
                if x1 - x0 >= 60 and y1 - y0 >= 40:
                    crop = img[y0:y1, x0:x1]
                    # 保留真实帧元数据（曝光时长/曝光中点/整幅原点），供 detector.live_deblur 门控使用
                    fc = Frame(crop, f.stamp, f.t_exp, f.t_recv, f.t_capture, f.exposure_s, (x0, y0))
                    ds = [_map_det(d, x0, y0) for d in det.detect(fc)]
                    mode = "roi"
            if not ds:
                ds = det.detect(f)
                mode = "full"
            # 贴边截断的装甲板 PnP 角点会严重偏大/偏小，直接丢弃，避免云台被拉到边缘
            if a.edge_margin > 0:
                keep = []
                for d in ds:
                    x, y, w, h = d.bbox
                    if x <= a.edge_margin or y <= a.edge_margin or \
                       x + w >= W - a.edge_margin or y + h >= H - a.edge_margin:
                        continue
                    keep.append(d)
                ds = keep

            # 目标锁定：分配稳定 ID、按 conf 排序；锁住一块板，短暂丢失不切换
            visible = []
            locked_id = None
            switched_now = False
            switched_after_grace = False
            st_cap = link.state_at(t_cap) if link is not None else None
            g_delta = None
            if (st_cap is not None and getattr(st_cap, "yaw_deg", None) is not None
                    and getattr(st_cap, "pitch_deg", None) is not None):
                if lock_prev_state is not None:
                    g_delta = (_wrap180(st_cap.yaw_deg - lock_prev_state[0]),
                               st_cap.pitch_deg - lock_prev_state[1])
                lock_prev_state = (st_cap.yaw_deg, st_cap.pitch_deg)
                if prev_yaw_state is not None:
                    dt_s = t_cap - prev_yaw_t
                    if 0.002 <= dt_s <= 0.08:
                        inst = _wrap180(st_cap.yaw_deg - prev_yaw_state) / dt_s
                        yaw_rate_ema = 0.7 * yaw_rate_ema + 0.3 * inst
                prev_yaw_state = st_cap.yaw_deg
                prev_yaw_t = t_cap
            if locker is not None:
                best, visible, locked_id = locker.update(ds, now, gimbal_delta=g_delta,
                                                         px_per_deg=lock_ppd)
                switched_now = bool(locker.switched)
                switched_after_grace = bool(getattr(locker, "switched_after_grace", False))
                if switched_now:
                    log("target lock switched ->", f"T{locked_id}",
                        "after_grace" if switched_after_grace else "")
            else:
                best = max(ds, key=lambda d: d.conf) if ds else None
            pose = None
            st = None
            if best is not None:
                # 云台角必须取图像**曝光中点**的编码器值（state_at(t_cap)），
                # 用帧交付时刻 f.stamp 会把曝光/读出期间云台的运动量算进目标角。
                st = st_cap
                pose = pnp.solve(best, st.yaw_deg if st else 0.0,
                                 st.pitch_deg if st else 0.0, t_cap)
            yaw_raw = yaw_cmd = None
            pitch_raw = pitch_cmd = None
            lat = None
            age = None
            lead_y = lead_p = None
            holding = False
            # 先把所有检测按 ID/置信度画出来（黄），锁定的目标最后画绿框
            rank_map = {tid: rank for tid, _c, rank in (locker.last_ranks if locker else [])}
            for d in ds:
                dx, dy, dw, dh = [int(v) for v in d.bbox]
                tid = getattr(d, "target_id", -1)
                col = (0, 200, 255)
                cv2.rectangle(img, (dx, dy), (dx + dw, dy + dh), col, 1)
                if tid >= 0:
                    cv2.putText(img, f"T{tid} r{rank_map.get(tid, '?')} {d.conf:.2f}",
                                (dx, max(16, dy - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, col, 1)
            lock_bbox = None
            if pose is not None and pose.valid:
                hits += 1
                x, y, w, h = [int(v) for v in best.bbox]
                lock_bbox = (x, y, w, h)
                cv2.rectangle(img, (x, y), (x + w, y + h), (60, 220, 60), 2)
                cv2.putText(img, f"LOCK T{getattr(best,'target_id',-1)} {best.conf:.2f} {pose.distance_m:.2f}m "
                                 f"yaw{pose.yaw_deg:+.1f} pitch{pose.pitch_deg:+.1f} {mode}",
                            (x, max(18, y - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (60, 220, 60), 1)
                cv2.drawMarker(img, (W // 2, H // 2), (0, 200, 255), cv2.MARKER_CROSS, 24, 1)
                yaw_raw = pose.yaw_deg
                pitch_raw = pose.pitch_deg
                # 整条链计时（基准=曝光中点 t_cap，不是帧交付 stamp）：
                #   lat = 帧交付→检测/PnP 完成（不含曝光）
                #   age = 曝光中点→检测/PnP 完成 = 曝光/2 + 读出/转换 + lat
                #   lead = max(下限, age + link_delay)；输出 = θ(t_cap) + rate·lead ≈ θ(指令生效时刻)
                t_done = time.time()
                lat = max(0.0, t_done - f.stamp)
                age = max(0.0, t_done - t_cap)
                link_s = max(0.0, a.link_delay_ms / 1000.0)
                lead_y = max(a.lead_ms / 1000.0, age + link_s)
                lead_p = max(a.pitch_lead_ms / 1000.0, age + link_s)
                # ---- pitch 测量质量门控（同 live_simfire P1）----
                pitch_r_scale = 1.0
                h_px = float(best.bbox[3])
                h_ok = True
                if bbox_h_ema is None:
                    bbox_h_ema = h_px
                else:
                    if not (0.65 * bbox_h_ema <= h_px <= 1.55 * bbox_h_ema):
                        h_ok = False
                    bbox_h_ema = 0.92 * bbox_h_ema + 0.08 * h_px
                if not h_ok:
                    pitch_r_scale *= 2.5
                if float(best.conf) < 0.60:
                    pitch_r_scale *= 2.0
                pitch_r_scale = min(9.0, pitch_r_scale)
                if pitch_hist_t is None or abs(t_done - pitch_hist_t) > 0.10:
                    pitch_hist.clear()
                pitch_hist.append(pitch_raw)
                if len(pitch_hist) > 3:
                    pitch_hist = pitch_hist[-3:]
                pitch_hist_t = t_done
                pitch_meas = pitch_raw
                if pitch_r_scale > 1.0 and len(pitch_hist) >= 3:
                    pitch_meas = sorted(pitch_hist)[len(pitch_hist) // 2]
                if link:
                    if use_kf and smoother is not None:
                        # 真卡尔曼：测量时刻=t_cap（曝光中点），后验状态挂在 t_cap；
                        # 输出=后验外推到 lead 后的角度（指令生效时刻 t_eff=t_cap+lead）
                        # 2026-12-24 P1：任何切板/重捕（含 grace 到期后的重捕）都 soft_reset，
                        # 清零旧角速度与外推门控，避免旧速度把新指令推过头。
                        soft_reset_now = switched_now or reacquire_pending
                        if soft_reset_now:
                            smoother.soft_reset(yaw_raw, t_cap)
                            if pitch_sm is not None:
                                pitch_sm.soft_reset(pitch_raw, t_cap)
                        reacquire_pending = False
                        smoother.update(yaw_raw, t_cap)
                        yaw_cmd = smoother.predict(t_cap + lead_y)
                        if yaw_cmd is None:
                            yaw_cmd = smoother.yaw
                        if pitch_sm is not None:
                            pitch_sm.update(pitch_meas, t_cap, r_scale=pitch_r_scale)
                            pitch_cmd = pitch_sm.predict(t_cap + lead_p)
                            if pitch_cmd is None:
                                pitch_cmd = pitch_sm.yaw
                        else:
                            pitch_cmd = pitch_raw
                        pitch_cmd = max(-14.0, min(23.0, pitch_cmd))
                        # 帧间：发送线程从后验状态(t_cap)按 lead 规则连续外推，≥60 Hz 下发
                        if cmd_tx is not None:
                            _yaw_tx = (smoother.yaw if smoother is not None else yaw_raw)
                            if a.yaw_damp > 0.0 and _yaw_tx is not None:
                                _yaw_tx = _wrap180(_yaw_tx - a.yaw_damp * yaw_rate_ema)
                            cmd_tx.publish_track(
                                t_cap,
                                _yaw_tx,
                                smoother.rate_for_extrap() if smoother is not None else 0.0,
                                pitch_sm.yaw if pitch_sm is not None else pitch_raw,
                                pitch_sm.rate_for_extrap() if pitch_sm is not None else 0.0,
                                lead_y_s=lead_y, lead_p_s=lead_p)
                    else:
                        if switched_now or reacquire_pending:
                            if smoother:
                                smoother.soft_reset(yaw_raw, t_done)
                            if pitch_sm:
                                pitch_sm.soft_reset(pitch_raw, t_done)
                        reacquire_pending = False
                        yaw_cmd = smoother.update(yaw_raw, t_done, lead_y) if smoother else yaw_raw
                        pitch_cmd = pitch_sm.update(pitch_raw, t_done, lead_p) if pitch_sm else pitch_raw
                        pitch_cmd = max(-14.0, min(23.0, pitch_cmd))
                        if cmd_tx is not None:
                            # 旧 alpha-beta 输出已含 lead，帧间保持（速率为 0）
                            cmd_tx.publish_track(t_done, yaw_cmd, 0.0, pitch_cmd, 0.0)
                        else:
                            link.send(yaw_cmd, pitch_cmd, False, 0)
                    last_cmd = (yaw_cmd, pitch_cmd)
                    last_valid_wall = t_done
                    if abs(yaw_cmd) > 60:
                        log("yaw cmd", round(yaw_cmd, 2), "large; check sign/limits")
                if last_center is not None and now > last_t:
                    dt = now - last_t
                    ncx, ncy = x + w / 2, y + h / 2
                    vx = 0.7 * vel[0] + 0.3 * ((ncx - last_center[0]) / dt)
                    vy = 0.7 * vel[1] + 0.3 * ((ncy - last_center[1]) / dt)
                    vel = (max(-3000, min(3000, vx)), max(-3000, min(3000, vy)))
                last_center = (x + w / 2, y + h / 2)
                last_bbox = (x, y, w, h)
                last_t = now
                miss = 0
            else:
                miss += 1
                hold_s = max(0.0, a.hold_ms / 1000.0)
                t_h = time.time()
                if (link is not None and last_cmd is not None and last_valid_wall is not None
                        and hold_s > 0.0 and (t_h - last_valid_wall) <= hold_s):
                    # 短时丢目标：继续下发最后指令保持瞄准，避免固件 300ms 看门狗回中/停跟
                    yaw_cmd, pitch_cmd = last_cmd
                    if a.yaw_damp > 0.0 and yaw_cmd is not None:
                        yaw_cmd = _wrap180(yaw_cmd - a.yaw_damp * yaw_rate_ema)
                    if cmd_tx is not None:
                        cmd_tx.publish_hold(yaw_cmd, pitch_cmd)
                    else:
                        link.send(yaw_cmd, pitch_cmd, False, 0)
                    holding = True
                    cv2.putText(img, f"HOLD {int((t_h - last_valid_wall) * 1000)}ms",
                                (16, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 165, 255), 2)
                else:
                    if last_valid_wall is not None:
                        # 保持窗口结束：停发（固件 300ms 看门狗回中）并标记重捕
                        if cmd_tx is not None:
                            cmd_tx.clear()
                        reacquire_pending = True
                        last_cmd = None
                        last_valid_wall = None
                        last_center = None
                        last_bbox = None
                        vel = (0.0, 0.0)
                        bbox_h_ema = None
                        pitch_hist.clear()
                    cv2.putText(img, "NO TARGET", (16, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)

            frames += 1
            frame_mean = float(f.image.mean())
            mean_acc += frame_mean
            mean_n += 1
            fps = frames / max(1e-3, now - last_start)
            cv2.putText(img, f"FPS {fps:4.1f} det {len(ds)} hit {hits/frames*100:3.0f}% {mode} "
                             f"{'SERIAL' if link else 'NO-SERIAL'} exp={cfg['camera'].get('exposure_us')}us",
                        (12, img.shape[0] - 14), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (220, 220, 220), 1)
            exp_now = cfg["camera"].get("exposure_us")
            wall_done = time.time()
            if wall_done - last_log >= 1.0:
                last_log = wall_done
                stx = link.state() if link else None
                yaw_t = yaw_cmd if yaw_cmd is not None else (pose.yaw_deg if pose and pose.valid else None)
                pitch_t = pitch_cmd if pitch_cmd is not None else (pose.pitch_deg if pose and pose.valid else None)
                mean_b = mean_acc / max(1, mean_n)
                mean_acc = 0.0
                mean_n = 0
                dyaw = None
                if stx is not None and yaw_t is not None:
                    dyaw = (yaw_t - stx.yaw_deg + 180.0) % 360.0 - 180.0
                extra = ""
                if stx is not None:
                    sy = f"{stx.yaw_deg:+.2f}" if stx.yaw_deg is not None else "?"
                    sp = f"{stx.pitch_deg:+.2f}" if stx.pitch_deg is not None else "?"
                    sd = f"{dyaw:+.2f}" if dyaw is not None else "None"
                    dp = None
                    if stx is not None and pitch_t is not None and stx.pitch_deg is not None:
                        dp = pitch_t - stx.pitch_deg
                    sdp = f"{dp:+.2f}" if dp is not None else "None"
                    stv = stx.status if stx.status is not None else 0
                    extra = (f"state=({sy},{sp}) dyaw={sd} dpitch={sdp} status=0x{stv:02x} "
                             f"at={'Y' if stv & 0x10 else 'N'} fault={stx.fault} "
                             f"tx={getattr(link,'sent',0)}")
                log(f"t={now-last_start:.1f} frames={frames} dets={len(ds)} hit={hits/frames*100:.0f}% "
                    f"mode={mode} mean={mean_b:.0f} exp={cfg['camera'].get('exposure_us')}us "
                    f"dist={(pose.distance_m if pose and pose.valid else 0):.2f} "
                    f"yaw_raw={round(yaw_raw,2) if yaw_raw is not None else 'None'} "
                    f"yaw_cmd={round(yaw_cmd,2) if yaw_cmd is not None else 'None'} "
                    f"pitch_raw={round(pitch_raw,2) if pitch_raw is not None else 'None'} "
                    f"pitch_cmd={round(pitch_cmd,2) if pitch_cmd is not None else 'None'} "
                    f"lat={('%.1fms' % (lat*1000)) if lat is not None else 'None'} "
                    f"age={('%.1fms' % (age*1000)) if age is not None else 'None'} "
                    f"lead={('%.1fms' % (lead_y*1000)) if lead_y is not None else 'None'} "
                    f"hold={'Y' if holding else 'N'} "
                    f"lock={('T%d'%locked_id) if locked_id else 'None'} "
                    f"ranks={[(tid,round(c,2)) for tid,c,_ in (locker.last_ranks if locker else [])]} " + extra)
                if adaptive and hasattr(cam, "cam") and getattr(cam, "cam", None) is not None:
                    cur = float(cfg["camera"].get("exposure_us", 0))
                    new = cur
                    # 以画面 mean 为目标：偏暗就加曝光；过曝才降
                    if mean_b < (a.target_mean - 20) and cur < a.exposure_max:
                        new = min(a.exposure_max, cur + 5000)
                    elif mean_b > (a.target_mean + 70) and cur > a.exposure_min:
                        new = max(a.exposure_min, cur - 5000)
                    if abs(new - cur) >= 1000:
                        try:
                            cam.cam.ExposureTime.set(float(new))
                            cfg["camera"]["exposure_us"] = new
                            log(f"adaptive exposure {cur:.0f} -> {new:.0f} us (mean={mean_b:.0f})")
                        except Exception as e:
                            log("adaptive exposure set fail", type(e).__name__, e)

            # ---- 录制 / trace（契约 §3、§5）----
            row = None
            if a.record or trace is not None:
                st_tr = link.state_at(f.stamp) if link is not None else None
                tx_yaw_tr = tx_pitch_tr = None
                _txc = cmd_tx.sent_cmd() if cmd_tx is not None else None
                if _txc is not None:
                    tx_yaw_tr, tx_pitch_tr = _txc[0], _txc[1]
                elif link is not None and last_cmd is not None:
                    tx_yaw_tr, tx_pitch_tr = last_cmd
                status_tr = getattr(st_tr, "status", None) if st_tr is not None else None
                fault_tr = getattr(st_tr, "fault", None) if st_tr is not None else None
                state_yaw = _num(getattr(st_tr, "yaw_deg", None), 4) if st_tr is not None else None
                state_pitch = _num(getattr(st_tr, "pitch_deg", None), 4) if st_tr is not None else None
                pose_ok = bool(pose is not None and pose.valid)
                dyaw_tr = None
                dpitch_tr = None
                if st_tr is not None and state_yaw is not None and yaw_cmd is not None:
                    dyaw_tr = _num(_wrap180(yaw_cmd - state_yaw), 4)
                if st_tr is not None and state_pitch is not None and pitch_cmd is not None:
                    dpitch_tr = _num(pitch_cmd - state_pitch, 4)
                det_list = []
                for d in ds:
                    tid = getattr(d, "target_id", -1)
                    bbox = [int(round(float(v))) for v in d.bbox[:4]]
                    det_list.append({"id": int(tid) if tid is not None and tid >= 0 else None,
                                     "conf": _num(d.conf, 3), "bbox": bbox})
                row = {
                    "type": "frame",
                    "i": int(frames - 1),
                    "video_frame": None,
                    "wall": _num(wall_done, 6),
                    "t": _num(wall_done - started_wall, 6),
                    "stamp": _num(f.stamp, 6),
                    "loop_ms": _num((wall_done - prev_wall) * 1000.0, 3)
                               if prev_wall is not None else None,
                    "mode": mode,
                    "dets": len(ds),
                    "pose_ok": pose_ok,
                    "det_list": det_list,
                    "lock": int(locked_id) if locked_id is not None else None,
                    "lock_switch": bool(locker.switched) if locker is not None else False,
                    "distance_m": _num(pose.distance_m, 4) if pose_ok else None,
                    "yaw_raw": _num(yaw_raw, 4),
                    "pitch_raw": _num(pitch_raw, 4),
                    "yaw_cmd": _num(yaw_cmd, 4),
                    "pitch_cmd": _num(pitch_cmd, 4),
                    "tx_yaw": _num(tx_yaw_tr, 4),
                    "tx_pitch": _num(tx_pitch_tr, 4),
                    "lat_ms": _num(lat * 1000.0, 3) if lat is not None else None,
                    "age_ms": _num(age * 1000.0, 3) if age is not None else None,
                    "lead_y_ms": _num(lead_y * 1000.0, 2) if lead_y is not None else None,
                    "lead_p_ms": _num(lead_p * 1000.0, 2) if lead_p is not None else None,
                    "link_ms": _num(a.link_delay_ms, 2),
                    "hold": bool(holding),
                    "t_cap": _num(t_cap, 6),
                    "state_yaw": state_yaw,
                    "state_pitch": state_pitch,
                    "dyaw": dyaw_tr,
                    "dpitch": dpitch_tr,
                    "status": int(status_tr) if status_tr is not None else None,
                    "at_target": bool(status_tr & 0x10) if status_tr is not None else False,
                    "fault": int(fault_tr) if fault_tr is not None else None,
                    "tx": int(getattr(link, "sent", 0)) if link is not None else None,
                    "exp_us": _int(exp_now),
                    "mean": _num(frame_mean, 3),
                    "fps": _num(fps, 3),
                }
                prev_wall = wall_done

            if a.record:
                if writer is None:
                    if rec_fps_fixed is not None:
                        rec_fps_used = _container_fps(rec_fps_fixed)
                        if trace is not None:
                            trace.set_record_fps(rec_fps_used, "fixed")
                        writer = AsyncVideoWriter(a.record, rec_fps_used, video_size)
                        write_video_frame(img, row, lock_bbox)
                    else:
                        # 缓存期就烧好 overlay（video_frame = 缓存位置），让实测窗口内的
                        # 每帧开销与建 writer 后一致，避免 fps 高估 / 视频时长偏短。
                        _draw_recording_overlay(
                            img, a.session_id, len(pending), row["t"], row["wall"],
                            row["mode"], row["dets"], row["lock"], row["lat_ms"],
                            row["exp_us"], row["mean"], row["fps"], lock_bbox=lock_bbox)
                        pending.append((img, row, lock_bbox))
                        span = wall_done - pending[0][1]["wall"]
                        if span >= 1.0:
                            n_buf = len(pending)
                            rec_fps_used = _container_fps(min(RECORD_FPS_MAX,
                                                              max(RECORD_FPS_MIN, n_buf / span)))
                            if trace is not None:
                                trace.set_record_fps(rec_fps_used, "measured")
                            writer = AsyncVideoWriter(a.record, rec_fps_used, video_size)
                            buf, pending = pending, []
                            for im_, rw_, bb_ in buf:
                                write_video_frame(im_, rw_, bb_, draw_overlay=False)
                else:
                    write_video_frame(img, row, lock_bbox)
            elif trace is not None:
                row["video_frame"] = None
                trace.frame(row)

            if not a.no_display:
                cv2.imshow("autoaim live_follow", img)
                key = cv2.waitKey(1) & 0xFF
                if key in (27, ord('q')):
                    break
            if a.seconds and now - last_start >= a.seconds:
                break
    finally:
        # 录制帧数不足 1 s（提前退出/异常）时用已有帧补建 writer，尽量留下视频与 trace
        if a.record and writer is None and pending:
            try:
                span = pending[-1][1]["wall"] - pending[0][1]["wall"]
                f_fallback = rec_fps_fixed if rec_fps_fixed is not None else \
                    (len(pending) / span if span > 1e-3 else 20.0)
                rec_fps_used = _container_fps(min(RECORD_FPS_MAX,
                                                  max(RECORD_FPS_MIN, f_fallback)))
                if trace is not None:
                    trace.set_record_fps(rec_fps_used,
                                         "fixed" if rec_fps_fixed is not None else "measured")
                writer = AsyncVideoWriter(a.record, rec_fps_used, video_size)
                buf, pending = pending, []
                for im_, rw_, bb_ in buf:
                    write_video_frame(im_, rw_, bb_, draw_overlay=False)
            except Exception:
                traceback.print_exc()
        try:
            if cam is not None:
                cam.close()
        except Exception:
            pass
        if cmd_tx is not None:
            try:
                cmd_tx.stop()
                st_tx = cmd_tx.stats()
                log("cmd_tx stats:", st_tx)
                if trace is not None:
                    trace.meta["command_tx_stats"] = st_tx
                    trace.rewrite_meta()
            except Exception:
                pass
        if link is not None:
            try:
                link.close()
            except Exception:
                pass
        if writer is not None:
            try:
                writer.release()
            except Exception:
                pass
        # 真机视觉前端运行期统计（仅 live_deblur 包装启用时存在 summary()）
        try:
            if "det" in locals() and hasattr(det, "summary"):
                st_det = det.summary()
                log("live_deblur stats:", json.dumps(st_det, ensure_ascii=False, default=str))
                if trace is not None:
                    trace.meta["live_deblur_stats"] = st_det
                    trace.rewrite_meta()
        except Exception:
            traceback.print_exc()
        if trace is not None:
            try:
                trace.close()
            except Exception:
                pass
        # 全段实测 fps 校正：偏差 >2.5% 时重封装，保证时长与 wall 跨度一致
        if a.record and rec_fps_used and video_frames >= 5 and first_frame_wall is not None \
                and last_frame_wall is not None and last_frame_wall > first_frame_wall:
            span_all = last_frame_wall - first_frame_wall
            fps_all = video_frames / span_all
            if abs(fps_all - rec_fps_used) / rec_fps_used > 0.025:
                old_fps = rec_fps_used
                fps_all = _container_fps(fps_all)
                if _rewrite_video_fps(a.record, fps_all):
                    rec_fps_used = fps_all
                    if trace is not None:
                        trace.meta["record_fps_used"] = _num(fps_all, 3)
                        trace.rewrite_meta()
                    log(f"record fps corrected {old_fps:.2f} -> {fps_all:.2f} "
                        f"(whole-session measured, video duration aligned to wall span)")
                else:
                    log("WARN: record fps correction failed; keep", round(old_fps, 2))
        if a.record:
            dur = (video_frames / rec_fps_used) if (video_frames and rec_fps_used) else 0.0
            log(f"video_frames={video_frames} duration_s={dur:.3f} "
                f"record_fps={(rec_fps_used if rec_fps_used is not None else 0.0):.2f}")
        if not a.no_display:
            try:
                cv2.destroyAllWindows()
            except Exception:
                pass
        try:
            logf.close()
        except Exception:
            pass
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except SystemExit:
        raise
    except Exception:
        traceback.print_exc()
        try:
            with open(os.path.expanduser(_ACTIVE_LOG_PATH), "a", encoding="utf-8") as fh:
                fh.write("FATAL:\n" + traceback.format_exc() + "\n")
        except Exception:
            pass
        raise SystemExit(1)
#!/usr/bin/env python3
"""部署包自检：协议/PnP/弹道/门控/首发修正/弹道拟合/全链路 dry-run/看门狗。"""
import math
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import yaml

from autoaim.protocol import encode_target, decode_state, crc16, FRAME_LEN
from autoaim.pnp import PnPSolver
from autoaim.ballistics import Ballistics
from autoaim.safety import FireGate
from autoaim.planner import Planner
from autoaim.trajectory import TrajectoryAnalyzer, synthetic_shot
from autoaim.pipeline import Pipeline
from autoaim.serial_link import SerialLink
from autoaim.camera import SyntheticCamera
from autoaim.detector import ThresholdDetector

from _log import TestLog

LOG = None


def check(name, ok, detail=""):
    return LOG.check(name, ok, detail)


def load_cfg():
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    return yaml.safe_load(open(os.path.join(root, "config", "competition.yaml"), encoding="utf-8"))


def main():
    global LOG
    LOG = TestLog("test_all")
    cfg = load_cfg()

    # 1. protocol
    z = encode_target(0, 0, False, 0, 0)
    check("15B 零位帧 15B", len(z) == FRAME_LEN, z.hex())
    check("15B 零位帧金标",
          z == bytes([0xAA, 0x55, 0x01, 0x00, 0x08] + [0] * 8 + [0xB9, 0x25]), z.hex())
    check("CRC16 值", crc16(z[2:13]) == 0x25B9, hex(crc16(z[2:13])))
    st = bytes.fromhex("aa558100087b0038fe0900d20436d8")
    d = decode_state(st)
    # 协议角度为弧度定点：1 LSB = 1e-4 rad（raw 123 → 0.0123 rad；-456 → -0.0456 rad）
    check("状态帧解码（弧度）", d is not None and abs(d.yaw_rad - 0.0123) < 1e-9
          and abs(d.pitch_rad + 0.0456) < 1e-9)
    from autoaim.protocol import rad_to_i16, i16_to_rad, RAD_LSB
    check("弧度定点：1 rad=10000 LSB / 饱和 / 往返",
          RAD_LSB == 1e-4 and rad_to_i16(1.0) == 10000 and i16_to_rad(10000) == 1.0
          and rad_to_i16(10.0) == 32767 and rad_to_i16(-10.0) == -32768,
          f"{rad_to_i16(1.0)}/{rad_to_i16(10.0)}/{rad_to_i16(-10.0)}")

    # 2. PnP：合成 4 m
    intr = cfg["intrinsics"]
    cam = SyntheticCamera(intr).open()
    cam.set_world(0.0, 4.0)
    cam.set_gimbal(0.0, 0.0)
    frame = cam.read()
    dets = ThresholdDetector("red").detect(frame)
    check("合成帧检测到装甲", len(dets) == 1, f"{len(dets)}")
    pnp = PnPSolver(intr, cfg["extrinsics"], cfg["armor"]["width"], cfg["armor"]["height"])
    pose = pnp.solve(dets[0], 0.0, 0.0, frame.stamp)
    check("PnP 有效", pose.valid)
    check("PnP 距离≈4 m", abs(pose.distance_m - 4.0) < 0.8, f"{pose.distance_m:.2f} m")
    check("PnP yaw≈0°", abs(pose.yaw_deg) < 1.0, f"{pose.yaw_deg:+.2f}°")
    # yaw_sign：实车方向相反时 -1，应与 +1 的 yaw 互为相反数
    pnp_inv = PnPSolver(intr, cfg["extrinsics"], cfg["armor"]["width"], cfg["armor"]["height"],
                        yaw_sign=-1.0)
    pose_inv = pnp_inv.solve(dets[0], 0.0, 0.0, frame.stamp)
    check("yaw_sign=-1 时 yaw 反号", abs(pose.yaw_deg + pose_inv.yaw_deg) < 1e-6,
          f"{pose.yaw_deg:+.3f} vs {pose_inv.yaw_deg:+.3f}")

    # 3. ballistics 7 m
    b = Ballistics(16.0, 0.0043965, 9.81, 0.165, 5e-4)
    tr = b.solve(7.0)
    check("7 m 抬角 7.4–8.4°", 7.4 < tr.pitch_deg < 8.4, f"{tr.pitch_deg:.4f}°")
    check("7 m 飞行 0.43–0.47 s", 0.43 < tr.flight_s < 0.47, f"{tr.flight_s:.5f} s")

    # 4. gate heat（2026-12-17：原因码与 C++ 对齐，含 cooldown）
    g = FireGate(cfg["fire"])
    d1 = g.update(0.0, True, True, True, True, True, True)
    check("三道锁齐 → 开火", d1.fire and d1.reason == "ok", d1.reason)
    check("每发 +100 热量", abs(d1.heat - 100) < 1e-6, f"{d1.heat}")
    d2 = g.update(0.02, True, True, True, True, True, True)
    check("冷却内第二发被拦（cooldown）", (not d2.fire) and d2.reason == "cooldown", d2.reason)
    d3 = g.update(1.1, True, True, True, True, True, True)
    check("冷却+热量归零后允许第二发", d3.fire, d3.reason)
    g2 = FireGate(cfg["fire"])
    g2.inject_heat(250)
    d4 = g2.update(0.0, True, True, True, True, True, True)
    check("热量预算不足被拦（heat_budget）", (not d4.fire) and d4.reason == "heat_budget", d4.reason)
    g3 = FireGate(cfg["fire"])
    g3.set_weak(True)
    d5 = g3.update(0.0, True, True, True, True, True, True)
    check("虚弱状态被拦（weak）", (not d5.fire) and d5.reason == "weak", d5.reason)
    g3.set_weak(False)
    g3.set_launcher_ready(False)
    d6 = g3.update(0.01, True, True, True, True, True, True)
    check("发射机构未解锁被拦（launcher_locked）", (not d6.fire) and d6.reason == "launcher_locked", d6.reason)

    # 5. planner
    pl = Planner(cfg["planner"], b)
    check("首发就绪：时间不足 → 拒绝", not pl.first_shot_ready(0.1, True, 10, 1.0))
    check("首发就绪：条件齐 → 允许", pl.first_shot_ready(1.0, True, 3, 0.5))
    pl.on_miss(0.0, -0.25, 5.0)
    cy, cp, v0, _ = pl.correction(5.0, False)
    check("打低 → 抬高修正 >0.1°", cp > 0.1, f"{cp:+.3f}°")
    check("打低 → v0 下调", v0 < 16.0, f"{v0:.2f}")
    pl.on_miss(0.2, 0.0, 5.0)
    cy2, _, _, _ = pl.correction(5.0, False)
    check("偏右 → yaw 修正为负", cy2 < 0.0, f"{cy2:+.3f}°")

    # 5b. 15m 实弹标定落地（2026-12-17，20 发：σ_yaw=0.327°, σ_pitch=0.391°, 弹着偏低 40.4 mm）
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    cal_cfgs = {}
    for rel in ("config/competition.yaml", "config/competition_live.yaml",
                "config/competition_fieldtest.yaml"):
        cal_cfgs[rel] = yaml.safe_load(open(os.path.join(root, rel), encoding="utf-8"))
    ok_dp = all(abs(c["planner"].get("dp_sigma_yaw_deg", 0) - 0.327) < 1e-9
                and abs(c["planner"].get("dp_sigma_pitch_deg", 0) - 0.391) < 1e-9
                for c in cal_cfgs.values())
    check("15m 标定：三份配置 DP 散布核 = 实测 0.327°/0.391°（各向异性）", ok_dp,
          str({k.split("/")[-1]: (v["planner"].get("dp_sigma_yaw_deg"),
                                  v["planner"].get("dp_sigma_pitch_deg"))
               for k, v in cal_cfgs.items()}))
    pl_legacy = Planner({"dp_sigma": 0.15}, b)
    pl_aniso = Planner({"dp_sigma_yaw_deg": 0.327, "dp_sigma_pitch_deg": 0.391}, b)
    check("15m 标定：DP 核旧标量 dp_sigma 可回退、各向异性优先",
          pl_legacy._dp_sigma("pitch") == 0.15 and pl_aniso._dp_sigma("yaw") == 0.327
          and pl_aniso._dp_sigma("pitch") == 0.391,
          f"legacy={pl_legacy._dp_sigma('pitch')} "
          f"aniso={pl_aniso._dp_sigma('yaw')}/{pl_aniso._dp_sigma('pitch')}")
    ok_bias = all(abs(c["planner"].get("bias_init_pitch_deg", 0) - 0.154) < 1e-9
                  and abs(c["planner"].get("bias_init_yaw_deg", 9) - 0.0) < 1e-9
                  for c in cal_cfgs.values())
    pl_init = Planner({"enable": True, "enable_dp": False, "bias_init_pitch_deg": 0.154,
                       "bias_init_yaw_deg": 0.0}, b)
    cy0, cp0, _, _ = pl_init.correction(15.0, False)
    check("15m 标定：初始偏差三配置一致（pitch +0.154°、yaw 0）", ok_bias,
          str({k.split("/")[-1]: (v["planner"].get("bias_init_yaw_deg"),
                                  v["planner"].get("bias_init_pitch_deg"))
               for k, v in cal_cfgs.items()}))
    check("15m 标定：初始偏差方向 = 瞄准指令加量（pitch +0.154° → 15m 抬高约 40 mm）",
          abs(cy0) < 1e-9 and abs(cp0 - 0.154) < 1e-9
          and abs(math.tan(math.radians(cp0)) * 15000.0 - 40.3) < 1.0,
          f"yaw={cy0:+.4f}° pitch={cp0:+.4f}° → {math.tan(math.radians(cp0))*15000.0:.1f} mm")
    # 5c. 射击后观测窗自适应（15m 飞行 1.0225 s > 旧固定 0.45 s）
    from autoaim.pipeline import observe_window_s
    tcfg = cfg["trajectory"]
    w15 = observe_window_s(tcfg, b, 15.0)
    w4 = observe_window_s(tcfg, b, 4.0)
    check("观测窗自适应：15m ≥ 出膛延迟+飞行+0.15s（覆盖 1.0225 s 飞行）",
          w15 >= b.delay + b.solve(15.0).flight_s + 0.15 - 1e-6 and w15 > 1.02,
          f"win15={w15:.3f}s flight={b.solve(15.0).flight_s:.4f}s")
    check("观测窗自适应：旧固定 observe_s=0.45 s 确实看不到 15m 弹着（回归对照）",
          float(tcfg.get("observe_s", 0.45)) < b.solve(15.0).flight_s
          and w15 > b.delay + b.solve(15.0).flight_s,
          f"observe_s={tcfg.get('observe_s', 0.45):.2f}s < flight={b.solve(15.0).flight_s:.4f}s; "
          f"win15={w15:.3f}s")
    check("观测窗自适应：4m = 出膛延迟+飞行+0.15s，近距 observe_s 可作下限",
          abs(w4 - (b.delay + b.solve(4.0).flight_s + 0.15)) < 1e-6
          and observe_window_s({"observe_s": 1.0, "observe_margin_s": 0.0}, b, 3.0) == 1.0,
          f"win4={w4:.3f}s")

    # 6. trajectory fit
    frames = synthetic_shot(5.0, 0.30, -0.20, seed=1)
    an = TrajectoryAnalyzer(intr, intr)
    res = an.analyze(frames, 5.0)
    check("弹道拟合有效", res.valid, res.method)
    check("拟合 dyaw≈0.30°", abs(res.dyaw_deg - 0.30) < 0.12, f"{res.dyaw_deg:+.3f}")
    check("拟合 dpitch≈-0.20°", abs(res.dpitch_deg + 0.20) < 0.12, f"{res.dpitch_deg:+.3f}")

    # 7. 全链路 dry-run（fire 开）
    p = Pipeline(cfg, fire=True, armed=True, log_path="/tmp/aa_test_trace.jsonl")
    # 3.5 s：首发约 1.0 s（spinup 0.6 + track_age 0.2 + settle），弹道观测窗 0.45 s，
    # 2.5 s 在慢机上会来不及完成「射击后弹道分析」导致偶发假红。
    stats = p.run(3.5)
    check("全链路：有检测", stats["det"] > 0, str(stats["det"]))
    check("全链路：至少 1 发", stats["shots"] >= 1, str(stats["shots"]))
    check("全链路：射击后有弹道分析", stats["traj_fits"] >= 1, str(stats["traj_fits"]))
    check("全链路：二次修正被调用", stats["miss_updates"] >= 1, str(stats["miss_updates"]))

    # 8. 安全默认（fire 关）
    p2 = Pipeline(cfg, fire=False, armed=False, log_path="/tmp/aa_test_safe.jsonl")
    stats2 = p2.run(1.2)
    check("fire 关闭：0 发", stats2["shots"] == 0, str(stats2["shots"]))

    # 8.5 ONNX 真实图检测（权重存在才跑）
    model = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                         cfg["detector"]["model_path"])
    model = os.path.normpath(model)
    if os.path.exists(model):
        import cv2
        from autoaim.detector import OnnxDetector
        # 只用包内资产（tests/assets/onnx_smoke.jpg，960×720，实测 2 dets）。
        # 不引用资料仓的 docs/ 原图：比赛包必须自包含（隔离判据 repo_doctor C18）。
        cand = [
            os.path.join(os.path.dirname(os.path.abspath(__file__)), "assets", "onnx_smoke.jpg"),
        ]
        img = next((cv2.imread(p) for p in cand if os.path.exists(p)), None)
        if img is not None:
            det = OnnxDetector(model, color=None)
            ds = det.detect(type("F", (), {"image": img, "stamp": 0.0})())
            check("ONNX 真实图检测 ≥1", len(ds) >= 1, f"{len(ds)} dets")
        # 8.5.1 NMS 坐标系回归：cv2.dnn.NMSBoxes 需要 (x, y, w, h)，非重叠双板必须都保留
        from autoaim.detector import _nms
        from autoaim.types import Detection as _Det
        _ds = [_Det(bbox=(560, 220, 39, 23), conf=0.88, cls=4, color="blue", num="4"),
               _Det(bbox=(703, 222, 36, 25), conf=0.81, cls=4, color="blue", num="4"),
               _Det(bbox=(562, 221, 38, 23), conf=0.60, cls=4, color="blue", num="4")]
        _kept = _nms(_ds, 0.45)
        check("NMS (x,y,w,h)：非重叠双板都保留、重叠框被抑制",
              len(_kept) == 2 and _kept[0].bbox[0] == 560 and _kept[1].bbox[0] == 703,
              str([d.bbox for d in _kept]))

    # 8.6 live 配置内参 = 全幅真源按 ROI 偏移裁剪（禁止两套 K 并存于部署链）
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    live = yaml.safe_load(open(os.path.join(root, "config", "competition_live.yaml"), encoding="utf-8"))
    full, li, ccfg = live["full_frame_intrinsics"], live["intrinsics"], live["camera"]
    ox, oy = ccfg.get("offset_x", 0), ccfg.get("offset_y", 0)
    crop_ok = (abs(li["fx"] - full["fx"]) < 1e-3 and abs(li["fy"] - full["fy"]) < 1e-3
               and abs(li["cx"] - (full["cx"] - ox)) < 1e-3
               and abs(li["cy"] - (full["cy"] - oy)) < 1e-3
               and li["width"] == ccfg["width"] and li["height"] == ccfg["height"]
               and all(abs(li[k] - full[k]) < 1e-6 for k in ("k1", "k2", "p1", "p2")))
    check("live ROI 内参 = 全幅内参裁剪", crop_ok,
          f"fx={li['fx']} cx={li['cx']:.4f}(期望{full['cx'] - ox:.4f}) cy={li['cy']:.4f}(期望{full['cy'] - oy:.4f})")

    # 8.7 大恒彩色相机取流：Bayer raw 必须 convert("RGB") 后转 BGR（不依赖硬件，钉住代码路径）
    from autoaim.camera import DahengCamera
    rgb = np.zeros((2, 2, 3), np.uint8)
    rgb[:, :] = (10, 20, 30)                    # R=10 G=20 B=30

    class _Conv:
        def get_numpy_array(self):
            return rgb

    class _Raw:
        def get_pixel_format(self):
            return 0x01080009                   # BayerRG8

        def convert(self, mode):
            if mode != "RGB":
                return None
            return _Conv()

        def get_numpy_array(self):
            raise RuntimeError("Bayer 未转换不应直接取数组")

    class _Stream:
        def get_image(self, timeout=1000):
            return _Raw()

    class _FakeCam:
        data_stream = [_Stream()]

        class PixelColorFilter:
            @staticmethod
            def is_implemented():
                return True

    dc = DahengCamera({})
    dc.cam = _FakeCam()
    fr = dc.read()
    check("大恒彩色：Bayer→RGB→BGR", fr is not None and fr.image.shape == (2, 2, 3)
          and fr.image[0, 0].tolist() == [30, 20, 10],
          str(None if fr is None else fr.image[0, 0].tolist()))

    # 8.6 Astra v1.3 协议 + 模式 + 发送限速
    from autoaim.protocol import (encode_target_v13, decode_state_v13,
                                  stream_parser_auto, stream_parser_v13)
    z13 = encode_target_v13(0, 0, False, 0, 0)
    check("v1.3 零位帧 14B", len(z13) == 14 and z13.hex() == "aa550100080000000000000000ff", z13.hex())
    st13 = decode_state_v13(bytes.fromhex("aa558100087b0038fe0900d204ff"))
    check("v1.3 状态帧解码（弧度）", st13 is not None and abs(st13.yaw_rad - 0.0123) < 1e-9
          and abs(st13.pitch_rad + 0.0456) < 1e-9)
    mix = stream_parser_auto()(bytes.fromhex("aa558100087b0038fe0900d20436d8")
                               + bytes.fromhex("aa558100087b0038fe0900d204ff"))
    check("混合解析：15B + 14B 都能收", len(mix) == 2, str(len(mix)))
    check("v1.3 默认配置（下行 send_hz=60 ≥60）", cfg["serial"].get("protocol") == "v13"
          and abs(float(cfg["serial"].get("send_hz", 0)) - 60) < 1e-6,
          str(cfg["serial"]))
    link = SerialLink({"dry_run": True, "protocol": "v13", "send_hz": 25}).open()
    for _ in range(10):
        link.send(1.0, 0.5, False, 0)
    n1 = link.sent
    link.send(1.0, 0.5, True, 0)   # fire 不受限速
    check("下行 25 Hz 限速（10 次连续只发 1–2 帧）", 1 <= n1 <= 2, f"sent={n1}")
    check("fire 帧优先立即发送", link.sent == n1 + 1, f"{link.sent}")
    link.close()

    # 8.6b 下行双帧冲刷（覆盖 C 板 DMA offset14 残留旧帧）
    import struct as _struct
    class _DummySer:
        def __init__(self):
            self.writes = []
        def write(self, b):
            self.writes.append(bytes(b))
            return len(b)

    _d1 = SerialLink({"dry_run": False, "protocol": "v13", "send_hz": 60, "double_send": False})
    _d1.dry = False
    _d1.ser = _DummySer()
    _d1.send(1.25, -0.5, False, 0, force=True)
    check("单帧模式写 14B", len(_d1.ser.writes) == 1 and len(_d1.ser.writes[0]) == 14,
          str([len(w) for w in _d1.ser.writes]))
    _d2 = SerialLink({"dry_run": False, "protocol": "v13", "send_hz": 60, "double_send": True})
    _d2.dry = False
    _d2.ser = _DummySer()
    _d2.send(1.25, -0.5, False, 0, force=True)
    _w = _d2.ser.writes[0] if _d2.ser.writes else b""
    check("双帧冲刷：一次 write 28B 且两半一致",
          len(_d2.ser.writes) == 1 and len(_w) == 28 and _w[:14] == _w[14:],
          f"writes={len(_d2.ser.writes)} len={len(_w)}")
    _exp = (round(math.radians(1.25) / 1e-4), round(math.radians(-0.5) / 1e-4))
    check("双帧冲刷：14B 半帧可解析且角度为弧度定点",
          len(_w) == 28 and _w[0:2] == b"\xAA\x55"
          and _struct.unpack("<hh", _w[5:9]) == _exp,
          f"raw={_struct.unpack('<hh', _w[5:9]) if len(_w) >= 9 else None} exp={_exp}")
    _cfg_serial = yaml.safe_load(open(
        os.path.join(os.path.dirname(os.path.abspath(__file__)), "..",
                     "config", "competition_live.yaml"), encoding="utf-8"))["serial"]
    check("配置双帧冲刷关闭（abs 绝对角模式幂等、协议要求 14B 单帧连续发出；旧 delta 的 DMA 残留冲刷不再需要）",
          _cfg_serial.get("double_send") is False, str(_cfg_serial))

    # 8.6c 线上角度单位开关：默认 rad（1e-4 rad/LSB）；angle_unit=deg 兼容未升级固件（0.01°/LSB）
    _fr = encode_target_v13(math.radians(17.5), math.radians(-5.67), False, 0, 7)
    check("v13 rad：17.5°/-5.67° → raw=(3054,-990)",
          _struct.unpack("<hh", _fr[5:9]) == (3054, -990),
          str(_struct.unpack("<hh", _fr[5:9])))
    _fdeg = encode_target_v13(math.radians(17.5), math.radians(-5.67), False, 0, 7, unit="deg")
    check("v13 deg：17.5°/-5.67° → raw=(1750,-567) 与旧固件逐字节一致",
          _struct.unpack("<hh", _fdeg[5:9]) == (1750, -567),
          str(_struct.unpack("<hh", _fdeg[5:9])))
    _st_deg = decode_state_v13(bytes.fromhex("aa558100087b0038fe0900d204ff"), unit="deg")
    check("v13 deg 状态解码：raw 123/-456 → 1.23°/-4.56°（对外仍返回弧度）",
          _st_deg is not None and abs(math.degrees(_st_deg.yaw_rad) - 1.23) < 1e-9
          and abs(math.degrees(_st_deg.pitch_rad) + 4.56) < 1e-9,
          f"{None if _st_deg is None else (math.degrees(_st_deg.yaw_rad), math.degrees(_st_deg.pitch_rad))}")
    _pdeg = stream_parser_v13("deg")(bytes.fromhex("aa558100087b0038fe0900d204ff"))
    check("stream_parser_v13(deg) 走 0.01°/LSB", len(_pdeg) == 1
          and abs(math.degrees(_pdeg[0].yaw_rad) - 1.23) < 1e-9,
          str(len(_pdeg)))
    _ddeg = SerialLink({"dry_run": False, "protocol": "v13", "send_hz": 60, "angle_unit": "deg"})
    _ddeg.dry = False
    _ddeg.ser = _DummySer()
    _ddeg.send(17.5, -5.67, False, 0, force=True)
    check("SerialLink angle_unit=deg：入参度→raw=(1750,-567)",
          len(_ddeg.ser.writes) == 1
          and _struct.unpack("<hh", _ddeg.ser.writes[0][5:9]) == (1750, -567),
          str(_struct.unpack("<hh", _ddeg.ser.writes[0][5:9]) if _ddeg.ser.writes else None))
    _drad = SerialLink({"dry_run": False, "protocol": "v13", "send_hz": 60})
    _drad.dry = False
    _drad.ser = _DummySer()
    _drad.send(17.5, -5.67, False, 0, force=True)
    check("SerialLink 默认 angle_unit=rad：入参度→弧度定点 raw=(3054,-990)",
          len(_drad.ser.writes) == 1
          and _struct.unpack("<hh", _drad.ser.writes[0][5:9]) == (3054, -990),
          str(_struct.unpack("<hh", _drad.ser.writes[0][5:9]) if _drad.ser.writes else None))
    _bad_unit = False
    try:
        SerialLink({"dry_run": True, "angle_unit": "gon"})
    except ValueError:
        _bad_unit = True
    check("非法 angle_unit 拒绝（只接受 rad/deg）", _bad_unit)

    # 8.6d 角度语义：默认增量 Δ（相对上一帧指令，C 板累加）；首帧/超时 RESYNC；同值 Δ=0
    from autoaim.protocol import FLAG_DELTA_RESYNC
    _dd = SerialLink({"dry_run": False, "protocol": "v13", "send_hz": 60})
    _dd.dry = False
    _dd.ser = _DummySer()
    _dd.send(17.5, -5.67, False, 0, force=True)
    _f1 = _dd.ser.writes[-1]
    check("增量首帧：flags bit3 RESYNC + 相对 0 的绝对目标 raw=(3054,-990)",
          _f1[10] == FLAG_DELTA_RESYNC and _struct.unpack("<hh", _f1[5:9]) == (3054, -990),
          f"flags=0x{_f1[10]:02x} raw={_struct.unpack('<hh', _f1[5:9])}")
    _dd.send(18.5, -5.17, False, 0, force=True)
    _f2 = _dd.ser.writes[-1]
    _r2 = _struct.unpack("<hh", _f2[5:9])
    check("增量差分：17.5→18.5 / -5.67→-5.17 → Δraw≈(+175,+87) 无 RESYNC",
          _f2[10] == 0 and abs(_r2[0] - 175) <= 1 and abs(_r2[1] - 87) <= 1,
          f"flags=0x{_f2[10]:02x} raw={_r2}")
    _dd.send(18.5, -5.17, False, 0, force=True)
    _r3 = _struct.unpack("<hh", _dd.ser.writes[-1][5:9])
    check("同目标心跳：增量 Δraw=(0,0) 不漂移", _r3 == (0, 0), str(_r3))
    _dd._last_tx_ok -= 1.0
    _dd.send(20.0, -4.0, False, 0, force=True)
    _fr = _dd.ser.writes[-1]
    _rr = _struct.unpack("<hh", _fr[5:9])
    _er = (round(math.radians(20.0) / 1e-4), round(math.radians(-4.0) / 1e-4))
    check("停发超过 delta_resync_s：置 RESYNC 并以 0 为基准发绝对目标",
          _fr[10] == FLAG_DELTA_RESYNC and _rr == _er,
          f"flags=0x{_fr[10]:02x} raw={_rr} exp={_er}")
    _dw = SerialLink({"dry_run": False, "protocol": "v13", "send_hz": 60})
    _dw.dry = False
    _dw.ser = _DummySer()
    _dw.send(179.0, 0.0, False, 0, force=True)
    _dw.send(-179.0, 0.0, False, 0, force=True)
    _wrap_raw = _struct.unpack("<hh", _dw.ser.writes[-1][5:9])
    check("增量 yaw 过 ±180° 走回绕差分（179→-179 = +2°）",
          abs(_wrap_raw[0] - round(math.radians(2.0) / 1e-4)) <= 1, str(_wrap_raw))
    _da = SerialLink({"dry_run": False, "protocol": "v13", "send_hz": 60, "angle_mode": "abs"})
    _da.dry = False
    _da.ser = _DummySer()
    _da.send(17.5, -5.67, False, 0, force=True)
    _da.send(18.5, -5.17, False, 0, force=True)
    _ar = _struct.unpack("<hh", _da.ser.writes[-1][5:9])
    _ar_exp = (round(math.radians(18.5) / 1e-4), round(math.radians(-5.17) / 1e-4))
    check("angle_mode=abs 回退：帧仍为绝对角且无 RESYNC",
          _ar == _ar_exp and _da.ser.writes[-1][10] == 0, f"raw={_ar} flags=0x{_da.ser.writes[-1][10]:02x}")
    _bad_mode = False
    try:
        SerialLink({"dry_run": True, "angle_mode": "delta2"})
    except ValueError:
        _bad_mode = True
    check("非法 angle_mode 拒绝（只接受 delta/abs）", _bad_mode)
    _cfg_live_serial = yaml.safe_load(open(
        os.path.join(os.path.dirname(os.path.abspath(__file__)), "..",
                     "config", "competition_live.yaml"), encoding="utf-8"))["serial"]
    check("配置已迁移为绝对角语义 angle_mode=abs（2026-12-25 夜 delta→abs）",
          _cfg_live_serial.get("angle_mode") == "abs", str(_cfg_live_serial))
    # 8.6e abs 模式：主机累计绝对目标（增量→绝对值迁移）+ dry-run 绝对下发
    from autoaim.delta_pacer import AbsTargetAccumulator
    _acc = AbsTargetAccumulator(resync_gap_s=0.25)
    check("AbsTargetAccumulator：反馈未就绪不发（返回 None）", _acc.step(0.5, 0.2, 1.0, None, None) is None)
    _ty, _tpm = _acc.step(0.5, 0.2, 1.0, 5.0, 62.2)            # 首帧按反馈无扰起步（fb_yaw=5°, fb_pitch=62.2°）
    check("AbsTargetAccumulator 首帧无扰：target=fb+(dyaw, -dpitch)（编码器坐标 pitch 越小越抬头）",
          abs(_ty - 5.5) < 1e-9 and abs(_tpm - 62.0) < 1e-9 and _acc.resyncs == 1,
          f"target=({_ty},{_tpm})")
    _acc.commit(_ty, _tpm, 1.0)
    _ty2, _tp2 = _acc.step(0.3, 0.1, 1.01, 0.0, 0.0)           # 不超时：继续累计（忽略反馈参数）
    check("AbsTargetAccumulator 连续累计：+dyaw / -dpitch 同号约定",
          abs(_ty2 - 5.8) < 1e-9 and abs(_tp2 - 61.9) < 1e-9, f"target=({_ty2},{_tp2})")
    _acc.commit(_ty2, _tp2, 1.01)
    _ty3, _tp3 = _acc.step(0.1, 0.0, 1.50, -2.0, 60.0)         # 停发 >0.25s：按反馈重同步
    check("AbsTargetAccumulator 停发>0.25s 重同步反馈（bumpless，不甩旧目标）",
          abs(_ty3 - (-1.9)) < 1e-9 and abs(_tp3 - 60.0) < 1e-9 and _acc.resyncs == 2,
          f"target=({_ty3},{_tp3}) resyncs={_acc.resyncs}")
    _acc.commit(_ty3, _tp3, 1.50)
    _tcl, _pcl = _acc.step(50.0, -200.0, 1.51, None, None)     # 目标自限幅（协议余量）
    check("AbsTargetAccumulator 目标自限幅：yaw→+45.84°、pitch→+73.34°（协议建议余量，机械限位 47.86/76.05）",
          abs(_tcl - 45.84) < 1e-6 and abs(_pcl - 73.34) < 1e-6 and _acc.clamped >= 1,
          f"target=({_tcl},{_pcl}) clamped={_acc.clamped}")

    # 8.6f 2026-12-26 电控最终联调规范：预同步跟随编码器 + 反馈≤0.05s + 统一出口限速 + 恢复断言
    class _FakeSt:
        def __init__(self, yaw, pitch, age):
            self.valid = True
            self.yaw_deg = yaw
            self.pitch_deg = pitch
            self.t_recv = 100.0 - age
            self.status = 0x05
            self.fault = 5
    _g = AbsTargetAccumulator(resync_gap_s=0.25)
    check("abs 反馈新鲜度门限收紧至 ≤0.05s（0.05 通过、0.06 拒绝，不受 fault=5/status=0x05 影响）",
          _g.fb_is_fresh(_FakeSt(0.0, 55.8, 0.05), 100.0) and not _g.fb_is_fresh(_FakeSt(0.0, 55.8, 0.06), 100.0))
    _py, _pp = _g.step_presync(100.0, -3.0, math.degrees(0.975))   # ZERO 漂移后编码器在 0.975 rad
    check("非跟踪态预同步：目标=最新鲜编码器角且内部累加器同步到同一值",
          abs(_py - (-3.0)) < 1e-9 and abs(_pp - math.degrees(0.975)) < 1e-9 and _g.presync and abs(_g.p - _pp) < 1e-9)
    _g.commit(_py, _pp, 100.0)
    # 切入跟踪：给一个巨大的错误增量（企图一下跳 30°），step_track 出口限速必须拦住
    _now = 100.01
    _ty1, _tp1 = _g.step_track(20.0, -30.0, _now, -3.0, math.degrees(0.975))
    _max_step = math.degrees(1.0) * 0.01 + 1e-6
    check("恢复首帧不直通：巨大增量经 step_track 后首拍变化 ≤1.0 rad/s×dt，且与编码器差 <0.03 rad",
          abs(_tp1 - math.degrees(0.975)) <= _max_step and abs(math.radians(_tp1 - math.degrees(0.975))) < 0.03,
          f"tp1-fb={_tp1 - math.degrees(0.975):.4f}°")
    _g.commit(_ty1, _tp1, _now)
    _prev_p = _tp1
    _max_seen_jump_rad = 0.0
    # 本用例只验证出口限速：临时放宽软限位至 0–90° 隔离软限位干扰，随后恢复
    _saved_lim = _g.pitch_lim
    _g.pitch_lim = (0.0, 90.0)
    _s0 = _g.slew_clamped
    for _k in range(80):
        _now += 0.01
        _oy, _op = _g.step_track(0.0, 5.0, _now, -3.0, math.degrees(0.975))
        _max_seen_jump_rad = max(_max_seen_jump_rad, abs(math.radians(_op - _prev_p)))
        _g.commit(_oy, _op, _now)
        _prev_p = _op
    check("持续大误差 80 拍每相邻拍 |Δpitch| ≤1rad/s×dt≈0.01 rad，且 80/80 拍全部经出口限速（无跳变）",
          _max_seen_jump_rad <= math.radians(math.degrees(1.0) * 0.01) + 1e-6 and (_g.slew_clamped - _s0) == 80,
          f"max_jump={_max_seen_jump_rad:.6f} rad slew_clamped_delta={_g.slew_clamped - _s0}/80")
    _g.pitch_lim = _saved_lim
    # 安全断言：恢复窗口内目标与编码器差 >0.03 rad 强制改发编码器；窗口外不干预
    _g.recover_until = _now + 0.5
    _ay, _ap, _af = _g.apply_assert(_g.y, _g.p + 5.0, _now, _g.p)
    check("恢复窗口安全断言：|pitch_abs-fb|>0.03 rad 强制改发编码器 pitch 并计数",
          _af and abs(_ap - _g.p) < 1e-9 and _g.guard_forced == 1)
    _g.recover_until = _now - 0.01
    _ay2, _ap2, _af2 = _g.apply_assert(_g.y, _g.p + 5.0, _now, _g.p)
    check("恢复窗口结束后正常跟踪不被断言误拦", not _af2 and abs(_ap2 - (_g.p + 5.0)) < 1e-9)

    # 源码红线核查：serial_center 不得再在 abs 下发 (0,0)；_cs_send_safe 不得用 fault/status 触发重同步
    _root = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
    _sc_src = open(os.path.join(_root, "scripts", "serial_center.py"), encoding="utf-8").read()
    _ls_src = open(os.path.join(_root, "autoaim", "live_simfire.py"), encoding="utf-8").read()
    import ast as _ast
    # 用 AST 剔除 docstring 与注释，只扫描真实可执行代码，避免被“严禁 status/fault...”等说明文字误伤
    def _code_only(src, func_name=None):
        _tree = _ast.parse(src)
        _nodes = _tree.body
        if func_name is not None:
            for _n in _ast.walk(_tree):
                if isinstance(_n, _ast.FunctionDef) and _n.name == func_name:
                    _nodes = _n.body
                    break
        _lines = []
        for _n in _nodes:
            if isinstance(_n, _ast.Expr) and isinstance(_n.value, _ast.Constant) and isinstance(_n.value.value, str):
                continue
            _seg = _ast.get_source_segment(src, _n)
            if _seg:
                _lines.append("\n".join(l for l in _seg.splitlines() if not l.strip().startswith("#")))
        return "\n".join(_lines)
    _sc_code = _code_only(_sc_src)
    _cs_code = _code_only(_ls_src, "_cs_send_safe")
    check("serial_center 修复：abs 回中目标 pitch=62.5°（约1.09 rad），可执行代码不再写死 send(0.0, 0.0)",
          "ABS_HOME_PITCH_DEG = 62.5" in _sc_code and "link.send(0.0, 0.0" not in _sc_code)
    check("_cs_send_safe 可执行代码不用 status/fault 触发重同步，且含预同步+断言路径",
          "status" not in _cs_code and "fault" not in _cs_code and "step_presync" in _cs_code and "apply_assert" in _cs_code)

    # 2026-12-26 电控 yaw 目标碎跳治理：预同步/重同步与跟踪共用 _limit_to_ref（相对上一拍实发值硬限速）
    _sy = AbsTargetAccumulator(resync_gap_s=0.25, slew_yaw_rad_s=0.5)  # 0.5 rad/s -> 0.01s 拍最多 0.28648°
    _max_step_y = math.degrees(0.5 * 0.01)
    _oy0, _op0 = _sy.step_presync(1000.0, 0.0, 60.0)
    _sy.commit(_oy0, _op0, 1000.0)
    # 编码器突然比当前目标偏 10°，预同步不允许瞬跳回编码器
    _py1, _pp1 = _sy.step_presync(1000.01, 10.0, 60.0)
    check("预同步遇编码器偏差 10° 不瞬跳：首拍相对上一拍实发值变化 ≤0.5rad/s×dt（≈0.286°）",
          0.0 < _py1 < _max_step_y + 1e-6, f"py1={_py1:.4f} max_step={_max_step_y:.4f}")
    _sy.commit(_py1, _pp1, 1000.01)
    # 继续收敛 1.5s（150拍）→ 稳态后预同步值与编码器严格相等（ZERO→BACK 交接零误差）
    _tw = 1000.01
    for _k in range(150):
        _tw += 0.01
        _oy, _op = _sy.step_presync(_tw, 10.0, 60.0)
        _sy.commit(_oy, _op, _tw)
    check("预同步收敛稳态后目标=编码器（ZERO→BACK 切换缓存目标与编码器差=0）",
          abs(_oy - 10.0) < 1e-9 and abs(_sy.p - 60.0) < 1e-9, f"oy={_oy:.5f}")
    # 从预同步切回跟踪（当前累加目标与编码器有偏差）：首拍相对上一拍实发仍不超限速
    _ty_a, _tp_a = _sy.step_track(0.2, 0.0, _tw + 0.01, 10.0, 60.0)
    check("预同步→跟踪重同步不重置限速基准：切换首拍相对上一拍实发 ≤0.5rad/s×dt",
          abs(_ty_a - _oy) <= _max_step_y + 1e-6 and not _sy.presync,
          f"dy={( _ty_a - _oy ):.5f} max={_max_step_y:.5f}")
    # 随机 tick 间隔抖动下，任意 20ms 窗口内 yaw 目标移动 ≤ slew_yaw × 窗口时长
    _rng = __import__("random").Random(7)
    _t_cur = _tw
    _prev_sent = _ty_a
    _hist = [(_t_cur, _prev_sent)]
    _sy.commit(_ty_a, _tp_a, _t_cur)
    _worst_ratio = 0.0
    for _k in range(400):
        _dt = _rng.choice([0.006, 0.008, 0.01, 0.012, 0.015])
        _t_cur += _dt
        _inc = _rng.choice([-8.0, -4.0, 4.0, 8.0])  # 大幅来回猛推增量
        _oy, _op = _sy.step_track(_inc, 0.0, _t_cur, 10.0, 60.0)
        _sy.commit(_oy, _op, _t_cur)
        _hist.append((_t_cur, _oy))
        for _th, _vh in _hist:
            _w = _t_cur - _th
            if 0.018 <= _w <= 0.022:
                _ratio = abs(math.radians(_oy - _vh)) / max(_w, 1e-6)
                _worst_ratio = max(_worst_ratio, _ratio)
        while _hist and _t_cur - _hist[0][0] > 0.03:
            _hist.pop(0)
    check("随机 tick 抖动 + 大幅反向猛推下，任意 ~20ms 窗 |Δyaw|/窗长 恒 ≤0.5 rad/s（无补发突跳）",
          _worst_ratio <= 0.5 + 1e-6, f"max_rate={_worst_ratio:.5f} rad/s")

    # 2026-12-26 yaw 预测绝对目标直控（step_to_abs）：低速/匀速目标立即跟随，pitch 原增量不变，出口限速不破
    _sa = AbsTargetAccumulator(resync_gap_s=0.25, slew_yaw_rad_s=0.5)
    _oy, _op = _sa.step_presync(2000.0, 10.0, 60.0)
    _sa.commit(_oy, _op, 2000.0)
    # 期望目标匀速移动 20°/s（每 10ms +0.2°），切跟踪首拍从 _slew_ref 平滑走，不跳
    _tw = 2000.0
    _prev_y = _oy
    _max_dy20 = 0.0
    _pts = [(_tw, _oy)]
    for _k in range(50):
        _tw += 0.01
        _ty_des = 10.0 + 20.0 * (_tw - 2000.0)   # 目标真实位置（无额外 lead 时也以 20°/s 追）
        _oy, _op = _sa.step_to_abs(_ty_des, 0.05, _tw, 10.0, 60.0)
        _sa.commit(_oy, _op, _tw)
        _pts.append((_tw, _oy))
        _prev_y = _oy
    check("step_to_abs 匀速 20°/s 目标跟踪 0.5s 后收敛到目标附近（残差 <0.3°，不再慢爬）",
          abs(_pts[-1][1] - _ty_des) < 0.3, f"out={_pts[-1][1]:.3f} des={_ty_des:.3f}")
    # 阶跃 30° 目标：单拍变化 ≤0.5rad/s×dt（0.2865°），绝不瞬跳
    _y_b = _sa.last_out[0]
    _oy, _op = _sa.step_to_abs(_y_b + 30.0, 0.0, _tw + 0.01, 10.0, 60.0)
    check("step_to_abs 期望目标突跳 30° 时出口硬限速生效（首拍变化 ≤0.2865°）",
          abs(_oy - _y_b) <= math.degrees(0.5 * 0.01) + 1e-6, f"dy={_oy - _y_b:.4f}")
    # pitch 增量符号核对：dp>0（抬头增量）→ out_p 减小（编码器越小越抬头）
    _sa.commit(_oy, _op, _tw + 0.01)
    _p_b = _sa.p
    _oy2, _op2 = _sa.step_to_abs(_sa.last_out[0], 0.5, _tw + 0.02, 10.0, 60.0)
    check("step_to_abs 保持 pitch 原符号约定（dp>0 → pitch_abs 减小）", _op2 < _p_b and _p_b - _op2 <= math.degrees(1.0*0.01)+1e-6,
          f"dp_out={_op2 - _p_b:.4f}°")

    # 2026-12-26 回归红线：live_simfire 主循环不得引用不存在的 wrap180（真实名称为 _wrap180，曾因 NameError 一识别到板即崩），
    # 且 cs_pacer 必须在 _cs_send_safe 定义前完成占位绑定。
    import ast as _ast2
    _ls_tree = _ast2.parse(_ls_src)
    _wrap_calls = [n.func.id for n in _ast2.walk(_ls_tree)
                   if isinstance(n, _ast2.Call) and isinstance(n.func, _ast2.Name) and n.func.id == "wrap180"]
    check("live_simfire 无未定义 wrap180( 调用（统一使用已定义的 _wrap180）",
          len(_wrap_calls) == 0 and "_wrap180" in _ls_src.split("def main")[0], f"bad_calls={_wrap_calls}")
    check("_cs_send_safe 定义前已完成 cs_pacer = None 预绑定（消除启动瞬间闭包 NameError）",
          _ls_src.index("cs_pacer = None") < _ls_src.index("def _cs_send_safe"))
    _dabs = SerialLink({"dry_run": True, "protocol": "v13", "send_hz": 60, "angle_mode": "abs"}).open()
    _dabs.send(17.5, 62.0, False, 0, force=True)
    _dabs.send(22.5, 62.5, False, 0, force=True)
    check("dry_run abs：goal 直接等于绝对目标（22.5, 62.5），不做累加",
          abs(_dabs.goal_y - 22.5) < 1e-6 and abs(_dabs.goal_p - 62.5) < 1e-6,
          f"goal=({_dabs.goal_y:.3f},{_dabs.goal_p:.3f})")
    _dabs.close()
    # dry-run 模拟 C 板累加器：首帧 1.0/0.5、再发 1.2/0.4 后 goal 应等于绝对目标 1.2/0.4
    _drd = SerialLink({"dry_run": True, "protocol": "v13", "send_hz": 60}).open()
    _drd.send(1.0, 0.5, False, 0, force=True)
    _drd.send(1.2, 0.4, False, 0, force=True)
    check("dry_run 增量累加等价绝对目标（1.0/0.5→1.2/0.4）",
          abs(_drd.goal_y - 1.2) < 1e-6 and abs(_drd.goal_p - 0.4) < 1e-6,
          f"goal=({_drd.goal_y:.3f},{_drd.goal_p:.3f})")
    _drd.close()

    # 8.7 模式：follow 不开火，auto 才开火
    p_follow = Pipeline(cfg, fire=True, armed=True, log_path="/tmp/aa_follow.jsonl", mode="follow")
    s_follow = p_follow.run(1.5)
    check("follow 模式：0 发", s_follow["shots"] == 0, str(s_follow["shots"]))
    check("follow 模式：原因码 follow_mode",
          any(r.reason == "follow_mode" for r in p_follow.trace), "trace")

    # 8.8 到位判据：两轴各自 ≤0.1°（不是 max 共用阈值）
    from autoaim.pipeline import aligned_check
    ok1, _ = aligned_check(0.0, 0.0, 0.10, 0.10, 0.1, 0.1)
    ok2, _ = aligned_check(0.0, 0.0, 0.11, 0.05, 0.1, 0.1)
    ok3, _ = aligned_check(0.0, 0.0, 0.05, 0.11, 0.1, 0.1)
    check("到位：两轴都 ≤0.1° → 通过", ok1)
    check("到位：yaw 0.11° 单轴超限 → 拒绝", not ok2)
    check("到位：pitch 0.11° 单轴超限 → 拒绝", not ok3)

    # 8.9 启动前自动调曝光（大恒真机闭环，fake 相机验证）
    from autoaim.exposure_calib import calibrate_exposure

    class _FakeExpFeat:
        def __init__(self, owner):
            self.owner = owner
        def is_implemented(self):
            return True
        def set(self, v):
            self.owner.exp_set = float(v)

    class _FakeDev:
        def __init__(self, owner):
            self.owner = owner
            self.ExposureTime = _FakeExpFeat(owner)

    class _FakeFrame:
        def __init__(self, img):
            self.image = img

    class _FakeCam:
        def __init__(self, floor, k, exp0=15000.0):
            self.floor, self.k = float(floor), float(k)
            self.exp_set = float(exp0)
            self.cam = _FakeDev(self)
            self.gx = None
        def read(self):
            v = max(0.0, min(255.0, self.floor + self.k * self.exp_set))
            return _FakeFrame(np.full((8, 8, 3), v, dtype=np.uint8))

    _cc = {"exposure_us": 15000.0}
    _fc = _FakeCam(floor=20.0, k=0.00125)   # mean(15000)=38.75 -> target110 约 72000us
    _cr = calibrate_exposure(_fc, _cc, target_mean=110.0, exp_min=2000.0, exp_max=80000.0, tol=10.0)
    check("启动调曝光：暗场升曝光到目标亮度 ±10 并回写 cfg",
          _cr["converged"] and abs(_cr["mean"] - 110.0) <= 10.0
          and _cr["exposure_us"] == _cc["exposure_us"]
          and 64000 <= _cr["exposure_us"] <= 80000,
          f"exp={_cr['exposure_us']} mean={_cr['mean']} steps={len(_cr['steps'])}")
    _cc2 = {"exposure_us": 15000.0}
    _fc2 = _FakeCam(floor=20.0, k=0.0001)   # 到上限仍不够亮：应钳在 max
    _cr2 = calibrate_exposure(_fc2, _cc2, target_mean=110.0, exp_min=2000.0, exp_max=80000.0, tol=10.0)
    check("启动调曝光：极暗场景钳在上限 80000us",
          _cr2["exposure_us"] == 80000.0 and not _cr2["converged"]
          and _cc2["exposure_us"] == 80000.0,
          f"exp={_cr2['exposure_us']} mean={_cr2['mean']}")
    _cc3 = {"exposure_us": 80000.0}
    _fc3 = _FakeCam(floor=20.0, k=0.01, exp0=80000.0)  # 过曝场景：应降曝光回目标
    _cr3 = calibrate_exposure(_fc3, _cc3, target_mean=110.0, exp_min=2000.0, exp_max=80000.0, tol=10.0)
    check("启动调曝光：过曝场景降曝光到目标亮度",
          _cr3["converged"] and abs(_cr3["mean"] - 110.0) <= 10.0
          and _cr3["exposure_us"] < 20000.0,
          f"exp={_cr3['exposure_us']} mean={_cr3['mean']}")
    check("启动调曝光：非大恒相机自动跳过（不改 cfg）",
          calibrate_exposure(object(), {"exposure_us": 15000.0})["skipped"] is True)

    # 9. 看门狗
    link = SerialLink({"dry_run": True}).open()
    link.send(10.0, 2.0, False, 0)
    time.sleep(0.36)
    stt = link.state()
    check("dry MCU 看门狗回中", abs(stt.yaw_deg) < 0.05 and abs(stt.pitch_deg) < 0.05,
          f"{stt.yaw_deg:.2f}/{stt.pitch_deg:.2f}")
    check("dry MCU 看门狗 fault=3", stt.fault == 3, str(stt.fault))
    link.close()

    # 9.5 yaw 平滑/目标锁定
    from autoaim.yaw_filter import YawSmoother
    sm = YawSmoother(max_jump_deg=8.0, reacquire_frames=5)
    outs = [sm.update(20.0 if i % 2 == 0 else -20.0, i * 0.05) for i in range(40)]
    check("yaw 平滑：A/B 交替锁住 A", max(abs(o - 20.0) for o in outs[10:]) < 0.5,
          f"last={outs[-1]:+.2f}°")
    sm = YawSmoother(max_jump_deg=8.0, reacquire_frames=5)
    outs = [sm.update(20.0 if i < 10 else 45.0, i * 0.05) for i in range(30)]
    check("yaw 平滑：真实切换 5 帧后重捕", abs(outs[-1] - 45.0) < 0.5 and sm.reacquired == 1,
          f"last={outs[-1]:+.2f}° reacq={sm.reacquired}")
    sm = YawSmoother(alpha=0.3, beta=0.05, max_jump_deg=12.0)
    raw = [30.0 + (1.5 if i % 2 == 0 else -1.5) for i in range(20)]
    outs = [sm.update(v, i * 0.05) for i, v in enumerate(raw)]
    check("yaw 平滑：±1.5° 噪声被压平", max(abs(o - 30.0) for o in outs[10:]) < 1.0,
          f"range={min(outs[10:]):.2f}~{max(outs[10:]):.2f}")

    # 9.5b CV 卡尔曼：匀速目标角速度收敛 + 预测外推 + 跳变拒绝/重捕
    import random as _rnd
    from autoaim.yaw_filter import KalmanSmoother
    kf = KalmanSmoother(q_acc_dps2=250.0, r_meas_deg=0.20, max_jump_deg=12.0,
                        reacquire_frames=4, lead_rate_gate_dps=2.0)
    _rnd.seed(7)
    errs, preds = [], []
    for i in range(60):
        t = i / 70.0
        truth = 10.0 + 20.0 * t
        z = truth + _rnd.uniform(-0.25, 0.25)
        kf.update(z, t)
        if i >= 25:
            errs.append(abs(kf.yaw - truth))
            preds.append(abs(kf.predict(t + 0.04) - (truth + 20.0 * 0.04)))
    check("KF：匀速 20°/s 角速度跟踪（稳态角误差<0.35°）", max(errs) < 0.35, f"max={max(errs):.3f}°")
    check("KF：+40ms 预测外推误差<0.9°", max(preds) < 0.9, f"max={max(preds):.3f}°")
    kf2 = KalmanSmoother(max_jump_deg=8.0, reacquire_frames=4)
    _o = [kf2.update(15.0 if i % 2 == 0 else -15.0, i * 0.05) for i in range(20)]
    check("KF：A/B 交替（±15° 跳变）锁住 A", abs(_o[-1] - 15.0) < 0.5, f"last={_o[-1]:+.2f}°")
    kf3 = KalmanSmoother(max_jump_deg=8.0, reacquire_frames=4)
    _o = [kf3.update(10.0 if i < 6 else 30.0, i * 0.05) for i in range(14)]
    check("KF：持续真实切换 4 帧后重捕", abs(_o[-1] - 30.0) < 0.5 and kf3.reacquired >= 1,
          f"last={_o[-1]:+.2f}° reacq={kf3.reacquired}")
    kf4 = KalmanSmoother(q_acc_dps2=250.0, r_meas_deg=0.20, lead_rate_gate_dps=5.0)
    kf4.update(0.0, 0.0)
    kf4.update(0.02, 0.05)      # 0.4°/s 低于门限：不外推，避免放大噪声
    check("KF：低速(<rate_gate)预测不外推",
          abs(kf4.predict(0.25) - kf4.yaw) < 1e-9 and abs(kf4.rate) < 5.0,
          f"yaw={kf4.yaw:.4f} pred={kf4.predict(0.25):.4f} rate={kf4.rate:.2f}")
    kf5 = KalmanSmoother()
    kf5.update(50.0, 0.0)
    kf5.update(50.1, 0.014)
    kf5.soft_reset(70.0, 0.10)
    check("KF：soft_reset 对齐新目标且零速", abs(kf5.yaw - 70.0) < 1e-6 and kf5.rate == 0.0,
          f"yaw={kf5.yaw} rate={kf5.rate}")

    # 9.5c 上位机→C 板 帧触发发送线程（抖动三件套：帧触发 + 死区 + gate 连续确认）
    import threading as _thr
    from autoaim.command_tx import CommandSender
    _link = SerialLink({"dry_run": True, "protocol": "v13", "send_hz": 100}).open()
    _tx = CommandSender(_link, send_hz=60.0, link_delay_s=0.010,
                        frame_sync=True, deadband_deg=0.0).start()
    _t0 = time.perf_counter()
    while time.perf_counter() - _t0 < 0.40:
        _tx.publish_track(time.time(), 5.0, 20.0, 1.0, 2.0, lead_y_s=0.01, lead_p_s=0.01)
        time.sleep(0.015)
    _st = _tx.stats()
    _tx.publish_hold(5.0, 1.0)
    time.sleep(0.05)
    _tx.clear()
    time.sleep(0.05)
    _n_after_clear = _tx.sent
    time.sleep(0.05)
    _tx.stop()
    check("帧触发发送：66 Hz 输入 → 实测 ≥20 帧 / 50–80 Hz（无定时器空转）",
          _st["sent"] >= 20 and 50.0 <= _st["measured_hz"] <= 80.0,
          f"sent={_st['sent']} hz={_st['measured_hz']} max_dt={_st['max_interval_ms']}ms")
    check("帧触发发送：帧间隔抖动受控（max_interval < 25 ms）",
          0.0 < _st["max_interval_ms"] < 25.0, f"max={_st['max_interval_ms']}ms")
    check("帧触发发送：clear 后停发（看门狗回中）", _tx.sent == _n_after_clear,
          f"sent={_tx.sent} after_clear={_n_after_clear}")
    # 心跳保活：只发一帧后不再 publish，也要每 ~50 ms 续发（< 固件 300 ms 看门狗）
    _linkh = SerialLink({"dry_run": True, "protocol": "v13", "send_hz": 100}).open()
    _txh = CommandSender(_linkh, send_hz=60.0, link_delay_s=0.010,
                         frame_sync=True, deadband_deg=0.0, heartbeat_ms=50.0).start()
    _txh.publish_track(time.time(), 3.0, 0.0, 1.0, 0.0)
    time.sleep(0.18)
    _sth = _txh.stats()
    _txh.stop(); _linkh.close()
    check("帧触发发送：50 ms 心跳保活（0.18 s 内 ≥3 帧）",
          _sth["sent"] >= 3 and _sth["max_interval_ms"] < 90.0,
          f"sent={_sth['sent']} max_dt={_sth['max_interval_ms']}ms")
    # 静止死区 0.03°：<死区沿用旧值、≥死区才更新
    _linkd = SerialLink({"dry_run": True, "protocol": "v13", "send_hz": 100}).open()
    _txd = CommandSender(_linkd, send_hz=60.0, link_delay_s=0.0, max_extrap_s=0.0,
                         slew_dps=0.0, frame_sync=True, deadband_deg=0.03).start()
    _txd.publish_track(time.time(), 5.00, 0.0, 1.0, 0.0)
    time.sleep(0.03); _y1 = _txd._last_yaw_out
    _txd.publish_track(time.time(), 5.01, 0.0, 1.0, 0.0)
    time.sleep(0.03); _y2 = _txd._last_yaw_out
    _txd.publish_track(time.time(), 5.05, 0.0, 1.0, 0.0)
    time.sleep(0.03); _y3 = _txd._last_yaw_out
    _txd.stop(); _linkd.close()
    check("静止死区：+0.01° 被吞掉、+0.05° 正常更新",
          abs(_y1 - 5.00) < 1e-6 and abs(_y2 - 5.00) < 1e-6 and abs(_y3 - 5.05) < 1e-6,
          f"y1={_y1} y2={_y2} y3={_y3}")
    # rate-gate 连续 2 帧确认：首帧过门限不外推，第 2 帧才放行
    _kfg = KalmanSmoother(q_acc_dps2=250.0, r_meas_deg=0.20,
                          lead_rate_gate_dps=2.0, gate_confirm_frames=2)
    _kfg.update(0.0, 0.0)
    _kfg.update(0.30, 0.015)
    _r1 = _kfg.rate_for_extrap()
    _kfg.update(0.60, 0.030)
    _r2 = _kfg.rate_for_extrap()
    check("KF：rate-gate 连续 2 帧确认（首帧不外推、次帧放行）",
          _r1 == 0.0 and abs(_r2) > 2.0, f"r1={_r1} r2={_r2:.2f} rate={_kfg.rate:.2f}")
    # 帧间外推：t_ref 之后 40 ms 应发出 5.0+20°/s*0.04=5.8°（含 slew 限幅）
    _link2 = SerialLink({"dry_run": True, "protocol": "v13", "send_hz": 100}).open()
    _tx2 = CommandSender(_link2, send_hz=100.0, link_delay_s=0.010, slew_dps=540.0)
    _T = time.time()
    # 后验在 _T-0.04，tick 在 _T：t_eff=max(t_meas+0.005, _T+0.01) → 外推 0.05s → 5+20*0.05=6.0
    _tx2.publish_track(_T - 0.04, 5.0, 20.0, 1.0, 0.0, lead_y_s=0.005, lead_p_s=0.005)
    _c = _tx2._command_now(_T)
    # 无 lead 下限：t_eff=_T+0.01 → 外推 link_delay 0.01s → 5+20*0.01=5.2
    _tx2.publish_track(_T, 5.0, 20.0, 1.0, 0.0)
    _c2 = _tx2._command_now(_T)
    check("高频发送：帧间角速度外推 + lead/link 规则",
          _c is not None and _c2 is not None and abs(_c[0] - 6.0) < 0.1
          and abs(_c2[0] - 5.2) < 0.05,
          f"extrap={None if _c is None else round(_c[0],3)} link={None if _c2 is None else round(_c2[0],3)}")
    _link2.close()

    # 9.6 双装甲板锁定：短暂丢失不切换；A 回来后即使 conf 更低也保持 A
    from autoaim.target_lock import TargetLock
    from autoaim.types import Detection as _D
    def _det(x, conf, num="1"):
        return _D((float(x), 100.0, 60.0, 30.0), conf, num, num=num)
    lk = TargetLock(grace_s=0.2)
    A = _D((100.0, 100.0, 60.0, 30.0), 0.90, num="1")
    B = _D((400.0, 100.0, 60.0, 30.0), 0.50, num="2")
    sel, vis, lid = lk.update([A, B], 0.0)
    check("目标锁：首帧锁 A（两板等面积时按 conf 次级排序）",
          lid == 1 and sel is not None and abs(sel.conf - 0.90) < 1e-6,
          f"lock=T{lid} ranks={[(t, round(c,2)) for t, c, _ in lk.last_ranks]}")
    # 2026-12-24：双板按装甲板投影面积排序，大板优先（即使小板 conf 更高）
    lk_area = TargetLock(grace_s=0.2)
    _small_hi = _D((100.0, 100.0, 30.0, 20.0), 0.99, num="1")   # 面积 600
    _large_lo = _D((400.0, 100.0, 60.0, 30.0), 0.50, num="2")   # 面积 1800
    sel_a, vis_a, lid_a = lk_area.update([_small_hi, _large_lo], 0.0)
    check("目标锁：双板按面积排序（大板低 conf 仍优先于小板高 conf）",
          sel_a is not None and abs(sel_a.bbox[2] - 60.0) < 1e-6 and lid_a == 2
          and [t for t, _c, _r in lk_area.last_ranks] == [2, 1],
          f"lock=T{lid_a} ranks={[(t, c, r) for t, c, r in lk_area.last_ranks]}")
    # 2026-12-24 P0：云台摆动使同板偏离 ~90px 重新出现（超出原半径 86px）应续上原 ID
    lk_p0 = TargetLock(grace_s=0.25)
    _b0 = _D((300.0, 260.0, 57.0, 25.0), 0.70, num="1")
    _s0, _v0, _l0 = lk_p0.update([_b0], 0.0)
    _b1 = _D((390.0, 260.0, 57.0, 25.0), 0.70, num="1")
    _s1, _v1, _l1 = lk_p0.update([_b1], 0.03)
    check("目标锁 P0：锁定板丢失后偏 90px 重现续上原 ID（不新建航迹/不切板）",
          _l0 == _l1 and _s1 is not None and not lk_p0.switched_after_grace
          and len(lk_p0.tracks) == 1 and abs(_s1.center[0] - 418.5) < 1e-6,
          f"lock=T{_l0}->T{_l1} tracks={len(lk_p0.tracks)} sel={None if _s1 is None else _s1.center}")
    # 2026-12-24 P0：锁定板丢失后全新航迹（旧航迹已删）在 grace 内出现，按延续处理不切板
    lk_p0b = TargetLock(grace_s=0.25, max_lost_s=0.05)
    _c0 = _D((300.0, 260.0, 57.0, 25.0), 0.70, num="1")
    _, _, _lc0 = lk_p0b.update([_c0], 0.0)
    _c1 = _D((330.0, 265.0, 57.0, 25.0), 0.65, num="1")
    _sc1, _vc1, _lc1 = lk_p0b.update([_c1], 0.10)
    check("目标锁 P0：旧航迹被清理后同尺寸新航迹在 grace 内接续锁定",
          _lc0 == _lc1 and _sc1 is not None and not lk_p0b.switched_after_grace,
          f"lock=T{_lc0}->T{_lc1} sel={None if _sc1 is None else _sc1.center}")
    check("目标锁：首次锁定不是 grace 切换", lk.switched_after_grace is False,
          f"after_grace={lk.switched_after_grace}")
    # 2026-12-22：丢检 20ms（旧 60ms visible 窗口内）也不得返回旧框（防旧框+新云台角正反馈）
    sel_s, vis_s, lid_s = lk.update([], 0.02)
    check("目标锁：丢检不返回旧框（selected=None, visible 只收本帧命中）",
          sel_s is None and len(vis_s) == 0 and lid_s == 1,
          f"selected={sel_s} visible={len(vis_s)} lock=T{lid_s}")
    B2 = _D((400.0, 100.0, 60.0, 30.0), 0.60, num="2")
    sel, vis, lid = lk.update([B2], 0.10)
    check("目标锁：A 短暂丢失时保持不切", sel is None and lid == 1, f"selected={sel} lock=T{lid}")
    sel, vis, lid = lk.update([B2], 0.35)
    check("目标锁：超过 grace 才切到 B", sel is not None and lid == 2 and sel.conf > 0.5,
          f"lock=T{lid}")
    check("目标锁：grace 到期切换标记 switched_after_grace=True",
          lk.switched_after_grace is True, f"after_grace={lk.switched_after_grace}")
    A2 = _D((100.0, 100.0, 60.0, 30.0), 0.99, num="1")
    sel, vis, lid = lk.update([A2, B2], 0.40)
    check("目标锁：B 锁定期间 A 回来也不抢", sel is not None and lid == 2 and abs(sel.conf - 0.60) < 1e-6,
          f"lock=T{lid} selected_conf={None if sel is None else round(sel.conf,2)}")
    # 2026-12-22：云台旋转时的图像平移补偿（8° pitch × 23px/° = 184px > 140 匹配半径仍同 ID）
    lk2 = TargetLock(grace_s=0.3)
    c0 = _D((300.0, 300.0, 60.0, 30.0), 0.80, num="1")
    lk2.update([c0], 0.0)
    # 编码器坐标：dpitch=+8（pitch 增大=低头）→ 目标在画面中上移 184px（cy 减小）
    c1 = _D((300.0, 300.0 - 184.0, 60.0, 30.0), 0.80, num="1")
    sel_m, vis_m, lid_m = lk2.update([c1], 0.016, gimbal_delta=(0.0, 8.0), px_per_deg=23.0)
    check("目标锁：云台转动图像平移补偿（低头 dpitch>0 目标上移 184px 仍连续同 T1）",
          sel_m is not None and lid_m == 1 and len(lk2.tracks) == 1 and not lk2.switched,
          f"lock=T{lid_m} tracks={len(lk2.tracks)} switched={lk2.switched} motion_px={lk2.last_match_motion_px:.0f}")
    # 2026-12-22：grace 到期重捕优先同 num/color（保持在已锁板上）
    lk3 = TargetLock(grace_s=0.2)
    lk3.update([_D((100.0, 100.0, 60.0, 30.0), 0.90, num="1")], 0.0)
    sel_p, _, lid_p = lk3.update([
        _D((400.0, 100.0, 60.0, 30.0), 0.99, num="2"),
        _D((700.0, 100.0, 60.0, 30.0), 0.50, num="1"),
    ], 0.30)
    check("目标锁：grace 重捕两板等面积时优先同 num（选 num=1 而非 conf 更高的 num=2）",
          sel_p is not None and sel_p.bbox[0] > 650 and lk3.switched_after_grace is True,
          f"selected_x={None if sel_p is None else sel_p.bbox[0]} after_grace={lk3.switched_after_grace}")

    # 9.7 2026-12-22 晚 抗抖三条：跨板不串号 / 尺寸比门限 / 全局最近邻 / KF 重捕一致性 / 下发步进限幅
    # (1) 锁定小板丢检时，邻板大板（130px 外、宽 34→58）不得被锁定航迹吸走
    lk4 = TargetLock(grace_s=0.2)
    _A = _D((320.0, 260.0, 34.0, 25.0), 0.80, num="1")   # 小板
    _B = _D((450.0, 260.0, 58.0, 27.0), 0.70, num="1")   # 大板（面积更大，按面积排序首帧锁它）
    _s0, _v0, _l0 = lk4.update([_A, _B], 0.0)
    _s1, _v1, _l1 = lk4.update([_A], 0.017)              # 大板本帧丢检，只剩小板
    _lock_tr = next(t for t in lk4.tracks if t.tid == _l0)
    _small_tr = next(t for t in lk4.tracks if t.tid != _l0)
    check("目标锁：双板按面积首帧锁大板；大板丢检不被小板串号（尺寸+半径双门限）",
          _s0 is not None and abs(_s0.bbox[2] - 58.0) < 1e-6 and _l1 == _l0
          and _s1 is None and not _lock_tr.hit_now
          and abs(_small_tr.det.bbox[2] - 34.0) < 1e-6 and _small_tr.hit_now
          and len(_v1) == 1 and _v1[0].tid == _small_tr.tid,
          f"lock=T{_l0}/{_l1} sel1={_s1} small_hit={_small_tr.hit_now} vis={[v.tid for v in _v1]}")
    # (2) 尺寸比门限：同中心 20px 内、宽 30→70（比值 2.33>1.8）→ 不匹配旧航迹
    lk5 = TargetLock(grace_s=0.2, size_ratio_max=1.8)
    lk5.update([_D((300.0, 300.0, 30.0, 24.0), 0.9, num="1")], 0.0)
    _s5, _v5, _l5 = lk5.update([_D((300.0, 300.0, 70.0, 24.0), 0.9, num="1")], 0.017)
    check("目标锁：尺寸比门限拒绝同位置异常宽框（70/30=2.33>1.8）",
          _s5 is None and _l5 == 1 and len(lk5.tracks) == 2,
          f"lock=T{_l5} sel={_s5} tracks={len(lk5.tracks)}")
    # (3) 全局最近邻一对一：T1/T2 相距 65px、两检测分别在 55px/10px 处（半径 64px），
    #     按航迹顺序贪心会让 T1 抢 D_a 再让 D_b 变新航迹；全局最近邻应 T2↔D_a、T1↔D_b。
    lk6 = TargetLock(grace_s=0.2)
    lk6.update([_D((300.0, 300.0, 30.0, 24.0), 0.8, num="1"),
                _D((365.0, 300.0, 30.0, 24.0), 0.8, num="1")], 0.0)
    _s6, _v6, _l6 = lk6.update([_D((355.0, 300.0, 30.0, 24.0), 0.8, num="1"),
                                _D((240.0, 300.0, 30.0, 24.0), 0.8, num="1")], 0.017)
    _t6 = sorted(lk6.tracks, key=lambda t: t.tid)
    check("目标锁：全局最近邻一对一分配（T2↔近板、T1↔远板，不新开航迹）",
          len(_t6) == 2 and abs(_t6[0].center[0] - 255.0) < 1e-6
          and abs(_t6[1].center[0] - 370.0) < 1e-6 and all(t.hit_now for t in _t6),
          f"tracks={[(t.tid, round(t.center[0], 1), t.hit_now) for t in _t6]}")
    # (3b) 2026-12-25 双板防来回跳：大板优先 + 暂缓升级（连续3帧）＋同板换ID不切板 + 重复航迹屏蔽
    def _dd(x, y, w, h, conf, num="7"):
        return _D((float(x), float(y), float(w), float(h)), conf, num, num=num)
    lk7 = TargetLock(grace_s=0.25)
    _B7 = _dd(300, 300, 48, 23, 0.85)   # 大板 48x23
    _S7 = _dd(450, 300, 30, 22, 0.90)   # 小板 30x22（conf 更高仍应锁大板）
    _sel, _v, _lid = lk7.update([_B7, _S7], 0.0)
    _tid_big = _lid
    check("双板-1：同时可见按面积锁大板（小板 conf 更高也不选）",
          _sel is not None and abs(_sel.bbox[2] - 48.0) < 1e-6 and _lid == 1,
          f"lock=T{_lid} sel_w={None if _sel is None else _sel.bbox[2]}")
    # 大板漏 1 帧、只看到小板 → hold 不切
    _sel, _v, _lid = lk7.update([_dd(450, 300, 30, 22, 0.90)], 0.04)
    check("双板-2：大板偶发漏检 1 帧只看到小板 → 不切（selected=None 保持原锁）",
          _sel is None and _lid == _tid_big and not lk7.switched,
          f"lock=T{_lid} sel={_sel} switched={lk7.switched}")
    # 大板短暂丢失瞬间，小板以“新航迹”出现（conf 更高、尺寸比 0.66 在旧 1.8 门限内）
    # → 旧逻辑会借 grace 延续顶替；新逻辑紧尺寸 1.15 直接拒绝
    lk7b = TargetLock(grace_s=0.25, max_lost_s=0.2)
    lk7b.update([_dd(300, 300, 48, 23, 0.85)], 0.0)
    _sel, _v, _lid = lk7b.update([_dd(450, 300, 30, 22, 0.95)], 0.03)
    check("双板-3：大板丢失时小板新航迹不得借 grace 延续顶替（紧尺寸+邻板超半径）",
          _sel is None and _lid == 1 and not lk7b.switched,
          f"lock=T{_lid} sel={_sel} switched={lk7b.switched}")
    # 重复航迹屏蔽：锁定大板旁多出一条同尺寸旧副本，下一帧检测更靠近副本，仍归锁定航迹（不判丢检）
    lk7c = TargetLock(grace_s=0.25)
    lk7c.update([_dd(300, 300, 48, 23, 0.85), _dd(372, 300, 48, 23, 0.80), _dd(450, 300, 30, 22, 0.90)], 0.0)
    _sel, _v, _lid = lk7c.update([_dd(350, 300, 48, 23, 0.86)], 0.02)
    _dup = [t for t in lk7c.tracks if t.tid != _lid and t.tid != 3]
    check("双板-4：锁定板的同尺寸重复航迹不抢检测（锁定航迹连续命中，不 triggered 切换）",
          _sel is not None and _lid == 1 and not lk7c.switched and len(lk7c.tracks) >= 3
          and all(not t.hit_now for t in _dup),
          f"lock=T{_lid} sel={None if _sel is None else round(_sel.bbox[0])} "
          f"tracks={[(t.tid, t.hit_now) for t in lk7c.tracks]}")
    # 同板换 ID：锁定板旧航迹丢了（max_lost 小），原地出现同尺寸新航迹 → 静默接续（switched=False, reidentified=True）
    lk7d = TargetLock(grace_s=0.25, max_lost_s=0.02)
    lk7d.update([_dd(300, 300, 48, 23, 0.85)], 0.0)
    _s_miss, _v_miss, _l_miss = lk7d.update([], 0.03)     # 漏检且旧航迹被清理
    _sel, _v, _lid = lk7d.update([_dd(305, 300, 48, 23, 0.85)], 0.06)   # 原地同尺寸重现 → 新 ID
    check("双板-5：同板换ID静默接续（不标 switched，不触发平滑器复位）",
          _s_miss is None and _sel is not None and lk7d.reidentified and not lk7d.switched
          and _lid != 1 and abs(_sel.bbox[2] - 48.0) < 1e-6,
          f"miss={_s_miss} lock=T{_l_miss}->T{_lid} reid={lk7d.reidentified} switched={lk7d.switched}")
    # ---- 2026-12-26 旋转双板“正对相机/受击面优先”选择规则 ----
    # 6) 驻留保护（初锁后 0.35s 内即使邻板更宽也不立即跳），驻留满 + 连续确认后切到更正板
    lk8 = TargetLock(grace_s=0.25)
    _sel, _v, _lid = lk8.update([_dd(300, 300, 48, 23, 0.85), _dd(460, 300, 44, 23, 0.90)], 0.0)
    check("双板-6：同时可见先锁面积大的板", _sel is not None and _lid == 1 and abs(_sel.bbox[2] - 48.0) < 1e-6,
          f"lock=T{_lid} w={None if _sel is None else _sel.bbox[2]}")
    _early_sw = 0
    _t_cur = 0.0
    for _k in range(8):  # t = 0.02 .. 0.16（均在新窄锁驻留 0.20s 内）
        _t_cur = round(0.02 * (_k + 1), 4)
        _lw_early = 48.0 - (26.0 * min(1.0, (_k + 1) / 8.0))
        _sel, _v, _lid = lk8.update([_dd(300, 300, _lw_early, 23, 0.80), _dd(462, 300, 46, 23, 0.90)], _t_cur)
        if _t_cur < 0.20 - 1e-6:
            _early_sw += int(lk8.switched)
    check("双板-6b：初锁驻留期（0.20s）内锁定板变窄、邻板更宽 → 驻留未满不立即切（防抖）",
          _early_sw == 0 and _lid == 1 and _sel is not None and abs(_sel.bbox[2] - 22.0) < 1e-3,
          f"early_sw={_early_sw} lock=T{_lid} t={_t_cur} w={None if _sel is None else _sel.bbox[2]}")
    for _tt in (0.18, 0.20, 0.22, 0.24):
        _sel, _v, _lid = lk8.update([_dd(300, 300, 22, 23, 0.80), _dd(462, 300, 46, 23, 0.90)], _tt)
    check("双板-6c：驻留满且邻板压倒性更正（46 vs 22，w比/面积比2.09）连续确认 → 切到更正对的大受击面板",
          lk8.switched or (lk8.locked_id == 2 and abs(_sel.bbox[0] - 462.0) < 1e-3),
          f"lock={lk8.locked_id} x={None if _sel is None else _sel.bbox[0]}")
    _sw_t7 = 0.24 if lk8.locked_id == 2 else 0.24
    _back_sw = 0
    for _t in (0.27, 0.29, 0.31):
        # 刚切到宽板（宽≥38px，驻留 0.28s）后驻留期内旧板短暂回到 50px → 不切回
        _sel, _v, _lid = lk8.update([_dd(300, 300, 50, 23, 0.85), _dd(462, 300, 44, 23, 0.88)], _t)
        _back_sw += int(lk8.switched)
    check("双板-7：切换到更正面板后驻留内不被旧板短暂回宽拉回去（不回摆）",
          _back_sw == 0 and _sel is not None and abs(_sel.bbox[0] - 462.0) < 1e-6,
          f"back_sw={_back_sw} lock={lk8.locked_id} x={None if _sel is None else _sel.bbox[0]}")

    # 7) 用户场景复现：一板往前转（30→50px 越走越正）、一板往后转（34→12px 越走越侧），
    #    初锁落在往后转那块（34>30 面积略大），后续应受控切到往前转正那块且只切一次、不来回跳。
    lk_rot = TargetLock(grace_s=0.25)
    lk_rot.update([_dd(300, 300, 34, 23, 0.85), _dd(440, 300, 30, 23, 0.85)], 0.0)
    _n_face_sw = 0
    _first_sw_t = None
    _sel_w_end = None
    for _k in range(1, 98):  # 97 帧 @65Hz ≈ 1.5s 旋转过程
        _tt = round(_k / 65.0, 6)
        _lw = 34.0 - 22.0 * (_k / 97.0)   # 往后转：34 → 12px
        _cw = 30.0 + 20.0 * (_k / 97.0)   # 往前转：30 → 50px
        _sel, _v, _lid = lk_rot.update(
            [_dd(300.0 - 10.0 * _k / 97.0, 300, _lw, 23, 0.85),
             _dd(440.0 + 10.0 * _k / 97.0, 300, _cw, 23, 0.88)], _tt)
        if lk_rot.switched:
            _n_face_sw += 1
            if _first_sw_t is None:
                _first_sw_t = _tt
        if _k == 97:
            _sel_w_end = float(_sel.bbox[2]) if _sel is not None else 0.0
    check("双板-旋转向：一板前转一板后转 → 从后转板切到前转板（仅 1 次切换，末帧锁最宽的 ~50px 正板）",
          _n_face_sw == 1 and _first_sw_t is not None and 0.14 <= _first_sw_t <= 0.45 and _sel_w_end > 48.0,
          f"n_sw={_n_face_sw} first_sw_t={_first_sw_t} end_w={_sel_w_end}")

    # 7b) 两块板正面程度接近（宽比 <1.25）→ 长时间保持原锁不切换（迟滞抗抖）
    lk_hys = TargetLock(grace_s=0.25)
    lk_hys.update([_dd(300, 300, 34, 23, 0.85), _dd(460, 300, 37, 23, 0.88)], 0.0)
    _hys_sw = 0
    for _k in range(1, 60):
        _hys_sw += int(lk_hys.update([_dd(300, 300, 34, 23, 0.85), _dd(460, 300, 37, 23, 0.88)],
                                     _k / 30.0)[0] is not None and lk_hys.switched)
    check("双板-迟滞：两板宽比接近（37/34=1.09 < 1.25）持续 2s 也不切", _hys_sw == 0, f"hys_sw={_hys_sw}")

    # 云台运动补偿方向回归（2026-12-26 实测 dx=+dyaw*px, dy=-dpitch*px）：快速大角度转动云台不丢锁、selected 持续非空
    # 用标准单次调用序列严格断言每帧 selected 非 None
    _ppd = 22.7
    lk_g2 = TargetLock(grace_s=0.25)
    lk_g2.update([_dd(400, 300, 52, 23, 0.92)], 0.0, gimbal_delta=(0.0, 0.0), px_per_deg=_ppd)
    _none_cnt = 0
    for _k in range(1, 20):
        _tt = round(_k * 0.012, 5)
        _sel, _vis, _lid = lk_g2.update(
            [_dd(400 + 34.05 * _k, 300 + 9.08 * _k, 52, 23, 0.92)], _tt,
            gimbal_delta=(1.5, -0.4), px_per_deg=_ppd)
        if _sel is None or _lid != lk_g2.locked_id:
            _none_cnt += 1
    check("云台补偿方向修正：yaw 每帧+1.5°(像素右移)、pitch 每帧-0.4°(像素下移)持续 20 帧锁定航迹不掉、selected 每帧非 None",
          _none_cnt == 0, f"none_cnt={_none_cnt}")

    # 8) 锁定板真正消失超过 grace 才重选，且仍按面积优先（选大板）
    lk8c = TargetLock(grace_s=0.25)
    lk8c.update([_dd(300, 300, 48, 23, 0.85), _dd(460, 300, 40, 23, 0.85)], 0.0)
    lk8c.update([_dd(300, 300, 48, 23, 0.85), _dd(460, 300, 40, 23, 0.85)], 0.05)
    _sel, _v, _lid = lk8c.update([_dd(460, 300, 48, 23, 0.92)], 0.45)
    check("双板-8：锁定板超时消失后按面积重选大板（switched_after_grace）",
          _sel is not None and abs(_sel.bbox[2] - 48.0) < 1e-6 and lk8c.switched_after_grace,
          f"lock=T{_lid} w={None if _sel is None else _sel.bbox[2]} ag={lk8c.switched_after_grace}")

    # 9/10) 锁窄板(14×23) → 新出现宽板(48×23)：候选须先稳定 hits≥3 且连续确认 4 帧才切，切后不回头
    lk10b = TargetLock(grace_s=0.25)
    lk10b.update([_dd(300, 300, 14, 23, 0.85)], 0.0)
    _sw_first3 = 0
    _switched_at = None
    for _k in range(1, 9):
        _tt = round(0.40 + 0.02 * (_k - 1), 4)   # t = 0.40, 0.42, ..., 0.54
        _sel, _v, _lid = lk10b.update([_dd(300, 300, 14, 23, 0.85), _dd(460, 300, 48, 23, 0.80)], _tt)
        if _k <= 3:
            _sw_first3 += int(lk10b.switched)
        if lk10b.switched and _switched_at is None:
            _switched_at = _tt
    check("双板-9：锁窄板时宽板(48px)出现 → 前 3 帧（航迹未稳）不切，确认完成后切到宽板",
          _sw_first3 == 0 and _switched_at is not None and abs(_sel.bbox[2] - 48.0) < 1e-6
          and lk10b.locked_id == _lid and _switched_at >= 0.44,
          f"sw_first3={_sw_first3} switched_at={_switched_at} w={_sel.bbox[2]}")
    _sel2, _v2, _lid4 = lk10b.update([_dd(300, 300, 14, 23, 0.85), _dd(460, 300, 48, 23, 0.80)], 0.60)
    check("双板-10：切换到宽板后保持，不再因窄板可见切回", _sel2 is not None
          and abs(_sel2.bbox[2] - 48.0) < 1e-6 and not lk10b.switched,
          f"sel_w={None if _sel2 is None else _sel2.bbox[2]}")
    # (4) KF 重捕：双板交替（相距 5.7°，单帧 < max_jump 12°）不得被累计成“稳定新目标”；
    #     持续真实切板 4 帧才重捕，且保留角速度估计（不再 snap 清零 rate）
    kf6 = KalmanSmoother(q_acc_dps2=250.0, r_meas_deg=0.20, max_jump_deg=12.0,
                         reacquire_frames=4, reacquire_tol_deg=2.0)
    kf6.update(0.0, 0.0)
    for i in range(1, 30):
        kf6.update(0.0 + (5.7 if i % 2 == 0 else 0.0), i * 0.02)
    check("KF：双板交替 ±5.7° 不触发重捕（候选一致性门限 2°）",
          kf6.reacquired == 0, f"reacq={kf6.reacquired} yaw={kf6.yaw:+.2f}")
    kf7 = KalmanSmoother(q_acc_dps2=30.0, r_meas_deg=0.30, max_jump_deg=12.0,
                         reacquire_frames=4, reacquire_tol_deg=2.0, lead_rate_gate_dps=2.0)
    for i in range(80):
        _t = i / 60.0
        kf7.update(10.0 + 5.0 * _t + _rnd.uniform(-0.05, 0.05), _t)
    _r7 = kf7.rate
    for i in range(80, 84):
        _t = i / 60.0
        kf7.update(10.0 + 5.0 * _t + 5.7 + _rnd.uniform(-0.05, 0.05), _t)
    # 2026-12-24 P1：重捕后清旧角速度并关闭外推门控（旧速度会把新目标指令推过头，产生 4-14° 起跳）
    check("KF：真实切板 4 帧后重捕且清旧角速度（P1 防旧速度外推推过头）",
          kf7.reacquired == 1 and _r7 > 3.0 and abs(kf7.rate) < 0.1 * _r7
          and kf7.rate_for_extrap() == 0.0,
          f"reacq={kf7.reacquired} rate={kf7.rate:.2f} before={_r7:.2f} extrap={kf7.rate_for_extrap():.2f}")
    # (5) 下发逐帧步进限幅：单帧 30° 阶跃被拆成 ~1.4°/步（60Hz 折算）的平滑斜坡
    _linkS = SerialLink({"dry_run": True, "protocol": "v13", "send_hz": 100}).open()
    _txS = CommandSender(_linkS, send_hz=60.0, link_delay_s=0.0, max_extrap_s=0.0,
                         slew_dps=540.0, frame_sync=True, deadband_deg=0.0,
                         max_step_deg=1.4).start()
    _txS.publish_track(time.time(), 0.0, 0.0, 0.0, 0.0)
    time.sleep(0.017)
    _ys0 = _txS._last_yaw_out
    _txS.publish_track(time.time(), 30.0, 0.0, 0.0, 0.0)
    time.sleep(0.017)
    _ys1 = _txS._last_yaw_out
    _txS.publish_track(time.time(), 30.0, 0.0, 0.0, 0.0)
    time.sleep(0.017)
    _ys2 = _txS._last_yaw_out
    _txS.stop(); _linkS.close()
    check("下发步进限幅：30° 阶跃单步 ≤~1.4–2.6°（按 dt 折算 84°/s），不直接跳到 30°",
          _ys0 is not None and _ys1 is not None and _ys2 is not None
          and 0.5 < _ys1 < 2.6 and 0.5 < (_ys2 - _ys1) < 2.6 and _ys2 < 10.0,
          f"y0={_ys0} y1={_ys1} y2={_ys2}")
    # (6) P1：clear() 后保留下发基线（重捕不绕过限幅）
    _linkC = SerialLink({"dry_run": True, "protocol": "v13", "send_hz": 100}).open()
    _txC = CommandSender(_linkC, send_hz=60.0, link_delay_s=0.0, max_extrap_s=0.0,
                         slew_dps=540.0, frame_sync=True, deadband_deg=0.0,
                         max_step_deg=1.4, pitch_lowpass_tau_s=0.0).start()
    _txC.publish_track(time.time(), 0.0, 0.0, 0.0, 0.0)
    time.sleep(0.02)
    _txC.publish_hold(0.0, 0.0)
    time.sleep(0.02)
    _txC.clear()
    time.sleep(0.10)
    _yb = _txC._last_yaw_out
    _txC.publish_track(time.time(), 10.0, 0.0, 0.0, 0.0)
    time.sleep(0.02)
    _ya = _txC._last_yaw_out
    _txC.stop(); _linkC.close()
    check("P1：clear() 后保留基线，重捕首帧仍受步进限幅（0→10° 不直接跳，≤~4.2°）",
          _yb is not None and _ya is not None and 0.3 < (_ya - _yb) < 5.0,
          f"before={_yb} after={_ya}")
    # (7) P1：pitch 下发一阶低通压 15–30Hz 锯齿（±2° 交替噪声峰值明显降低），yaw 默认直通
    _linkL = SerialLink({"dry_run": True, "protocol": "v13", "send_hz": 100}).open()
    _txL = CommandSender(_linkL, send_hz=60.0, link_delay_s=0.0, max_extrap_s=0.0,
                         slew_dps=0.0, frame_sync=True, deadband_deg=0.0,
                         pitch_deadband_deg=0.0, max_step_deg=0.0,
                         pitch_lowpass_tau_s=0.05).start()
    _txL.publish_track(time.time(), 0.0, 0.0, 0.0, 0.0)
    time.sleep(0.02)
    _pk = 0.0
    for _v in (2.0, 0.0, 2.0, 0.0, 2.0, 0.0):
        _txL.publish_track(time.time(), 0.0, 0.0, _v, 0.0)
        time.sleep(0.017)
        _pk = max(_pk, abs(_txL._last_pitch_out or 0.0))
    _txL.stop(); _linkL.close()
    check("P1：pitch 低通（τ=50ms）将 ±2°/帧 锯齿峰值压到 ≤1.2°，不直通 2°",
          0.25 < _pk <= 1.2, f"peak={_pk:.2f}")
    # (8) P1：pitch 分轴死区 0.12°（yaw 0.03°）：pitch +0.08° 被吞、+0.25° 更新
    _linkD2 = SerialLink({"dry_run": True, "protocol": "v13", "send_hz": 100}).open()
    _txD2 = CommandSender(_linkD2, send_hz=60.0, link_delay_s=0.0, max_extrap_s=0.0,
                          slew_dps=0.0, frame_sync=True, deadband_deg=0.03,
                          pitch_deadband_deg=0.12, max_step_deg=0.0,
                          yaw_lowpass_tau_s=0.0, pitch_lowpass_tau_s=0.0).start()
    _txD2.publish_track(time.time(), 5.0, 0.0, 1.0, 0.0)
    time.sleep(0.02); _p1 = _txD2._last_pitch_out
    _txD2.publish_track(time.time(), 5.0, 0.0, 1.08, 0.0)
    time.sleep(0.02); _p2 = _txD2._last_pitch_out
    _txD2.publish_track(time.time(), 5.0, 0.0, 1.25, 0.0)
    time.sleep(0.02); _p3 = _txD2._last_pitch_out
    _txD2.stop(); _linkD2.close()
    check("P1：pitch 死区 0.12°（+0.08 吞掉、+0.25 更新）",
          abs(_p1 - 1.0) < 1e-6 and abs(_p2 - 1.0) < 1e-6 and abs(_p3 - 1.25) < 1e-6,
          f"p1={_p1} p2={_p2} p3={_p3}")
    # (9) P1：KF r_scale 放大测量方差 → 单帧离群对后验影响更小
    _kfa = KalmanSmoother(q_acc_dps2=6.0, r_meas_deg=0.9, max_jump_deg=12.0)
    _kfb = KalmanSmoother(q_acc_dps2=6.0, r_meas_deg=0.9, max_jump_deg=12.0)
    for _i in range(20):
        _kfa.update(0.0, _i * 0.0167)
        _kfb.update(0.0, _i * 0.0167)
    _kfa.update(2.0, 20 * 0.0167, r_scale=9.0)
    _kfb.update(2.0, 20 * 0.0167, r_scale=1.0)
    check("P1：KF r_scale=9 时单帧 2° 离群对后验影响显著小于 r_scale=1",
          abs(_kfa.yaw) < abs(_kfb.yaw) * 0.6,
          f"yaw_scaled={_kfa.yaw:.3f} yaw_normal={_kfb.yaw:.3f}")

    # 9.5d 重装实测弹速 12 m/s：配置 v0=12；Predictor(tof) 口径仍按距离 ToF 计算
    from autoaim.predictor import Predictor, Track
    from autoaim.live_simfire import _build_parser as _ls_parser
    _b12 = Ballistics(12.0, 0.0043965, 9.81, 0.165, pre_fire_s=0.122)
    _b16 = Ballistics(16.0, 0.0043965, 9.81, 0.165, pre_fire_s=0.122)
    _tr38 = Track(valid=True, yaw_deg=0.0, pitch_deg=0.0, yaw_rate=20.0, pitch_rate=0.0,
                  distance_m=3.8, dist_rate=0.0, stamp=0.0)
    _p12 = Predictor(_b12, lead_mode="tof").solve(_tr38)
    _p16 = Predictor(_b16, lead_mode="tof").solve(_tr38)
    _tof12 = _b12.solve(3.8).flight_s
    check("12 m/s 弹速：3.8 m ToF≈0.32 s，Predictor(tof) yaw lead=ω·ToF",
          abs(_p12.t_lead_s - _tof12) < 1e-9
          and abs(_p12.yaw_deg - 20.0 * _tof12) < 1e-6 and _p12.yaw_deg > _p16.yaw_deg * 1.25,
          f"tof12={_tof12:.4f}s yaw_lead12={_p12.yaw_deg:.3f}° vs v0=16 {_p16.yaw_deg:.3f}°")
    # CommandSender 步进限幅（合成/稳定版）：60Hz 1.4°/步；20fps k 上限 3 → 4.2°（不随低帧率缩小到 0.5 倍）
    _txL2 = CommandSender(None, max_step_deg=1.4)
    _txL2._last_yaw_out, _txL2._last_pitch_out = 0.0, 0.0
    _s60 = _txL2._step_limit(30.0, 0.0, 1.0 / 60.0)[0]
    _s20 = _txL2._step_limit(30.0, 0.0, 0.05)[0]
    check("步进限幅：60Hz 1.4°/步；20fps k 上限 3 → 4.2°（等效 84°/s 不缩水）",
          abs(_s60 - 1.4) < 1e-6 and abs(_s20 - 4.2) < 1e-6, f"s60={_s60:.3f} s20={_s20:.3f}")
    # CommandSender pitch 死区 0.12°（follow_test 稳定版默认）：+0.08 吞掉、+0.25 更新
    _txP = CommandSender(None, deadband_deg=0.03, pitch_deadband_deg=0.12,
                         pitch_lowpass_tau_s=0.0)
    _txP._last_yaw_out, _txP._last_pitch_out = 0.0, 1.0
    _p_sw = _txP._deadband(0.0, 1.08)[1]
    _p_up = _txP._deadband(0.0, 1.25)[1]
    check("pitch 死区 0.12°：+0.08 吞掉、+0.25 更新（稳定版 follow_test 口径）",
          abs(_p_sw - 1.0) < 1e-9 and abs(_p_up - 1.25) < 1e-9, f"sw={_p_sw} up={_p_up}")
    # CLI 默认（稳定版回退 + 2026-12-25 治理/分离预测）
    _pa = _ls_parser().parse_args([])
    check("live 默认：中心伺服 0.14/0.5/0.12；kd=0.12；发送 100Hz；治理开(coast 3/0.12s、重捕 3)；自适应增益开；分离预测开 ff=0.6",
          _pa.center_servo is False
          and abs(_pa.center_kp - 0.14) < 1e-9 and abs(_pa.center_yaw_kp - 0.14) < 1e-9
          and abs(_pa.center_max_step - 0.5) < 1e-9 and abs(_pa.center_deadband - 0.12) < 1e-9
          and abs(_pa.center_kd - 0.12) < 1e-9 and abs(_pa.center_send_hz - 100.0) < 1e-9
          and abs(_pa.gain_mid_kp_scale - 1.4) < 1e-9 and abs(_pa.gain_mid_step_scale - 1.6) < 1e-9
          and abs(_pa.gain_far_kp_scale - 1.7) < 1e-9 and abs(_pa.gain_far_step_scale - 2.5) < 1e-9
          and _pa.governor and _pa.coast_frames == 3 and abs(_pa.coast_s - 0.12) < 1e-9
          and _pa.reacquire_frames == 3 and _pa.gain_adaptive and _pa.pred_split
          and abs(_pa.pred_ff_scale - 0.6) < 1e-9
          and abs(_pa.tx_max_step - 1.4) < 1e-9 and abs(_pa.tx_pitch_deadband - 0.12) < 1e-9
          and abs(_pa.tx_pitch_tau_ms - 50.0) < 1e-9,
          f"gov={_pa.governor} coast={_pa.coast_frames}/{_pa.coast_s} ff={_pa.pred_ff_scale} "
          f"pdb={_pa.tx_pitch_deadband} tau={_pa.tx_pitch_tau_ms} step={_pa.tx_max_step}")
    # 2026-12-25 夜：100Hz DeltaPacer —— 一帧提交的总增量按 100Hz 摊平发完，总量严格守恒；
    # freeze 只发 0；实测节拍 ~100Hz（对照：旧主循环直发+30ms 门限只有 22–25 Hz）
    import time as _time
    from autoaim.delta_pacer import DeltaPacer
    _sent = []
    _pac = DeltaPacer(lambda dy, dp: (_sent.append((_time.monotonic(), dy, dp)) or True), hz=100.0)
    _t0 = _time.monotonic()
    for _k in range(12):                      # 模拟 65fps 相机帧：每 15.4ms 提交一次
        _pac.submit(0.071, 0.020, 0.0154)
        _time.sleep(0.0154)
    _t1 = _time.monotonic()
    _time.sleep(0.05)
    _ys = sum(x[1] for x in _sent); _ps = sum(x[2] for x in _sent)
    _n_win = sum(1 for x in _sent if x[0] <= _t1)
    _rate = _n_win / max(1e-6, _t1 - _t0)
    check("DeltaPacer 100Hz：12 帧(15.4ms/帧)提交总量 0.852/0.240°，发出总和相等(±1e-6)、无零拍空隙、实测 80–120Hz",
          abs(_ys - 12 * 0.071) < 2e-6 and abs(_ps - 12 * 0.020) < 2e-6
          and 80.0 <= _rate <= 120.0 and _pac.stats()["send_fail"] == 0,
          f"sum=({_ys:.4f},{_ps:.4f}) ticks={len(_sent)} n_win={_n_win} rate={_rate:.1f}Hz")
    _sent.clear()
    _pac.freeze()
    _time.sleep(0.06)
    _nf = len(_sent)
    check("DeltaPacer.freeze：冻结后只发 0 增量（C 板保持不动），仍按节拍保活",
          _nf >= 3 and all(abs(x[1]) < 1e-12 and abs(x[2]) < 1e-12 for x in _sent),
          f"n={_nf} sample={_sent[:2]}")
    _pac.close()
    # 2026-12-26 发射律重写：旧 ticks_left 法在 65fps（dt=1.5 拍）下 ticks_left≡1 →
    # 每帧总增量下一拍整发、其余拍发 0（复放 trace 实测零拍 37.5%、粗糙度 1.10）。
    # 新法按速率发：emit = rate·period + 0.2·pending，零拍 0、粗糙 <0.30、flush 后总量守恒。
    from autoaim.delta_pacer import pacer_emit
    _pend = 0.0; _outs = []; _uu = 0.14 * (0.0152 / 0.030) * 0.5
    for _k in range(60):                      # 恒定 15.2ms 帧 / 10ms 拍
        _pend += _uu; _r = _uu / 0.0152
        for _ in range(2):
            _dy, _dp, _pend, _ = pacer_emit(_pend, 0.0, _r, 0.0, 0.01, 0.2, 1.5, False)
            _outs.append(_dy)
    _body = _outs[6:]
    _z = sum(1 for v in _body if abs(v) < 1e-12)
    _rough = sum(abs(_body[i] - _body[i - 1]) for i in range(1, len(_body))) / sum(abs(v) for v in _body)
    _total = sum(_outs) + pacer_emit(_pend, 0.0, 0.0, 0.0, 0.01, 0.2, 1.5, flush=True)[0]
    check("pacer_emit 速率发射：恒定 15.2ms 帧/10ms 拍 → 零拍=0、粗糙度<0.30（旧法 37.5%/1.10）、flush 后总量=60×u 守恒",
          _z == 0 and _rough < 0.30 and abs(_total - 60 * _uu) < 1e-9,
          f"zero={_z} rough={_rough:.3f} total={_total:.5f} expect={60*_uu:.5f}")
    check("pacer_emit 单拍限幅：0.6° 余量留 pending 下拍继续（不丢总量）",
          abs(pacer_emit(0.6, 0.0, 0.0, 0.0, 0.01, 0.2, 0.25, flush=True)[0] - 0.25) < 1e-12
          and abs(pacer_emit(0.6, 0.0, 0.0, 0.0, 0.01, 0.2, 0.25, flush=True)[2] - 0.35) < 1e-12,
          "flush clamp keep remainder")
    # ROI 边距：两板相距 115–160px，锁窄板时 ROI 不能再把大板裁掉（margin ≥ 160px）
    _lsrc = open(os.path.join(root, "autoaim", "live_simfire.py"), encoding="utf-8").read()
    check("ROI 边距下限 210px（中心±210 完整覆盖 115–160px 外另一块板含板宽，切换不裁板）",
          "margin = max(210, int(2.5 * max(bw, bh)))" in _lsrc)
    # 2026-12-26：窗口 B 预览按需渲染（render_fire_view 实测 4.66ms/帧；旧逻辑只要 B 订阅就每帧跑）
    check("窗口 B 预览按需渲染：need_b_render（编码线程取走上一帧才渲染下一帧，≤20Hz）",
          "def need_b_render(self):" in _lsrc
          and "preview.need_b_render()" in _lsrc
          and "need_b = (not a.no_display) or (preview is not None and preview.want_b)" not in _lsrc)
    # 三份配置 v0=15（大弹丸 15 m/s 弹速模型）与 stable 版 live_deblur 开关
    _v12 = all(abs(c["ballistics"]["v0"] - 15.0) < 1e-9 and abs(c["planner"]["v0"] - 15.0) < 1e-9
               for c in cal_cfgs.values())
    _live_cfg_now = yaml.safe_load(open(os.path.join(root, "config", "competition_live.yaml"), encoding="utf-8"))
    check("三份配置 ballistics/planner v0=15 m/s", _v12,
          str({k.split("/")[-1]: (v["ballistics"]["v0"], v["planner"]["v0"]) for k, v in cal_cfgs.items()}))
    check("competition_live.yaml 串口比例 scale=1.0（rad 口径）且 live_deblur 与稳定版一致",
          abs(float(_live_cfg_now["serial"]["state_pitch_scale"]) - 1.0) < 1e-9
          and abs(float(_live_cfg_now["serial"]["pitch_tx_scale"]) - 1.0) < 1e-9
          and _live_cfg_now["detector"]["live_deblur"].get("enable") is True,
          str(_live_cfg_now["detector"]["live_deblur"].get("enable")))

    # ================= 2026-12-26：yaw ToF 预测与抗晃专项回归 =================
    import math as _m2, random as _rnd2
    from autoaim.motion_prediction import YawAimPredictor, bullet_tof_s, MotionPredictor
    from autoaim.ballistics import Ballistics as _Ball2
    from autoaim.yaw_filter import KalmanSmoother as _KF2, wrap180 as _w180

    _b12 = _Ball2(v0=12.0, k_drag=0.0043965, g=9.81)
    _tof35 = bullet_tof_s(3.5, 12.0, 0.0043965)
    check("ToF 解析式按实测距离连续变化（非固定 3.5m）：与 RK4 表误差<0.01s 且随距离增大",
          bullet_tof_s(2.5, 12.0, 0.0043965) < _tof35 < bullet_tof_s(4.2, 12.0, 0.0043965)
          and abs(_tof35 - _b12.solve(3.5, 12.0).flight_s) < 0.01
          and bullet_tof_s(None, 12.0, 0.0043965) == 0.0 and bullet_tof_s(3.5, 0.0, 0.0043965) == 0.0,
          f"tof2.5={bullet_tof_s(2.5, 12.0, 0.0043965):.3f} tof3.5={_tof35:.3f}(rk4 {_b12.solve(3.5, 12.0).flight_s:.3f}) tof4.2={bullet_tof_s(4.2, 12.0, 0.0043965):.3f}")

    def _sim_aim(fn, mp_params=None, seconds=6.0):
        _rnd = _rnd2.Random(11)
        _kf = _KF2(q_acc_dps2=30.0, r_meas_deg=0.30, max_jump_deg=12.0, lead_rate_gate_dps=4.0, gate_chi2=16.0)
        _mp = MotionPredictor(mp_params or {
            "spin_freq_min_hz": 0.70, "spin_fit_window_s": 1.25, "spin_fit_min_cycles": 0.85,
            "spin_max_lead_deg": 14.0, "move_max_lead_deg": 20.0})
        _ap = YawAimPredictor()
        _t = 0.0; _dt = 1.0 / 65.0; _tail = []; _h_lat = 0.035; _h = _h_lat + _tof35
        while _t < seconds:
            _yt = fn(_t)
            _y = _yt + _rnd.gauss(0.0, 0.25)
            if _rnd.random() >= 0.02:  # 2% 丢检帧不 update
                _kf.update(_y, _t)
                _pr = _mp.update(_y, 62.0, 3.5, _t, _h, 0.02)
                _aim = _ap.update(_t, _kf.yaw, _pr, _h_lat, _tof35)
                if _t >= seconds * 0.45:
                    _tail.append((_yt, _y, _aim, fn(_t + _h)))
            _t += _dt
        return _tail, _mp

    _st_tail, _ = _sim_aim(lambda _t: -10.0)
    _st_mean = sum(x[1] for x in _st_tail) / len(_st_tail)
    _st_sd = (sum((x[2] - sum(y[2] for y in _st_tail) / len(_st_tail)) ** 2 for x in _st_tail) / len(_st_tail)) ** 0.5
    check("YawAimPredictor 静止含噪+丢检：输出 SD<0.12° 且最大偏移<0.6°（不把 ToF 乘速率噪声放大）",
          _st_sd < 0.12 and max(abs(x[2] - _st_mean) for x in _st_tail) < 0.6,
          f"aim_sd={_st_sd:.3f} max_dev={max(abs(x[2] - _st_mean) for x in _st_tail):.3f}")

    _tr_tail, _ = _sim_aim(lambda _t: -35.0 + 12.0 * _t)
    _tr_err = (sum((x[2] - x[3]) ** 2 for x in _tr_tail) / len(_tr_tail)) ** 0.5
    _tr_nolead = (sum((x[1] - x[3]) ** 2 for x in _tr_tail) / len(_tr_tail)) ** 0.5
    check("YawAimPredictor 12°/s 平移 + 3.5m 动态 ToF：弹着时刻 RMS 误差<1.2° 且显著优于不提前",
          _tr_err < 1.2 and _tr_err < 0.4 * _tr_nolead,
          f"lead_err={_tr_err:.3f}° no_lead_err={_tr_nolead:.3f}°")

    _sp_tail, _sp_mp = _sim_aim(lambda _t: -10.0 + 5.0 * _m2.sin(2.0 * _m2.pi * 1.5 * _t))
    _sp_err = (sum((x[2] - x[3]) ** 2 for x in _sp_tail) / len(_sp_tail)) ** 0.5
    _sp_nolead = (sum((x[1] - x[3]) ** 2 for x in _sp_tail) / len(_sp_tail)) ** 0.5
    check("YawAimPredictor 1.5Hz 旋转：相位模型预测弹着时刻位置 RMS 误差<1.5°（跟相位回摆不追切线）",
          _sp_err < 1.5 and _sp_err < 0.35 * _sp_nolead,
          f"spin_err={_sp_err:.3f}° no_lead={_sp_nolead:.3f}°")

    # move_active 与传入 horizon 解耦（拉大到 ToF 时不把微速率误判为活跃移动）
    _mp_a = MotionPredictor()
    _flags_a = []
    for _i in range(60):
        _o = _mp_a.update(0.05 * ((_i % 5) - 2), 0.0, 4.0, _i * 0.015, 0.035, 0.035)
        _flags_a.append(_o.move_active)
    _mp_b = MotionPredictor()
    _flags_b = []
    for _i in range(60):
        _o = _mp_b.update(0.05 * ((_i % 5) - 2), 0.0, 4.0, _i * 0.015, 0.35, 0.35)
        _flags_b.append(_o.move_active)
    check("MotionPredictor move_active 只由速率/距离率门限决定，不随 ToF horizon 放大而误判",
          _flags_a == _flags_b)
    _mp_low = MotionPredictor({"spin_freq_min_hz": 0.7, "spin_fit_window_s": 1.25})
    check("SpinPredictor 实例覆盖低频参数后频率网格下限同步到 0.70Hz",
          abs(float(_mp_low.spin._freqs[0]) - 0.70) < 1e-9)

    from autoaim.live_simfire import _build_parser as _bp2
    _a_def = _bp2().parse_args([])
    _a_tof0 = _bp2().parse_args(["--yaw-tof-scale", "0"])
    check("CLI yaw ToF 参数默认开启(1.0)且支持 --yaw-tof-scale 0 回退",
          abs(_a_def.yaw_tof_scale - 1.0) < 1e-9 and _a_tof0.yaw_tof_scale == 0.0)
    _sh_src = open(os.path.join(root, "scripts", "follow_test.sh"), encoding="utf-8").read()
    check("live_simfire 接线：cs_track_des 采用叠加预测伺服参考 servo_aim_des（默认 AntiGyroMoveOverlayPredictor+ServoAimSmoother，KF 兜底）且启动脚本透传 15m/s 初速与 200Hz 发送",
          "cs_track_des[0] = _wrap180(float(servo_aim_des))" in _lsrc and "servo_aim_des = float(yaw_aim)" in _lsrc and "ServoLeadPredictor(" in _lsrc and "yaw_aim = float(yaw_cmd)" in _lsrc
          and "AntiGyroMoveOverlayPredictor(" in _lsrc and "ag_pred.result_at(" in _lsrc
          and "--yaw-tof-scale" in _sh_src and "AA_YAW_V0:-15.0" in _sh_src and "CENTER_SEND_HZ:-200" in _sh_src)

    # ================= YawLeadPredictor 与 state_linear_at 专项 =================
    from autoaim.motion_prediction import YawLeadPredictor
    from autoaim.serial_link import SerialLink as _SerialLinkT, GimbalState as _GST
    from collections import deque as _dq

    # 1) 平移 15°/s 稳态能给出正向提前量，急停后迅速收敛且过冲小
    _yp = YawLeadPredictor()
    _aims = []; _true = []
    for _k in range(240):
        _t = _k / 75.0
        _pos = -20.0 + 15.0 * _t if _t < 2.0 else -20.0 + 30.0
        _a = _yp.update(_t, _pos + 0.1 * _m2.sin(31 * _t), 0.035, 0.30)
        if _t > 1.6: _aims.append((_t, _a)); _true.append(-20.0 + 30.0)
    # 巡航段单独采样提前量
    _yp2 = YawLeadPredictor()
    for _k in range(150):
        _t = _k / 75.0; _pos = -20.0 + 15.0 * _t
        _yp2.update(_t, _pos, 0.035, 0.30)
    _cruise_lead = _yp2.lead
    _post_dev = max(abs(_x - _true[0]) for _t, _x in _aims if _t >= 2.15)
    check("YawLeadPredictor 平移给足提前量且急停后过冲收敛(<1.2°)",
          _cruise_lead > 2.0 and _post_dev < 1.2, f"cruise_lead={_cruise_lead:.2f}° post_dev={_post_dev:.3f}°")

    # 2) 跳变帧不把阶跃变假提前量、宽度调制判旋转时输出不脱离包络
    _yp3 = YawLeadPredictor()
    _yp3.update(0.0, -10.0, 0.035, 0.3)
    _yp3.update(0.013, -10.0, 0.035, 0.3)
    _a_j = _yp3.update(0.026, -32.0, 0.035, 0.3)
    check("YawLeadPredictor 切板大跳变只锚定新位置不注入速度甩偏",
          abs(_w180(_a_j - (-32.0))) < 1.0, f"aim={_a_j:.2f}")

    # 3) state_linear_at 线性插值（含跨 ±180° 环绕），state_at 保持最近邻不变
    _lk = _SerialLinkT({"dry_run": True, "protocol": "v13", "send_hz": 25})
    _lk.dry = False
    _t0 = 100.0
    _s0 = _GST(True, 179.0, 1.0, 1, 0, 0, 0, _t0, _t0)
    _s1 = _GST(True, -179.0, 3.0, 1, 0, 0, 0, _t0 + 0.02, _t0 + 0.02)
    _lk._history = _dq([(_t0, _s0), (_t0 + 0.02, _s1)], maxlen=50)
    _sm = _lk.state_linear_at(_t0 + 0.01)
    _sn = _lk.state_at(_t0 + 0.006)
    check("state_linear_at 曝光时刻线性插值且角度跨 ±180° 正确，state_at 保持最近邻兼容",
          abs(_w180(_sm.yaw_deg - 180.0)) < 1e-6 and abs(_sm.pitch_deg - 2.0) < 1e-6 and abs(_sn.yaw_deg - 179.0) < 1e-6,
          f"lin_yaw={_sm.yaw_deg:.2f} near_yaw={_sn.yaw_deg:.2f}")

    # ================= 2026-12-26 仿真靶几何对齐真实靶（实测：双板 4 板 90°，板距 3.38m、板中心方位 -12.16°） =================
    from autoaim.simfire import SimFireConfig as _SFC, SimFireEngine as _SFE
    _scn = _SFC(plate="small", distance_m=3.67, azimuth_deg=-15.0, spin_dps=0.0,
                n_plates=4, armor_radius_m=0.255)
    _eng_old = _SFE(_scn, t0_wall=100.0)
    _old_ok = _eng_old.align_observation(-12.157, 62.689, 3.383, 100.0)
    check("simfire 坐标红线：编码器 pitch(62.689°) 不换算直接当仰角送 align → r 失配被拒（旧 bug 复现）",
          (not _old_ok) and ("r=" in _eng_old.last_align_reject),
          f"ok={_old_ok} reject={_eng_old.last_align_reject}")
    _eng_new = _SFE(_scn, t0_wall=100.0)
    _new_ok = _eng_new.align_observation(-12.157, 61.9 - 62.689, 3.383, 100.0)
    check("仿真靶对齐真实参数：编码器→仰角(level−pitch)后 r≈R 对齐通过（静态 4 板 90° motion=spin4_0）",
          _new_ok and _eng_new.phase_aligned and _eng_new.motion_id == "spin4_0",
          f"ok={_new_ok} reject={_eng_new.last_align_reject} motion={_eng_new.motion_id}")
    _pls = _eng_new.plate_state_at(0.0)["plates"]
    _azs = sorted(math.degrees(math.atan2(-p["center"][0], p["center"][1])) for p in _pls)
    _d1 = min(abs(a_ - (-12.157)) for a_ in _azs)
    _d2 = min(abs(a_ - (-18.1)) for a_ in _azs)
    check("对齐后静态 4 板世界方位贴合实测双板（±1°）：一板≈-12.16°、相邻板≈-18.1°",
          _d1 < 1.0 and _d2 < 1.5, f"azs={[round(x, 2) for x in _azs]}")
    _a_def_sim = _bp2().parse_args([])
    check("CLI 默认 --sim-pitch-level-deg=61.9 且 follow_test.sh 已写入对齐实测参数（plates4/D3.67/az-15/R0.255）",
          hasattr(_a_def_sim, "sim_pitch_level_deg")
          and abs(_a_def_sim.sim_pitch_level_deg - 61.9) < 1e-9
          and '--sim-plates "${SIM_PLATES:-4}"' in _sh_src
          and '--sim-distance "${SIM_DISTANCE:-3.67}"' in _sh_src
          and '--sim-armor-radius "${SIM_ARMOR_RADIUS:-0.255}"' in _sh_src
          and "--sim-pitch-level-deg" in _sh_src,
          f"lvl={getattr(_a_def_sim, 'sim_pitch_level_deg', None)}")

    return LOG.finish()


if __name__ == "__main__":
    raise SystemExit(main())

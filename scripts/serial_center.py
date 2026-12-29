#!/usr/bin/env python3
"""启动跟随测试前把云台平滑回中（恒 fire=False），避免相机初始指向偏离靶机。

2026-12-26 严重事故修复：
- 旧实现写死 link.send(0.0, 0.0)。serial.angle_mode=abs 后，这就是绝对目标
  yaw=0 rad、pitch=0 rad（编码器坐标越小越抬头，pitch 下限约 0.278 rad=15.94°），
  云台会在 1.5 s 内从 ~62° 直撞机械下限（实测 15.26°），随后主程序按反馈起步锁死限位。
- abs 模式正确回中目标：yaw=0.0°、pitch=62.5°（1.091 rad，协议悬停 1.06–1.10 rad 正中），
  且首帧以当前 0x81 编码器角为起点，按限速（默认 60°/s）逐步插值过渡（不阶跃）。
- delta 模式保留回 (0,0) 语义，同样走限速插值（pitch 字段在 delta 下为相对增量累计口径）。
"""
import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import yaml  # noqa: E402

from autoaim.serial_link import SerialLink  # noqa: E402

ABS_HOME_YAW_DEG = 0.0
ABS_HOME_PITCH_DEG = 62.5
ABS_PITCH_SAFE = (30.0, 70.0)      # 回中过程绝对目标硬夹区间（远离机械限位 15.94/76.05°）
SLEW_DPS = 60.0                    # 回中插值角速度上限（°/s）


def _slew_toward(cur_y, cur_p, tgt_y, tgt_p, dt_s, max_dps=SLEW_DPS):
    step = max(0.05, float(dt_s) * max_dps)
    dy = max(-step, min(step, tgt_y - cur_y))
    dp = max(-step, min(step, tgt_p - cur_p))
    return cur_y + dy, cur_p + dp


def main():
    cfg = yaml.safe_load(open(os.path.join(ROOT, "config", "competition_live.yaml"), encoding="utf-8"))
    scfg = dict(cfg.get("serial", {}))
    scfg["dry_run"] = False
    abs_mode = str(scfg.get("angle_mode", "delta")).strip().lower() == "abs"
    home_y, home_p = (ABS_HOME_YAW_DEG, ABS_HOME_PITCH_DEG) if abs_mode else (0.0, 0.0)
    link = SerialLink(scfg).open()
    try:
        t0 = time.time()
        # 先等收到一帧有效且新鲜的 0x81（拿到当前真实编码器角作插值起点，绝不盲发跳变）
        st = link.state()
        while time.time() - t0 < 2.0:
            st = link.state()
            if (getattr(st, "valid", False)
                    and 0.0 <= (time.time() - float(getattr(st, "t_recv", 0.0) or 0.0)) <= 0.25):
                break
            time.sleep(0.02)
        state_ok = bool(getattr(st, "valid", False))
        if not state_ok:
            print("serial_center: 未收到 C 板新鲜状态帧（0x81），为安全起见不发送回中指令")
            return 2

        cy, cp = float(st.yaw_deg), float(st.pitch_deg)
        last_t = time.time()
        deadline = last_t + 2.0
        while time.time() < deadline:
            now = time.time()
            dt = max(0.005, now - last_t)
            last_t = now
            cy, cp = _slew_toward(cy, cp, home_y, home_p, dt)
            if abs_mode:
                cy = max(-45.0, min(45.0, cy))
                cp = max(ABS_PITCH_SAFE[0], min(ABS_PITCH_SAFE[1], cp))
            link.send(cy, cp, False, 0, force=True)
            st = link.state()
            if (getattr(st, "valid", False)
                    and abs(st.yaw_deg - home_y) < 1.5 and abs(st.pitch_deg - home_p) < 2.0):
                break
            time.sleep(0.02)
        st = link.state()
        valid = bool(getattr(st, "valid", False))
        print(f"serial_center: mode={'abs' if abs_mode else 'delta'} target=({home_y:+.1f},{home_p:+.1f}) "
              f"yaw={st.yaw_deg:+.2f} pitch={st.pitch_deg:+.2f} "
              f"status=0x{int(getattr(st, 'status', 0)):02x} fault={getattr(st, 'fault', 0)} "
              f"valid={valid} device={getattr(link, 'device', '?')} sent={link.sent}")
        return 0 if valid else 2
    finally:
        link.close()


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as e:
        print(f"serial_center 失败: {type(e).__name__}: {e}")
        raise SystemExit(1)

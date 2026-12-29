"""Automatic raw-frame + fire-event capture for follow runs.

Enabled by env:
  AA_CAPTURE_DIR      root directory for captures (empty = disabled)
  AA_CAPTURE_SESSION  session sub-directory name (default: timestamp)
  AA_CAPTURE=0        explicitly disable

Writes  <root>/<session>/frames/f_000001.jpg ...  (raw camera frames, no overlay)
        <root>/<session>/frames.jsonl              (one metadata line per frame)
        <root>/<session>/fire_events.jsonl         (C-board fire command / feedback edges)
        <root>/<session>/meta.json
"""
from __future__ import annotations

import json
import os
import queue
import shutil
import signal
import sys
import threading
import time
import traceback

_FREE_START_GB = 2.0
_FREE_STOP_GB = 1.2


def _now_iso():
    return time.strftime("%Y-%m-%dT%H:%M:%S%z")


class CaptureRecorder:
    def __init__(self, root, session=None, quality=92, max_queue=150):
        self.root = os.path.abspath(os.path.expanduser(root))
        self.session = str(session or time.strftime("cap_%Y%m%d_%H%M%S"))
        base = os.path.join(self.root, self.session)
        d = base
        n = 2
        while os.path.exists(d):
            d = "%s_%d" % (base, n)
            n += 1
        self.session_dir = d
        self.frames_dir = os.path.join(d, "frames")
        os.makedirs(self.frames_dir, exist_ok=True)
        self.frames_path = os.path.join(d, "frames.jsonl")
        self.events_path = os.path.join(d, "fire_events.jsonl")
        self.meta_path = os.path.join(d, "meta.json")
        self.quality = int(quality)
        self.max_queue = int(max_queue)
        self._q = queue.Queue(maxsize=self.max_queue)
        self._stop = threading.Event()
        self._closed = False
        self._lock = threading.Lock()
        self._event_lock = threading.Lock()
        self.saved = 0
        self.dropped = 0
        self.seq = 0
        self.t_first = None
        self.t_last = None
        self.paused = False
        self.pause_reason = ""
        self.link = None
        self._n_fire_fb = 0
        self._n_fire_cmd = 0
        self._fmeta = open(self.frames_path, "a", encoding="utf-8", buffering=1)
        self._fevents = open(self.events_path, "a", encoding="utf-8", buffering=1)
        self._write_meta()
        self._thread = threading.Thread(target=self._writer_loop, name="capture-writer", daemon=True)
        self._thread.start()
        self._link_thread = None
        try:
            latest = os.path.join(self.root, "latest")
            if os.path.islink(latest) or os.path.exists(latest):
                os.unlink(latest)
            os.symlink(self.session_dir, latest)
        except Exception:
            pass

    @classmethod
    def from_env(cls):
        if str(os.environ.get("AA_CAPTURE", "1")).strip().lower() in ("0", "off", "false", "no"):
            return None
        root = (os.environ.get("AA_CAPTURE_DIR") or "").strip()
        if not root:
            return None
        try:
            os.makedirs(root, exist_ok=True)
            free_gb = shutil.disk_usage(root).free / (1024.0 ** 3)
            if free_gb < _FREE_START_GB:
                print("[capture] disabled: free space %.2fGB < %.1fGB on %s" % (
                    free_gb, _FREE_START_GB, root), flush=True)
                return None
            session = (os.environ.get("AA_CAPTURE_SESSION") or "").strip() or None
            return cls(root, session)
        except Exception as e:
            print("[capture] init failed, disabled: %s: %s" % (type(e).__name__, e), flush=True)
            return None

    def _write_meta(self, extra=None):
        try:
            m = {
                "session": self.session,
                "dir": self.session_dir,
                "frames_dir": self.frames_dir,
                "saved": self.saved,
                "dropped": self.dropped,
                "max_queue": self.max_queue,
                "jpeg_quality": self.quality,
                "paused": self.paused,
                "pause_reason": self.pause_reason,
                "fire_fb_events": self._n_fire_fb,
                "fire_cmd_events": self._n_fire_cmd,
                "t_first": self.t_first,
                "t_last": self.t_last,
                "duration_s": (self.t_last - self.t_first) if (self.t_first is not None and self.t_last is not None) else 0.0,
                "fps": (self.saved / (self.t_last - self.t_first)) if (self.t_first is not None and self.t_last is not None and self.t_last > self.t_first) else 0.0,
                "updated_iso": _now_iso(),
            }
            if extra:
                m.update(extra)
            tmp = self.meta_path + ".tmp"
            with open(tmp, "w", encoding="utf-8") as f:
                json.dump(m, f, ensure_ascii=False, indent=2)
            os.replace(tmp, self.meta_path)
        except Exception:
            pass

    def _write_event(self, ev):
        try:
            with self._event_lock:
                self._fevents.write(json.dumps(ev, ensure_ascii=False) + "\n")
                self._fevents.flush()
        except Exception:
            pass

    def bind_link(self, link):
        if self.link is not None or link is None:
            return
        self.link = link
        if getattr(link, "dry", False):
            return
        self._link_thread = threading.Thread(target=self._link_poll_loop, name="capture-fire-poll", daemon=True)
        self._link_thread.start()

    def _link_poll_loop(self):
        last = None
        while not self._stop.is_set():
            try:
                st = self.link.state() if self.link is not None else None
                if st is not None and getattr(st, "valid", False):
                    firing = bool(getattr(st, "firing", False))
                    if firing != last:
                        if firing:
                            self._n_fire_fb += 1
                        self._write_event({
                            "type": "fire_fb_on" if firing else "fire_fb_off",
                            "wall": time.time(),
                            "status": getattr(st, "status", None),
                            "fault": getattr(st, "fault", None),
                            "yaw_deg": getattr(st, "yaw_deg", None),
                            "pitch_deg": getattr(st, "pitch_deg", None),
                            "mcu_ms": getattr(st, "mcu_ms", None),
                            "source": "serial_state_poll",
                        })
                        last = firing
            except Exception:
                pass
            self._stop.wait(0.005)

    def log_fire_cmd(self, wall, yaw, pitch):
        self._n_fire_cmd += 1
        self._write_event({
            "type": "fire_cmd",
            "wall": float(wall),
            "yaw_deg": float(yaw),
            "pitch_deg": float(pitch),
            "source": "serial_send_fire_true",
        })

    def submit(self, img, info):
        if self._closed or self.paused:
            return
        if self.saved and self.saved % 60 == 0:
            try:
                free_gb = shutil.disk_usage(self.session_dir).free / (1024.0 ** 3)
                if free_gb < _FREE_STOP_GB:
                    self.paused = True
                    self.pause_reason = "free space %.2fGB < %.1fGB" % (free_gb, _FREE_STOP_GB)
                    self._write_event({"type": "capture_paused", "wall": time.time(),
                                       "reason": self.pause_reason})
                    return
            except Exception:
                pass
        try:
            self._q.put_nowait((img.copy(), dict(info)))
        except queue.Full:
            self.dropped += 1
        except Exception:
            self.dropped += 1

    def _writer_loop(self):
        import cv2
        try:
            while True:
                item = self._q.get()
                if item is None:
                    break
                img, info = item
                try:
                    ok, buf = cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), self.quality])
                    if not ok:
                        self.dropped += 1
                        continue
                    seq = self.seq
                    self.seq += 1
                    fname = "f_%06d.jpg" % seq
                    with open(os.path.join(self.frames_dir, fname), "wb") as fh:
                        fh.write(buf.tobytes())
                    st = float(info.get("stamp") or 0.0)
                    if self.t_first is None:
                        self.t_first = st
                    self.t_last = st
                    meta = {"seq": seq, "file": fname}
                    meta.update(info)
                    self.saved += 1
                    self._fmeta.write(json.dumps(meta, ensure_ascii=False) + "\n")
                    if self.saved % 20 == 0:
                        try:
                            self._fmeta.flush()
                        except Exception:
                            pass
                    if self.saved % 100 == 0:
                        self._write_meta()
                except Exception:
                    self.dropped += 1
        except Exception:
            traceback.print_exc()

    def close(self, extra=None):
        if self._closed:
            return
        self._closed = True
        self._stop.set()
        try:
            self._q.put_nowait(None)
        except Exception:
            try:
                self._q.put(None, timeout=0.5)
            except Exception:
                pass
        self._thread.join(timeout=8.0)
        try:
            self._fmeta.flush()
            self._fmeta.close()
        except Exception:
            pass
        self._write_meta(extra)
        try:
            self._fevents.flush()
            self._fevents.close()
        except Exception:
            pass
        print("[capture] closed: dir=%s frames=%d dropped=%d fps=%.1f fire_fb=%d fire_cmd=%d" % (
            self.session_dir, self.saved, self.dropped,
            (self.saved / (self.t_last - self.t_first)) if (self.t_first is not None and self.t_last is not None and self.t_last > self.t_first) else 0.0,
            self._n_fire_fb, self._n_fire_cmd), flush=True)
        # 录制结束自动裁剪：只保留发弹窗口，导出 mp4 并删除窗口外帧。
        # 设置 AA_CAPTURE_TRIM=0 可关闭；无 fire_fb_on 的会话脚本不会删任何东西。
        if str(os.environ.get("AA_CAPTURE_TRIM", "1")) != "0":
            try:
                import subprocess
                script = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "tools", "trim_nonfire.py")
                if os.path.exists(script):
                    subprocess.run([sys.executable, script, self.session_dir], timeout=600, check=False)
            except Exception:
                traceback.print_exc()


def install_hook(rec):
    """Wrap camera reads (raw frame tee) and SerialLink.send (fire command log)."""
    from . import camera as cmod
    for cname in ("DahengCamera", "OpenCVCamera", "VideoCamera", "SyntheticCamera"):
        cls = getattr(cmod, cname, None)
        if cls is None or getattr(cls, "_aa_capture_hooked", False):
            continue
        orig_read = cls.read

        def _make_read(fn):
            def _read(self, *a, **kw):
                fr = fn(self, *a, **kw)
                if fr is not None:
                    try:
                        rec.submit(fr.image, {
                            "stamp": float(getattr(fr, "stamp", 0.0) or 0.0),
                            "t_capture_raw": float(getattr(fr, "t_capture", 0.0) or 0.0),
                            "exposure_us": float(getattr(fr, "exposure_s", 0.0) or 0.0) * 1e6,
                            "read_wall": time.time(),
                        })
                    except Exception:
                        pass
                return fr
            return _read
        cls.read = _make_read(orig_read)
        cls._aa_capture_hooked = True

    try:
        from .serial_link import SerialLink
        if not getattr(SerialLink, "_aa_capture_hooked", False):
            orig_send = SerialLink.send

            def _send(self, yaw, pitch, fire=False, flags=0, force=False):
                try:
                    rec.bind_link(self)
                except Exception:
                    pass
                if fire:
                    try:
                        rec.log_fire_cmd(time.time(), yaw, pitch)
                    except Exception:
                        pass
                return orig_send(self, yaw, pitch, fire, flags, force)
            SerialLink.send = _send
            SerialLink._aa_capture_hooked = True
    except Exception:
        pass


def _trace_path_from_argv(argv):
    for i, a in enumerate(argv or []):
        if a == "--trace" and i + 1 < len(argv):
            return os.path.expanduser(argv[i + 1])
        if a.startswith("--trace="):
            return os.path.expanduser(a.split("=", 1)[1])
    return ""


def _extract_trace_fire(rec, trace_path):
    if not trace_path or not os.path.exists(trace_path):
        return 0
    n = 0
    last = None
    try:
        with open(trace_path, "r", encoding="utf-8", errors="ignore") as f:
            for line in f:
                try:
                    d = json.loads(line)
                except Exception:
                    continue
                if d.get("type") != "frame":
                    continue
                st = d.get("status")
                if st is None:
                    continue
                try:
                    firing = bool(int(st) & 2)
                except Exception:
                    continue
                if firing != last:
                    if firing:
                        n += 1
                        rec._write_event({
                            "type": "fire_fb_on",
                            "wall": d.get("wall"),
                            "t": d.get("t"),
                            "stamp": d.get("stamp"),
                            "t_cap": d.get("t_cap"),
                            "status": st,
                            "state_yaw": d.get("state_yaw"),
                            "state_pitch": d.get("state_pitch"),
                            "tx_yaw": d.get("tx_yaw"),
                            "tx_pitch": d.get("tx_pitch"),
                            "lock": d.get("lock"),
                            "mode": d.get("mode"),
                            "source": "trace_status_bit1",
                        })
                    last = firing
    except Exception:
        pass
    return n


def run_with_capture(main_fn, argv=None):
    rec = CaptureRecorder.from_env()
    if rec is None:
        return main_fn(argv)
    argv_list = list(sys.argv[1:] if argv is None else argv)
    install_hook(rec)
    print("[capture] recording raw frames -> %s" % rec.session_dir, flush=True)

    def _sig(signum, frame):
        try:
            rec.close(extra={"terminated_by_signal": int(signum)})
        except Exception:
            pass
        if signum == getattr(signal, "SIGINT", None):
            # keep normal Ctrl+C semantics (KeyboardInterrupt / finally blocks)
            try:
                signal.signal(signum, signal.SIG_DFL)
                os.kill(os.getpid(), signum)
                return
            except Exception:
                pass
        os._exit(128 + signum)

    for s in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
        try:
            signal.signal(s, _sig)
        except Exception:
            pass
    rc = 0
    try:
        rc = main_fn(argv)
    finally:
        try:
            tp = _trace_path_from_argv(argv_list)
            n = _extract_trace_fire(rec, tp)
            rec.close(extra={"trace_path": tp, "trace_fire_events": n})
        except Exception:
            traceback.print_exc()
    return rc

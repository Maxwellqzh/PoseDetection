"""Single-board capture and inference service for a trusted LAN."""
import argparse
import asyncio
from concurrent.futures import ThreadPoolExecutor
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from io import BytesIO
import json
import os
from pathlib import Path
import secrets
import signal
import ssl
import subprocess
import sys
import tempfile
from threading import Lock
from urllib.parse import urlsplit

import cv2
import numpy as np
from PIL import Image

from accelerator import PhoneInference
from pose_filter import PoseFilter

BASE = Path(__file__).resolve().parent
MAX_JPEG = 256 * 1024


class Conflict(Exception):
    pass


class Runtime:
    def __init__(self, directory, headless):
        self.directory = directory
        self.preview = directory / 'frame.jpg'
        self.headless = headless
        self.worker = ThreadPoolExecutor(max_workers=1)
        self.loop = None
        self.lock = Lock()
        self.process = self.engine = None
        self.mode = 'off'
        self.session = secrets.token_hex(12)

    def open_engine(self):
        # PYNQ creates asyncio-backed device objects during overlay discovery.
        if self.loop is None:
            self.loop = asyncio.new_event_loop()
            asyncio.set_event_loop(self.loop)
        self.engine = PhoneInference(BASE.parent / 'hardware')
        self.pose_filter = PoseFilter()

    def release_engine(self):
        self.engine = None

    def close(self):
        self.stop()
        if self.loop is not None:
            self.worker.submit(self.loop.close).result()
        self.worker.shutdown(wait=True)

    def status(self):
        failed = self.process is not None and self.process.poll() is not None
        return dict(mode=self.mode, session=self.session, failed=failed)

    def stop(self):
        if self.process is not None:
            if self.process.poll() is None:
                self.process.terminate()
                self.process.wait(timeout=10)
            self.process = None
        if self.engine is not None:
            self.worker.submit(self.release_engine).result()
        self.mode = 'off'
        self.preview.unlink(missing_ok=True)
        self.preview.with_suffix('.json').unlink(missing_ok=True)
        self.session = secrets.token_hex(12)

    def switch(self, mode, session=None):
        if mode not in ('board', 'phone'):
            raise ValueError('未知模式')
        with self.lock:
            if session is not None and session != self.session:
                raise Conflict('模式已改变，请刷新')
            if self.mode == mode and not self.status()['failed']:
                return self.status()
            self.stop()
            if mode == 'board':
                cmd = [sys.executable, str(BASE/'capture_pose.py'), '--live', '--portrait',
                       'center', '--preview-jpeg', str(self.preview)]
                if self.headless:
                    cmd.append('--headless')
                self.process = subprocess.Popen(cmd, cwd=self.directory)
            else:
                self.worker.submit(self.open_engine).result()
            self.mode = mode
            return self.status()

    def infer(self, session, frame, rgb, context=None):
        if not self.lock.acquire(blocking=False):
            raise Conflict('推理或模式切换进行中')
        try:
            if self.mode != 'phone' or session != self.session:
                raise Conflict('手机模式已失效')
            try:
                points, scores = self.worker.submit(self.engine.infer, rgb).result()
            except Exception:
                # A subsequent session reloads the overlay before using the core.
                self.stop()
                raise
            xy, visible, reasons = self.pose_filter.apply(points, scores, context)
            return dict(session=session, frame=frame, points=xy.tolist(), scores=scores,
                        visible=visible.tolist(), reasons=reasons)
        finally:
            self.lock.release()


class Handler(BaseHTTPRequestHandler):
    def setup(self):
        super().setup()
        self.connection.settimeout(10)

    def send(self, status, body, mime='application/json'):
        if mime == 'application/json':
            body = json.dumps(body, ensure_ascii=False).encode()
        self.send_response(status)
        self.send_header('Content-Type', mime)
        self.send_header('Content-Length', str(len(body)))
        self.send_header('Cache-Control', 'no-store')
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        path = urlsplit(self.path).path
        rt = self.server.runtime
        if path == '/':
            self.send(200, (BASE/'web/index.html').read_bytes(), 'text/html; charset=utf-8')
        elif path == '/api/state':
            with rt.lock:
                state = rt.status()
            self.send(200, state)
        elif path == '/api/joints':
            with rt.lock:
                state = rt.status()
                if state['mode'] == 'board' and not state['failed']:
                    try:
                        state.update(json.loads(rt.preview.with_suffix('.json').read_text()))
                    except FileNotFoundError:
                        pass
            self.send(200, state)
        elif path == '/frame.jpg':
            if rt.status()['failed']:
                return self.send(503, {'error': '采集已退出'})
            try:
                image = rt.preview.read_bytes()
            except FileNotFoundError:
                self.send(503, {'error': '等待摄像头画面'})
            else:
                self.send(200, image, 'image/jpeg')
        else:
            self.send_error(404)

    def do_POST(self):
        # A cross-origin browser cannot send this custom header without preflight.
        if self.headers.get('X-LightPose') != '1':
            return self.send(403, {'error': '需要同源控制请求'})
        try:
            path = urlsplit(self.path).path
            if path not in ('/api/mode', '/api/frame'):
                return self.send_error(404)
            size = int(self.headers.get('Content-Length', '0'))
            if not 0 < size <= (1024 if path == '/api/mode' else MAX_JPEG):
                return self.send(413, {'error': '请求长度无效'})
            payload = self.rfile.read(size)
            if len(payload) != size:
                raise ValueError('请求不完整')
            rt = self.server.runtime
            if path == '/api/mode':
                data = json.loads(payload)
                if not isinstance(data, dict) or not isinstance(data.get('session'), str):
                    raise ValueError('缺少会话')
                result = rt.switch(data.get('mode'), data['session'])
            else:
                frame = int(self.headers.get('X-Frame', '-1'))
                if frame < 0:
                    raise ValueError('缺少帧号')
                with Image.open(BytesIO(payload)) as img:
                    if img.format != 'JPEG' or img.size != (192, 256):
                        raise ValueError('需要宽 192、高 256 的 JPEG')
                bgr = cv2.imdecode(np.frombuffer(payload, np.uint8),
                                   cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
                if bgr is None or bgr.shape != (256, 192, 3):
                    raise ValueError('JPEG 解码失败')
                result = rt.infer(self.headers.get('X-Session'), frame,
                                  cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB),
                                  self.headers.get('X-Crop', '')[:128])
            self.send(200, result)
        except Conflict as exc:
            self.send(409, {'error': str(exc)})
        except (ValueError, Image.UnidentifiedImageError, Image.DecompressionBombError) as exc:
            self.send(400, {'error': str(exc)})
        except Exception as exc:
            self.log_error('%r', exc)
            self.send(503, {'error': '硬件服务异常，请查看板端日志并重新选择模式'})


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--bind', default='127.0.0.1')
    parser.add_argument('--port', type=int, default=18765)
    parser.add_argument('--cert')
    parser.add_argument('--key')
    parser.add_argument('--headless', action='store_true')
    args = parser.parse_args()
    if bool(args.cert) != bool(args.key):
        parser.error('--cert 和 --key 需同时指定')
    def interrupt(*_):
        raise KeyboardInterrupt
    signal.signal(signal.SIGTERM, interrupt)
    with tempfile.TemporaryDirectory(dir='/dev/shm') as tmp, ThreadingHTTPServer(
            (args.bind, args.port), Handler) as server:
        if args.cert:
            ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
            ctx.load_cert_chain(args.cert, args.key)
            server.socket = ctx.wrap_socket(server.socket, server_side=True)
        rt = server.runtime = Runtime(Path(tmp), args.headless or not os.getenv('DISPLAY'))
        try:
            rt.switch('board')
            server.serve_forever()
        except KeyboardInterrupt:
            pass
        finally:
            with rt.lock:
                rt.close()


if __name__ == '__main__':
    main()

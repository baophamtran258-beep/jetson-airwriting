# ==============================================================================
# HỆ THỐNG AI ĐIỀU KHIỂN ROBOT QUA CỬ CHỈ TAY & FACEID BẢO MẬT KÉP
# Bản Tối Ưu Hóa Cho NVIDIA Jetson Nano (4GB RAM, JetPack 4.6.1, Python 3.6)
# ==============================================================================

# --- QUAN TRỌNG: ÉP NẠP MEDIAPIPE VÀO RAM ĐẦU TIÊN ---
# Tránh xung đột thư viện C++/Protobuf ngầm với InsightFace (ArcFace) và PyTorch
import mediapipe as mp
import cv2
import numpy as np
import os
import time
import platform
import threading
import argparse
from types import SimpleNamespace

import torch
from src.anti_spoof_predict import AntiSpoofPredict
from src.generate_patches import CropImage
from src.utility import parse_model_name
from insightface.app import FaceAnalysis
from src.gesture_recognizer import AirGestureRecognizer
from src.session_safety import Session, MAX_GAP, match_identity, DEBOUNCE

CAMERA_SOURCE = 0
MODELS = ('2.7_80x80_MiniFASNetV2.pth', '4_0_0_80x80_MiniFASNetV1SE.pth')


def compute_euclidean_distance(a, b):
    return float(np.linalg.norm(a / np.linalg.norm(a) - b / np.linalg.norm(b)))


class ThreadedCamera:
    """
    Bộ đọc khung hình đa luồng (Threaded VideoCapture / Frame Grabber):
    - Tối ưu độ trễ thấp (CAP_PROP_BUFFERSIZE = 1) cho luồng RTSP IP Camera.
    - Luôn giữ frame mới nhất, loại bỏ hiện tượng lag/vỡ hình khi AI xử lý nặng.
    - Tự động nhận diện OS (Windows: CAP_DSHOW, Linux/Jetson: V4L2 / FFMPEG).
    - Tự động kết nối lại sau mỗi 2 giây nếu luồng camera bị rớt mạng.
    """
    def __init__(self, source=0, width: int = 640, height: int = 480, reconnect_interval: float = 2.0):
        self.source = source
        self.width = width
        self.height = height
        self.reconnect_interval = reconnect_interval
        self.current_os = platform.system()

        self.cap = None
        self.lock = threading.Lock()
        self.latest_frame = None
        self.stamp = 0.0
        self.ret = False
        self.is_reconnecting = False
        self.running = False
        self.thread = None

    def _is_network_stream(self) -> bool:
        return isinstance(self.source, str) and (
            self.source.startswith("rtsp://")
            or self.source.startswith("http://")
            or self.source.startswith("https://")
        )

    def _open_capture(self) -> bool:
        if self.cap is not None:
            try:
                self.cap.release()
            except Exception:
                pass

        if self._is_network_stream():
            os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"] = "rtsp_transport;tcp|fflags;nobuffer|flags;low_delay"
            print("[CAMERA] ({}) Dang ket noi luong RTSP (CAP_FFMPEG): {}".format(self.current_os, "network"), flush=True)
            cap = cv2.VideoCapture(self.source, cv2.CAP_FFMPEG)
        else:
            cam_idx = int(self.source) if (isinstance(self.source, str) and self.source.isdigit()) else self.source
            if self.current_os == "Windows" and isinstance(cam_idx, int):
                print("[CAMERA] (Windows) Dang mo USB Camera (CAP_DSHOW) cong: {}".format(cam_idx), flush=True)
                cap = cv2.VideoCapture(cam_idx, cv2.CAP_DSHOW)
            elif isinstance(cam_idx, int) or (
                self.current_os != "Windows" and isinstance(cam_idx, str) and cam_idx.startswith("/dev/video")
            ):
                print("[CAMERA] ({}) Dang mo USB Camera (V4L2) cong: {}".format(self.current_os, cam_idx), flush=True)
                cap = cv2.VideoCapture(cam_idx, cv2.CAP_V4L2)
                if not cap.isOpened():
                    cap = cv2.VideoCapture(cam_idx)
            else:
                cap = cv2.VideoCapture(cam_idx)

        if cap.isOpened():
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            if not self._is_network_stream():
                cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
                cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
            print("[CAMERA] Ket noi nguon video thanh cong!", flush=True)
        else:
            print("[CAMERA ERROR] Khong the mo nguon video: {}".format("check source"), flush=True)

        self.cap = cap
        return cap.isOpened()

    def start(self):
        self.running = True
        opened = self._open_capture()
        if not opened:
            self.is_reconnecting = True
        self.thread = threading.Thread(target=self._reader_loop, daemon=True)
        self.thread.start()
        return self

    def _reader_loop(self) -> None:
        while self.running:
            if self.cap is None or not self.cap.isOpened():
                with self.lock:
                    self.ret = False
                    self.is_reconnecting = True
                self._wait_and_reconnect()
                continue

            ret, frame = self.cap.read()
            if not ret or frame is None:
                with self.lock:
                    self.ret = False
                    self.is_reconnecting = True
                print("[CAMERA WARNING] Mat tin hieu khung hinh (ret=False). Thu ket noi lai sau 2 giay...", flush=True)
                self._wait_and_reconnect()
            else:
                with self.lock:
                    self.ret = True
                    self.latest_frame = frame
                    self.stamp = time.monotonic()
                    self.is_reconnecting = False

    def _wait_and_reconnect(self) -> None:
        if self.cap is not None:
            try:
                self.cap.release()
            except Exception:
                pass
            self.cap = None

        sleep_step = 0.2
        elapsed = 0.0
        while self.running and elapsed < self.reconnect_interval:
            time.sleep(sleep_step)
            elapsed += sleep_step

        if self.running:
            self._open_capture()

    def read(self, previous):
        with self.lock:
            if not self.ret or self.is_reconnecting or time.monotonic()-self.stamp > MAX_GAP:
                return 0.0, None
            if previous == self.stamp:
                return previous, None
            return self.stamp, self.latest_frame.copy()

    def fresh(self, stamp):
        with self.lock:
            return self.ret and not self.is_reconnecting and time.monotonic()-stamp <= MAX_GAP

    def stop(self) -> None:
        self.running = False
        if self.thread is not None:
            self.thread.join(timeout=1.5)
        if self.cap is not None:
            try:
                self.cap.release()
            except Exception:
                pass



def verify(frame, box, keys, app, database, predictor, cropper):
    # ArcFace aligns the same detection whose bbox MiniFASNet crops.
    face = SimpleNamespace(kps=keys)
    app.models['recognition'].get(frame, face)
    name = match_identity(face.embedding, database, compute_euclidean_distance)
    if not name:
        return None, False
    scores = []
    for filename in MODELS:
        h, w, _, scale = parse_model_name(filename)
        patch = cropper.crop(frame, box, scale, w, h)
        output = predictor.predict(patch, os.path.join('resources/anti_spoof_models', filename))
        if (output.shape != (1, 3) or not np.isfinite(output).all()
                or np.any(output < 0) or not np.isclose(output.sum(), 1)):
            raise ValueError('Invalid MiniFASNet output')
        scores.append(output[0])
    # Disagreement between the two scales is insufficient evidence of liveness.
    live = all(row[1] > max(row[0], row[2]) for row in scores)
    return name, live


def face_box(raw, frame):
    x, y, right, bottom = raw[:4]
    if not (0 <= x < right <= frame.shape[1] and 0 <= y < bottom <= frame.shape[0]):
        raise ValueError('Clipped face')
    if right-x < 2 or bottom-y < 2:
        raise ValueError('Empty face')
    return int(x), int(y), int(right-x), int(bottom-y)


def render_stroke(canvas, points):
    canvas.fill(0)
    if points:
        cv2.polylines(canvas, [np.array(points, dtype=np.int32)], False, (255, 255, 255), 8)


def process(frame, stamp, session, camera, app, database, predictor, cropper,
            hands, pose, cnn, canvas, bus):
    boxes, keys = app.det_model.detect(frame)
    boxes = [face_box(row, frame) for row in boxes]
    if len(boxes) != 1:
        session.lock('MULTIPLE FACES' if boxes else 'FACE LOST')
        return
    box, = boxes
    if (keys is None or np.shape(keys) != (1, 5, 2) or not np.isfinite(keys[0]).all()
            or any(not (box[0] <= a <= box[0]+box[2] and box[1] <= b <= box[1]+box[3])
                   for a, b in keys[0])):
        session.lock('FACE UNCERTAIN')
        return
    due = session.owner is None or stamp-session.checked >= .5 or (
        session.release is not None and stamp-session.release >= DEBOUNCE)
    name, live = None, False
    if due:
        name, live = verify(frame, box, keys[0], app, database, predictor, cropper)
    if not session.face(stamp, boxes, name, live, due):
        return
    if not camera.fresh(stamp):
        session.lock('STALE FRAME')
        return
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    found = hands.process(rgb).multi_hand_landmarks or []
    bodies = pose.process(rgb).pose_landmarks if len(found) == 1 else None
    skeleton = [(p.x*640, p.y*480, p.visibility) for p in bodies.landmark] if bodies else []
    palms = [[(p.x*640, p.y*480) for p in hand.landmark] for hand in found]
    ready = session.observe(skeleton, palms)
    if not camera.fresh(stamp):
        session.lock('STALE FRAME')
        return
    if ready:
        render_stroke(canvas, session.points)
        if not cnn.has_cnn or cnn.num_classes != 5:
            session.lock('CNN UNAVAILABLE')
            return
        char, conf, _, status = cnn.predict(canvas, session.points)
        if status != 'OK':
            session.clear(status.split(' ')[0])
            return
        packet = cnn.build_spi_packet(char)
        key = cv2.waitKey(1) & 255
        if key == ord('q'):
            session.lock('QUIT')
            raise SystemExit(0)
        if key in (ord('r'), ord('c')):
            session.key(key)
            canvas.fill(0)
            return
        if not camera.fresh(stamp):
            session.lock('CAMERA LOST')
            return
        data = session.finish(time.monotonic(), char, conf, packet, bus)
        if data:
            return '{} {:.1%}  {}'.format(char, conf, bytes(data).hex().upper())


def run_full_pipeline(camera_source, bench=False, speed=500000):
    from contextlib import ExitStack
    with ExitStack() as stack:
        hands = stack.enter_context(mp.solutions.hands.Hands(
            static_image_mode=True, max_num_hands=2, min_detection_confidence=.7))
        pose = stack.enter_context(mp.solutions.pose.Pose(
            static_image_mode=True, model_complexity=1, smooth_landmarks=False))
        app = FaceAnalysis(name='buffalo_s', allowed_modules=['detection', 'recognition'],
                           providers=['CUDAExecutionProvider', 'CPUExecutionProvider'])
        app.prepare(ctx_id=0 if torch.cuda.is_available() else -1, det_size=(320, 320))
        predictor = AntiSpoofPredict(0)
        cropper = CropImage()
        cnn = AirGestureRecognizer()
        if not cnn.has_cnn or cnn.num_classes != 5:
            raise RuntimeError('Five-class CNN required')
        database = {}
        for filename in sorted(os.listdir('team_faces')):
            if filename.lower().endswith(('.jpg', '.jpeg', '.png')):
                img = cv2.imread(os.path.join('team_faces', filename))
                faces = app.get(img) if img is not None else []
                if len(faces) != 1 or faces[0].embedding is None:
                    raise ValueError('Expected one face per enrollment image')
                database[filename] = faces[0].embedding
        if not database:
            raise ValueError('No enrollment images in team_faces')
        bus = None
        if bench:
            try:
                import spidev
                bus = spidev.SpiDev()
                bus.open(0, 0)
                stack.callback(bus.close)
                bus.mode = 0
                bus.bits_per_word = 8
                bus.max_speed_hz = speed
            except Exception as exc:
                raise RuntimeError('SPI bench unavailable: {}'.format(exc))
        camera = ThreadedCamera(camera_source).start()
        stack.callback(cv2.destroyAllWindows)
        stack.callback(camera.stop)
        session = Session()
        canvas = np.zeros((480, 640, 3), dtype=np.uint8)
        previous, last = 0., '-'
        mode = 'SPI BENCH TX' if bench else 'SIMULATION'
        rate = 0.0
        while True:
            key = cv2.waitKey(5) & 255
            if key == ord('q'):
                break
            session.key(key)
            if key in (ord('r'), ord('c')):
                last = '-'
                canvas.fill(0)
                continue
            stamp, frame = camera.read(previous)
            if stamp and frame is None:
                continue
            if previous and stamp:
                rate = .8*rate + .2/(stamp-previous) if rate else 1/(stamp-previous)
            else:
                rate = 0.0
            previous = stamp
            if frame is None:
                session.lock('CAMERA LOST / STALE')
                frame = np.zeros_like(canvas)
                time.sleep(.04)
            else:
                frame = cv2.flip(cv2.resize(frame, (640, 480)), 1)
                try:
                    result = process(frame, stamp, session, camera, app, database, predictor,
                                     cropper, hands, pose, cnn, canvas, bus)
                    if result:
                        last = result
                        print(mode, result, flush=True)
                except Exception as exc:
                    session.lock('MODEL / TRACK ERROR')
                    print(type(exc).__name__, str(exc), flush=True)
            if session.owner is None:
                last = '-'
            else:
                x, y, w, h = session.box
                cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 220, 0), 1)
            render_stroke(canvas, session.points)
            cv2.add(frame, canvas, dst=frame)
            frame[-96:, -128:] = cv2.resize(canvas, (128, 96))
            age = time.monotonic()-stamp if stamp else 0
            state = 'GRANTED '+session.owner[:14] if session.owner else 'LOCKED'
            lines = [state+' | '+session.reason, mode+' LAST: '+last,
                     '{:.1f} FPS | {:.0f} ms | c clear  r lock  q quit'.format(rate, age*1000)]
            cv2.rectangle(frame, (0, 0), (640, 80), (20, 20, 20), -1)
            for i, line in enumerate(lines):
                cv2.putText(frame, line, (10, 21+i*24), cv2.FONT_HERSHEY_SIMPLEX,
                            .55, (80, 215, 255), 1)
            if session.release is not None:
                cv2.line(frame, (0, 82), (int(640*(stamp-session.release)/DEBOUNCE), 82),
                         (0, 255, 255), 3)
            cv2.imshow('Jetson Air-Writing', frame)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--source', default=os.environ.get('CAMERA_SOURCE', CAMERA_SOURCE))
    parser.add_argument('--spi-bench', action='store_true', help='Real TX, disconnect motor driver first')
    parser.add_argument('--hz', type=int, choices=[500000, 2000000], default=500000)
    args = parser.parse_args()
    run_full_pipeline(args.source, args.spi_bench, args.hz)

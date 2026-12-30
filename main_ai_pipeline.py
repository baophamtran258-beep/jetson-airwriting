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
import sys
import time
import math
import platform
import threading
import argparse
from collections import deque
from typing import Optional, Tuple, List, Dict
import warnings
warnings.filterwarnings('ignore')

import torch
from src.anti_spoof_predict import AntiSpoofPredict
from src.generate_patches import CropImage
from src.utility import parse_model_name
from insightface.app import FaceAnalysis
from src.gesture_recognizer import AirGestureRecognizer, process_canvas_roi
from src.session_safety import select_unique_face, match_identity, session_expired

# ==============================================================================
# CẤU HÌNH NGUỒN CAMERA ĐA NĂNG (CHỈNH SỬA TRỰC TIẾP TẠI ĐÂY KHI CẮM CAMERA)
# ==============================================================================
# - Dùng USB Webcam / Camera gắn ngoài: điền số nguyên 0, 1, 2... (ví dụ: 0)
# - Dùng IP Camera kéo luồng RTSP: điền chuỗi URL RTSP đầy đủ:
# RTSP source can be supplied with --source; do not store credentials here.
CAMERA_SOURCE = 0

# Kích thước khung hình xử lý chuẩn
FRAME_WIDTH = 640
FRAME_HEIGHT = 480

# Thời gian tự động khóa phiên điều khiển nếu không có thao tác (giây)
SESSION_TIMEOUT_SEC = 20.0

# ==============================================================================
# GIAO TIẾP PHẦN CỨNG SPI MASTER TRÊN NVIDIA JETSON NANO (spidev)
# ==============================================================================
HAS_SPI_HARDWARE = False
spi_bus = None

try:
    import spidev
    spi_bus = spidev.SpiDev()
    # Mở bus 0, device 0 (/dev/spidev0.0) ứng với chân SPI1 trên header 40-pin Jetson Nano
    spi_bus.open(0, 0)
    spi_bus.max_speed_hz = 2000000  # 2 MHz
    spi_bus.mode = 0                # Mode 0: CPOL=0, CPHA=0
    HAS_SPI_HARDWARE = True
    print("[SPI HARDWARE] Da mo thanh cong cong /dev/spidev0.0 (2 MHz, Mode 0)", flush=True)
except Exception as e:
    HAS_SPI_HARDWARE = False
    print("[SPI INFO] Che do mo phong SPI (Laptop/PC hoac chua bat spidev): {}".format(e), flush=True)


def send_spi_command(packet: Optional[List[int]]) -> None:
    """Disabled: the existing hand detector cannot prove hand ownership."""
    # Deliberately no hardware call, including in simulation. Re-enabling SPI
    # requires a validated, independent ownership mechanism and a fresh gate.
    print("[SPI BLOCKED] Hand ownership cannot be verified.", flush=True)


def compute_euclidean_distance(emb1: np.ndarray, emb2: np.ndarray) -> float:
    """Tính khoảng cách Euclidean giữa 2 vector đặc trưng khuôn mặt (L2-Normalized)."""
    emb1_norm = emb1 / np.linalg.norm(emb1)
    emb2_norm = emb2 / np.linalg.norm(emb2)
    return float(np.linalg.norm(emb1_norm - emb2_norm))


def is_hand_near_authorized_face(
    hand_landmarks,
    auth_bbox: Optional[Tuple[int, int, int, int]],
    w_frame: int,
    h_frame: int
) -> Tuple[bool, float]:
    """
    Lọc nhiễu đa người dùng không cần YOLOv8/ByteTrack (tiết kiệm 4GB RAM Jetson Nano):
    Kiểm tra bàn tay có nằm trong vùng lân cận hợp lý xung quanh khuôn mặt
    của người đã xác thực FaceID hay không.
    """
    if auth_bbox is None:
        return False, 0.0

    fx, fy, fw, fh = auth_bbox
    face_cx = fx + fw / 2.0
    face_cy = fy + fh / 2.0

    # Lấy điểm gốc lòng bàn tay (landmark 9) và đầu ngón trỏ (landmark 8)
    lm8 = hand_landmarks.landmark[8]
    lm9 = hand_landmarks.landmark[9]
    hx = ((lm8.x + lm9.x) * 0.5) * w_frame
    hy = ((lm8.y + lm9.y) * 0.5) * h_frame

    max_horiz_dist = max(fw * 3.5, 220.0)
    min_y = fy - max(fh * 1.2, 80.0)
    max_y = fy + max(fh * 5.0, 320.0)

    dist = math.hypot(hx - face_cx, hy - face_cy)
    in_zone = (abs(hx - face_cx) <= max_horiz_dist) and (min_y <= hy <= max_y)
    return in_zone, dist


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
            print("[CAMERA] ({}) Dang ket noi luong RTSP (CAP_FFMPEG): {}".format(self.current_os, self.source), flush=True)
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
            print("[CAMERA ERROR] Khong the mo nguon video: {}".format(self.source), flush=True)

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

    def read(self) -> Tuple[bool, Optional[np.ndarray], bool]:
        with self.lock:
            frame_copy = self.latest_frame.copy() if self.latest_frame is not None else None
            return self.ret, frame_copy, self.is_reconnecting

    def stop(self) -> None:
        self.running = False
        if self.thread is not None:
            self.thread.join(timeout=1.5)
        if self.cap is not None:
            try:
                self.cap.release()
            except Exception:
                pass


def run_full_pipeline(camera_source) -> None:
    print("=" * 75, flush=True)
    print("   BIG PROJECT AI: JETSON NANO 4GB EDITION (AIR-WRITING & FACEID)", flush=True)
    print("   OS: {} ({}) | Camera Source: {}".format(platform.system(), platform.machine(), camera_source), flush=True)
    print("=" * 75, flush=True)

    # Kiểm tra thiết bị GPU CUDA
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("[DEVICE CHECK] PyTorch Device: {}".format(device), flush=True)
    if torch.cuda.is_available():
        print("   -> GPU: {} | CUDA: {}".format(torch.cuda.get_device_name(0), torch.version.cuda), flush=True)

    # 1. KHỞI TẠO MEDIAPIPE HAND TRACKING (max_num_hands=2 để hỗ trợ lọc nhiễu đa người)
    print("\n[1/5] Khoi tao MediaPipe Hand Tracking...", flush=True)
    mp_hands = mp.solutions.hands
    hands = mp_hands.Hands(
        max_num_hands=2,
        min_detection_confidence=0.7,
        min_tracking_confidence=0.7
    )
    mp_draw = mp.solutions.drawing_utils

    # 2. KHỞI TẠO MINIFASNET (ANTI-SPOOFING)
    print("[2/5] Khoi tao mo hinh Chong gia mao MiniFASNet...", flush=True)
    device_id = 0 if torch.cuda.is_available() else -1
    model_test = AntiSpoofPredict(device_id)
    image_cropper = CropImage()
    model_dir = "./resources/anti_spoof_models"

    # 3. KHỞI TẠO INSIGHTFACE (ARCFACE - buffalo_s) VỚI CUDA CHO JETSON NANO
    print("[3/5] Khoi tao ArcFace buffalo_s (CUDAExecutionProvider / CPUExecutionProvider)...", flush=True)
    execution_providers = ['CUDAExecutionProvider', 'CPUExecutionProvider']
    try:
        app = FaceAnalysis(name='buffalo_s', providers=execution_providers)
        app.prepare(ctx_id=0 if torch.cuda.is_available() else -1, det_size=(320, 320))
        active_prov = app.det_model.session.get_providers() if hasattr(app, 'det_model') else execution_providers
        print("   -> InsightFace Providers: {}".format(active_prov), flush=True)
    except Exception as e:
        print("   -> Canh bao CUDA: {}. Chuyen sang CPU.".format(e), flush=True)
        app = FaceAnalysis(name='buffalo_s', providers=['CPUExecutionProvider'])
        app.prepare(ctx_id=-1, det_size=(320, 320))

    # 4. KHỞI TẠO BỘ NHẬN DIỆN KÝ TỰ (M, N, 0, P + NOISE)
    print("[4/5] Khoi tao AirGestureRecognizer (Nguong tin cay >= 85%)...", flush=True)
    model_path = "./resources/command_cnn_mnop.pth"
    if not os.path.exists(model_path) and os.path.exists("./command_cnn_mnop.pth"):
        model_path = "./command_cnn_mnop.pth"

    gesture_recognizer = AirGestureRecognizer(
        model_path=model_path,
        confidence_threshold=0.85
    )
    if hasattr(gesture_recognizer, 'model') and gesture_recognizer.model is not None:
        gesture_recognizer.model = gesture_recognizer.model.to(device)
        gesture_recognizer.device = device
        print("   -> AirWritingCNN da san sang tren thiet bi: {}".format(device), flush=True)

    # 5. NẠP CƠ SỞ DỮ LIỆU KHUÔN MẶT TỪ 'team_faces'
    team_database: Dict[str, np.ndarray] = {}
    print("\n[5/5] Dang nap co so du lieu khuon mat tu 'team_faces' (warm-up)...", flush=True)
    if not os.path.exists("team_faces"):
        print("[LOI] Khong tim thay thu muc 'team_faces'.", flush=True)
        return

    image_files = [f for f in os.listdir("team_faces") if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
    if not image_files:
        print("[CANH BAO] Thu muc 'team_faces' dang trong! He thong se khong the cap quyen.", flush=True)
    else:
        for idx, filename in enumerate(image_files, 1):
            img_path = os.path.join("team_faces", filename)
            print(" -> [{}/{}] Dang nap anh: {}...".format(idx, len(image_files), filename), end=" ", flush=True)
            img = cv2.imread(img_path)
            if img is not None:
                faces = app.get(img)
                if len(faces) == 1 and faces[0].embedding is not None:
                    member_name = os.path.splitext(filename)[0]
                    team_database[member_name] = faces[0].embedding
                    print("OK!", flush=True)
                else:
                    print("KHONG THAY MAT!", flush=True)
            else:
                print("LOI DOC FILE!", flush=True)
        print("==> Da nap thanh cong {} thanh vien vao he thong.".format(len(team_database)), flush=True)

    # 6. KHỞI TẠO LUỒNG CAMERA ĐA LUỒNG CHỐNG TRỄ HÌNH
    cam_stream = ThreadedCamera(
        source=camera_source,
        width=FRAME_WIDTH,
        height=FRAME_HEIGHT,
        reconnect_interval=2.0
    ).start()

    w_frame = FRAME_WIDTH
    h_frame = FRAME_HEIGHT
    canvas = np.zeros((h_frame, w_frame, 3), dtype=np.uint8)

    # Bộ lọc làm mượt chống rung tay (Moving Average)
    SMOOTHING_WINDOW = 4
    smooth_x_queue = deque(maxlen=SMOOTHING_WINDOW)
    smooth_y_queue = deque(maxlen=SMOOTHING_WINDOW)
    prev_x, prev_y = 0, 0

    stroke_points: List[Tuple[int, int]] = []
    is_drawing = False

    # Cơ chế trễ xác nhận kết thúc nét vẽ (Debounce: 0.60 giây)
    DEBOUNCE_TIME_SEC = 0.60
    release_start_time: Optional[float] = None

    # Biến trạng thái Phiên làm việc (Session Lock & Timeout 20s)
    is_authorized = False
    authorized_member_name = "NONE"
    auth_face_bbox: Optional[Tuple[int, int, int, int]] = None
    last_activity_time: float = time.perf_counter()

    hand_state_str = "IDLE"
    safety_reason = "WAITING FOR ONE FACE"
    last_identity_check = 0.0
    last_cmd_display = "NONE -> SPI: NONE"
    feedback_text = ""
    feedback_color = (0, 255, 0)
    feedback_timer = 0

    fps_time_prev = time.perf_counter()
    fps_history = deque(maxlen=30)
    latency_ms = 0.0

    # Bảng ánh xạ mã lệnh Hex chuẩn cho 4 ký tự M, N, 0, P
    HEX_COMMAND_MAP: Dict[str, Tuple[str, List[int]]] = {
        'M': ('0x6E2B', [0xAA, 0x6E, 0x2B, 0xFF]),
        'N': ('0x9953', [0xAA, 0x99, 0x53, 0xFF]),
        '0': ('0x3D12', [0xAA, 0x3D, 0x12, 0xFF]),
        'P': ('0xA21D', [0xAA, 0xA2, 0x1D, 0xFF]),
    }

    print("\n" + "=" * 75, flush=True)
    print("   HE THONG SAN SANG HOAT DONG (SESSION LOCK + ANTI-BYSTANDER FILTER)!", flush=True)
    print("   - PHIM DIEU KHIEN:", flush=True)
    print("     * 'c': Xoa canvas thu cong (Clear Board)", flush=True)
    print("     * 'r': Khoa phien FaceID ngay lap tuc (Lock system)", flush=True)
    print("     * 'q': Thoat chuong trinh an toan (Quit)", flush=True)
    print("=" * 75 + "\n", flush=True)

    window_title = 'Big Project AI - Jetson Nano 4GB HUD'

    # --- VÒNG LẶP PIPELINE CHÍNH ---
    while True:
        loop_start = time.perf_counter()
        ret, frame, is_reconnecting = cam_stream.read()

        if not ret or frame is None or is_reconnecting:
            reconnect_frame = np.zeros((h_frame, w_frame, 3), dtype=np.uint8)
            cv2.rectangle(reconnect_frame, (40, h_frame // 2 - 55), (w_frame - 40, h_frame // 2 + 55), (25, 25, 35), cv2.FILLED)
            cv2.rectangle(reconnect_frame, (40, h_frame // 2 - 55), (w_frame - 40, h_frame // 2 + 55), (0, 165, 255), 2)
            cv2.putText(reconnect_frame, "RECONNECTING TO CAMERA...", (95, h_frame // 2 - 5), cv2.FONT_HERSHEY_DUPLEX, 0.85, (0, 165, 255), 2)
            cv2.putText(reconnect_frame, "Source: {}".format(str(camera_source)[:48]), (95, h_frame // 2 + 30), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (200, 200, 200), 1)
            cv2.imshow(window_title, reconnect_frame)

            is_authorized = False
            authorized_member_name = "NONE"
            auth_face_bbox = None
            canvas.fill(0)
            stroke_points = []
            is_drawing = False
            release_start_time = None
            prev_x, prev_y = 0, 0
            smooth_x_queue.clear()
            smooth_y_queue.clear()
            last_cmd_display = "NONE -> SPI: NONE"
            last_identity_check = 0.0
            safety_reason = "CAMERA LOST"
            key = cv2.waitKey(50) & 0xFF
            if key == ord('q'):
                print("\n[INFO] Dang dong chuong trinh an toan...", flush=True)
                break
            continue

        if frame.shape[1] != w_frame or frame.shape[0] != h_frame:
            frame = cv2.resize(frame, (w_frame, h_frame))

        frame = cv2.flip(frame, 1)

        # Fail closed: Hands alone cannot establish which person owns a hand.
        # Authentication and periodic identity verification run separately from
        # gesture inference; no hand inference or SPI output is enabled here.
        countdown_ratio = 0.0
        session_remaining_sec = 0.0
        now = time.perf_counter()
        if is_authorized and session_expired(last_activity_time, now, SESSION_TIMEOUT_SEC):
            is_authorized = False
            authorized_member_name = "NONE"
            auth_face_bbox = None
            last_cmd_display = "NONE -> SPI: NONE"
            last_identity_check = 0.0
            safety_reason = "SESSION TIMEOUT"

        if not is_authorized:
            try:
                faces = app.get(frame)
                candidates = []
                for face in faces:
                    name = match_identity(face.embedding, team_database, compute_euclidean_distance)
                    if name is not None:
                        candidates.append((face, name))
                candidate, safety_reason = select_unique_face(faces, candidates)
                if candidate is not None:
                    face, name = candidate
                    x1, y1, x2, y2 = [int(v) for v in face.bbox]
                    bbox = [x1, y1, x2 - x1, y2 - y1]
                    if bbox[2] <= 0 or bbox[3] <= 0 or not os.path.isdir(model_dir):
                        safety_reason = "INVALID FACE BBOX"
                    else:
                        prediction = np.zeros((1, 3))
                        model_names = sorted(f for f in os.listdir(model_dir) if f.endswith('.pth'))
                        for model_name in model_names:
                            h_input, w_input, model_type, scale = parse_model_name(model_name)
                            crop = image_cropper.crop(org_img=frame, bbox=bbox, scale=scale,
                                                      out_w=w_input, out_h=h_input, crop=scale is not None)
                            prediction += model_test.predict(crop, os.path.join(model_dir, model_name))
                        if model_names and int(np.argmax(prediction)) == 1:
                            is_authorized = True
                            authorized_member_name = name
                            auth_face_bbox = tuple(bbox)
                            last_activity_time = now
                            last_identity_check = now
                            safety_reason = "HAND OWNER UNVERIFIED"
                        else:
                            safety_reason = "FACE SPOOF OR MODEL MISSING"
            except Exception as exc:
                safety_reason = "FACE CHECK ERROR"
                print("[SAFETY] Face check failed: {}".format(exc), flush=True)
        elif now - last_identity_check >= 0.5:
            # Do not accept stale detections as proof of continued presence.
            last_identity_check = now
            try:
                faces = app.get(frame)
                candidates = []
                for face in faces:
                    name = match_identity(face.embedding, team_database, compute_euclidean_distance)
                    if name is not None:
                        candidates.append((face, name))
                candidate, reason = select_unique_face(faces, candidates)
                if candidate is None or candidate[1] != authorized_member_name:
                    is_authorized = False
                    authorized_member_name = "NONE"
                    auth_face_bbox = None
                    safety_reason = "FACE LOST OR AMBIGUOUS"
                else:
                    face = candidate[0]
                    x1, y1, x2, y2 = [int(v) for v in face.bbox]
                    if x2 <= x1 or y2 <= y1:
                        raise ValueError("invalid face bbox")
                    auth_face_bbox = (x1, y1, x2 - x1, y2 - y1)
                    safety_reason = "HAND OWNER UNVERIFIED"
            except Exception as exc:
                is_authorized = False
                authorized_member_name = "NONE"
                auth_face_bbox = None
                safety_reason = "FACE TRACK ERROR"
                print("[SAFETY] Identity check failed: {}".format(exc), flush=True)

        if is_authorized:
            session_remaining_sec = max(0.0, SESSION_TIMEOUT_SEC - (time.perf_counter() - last_activity_time))
            hand_state_str = "BLOCKED: " + safety_reason
        else:
            hand_state_str = "LOCKED: " + safety_reason
        # Clear every partial gesture and debounce whenever ownership is unverified.
        canvas.fill(0)
        stroke_points = []
        is_drawing = False
        release_start_time = None
        prev_x, prev_y = 0, 0
        smooth_x_queue.clear()
        smooth_y_queue.clear()

        # -------------------------------------------------------------
        # GIAO DIỆN TRỰC QUAN (HUD OVERLAY)
        # -------------------------------------------------------------
        loop_end = time.perf_counter()
        latency_ms = (loop_end - loop_start) * 1000.0

        time_now = time.perf_counter()
        fps_step = 1.0 / max((time_now - fps_time_prev), 1e-5)
        fps_time_prev = time_now
        fps_history.append(fps_step)
        avg_fps = sum(fps_history) / len(fps_history)

        panel_h = 72
        overlay = frame.copy()
        cv2.rectangle(overlay, (0, 0), (w_frame, panel_h), (20, 22, 28), cv2.FILLED)
        cv2.addWeighted(overlay, 0.72, frame, 0.28, 0, frame)
        cv2.line(frame, (0, panel_h), (w_frame, panel_h), (60, 65, 75), 1)

        if is_authorized:
            cv2.circle(frame, (20, 22), 6, (0, 255, 0), cv2.FILLED)
            cv2.putText(
                frame,
                "FACE ID: GRANTED ({}) [{:.0f}s]".format(authorized_member_name, session_remaining_sec),
                (34, 26),
                cv2.FONT_HERSHEY_DUPLEX,
                0.52,
                (0, 255, 0),
                1
            )
        else:
            cv2.circle(frame, (20, 22), 6, (0, 0, 255), cv2.FILLED)
            cv2.putText(frame, "FACE ID: LOCKED (SCAN FACE TO UNLOCK)", (34, 26), cv2.FONT_HERSHEY_DUPLEX, 0.52, (0, 0, 255), 1)

        fps_color = (0, 255, 0) if avg_fps >= 18 else (0, 165, 255) if avg_fps >= 12 else (0, 0, 255)
        cv2.putText(frame, "FPS: {:.1f} | {:.1f}ms".format(avg_fps, latency_ms), (w_frame - 170, 26), cv2.FONT_HERSHEY_DUPLEX, 0.50, fps_color, 1)

        state_color = (0, 255, 255) if "DRAWING" in hand_state_str else (0, 255, 0) if "IDLE" in hand_state_str else (200, 200, 200)
        cv2.putText(frame, "HAND: {}".format(hand_state_str), (20, 56), cv2.FONT_HERSHEY_SIMPLEX, 0.50, state_color, 1)
        cv2.putText(frame, "LAST CMD: {}".format(last_cmd_display), (w_frame - 310, 56), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (255, 220, 100), 1)

        if countdown_ratio > 0.0 and release_start_time is not None:
            bar_w = 260
            bar_h = 10
            bar_x = (w_frame - bar_w) // 2
            bar_y = panel_h + 15
            cv2.rectangle(frame, (bar_x, bar_y), (bar_x + bar_w, bar_y + bar_h), (40, 40, 40), cv2.FILLED)
            fill_w = int(bar_w * countdown_ratio)
            cv2.rectangle(frame, (bar_x, bar_y), (bar_x + fill_w, bar_y + bar_h), (0, 220, 255), cv2.FILLED)
            cv2.rectangle(frame, (bar_x, bar_y), (bar_x + bar_w, bar_y + bar_h), (200, 200, 200), 1)
            rem_sec = max(0.0, DEBOUNCE_TIME_SEC - (time.perf_counter() - release_start_time))
            cv2.putText(frame, "CONFIRMING IN {:.2f}s...".format(rem_sec), (bar_x + 40, bar_y - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 255), 1)

        if feedback_timer > 0:
            feedback_timer -= 1
            box_w, box_h = 420, 38
            box_x = (w_frame - box_w) // 2
            box_y = h_frame - 75
            overlay_fb = frame.copy()
            cv2.rectangle(overlay_fb, (box_x, box_y), (box_x + box_w, box_y + box_h), (15, 15, 20), cv2.FILLED)
            cv2.addWeighted(overlay_fb, 0.85, frame, 0.15, 0, frame)
            cv2.rectangle(frame, (box_x, box_y), (box_x + box_w, box_y + box_h), feedback_color, 2)
            cv2.putText(frame, feedback_text, (box_x + 18, box_y + 25), cv2.FONT_HERSHEY_DUPLEX, 0.58, feedback_color, 1)

        # Mini Canvas Preview góc dưới bên phải
        mini_w, mini_h = 130, 98
        pos_x = w_frame - mini_w - 12
        pos_y = h_frame - mini_h - 12
        mini_canvas = cv2.resize(canvas, (mini_w, mini_h), interpolation=cv2.INTER_AREA)

        cv2.rectangle(frame, (pos_x - 2, pos_y - 18), (pos_x + mini_w + 2, pos_y + mini_h + 2), (255, 255, 255), 1)
        cv2.rectangle(frame, (pos_x - 2, pos_y - 18), (pos_x + mini_w + 2, pos_y), (60, 60, 60), cv2.FILLED)
        cv2.putText(frame, "CANVAS PREVIEW", (pos_x + 8, pos_y - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (255, 255, 255), 1)
        frame[pos_y:pos_y + mini_h, pos_x:pos_x + mini_w] = mini_canvas

        cv2.imshow(window_title, frame)

        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            print("\n[INFO] Dang dong chuong trinh an toan...", flush=True)
            break
        elif key == ord('c'):
            canvas = np.zeros((h_frame, w_frame, 3), dtype=np.uint8)
            stroke_points = []
            is_drawing = False
            release_start_time = None
            smooth_x_queue.clear()
            smooth_y_queue.clear()
            feedback_text = "CANVAS CLEARED"
            feedback_color = (255, 255, 255)
            feedback_timer = 25
            print("[USER] Da xoa canvas thu cong.", flush=True)
        elif key == ord('r'):
            is_authorized = False
            authorized_member_name = "NONE"
            auth_face_bbox = None
            canvas = np.zeros((h_frame, w_frame, 3), dtype=np.uint8)
            stroke_points = []
            is_drawing = False
            release_start_time = None
            prev_x, prev_y = 0, 0
            smooth_x_queue.clear()
            smooth_y_queue.clear()
            last_identity_check = 0.0
            last_cmd_display = "NONE -> SPI: NONE"
            safety_reason = "MANUAL LOCK"
            feedback_text = "FACE ID SESSION RESET -> LOCKED"
            feedback_color = (0, 165, 255)
            feedback_timer = 40
            print("[USER] Da reset phien FaceID. He thong tro ve trang thai LOCKED.", flush=True)

    cam_stream.stop()
    try:
        hands.close()
    except Exception:
        pass
    cv2.destroyAllWindows()
    if HAS_SPI_HARDWARE and spi_bus is not None:
        try:
            spi_bus.close()
        except Exception:
            pass
    print("[INFO] Da giai phong Camera, MediaPipe va SPI Master thanh cong.", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Big Project AI - Jetson Nano 4GB & RTSP Pipeline")
    parser.add_argument(
        "--source",
        default=os.environ.get("CAMERA_SOURCE", CAMERA_SOURCE),
        help="USB camera index or RTSP URL"
    )
    args = parser.parse_args()
    run_full_pipeline(args.source)

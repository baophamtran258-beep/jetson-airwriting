import cv2
import numpy as np
import torch
import torch.nn as nn
import os
from src.session_safety import COMMAND_PACKETS

class AirWritingCNN(nn.Module):
    """
    Mang CNN gon nhe (Lightweight CNN) nhan dang ky tu net ve tren Jetson & PC.
    Dau vao: 1x64x64 (Anh xam 64x64 da can giua va lam day net)
    Dau ra: 5 lop (0: M, 1: N, 2: 0, 3: P, 4: Noise)
    """
    def __init__(self, num_classes=5):
        super(AirWritingCNN, self).__init__()
        self.features = nn.Sequential(
            # Block 1: 64x64 -> 32x32
            nn.Conv2d(1, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),

            # Block 2: 32x32 -> 16x16
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),

            # Block 3: 16x16 -> 8x8
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),

            # Adaptive pool ve 4x4
            nn.AdaptiveAvgPool2d((4, 4))
        )
        self.classifier = nn.Sequential(
            nn.Dropout(0.35),
            nn.Linear(128 * 4 * 4, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(0.2),
            nn.Linear(128, num_classes)
        )

    def forward(self, x):
        feat = self.features(x)
        feat = feat.view(feat.size(0), -1)
        return self.classifier(feat)


def process_canvas_roi(canvas, target_size=64, padding_ratio=0.18, dilate_iter=1, min_dim=40, min_pixels=80):
    """
    Bo loc hinh hoc & Tien xu ly Canvas thong minh:
    1. Tim Bounding Box cua net ve trang tren nen den.
    2. Kiem tra kich thuoc khung bao (w >= min_dim va h >= min_dim)
       va tong so pixel trang (count >= min_pixels) de loai bo cham ngau nhien / rung tay.
    3. Cat (Crop) vung chu.
    4. Lam day net ve (cv2.dilate) de net ve lien mach, ro net.
    5. Dem padding va dua ve giua khung vuong target_size x target_size.
    Tra ve: (roi_square, (x, y, w, h), "OK") hoac (None, bbox, "REASON")
    """
    if canvas is None:
        return None, None, "CANVAS_NONE"

    if len(canvas.shape) == 3:
        gray = cv2.cvtColor(canvas, cv2.COLOR_BGR2GRAY)
    else:
        gray = canvas.copy()

    # Threshold dam bao nen den tuyet doi (0) va net ve trang (255)
    _, thresh = cv2.threshold(gray, 30, 255, cv2.THRESH_BINARY)
    pts = cv2.findNonZero(thresh)
    if pts is None or len(pts) < min_pixels:
        return None, None, f"TOO_FEW_PIXELS ({len(pts) if pts is not None else 0} < {min_pixels})"

    x, y, w, h = cv2.boundingRect(pts)
    # Kiem tra bo loc hinh hoc theo yeu cau: w < 40 hoac h < 40 la huy
    if w < min_dim or h < min_dim:
        return None, (x, y, w, h), f"TOO_SMALL (w={w}, h={h} < {min_dim})"

    # Cat ROI net ve
    cropped = thresh[y:y+h, x:x+w]

    # Lam day net ve de mang CNN bat duoc dac trung ro rang hon
    if dilate_iter > 0:
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        cropped = cv2.dilate(cropped, kernel, iterations=dilate_iter)

    # Tao khung vuong de giu nguyen ti le goc (Aspect Ratio Preservation)
    side = max(w, h)
    pad = int(side * padding_ratio)
    total_side = side + 2 * pad

    square_canvas = np.zeros((total_side, total_side), dtype=np.uint8)
    offset_y = pad + (side - h) // 2
    offset_x = pad + (side - w) // 2
    square_canvas[offset_y:offset_y+h, offset_x:offset_x+w] = cropped

    # Resize ve target_size (64x64)
    processed_roi = cv2.resize(square_canvas, (target_size, target_size), interpolation=cv2.INTER_AREA)

    return processed_roi, (x, y, w, h), "OK"


class AirGestureRecognizer:
    def __init__(self, model_path="./resources/command_cnn_mnop.pth", confidence_threshold=0.85):
        # 5 lop du lieu: M, N, 0, P va lop Noise thu 5 de chu dong loai bo net bay
        self.classes = ['M', 'N', '0', 'P', 'Noise']
        self.confidence_threshold = confidence_threshold

        self.command_names = {
            'M': "M - Qua / Tien (6E2B)",
            'N': "N - Nguoc / Lui (9953)",
            '0': "0 - Xuoi / Nhanh (3D12)",
            'P': "P - Cham (A21D)"
        }

        self.opcode_map = {k: v[1:3] for k, v in COMMAND_PACKETS.items()}

        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.num_classes = 5
        self.model = AirWritingCNN(num_classes=self.num_classes).to(self.device)
        self.has_cnn = False

        if os.path.exists(model_path):
            try:
                state_dict = torch.load(model_path, map_location=self.device)
                # Kiem tra so luong class trong checkpoint
                if 'classifier.4.weight' in state_dict:
                    ckpt_classes = state_dict['classifier.4.weight'].shape[0]
                    if ckpt_classes != self.num_classes:
                        self.num_classes = ckpt_classes
                        self.model = AirWritingCNN(num_classes=self.num_classes).to(self.device)

                self.model.load_state_dict(state_dict)
                self.model.eval()
                self.has_cnn = True
                print(f"[AirGestureRecognizer] Da nap CNN Model ({self.num_classes} classes) tu {model_path} ({self.device})", flush=True)
            except Exception as e:
                print(f"[AirGestureRecognizer] Khong the nap {model_path}: {e}. Chuyen sang bo phan tich hinh hoc.", flush=True)
        else:
            print(f"[AirGestureRecognizer] Chua co {model_path}. Kich hoat bo phan tich hinh hoc thong minh.", flush=True)

    def preprocess_tensor(self, canvas):
        roi, bbox, status = process_canvas_roi(canvas, target_size=64, padding_ratio=0.18, dilate_iter=1, min_dim=40, min_pixels=80)
        if roi is None:
            return None, None, status

        tensor = roi.astype(np.float32) / 255.0
        tensor = (tensor - 0.5) / 0.5
        tensor = torch.tensor(tensor, dtype=torch.float32).unsqueeze(0).unsqueeze(0).to(self.device)
        return tensor, (roi, bbox), "OK"

    def predict(self, canvas, stroke_points=None):
        """
        Du doan ky tu kem theo:
        1. Bo loc hinh hoc min_dim >= 40 va min_pixels >= 80
        2. Nguong tin cay chat che >= confidence_threshold (0.85)
        3. Loai bo lop 'Noise' (neu trung vao Noise se tra ve INVALID)
        Tra ve: (char_cmd, conf, cmd_str, status_code)
        """
        tensor, meta, status = self.preprocess_tensor(canvas)
        if tensor is None:
            return None, 0.0, "", status

        roi, bbox = meta
        x, y, w, h = bbox

        # 1. Neu co Model CNN da nap trong so
        if self.has_cnn:
            with torch.no_grad():
                out = self.model(tensor)
                probs = torch.softmax(out, dim=1).cpu().numpy()[0]
                idx = np.argmax(probs)
                conf = float(probs[idx])

            pred_class = self.classes[idx] if idx < len(self.classes) else "Unknown"

            # Neu mo hinh nhan ra day la lop Noise
            if pred_class == "Noise":
                return None, conf, "INVALID / UNKNOWN (NOISE DETECTED)", "DETECTED_AS_NOISE"

            # Kiem tra nguong tin cay toi thieu 0.85 (85%)
            if not self.confidence_threshold <= conf <= 1.0:
                return None, conf, f"LOW CONFIDENCE ({conf*100:.1f}% < {self.confidence_threshold*100:.0f}%)", "LOW_CONFIDENCE"

            if pred_class in ['M', 'N', '0', 'P']:
                return pred_class, conf, f"Command: {self.command_names[pred_class]}", "OK"
            else:
                return None, conf, "INVALID / UNKNOWN", "UNKNOWN_CLASS"

        # 2. Bo phan tich hinh hoc du phong (Rule-based)
        char, conf = self._classify_geometry(roi, bbox, stroke_points)
        if char and conf >= self.confidence_threshold:
            return char, conf, f"Command: {self.command_names[char]}", "OK"
        elif char:
            return None, conf, f"LOW CONFIDENCE ({conf*100:.1f}% < {self.confidence_threshold*100:.0f}%)", "LOW_CONFIDENCE"

        return None, 0.0, "INVALID / UNKNOWN", "GEOMETRY_REJECTED"

    def _classify_geometry(self, roi, bbox, stroke_points):
        x, y, w, h = bbox
        h_roi, w_roi = roi.shape

        # 1. Kiem tra so '0' (Vong tron khep kin)
        cy1, cy2 = int(h_roi * 0.35), int(h_roi * 0.65)
        cx1, cx2 = int(w_roi * 0.35), int(w_roi * 0.65)
        center_zone = roi[cy1:cy2, cx1:cx2]
        center_density = np.sum(center_zone > 0) / float(max(center_zone.size, 1))

        if stroke_points and len(stroke_points) >= 12:
            start_p = np.array(stroke_points[0])
            end_p = np.array(stroke_points[-1])
            d_closure = np.linalg.norm(start_p - end_p)
            if d_closure < max(w, h) * 0.38 and center_density < 0.20:
                return '0', 0.91

        # 2. Kiem tra chu 'P'
        top_half = roi[:int(h_roi * 0.5), :]
        bot_half = roi[int(h_roi * 0.5):, :]
        top_cols = np.where(top_half > 0)[1]
        bot_cols = np.where(bot_half > 0)[1]

        top_span = (np.max(top_cols) - np.min(top_cols)) if len(top_cols) > 0 else 0
        bot_span = (np.max(bot_cols) - np.min(bot_cols)) if len(bot_cols) > 0 else 0

        if top_span > bot_span * 1.55 and bot_span < w_roi * 0.50:
            return 'P', 0.88

        # 3. Phan biet 'M' va 'N'
        if stroke_points and len(stroke_points) >= 15:
            pts = np.array(stroke_points)
            diff_y = np.diff(pts[:, 1])
            smooth_dy = np.convolve(diff_y, np.ones(5)/5, mode='valid') if len(diff_y) >= 5 else diff_y
            sign_changes = np.where(np.diff(np.sign(smooth_dy)))[0]
            num_peaks_y = len(sign_changes)

            diff_all = np.diff(pts, axis=0)
            path_len = np.sum(np.sqrt(np.sum(diff_all**2, axis=1)))
            ratio_len = path_len / float(max(h, 1))

            if ratio_len > 2.8 and num_peaks_y >= 3:
                return 'M', 0.87
            elif ratio_len < 2.5 and num_peaks_y <= 2:
                return 'N', 0.86

        return None, 0.0

    def build_spi_packet(self, char_cmd):
        """
        Dong goi khung tin SPI 4-byte theo chuan:
        [0xAA, Byte_High, Byte_Low, 0xFF]
        - 'M' -> [0xAA, 0x6E, 0x2B, 0xFF] (Ma 6E2B)
        - 'N' -> [0xAA, 0x99, 0x53, 0xFF] (Ma 9953)
        - '0' -> [0xAA, 0x3D, 0x12, 0xFF] (Ma 3D12)
        - 'P' -> [0xAA, 0xA2, 0x1D, 0xFF] (Ma A21D)
        """
        if char_cmd not in self.opcode_map:
            return None

        byte_high, byte_low = self.opcode_map[char_cmd]
        packet = bytearray([0xAA, byte_high, byte_low, 0xFF])
        return packet

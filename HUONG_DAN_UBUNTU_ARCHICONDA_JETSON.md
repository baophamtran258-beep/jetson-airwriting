# Cài đặt thử nghiệm: Jetson Nano 4 GB, JetPack 4.6.1

Mục tiêu: Jetson Nano t210ref, L4T R32.7.1, Ubuntu 18.04, CUDA 10.2,
Archiconda env `airobot` với Python 3.6. Đây là hướng dẫn **chưa được chạy
kiểm chứng trên Jetson của bạn**; thực hiện từng bước và dừng ở lỗi đầu tiên.
Không chạy các lệnh trong tài liệu này trên PC Windows.

**Chạy mặc định ở chế độ mô phỏng.** Chỉ dùng `--spi-bench` khi đã tháo driver động cơ.
Đối chiếu cấu hình SPI với firmware STM32 trước khi phát tín hiệu.
Cần cả Hands và Pose. Nhiều mặt hoặc nhiều tay sẽ chặn lệnh. Các ngưỡng ghép tay
chưa được đo trên Nano. Phím r khóa phiên, c xóa nét, q thoát.

Nano 4 GB developer kit dùng nguồn 5.1 V phù hợp qua jack tròn và jumper J48
theo tài liệu của bo; không dùng nguồn 12–19 V của Orin. Xác nhận đúng phiên bản
bo, nguồn và cực tính trước khi cấp nguồn.

## 1. Xác định máy và môi trường

Các lệnh trong tài liệu là dành cho Bash trên Jetson:

```bash
uname -m
cat /etc/nv_tegra_release
df -h /
free -h
swapon --show
command -v conda || true
conda env list 2>/dev/null || true
```

Cần thấy `aarch64`, R32.7.1 và đủ dung lượng. Không xóa bất kỳ thư mục
Miniconda/Anaconda/Archiconda hoặc môi trường hiện có. Nếu `airobot` đã tồn tại,
hãy kiểm tra phiên bản trước khi quyết định dùng hoặc tạo môi trường khác.

Swap có thể giúp tránh thiếu RAM khi build, nhưng không đảm bảo hết OOM hay tăng
VRAM. Với mục tiêu 6 GB swap, trước tiên xem `swapon --show` và `/etc/fstab`.
Chỉ khi cần tạo mới, `/swapfile` chưa tồn tại và phân vùng `/` còn ít nhất
12 GiB, có thể dùng khối sau; dừng nếu bất kỳ lệnh nào báo lỗi:

```bash
avail_kb=$(df -Pk / | awk 'NR==2 {print $4}')
if [ "$avail_kb" -lt 12582912 ] || [ -e /swapfile ]; then
    echo "STOP: chua du 12 GiB hoac /swapfile da ton tai; hay kiem tra thu cong"
else
    sudo fallocate -l 6G /swapfile &&
    sudo chmod 600 /swapfile &&
    sudo mkswap /swapfile &&
    sudo swapon /swapfile &&
    echo "Swap da bat; kiem tra swapon --show truoc khi them vao /etc/fstab."
fi
swapon --show
```

Nếu muốn swap tồn tại sau reboot, chỉ thêm dòng sau **một lần** vào
`/etc/fstab` sau khi xác nhận không có dòng tương ứng:

```bash
grep -n '^[[:space:]]*/swapfile[[:space:]]' /etc/fstab || true
```

Dòng cần thêm thủ công khi chưa tồn tại: `/swapfile none swap sw 0 0`.
Trên một số filesystem `swapon` có thể từ chối file tạo bằng `fallocate`;
không tiếp tục sửa `fstab` nếu lệnh kích hoạt thất bại.

## 2. Chuẩn bị Python

Nếu đã có Conda hoạt động, dùng lại bản đó; nếu chưa có Archiconda, tham khảo
[tài liệu Archiconda](https://github.com/Archiconda/build-tools). Không cài đè
vào thư mục đã có. Link và trình cài cũ có thể không còn khả dụng.

Trường hợp **chưa có Conda** và `~/archiconda3` chưa tồn tại, có thể tải
trình cài aarch64 lịch sử sau. Kiểm tra nguồn và tính toàn vẹn trước khi chạy;
đường tải này chưa được thử từ Jetson của bạn:

```bash
cd ~
wget -O Archiconda3-0.2.3-Linux-aarch64.sh \
  https://github.com/Archiconda/build-tools/releases/download/0.2.3/Archiconda3-0.2.3-Linux-aarch64.sh
ls -lh Archiconda3-0.2.3-Linux-aarch64.sh
sha256sum Archiconda3-0.2.3-Linux-aarch64.sh
```

`sha256sum` chỉ giúp đối chiếu; nó không tự xác minh file nếu không có checksum
đáng tin cậy từ nguồn phát hành. Sau khi kiểm tra, chạy trình cài tương tác bằng
`bash ~/Archiconda3-0.2.3-Linux-aarch64.sh`, chọn đường dẫn chưa tồn tại và
đồng ý `conda init` nếu muốn. Mở terminal mới hoặc nạp
`source ~/archiconda3/etc/profile.d/conda.sh` nếu đã cài đúng đường dẫn đó.

```bash
# Chỉ tạo khi chưa có env airobot:
conda create -n airobot python=3.6
conda activate airobot
python -V
python -m pip --version
export OPENBLAS_CORETYPE=ARMV8
```

Biến OpenBLAS chỉ có hiệu lực trong terminal hiện tại. Nó là biện pháp tương
thích có thể hữu ích, không đảm bảo sửa mọi lỗi `Illegal instruction`.
Luôn xác nhận `python -V` là 3.6 và dùng `python -m pip` trong env đó.

## 3. Gói hệ thống và PyTorch

Các lệnh sau cài gói hệ thống; kiểm tra trước khi đồng ý với apt:

```bash
sudo apt-get update
sudo apt-get install build-essential cmake git curl wget unzip \
  libopenblas-base libopenblas-dev libopenmpi-dev libomp-dev \
  libjpeg-dev zlib1g-dev libpython3-dev libavcodec-dev \
  libavformat-dev libswscale-dev python3-dev v4l-utils
python -m pip install 'pip==21.3.1' 'setuptools<60' 'wheel<0.38'
python -m pip install 'numpy==1.19.4' 'protobuf==3.19.6'
```

Wheel PyTorch 1.10 của NVIDIA cho JetPack 4/Python 3.6 được nêu tại
[PyTorch for Jetson](https://forums.developer.nvidia.com/t/pytorch-for-jetson/72048).
URL dưới đây khớp URL được NVIDIA công bố; việc tải và chạy trên máy này
**chưa được xác nhận**:

```bash
mkdir -p ~/jetson_wheels
cd ~/jetson_wheels
wget -O torch-1.10.0-cp36-cp36m-linux_aarch64.whl \
  https://nvidia.box.com/shared/static/fjtbno0vpo676a25cgvuqc1wty0fkkg6.whl
python -m pip install ./torch-1.10.0-cp36-cp36m-linux_aarch64.whl
python -c "import torch; print('torch:', torch.__version__); print('CUDA:', torch.cuda.is_available())"
```

Dừng nếu tải hoặc cài lỗi, hoặc CUDA là False khi cần GPU. Không đổi tên một
wheel khác để giả làm wheel này. Dự án không trực tiếp import torchvision;
nếu môi trường khác cần torchvision, NVIDIA ghép PyTorch 1.10 với torchvision
0.11.1, nhưng phải build và kiểm chứng riêng trên Jetson.

## 4. MediaPipe, ONNX Runtime và InsightFace

Các wheel này phụ thuộc Python ABI, aarch64, L4T, CUDA và thư viện hệ thống.
Không tự động chọn file đầu tiên bằng `find ... | head`.

### 4.1 MediaPipe 0.8.5

Kho [PINTO0309/mediapipe-bin](https://github.com/PINTO0309/mediapipe-bin)
mô tả bản Nano là experimental. Script tải chính thức của kho sử dụng URL sau;
tính sẵn có của file chưa được kiểm tra trên Jetson của bạn:

```bash
cd ~/jetson_wheels
wget -O mediapipe-v0.8.5.zip \
  https://github.com/PINTO0309/mediapipe-bin/releases/download/v0.8.5/v0.8.5.zip
unzip -l mediapipe-v0.8.5.zip | grep -iE 'py36|cp36|cuda102'
```

Kiểm tra danh sách và chỉ giải nén/cài wheel đúng Jetson CUDA 10.2,
`cp36-cp36m-linux_aarch64`, NumPy 1.19.x. Đối chiếu tên và vị trí thực tế:

```bash
unzip -n mediapipe-v0.8.5.zip -d mediapipe-0.8.5
find mediapipe-0.8.5 -type f -name '*cp36*linux_aarch64.whl' -print
```

Sau khi tự xác minh đường dẫn, thay `/DUONG_DAN/DEN/` bằng đường dẫn thật:

```bash
python -m pip install --no-deps /DUONG_DAN/DEN/mediapipe-0.8.5_cuda102-cp36-cp36m-linux_aarch64.whl
```

Tên trong ví dụ phải khớp chính xác file thực tế. `--no-deps` không cài các
dependency của MediaPipe; phải kiểm tra bằng `pip check` ở bước 5.

### 4.2 ONNX Runtime GPU

Cần wheel **GPU** phù hợp JetPack 4, CUDA 10.2 và Python 3.6/aarch64. Wheel
`onnxruntime_gpu-1.10.0-cp36-cp36m-linux_aarch64.whl` từng được cộng đồng
Jetson sử dụng, nhưng nguồn tải và khả năng tương thích trên máy này chưa được
xác minh. Lấy wheel từ nguồn tin cậy, kiểm tra nội dung/tên và cài file thật:

```bash
python -m pip install /DUONG_DAN/DEN/onnxruntime_gpu-1.10.0-cp36-cp36m-linux_aarch64.whl
```

Không cài chồng `onnxruntime` CPU và `onnxruntime-gpu` một cách mù quáng.
Kiểm tra `CUDAExecutionProvider` trong bước 5; chỉ có tên provider chưa chứng
minh model thực sự chạy GPU.

### 4.3 Các dependency và InsightFace

Đây là các phiên bản mục tiêu lịch sử, **chưa phải bộ khóa đã thử trên Nano**.
Chúng có thể yêu cầu biên dịch lâu, thiếu wheel hoặc xung đột native. Tạo sao
lưu môi trường trước khi thay đổi env đang sử dụng. Không dùng `sudo pip`.

```bash
python -m pip install 'opencv-python==4.5.5.64' 'cython==0.29.36' \
  'scipy==1.5.4' 'scikit-image==0.17.2' 'scikit-learn==0.24.2' \
  'albumentations==0.5.2' 'onnx==1.11.0' 'easydict==1.9' \
  'absl-py' 'attrs' 'flatbuffers' 'matplotlib' 'Pillow' 'requests' 'tqdm' 'prettytable'
python -m pip install --no-build-isolation --no-deps 'insightface==0.7.3'
python -m pip install spidev
python -m pip check
```

`insightface==0.7.3` có thể phải build từ source và có thể không tương thích
với cấu hình cụ thể. Các gói không ghim phiên bản có thể làm thay đổi kết quả
cài. Nếu `pip check` báo lỗi hoặc NumPy/protobuf không còn đúng mục tiêu, dừng
và xử lý dependency; không tự động ép cài lại rồi bỏ qua xung đột.

InsightFace cần model pack `buffalo_s` dưới
`~/.insightface/models/buffalo_s/`; lần đầu có thể cần mạng để tải. Repo này
không bao gồm model đó. Kiểm tra nguồn và điều kiện sử dụng model trước khi dùng.

## 5. Kiểm tra không phát SPI

Trong môi trường `airobot`, import MediaPipe trước các thư viện AI native:

```bash
python -m pip check
python - <<'PY'
import sys
import mediapipe as mp
import cv2
import numpy as np
import torch
import onnxruntime as ort
import insightface
print("Python:", sys.version)
print("MediaPipe:", mp.__version__)
print("OpenCV:", cv2.__version__, "NumPy:", np.__version__)
print("Torch:", torch.__version__, "CUDA:", torch.cuda.is_available())
print("ORT providers:", ort.get_available_providers())
PY
```

Kết quả import chỉ là kiểm tra ban đầu. Nếu OpenCV không mở được cửa sổ GUI
hoặc RTSP, kiểm tra `cv2.getBuildInformation()`, backend và luồng camera;
`opencv-python` cài bằng pip không tự đảm bảo V4L2/FFmpeg/CUDA phù hợp.

## 6. Chạy pipeline

Chép **toàn bộ** thư mục `jetson-airwriting` mới lên Jetson, bao gồm
`src/session_safety.py` và `resources/`. Mỗi ảnh trong `team_faces/` nên
chứa đúng một khuôn mặt và được sử dụng khi có sự đồng ý của người đó.

```bash
cd ~/jetson-airwriting
conda activate airobot
export OPENBLAS_CORETYPE=ARMV8
bash setup_jetson.sh
python main_ai_pipeline.py --source 0
```

`setup_jetson.sh` hiện chỉ kiểm tra sơ bộ, không tự cài hay đổi cấu hình.
Điều chỉnh đường dẫn `cd` theo vị trí thực tế. Dùng môi trường có màn hình GUI.
RTSP có thể truyền qua `--source`; tránh ghi mật khẩu vào code hoặc repo và
lưu ý đối số dòng lệnh có thể hiển thị trong lịch sử/quy trình.

Hiện chưa đo được RAM, FPS, CUDA hay độ chính xác trên Jetson. Khi có lỗi, lưu
toàn bộ thông báo, phiên bản Python, L4T và kết quả `python -m pip check`.


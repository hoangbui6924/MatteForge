# MatteForge-RS

Web tách nền ảnh độ phân giải cao và xử lý ảnh hàng loạt. Phần chính viết bằng Rust, mô hình là BiRefNet_lite (ONNX, chỉ suy luận, không huấn luyện).

- **Rust** (`crates/`): giải mã ảnh, tiền xử lý, suy luận ONNX Runtime, hậu xử lý (tinh chỉnh viền, khử viền màu), máy chủ web axum, CLI.
- **Giao diện** (`web/`): React 19 + Vite + TailwindCSS 4 (cùng bộ công nghệ với ANPR). Bản build được nhúng vào binary Rust.

## Cấu trúc

```
matteforge/
├── crates/
│   ├── core/      decode, preprocess, infer, postprocess, pipeline, batch, metrics (+ benches/)
│   ├── server/    axum: /api/health, /api/remove, /api/mask, /api/batch + giao diện nhúng; chọn mô hình
│   └── cli/       matteforge run | eval | info | scaling
├── web/           React + Vite (npm run build -> web/dist, được nhúng vào server)
├── models/        *.onnx (không đưa lên git)
├── tools/         Python: xuất ONNX và mặt nạ tham chiếu (birefnet_torch.py), FP16 (convert_fp16.py),
│                  bản Python để so sánh (py_pipeline.py, run_rembg.py), biểu đồ và báo cáo
├── scripts/       wsl.sh (build / test / serve / demo / compare / export / info / bench),
│                  experiments.sh (mọi phép đo trong báo cáo)
└── docs/          BAO_CAO.md (báo cáo), results/ (số đo), figures/ (biểu đồ)
```

Dữ liệu DIS5K nằm ở `../data/DIS5K` (DIS-TR 3000, DIS-VD 470, DIS-TE1..4 mỗi tập 500 ảnh).

## Mô hình

Trọng số: BiRefNet_lite (`ZhengPeng7/BiRefNet_lite` trên Hugging Face, giấy phép MIT, Zheng Peng và cộng sự). Không huấn luyện, chỉ suy luận.

**Cách khuyên dùng: tự xuất ONNX bằng `tools/birefnet_torch.py`** (cần PyTorch trong WSL, xem đầu file):

```bash
wsl.sh export        # -> models/BiRefNet_lite.onnx (1024x1024)
wsl.sh export 512    # -> models/BiRefNet_lite-512.onnx
```

Script thay `torchvision.ops.deform_conv2d` (không xuất được ONNX) bằng một bản tương đương viết bằng `grid_sample` + `matmul`. Bản này được kiểm tra khớp torchvision trên dữ liệu ngẫu nhiên, và đầu ra ONNX được so với mô hình PyTorch gốc ngay sau khi xuất (sai lệch xác suất lớn nhất khoảng 1e-8). ONNX Runtime chạy `GridSample` bằng kernel riêng nên nhanh hơn nhiều so với file ONNX chính thức, vốn tách phép này thành hàng trăm Transpose/Mul/Sum/GatherND.

File ONNX chính thức vẫn dùng được (chậm hơn khoảng 2,5 lần, tốn RAM gấp đôi):

```bash
curl -L -o models/BiRefNet_lite-official.onnx \
  https://github.com/ZhengPeng7/BiRefNet/releases/download/v1/BiRefNet-general-bb_swin_v1_tiny-epoch_232.onnx
```

Mô hình có đầu vào cố định; server tự đọc kích thước (1024 hoặc 512) từ file. Đổi mô hình: `--model <file>` hoặc biến `MODEL=...` cho `wsl.sh`.

## Chạy trên máy này (Windows + WSL)

Smart App Control của Windows đang chặn mọi file `.exe` tự biên dịch, nên phần Rust được build và chạy trong WSL Ubuntu. Trình duyệt Windows vẫn mở được qua `localhost`.

```powershell
# 1. build giao diện (chạy trên Windows)
cd web; npm install; npm run build; cd ..

# 2. chạy server trong WSL rồi mở http://localhost:8080
wsl -d Ubuntu -- bash /mnt/e/PRJ/Rush/matteforge/scripts/wsl.sh serve

# các lệnh khác
wsl -d Ubuntu -- bash /mnt/e/PRJ/Rush/matteforge/scripts/wsl.sh test      # cargo test
wsl -d Ubuntu -- bash /mnt/e/PRJ/Rush/matteforge/scripts/wsl.sh demo 20   # tách nền 20 ảnh DIS-VD + IoU/MAE
wsl -d Ubuntu -- bash /mnt/e/PRJ/Rush/matteforge/scripts/wsl.sh compare 10 # Rust so với PyTorch gốc
wsl -d Ubuntu -- bash /mnt/e/PRJ/Rush/matteforge/scripts/wsl.sh bench     # criterion trên ảnh 16 MP
```

### GPU (CUDA trong WSL)

ONNX Runtime 1.31 đi kèm `ort` chỉ có bản CUDA 13 (cần driver NVIDIA ≥ 580). Để chạy trên driver cũ (máy này: 517.48, tối đa CUDA 11.7) mà không phải cập nhật driver, MatteForge có feature `load-dynamic`: tệp thực thi nạp ONNX Runtime lúc chạy từ `ORT_DYLIB_PATH`, và `ort` chấp nhận mọi bản ≥ 1.17. Ta dùng bản chính thức **ONNX Runtime 1.18.1 cho CUDA 11.8** + cuDNN 8.9 (chạy được trên driver ≥ 452 nhờ tương thích trong dòng CUDA 11.x). Cài một lần trong WSL (khoảng 3 GB, ở `~/cuda11`):

```bash
mkdir -p ~/cuda11/lib && cd ~/cuda11
curl -LO https://github.com/microsoft/onnxruntime/releases/download/v1.18.1/onnxruntime-linux-x64-gpu-1.18.1.tgz
tar xzf onnxruntime-linux-x64-gpu-1.18.1.tgz && cp -a onnxruntime-linux-x64-gpu-1.18.1/lib/*.so* lib/
python3 -m venv /tmp/dl && /tmp/dl/bin/pip download --no-deps --only-binary=:all: --python-version 3.12 \
  --platform manylinux2014_x86_64 --platform manylinux1_x86_64 -d wheels \
  nvidia-cudnn-cu11==8.9.6.50 nvidia-cublas-cu11==11.11.3.6 nvidia-cuda-runtime-cu11==11.8.89 \
  nvidia-cufft-cu11==10.9.0.58 nvidia-curand-cu11==10.3.0.86 nvidia-cuda-nvrtc-cu11==11.8.89
for w in wheels/*.whl; do unzip -jo "$w" '*.so*' -d lib; done
```

Khi có `~/cuda11/lib/libonnxruntime.so`, `scripts/wsl.sh` tự build bản GPU (`--no-default-features --features cuda,load-dynamic`, thư mục build riêng `~/matteforge-target-gpu`), đặt `ORT_DYLIB_PATH`, `LD_LIBRARY_PATH` và chạy với `--gpu`; `CPU_ONLY=1` để bỏ qua. Nếu GPU không dùng được, chương trình tự chạy bằng CPU. Kiểm tra: `wsl.sh info` phải in `"device": "cuda"`.

Máy có driver ≥ 580 có thể dùng cách cũ: thư viện CUDA 13 + cuDNN 9 ở `~/cuda13` (`pip install nvidia-cuda-runtime nvidia-cublas nvidia-cufft nvidia-curand nvidia-cudnn-cu13`), build với `--features cuda`.

Khi sửa giao diện: chạy server như trên, rồi `cd web; npm run dev` và mở http://localhost:5173 (Vite chuyển `/api` sang cổng 8080).

## API

| Method | Đường dẫn | Dữ liệu gửi (multipart) | Trả về |
|---|---|---|---|
| GET | `/api/health` | | JSON: các mô hình chọn được (`models`), mô hình đang nạp, CPU/GPU, kích thước đầu vào |
| POST | `/api/remove` | `image`, `bg` = `transparent` / `white` / `#rrggbb`, `model` (tùy chọn) | PNG đã tách nền; header `x-matteforge-timings` |
| POST | `/api/mask` | `image`, `model` (tùy chọn) | PNG mặt nạ đen trắng |
| POST | `/api/batch` | nhiều `images`, `bg`, `output` = `cutout` / `mask`, `model` (tùy chọn) | file zip (ảnh lỗi ghi vào `loi.txt`) |

`model` là `quality` (mô hình `--model`, 1024) hoặc `fast` (`--fast-model`, mặc định `models/BiRefNet_lite-512.onnx`, chỉ có khi file tồn tại). Mỗi lúc chỉ một mô hình nằm trong bộ nhớ: đổi mô hình thì bản cũ được giải phóng trước khi nạp bản mới.

Mã lỗi: 400 thiếu/sai tham số, 413 file quá lớn, 422 file không phải ảnh hợp lệ, 503 chưa nạp mô hình.

## Số đo (CPU Ryzen 7 5800H 8 nhân, WSL 7,6 GB RAM, 10 ảnh đầu DIS-VD)

### Suy luận và chất lượng

| Mô hình | Thời gian/ảnh (trung vị) | RAM đỉnh | IoU / MAE so với nhãn DIS5K |
|---|---|---|---|
| ONNX chính thức, 1024² | 15,2 s | 6,9 GB | 0,809 / 0,072 |
| **Tự xuất (GridSample), 1024², mặc định** | **6,0 s** | **2,95 GB** | **0,810 / 0,071** |
| Tự xuất, 512² | 1,5 s | 1,2 GB | 0,593 / 0,098 |
| PyTorch gốc (CPU, tham chiếu) | khoảng 11 s | | 0,808 / 0,073 |

Pipeline Rust so với PyTorch gốc trên cùng ảnh (KPI "sát bản PyTorch"): **IoU 0,996, MAE 0,0018** với mô hình mặc định (0,995 / 0,0017 với file chính thức). Bản 512² nhanh gấp 4 lần nhưng mất nhiều chất lượng, chỉ hợp để xem trước.

### Các bước Rust (criterion, ảnh 16 MP)

| Bước | Thời gian |
|---|---|
| Khử viền màu (blur fusion) | 6,5 s → 1,56 s sau tối ưu (bỏ phép làm mờ thừa, cộng dồn trượt, chia dải cột song song) |
| Phóng mặt nạ / ghép RGBA / ghép nền trắng | 26 ms / 58 ms / 43 ms |

### Đã thử, không dùng

| Cách | Kết quả |
|---|---|
| INT8 (lượng tử hóa động MatMul, `tools/quantize_int8.py`) | không nhanh hơn: profiling cho thấy 2/3 thời gian nằm ở deformable conv của decoder, MatMul chỉ khoảng 8% |
| DirectML trên RTX 3060 6 GB | hết VRAM ở 1024² (bản ONNX chính thức FP32); Rust lại chạy trong WSL nên không dùng DirectML được |
| CUDA trong WSL | đã cài sẵn thư viện; cần driver NVIDIA ≥ 580 (máy đang là 517) |

## Việc tiếp theo

1. Chất lượng: chạy `wsl.sh compare` trên nhiều ảnh hơn (cả DIS-TE1..4) để có số liệu đủ tin cậy cho báo cáo.
2. Tốc độ: GPU qua CUDA khi cập nhật driver; thử FP16 cho GPU; cho phép chọn mô hình 512 (nhanh) / 1024 (chất lượng) trên giao diện.
3. Benchmark so với PIL/rembg; đo RAM khi xử lý 200 ảnh liên tiếp.
4. `cargo audit`, `cargo deny`; CI.

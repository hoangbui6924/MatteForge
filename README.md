# MatteForge-RS

Web tách nền ảnh độ phân giải cao và xử lý ảnh hàng loạt. Phần chính viết bằng Rust, mô hình là BiRefNet_lite (ONNX, chỉ suy luận, không huấn luyện).

- **Rust** (`crates/`): giải mã ảnh, tiền xử lý, suy luận ONNX Runtime, hậu xử lý (tinh chỉnh viền, khử viền màu), máy chủ web axum, CLI.
- **Giao diện** (`web/`): React 19 + Vite + TailwindCSS 4 (cùng bộ công nghệ với ANPR). Bản build được nhúng vào binary Rust.

## Cấu trúc

```
matteforge/
├── crates/
│   ├── core/      decode, preprocess, infer, postprocess, pipeline, batch, metrics (+ benches/)
│   ├── server/    axum: /api/health, /api/remove, /api/mask, /api/batch + giao diện nhúng
│   └── cli/       matteforge run | eval | info
├── web/           React + Vite (npm run build -> web/dist, được nhúng vào server)
├── models/        BiRefNet_lite.onnx (không đưa lên git)
├── tools/         birefnet_torch.py (xuất ONNX, mặt nạ tham chiếu PyTorch), quantize_int8.py
└── scripts/wsl.sh build / test / serve / demo / compare / export / info / bench trong WSL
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

`ort` 2.0.0-rc.15 dùng ONNX Runtime 1.31, bản dựng sẵn chỉ có cho **CUDA 13**, nên cần:

1. Driver NVIDIA trên Windows đủ mới cho CUDA 13 (dòng 580 trở lên). Driver 517 hiện tại chỉ chạy được CUDA 11.7: khi đó MatteForge báo `undefined symbol: cuTensorMapEncodeTiled` rồi tự chạy bằng CPU.
2. Thư viện CUDA 13 + cuDNN 9 trong WSL (đã cài sẵn ở `~/cuda13`, khoảng 2 GB):

   ```bash
   python3 -m venv ~/cuda13
   ~/cuda13/bin/pip install nvidia-cuda-runtime nvidia-cublas nvidia-cufft nvidia-curand nvidia-cudnn-cu13
   ```

Khi có `~/cuda13`, `scripts/wsl.sh` tự build với feature `cuda`, đặt `LD_LIBRARY_PATH` và chạy với `--gpu`; đặt `CPU_ONLY=1` để bỏ qua. Kiểm tra thiết bị đang dùng: `wsl.sh info`.

Khi sửa giao diện: chạy server như trên, rồi `cd web; npm run dev` và mở http://localhost:5173 (Vite chuyển `/api` sang cổng 8080).

## API

| Method | Đường dẫn | Dữ liệu gửi (multipart) | Trả về |
|---|---|---|---|
| GET | `/api/health` | | JSON: mô hình đã nạp chưa, CPU/GPU, kích thước đầu vào |
| POST | `/api/remove` | `image`, `bg` = `transparent` / `white` / `#rrggbb` | PNG đã tách nền; header `x-matteforge-timings` |
| POST | `/api/mask` | `image` | PNG mặt nạ đen trắng |
| POST | `/api/batch` | nhiều `images`, `bg`, `output` = `cutout` / `mask` | file zip (ảnh lỗi ghi vào `loi.txt`) |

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

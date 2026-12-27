# MatteForge-RS

Web tách nền ảnh độ phân giải cao và xử lý ảnh hàng loạt. Phần chính viết bằng Rust, mô hình là BiRefNet_lite (ONNX, chỉ suy luận, không huấn luyện).

- **Rust** (`crates/`): giải mã ảnh (cả ảnh RAW của máy ảnh), tiền xử lý, suy luận ONNX Runtime, hậu xử lý (tinh chỉnh viền, khử viền màu; tùy chọn tính trong không gian sáng tuyến tính), máy chủ web axum, CLI, thư viện Python (PyO3).
- **Giao diện** (`web/`): React 19 + Vite + TailwindCSS 4 (cùng bộ công nghệ với ANPR). Bản build được nhúng vào binary Rust.

## Cấu trúc

```
matteforge/
├── crates/
│   ├── core/      decode, raw, color, preprocess, infer, postprocess, pipeline, batch, metrics (+ benches/)
│   ├── server/    axum: /api/health, /api/remove, /api/mask, /api/batch + giao diện nhúng; chọn mô hình
│   ├── cli/       matteforge run | eval | info | scaling
│   └── py/        thư viện Python `matteforge` (PyO3 + maturin), xem crates/py/README.md
├── web/           React + Vite (npm run build -> web/dist, được nhúng vào server)
├── models/        *.onnx (không đưa lên git)
├── tools/         Python: xuất ONNX và mặt nạ tham chiếu (birefnet_torch.py), FP16 (convert_fp16.py),
│                  bản Python để so sánh (py_pipeline.py, run_rembg.py), đo thư viện Python
│                  (bench_binding.py), RAW so với rawpy (bench_raw.py), hồ sơ samply
│                  (profile_job.py, profile_summary.py), biểu đồ và báo cáo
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

Bản FP16 cho GPU (cùng chất lượng, nửa bộ nhớ, nhanh hơn khoảng 6 lần trên GPU 6 GB); `wsl.sh` tự dùng bản này khi chạy GPU nếu file tồn tại:

```bash
~/pybench/bin/python tools/convert_fp16.py models/BiRefNet_lite.onnx models/BiRefNet_lite-fp16.onnx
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

## Ảnh RAW và không gian sáng tuyến tính

- **RAW** (feature `raw`, bật mặc định): CR2, NEF, ARW, DNG, PEF, ORF, RW2, RAF và các định dạng khác mà [rawloader](https://github.com/pedrocr/rawloader) đọc được. rawloader chỉ đọc dữ liệu cảm biến; phần hiện ảnh (mức đen/trắng, cân bằng trắng, nội suy màu 3×3 cho mọi CFA, ma trận màu của máy, gamma sRGB, hướng xoay) nằm ở `crates/core/src/raw.rs` và chạy song song theo dải hàng. Không có đường cong tông màu hay giảm nhiễu. CLI, API và `matteforge.decode` đều nhận RAW; giao diện web chưa cho chọn. rawloader dùng giấy phép LGPL-2.1: build với `--no-default-features --features bundled` để bỏ hẳn.
- **Tuyến tính** (`--linear` cho CLI và server, `linear=True` trong Python): thu phóng, khử viền và ghép tính trên cường độ sáng thay vì trên giá trị sRGB, qua bảng tra (256 phần tử vào, 65.536 phần tử ra). Trên 470 ảnh DIS-VD mặt nạ không tốt hơn (IoU 0,7855 so với 0,7864) nên mặc định vẫn là sRGB; chế độ này có ích khi ghép lên nền mới.

## Thư viện Python

`crates/py` đóng gói lõi thành mô-đun `matteforge` cho Python: ảnh vào là mảng NumPy (đọc tại chỗ, không sao chép), mọi lời gọi nhả GIL, chạy được trên CPython không GIL (3.14t, 3.15t). Chi tiết và ví dụ ở [crates/py/README.md](crates/py/README.md).

```bash
# trong WSL, trong một virtualenv có numpy
pip install "maturin>=1.17,<2"
cd crates/py && maturin develop --release && cd ../..
pytest crates/py/tests
python -c "import matteforge, numpy as np; e = matteforge.Engine('models/BiRefNet_lite.onnx'); print(e)"
```

`cargo build` / `cargo test` ở thư mục gốc bỏ qua crate này (không cần Python); `cargo clippy --workspace` vẫn kiểm tra nó.

## Số đo

Máy đo: Ryzen 7 5800H (8 nhân/16 luồng), RTX 3060 Laptop 6 GB (driver 517.48), WSL 2 với 7,4 GB RAM. Chi tiết, biểu đồ và cách đo: [docs/BAO_CAO.md](docs/BAO_CAO.md) (Chương 4) và [docs/results/summary.md](docs/results/summary.md); chạy lại mọi phép đo bằng `bash scripts/experiments.sh all` trong WSL.

### Chất lượng

| Phép đo | Kết quả |
|---|---|
| Rust so với PyTorch gốc (30 ảnh DIS-VD) | IoU 0,990 (trung vị 0,996), MAE 0,0027; so với nhãn Rust 0,790 / PyTorch 0,787 |
| Toàn bộ DIS-TE1..4 (2.000 ảnh, GPU FP16) | IoU 0,912; maxF 0,966 / 0,967 / 0,961 / 0,934 |
| Bản tự xuất so với bản ONNX chính thức (cùng 99 ảnh) | IoU 0,9277 / 0,9281: như nhau |
| FP16 so với FP32 (400 ảnh) | IoU 0,9157 / 0,9160: như nhau |
| Mô hình 512 (400 ảnh) | IoU 0,758: chỉ để xem trước |

### Tốc độ (20 ảnh DIS-VD trung bình 5 MP, trung vị mỗi ảnh, tách nền + khử viền + PNG)

| Cách chạy | Thời gian |
|---|---|
| Python (Pillow + NumPy + onnxruntime), CPU | 9,68 s |
| rembg 2.0, cùng mô hình, không khử viền, CPU | 5,91 s |
| **Rust, CPU** | **5,09 s** |
| Rust, CPU, mô hình 512 | 1,29 s |
| Rust, GPU FP32 | 2,03 s |
| **Rust, GPU FP16 (mặc định khi có GPU)** | **0,45 s** |
| Rust, GPU, mô hình 512 | 0,26 s |

Từng bước trên ảnh 16 MP, Rust so với Pillow/NumPy: thu nhỏ 7,6 ms / 55 ms, phóng mặt nạ 6,7 / 62 ms, ghép RGBA 13,6 / 97 ms, ghép nền trắng 12,7 / 274 ms, khử viền màu 0,23 s / 11,2 s (nhanh hơn 7,1 - 49,6 lần). Khử viền màu gộp mỗi lượt lọc vào một lần quét ảnh theo dải dọc (khoảng 100 byte bộ nhớ mỗi điểm ảnh thay vì 600), nhanh hơn 6,2 lần so với cách lọc từng kênh, từng chiều.

### Số luồng và bộ nhớ

- Các bước Rust (16 ảnh, 102 MP): tăng tốc 1,76 / 2,99 / 4,41 / 4,02 lần với 2 / 4 / 8 / 16 luồng; trần của CPU này đo bằng phép thử chỉ tính toán là 6,2 lần với 8 luồng. Suy luận ONNX Runtime trên CPU: 2,8 lần với 8 luồng.
- 200 ảnh liên tiếp, 2 ảnh đồng thời: RSS đỉnh 4,2 GB cả CPU và GPU, không tăng theo thời gian.

### Thư viện Python (ảnh 16 MP, CPython 3.14 / 3.15t không GIL)

- Thu phóng + ánh xạ alpha + ghép lên nền (chỉ tiêu ≥ 10 lần của đề tài): nhanh hơn Pillow/NumPy 10,8 / 11,2 lần; ở chế độ tuyến tính 16,9 lần.
- `ThreadPoolExecutor`, 32 ảnh 2048×1536, hậu xử lý mỗi ảnh một lõi: 1,9 / 3,3 / 5,3 / 6,4 lần với 2 / 4 / 8 / 16 luồng, như nhau trên 3.14 và 3.15t; GIL vẫn tắt trên 3.15t. Pillow/NumPy dừng ở 1,5 lần.
- Một lời gọi qua ranh giới Python - Rust: 0,5 µs.

### Ảnh RAW và hồ sơ samply

- Giải mã 4 tệp RAW 16 - 24 MP (Canon CR2, Sony ARW, Pentax DNG, Nikon NEF, mẫu CC0 từ raw.pixls.us, không có trong kho mã): 0,29 - 0,52 s, nhanh hơn rawpy (LibRaw, nội suy song tuyến tính) 2,0 - 5,0 lần.
- samply trên một tác vụ Python 3.15t (đọc RAW, `Engine.remove`, hậu xử lý 8 luồng): suy luận ONNX Runtime 78,1%, khử viền màu 17,8%, hiện ảnh RAW 1,4%, thu phóng 0,7%, ghép 0,6%, mã Python và NumPy 0,2%.

### Đã thử, không dùng

| Cách | Kết quả |
|---|---|
| INT8 (lượng tử hóa động MatMul, `tools/quantize_int8.py`) | không nhanh hơn: 2/3 thời gian nằm ở deformable conv của decoder, MatMul chỉ khoảng 8% |
| ONNX chính thức trên GPU 6 GB | hết bộ nhớ GPU (khối 822 MB trong chuỗi thay deform conv) |
| DirectML | Rust chạy trong WSL nên không dùng được; CUDA qua `load-dynamic` thay thế |
| Tắt busy-wait của luồng ONNX Runtime | không đổi tốc độ; vẫn tắt để máy chủ không tốn CPU khi rảnh |

## Báo cáo

`docs/BAO_CAO.md` là nguồn của báo cáo; xuất Word bằng:

```bash
python tools/make_figures.py && python tools/make_diagrams.py
python tools/build_report.py docs/BAO_CAO.md report/BAO_CAO.docx --figures report/figures --meta report/meta.txt
```

Báo cáo được dựng trên khuôn `report/template.docx` (một báo cáo mẫu theo đúng thể thức của trường: hai trang bìa có khung và logo, lời cảm ơn, mục lục, danh sách ký hiệu, hình, bảng, rồi lời mở đầu đánh số trang La Mã và các chương đánh số từ 1; đặt khác bằng `--template`). Bộ dựng giữ hai trang bìa và các kiểu chữ của khuôn, thay toàn bộ nội dung. Cần chạy ở nơi có `python-docx`, LibreOffice (`soffice`) và `pdftotext` (trong WSL): bộ dựng xuất thử ra PDF để lấy số trang cho mục lục và các danh sách, rồi in số trang phần chính (Chương 1 đến hết Tài liệu tham khảo) và phần Phụ lục.

`report/` không đưa lên git: khuôn `template.docx` (có thông tin cá nhân), hình có ảnh DIS5K (giấy phép không cho phân phối lại, kể cả ảnh đã xử lý) do `scripts/experiments.sh examples` tạo, ảnh chụp giao diện, và `report/meta.txt` (thông tin trang bìa, ghi đè phần đầu của BAO_CAO.md).

## Việc tiếp theo

1. Chạy theo ô (tiling) cho ảnh rất lớn để giữ chi tiết mảnh.
2. Khử viền màu chỉ trên dải viền của mặt nạ (phần Rust lớn nhất trong hồ sơ samply).
3. Đánh giá trên ảnh chân dung (P3M-10k).
4. Hiện ảnh RAW tốt hơn (đường cong tông màu, giảm nhiễu) và cho chọn RAW trên giao diện web.

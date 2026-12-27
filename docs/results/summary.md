# Số liệu đo (tự sinh bởi tools/make_figures.py)

## Môi trường đo

| Mục | Giá trị |
|---|---|
| cpu | AMD Ryzen 7 5800H with Radeon Graphics |
| logical_cpus | 16 |
| ram_gb_wsl | 7.4 |
| gpu | NVIDIA GeForce RTX 3060 Laptop GPU, 6144 MiB, 517.48 |
| os | Ubuntu 26.04.1 LTS (WSL2), kernel 6.18.58.1-microsoft-standard-WSL2 |
| rustc | rustc 1.100.1 (20ddd0171 2026-11-25) |
| onnxruntime_rust_cpu | 1.31 (bundled by ort 2.0.0-rc.15) |
| onnxruntime_rust_gpu | 1.18.1 CUDA 11.8 build, cuDNN 8.9 (ort load-dynamic) |
| python | 3.14.4 |
| numpy | 2.5.5 |
| pillow | 13.0.0 |
| onnxruntime_python | 1.32.0 |
| torch | 2.16.0+cpu |

## Từng bước trên ảnh 16 MP (4896x3264), Rust so với Python

| Bước | Rust (ms) | Python PIL/NumPy (ms) | Rust nhanh hơn |
|---|---|---|---|
| Thu nhỏ 16 MP -> 1024 | 7.7 | 59.3 | x7.7 |
| Thu nhỏ + chuẩn hóa tensor | 9.5 | 84.7 | x8.9 |
| Phóng mặt nạ 1024 -> 16 MP | 6.8 | 61.9 | x9.1 |
| Ghép RGBA | 14.4 | 95.1 | x6.6 |
| Ghép lên nền trắng | 13.3 | 275.0 | x20.7 |
| Khử viền màu | 1 390.2 | 11 488.6 | x8.3 |

## Tối ưu hậu xử lý: Rust trước và sau (ảnh 16 MP)

| Bước | Trước (ms) | Sau (ms) | Thay đổi |
|---|---|---|---|
| Thu nhỏ 16 MP -> 1024 | 8.5 | 7.7 | x1.10 |
| Thu nhỏ + chuẩn hóa tensor | 10.0 | 9.5 | x1.05 |
| Phóng mặt nạ 1024 -> 16 MP | 24.4 | 6.8 | x3.59 |
| Ghép RGBA | 42.2 | 14.4 | x2.93 |
| Ghép lên nền trắng | 39.0 | 13.3 | x2.93 |
| Khử viền màu | 1 404.9 | 1 390.2 | x1.01 |

## Thời gian cả pipeline mỗi ảnh (20 ảnh DIS-VD, trung vị, ms; tách nền + khử viền + PNG)

| Cách chạy | Giải mã | Tiền xử lý | Suy luận | Hậu xử lý | Mã hóa PNG | Tổng |
|---|---|---|---|---|---|---|
| Rust, CPU, 1024 | 17 | 6 | 4 902 | 391 | 16 | 5 392 |
| Python (PIL + NumPy + onnxruntime), CPU, 1024 | 24 | 49 | 5 711 | 3 072 | 168 | 9 128 |
| Rust, CPU, 1024, không khử viền | 17 | 7 | 5 434 | 12 | 45 | 5 496 |
| Python, CPU, 1024, không khử viền | 24 | 50 | 6 149 | 71 | 406 | 6 739 |
| rembg 2.0 (cùng mô hình, không khử viền), CPU, 1024 | - | - | - | - | - | 5 408 |
| Rust, CPU, 512 | 17 | 4 | 1 189 | 490 | 15 | 1 704 |
| Rust, GPU CUDA, 1024 FP32 | 16 | 7 | 1 911 | 543 | 15 | 2 491 |
| Rust, GPU CUDA, 1024 FP16 | 17 | 7 | 329 | 517 | 16 | 880 |
| Rust, GPU CUDA, 512 | 17 | 4 | 135 | 439 | 14 | 616 |

## Tăng tốc theo số luồng, các bước Rust (16 ảnh, 102 MP)

| Số luồng | Thời gian (s) | Ảnh/giây | Tăng tốc |
|---|---|---|---|
| 1 | 23.27 | 0.69 | x1.00 |
| 2 | 13.43 | 1.19 | x1.73 |
| 4 | 8.16 | 1.96 | x2.85 |
| 8 | 7.01 | 2.28 | x3.32 |
| 16 | 7.68 | 2.08 | x3.03 |

## Suy luận ONNX Runtime trên CPU theo số luồng (5 ảnh, trung vị)

| Số luồng | Suy luận (ms) | Tăng tốc |
|---|---|---|
| 1 | 13 918 | x1.00 |
| 2 | 8 206 | x1.70 |
| 4 | 5 497 | x2.53 |
| 8 | 4 777 | x2.91 |
| 16 | 4 976 | x2.80 |

## RAM khi xử lý 200 ảnh liên tiếp (DIS-TE, 2 ảnh đồng thời)

| Thiết bị | RSS đỉnh (MB) | RSS trung vị nửa sau (MB) | Thời gian (phút) |
|---|---|---|---|
| GPU CUDA | 5 360 | 3 558 | 3.3 |
| CPU | 3 657 | 1 826 | 19.1 |

## Độ trung thực so với PyTorch gốc (30 ảnh DIS-VD)

| Cách chạy | IoU vs PyTorch | MAE vs PyTorch | IoU vs nhãn | MAE vs nhãn | maxF vs nhãn |
|---|---|---|---|---|---|
| Rust, CPU | 0.9897 | 0.0027 | 0.7904 | 0.0492 | 0.8727 |
| Rust, GPU | 0.9898 | 0.0026 | 0.7903 | 0.0492 | 0.8726 |
| Python + onnxruntime | 1.0000 | 0.0007 | 0.7871 | 0.0508 | 0.8697 |
| rembg | 0.9849 | 0.0036 | 0.7862 | 0.0517 | 0.8699 |
| PyTorch gốc | 1 | 0 | 0.7871 | 0.0511 | 0.8697 |

## Các biến thể mô hình trên DIS-TE1..4 (100 ảnh mỗi tập; GPU trừ bản chính thức)

| Mô hình | Tập | Số ảnh | IoU | MAE | maxF | Suy luận (ms, trung vị) |
|---|---|---|---|---|---|---|
| Tự xuất 1024 FP32 | DIS-TE1 | 100 | 0.9245 | 0.0068 | 0.9619 | 1 871 |
| Tự xuất 1024 FP32 | DIS-TE2 | 99 | 0.9325 | 0.0094 | 0.9672 | 1 846 |
| Tự xuất 1024 FP32 | DIS-TE3 | 100 | 0.9183 | 0.0129 | 0.9593 | 2 261 |
| Tự xuất 1024 FP32 | DIS-TE4 | 100 | 0.8885 | 0.0192 | 0.9417 | 2 279 |
| Tự xuất 1024 FP16 | DIS-TE1 | 100 | 0.9244 | 0.0068 | 0.9618 | 325 |
| Tự xuất 1024 FP16 | DIS-TE2 | 99 | 0.9322 | 0.0094 | 0.9670 | 323 |
| Tự xuất 1024 FP16 | DIS-TE3 | 100 | 0.9180 | 0.0129 | 0.9591 | 327 |
| Tự xuất 1024 FP16 | DIS-TE4 | 100 | 0.8881 | 0.0192 | 0.9415 | 328 |
| Tự xuất 512 | DIS-TE1 | 100 | 0.7406 | 0.0209 | 0.8172 | 132 |
| Tự xuất 512 | DIS-TE2 | 99 | 0.8084 | 0.0248 | 0.8810 | 136 |
| Tự xuất 512 | DIS-TE3 | 100 | 0.7356 | 0.0381 | 0.8093 | 135 |
| Tự xuất 512 | DIS-TE4 | 100 | 0.7457 | 0.0499 | 0.8417 | 136 |
| Bản chính thức 1024 (CPU, 25 ảnh/tập) | DIS-TE1 | 25 | 0.9555 | 0.0063 | 0.9798 | 13 255 |
| Bản chính thức 1024 (CPU, 25 ảnh/tập) | DIS-TE2 | 24 | 0.9456 | 0.0087 | 0.9741 | 12 845 |
| Bản chính thức 1024 (CPU, 25 ảnh/tập) | DIS-TE3 | 25 | 0.9157 | 0.0142 | 0.9595 | 12 607 |
| Bản chính thức 1024 (CPU, 25 ảnh/tập) | DIS-TE4 | 25 | 0.8964 | 0.0178 | 0.9460 | 12 492 |

## Các biến thể trên cùng 99 ảnh mà bản chính thức đã chạy (25 ảnh đầu mỗi tập DIS-TE)

| Mô hình | Số ảnh | IoU | MAE |
|---|---|---|---|
| Tự xuất 1024 FP32 | 99 | 0.9277 | 0.0119 |
| Tự xuất 1024 FP16 | 99 | 0.9275 | 0.0119 |
| Tự xuất 512 | 99 | 0.7993 | 0.0364 |
| Bản chính thức 1024 | 99 | 0.9281 | 0.0118 |

## Thư viện Python: các bước trên ảnh 16 MP, CPython 3.14 (có GIL)

| Bước | Pillow/NumPy (ms) | matteforge (ms) | Nhanh hơn |
|---|---|---|---|
| Thu nhỏ về 1024×1024 | 54.5 | 7.8 | x7.0 |
| Phóng + chỉnh mặt nạ lên 16 MP | 91.0 | 13.4 | x6.8 |
| Ghép RGBA | 98.4 | 14.4 | x6.9 |
| Ghép lên nền trắng | 274.8 | 12.5 | x21.9 |
| Khử viền màu | 10 629.1 | 1 413.0 | x7.5 |
| Toàn bộ hậu xử lý (nền trắng) | 11 374.6 | 1 425.5 | x8.0 |

Chi phí một lời gọi qua ranh giới Python - Rust (ảnh 1×1): 0.56 µs

## Thư viện Python: các bước trên ảnh 16 MP, CPython 3.15t (không GIL)

| Bước | Pillow/NumPy (ms) | matteforge (ms) | Nhanh hơn |
|---|---|---|---|
| Thu nhỏ về 1024×1024 | 54.9 | 8.1 | x6.8 |
| Phóng + chỉnh mặt nạ lên 16 MP | 73.6 | 13.9 | x5.3 |
| Ghép RGBA | 92.7 | 14.8 | x6.3 |
| Ghép lên nền trắng | 261.0 | 14.2 | x18.4 |
| Khử viền màu | 9 159.1 | 1 384.0 | x6.6 |
| Toàn bộ hậu xử lý (nền trắng) | 9 497.5 | 1 432.0 | x6.6 |

Chi phí một lời gọi qua ranh giới Python - Rust (ảnh 1×1): 0.52 µs

## Thư viện Python: ThreadPoolExecutor, 32 ảnh 2048×1536, hậu xử lý nền trắng, mỗi lời gọi một lõi

| Cấu hình | 1 luồng | 2 luồng | 4 luồng | 8 luồng | 16 luồng |
|---|---|---|---|---|---|
| matteforge, CPython 3.14 (có GIL) | 1.62 ảnh/s (x1.00) | 3.45 ảnh/s (x2.13) | 4.99 ảnh/s (x3.07) | 5.13 ảnh/s (x3.16) | 4.80 ảnh/s (x2.96) |
| matteforge, CPython 3.15t (không GIL) | 1.62 ảnh/s (x1.00) | 3.23 ảnh/s (x1.99) | 4.92 ảnh/s (x3.03) | 5.27 ảnh/s (x3.25) | 4.85 ảnh/s (x2.99) |
| Pillow/NumPy, CPython 3.14 (có GIL) | 0.66 ảnh/s (x1.00) | 0.93 ảnh/s (x1.40) | 0.98 ảnh/s (x1.49) | 0.86 ảnh/s (x1.30) | 0.75 ảnh/s (x1.14) |
| Pillow/NumPy, CPython 3.15t (không GIL) | 0.70 ảnh/s (x1.00) | 0.97 ảnh/s (x1.39) | 1.03 ảnh/s (x1.47) | 0.90 ảnh/s (x1.28) | 0.83 ảnh/s (x1.19) |

## Thư viện Python: Engine.remove trên 20 ảnh DIS-VD (cpu, BiRefNet_lite.onnx)

| Chỉ số | Giá trị |
|---|---|
| Engine.remove, trung vị (ms) | 5 481 |
| Giải mã bằng Pillow, trung vị (ms) | 28 |
| Cỡ ảnh trung vị (MP) | 5.1 |

## Mô hình mặc định trên toàn bộ DIS-TE (GPU)

| Tập | Số ảnh | IoU | MAE | F tại 0,5 | maxF |
|---|---|---|---|---|---|
| DIS-TE1 | 500 | 0.9307 | 0.0061 | 0.9621 | 0.9661 |
| DIS-TE2 | 499 | 0.9307 | 0.0091 | 0.9631 | 0.9665 |
| DIS-TE3 | 500 | 0.9182 | 0.0125 | 0.9577 | 0.9607 |
| DIS-TE4 | 500 | 0.8692 | 0.0244 | 0.9293 | 0.9338 |

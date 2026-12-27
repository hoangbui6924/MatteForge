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
| Thu nhỏ 16 MP -> 1024 | 7.6 | 55.1 | x7.2 |
| Thu nhỏ + chuẩn hóa tensor | 9.4 | 97.2 | x10.3 |
| Phóng mặt nạ 1024 -> 16 MP | 6.7 | 61.6 | x9.2 |
| Ghép RGBA | 13.6 | 96.7 | x7.1 |
| Ghép lên nền trắng | 12.7 | 273.5 | x21.5 |
| Khử viền màu | 226.6 | 11 232.0 | x49.6 |

## Tối ưu hậu xử lý: Rust trước và sau (ảnh 16 MP)

| Bước | Trước (ms) | Sau (ms) | Thay đổi |
|---|---|---|---|
| Thu nhỏ 16 MP -> 1024 | 8.5 | 7.6 | x1.11 |
| Thu nhỏ + chuẩn hóa tensor | 10.0 | 9.4 | x1.06 |
| Phóng mặt nạ 1024 -> 16 MP | 24.4 | 6.7 | x3.63 |
| Ghép RGBA | 42.2 | 13.6 | x3.10 |
| Ghép lên nền trắng | 39.0 | 12.7 | x3.06 |
| Khử viền màu | 1 404.9 | 226.6 | x6.20 |

## Thời gian cả pipeline mỗi ảnh (20 ảnh DIS-VD, trung vị, ms; tách nền + khử viền + PNG)

| Cách chạy | Giải mã | Tiền xử lý | Suy luận | Hậu xử lý | Mã hóa PNG | Tổng |
|---|---|---|---|---|---|---|
| Rust, CPU, 1024 | 17 | 7 | 5 022 | 88 | 16 | 5 087 |
| Python (PIL + NumPy + onnxruntime), CPU, 1024 | 25 | 51 | 6 088 | 3 078 | 168 | 9 682 |
| Rust, CPU, 1024, không khử viền | 17 | 7 | 5 434 | 12 | 45 | 5 496 |
| Python, CPU, 1024, không khử viền | 24 | 50 | 6 149 | 71 | 406 | 6 739 |
| rembg 2.0 (cùng mô hình, không khử viền), CPU, 1024 | - | - | - | - | - | 5 909 |
| Rust, CPU, 512 | 17 | 4 | 1 147 | 84 | 17 | 1 291 |
| Rust, GPU CUDA, 1024 FP32 | 18 | 6 | 1 903 | 80 | 16 | 2 025 |
| Rust, GPU CUDA, 1024 FP16 | 17 | 6 | 329 | 76 | 16 | 446 |
| Rust, GPU CUDA, 512 | 18 | 4 | 135 | 86 | 15 | 262 |

## Tăng tốc theo số luồng, các bước Rust (16 ảnh, 102 MP)

| Số luồng | Thời gian (s) | Ảnh/giây | Tăng tốc |
|---|---|---|---|
| 1 | 8.93 | 1.79 | x1.00 |
| 2 | 5.08 | 3.15 | x1.76 |
| 4 | 2.99 | 5.36 | x2.99 |
| 8 | 2.03 | 7.90 | x4.41 |
| 16 | 2.22 | 7.20 | x4.02 |

## Suy luận ONNX Runtime trên CPU theo số luồng (5 ảnh, trung vị)

| Số luồng | Suy luận (ms) | Tăng tốc |
|---|---|---|
| 1 | 14 484 | x1.00 |
| 2 | 8 241 | x1.76 |
| 4 | 5 936 | x2.44 |
| 8 | 5 214 | x2.78 |
| 16 | 5 329 | x2.72 |

## RAM khi xử lý 200 ảnh liên tiếp (DIS-TE, 2 ảnh đồng thời)

| Thiết bị | RSS đỉnh (MB) | RSS trung vị nửa sau (MB) | Thời gian (phút) |
|---|---|---|---|
| GPU CUDA | 4 192 | 3 435 | 1.6 |
| CPU | 4 198 | 2 073 | 18.2 |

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
| Thu nhỏ về 1024×1024 | 63.2 | 8.4 | x7.5 |
| Phóng + chỉnh mặt nạ lên 16 MP | 92.6 | 13.4 | x6.9 |
| Ghép RGBA | 102.0 | 15.5 | x6.6 |
| Ghép lên nền trắng | 297.0 | 14.7 | x20.2 |
| Khử viền màu | 10 968.3 | 251.1 | x43.7 |
| Toàn bộ hậu xử lý (nền trắng) | 10 900.0 | 262.1 | x41.6 |
| Thu nhỏ về 1024×1024, tuyến tính | 366.7 | 32.1 | x11.4 |
| Ghép lên nền trắng, tuyến tính | 526.7 | 12.2 | x43.2 |
| Khử viền màu, tuyến tính | 10 667.5 | 243.8 | x43.8 |
| KPI: thu phóng + ánh xạ màu + ghép alpha (sRGB) | 418.7 | 38.7 | x10.8 |
| KPI: thu phóng + ánh xạ màu + ghép alpha (tuyến tính) | 969.0 | 57.3 | x16.9 |

Chi phí một lời gọi qua ranh giới Python - Rust (ảnh 1×1): 0.51 µs

## Thư viện Python: các bước trên ảnh 16 MP, CPython 3.15t (không GIL)

| Bước | Pillow/NumPy (ms) | matteforge (ms) | Nhanh hơn |
|---|---|---|---|
| Thu nhỏ về 1024×1024 | 54.5 | 8.3 | x6.6 |
| Phóng + chỉnh mặt nạ lên 16 MP | 70.3 | 12.7 | x5.5 |
| Ghép RGBA | 94.2 | 15.3 | x6.2 |
| Ghép lên nền trắng | 262.1 | 14.2 | x18.4 |
| Khử viền màu | 9 659.6 | 236.3 | x40.9 |
| Toàn bộ hậu xử lý (nền trắng) | 10 164.3 | 236.9 | x42.9 |
| Thu nhỏ về 1024×1024, tuyến tính | 349.5 | 33.2 | x10.5 |
| Ghép lên nền trắng, tuyến tính | 523.7 | 13.2 | x39.7 |
| Khử viền màu, tuyến tính | 9 608.2 | 229.9 | x41.8 |
| KPI: thu phóng + ánh xạ màu + ghép alpha (sRGB) | 395.9 | 35.5 | x11.2 |
| KPI: thu phóng + ánh xạ màu + ghép alpha (tuyến tính) | 959.7 | 56.9 | x16.9 |

Chi phí một lời gọi qua ranh giới Python - Rust (ảnh 1×1): 0.53 µs

## Thư viện Python: ThreadPoolExecutor, 32 ảnh 2048×1536, hậu xử lý nền trắng, mỗi lời gọi một lõi

| Cấu hình | 1 luồng | 2 luồng | 4 luồng | 8 luồng | 16 luồng |
|---|---|---|---|---|---|
| matteforge, CPython 3.14 (có GIL) | 4.05 ảnh/s (x1.00) | 7.66 ảnh/s (x1.89) | 13.53 ảnh/s (x3.34) | 21.37 ảnh/s (x5.27) | 26.04 ảnh/s (x6.42) |
| matteforge, CPython 3.15t (không GIL) | 4.06 ảnh/s (x1.00) | 7.40 ảnh/s (x1.82) | 13.14 ảnh/s (x3.24) | 21.23 ảnh/s (x5.23) | 25.51 ảnh/s (x6.28) |
| Pillow/NumPy, CPython 3.14 (có GIL) | 0.65 ảnh/s (x1.00) | 0.96 ảnh/s (x1.48) | 0.98 ảnh/s (x1.51) | 0.86 ảnh/s (x1.33) | 0.80 ảnh/s (x1.23) |
| Pillow/NumPy, CPython 3.15t (không GIL) | 0.69 ảnh/s (x1.00) | 0.95 ảnh/s (x1.37) | 0.99 ảnh/s (x1.44) | 0.88 ảnh/s (x1.28) | 0.83 ảnh/s (x1.20) |

## Thư viện Python: Engine.remove trên 20 ảnh DIS-VD (cpu, BiRefNet_lite.onnx)

| Chỉ số | Giá trị |
|---|---|
| Engine.remove, trung vị (ms) | 5 370 |
| Giải mã bằng Pillow, trung vị (ms) | 28 |
| Cỡ ảnh trung vị (MP) | 5.1 |

## Giải mã ảnh RAW: matteforge.decode so với rawpy 0.28.0 (LibRaw, demosaic tuyến tính)

| Tệp | MP | matteforge (ms) | rawpy (ms) | Nhanh hơn |
|---|---|---|---|---|
| 5G4A9394.CR2 | 22.4 | 517 | 2 013 | x3.9 |
| _DSC1066.ARW | 24.2 | 423 | 853 | x2.0 |
| _MAR0543.DNG | 16.4 | 291 | 1 442 | x5.0 |
| lossless_compressed_14_bit.NEF | 24.3 | 407 | 1 915 | x4.7 |

## CLI trên ảnh RAW (CPU, mô hình 1024, nền trắng)

| name | width | height | decode_ms | preprocess_ms | infer_ms | postprocess_ms | encode_ms | total_ms |
|---|---|---|---|---|---|---|---|---|
| 5G4A9394.CR2 | 5794 | 3868 | 379.3 | 14.6 | 5436.2 | 479.6 | 41.9 | 6351.5 |
| _DSC1066.ARW | 6022 | 4024 | 219.5 | 12.5 | 5425.8 | 625.6 | 15.4 | 6298.8 |
| _MAR0543.DNG | 4992 | 3284 | 231.5 | 13.7 | 5795.0 | 358.1 | 39.1 | 6437.4 |
| lossless_compressed_14_bit.NEF | 6032 | 4032 | 327.5 | 15.8 | 5741.7 | 630.1 | 58.5 | 6773.6 |

## Mô hình mặc định trên toàn bộ DIS-TE (GPU)

| Tập | Số ảnh | IoU | MAE | F tại 0,5 | maxF |
|---|---|---|---|---|---|
| DIS-TE1 | 500 | 0.9307 | 0.0061 | 0.9621 | 0.9661 |
| DIS-TE2 | 499 | 0.9307 | 0.0091 | 0.9631 | 0.9665 |
| DIS-TE3 | 500 | 0.9182 | 0.0125 | 0.9577 | 0.9607 |
| DIS-TE4 | 500 | 0.8692 | 0.0244 | 0.9293 | 0.9338 |

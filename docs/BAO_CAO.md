---
ministry: BỘ XÂY DỰNG        BỘ GIÁO DỤC VÀ ĐÀO TẠO
school: TRƯỜNG ĐẠI HỌC HÀNG HẢI VIỆT NAM
doc_type: BÁO CÁO BÀI TẬP LỚN
course: [TÊN HỌC PHẦN]
title: ĐỀ TÀI: MATTEFORGE-RS | WEB TÁCH NỀN ẢNH ĐỘ PHÂN GIẢI CAO VÀ XỬ LÝ ẢNH HÀNG LOẠT | VIẾT BẰNG RUST (BiRefNet_lite + ONNX Runtime)
lecturer: [Giảng viên hướng dẫn]
student: [Họ và tên học viên]
student_id: [Mã học viên]
place_date: HẢI PHÒNG - 2026
---

<!-- toc -->

# DANH SÁCH KÝ HIỆU, CHỮ VIẾT TẮT

| STT | Ký hiệu / Chữ viết tắt | Ý nghĩa |
|---|---|---|
| 1 | DIS | Dichotomous Image Segmentation - phân đoạn ảnh nhị phân độ chính xác cao |
| 2 | DIS5K | Bộ dữ liệu 5.470 ảnh cho bài toán DIS (DIS-TR, DIS-VD, DIS-TE1..4) |
| 3 | BiRefNet | Bilateral Reference Network - mạng tách chủ thể dùng tham chiếu hai chiều |
| 4 | Swin-T | Swin Transformer bản tiny, mạng xương sống của BiRefNet_lite |
| 5 | ASPP | Atrous Spatial Pyramid Pooling - gộp đặc trưng nhiều độ giãn |
| 6 | DCN | Deformable Convolution - tích chập biến dạng |
| 7 | ONNX | Open Neural Network Exchange - định dạng trao đổi mô hình |
| 8 | ORT | ONNX Runtime - bộ chạy mô hình ONNX |
| 9 | EP | Execution Provider - phần chạy của ONNX Runtime trên một loại phần cứng (CPU, CUDA) |
| 10 | CUDA, cuDNN | Nền tảng tính toán GPU của NVIDIA và thư viện mạng nơ-ron của nó |
| 11 | FP32, FP16 | Số thực dấu phẩy động 32 bit, 16 bit |
| 12 | IoU | Intersection over Union - tỷ số giao trên hợp |
| 13 | MAE | Mean Absolute Error - sai số tuyệt đối trung bình |
| 14 | P, R, F_β, maxF | Precision, Recall, độ đo F có trọng số β, giá trị F lớn nhất theo ngưỡng |
| 15 | α (alpha) | Độ phủ của chủ thể tại một điểm ảnh, từ 0 (nền) đến 1 (chủ thể) |
| 16 | RGBA | Ảnh màu đỏ, lục, lam kèm kênh alpha |
| 17 | SIMD | Single Instruction Multiple Data - lệnh xử lý nhiều dữ liệu cùng lúc (AVX2, SSE4.1) |
| 18 | RSS | Resident Set Size - bộ nhớ RAM thực tế tiến trình đang chiếm |
| 19 | MP | Megapixel - triệu điểm ảnh |
| 20 | EXIF | Thông tin kèm theo ảnh chụp (hướng xoay, thiết bị…) |
| 21 | API, REST | Giao diện lập trình ứng dụng; kiểu kiến trúc API qua HTTP |
| 22 | CLI | Command Line Interface - chương trình dòng lệnh |
| 23 | WSL | Windows Subsystem for Linux - chạy Linux bên trong Windows |
| 24 | GIL | Global Interpreter Lock - khóa toàn cục của trình thông dịch Python |
| 25 | SMT | Simultaneous Multithreading - siêu phân luồng, hai luồng chạy chung một nhân CPU |
| 26 | ABI | Application Binary Interface - giao diện nhị phân giữa thư viện đã biên dịch và trình thông dịch |

<!-- lists -->

# LỜI MỞ ĐẦU

Tách nền (xóa phông) là một trong những thao tác xử lý ảnh được dùng nhiều nhất hiện nay: ảnh sản phẩm cần nền trắng để đăng sàn thương mại điện tử, ảnh chân dung cần ghép lên nền mới, nhà thiết kế cần cắt chủ thể để làm poster. Các mô hình học sâu gần đây cho mặt nạ chính xác tới từng sợi tóc, nhưng thường được dùng qua các dịch vụ trực tuyến tính phí theo ảnh và buộc người dùng tải ảnh lên máy chủ của bên thứ ba, hoặc qua các công cụ Python chậm và nặng khi xử lý ảnh lớn.

Báo cáo này trình bày đề tài "MatteForge-RS: web tách nền ảnh độ phân giải cao và xử lý ảnh hàng loạt, viết bằng Rust". Chương trình chạy hoàn toàn trên máy của người dùng: một tệp thực thi Rust vừa là máy chủ web (giao diện kéo thả, xem trước và sau, chọn nền) vừa có chế độ dòng lệnh để xử lý cả thư mục ảnh. Lõi xử lý còn được đóng gói thành thư viện Python để các chương trình Python sẵn có gọi thẳng trên mảng NumPy. Mô hình tách nền là BiRefNet_lite đã huấn luyện sẵn, chạy bằng ONNX Runtime trên CPU hoặc GPU; đề tài không huấn luyện mô hình mà tập trung vào tiền xử lý, hậu xử lý (tinh chỉnh viền, khử viền màu nền cũ), tối ưu tốc độ và đánh giá định lượng.

Bên cạnh chương trình, báo cáo so sánh: (1) mặt nạ của chương trình Rust với mô hình PyTorch gốc; (2) các biến thể của mô hình (bản ONNX chính thức, bản tự xuất lại, đầu vào 512, độ chính xác FP16); (3) cùng một chuỗi xử lý viết bằng Rust và bằng Python (Pillow, NumPy, onnxruntime), cùng công cụ rembg; (4) CPU và GPU; (5) khả năng tăng tốc theo số luồng và bộ nhớ khi xử lý hàng trăm ảnh liên tiếp; (6) gọi lõi Rust từ Python, trên cả CPython có GIL và không GIL.

Báo cáo gồm bốn chương: Chương 1 giới thiệu bài toán; Chương 2 trình bày cơ sở lý thuyết; Chương 3 mô tả quá trình xây dựng chương trình; Chương 4 trình bày kết quả thực nghiệm và đánh giá. Mọi số liệu được sinh lại được bằng kịch bản `scripts/experiments.sh` trong mã nguồn.

# CHƯƠNG 1. TỔNG QUAN VỀ BÀI TOÁN TÁCH NỀN ẢNH

## 1.1. Đặt vấn đề

Một bức ảnh chụp sản phẩm hay chân dung luôn gồm hai phần: chủ thể mà người dùng quan tâm và phần nền xung quanh. Tách nền là tìm chính xác chủ thể để giữ lại, rồi xóa hoặc thay phần nền. Làm thủ công bằng công cụ chọn vùng của Photoshop mất từ vài phút tới hàng chục phút mỗi ảnh, nhất là với tóc, lông thú, vật mảnh hoặc trong suốt; một cửa hàng có hàng trăm ảnh sản phẩm không thể làm tay từng ảnh.

Các dịch vụ tách nền trực tuyến giải quyết được tốc độ nhưng có ba hạn chế: tính phí theo ảnh, giới hạn độ phân giải đầu ra và phải gửi ảnh lên máy chủ bên ngoài, điều mà nhiều doanh nghiệp không chấp nhận với ảnh chưa công bố hoặc ảnh của khách hàng. Các công cụ mã nguồn mở viết bằng Python (như rembg) chạy cục bộ được nhưng chậm với ảnh lớn, tốn nhiều bộ nhớ và khó đóng gói thành một chương trình gọn cho người dùng phổ thông.

MatteForge-RS hướng tới một chương trình chạy cục bộ, xử lý được ảnh độ phân giải cao (12 - 45 MP), xử lý cả lô ảnh trong một lượt và trả kết quả dưới dạng tệp zip, với phần lõi viết bằng Rust để tận dụng đa luồng thực sự (không có GIL), lệnh SIMD và việc quản lý bộ nhớ không cần bộ dọn rác.

## 1.2. Bài toán tách nền và phương trình ghép ảnh

Về bản chất, tách nền là bài toán phân đoạn ảnh (segmentation): với mỗi điểm ảnh, xác định nó thuộc chủ thể hay thuộc nền. Đây không phải bài toán phân loại ảnh hay phát hiện đối tượng theo nhãn: mô hình không cần biết chủ thể là "cái túi" hay "con mèo", chỉ cần biết đâu là vật nổi bật cần giữ. Bộ dữ liệu DIS5K [1] gọi đây là phân đoạn nhị phân độ chính xác cao (Dichotomous Image Segmentation - DIS), nhấn mạnh yêu cầu đúng tới chi tiết mảnh như dây, nan, lưới.

Ở vùng viền, một điểm ảnh thường là hỗn hợp của chủ thể và nền (sợi tóc mảnh hơn một điểm ảnh, viền bị nhòe do ống kính). Quan hệ này được mô tả bằng phương trình ghép ảnh của Porter và Duff [8]:

I = α·F + (1 − α)·B

trong đó I là màu quan sát được, F là màu thật của chủ thể, B là màu nền và α ∈ [0, 1] là độ phủ của chủ thể tại điểm đó. Kết quả của mô hình là bản đồ α (mặt nạ mềm). Khi ghép chủ thể lên nền mới B', màu đúng phải là α·F + (1 − α)·B'. Nếu dùng thẳng màu I thay cho F, vùng viền vẫn mang một phần màu nền cũ, tạo quầng sáng hoặc viền màu khi đặt lên nền khác. Bước ước lượng lại F ở vùng viền được gọi là khử viền màu (color decontamination), trình bày ở mục 2.5.

## 1.3. Ứng dụng của tách nền

Bảng 1.1. Các nhóm nghiệp vụ và chức năng tương ứng của chương trình

| Nhóm nghiệp vụ | Tình huống | Chức năng của chương trình |
|---|---|---|
| Thương mại điện tử | Hàng trăm ảnh sản phẩm chụp nền lộn xộn, sàn yêu cầu nền trắng | Xử lý hàng loạt, xuất nền trắng hoặc trong suốt, tải về một tệp zip |
| Studio ảnh | Ảnh chân dung cần ghép nền mới, giữ chính xác sợi tóc | Mặt nạ mềm độ phân giải gốc, khử viền màu nền cũ |
| Ảnh thẻ, hồ sơ | Cần nền xanh hoặc trắng đồng màu | Chọn màu nền khi xuất ảnh |
| Marketing, thiết kế | Cắt chủ thể để ghép vào poster, banner | Xuất PNG trong suốt giữ nguyên độ phân giải |
| In ấn | Làm sticker, in áo cần ảnh đã cắt sạch | Ảnh độ phân giải cao có kênh alpha |
| Chuẩn bị dữ liệu AI | Cần mặt nạ chủ thể cho nhiều ảnh | Xuất mặt nạ đen trắng hàng loạt |
| Doanh nghiệp quan tâm riêng tư | Ảnh chưa công bố, ảnh khách hàng | Xử lý trên máy nội bộ, không lưu ảnh, chỉ nghe ở 127.0.0.1 |

## 1.4. Các hướng tiếp cận

Các phương pháp tách nền có thể chia thành bốn nhóm (Bảng 1.2). Phông xanh (chroma key) và các thuật toán tương tác như GrabCut [11] cần điều kiện chụp đặc biệt hoặc người dùng khoanh vùng. Các mạng phát hiện vật nổi bật như U²-Net [3] (mô hình mặc định của rembg) tự động hoàn toàn nhưng làm việc ở độ phân giải thấp (320×320), nên mặt nạ mất chi tiết khi phóng lên ảnh lớn. Nhóm mô hình DIS mới (IS-Net [1], BiRefNet [2]) được thiết kế cho đầu vào 1024×1024 và chi tiết mảnh. Các mô hình matting (MODNet [12]) cho kênh alpha mềm rất tốt nhưng thường chuyên cho chân dung người.

Bảng 1.2. So sánh các hướng tiếp cận tách nền

| Hướng tiếp cận | Tự động | Chi tiết viền | Phạm vi chủ thể | Nhận xét |
|---|---|---|---|---|
| Phông xanh (chroma key) | Có | Tốt | Mọi loại | Phải chụp trên phông đồng màu |
| GrabCut, chọn vùng tương tác | Không | Trung bình | Mọi loại | Người dùng phải khoanh vùng từng ảnh |
| Vật nổi bật độ phân giải thấp (U²-Net) | Có | Kém trên ảnh lớn | Mọi loại | Nhanh, mặt nạ 320×320 bị nhòe khi phóng to |
| Matting chân dung (MODNet) | Có | Rất tốt | Chủ yếu người | Không hợp với ảnh sản phẩm |
| Phân đoạn DIS độ phân giải cao (BiRefNet) | Có | Tốt, tới chi tiết mảnh | Mọi loại | Lựa chọn của đề tài; nặng hơn, cần tối ưu |

## 1.5. Phát biểu bài toán, mục tiêu và phạm vi

Đầu vào của chương trình là một hoặc nhiều ảnh JPEG, PNG hoặc WebP, độ phân giải tùy ý (tối đa 64 MP). Đầu ra là ảnh PNG đã tách nền (nền trong suốt hoặc màu tùy chọn), giữ nguyên độ phân giải gốc, hoặc mặt nạ đen trắng; với nhiều ảnh, kết quả được gói vào một tệp zip. Các thách thức chính:

- Ảnh lớn: một ảnh 16 MP có 48 triệu giá trị màu; mọi bước xử lý điểm ảnh phải nhanh và không làm bùng nổ bộ nhớ.
- Mô hình nặng: BiRefNet_lite có khoảng 44 triệu tham số và chạy trên ảnh 1024×1024; trên CPU một lần suy luận mất nhiều giây.
- Viền chủ thể: mặt nạ được dự đoán ở 1024×1024 rồi phóng lên kích thước gốc; vùng viền còn lẫn màu nền cũ.
- Tài nguyên hạn chế: chương trình phải chạy được trên một máy tính xách tay (8 nhân, GPU 6 GB) mà không hết RAM khi xử lý hàng trăm ảnh.
- An toàn: tệp tải lên có thể hỏng, giả mạo đuôi hoặc cố tình quá lớn; máy chủ không được sập.

Mục tiêu của đề tài, theo khung xây dựng đề tài, là: (1) xây dựng chuỗi xử lý giải mã, xoay theo EXIF, thu nhỏ bằng fast_image_resize, suy luận BiRefNet_lite bằng ort (tự dùng GPU nếu có), phóng mặt nạ, tinh chỉnh viền, khử viền màu và ghép kênh alpha; (2) xử lý hàng loạt đa luồng bằng rayon, có cả giao diện web và dòng lệnh; (3) đo và so sánh tốc độ với bản Python, chất lượng mặt nạ với bản PyTorch gốc. Bảng 1.3 là các chỉ tiêu nghiệm thu đặt ra từ đầu.

Bảng 1.3. Chỉ tiêu nghiệm thu (KPI) và cách đo

| Chỉ tiêu | Mục tiêu | Cách đo |
|---|---|---|
| Chất lượng mặt nạ | IoU và MAE sát bản PyTorch gốc | Cùng ảnh DIS5K qua PyTorch và qua Rust |
| Tốc độ thu phóng và ghép alpha | Nhanh hơn rõ rệt so với PIL trên ảnh 16 MP | criterion (Rust), đo lặp (Python), cùng ảnh |
| Thời gian cả pipeline | Ghi số thực đo trên CPU và GPU | 20 ảnh, lấy trung vị |
| Xử lý hàng loạt | Tăng tốc gần tuyến tính tới một ngưỡng | 1, 2, 4, 8 luồng |
| RAM đỉnh | Không tăng vô hạn | RSS khi chạy 200 ảnh liên tiếp |
| An toàn, độ bền | Không sập khi gặp tệp hỏng; audit sạch | Bộ test tệp lỗi, cargo-audit, cargo-deny |

Ngoài phạm vi: huấn luyện mô hình, giải mã ảnh RAW, tài khoản người dùng và lưu lịch sử. Thư viện Python bằng PyO3, được khung đề tài xếp vào phần mở rộng, đã được làm thêm (mục 3.8 và 4.10) để đáp ứng thêm yêu cầu "tăng tốc nút thắt của hệ sinh thái Python" trong mô tả gốc của đề tài.

# CHƯƠNG 2. CƠ SỞ LÝ THUYẾT

## 2.1. Các thước đo đánh giá mặt nạ

Cho mặt nạ dự đoán P và mặt nạ chuẩn G (nhãn do người gán), cùng kích thước N điểm ảnh, giá trị chuẩn hóa về [0, 1]. Đề tài dùng bốn thước đo phổ biến của các bài báo về DIS và phát hiện vật nổi bật [1, 2, 10].

Tỷ số giao trên hợp (IoU) đo mức trùng khớp sau khi nhị phân hóa hai mặt nạ ở ngưỡng 0,5:

IoU = |P ∩ G| / |P ∪ G|

Sai số tuyệt đối trung bình (MAE) đo trực tiếp trên mặt nạ mềm, nên phản ánh cả độ mềm của viền:

MAE = (1 / N) · Σᵢ |Pᵢ − Gᵢ|

Với một ngưỡng t, các điểm có Pᵢ ≥ t được coi là chủ thể; khi đó Precision là tỷ lệ điểm dự đoán là chủ thể mà đúng, Recall là tỷ lệ điểm chủ thể được tìm thấy. Độ đo F_β kết hợp hai đại lượng, với β² = 0,3 để coi trọng Precision hơn như các bài báo gốc [10]:

F_β = (1 + β²) · Precision · Recall / (β² · Precision + Recall)

maxF là giá trị F_β lớn nhất khi quét ngưỡng t từ 0 đến 255, sau khi lấy trung bình đường cong F_β của mọi ảnh. Chương trình tính cả đường cong trong một lần duyệt bằng hai biểu đồ tần suất 256 ô (giá trị dự đoán tại các điểm chủ thể và tại các điểm nền của nhãn), cộng dồn từ ngưỡng cao xuống thấp. IoU, F_β và maxF càng gần 1 càng tốt; MAE càng gần 0 càng tốt.

## 2.2. Mô hình BiRefNet

BiRefNet (Bilateral Reference Network) do Zheng và cộng sự công bố năm 2024 [2] là mô hình cho bài toán phân đoạn nhị phân độ phân giải cao, đạt kết quả hàng đầu trên DIS5K. Mô hình gồm hai khối chính:

- Khối định vị (Localization Module): mạng xương sống Swin Transformer [4] trích đặc trưng nhiều tầng từ ảnh 1024×1024; đặc trưng ngữ nghĩa ở tầng sâu cho biết chủ thể nằm ở đâu.
- Khối tái tạo (Reconstruction Module): bộ giải mã đi ngược từ tầng sâu lên tầng nông để khôi phục chi tiết. Điểm mới là tham chiếu hai chiều (bilateral reference): tham chiếu vào trong (inward reference) đưa các mảnh ảnh gốc độ phân giải cao vào từng tầng giải mã để không mất chi tiết mảnh; tham chiếu ra ngoài (outward reference) dùng bản đồ gradient của ảnh làm tín hiệu giám sát phụ, hướng sự chú ý của mạng vào vùng có nhiều chi tiết.

Mỗi khối giải mã dùng một khối ASPP [9] với tích chập biến dạng (deformable convolution [5, 6]) để gộp ngữ cảnh ở nhiều phạm vi. BiRefNet_lite là bản nhẹ dùng mạng xương sống Swin-T (tiny) thay cho Swin-L, khoảng 44 triệu tham số, tệp ONNX FP32 khoảng 180 MB. Trọng số được phát hành theo giấy phép MIT [19], cho phép dùng trong đề tài và ghi nguồn.

## 2.3. Tích chập biến dạng và cách biểu diễn trong ONNX

Tích chập thường lấy mẫu trên một lưới cố định quanh mỗi điểm p (ví dụ 3×3). Tích chập biến dạng (phiên bản 2 [6]) cho mạng tự học thêm độ lệch Δpₖ và hệ số điều biến mₖ cho từng vị trí lấy mẫu:

y(p) = Σₖ wₖ · x(p + pₖ + Δpₖ) · mₖ

Vì p + pₖ + Δpₖ là tọa độ thực, giá trị x tại đó được lấy bằng nội suy song tuyến tính từ bốn điểm lân cận. ONNX (opset 17) không có toán tử tích chập biến dạng. Bản ONNX chính thức của BiRefNet_lite biểu diễn nó bằng một chuỗi dài các phép Gather, Mul, Sum trên các tensor trung gian rất lớn; khi chạy, ONNX Runtime phải cấp phát nhiều khối bộ nhớ cỡ gần 1 GB.

Đề tài viết lại phép toán này trước khi xuất ONNX: toàn bộ các điểm lấy mẫu của mọi vị trí được gom thành một lưới tọa độ và lấy mẫu một lần bằng toán tử GridSample (nội suy song tuyến tính, đúng như Spatial Transformer [20]), nhân với mₖ, rồi đưa về một phép nhân ma trận với trọng số wₖ. Kết quả là đồ thị ngắn hơn, dùng toán tử GridSample đã được tối ưu sẵn trong ONNX Runtime trên cả CPU và GPU (mục 3.2).

## 2.4. Thu phóng ảnh bằng bộ lọc tích chập

Thu nhỏ ảnh 16 MP về 1024×1024 không thể chỉ lấy điểm gần nhất (gây răng cưa) mà phải tính mỗi điểm đích là trung bình có trọng số của các điểm nguồn trong một cửa sổ. Thư viện fast_image_resize dùng phép lấy mẫu lại bằng bộ lọc tích chập tách được: lọc theo hàng rồi theo cột, kích thước cửa sổ tự giãn theo tỷ lệ thu nhỏ, với bộ lọc song tuyến tính (tam giác). Các vòng lặp được viết riêng cho từng tập lệnh SIMD (SSE4.1, AVX2 trên x86, NEON trên ARM) và chọn khi chạy, nên một lệnh xử lý cùng lúc 16 - 32 giá trị. Mặt nạ 1024×1024 cũng được phóng về kích thước gốc bằng cùng bộ lọc.

## 2.5. Ghép kênh alpha và khử viền màu

Sau khi phóng, mặt nạ được tinh chỉnh bằng một bảng tra 256 phần tử: giá trị α ≤ 8 thành 0, α ≥ 247 thành 255, khoảng giữa được kéo giãn tuyến tính. Bước này xóa lớp "sương" mờ mà mô hình để lại trên nền và trong lòng chủ thể nhưng giữ nguyên độ chuyển mềm của tóc.

Khử viền màu cần ước lượng màu chủ thể F ở vùng viền từ phương trình ghép ảnh (mục 1.2). Đề tài dùng phương pháp blur fusion của Forte và Pitié [7]: màu chủ thể và màu nền ở gần mỗi điểm được ước lượng bằng trung bình cục bộ có trọng số α và (1 − α):

F̂ = blur(F·α) / blur(α),     B̂ = blur(B·(1 − α)) / blur(1 − α)

rồi hiệu chỉnh F để phương trình ghép ảnh được thỏa mãn tại điểm đó:

F ← F̂ + α · (I − α·F̂ − (1 − α)·B̂)

Phép lặp được chạy hai lần: lần đầu với bán kính lớn (cạnh ảnh / 40) để "kéo" màu từ sâu trong chủ thể ra viền, lần sau với bán kính nhỏ (cạnh ảnh / 600) để giữ chi tiết. Bộ lọc blur là bộ lọc trung bình hộp tách được; mỗi chiều được tính bằng tổng trượt (cộng điểm vào cửa sổ, trừ điểm ra khỏi cửa sổ), nên chi phí mỗi điểm không phụ thuộc bán kính. Chương trình cũng tận dụng blur(1 − α) = 1 − blur(α) để chỉ lọc α một lần cho mỗi bán kính.

## 2.6. Rust và hệ sinh thái dùng trong đề tài

Rust là ngôn ngữ biên dịch không dùng bộ dọn rác; quy tắc sở hữu và mượn (ownership, borrowing) được trình biên dịch kiểm tra, nên chương trình không có lỗi truy cập bộ nhớ sai hay tranh chấp dữ liệu giữa các luồng mà vẫn chạy nhanh như C++ [22]. Với bài toán này, điều đó cho phép: xử lý song song thực sự trên mọi nhân CPU (rayon chia vòng lặp theo dữ liệu, không có GIL như Python); vòng lặp trên điểm ảnh được trình biên dịch tự vector hóa; bộ nhớ được giải phóng ngay khi biến ra khỏi phạm vi, nên RAM không tăng dần khi xử lý hàng trăm ảnh. Mô hình chạy qua ONNX Runtime [13] bằng crate ort [14]; ONNX Runtime chọn phần chạy (Execution Provider) cho CPU hoặc GPU (CUDA).

# CHƯƠNG 3. XÂY DỰNG CHƯƠNG TRÌNH

## 3.1. Kiến trúc chương trình và công nghệ sử dụng

Chương trình là một workspace Cargo gồm bốn crate (Hình 3.1). Crate `core` chứa toàn bộ xử lý ảnh và suy luận, tách khỏi phần web để kiểm thử và đo riêng. Crate `server` là máy chủ web axum: nhận tệp, gọi `core`, trả PNG hoặc zip và phục vụ giao diện đã được nhúng vào tệp thực thi. Crate `cli` là chương trình dòng lệnh cho cùng chức năng, cộng các lệnh đánh giá và đo hiệu năng. Crate `py` là thư viện Python (PyO3) cho phép gọi thẳng `core` trên mảng NumPy từ mã Python (mục 3.8). Ngoài thư viện này, Python chỉ dùng ở các công cụ phụ trợ: xuất mô hình ONNX, tạo mặt nạ tham chiếu bằng PyTorch, bản Python để so sánh và vẽ biểu đồ.

![Hình 3.1. Kiến trúc tổng thể của MatteForge-RS](figures/architecture.png)

Bảng 3.1. Các công nghệ chính và vai trò trong chương trình

| Thành phần | Công nghệ | Vai trò |
|---|---|---|
| Lõi xử lý ảnh | Rust 1.100, image 0.25, fast_image_resize 6.2, ndarray 0.17, rayon 1.12 | Giải mã, xoay EXIF, thu phóng SIMD, tensor, hậu xử lý song song |
| Suy luận | ort 2.0 (ONNX Runtime 1.31 trên CPU; 1.18.1 CUDA 11.8 trên GPU) | Chạy BiRefNet_lite, tự chọn GPU hoặc CPU |
| Máy chủ web | axum 0.8, tokio 1.54, tower-http, rust-embed | API REST, giới hạn tải lên, nhúng giao diện vào tệp thực thi |
| Dòng lệnh | clap 4.6, zip 9 | Xử lý thư mục, đánh giá mặt nạ, đo tăng tốc |
| Thư viện Python | PyO3 0.30, rust-numpy 0.30, maturin 1.17 | Gọi lõi Rust trên mảng NumPy, nhả GIL, chạy được trên Python không GIL |
| Giao diện | React 19, Vite, TailwindCSS 4, TypeScript | Kéo thả, so sánh trước/sau, chọn nền và mô hình |
| Công cụ Python | PyTorch 2.16, transformers, onnxruntime, Pillow, NumPy | Xuất ONNX, mặt nạ tham chiếu, bản so sánh, biểu đồ |
| Kiểm thử, an toàn | cargo test, criterion, vitest, pytest, cargo-audit, cargo-deny, GitHub Actions | Test đơn vị và tích hợp, đo hiệu năng, kiểm tra chuỗi cung ứng |

Toàn bộ chương trình được xây dựng và chạy trong WSL 2 (Ubuntu) trên Windows 11. Lý do là tính năng Smart App Control của Windows trên máy thực nghiệm chặn mọi tệp thực thi tự biên dịch chưa có chữ ký số; giao diện vẫn mở bằng trình duyệt trên Windows qua địa chỉ http://localhost:8080 vì WSL chuyển tiếp cổng.

## 3.2. Chuẩn bị mô hình

Mô hình BiRefNet_lite được tải từ kho Hugging Face ZhengPeng7/BiRefNet_lite (giấy phép MIT). Có hai cách có tệp ONNX: tải bản ONNX chính thức do tác giả phát hành, hoặc tự xuất từ PyTorch. Đề tài thử cả hai và chọn tự xuất, vì bản chính thức chạy chậm, tốn nhiều bộ nhớ và không chạy được trên GPU 6 GB (mục 4.4).

Công cụ `tools/birefnet_torch.py` nạp mô hình PyTorch, thay hàm `deform_conv2d` của torchvision bằng cài đặt dùng `grid_sample` và phép nhân ma trận (mục 2.3), kiểm tra cài đặt mới trùng với torchvision trên các kích thước nhân 1×1, 3×3, 7×7 và bước 2, rồi xuất ONNX opset 17 với đầu vào cố định 1×3×1024×1024. Sau khi xuất, công cụ chạy cùng một ảnh qua ONNX Runtime và PyTorch: chênh lệch xác suất lớn nhất chỉ 1,3·10⁻⁸, tức hai mô hình là một về mặt số học. Từ mô hình này đề tài tạo thêm hai biến thể: bản đầu vào 512×512 (xuất lại với kích thước khác) và bản FP16 (`tools/convert_fp16.py`, chuyển trọng số và phép tính sang số thực 16 bit, giữ đầu vào, đầu ra và các phép lấy mẫu tọa độ ở FP32).

## 3.3. Chuỗi xử lý một ảnh

Thuật toán 3.1 tóm tắt chuỗi xử lý trong hàm `process_with` của crate `core`; các mục con giải thích từng bước.

```
Thuật toán 3.1. Tách nền một ảnh (crates/core/src/pipeline.rs)
Đầu vào: dữ liệu tệp ảnh; tùy chọn nền (trong suốt hoặc màu), kiểu đầu ra (ảnh hoặc mặt nạ)
1. I ← giải mã (nhận dạng định dạng theo nội dung tệp), kiểm tra số điểm ảnh ≤ 64 MP,
       xoay theo EXIF, ảnh có alpha được trải lên nền trắng
2. X ← thu nhỏ I về 1024×1024 (fast_image_resize, SIMD), chuẩn hóa theo trung bình và
       độ lệch chuẩn ImageNet, sắp thành tensor 1×3×1024×1024
3. M ← BiRefNet_lite(X)            // ONNX Runtime, GPU nếu có, ngược lại CPU
       nếu M là logit: M ← sigmoid(M); M ← làm tròn về 0..255
4. α ← phóng M về kích thước của I; tinh chỉnh α bằng bảng tra (8 → 0, 247 → 255)
5. nếu đầu ra là mặt nạ: kết quả ← α
   ngược lại: F ← khử viền màu(I, α) với bán kính cạnh/40 rồi cạnh/600
             kết quả ← RGBA(F, α) hoặc F·α + màu_nền·(1 − α)
6. mã hóa PNG (nén nhanh), trả về kèm thời gian từng bước
```

### 3.3.1. Giải mã và kiểm tra đầu vào

Định dạng được nhận dạng từ nội dung tệp chứ không theo đuôi tên tệp, nên tệp PNG bị đổi tên thành .jpg vẫn đọc được, còn tệp giả mạo bị từ chối với mã lỗi 422. Trước khi giải mã toàn bộ, chương trình đọc kích thước trong phần đầu tệp và từ chối ảnh vượt 64 MP (mã 413), đồng thời giới hạn bộ nhớ cấp phát của bộ giải mã ở 1 GB, nên một tệp nhỏ khai báo kích thước khổng lồ không thể làm cạn RAM. Hướng xoay EXIF được áp dụng ngay sau giải mã để ảnh chụp dọc bằng điện thoại không bị nằm ngang.

### 3.3.2. Tiền xử lý

Ảnh được thu nhỏ trực tiếp về 1024×1024 (kéo giãn, không giữ tỷ lệ), đúng như cách BiRefNet được huấn luyện. Bước chuẩn hóa được gộp thành một phép nhân và một phép cộng cho mỗi giá trị, với hệ số tính sẵn cho từng kênh màu, và ghi thẳng vào ba mặt phẳng của tensor NCHW.

### 3.3.3. Suy luận trên CPU và GPU

Mô hình được nạp một lần khi khởi động và dùng chung cho mọi yêu cầu. Khi được yêu cầu dùng GPU, chương trình thử tạo phiên chạy với CUDA; nếu thất bại (không có GPU, thiếu thư viện, driver không hỗ trợ) thì tự chuyển sang CPU và ghi cảnh báo. Trên CPU, chương trình tắt vùng nhớ đệm (arena) và mẫu cấp phát của ONNX Runtime: tốc độ gần như không đổi nhưng RAM đỉnh giảm khoảng 1 GB.

Máy thực nghiệm có GPU RTX 3060 Laptop với driver 517.48, chỉ hỗ trợ tới CUDA 11.7, trong khi bản ONNX Runtime 1.31 đi kèm ort được biên dịch cho CUDA 13 (cần driver ≥ 580). Thay vì yêu cầu cập nhật driver, đề tài bật chế độ `load-dynamic` của ort: tệp thực thi không liên kết sẵn ONNX Runtime mà nạp thư viện lúc chạy từ biến môi trường `ORT_DYLIB_PATH`. Chế độ này chấp nhận mọi ONNX Runtime từ 1.17 trở lên, nên chương trình dùng bản chính thức 1.18.1 biên dịch cho CUDA 11.8 kèm cuDNN 8.9; nhờ cơ chế tương thích trong cùng dòng CUDA 11.x, bản này chạy được trên driver 517. Bộ nhớ GPU được cấp phát theo đúng kích thước yêu cầu (`arena_extend_strategy = kSameAsRequested`) để vừa với 6 GB. Bản FP32 vẫn chiếm gần hết 6 GB bộ nhớ GPU ở đầu vào 1024×1024, nên khi chạy trên GPU chương trình mặc định dùng bản FP16 (mục 3.2): chất lượng gần như không đổi, bộ nhớ và thời gian suy luận giảm nhiều lần (mục 4.4). Các luồng của ONNX Runtime được tắt chế độ chờ bận (spinning) để không chiếm CPU khi máy chủ đang rảnh.

### 3.3.4. Hậu xử lý

Mặt nạ được phóng về kích thước gốc và tinh chỉnh bằng bảng tra (mục 2.5). Bước khử viền màu xử lý từng kênh màu một để chỉ giữ vài mặt phẳng số thực trong bộ nhớ; lọc theo hàng chạy song song trên các hàng, lọc theo cột chạy song song trên các dải cột rộng 256 điểm, mỗi dải giữ một mảng tổng trượt và đọc bộ nhớ theo hàng để tận dụng bộ nhớ đệm. Phép ghép RGBA và ghép lên nền màu chạy song song theo hàng; phép chia cho 255 được thay bằng phép dịch bit tương đương để trình biên dịch tự vector hóa.

### 3.3.5. Mã hóa kết quả

Kết quả được mã hóa PNG với mức nén nhanh: tệp lớn hơn khoảng 10 - 20% so với mức nén mặc định nhưng nhanh hơn nhiều lần, phù hợp với việc tải về trên máy cục bộ. Thời gian của từng bước được trả về trong tiêu đề HTTP `x-matteforge-timings` để giao diện và các kịch bản đo đọc được.

## 3.4. Xử lý hàng loạt và giới hạn bộ nhớ

Hàm `process_batch` xử lý nhiều ảnh song song nhưng giới hạn số ảnh đang xử lý cùng lúc (mặc định một nửa số luồng CPU, tối đa 4). Mỗi ảnh lớn đang xử lý chiếm vài trăm MB (ảnh gốc, mặt nạ, các mặt phẳng số thực của bước khử viền), nên số ảnh đồng thời quyết định RAM đỉnh; dòng lệnh đọc tệp theo từng nhóm nhỏ thay vì nạp cả thư mục vào bộ nhớ. Giới hạn này được giữ bằng đúng chừng ấy luồng thường lần lượt lấy ảnh trong hàng đợi, còn các bước bên trong mỗi ảnh (thu phóng, khử viền, ghép) vẫn dùng bể luồng rayon chung với mọi nhân CPU. Phiên bản đầu dùng một bể rayon nhỏ cho cả lô, khiến các bước song song bên trong mỗi ảnh cũng chỉ chạy trên một hai luồng; mục 4.6 trình bày ảnh hưởng của lỗi này. Ở máy chủ, một semaphore với số giấy phép bằng số ảnh đồng thời được dùng chung cho mọi yêu cầu: yêu cầu đơn lấy một giấy phép, yêu cầu hàng loạt lấy tất cả, nên hai người dùng cùng gửi lô ảnh không làm RAM tăng gấp đôi. Ảnh lỗi trong lô không làm hỏng cả lô: các ảnh còn lại vẫn được trả về trong tệp zip, lỗi được ghi vào tệp `loi.txt`.

## 3.5. Máy chủ web và API

Máy chủ chỉ nghe ở địa chỉ 127.0.0.1 theo mặc định, nên ảnh không rời khỏi máy; ảnh được xử lý hoàn toàn trong bộ nhớ và không ghi xuống đĩa. Bảng 3.2 liệt kê các API.

Bảng 3.2. Các API của máy chủ

| Phương thức | Đường dẫn | Dữ liệu gửi (multipart) | Kết quả |
|---|---|---|---|
| GET | / | | Trang giao diện (nhúng trong tệp thực thi) |
| GET | /api/health | | Trạng thái: mô hình, thiết bị (CPU/GPU), danh sách mô hình |
| POST | /api/remove | `image`, `bg` (transparent hoặc #rrggbb), `model` | PNG đã tách nền |
| POST | /api/mask | `image`, `model` | PNG mặt nạ đen trắng |
| POST | /api/batch | nhiều `images`, `bg`, `output` (cutout hoặc mask), `model` | Tệp zip kèm `loi.txt` nếu có ảnh lỗi |

Mỗi lỗi được trả về với mã HTTP phù hợp và thông báo tiếng Việt dạng JSON: thiếu tệp hoặc màu nền sai (400), tệp quá lớn (413), tệp hỏng hoặc không phải ảnh (422), mô hình chưa nạp được (503). Tên tệp tải về giữ nguyên dấu tiếng Việt nhờ tiêu đề `Content-Disposition` theo RFC 6266.

Người dùng có thể chọn mô hình "Chất lượng cao" (đầu vào 1024) hoặc "Nhanh" (đầu vào 512). Vì GPU 6 GB và RAM 8 GB không đủ giữ cả hai mô hình cùng lúc, máy chủ chỉ giữ một mô hình trong bộ nhớ; khi người dùng đổi mô hình, mô hình cũ được giải phóng trước rồi mới nạp mô hình mới (mất vài giây).

## 3.6. Giao diện chương trình

Giao diện web gồm hai trang (Hình 3.2, Hình 3.3). Trang "Một ảnh" cho phép kéo thả ảnh, xem kết quả bằng thanh trượt so sánh trước và sau trên nền ô bàn cờ, chọn nền trong suốt, trắng, đen hoặc màu bất kỳ (màu nền chỉ là bản xem trước, áp dụng khi tải về nên đổi màu không phải tách nền lại), tải ảnh kết quả hoặc mặt nạ. Trang "Hàng loạt" nhận nhiều ảnh, cho chọn nền, kiểu đầu ra và mô hình, hiển thị tiến độ tải lên và thời gian ước tính, rồi tải về một tệp zip. Góc trên hiển thị trạng thái máy chủ: mô hình đã nạp và thiết bị đang dùng (CPU hoặc GPU CUDA).

![Hình 3.2. Trang tách nền một ảnh với thanh trượt so sánh trước và sau](../report/figures/ui_single.png)

![Hình 3.3. Trang xử lý hàng loạt](../report/figures/ui_batch.png)

## 3.7. Chương trình dòng lệnh

Lệnh `matteforge run <thư mục vào> <thư mục ra>` xử lý cả thư mục ảnh (tùy chọn `--bg`, `--mask`, `--jobs`, `--gpu`, `--model`, `--csv` để ghi thời gian từng ảnh). Lệnh `matteforge eval <thư mục dự đoán> <thư mục nhãn>` tính IoU, MAE, F_β và maxF, ghi kết quả từng ảnh ra tệp CSV. Lệnh `matteforge scaling` đo thông lượng của các bước Rust với số luồng khác nhau, trong đó mô hình được thay bằng một phép phân ngưỡng rẻ để chỉ đo phần mã Rust. Lệnh `matteforge info` in trạng thái mô hình và thiết bị.

## 3.8. Thư viện Python

Mô tả gốc của đề tài nhấn mạnh việc dùng Rust để tăng tốc phần nút thắt của các hệ thống Python sẵn có mà không phải viết lại cả hệ thống. Crate `py` đóng gói lõi xử lý thành mô-đun Python `matteforge` bằng PyO3 [23] và rust-numpy [24], build thành tệp wheel bằng maturin [25]. Một chương trình Python chỉ cần `pip install` tệp wheel rồi gọi `matteforge.Engine(...).remove(anh)` với ảnh là mảng NumPy; Bảng 3.3 liệt kê các hàm.

Bảng 3.3. Các hàm của thư viện Python

| Hàm | Đầu vào | Đầu ra |
|---|---|---|
| `Engine(model, gpu=False, input_size=1024, decontaminate=True, threads=0)` | Đường dẫn mô hình ONNX | Đối tượng giữ mô hình đã nạp, dùng chung được cho nhiều luồng |
| `Engine.remove(image, background="transparent")` | Ảnh (H, W, 3) uint8 | Ảnh RGBA (H, W, 4), hoặc RGB (H, W, 3) trên màu nền |
| `Engine.alpha(image)` | Ảnh (H, W, 3) | Mặt nạ (H, W) đúng độ phân giải gốc |
| `resize`, `upscale_alpha`, `decontaminate`, `compose`, `postprocess` | Ảnh, mặt nạ | Từng bước của chuỗi xử lý, dùng được mà không cần mô hình |
| `set_parallel(enabled)` | Có / không | Bật tắt việc chia một lời gọi ra mọi nhân CPU |

Ba điểm thiết kế quyết định hiệu năng khi gọi từ Python:

- Không sao chép dữ liệu ảnh qua ranh giới hai ngôn ngữ. Các hàm của `core` được viết lại thành dạng tổng quát theo vùng nhớ điểm ảnh (`Pixels`): nhận được cả ảnh do Rust sở hữu lẫn một vùng nhớ mượn (`&[u8]`). Mảng NumPy liền mạch theo hàng (C-contiguous) được Rust đọc tại chỗ; mảng có bố cục khác (cắt lát, thứ tự Fortran, có kênh alpha) được sắp lại một lần. Ngược lại, vùng nhớ Rust cấp cho kết quả được giao luôn cho mảng NumPy trả về, không chép. Test kiểm tra điều này bằng cách so địa chỉ vùng nhớ Rust đọc với địa chỉ dữ liệu của mảng.
- Nhả GIL trong lúc tính. Mọi hàm gọi `Python::detach` trước khi xử lý, nên trong lúc Rust làm việc các luồng Python khác vẫn chạy; nhiều luồng `ThreadPoolExecutor` xử lý nhiều ảnh cùng lúc thực sự song song. Khi người dùng đã tự chia ảnh cho nhiều luồng, `set_parallel(False)` cho mỗi lời gọi chạy trên một lõi riêng (mỗi luồng Python có bể rayon một luồng của riêng nó) thay vì mọi lời gọi cùng tranh nhau bể luồng chung.
- Chạy được trên Python không GIL. CPython 3.14 trở đi có bản "free-threaded" bỏ hẳn GIL (PEP 703 [26]); một mô-đun mở rộng không khai báo an toàn sẽ làm trình thông dịch bật lại GIL khi được nạp, kèm cảnh báo. Mô-đun `matteforge` khai báo `gil_used = false`: trình biên dịch Rust đã bảo đảm các kiểu dùng chung giữa luồng là `Send` và `Sync`, nên việc khai báo này không cần thêm khóa nào. Thư viện được build theo ABI ổn định: một wheel `abi3` cho mọi CPython có GIL từ 3.10, và một wheel `abi3t` (PEP 803 [27]) cho CPython từ 3.15, kể cả bản không GIL.

## 3.9. Kiểm thử và an toàn

Bảng 3.4. Các nhóm kiểm thử

| Nhóm | Nội dung | Số test |
|---|---|---|
| Đơn vị, lõi xử lý | Kích thước và khoảng giá trị của tensor; bảng tra alpha; ghép RGBA và ghép nền màu trên ảnh nhỏ tự tạo (so với công thức từng điểm); bộ lọc hộp so với cách tính trực tiếp; khử viền màu xóa được ánh màu nền; sigmoid; IoU, MAE, F_β; xử lý hàng loạt giữ đúng thứ tự; ảnh mượn từ vùng nhớ ngoài và ảnh do Rust sở hữu cho kết quả giống hệt | 33 |
| Trường hợp biên | Ảnh xoay theo EXIF (tự tạo tệp JPEG có thẻ Orientation), ảnh xám, ảnh có kênh alpha, ảnh 1×1, 1×2000, 3000×2, ảnh quá lớn, tệp hỏng và tệp bị cắt cụt, tệp PNG đổi đuôi | (trong số trên) |
| API | Thiếu tệp, màu nền sai, tệp hỏng, tệp quá giới hạn, mô hình chưa nạp, đường dẫn API không tồn tại, tên tệp tiếng Việt, đổi mô hình | 9 |
| Chất lượng (cần mô hình) | Mặt nạ Rust so với PyTorch: IoU ≥ 0,99 và MAE ≤ 0,005; ảnh không có chủ thể rõ (ảnh phẳng, ảnh nhiễu) không gây lỗi; nạp lại mô hình nhiều lần trong một tiến trình; mặt nạ của ảnh truyền dạng mảng trùng mặt nạ của cùng ảnh truyền dạng tệp | 4 |
| Giao diện | Chuyển màu, tên tệp tải về, tham số nền, ước lượng thời gian | 8 |
| Thư viện Python (pytest, chạy trên 3.14 và 3.15t) | Mảng liền mạch được đọc tại chỗ (so địa chỉ vùng nhớ), mảng cắt lát, thứ tự Fortran, RGBA cho cùng kết quả; mảng kết quả dùng vùng nhớ Rust; ghép alpha khớp công thức NumPy; đầu vào sai ra `ValueError` hoặc `TypeError`; gọi từ 8 luồng cho kết quả giống gọi tuần tự; GIL vẫn tắt sau khi nạp mô-đun trên 3.15t; `Engine` dùng chung giữa các luồng | 19 |

Các test cần mô hình tự bỏ qua khi máy không có tệp mô hình (180 MB, không đưa vào kho mã) hoặc không có ảnh DIS5K (giấy phép không cho phân phối lại), nên vẫn chạy được trên máy chủ CI. Mỗi lần đẩy mã lên GitHub, GitHub Actions chạy `cargo fmt`, `cargo clippy` (coi cảnh báo là lỗi), toàn bộ test, `cargo audit` (tra cơ sở dữ liệu lỗ hổng RustSec), `cargo deny` (giấy phép của mọi thư viện phụ thuộc, nguồn tải, phiên bản bị rút), build giao diện, và build thư viện Python bằng maturin rồi chạy pytest trên CPython 3.14 và 3.15t.

# CHƯƠNG 4. THỰC NGHIỆM VÀ ĐÁNH GIÁ

Chương này trả lời các câu hỏi đặt ra ở Bảng 1.3: mặt nạ của chương trình có sát bản PyTorch gốc không, chất lượng trên bộ dữ liệu chuẩn ra sao, nên dùng biến thể mô hình nào, Rust nhanh hơn Python bao nhiêu ở từng bước và cả chuỗi xử lý, GPU giúp được gì, chương trình tăng tốc thế nào theo số luồng và có giữ được RAM ổn định khi xử lý hàng trăm ảnh hay không. Mỗi so sánh dùng cùng một tập ảnh cho mọi cách chạy; mọi số liệu do kịch bản `scripts/experiments.sh` sinh ra và được lưu ở thư mục `docs/results` của mã nguồn.

## 4.1. Môi trường và dữ liệu thực nghiệm

Bảng 4.1. Môi trường thực nghiệm

| Thành phần | Cấu hình |
|---|---|
| CPU | AMD Ryzen 7 5800H, 8 nhân 16 luồng |
| GPU | NVIDIA GeForce RTX 3060 Laptop, 6 GB, driver 517.48 (tối đa CUDA 11.7) |
| RAM | 16 GB trên máy (15,4 GB dùng được); WSL 2 được cấp 7,4 GB |
| Hệ điều hành | Windows 11; chương trình chạy trong Ubuntu 26.04 (WSL 2, nhân Linux 6.18) |
| Rust | rustc 1.100.1, bản build release (opt-level 3, thin LTO, codegen-units = 1) |
| ONNX Runtime | 1.31 (CPU, liên kết sẵn trong ort 2.0.0-rc.15); 1.18.1 bản CUDA 11.8 + cuDNN 8.9 (GPU, nạp lúc chạy) |
| Python (để so sánh) | Python 3.14.4, NumPy 2.5.5, Pillow 13.0.0, onnxruntime 1.32.0, rembg 2.0.98 |
| PyTorch (tham chiếu) | torch 2.16.0 bản CPU, transformers, mô hình ZhengPeng7/BiRefNet_lite |

Dữ liệu là bộ DIS5K [1]: tập kiểm định DIS-VD (470 ảnh) và bốn tập kiểm tra DIS-TE1 đến DIS-TE4 (mỗi tập 500 ảnh, độ phức tạp hình dạng của chủ thể tăng dần từ TE1 đến TE4). Ảnh DIS5K là ảnh chụp thật độ phân giải cao, phần lớn từ 2 đến 16 MP, mỗi ảnh có mặt nạ nhãn do người vẽ tay. Mô hình BiRefNet_lite đã được huấn luyện trên tập DIS-TR nên không dùng tập này. Bảng 4.2 cho biết thí nghiệm nào dùng phần dữ liệu nào; các tập con luôn là những ảnh đầu tiên theo thứ tự tên tệp, nên chạy lại cho đúng các ảnh đó.

Bảng 4.2. Dữ liệu dùng trong từng thí nghiệm

| Thí nghiệm | Dữ liệu | Số ảnh |
|---|---|---|
| Độ trung thực so với PyTorch (4.2) | 30 ảnh đầu của DIS-VD | 30 |
| Chất lượng trên DIS-TE (4.3) | Toàn bộ DIS-TE1..4 | 2.000 |
| Biến thể mô hình (4.4) | 100 ảnh đầu mỗi tập DIS-TE (bản ONNX chính thức: 25 ảnh đầu) | 400 (100) |
| Thời gian cả chuỗi xử lý, CPU và GPU (4.5, 4.6) | 20 ảnh đầu của DIS-VD, trung bình 5 MP | 20 |
| Từng bước xử lý (4.5) | Một ảnh tổng hợp 4896×3264 (16 MP) | 1 |
| Số luồng (4.7) | 16 ảnh DIS-VD (102 MP) cho các bước Rust; 5 ảnh cho suy luận | 16 / 5 |
| RAM khi chạy dài (4.8) | 50 ảnh mỗi tập DIS-TE (ảnh thứ 101 đến 150) | 200 |

Các chỉ số chất lượng (mục 2.1) được tính bằng lệnh `matteforge eval`: IoU và F_β tại ngưỡng 128 (tức xác suất 0,5), MAE trên toàn ảnh và maxF là giá trị lớn nhất theo 256 ngưỡng của đường F_β trung bình trên cả tập, với β² = 0,3 [10]. Thời gian lấy trung vị trên các ảnh; với GPU, ảnh đầu tiên bị loại vì gồm cả thời gian khởi động cuDNN. RAM là RSS của tiến trình, đọc từ `/proc/<pid>/status` hai lần mỗi giây.

## 4.2. Độ trung thực so với mô hình PyTorch gốc

Câu hỏi đầu tiên là chuyển mô hình sang ONNX và viết lại chuỗi xử lý bằng Rust có làm sai kết quả không. Cùng 30 ảnh được chạy qua mô hình PyTorch gốc (Hugging Face, tham chiếu), bản Python dùng onnxruntime, công cụ rembg và chương trình Rust trên CPU và GPU, rồi so mặt nạ của từng cách với mặt nạ PyTorch và với nhãn.

Bảng 4.3. Độ trung thực so với PyTorch gốc (30 ảnh DIS-VD, mô hình tự xuất 1024)

| Cách chạy | IoU so với PyTorch | MAE so với PyTorch | IoU so với nhãn | MAE so với nhãn | maxF so với nhãn |
|---|---|---|---|---|---|
| PyTorch gốc (tham chiếu) | 1 | 0 | 0,7871 | 0,0511 | 0,8697 |
| Python + onnxruntime | 1,0000 | 0,0007 | 0,7871 | 0,0508 | 0,8697 |
| rembg 2.0 (cùng mô hình) | 0,9849 | 0,0036 | 0,7862 | 0,0517 | 0,8699 |
| MatteForge-RS, CPU | 0,9897 | 0,0027 | **0,7904** | **0,0492** | **0,8727** |
| MatteForge-RS, GPU | 0,9898 | 0,0026 | 0,7903 | 0,0492 | 0,8726 |

Bản Python khớp PyTorch gần như tuyệt đối vì dùng đúng các phép thu phóng của Pillow như kịch bản tham chiếu; điều này xác nhận tệp ONNX tự xuất tương đương mô hình gốc. Chương trình Rust đạt IoU trung bình 0,990 so với PyTorch, trung vị 0,996, và 26/30 ảnh đạt từ 0,99 trở lên. Phần chênh lệch đến từ bộ lọc thu phóng của fast_image_resize [15] làm tròn khác Pillow một chút; trên phần lớn ảnh khác biệt chỉ nằm ở vài điểm ảnh viền, nhưng ở ảnh khó (một chiếc nhẫn kim loại phản chiếu nền, IoU 0,84) mô hình nhạy với thay đổi nhỏ ở đầu vào nên mặt nạ đổi nhiều hơn. Khác biệt này không làm giảm chất lượng: so với nhãn, chương trình Rust còn nhỉnh hơn PyTorch ở cả ba chỉ số. Kết quả CPU và GPU gần như trùng nhau. rembg lệch nhiều hơn vì thu phóng bằng bộ lọc Lanczos, chuẩn hóa ảnh theo giá trị điểm ảnh lớn nhất thay vì 255 và kéo giãn xác suất theo giá trị nhỏ nhất, lớn nhất của từng ảnh [17].

IoU so với nhãn ở bảng này (0,79) thấp hơn trên DIS-TE (mục 4.3) vì 30 ảnh đầu của DIS-VD thuộc các nhóm phụ kiện và khung, nhiều vật mảnh như dây, khung xe, đồ trang sức; đây là mẫu nhỏ để so các cách chạy với nhau chứ không để đánh giá mô hình.

## 4.3. Chất lượng trên toàn bộ DIS-TE

Bảng 4.4 là kết quả của chương trình với cấu hình mặc định trên GPU (mô hình tự xuất 1024, FP16) trên toàn bộ 2.000 ảnh của bốn tập kiểm tra.

Bảng 4.4. Chất lượng mặt nạ trên toàn bộ DIS-TE (GPU, FP16)

| Tập | Số ảnh | IoU | MAE | F_β tại 0,5 | maxF |
|---|---|---|---|---|---|
| DIS-TE1 | 500 | 0,9307 | 0,0061 | 0,9621 | 0,9661 |
| DIS-TE2 | 499 | 0,9307 | 0,0091 | 0,9631 | 0,9665 |
| DIS-TE3 | 500 | 0,9182 | 0,0125 | 0,9577 | 0,9607 |
| DIS-TE4 | 500 | 0,8692 | 0,0244 | 0,9293 | 0,9338 |
| Cả bốn tập | 1.999 | 0,9122 | 0,0130 | | |

Chất lượng giảm dần từ TE1 đến TE4 đúng như thiết kế của bộ dữ liệu: TE4 gồm các chủ thể có hình dạng phức tạp nhất (lưới, khung, cây cối nhiều nhánh), nơi một sai lệch nhỏ ở các thanh mảnh làm giảm IoU nhiều. Một ảnh của DIS-TE2 (8800×7467, tức 65,7 MP) bị chương trình từ chối đúng như thiết kế vì vượt giới hạn 64 MP (mục 3.3.1); đây là ảnh duy nhất trong 2.000 ảnh bị từ chối.

## 4.4. So sánh các biến thể mô hình

Đề tài có bốn biến thể của cùng mạng BiRefNet_lite: bản ONNX chính thức của tác giả, bản tự xuất 1024 (FP32), bản tự xuất 1024 chuyển sang FP16 [21] và bản tự xuất với đầu vào 512. Bản chính thức không chạy được trên GPU 6 GB: ONNX Runtime báo hết bộ nhớ khi cấp phát một khối 822 MB trong chuỗi phép tính thay cho tích chập biến dạng (mục 2.3), nên bản này được đo trên CPU với 25 ảnh đầu mỗi tập (khoảng 13 giây mỗi ảnh); ba bản còn lại chạy trên GPU với 100 ảnh đầu mỗi tập.

Bảng 4.5. Các biến thể mô hình trên DIS-TE1..4 (maxF từng tập, IoU trung bình bốn tập)

| Mô hình | Thiết bị | maxF TE1 | maxF TE2 | maxF TE3 | maxF TE4 | IoU | Suy luận (ms) | Bộ nhớ đỉnh |
|---|---|---|---|---|---|---|---|---|
| Tự xuất 1024, FP32 | GPU | 0,9619 | 0,9672 | 0,9593 | 0,9417 | 0,9160 | 1.850 - 2.280 | gần hết 6 GB VRAM |
| **Tự xuất 1024, FP16** | GPU | 0,9618 | 0,9670 | 0,9591 | 0,9415 | 0,9157 | **325** | 4,9 GB VRAM |
| Tự xuất 512 | GPU | 0,8172 | 0,8810 | 0,8093 | 0,8417 | 0,7576 | 135 | |
| Bản chính thức 1024\* | CPU | 0,9798 | 0,9741 | 0,9595 | 0,9460 | 0,9283 | 12.500 - 13.300 | 6,9 GB RAM |
| Tự xuất 1024, FP32 | CPU | | | | | | 5.300 | 2,95 GB RAM |

\* Chỉ 25 ảnh đầu mỗi tập; không so trực tiếp với các dòng khác (xem Bảng 4.6).

Bảng 4.6. Các biến thể trên cùng 99 ảnh mà bản chính thức đã chạy

| Mô hình | Số ảnh | IoU | MAE |
|---|---|---|---|
| Bản chính thức 1024 | 99 | 0,9281 | 0,0118 |
| Tự xuất 1024, FP32 | 99 | 0,9277 | 0,0119 |
| Tự xuất 1024, FP16 | 99 | 0,9275 | 0,0119 |
| Tự xuất 512 | 99 | 0,7993 | 0,0364 |

![Hình 4.1. Chất lượng mặt nạ (maxF) của các biến thể theo độ phức tạp hình dạng](figures/variants_quality.png)

Có bốn nhận xét. Thứ nhất, bản tự xuất cho chất lượng bằng bản chính thức (chênh lệch IoU 0,0004 trên cùng 99 ảnh, nằm trong sai số làm tròn) nhưng chạy nhanh hơn khoảng 2,5 lần và tốn chưa tới một nửa RAM trên CPU, và chạy được trên GPU 6 GB; đây là lý do chọn bản tự xuất làm mặc định. Thứ hai, FP16 gần như không mất chất lượng (IoU thấp hơn 0,0003) trong khi thời gian suy luận trên GPU giảm khoảng 6 lần. Một phần mức giảm này đến từ việc bản FP32 chiếm gần hết 6 GB bộ nhớ GPU khiến hệ thống phải dùng bộ nhớ dùng chung chậm hơn, nên trên GPU nhiều bộ nhớ hơn khoảng cách sẽ nhỏ hơn; dù vậy FP16 vẫn là lựa chọn đúng cho GPU 6 GB. Thứ ba, đầu vào 512 nhanh hơn khoảng 2,4 lần so với FP16 nhưng IoU giảm từ 0,92 xuống 0,76 - 0,80, vì các chi tiết mảnh nhỏ hơn một điểm ảnh ở độ phân giải 512 thì mô hình không thấy được; chế độ "Nhanh" trên giao diện chỉ phù hợp để xem trước. Thứ tư, mọi biến thể đều giảm chất lượng từ TE1 đến TE4 với cùng một xu hướng, tức là thứ hạng giữa các biến thể ổn định theo độ khó.

## 4.5. So sánh tốc độ Rust và Python

So sánh được làm ở hai mức. Ở mức từng bước, mỗi bước xử lý điểm ảnh được viết hai lần: bằng Rust (fast_image_resize [15], rayon [16]) và bằng Python với Pillow, NumPy theo cách viết thông thường (thao tác trên cả mảng, không vòng lặp Python), rồi đo trên cùng một ảnh 16 MP; Rust đo bằng criterion (trung vị nhiều lần chạy), Python đo trung vị 10 lần (3 lần với bước khử viền). Ở mức cả chuỗi xử lý, cùng 20 ảnh được tách nền bằng chương trình Rust, bằng bản Python `tools/py_pipeline.py` (cùng các bước, cùng mô hình, chạy qua onnxruntime của Python) và bằng rembg [17], công cụ tách nền bằng Python phổ biến nhất, cấu hình để dùng đúng mô hình tự xuất.

Bảng 4.7. Từng bước xử lý trên ảnh 16 MP (4896×3264), Rust so với Python

| Bước | Rust (ms) | Python, Pillow + NumPy (ms) | Rust nhanh hơn |
|---|---|---|---|
| Thu nhỏ 16 MP về 1024×1024 | 7,7 | 59,3 | 7,7 lần |
| Thu nhỏ và chuẩn hóa thành tensor | 9,5 | 84,7 | 8,9 lần |
| Phóng mặt nạ 1024 về 16 MP | 6,8 | 61,9 | 9,1 lần |
| Ghép RGBA (nền trong suốt) | 14,4 | 95,1 | 6,6 lần |
| Ghép lên nền trắng | 13,3 | 275,0 | 20,7 lần |
| Khử viền màu | 1.390 | 11.489 | 8,3 lần |

![Hình 4.2. Thời gian từng bước trên ảnh 16 MP (thang log)](figures/micro_16mp.png)

Ở mọi bước, Rust nhanh hơn từ 6,6 đến 20,7 lần, đạt chỉ tiêu "nhanh hơn rõ rệt so với PIL" của Bảng 1.3. Nguồn gốc của khoảng cách khác nhau theo bước: thu phóng dùng lệnh SIMD AVX2 và chạy song song nhiều luồng, trong khi Pillow chạy một luồng; ghép ảnh trong NumPy phải tạo nhiều mảng trung gian số thực (đổi kiểu, nhân, cộng, đổi kiểu lại), còn Rust làm trong một vòng lặp số nguyên duy nhất được vector hóa; khử viền màu là chuỗi phép lọc hộp trên các mặt phẳng số thực, NumPy chỉ dùng một nhân còn Rust chia theo hàng và dải cột cho mọi nhân.

Bảng 4.8. Thời gian cả chuỗi xử lý mỗi ảnh (20 ảnh DIS-VD, trung vị, ms)

| Cách chạy | Giải mã | Tiền xử lý | Suy luận | Hậu xử lý | Mã hóa PNG | Tổng |
|---|---|---|---|---|---|---|
| Python, CPU | 24 | 49 | 5.711 | 3.072 | 168 | 9.128 |
| **Rust, CPU** | 17 | 6 | 4.902 | 391 | 16 | **5.392** |
| Python, CPU, không khử viền | 24 | 50 | 6.149 | 71 | 406 | 6.739 |
| rembg, CPU, không khử viền | | | | | | 5.408 |
| Rust, CPU, không khử viền | 17 | 7 | 5.434 | 12 | 45 | 5.496 |
| Rust, CPU, mô hình 512 | 17 | 4 | 1.189 | 490 | 15 | 1.704 |
| Rust, GPU, FP32 | 16 | 7 | 1.911 | 543 | 15 | 2.491 |
| **Rust, GPU, FP16 (mặc định)** | 17 | 7 | 329 | 517 | 16 | **880** |
| Rust, GPU, mô hình 512 | 17 | 4 | 135 | 439 | 14 | 616 |

![Hình 4.3. Thời gian tách nền một ảnh, cả chuỗi xử lý](figures/pipeline_time.png)

Trên CPU, suy luận chiếm khoảng 90% thời gian, nên lợi thế của Rust ở cả chuỗi xử lý nhỏ hơn ở từng bước: với đầy đủ các bước, Rust mất 5,4 giây so với 9,1 giây của Python (nhanh hơn 1,7 lần), và toàn bộ phần không phải suy luận chỉ mất 430 ms so với 3,3 giây của Python (7,7 lần). Khi tắt khử viền màu, phần Python còn lại rất nhẹ nên khoảng cách thu hẹp (5,5 so với 6,7 giây), và rembg (vốn không khử viền) mất 5,4 giây, ngang Rust; trong cấu hình này mọi cách chạy đều chủ yếu chờ ONNX Runtime, mà cả ba đều dùng cùng một thư viện C++. Nói cách khác, Rust cho phép thêm bước khử viền màu, bước làm ảnh đẹp hơn rõ rệt (mục 4.9), mà gần như không tốn thêm thời gian: 0,4 giây trên ảnh 5 MP, so với 3 giây trong Python. Chênh lệch nhỏ của thời gian suy luận giữa các dòng CPU (4,9 đến 6,1 giây) đến từ phiên bản ONNX Runtime khác nhau và dao động nhiệt độ của máy, không phải từ ngôn ngữ.

## 4.6. CPU và GPU

GPU làm thay đổi bức tranh: với mô hình FP16, suy luận chỉ còn 329 ms và cả chuỗi xử lý 0,88 giây mỗi ảnh, nhanh hơn 6,1 lần so với chương trình Rust trên CPU và 10,4 lần so với bản Python trên CPU. Lúc này phần hậu xử lý trên CPU (khử viền màu, khoảng 0,5 giây) trở thành phần lớn nhất, nên tốc độ của mã Rust quyết định trực tiếp trải nghiệm: nếu phần này chậm như Python (3 giây), GPU gần như không còn ý nghĩa. Bản FP32 trên GPU vẫn nhanh hơn CPU 2,2 lần nhưng chậm hơn FP16 nhiều, vì đã dùng gần hết 6 GB bộ nhớ GPU. Mô hình 512 trên GPU nhanh nhất (0,62 giây) nhưng chất lượng thấp (mục 4.4).

Trong quá trình đo, phần hậu xử lý ban đầu chậm hơn khoảng 2,5 lần so với số đo riêng từng bước. Nguyên nhân là lỗi tổ chức luồng đã nêu ở mục 3.4: hàm xử lý hàng loạt chạy mọi thứ trong một bể luồng chỉ có `--jobs` luồng, nên với một ảnh mỗi lần, bước khử viền "song song" chỉ chạy trên một luồng. Bảng 4.9 ghi lại thời gian trước và sau khi sửa, cùng hai tối ưu nhỏ khác (bật chế độ đa luồng của fast_image_resize khi phóng mặt nạ; ghép ảnh song song theo hàng với phép chia cho 255 bằng dịch bit).

Bảng 4.9. Tối ưu phần Rust: trước và sau

| Phép đo | Trước | Sau | Nhanh hơn |
|---|---|---|---|
| Phóng mặt nạ, ảnh 16 MP | 24,4 ms | 6,8 ms | 3,6 lần |
| Ghép RGBA, ảnh 16 MP | 42,2 ms | 14,4 ms | 2,9 lần |
| Ghép lên nền trắng, ảnh 16 MP | 39,0 ms | 13,3 ms | 2,9 lần |
| Hậu xử lý trong chuỗi, GPU FP16, 20 ảnh (trung vị) | 951 ms | 517 ms | 1,8 lần |
| Cả chuỗi xử lý, GPU FP16, 20 ảnh (trung vị) | 1.370 ms | 880 ms | 1,6 lần |
| Hậu xử lý trong chuỗi, CPU, 20 ảnh (trung vị) | 753 ms | 391 ms | 1,9 lần |

Một lưu ý về điều kiện đo: suốt các phép đo, GPU chỉ chạy ở xung nhịp khoảng 975 MHz và công suất 25 - 40 W (đọc bằng `nvidia-smi`), thấp hơn nhiều so với khả năng của RTX 3060 Laptop, có lẽ do chế độ nguồn của máy. Các số GPU trong chương này vì vậy là cận trên.

## 4.7. Tăng tốc theo số luồng

Bảng 4.10 đo hai phần riêng biệt. Phần mã Rust (giải mã, thu phóng, khử viền, ghép, mã hóa PNG, với mô hình được thay bằng một phép phân ngưỡng rẻ) được chạy trên 16 ảnh (102 MP) với bể luồng 1, 2, 4, 8 và 16 luồng. Phần suy luận được đo bằng số luồng nội bộ của ONNX Runtime trên CPU.

Bảng 4.10. Tăng tốc theo số luồng (CPU 8 nhân, 16 luồng)

| Số luồng | Các bước Rust: thời gian (s) | Các bước Rust: tăng tốc | Suy luận ONNX Runtime: ms/ảnh | Suy luận: tăng tốc |
|---|---|---|---|---|
| 1 | 23,27 | 1,00 | 13.918 | 1,00 |
| 2 | 13,43 | 1,73 | 8.206 | 1,70 |
| 4 | 8,16 | 2,85 | 5.497 | 2,53 |
| 8 | 7,01 | 3,32 | 4.777 | 2,91 |
| 16 | 7,68 | 3,03 | 4.976 | 2,80 |

![Hình 4.4. Tăng tốc theo số luồng so với lý tưởng](figures/scaling.png)

Cả hai phần tăng tốc gần tuyến tính tới 2 luồng (1,7 lần), còn khá tới 4 luồng (2,5 - 2,9 lần), rồi bão hòa ở khoảng 3 lần từ 8 luồng; 16 luồng còn chậm hơn 8 luồng một chút. Đây là đặc điểm của phần cứng hơn là của chương trình: các bước xử lý ảnh đọc ghi nhiều bộ nhớ mà ít tính toán (mỗi điểm ảnh chỉ vài phép tính), nên bị giới hạn bởi băng thông RAM hai kênh của máy xách tay; 8 luồng cuối là luồng siêu phân luồng (SMT) dùng chung nhân với 8 luồng đầu; và khi nhiều nhân cùng chạy, CPU giảm xung nhịp để ở trong giới hạn công suất. Kết quả này đạt chỉ tiêu "tăng tốc gần tuyến tính tới một ngưỡng" và cho thấy ngưỡng đó là 4 luồng; vì vậy chương trình mặc định xử lý đồng thời tối đa 4 ảnh.

## 4.8. Bộ nhớ khi xử lý 200 ảnh liên tiếp

200 ảnh DIS-TE (trung bình 8,3 MP, lớn nhất 30 MP) được xử lý liên tục bằng dòng lệnh với 2 ảnh đồng thời, ghi lại RSS của tiến trình hai lần mỗi giây.

Bảng 4.11. RAM của tiến trình khi xử lý 200 ảnh liên tiếp

| Thiết bị | Thời gian | RSS đỉnh | Trung vị RSS từng phần tư thời gian | Đỉnh RSS từng phần tư thời gian |
|---|---|---|---|---|
| GPU (FP16) | 3,3 phút | 5.360 MB | 3.191 / 3.379 / 3.548 / 3.567 MB | 4.326 / 4.617 / 5.360 / 4.821 MB |
| CPU (FP32) | 19,1 phút | 3.657 MB | 1.649 / 1.753 / 1.766 / 1.905 MB | 3.465 / 3.631 / 3.657 / 3.645 MB |

![Hình 4.5. RSS của tiến trình khi xử lý 200 ảnh liên tiếp](figures/rss_200.png)

RAM dao động theo từng ảnh nhưng không tăng dần: đỉnh của từng phần tư thời gian gần như không đổi. Trung vị nhích lên khoảng 250 - 380 MB vì các ảnh ở nửa sau lớn hơn hẳn (trung bình 9,9 MP so với 6,9 MP ở nửa đầu), không phải vì rò rỉ bộ nhớ. Bản GPU có mức nền cao hơn (khoảng 2,8 GB) vì thư viện CUDA, cuDNN và bản sao mô hình phía máy chủ chiếm bộ nhớ của tiến trình; đỉnh 5,4 GB xuất hiện khi hai ảnh rất lớn được xử lý cùng lúc. Cả hai đều nằm trong 7,4 GB của WSL. Chỉ tiêu "RAM không tăng vô hạn" đạt được nhờ ba cơ chế ở mục 3.4: giới hạn số ảnh đồng thời, đọc tệp theo nhóm nhỏ, và giải phóng bộ nhớ ngay khi xong mỗi ảnh.

## 4.9. Kết quả minh họa

Hình 4.6 là kết quả trên ba ảnh của DIS-VD với ba kiểu chủ thể: vật mềm có dây mảnh (túi treo), vật có nhiều khe hở (ghế) và vật có phần trong suốt (chuồn chuồn). Hình 4.7 phóng to vùng viền để so ảnh ghép lên nền xanh khi không và khi có bước khử viền màu: không khử viền, các điểm ảnh ở mép còn mang màu tường hoặc màu đất của nền cũ thành một đường viền sáng hoặc nâu quanh chủ thể; có khử viền, màu ở mép được thay bằng màu ước lượng của chủ thể nên viền gần như biến mất. Ở cánh chuồn chuồn, mô hình coi cả phần cánh trong suốt là chủ thể (đúng theo nhãn DIS5K) nên ảnh ghép vẫn giữ lại kết cấu đất nhìn qua cánh: đây là giới hạn chung của cách tách nền bằng mặt nạ, vì một vật trong suốt cần cả màu và độ trong của nó, không chỉ một mặt nạ.

![Hình 4.6. Kết quả tách nền: ảnh gốc, mặt nạ, nền trong suốt và ghép lên nền màu](../report/figures/samples.png)

![Hình 4.7. Vùng viền khi ghép lên nền mới: ảnh gốc, không khử viền màu và có khử viền màu](../report/figures/decontamination.png)

## 4.10. Thư viện Python

Mục này đo thư viện Python (mục 3.8) theo chỉ tiêu trong mô tả gốc của đề tài: các bước xử lý ảnh 16 MP gọi từ Python phải nhanh hơn nhiều so với Pillow/NumPy, và chạy nhiều luồng Python (`ThreadPoolExecutor`) phải tăng tốc theo số lõi mà không làm trình thông dịch bật lại GIL. Mọi phép đo chạy trên cả CPython 3.14 có GIL (wheel `abi3`) và CPython 3.15t không GIL (wheel `abi3t`) bằng `tools/bench_binding.py`; phía Python dùng đúng các hàm Pillow/NumPy của bản Python so sánh ở mục 4.5.

Bảng 4.12. Các bước trên ảnh 16 MP gọi từ Python (trung vị, ms)

| Bước | Pillow/NumPy (3.14) | matteforge (3.14) | Nhanh hơn | Pillow/NumPy (3.15t) | matteforge (3.15t) | Nhanh hơn |
|---|---|---|---|---|---|---|
| Thu nhỏ về 1024×1024 | 54,5 | 7,8 | 7,0 | 54,9 | 8,1 | 6,8 |
| Phóng và chỉnh mặt nạ lên 16 MP | 91,0 | 13,4 | 6,8 | 73,6 | 13,9 | 5,3 |
| Ghép RGBA | 98,4 | 14,4 | 6,9 | 92,7 | 14,8 | 6,3 |
| Ghép lên nền trắng | 274,8 | 12,5 | 21,9 | 261,0 | 14,2 | 18,4 |
| Khử viền màu | 10.629 | 1.413 | 7,5 | 9.159 | 1.384 | 6,6 |
| Toàn bộ hậu xử lý (nền trắng) | 11.375 | 1.426 | 8,0 | 9.498 | 1.432 | 6,6 |

Thời gian của matteforge khi gọi từ Python gần như bằng thời gian đo thẳng trong Rust bằng criterion ở Bảng 4.7 (thu nhỏ 7,7 ms, ghép RGBA 14,4 ms, khử viền 1.390 ms). Một lời gọi qua ranh giới hai ngôn ngữ chỉ tốn khoảng 0,5 µs (đo bằng 20.000 lời gọi trên ảnh 1×1); vì ảnh không bị sao chép, không có chi phí nào tăng theo kích thước ảnh. Mô tả gốc của đề tài đặt mục tiêu nhanh hơn Pillow ít nhất 10 lần; kết quả vượt mức này ở bước ghép lên nền màu (18 - 22 lần), còn thu phóng và ghép RGBA chỉ nhanh hơn 5 - 7 lần, vì các thao tác này trong Pillow vốn đã là mã C tối ưu, phần chênh lệch còn lại đến từ lệnh SIMD và việc chia luồng. Theo mục tiêu "nhanh hơn rõ rệt" của khung xây dựng đề tài thì mọi bước đều đạt.

Bảng 4.13 đo thông lượng khi chương trình Python tự chia ảnh cho nhiều luồng: 32 ảnh 2048×1536, mỗi ảnh qua toàn bộ hậu xử lý (phóng mặt nạ, khử viền, ghép nền trắng). Với matteforge, `set_parallel(False)` được bật để mỗi lời gọi chỉ dùng một lõi; như vậy mọi mức tăng tốc đều do các luồng Python chạy cùng lúc, điều chỉ xảy ra khi lời gọi nhả GIL hoặc khi không có GIL.

Bảng 4.13. Thông lượng theo số luồng Python (ảnh/giây, trong ngoặc là tăng tốc so với 1 luồng)

| Cấu hình | 1 luồng | 2 luồng | 4 luồng | 8 luồng | 16 luồng |
|---|---|---|---|---|---|
| matteforge, 3.14 (có GIL) | 1,62 (1,00) | 3,45 (2,13) | 4,99 (3,07) | 5,13 (3,16) | 4,80 (2,96) |
| matteforge, 3.15t (không GIL) | 1,62 (1,00) | 3,23 (1,99) | 4,92 (3,03) | 5,27 (3,25) | 4,85 (2,99) |
| Pillow/NumPy, 3.14 (có GIL) | 0,66 (1,00) | 0,93 (1,40) | 0,98 (1,49) | 0,86 (1,30) | 0,75 (1,14) |
| Pillow/NumPy, 3.15t (không GIL) | 0,70 (1,00) | 0,97 (1,39) | 1,03 (1,47) | 0,90 (1,28) | 0,83 (1,19) |

![Hình 4.8. Thông lượng và tăng tốc theo số luồng Python](figures/binding_threads.png)

Với matteforge, các luồng Python tăng tốc gần tuyến tính tới 2 luồng (2,0 - 2,1 lần), đạt khoảng 3 lần với 4 luồng và bão hòa ở 3,2 - 3,3 lần, trên cả hai trình thông dịch. Đường tăng tốc này gần như trùng với đường của chính các bước Rust khi chạy trong chương trình dòng lệnh (Bảng 4.10), nghĩa là gọi từ Python không làm mất khả năng chạy song song: giới hạn còn lại là phần cứng (băng thông RAM, nhân siêu phân luồng) như đã phân tích ở mục 4.7, không phải GIL. Trên CPython 3.15t, `sys._is_gil_enabled()` vẫn trả về `False` sau khi nạp mô-đun, và chạy với `-W error` (biến mọi cảnh báo thành lỗi) không gặp cảnh báo bật lại GIL nào.

Bản Pillow/NumPy chỉ tăng tốc tối đa khoảng 1,5 lần rồi chậm lại khi tăng số luồng, và bỏ GIL (3.15t) gần như không giúp gì. Lý do là NumPy vốn đã nhả GIL bên trong mỗi phép tính trên mảng lớn, nên GIL không phải nút thắt của nó; điều giới hạn nhiều khả năng là mỗi phép tính NumPy tạo ra một mảng tạm cỡ cả ảnh (nhiều mặt phẳng float32), khiến các luồng tranh nhau băng thông bộ nhớ và bộ cấp phát. Ở mức tốt nhất của mỗi bên, matteforge xử lý được 5,27 ảnh/giây so với 1,03 ảnh/giây của Pillow/NumPy (gấp 5,1 lần).

Cuối cùng, toàn bộ quá trình tách nền một ảnh qua `Engine.remove` (CPU, mô hình 1024, 20 ảnh DIS-VD trung bình 5 MP, không tính giải mã bằng Pillow mất 28 ms) có thời gian trung vị 5.481 ms, ngang với phần suy luận cộng hậu xử lý của chương trình dòng lệnh ở Bảng 4.8 (4.902 + 391 ms; chênh khoảng 3%, trong phạm vi dao động giữa các lần đo suy luận). Một chương trình Python dùng thư viện này nhận được đúng tốc độ của chương trình Rust, so với 9,1 giây mỗi ảnh của bản Python thuần.

## 4.11. Đánh giá theo chỉ tiêu nghiệm thu

Bảng 4.14 đối chiếu kết quả với các chỉ tiêu nghiệm thu đặt ra ở Bảng 1.3, cộng thêm chỉ tiêu của thư viện Python lấy từ mô tả gốc của đề tài.

Bảng 4.14. Kết quả theo chỉ tiêu nghiệm thu

| Chỉ tiêu | Mục tiêu | Kết quả | Đánh giá |
|---|---|---|---|
| Chất lượng mặt nạ | IoU, MAE sát bản PyTorch gốc | IoU 0,990 (trung vị 0,996), MAE 0,0027 so với PyTorch; so với nhãn còn nhỉnh hơn PyTorch. Toàn bộ DIS-TE: IoU 0,912 | Đạt |
| Tốc độ thu phóng và ghép alpha | Nhanh hơn rõ rệt so với PIL trên ảnh 16 MP | Nhanh hơn 6,6 - 20,7 lần ở từng bước; khử viền màu 8,3 lần | Đạt |
| Thời gian cả chuỗi xử lý | Ghi số thực đo trên CPU và GPU | CPU 5,4 s/ảnh (Python 9,1 s); GPU 0,88 s/ảnh, ảnh 5 MP | Đạt |
| Xử lý hàng loạt | Tăng tốc gần tuyến tính tới một ngưỡng | 1,7 lần với 2 luồng, 2,9 lần với 4 luồng, bão hòa khoảng 3 lần từ 8 luồng | Đạt, ngưỡng 4 luồng |
| RAM đỉnh | Không tăng vô hạn | 200 ảnh: đỉnh 3,7 GB (CPU), 5,4 GB (GPU), không tăng theo thời gian | Đạt |
| An toàn, độ bền | Không sập khi gặp tệp hỏng; audit sạch | Test tệp hỏng, cắt cụt, giả mạo, quá lớn đều trả lỗi đúng; 2.000 ảnh DIS-TE không lỗi ngoài 1 ảnh quá 64 MP bị từ chối đúng thiết kế; cargo-audit không có lỗ hổng (một cảnh báo thư viện phụ thuộc gián tiếp không còn bảo trì), cargo-deny đạt | Đạt |
| Thư viện Python (mô tả gốc của đề tài) | Các bước ảnh 16 MP nhanh hơn PIL ≥ 10 lần; đa luồng Python tăng tốc theo số lõi, không bật lại GIL | Nhanh hơn 5,3 - 21,9 lần; 4 luồng Python tăng tốc 3,0 - 3,1 lần, trần 3,3 lần như chính các bước Rust; GIL vẫn tắt trên 3.15t | Đạt về đa luồng và GIL; mức 10 lần chỉ đạt ở bước ghép nền màu |

## 4.12. Hạn chế

- Các phép đo thời gian thực hiện trên một máy tính xách tay duy nhất trong WSL 2. GPU của máy chỉ chạy ở xung nhịp khoảng 975 MHz và 25 - 40 W trong suốt các phép đo (xa dưới mức tối đa của RTX 3060 Laptop), nên thời gian suy luận trên GPU là cận trên; trên máy để bàn hoặc ở chế độ hiệu năng cao, GPU sẽ nhanh hơn.
- Bản ONNX chính thức chỉ được đo trên 25 ảnh mỗi tập vì mỗi ảnh mất khoảng 13 giây trên CPU; kết luận "chất lượng bằng bản tự xuất" dựa trên 99 ảnh chung.
- Chất lượng chỉ được đánh giá trên DIS5K, nơi phần lớn chủ thể là đồ vật; chưa đánh giá riêng trên ảnh chân dung có tóc (ví dụ bộ P3M-10k), là trường hợp người dùng hay gặp.
- Mô hình đầu vào 512 mất nhiều chất lượng; chưa thử cách chạy theo ô (chia ảnh lớn thành nhiều ô 1024) để giữ chi tiết mà vẫn nhanh.
- Chương trình chưa có giải mã ảnh RAW, hàng đợi công việc và lưu lịch sử. Thư viện Python chưa thu phóng trong không gian màu tuyến tính (linear sRGB) như mô tả gốc của đề tài gợi ý, và mới được build, kiểm thử trên Linux.
- Trong thư viện Python, một `Engine` dùng chung cho nhiều luồng chỉ chạy song song phần xử lý ảnh; các lần suy luận đi qua cùng một phiên ONNX Runtime nên lần lượt từng ảnh (mỗi lần đã dùng nhiều luồng bên trong ONNX Runtime).

# KẾT LUẬN VÀ HƯỚNG PHÁT TRIỂN

Đề tài đã xây dựng MatteForge-RS, chương trình tách nền ảnh độ phân giải cao viết bằng Rust, gồm máy chủ web có giao diện kéo thả và chương trình dòng lệnh xử lý cả thư mục ảnh. Chuỗi xử lý hoàn chỉnh từ giải mã (xoay theo EXIF, kiểm tra kích thước và tệp hỏng), thu nhỏ bằng SIMD, suy luận BiRefNet_lite qua ONNX Runtime trên CPU hoặc GPU, đến phóng mặt nạ, tinh chỉnh viền, khử viền màu và ghép kênh alpha ở đúng độ phân giải gốc.

Các kết quả chính:

- Chuyển mô hình sang ONNX bằng cách tự xuất lại, thay tích chập biến dạng bằng `grid_sample`, cho mô hình tương đương bản PyTorch (chênh lệch xác suất 1,3·10⁻⁸), chất lượng bằng bản ONNX chính thức nhưng nhanh hơn khoảng 2,5 lần, tốn chưa tới một nửa RAM và chạy được trên GPU 6 GB mà bản chính thức không chạy được.
- Mặt nạ của chương trình Rust sát bản PyTorch gốc (IoU trung vị 0,996) và nhỉnh hơn PyTorch khi so với nhãn; trên toàn bộ 2.000 ảnh DIS-TE đạt IoU 0,912 và maxF từ 0,934 (TE4) đến 0,967 (TE2).
- Các bước xử lý ảnh viết bằng Rust nhanh hơn Pillow và NumPy từ 6,6 đến 20,7 lần trên ảnh 16 MP; cả chuỗi xử lý trên CPU nhanh hơn bản Python 1,7 lần, và trên GPU chỉ còn 0,88 giây mỗi ảnh 5 MP (nhanh hơn bản Python trên CPU 10,4 lần).
- Chạy được GPU trên driver cũ mà không phải cập nhật driver nhờ nạp ONNX Runtime lúc chạy; bản FP16 giữ nguyên chất lượng và giảm thời gian suy luận trên GPU khoảng 6 lần.
- Lõi xử lý được đóng gói thành thư viện Python (PyO3): đọc mảng NumPy tại chỗ, nhả GIL, chạy được trên CPython không GIL; gọi từ Python nhanh ngang gọi thẳng trong Rust (chi phí mỗi lời gọi khoảng 0,5 µs), và nhiều luồng Python tăng tốc tới khoảng 3,2 lần như chính các bước Rust, trong khi bản Pillow/NumPy chỉ được 1,5 lần.
- Chương trình xử lý hàng trăm ảnh liên tiếp với RAM ổn định, không sập khi gặp tệp hỏng hay ảnh quá lớn; có 73 test tự động và kiểm tra chuỗi cung ứng (cargo-audit, cargo-deny) trên GitHub Actions.

Qua đề tài, có thể rút ra rằng với bài toán dùng mô hình học sâu, phần quyết định trải nghiệm người dùng không chỉ là mô hình: cách xuất mô hình làm thời gian suy luận thay đổi 2,5 lần, độ chính xác số FP16 thay đổi 6 lần trên GPU, và một lỗi tổ chức luồng ở phần hậu xử lý làm chậm 2 - 3 lần. Đo lường cẩn thận trên cùng dữ liệu cho từng thay đổi là cách duy nhất để biết thay đổi nào thực sự có ích.

Hướng phát triển tiếp theo:

- Chạy theo ô (tiling) cho ảnh rất lớn để giữ chi tiết sợi tóc, dây mảnh mà mô hình 1024 bỏ sót.
- Tối ưu tiếp bước khử viền màu: chỉ tính ở dải viền của mặt nạ, hoặc tính lượt bán kính lớn ở độ phân giải thấp.
- Đánh giá trên ảnh chân dung (P3M-10k) và thử mô hình chuyên cho tóc.
- Các phần mở rộng còn lại: đọc ảnh RAW, thu phóng trong không gian màu tuyến tính, hàng đợi công việc cho nhiều người dùng, phát hành wheel của thư viện Python cho Windows và macOS.

# TÀI LIỆU THAM KHẢO

[1] X. Qin, H. Dai, X. Hu, D.-P. Fan, L. Shao, L. Van Gool, "Highly Accurate Dichotomous Image Segmentation", European Conference on Computer Vision (ECCV), 2022.

[2] P. Zheng, D. Gao, D.-P. Fan, L. Liu, J. Laaksonen, W. Ouyang, N. Sebe, "Bilateral Reference for High-Resolution Dichotomous Image Segmentation", CAAI Artificial Intelligence Research, 2024 (arXiv:2401.03407).

[3] X. Qin, Z. Zhang, C. Huang, M. Dehghan, O. R. Zaiane, M. Jagersand, "U²-Net: Going Deeper with Nested U-Structure for Salient Object Detection", Pattern Recognition, vol. 106, 2020.

[4] Z. Liu, Y. Lin, Y. Cao, H. Hu, Y. Wei, Z. Zhang, S. Lin, B. Guo, "Swin Transformer: Hierarchical Vision Transformer using Shifted Windows", IEEE/CVF International Conference on Computer Vision (ICCV), 2021.

[5] J. Dai, H. Qi, Y. Xiong, Y. Li, G. Zhang, H. Hu, Y. Wei, "Deformable Convolutional Networks", IEEE International Conference on Computer Vision (ICCV), 2017.

[6] X. Zhu, H. Hu, S. Lin, J. Dai, "Deformable ConvNets v2: More Deformable, Better Results", IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR), 2019.

[7] M. Forte, F. Pitié, "Approximate Fast Foreground Colour Estimation", IEEE International Conference on Image Processing (ICIP), 2021.

[8] T. Porter, T. Duff, "Compositing Digital Images", Computer Graphics (SIGGRAPH '84), vol. 18, no. 3, 1984.

[9] L.-C. Chen, G. Papandreou, I. Kokkinos, K. Murphy, A. L. Yuille, "DeepLab: Semantic Image Segmentation with Deep Convolutional Nets, Atrous Convolution, and Fully Connected CRFs", IEEE Transactions on Pattern Analysis and Machine Intelligence, vol. 40, no. 4, 2018.

[10] R. Achanta, S. Hemami, F. Estrada, S. Süsstrunk, "Frequency-tuned Salient Region Detection", IEEE Conference on Computer Vision and Pattern Recognition (CVPR), 2009.

[11] C. Rother, V. Kolmogorov, A. Blake, "GrabCut: Interactive Foreground Extraction using Iterated Graph Cuts", ACM Transactions on Graphics (SIGGRAPH), vol. 23, no. 3, 2004.

[12] Z. Ke, J. Sun, K. Li, Q. Yan, R. W. H. Lau, "MODNet: Real-Time Trimap-Free Portrait Matting via Objective Decomposition", AAAI Conference on Artificial Intelligence, 2022.

[13] Microsoft, ONNX Runtime, https://onnxruntime.ai.

[14] pyke.io, ort: Rust bindings for ONNX Runtime, https://github.com/pykeio/ort.

[15] Cykooz, fast_image_resize: Rust library for fast image resizing using SIMD instructions, https://github.com/Cykooz/fast_image_resize.

[16] rayon: A data parallelism library for Rust, https://github.com/rayon-rs/rayon.

[17] D. Gatis, rembg: a tool to remove images background, https://github.com/danielgatis/rembg.

[18] Tokio contributors, axum: ergonomic and modular web framework, https://github.com/tokio-rs/axum.

[19] P. Zheng, BiRefNet (mã nguồn và trọng số, giấy phép MIT), https://github.com/ZhengPeng7/BiRefNet; mô hình ZhengPeng7/BiRefNet_lite trên Hugging Face.

[20] M. Jaderberg, K. Simonyan, A. Zisserman, K. Kavukcuoglu, "Spatial Transformer Networks", Advances in Neural Information Processing Systems (NeurIPS), 2015.

[21] P. Micikevicius, S. Narang, J. Alben, G. Diamos, E. Elsen, D. Garcia, B. Ginsburg, M. Houston, O. Kuchaiev, G. Venkatesh, H. Wu, "Mixed Precision Training", International Conference on Learning Representations (ICLR), 2018.

[22] S. Klabnik, C. Nichols, The Rust Programming Language, No Starch Press; bản trực tuyến https://doc.rust-lang.org/book/.

[23] PyO3 contributors, PyO3: Rust bindings for the Python interpreter (user guide), https://pyo3.rs.

[24] PyO3 contributors, rust-numpy: PyO3-based Rust bindings of the NumPy C-API, https://github.com/PyO3/rust-numpy.

[25] PyO3 contributors, maturin: build and publish crates with PyO3 bindings as Python packages, https://github.com/PyO3/maturin.

[26] S. Gross, "PEP 703 - Making the Global Interpreter Lock Optional in CPython", Python Enhancement Proposals, 2023, https://peps.python.org/pep-0703/.

[27] PEP 803, Python Enhancement Proposals: ABI ổn định `abi3t` dùng chung cho CPython có và không có GIL, được chấp thuận năm 2026, https://peps.python.org/pep-0803/.



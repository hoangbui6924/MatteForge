---
ministry: BỘ XÂY DỰNG        BỘ GIÁO DỤC VÀ ĐÀO TẠO
school: TRƯỜNG ĐẠI HỌC HÀNG HẢI VIỆT NAM
doc_type: BÁO CÁO BÀI TẬP LỚN
course: [TÊN HỌC PHẦN]
title: ĐỀ TÀI: XÂY DỰNG CHƯƠNG TRÌNH TÁCH NỀN ẢNH | ĐỘ PHÂN GIẢI CAO VÀ XỬ LÝ HÀNG LOẠT BẰNG RUST | (MATTEFORGE-RS, BIREFNET_LITE VÀ ONNX RUNTIME)
lecturer: [Giảng viên hướng dẫn]
student: [Họ và tên học viên]
student_id: [Mã học viên]
place_date: HẢI PHÒNG - 2026
---

# LỜI CẢM ƠN

Trong quá trình học tập học phần và thực hiện đề tài "MatteForge-RS: web tách nền ảnh độ phân giải cao và xử lý ảnh hàng loạt, viết bằng Rust", em đã nhận được nhiều sự chỉ dẫn, góp ý và hỗ trợ quý báu. Em xin gửi lời cảm ơn chân thành và sâu sắc tới thầy giáo hướng dẫn, người đã trực tiếp giảng dạy, định hướng và tận tình giải đáp những thắc mắc của em trong suốt quá trình tìm hiểu và hoàn thiện báo cáo này.

Em cũng xin cảm ơn các tác giả của bộ dữ liệu DIS5K và mô hình BiRefNet đã công bố dữ liệu, trọng số cho mục đích nghiên cứu và học tập, cùng cộng đồng mã nguồn mở Rust và Python với các thư viện được dùng trong đề tài.

Trong quá trình tìm hiểu tài liệu, xây dựng chương trình và tổng hợp báo cáo, do thời gian và kiến thức còn hạn chế nên không thể tránh khỏi những thiếu sót. Em rất mong nhận được sự góp ý, nhận xét của thầy để báo cáo được hoàn thiện hơn.

Em xin trân trọng cảm ơn!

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
| 27 | sRGB | Không gian màu chuẩn của ảnh thông thường; giá trị đã mã hóa gamma, không tỷ lệ với cường độ sáng |
| 28 | RAW | Tệp ảnh thô của máy ảnh: giá trị cảm biến chưa nội suy màu, chưa cân bằng trắng |
| 29 | CFA | Color Filter Array - lưới lọc màu trên cảm biến (thường là Bayer), mỗi điểm chỉ đo một màu |
| 30 | Demosaic | Nội suy màu: tính đủ ba kênh màu cho mỗi điểm từ dữ liệu CFA |

<!-- lists -->

# LỜI MỞ ĐẦU

Tách nền (xóa phông) là một trong những thao tác xử lý ảnh được dùng nhiều nhất hiện nay: ảnh sản phẩm cần nền trắng để đăng sàn thương mại điện tử, ảnh chân dung cần ghép lên nền mới, nhà thiết kế cần cắt chủ thể để làm poster. Các mô hình học sâu gần đây cho mặt nạ chính xác tới từng sợi tóc, nhưng thường được dùng qua các dịch vụ trực tuyến tính phí theo ảnh và buộc người dùng tải ảnh lên máy chủ của bên thứ ba, hoặc qua các công cụ Python chậm và nặng khi xử lý ảnh lớn.

Báo cáo này trình bày đề tài "MatteForge-RS: web tách nền ảnh độ phân giải cao và xử lý ảnh hàng loạt, viết bằng Rust". Chương trình chạy hoàn toàn trên máy của người dùng, đọc được cả ảnh thông thường lẫn ảnh RAW của máy ảnh: một tệp thực thi Rust vừa là máy chủ web (giao diện kéo thả, xem trước và sau, chọn nền) vừa có chế độ dòng lệnh để xử lý cả thư mục ảnh. Lõi xử lý còn được đóng gói thành thư viện Python để các chương trình Python sẵn có gọi thẳng trên mảng NumPy. Mô hình tách nền là BiRefNet_lite đã huấn luyện sẵn, chạy bằng ONNX Runtime trên CPU hoặc GPU; đề tài không huấn luyện mô hình mà tập trung vào tiền xử lý, hậu xử lý (tinh chỉnh viền, khử viền màu nền cũ), tối ưu tốc độ và đánh giá định lượng.

Bên cạnh chương trình, báo cáo so sánh: (1) mặt nạ của chương trình Rust với mô hình PyTorch gốc; (2) các biến thể của mô hình (bản ONNX chính thức, bản tự xuất lại, đầu vào 512, FP16); (3) cùng một chuỗi xử lý viết bằng Rust và bằng Python, cùng công cụ rembg; (4) CPU và GPU; (5) tăng tốc theo số luồng và bộ nhớ khi xử lý hàng trăm ảnh; (6) gọi lõi Rust từ Python có GIL và không GIL; (7) xử lý trong không gian sáng tuyến tính; (8) đọc ảnh RAW so với rawpy; và phân tích thời gian chạy bằng công cụ lấy mẫu samply.

Báo cáo gồm bốn chương: Chương 1 giới thiệu bài toán; Chương 2 trình bày cơ sở lý thuyết; Chương 3 mô tả quá trình xây dựng chương trình; Chương 4 trình bày kết quả thực nghiệm và đánh giá. Mọi số liệu được sinh lại được bằng kịch bản `scripts/experiments.sh` trong mã nguồn.

# CHƯƠNG 1. TỔNG QUAN VỀ BÀI TOÁN TÁCH NỀN ẢNH

## 1.1. Đặt vấn đề

Một bức ảnh chụp sản phẩm hay chân dung luôn gồm chủ thể mà người dùng quan tâm và phần nền xung quanh. Tách nền là tìm chính xác chủ thể để giữ lại, rồi xóa hoặc thay phần nền. Làm thủ công bằng công cụ chọn vùng của Photoshop mất từ vài phút tới hàng chục phút mỗi ảnh, nhất là với tóc, lông thú, vật mảnh hoặc trong suốt; một cửa hàng có hàng trăm ảnh sản phẩm không thể làm tay từng ảnh. Các dịch vụ tách nền trực tuyến giải quyết được tốc độ nhưng tính phí theo ảnh, giới hạn độ phân giải và buộc gửi ảnh lên máy chủ bên ngoài, điều nhiều doanh nghiệp không chấp nhận với ảnh chưa công bố. Các công cụ mã nguồn mở viết bằng Python (như rembg) chạy cục bộ được nhưng chậm với ảnh lớn và tốn nhiều bộ nhớ.

MatteForge-RS hướng tới một chương trình chạy cục bộ, xử lý được ảnh độ phân giải cao (12 - 45 MP) và cả lô ảnh trong một lượt, với phần lõi viết bằng Rust để tận dụng đa luồng thực sự (không có GIL), lệnh SIMD và việc quản lý bộ nhớ không cần bộ dọn rác.

## 1.2. Bài toán tách nền và phương trình ghép ảnh

Về bản chất, tách nền là bài toán phân đoạn ảnh (segmentation): với mỗi điểm ảnh, xác định nó thuộc chủ thể hay thuộc nền. Mô hình không cần biết chủ thể là "cái túi" hay "con mèo", chỉ cần biết đâu là vật nổi bật cần giữ. Bộ dữ liệu DIS5K [1] gọi đây là phân đoạn nhị phân độ chính xác cao (Dichotomous Image Segmentation - DIS), nhấn mạnh yêu cầu đúng tới chi tiết mảnh như dây, nan, lưới.

Ở vùng viền, một điểm ảnh thường là hỗn hợp của chủ thể và nền (sợi tóc mảnh hơn một điểm ảnh, viền bị nhòe do ống kính). Quan hệ này được mô tả bằng phương trình ghép ảnh của Porter và Duff [8]:

I = α·F + (1 − α)·B

trong đó I là màu quan sát được, F là màu thật của chủ thể, B là màu nền và α ∈ [0, 1] là độ phủ của chủ thể tại điểm đó. Kết quả của mô hình là bản đồ α (mặt nạ mềm). Khi ghép chủ thể lên nền mới B', màu đúng phải là α·F + (1 − α)·B'. Nếu dùng thẳng màu I thay cho F, vùng viền vẫn mang một phần màu nền cũ, tạo quầng sáng hoặc viền màu. Bước ước lượng lại F ở vùng viền được gọi là khử viền màu (color decontamination), trình bày ở mục 2.5.

## 1.3. Ứng dụng của tách nền

Bảng 1.1. Các nhóm nghiệp vụ và chức năng tương ứng của chương trình

| Nhóm nghiệp vụ | Tình huống | Chức năng của chương trình |
|---|---|---|
| Thương mại điện tử | Hàng trăm ảnh sản phẩm chụp nền lộn xộn, sàn yêu cầu nền trắng | Xử lý hàng loạt, xuất nền trắng hoặc trong suốt, tải về một tệp zip |
| Studio ảnh | Ảnh chân dung cần ghép nền mới, giữ chính xác sợi tóc | Mặt nạ mềm độ phân giải gốc, khử viền màu nền cũ |
| Ảnh thẻ, hồ sơ | Cần nền xanh hoặc trắng đồng màu | Chọn màu nền khi xuất ảnh |
| Marketing, in ấn | Cắt chủ thể để ghép poster, làm sticker | Xuất PNG trong suốt giữ nguyên độ phân giải |
| Chuẩn bị dữ liệu AI | Cần mặt nạ chủ thể cho nhiều ảnh | Xuất mặt nạ đen trắng hàng loạt |
| Doanh nghiệp quan tâm riêng tư | Ảnh chưa công bố, ảnh khách hàng | Xử lý trên máy nội bộ, không lưu ảnh, chỉ nghe ở 127.0.0.1 |

## 1.4. Các hướng tiếp cận

Các phương pháp tách nền có thể chia thành các nhóm trong Bảng 1.2. Phông xanh (chroma key) và các thuật toán tương tác như GrabCut [11] cần điều kiện chụp đặc biệt hoặc người dùng khoanh vùng. Các mạng phát hiện vật nổi bật như U²-Net [3] (mô hình mặc định của rembg) tự động hoàn toàn nhưng làm việc ở độ phân giải thấp (320×320), nên mặt nạ mất chi tiết khi phóng lên ảnh lớn. Nhóm mô hình DIS mới (IS-Net [1], BiRefNet [2]) được thiết kế cho đầu vào 1024×1024 và chi tiết mảnh. Các mô hình matting (MODNet [12]) cho kênh alpha mềm rất tốt nhưng chuyên cho chân dung người.

Bảng 1.2. So sánh các hướng tiếp cận tách nền

| Hướng tiếp cận | Tự động | Chi tiết viền | Phạm vi chủ thể | Nhận xét |
|---|---|---|---|---|
| Phông xanh (chroma key) | Có | Tốt | Mọi loại | Phải chụp trên phông đồng màu |
| GrabCut, chọn vùng tương tác | Không | Trung bình | Mọi loại | Người dùng phải khoanh vùng từng ảnh |
| Vật nổi bật độ phân giải thấp (U²-Net) | Có | Kém trên ảnh lớn | Mọi loại | Nhanh, mặt nạ 320×320 bị nhòe khi phóng to |
| Matting chân dung (MODNet) | Có | Rất tốt | Chủ yếu người | Không hợp với ảnh sản phẩm |
| Phân đoạn DIS độ phân giải cao (BiRefNet) | Có | Tốt, tới chi tiết mảnh | Mọi loại | Lựa chọn của đề tài; nặng hơn, cần tối ưu |

## 1.5. Phát biểu bài toán, mục tiêu và phạm vi

Đầu vào của chương trình là một hoặc nhiều ảnh JPEG, PNG, WebP hoặc ảnh RAW của máy ảnh (CR2, NEF, ARW, DNG…), độ phân giải tùy ý (tối đa 64 MP). Đầu ra là ảnh PNG đã tách nền (nền trong suốt hoặc màu tùy chọn) giữ nguyên độ phân giải gốc, hoặc mặt nạ đen trắng; với nhiều ảnh, kết quả được gói vào một tệp zip. Các thách thức chính:

- Ảnh lớn: một ảnh 16 MP có 48 triệu giá trị màu; mọi bước xử lý điểm ảnh phải nhanh và không làm bùng nổ bộ nhớ.
- Mô hình nặng: BiRefNet_lite có khoảng 44 triệu tham số và chạy trên ảnh 1024×1024; trên CPU một lần suy luận mất nhiều giây.
- Viền chủ thể: mặt nạ được dự đoán ở 1024×1024 rồi phóng lên kích thước gốc; vùng viền còn lẫn màu nền cũ.
- Tài nguyên hạn chế: chương trình phải chạy trên một máy tính xách tay (8 nhân, GPU 6 GB) mà không hết RAM khi xử lý hàng trăm ảnh.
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

Ngoài phạm vi: huấn luyện mô hình, tài khoản người dùng và lưu lịch sử. Mô tả gốc của đề tài (Project 9 trong danh sách đề tài) còn có các yêu cầu mà khung xây dựng xếp vào phần mở rộng; tất cả đã được làm thêm: thư viện Python chạy được trên Python không GIL (mục 3.8, 4.10), thu phóng trong không gian sáng tuyến tính (mục 2.4, 4.11), đọc ảnh RAW với bước nội suy màu song song (mục 3.3.1, 4.12) và phân tích thời gian chạy bằng samply (mục 4.13). Mô tả gốc cũng đặt hai chỉ tiêu riêng: bước thu phóng, ánh xạ màu và ghép alpha trên ảnh 16 MP nhanh hơn PIL ít nhất 10 lần; nhiều luồng Python (`ThreadPoolExecutor`) tăng tốc gần tuyến tính theo số lõi mà không làm trình thông dịch bật lại GIL. Mục 4.14 đối chiếu kết quả với cả hai bộ chỉ tiêu.

# CHƯƠNG 2. CƠ SỞ LÝ THUYẾT

## 2.1. Các thước đo đánh giá mặt nạ

Cho mặt nạ dự đoán P và mặt nạ chuẩn G (nhãn do người gán), cùng kích thước N điểm ảnh, giá trị chuẩn hóa về [0, 1]. Đề tài dùng bốn thước đo phổ biến của các bài báo về DIS và phát hiện vật nổi bật [1, 2, 10]. Tỷ số giao trên hợp (IoU) đo mức trùng khớp sau khi nhị phân hóa hai mặt nạ ở ngưỡng 0,5; sai số tuyệt đối trung bình (MAE) đo trực tiếp trên mặt nạ mềm, nên phản ánh cả độ mềm của viền:

IoU = |P ∩ G| / |P ∪ G|,     MAE = (1 / N) · Σᵢ |Pᵢ − Gᵢ|

Với một ngưỡng t, các điểm có Pᵢ ≥ t được coi là chủ thể; Precision là tỷ lệ điểm dự đoán là chủ thể mà đúng, Recall là tỷ lệ điểm chủ thể được tìm thấy. Độ đo F_β kết hợp hai đại lượng, với β² = 0,3 để coi trọng Precision hơn như các bài báo gốc [10]:

F_β = (1 + β²) · Precision · Recall / (β² · Precision + Recall)

maxF là giá trị F_β lớn nhất khi quét ngưỡng t từ 0 đến 255, sau khi lấy trung bình đường cong F_β của mọi ảnh. Chương trình tính cả đường cong trong một lần duyệt bằng hai biểu đồ tần suất 256 ô, cộng dồn từ ngưỡng cao xuống thấp. IoU, F_β và maxF càng gần 1 càng tốt; MAE càng gần 0 càng tốt.

## 2.2. Mô hình BiRefNet

BiRefNet (Bilateral Reference Network) do Zheng và cộng sự công bố năm 2024 [2] là mô hình phân đoạn nhị phân độ phân giải cao, đạt kết quả hàng đầu trên DIS5K. Mô hình gồm hai khối chính:

- Khối định vị (Localization Module): mạng xương sống Swin Transformer [4] trích đặc trưng nhiều tầng từ ảnh 1024×1024; đặc trưng ở tầng sâu cho biết chủ thể nằm ở đâu.
- Khối tái tạo (Reconstruction Module): bộ giải mã đi ngược từ tầng sâu lên tầng nông để khôi phục chi tiết, với tham chiếu hai chiều (bilateral reference): tham chiếu vào trong đưa các mảnh ảnh gốc độ phân giải cao vào từng tầng giải mã; tham chiếu ra ngoài dùng bản đồ gradient của ảnh làm tín hiệu giám sát phụ, hướng sự chú ý vào vùng nhiều chi tiết.

Mỗi khối giải mã dùng một khối ASPP [9] với tích chập biến dạng (deformable convolution [5, 6]) để gộp ngữ cảnh ở nhiều phạm vi. BiRefNet_lite là bản nhẹ dùng Swin-T thay cho Swin-L, khoảng 44 triệu tham số, tệp ONNX FP32 khoảng 180 MB; trọng số được phát hành theo giấy phép MIT [19].

## 2.3. Tích chập biến dạng và cách biểu diễn trong ONNX

Tích chập thường lấy mẫu trên một lưới cố định quanh mỗi điểm p (ví dụ 3×3). Tích chập biến dạng (phiên bản 2 [6]) cho mạng tự học thêm độ lệch Δpₖ và hệ số điều biến mₖ cho từng vị trí lấy mẫu:

y(p) = Σₖ wₖ · x(p + pₖ + Δpₖ) · mₖ

Vì p + pₖ + Δpₖ là tọa độ thực, giá trị x tại đó được lấy bằng nội suy song tuyến tính từ bốn điểm lân cận. ONNX (opset 17) không có toán tử tích chập biến dạng; bản ONNX chính thức của BiRefNet_lite biểu diễn nó bằng một chuỗi dài các phép Gather, Mul, Sum trên các tensor trung gian rất lớn, khiến ONNX Runtime phải cấp phát nhiều khối bộ nhớ cỡ gần 1 GB. Đề tài viết lại phép toán này trước khi xuất ONNX: mọi điểm lấy mẫu được gom thành một lưới tọa độ và lấy mẫu một lần bằng toán tử GridSample (nội suy song tuyến tính như Spatial Transformer [20]), nhân với mₖ, rồi đưa về một phép nhân ma trận với trọng số wₖ. Đồ thị ngắn hơn và dùng toán tử GridSample đã được tối ưu sẵn trên cả CPU và GPU (mục 3.2).

## 2.4. Thu phóng ảnh và không gian sáng tuyến tính

Thu nhỏ ảnh 16 MP về 1024×1024 không thể chỉ lấy điểm gần nhất (gây răng cưa) mà phải tính mỗi điểm đích là trung bình có trọng số của các điểm nguồn trong một cửa sổ. Thư viện fast_image_resize dùng bộ lọc tích chập tách được (lọc theo hàng rồi theo cột, cửa sổ giãn theo tỷ lệ thu nhỏ, bộ lọc song tuyến tính), với vòng lặp viết riêng cho từng tập lệnh SIMD (SSE4.1, AVX2, NEON) nên một lệnh xử lý cùng lúc 16 - 32 giá trị. Mặt nạ 1024×1024 cũng được phóng về kích thước gốc bằng cùng bộ lọc.

Giá trị điểm ảnh trong tệp JPEG, PNG thông thường thuộc không gian sRGB, đã được mã hóa gamma: giá trị 128 chỉ bằng khoảng 21,6% cường độ sáng của 255. Chuẩn sRGB (IEC 61966-2-1 [28]) cho công thức đổi giá trị V ∈ [0, 1] sang cường độ sáng tuyến tính L:

L = V / 12,92 nếu V ≤ 0,04045;     L = ((V + 0,055) / 1,055)^2,4 nếu ngược lại

Thu phóng và ghép ảnh đều mô tả việc trộn ánh sáng, nên đúng về vật lý khi làm trên L chứ không phải trên V; làm trên V khiến sọc đen trắng xen kẽ thu về 128 thay vì 188 và viền chủ thể bị tối khi ghép lên nền sáng. Chương trình có chế độ tuyến tính (tùy chọn `--linear`, tham số `linear=True` của thư viện Python): ảnh được đổi sang cường độ tuyến tính 16 bit bằng bảng tra 256 phần tử, thu phóng trên số nguyên 16 bit (vẫn dùng SIMD), rồi đổi lại sRGB bằng bảng tra 65.536 phần tử (64 KB, nằm gọn trong bộ nhớ đệm L2); bước ghép và khử viền màu cũng tính trên cường độ tuyến tính. Bộ đổi gamma sẵn có của fast_image_resize (PixelComponentMapper) chạy một luồng và dựng lại bảng tra ở mỗi lần gọi, nên đề tài tự viết phần đổi gamma song song theo hàng.

## 2.5. Ghép kênh alpha và khử viền màu

Sau khi phóng, mặt nạ được tinh chỉnh bằng một bảng tra 256 phần tử: α ≤ 8 thành 0, α ≥ 247 thành 255, khoảng giữa được kéo giãn tuyến tính. Bước này xóa lớp "sương" mờ mà mô hình để lại trên nền và trong lòng chủ thể nhưng giữ độ chuyển mềm của tóc.

Khử viền màu cần ước lượng màu chủ thể F ở vùng viền từ phương trình ghép ảnh (mục 1.2). Đề tài dùng phương pháp blur fusion của Forte và Pitié [7]: màu chủ thể và màu nền gần mỗi điểm được ước lượng bằng trung bình cục bộ có trọng số α và (1 − α), rồi F được hiệu chỉnh để phương trình ghép ảnh thỏa mãn tại điểm đó:

F̂ = blur(F·α) / blur(α),     B̂ = blur(B·(1 − α)) / blur(1 − α)

F ← F̂ + α · (I − α·F̂ − (1 − α)·B̂)

Phép lặp được chạy hai lần: lần đầu với bán kính lớn (cạnh ảnh / 40) để "kéo" màu từ sâu trong chủ thể ra viền, lần sau với bán kính nhỏ (cạnh ảnh / 600) để giữ chi tiết. Bộ lọc blur là bộ lọc trung bình hộp tách được, tính bằng tổng trượt nên chi phí mỗi điểm không phụ thuộc bán kính; vì blur(1 − α) = 1 − blur(α), α chỉ cần lọc một lần cho mỗi bán kính. Cách tổ chức các phép lọc này trong bộ nhớ quyết định tốc độ nhiều hơn số phép tính (mục 3.3.4).

## 2.6. Rust và hệ sinh thái dùng trong đề tài

Rust là ngôn ngữ biên dịch không dùng bộ dọn rác; quy tắc sở hữu và mượn được trình biên dịch kiểm tra, nên chương trình không có lỗi truy cập bộ nhớ sai hay tranh chấp dữ liệu giữa các luồng mà vẫn chạy nhanh như C++ [22]. Với bài toán này, điều đó cho phép xử lý song song thực sự trên mọi nhân CPU (rayon chia vòng lặp theo dữ liệu), vòng lặp trên điểm ảnh được tự vector hóa, và bộ nhớ được giải phóng ngay khi biến ra khỏi phạm vi nên RAM không tăng dần khi xử lý hàng trăm ảnh. Mô hình chạy qua ONNX Runtime [13] bằng crate ort [14], với phần chạy (Execution Provider) cho CPU hoặc GPU (CUDA).

# CHƯƠNG 3. XÂY DỰNG CHƯƠNG TRÌNH

## 3.1. Kiến trúc chương trình và công nghệ sử dụng

Chương trình là một workspace Cargo gồm bốn crate (Hình 3.1). Crate `core` chứa toàn bộ xử lý ảnh và suy luận, tách khỏi phần web để kiểm thử và đo riêng. Crate `server` là máy chủ web axum [18]: nhận tệp, gọi `core`, trả PNG hoặc zip và phục vụ giao diện được nhúng vào tệp thực thi. Crate `cli` là chương trình dòng lệnh cho cùng chức năng, cộng các lệnh đánh giá và đo hiệu năng. Crate `py` là thư viện Python (PyO3) gọi thẳng `core` trên mảng NumPy (mục 3.8). Ngoài thư viện này, Python chỉ dùng ở các công cụ phụ trợ: xuất mô hình ONNX, tạo mặt nạ tham chiếu bằng PyTorch, bản Python để so sánh và vẽ biểu đồ.

![Hình 3.1. Kiến trúc tổng thể của MatteForge-RS](figures/architecture.png)

Bảng 3.1. Các công nghệ chính và vai trò trong chương trình

| Thành phần | Công nghệ | Vai trò |
|---|---|---|
| Lõi xử lý ảnh | Rust 1.100, image 0.25, fast_image_resize 6.2, ndarray 0.17, rayon 1.12 | Giải mã, xoay EXIF, thu phóng SIMD, tensor, hậu xử lý song song |
| Suy luận | ort 2.0 (ONNX Runtime 1.31 trên CPU; 1.18.1 CUDA 11.8 trên GPU) | Chạy BiRefNet_lite, tự chọn GPU hoặc CPU |
| Máy chủ web | axum 0.8, tokio 1.54, tower-http, rust-embed | API REST, giới hạn tải lên, nhúng giao diện vào tệp thực thi |
| Dòng lệnh | clap 4.6, zip 9 | Xử lý thư mục, đánh giá mặt nạ, đo tăng tốc |
| Thư viện Python | PyO3 0.30, rust-numpy 0.30, maturin 1.17 | Gọi lõi Rust trên mảng NumPy, nhả GIL, chạy được trên Python không GIL |
| Ảnh RAW | rawloader 0.37 (LGPL-2.1) | Đọc dữ liệu cảm biến; phần hiện ảnh do đề tài tự viết |
| Giao diện | React 19, Vite, TailwindCSS 4, TypeScript | Kéo thả, so sánh trước/sau, chọn nền và mô hình |
| Công cụ Python | PyTorch 2.16, onnxruntime, Pillow, NumPy | Xuất ONNX, mặt nạ tham chiếu, bản so sánh, biểu đồ |
| Kiểm thử, đo | cargo test, criterion, samply, vitest, pytest, cargo-audit, cargo-deny | Test, đo hiệu năng, lấy mẫu thời gian chạy, kiểm tra chuỗi cung ứng |

Toàn bộ chương trình được xây dựng và chạy trong WSL 2 (Ubuntu) trên Windows 11, vì tính năng Smart App Control của máy thực nghiệm chặn mọi tệp thực thi tự biên dịch chưa có chữ ký số; giao diện vẫn mở bằng trình duyệt trên Windows qua http://localhost:8080.

## 3.2. Chuẩn bị mô hình

Mô hình BiRefNet_lite được tải từ kho Hugging Face ZhengPeng7/BiRefNet_lite (giấy phép MIT). Đề tài thử cả bản ONNX chính thức của tác giả lẫn bản tự xuất từ PyTorch, và chọn tự xuất vì bản chính thức chạy chậm, tốn nhiều bộ nhớ và không chạy được trên GPU 6 GB (mục 4.4). Công cụ `tools/birefnet_torch.py` thay hàm `deform_conv2d` của torchvision bằng cài đặt dùng `grid_sample` và phép nhân ma trận (mục 2.3), kiểm tra cài đặt mới trùng với torchvision trên nhiều kích thước nhân và bước, rồi xuất ONNX opset 17 với đầu vào 1×3×1024×1024. Chạy cùng một ảnh qua ONNX Runtime và PyTorch cho chênh lệch xác suất lớn nhất chỉ 1,3·10⁻⁸. Từ mô hình này đề tài tạo thêm bản đầu vào 512×512 và bản FP16 (`tools/convert_fp16.py`, giữ đầu vào, đầu ra và các phép lấy mẫu tọa độ ở FP32).

## 3.3. Chuỗi xử lý một ảnh

Thuật toán 3.1 tóm tắt chuỗi xử lý trong hàm `process_with` của crate `core`; các mục con giải thích từng bước.

```
Thuật toán 3.1. Tách nền một ảnh (crates/core/src/pipeline.rs)
Đầu vào: dữ liệu tệp ảnh; tùy chọn nền (trong suốt hoặc màu), kiểu đầu ra (ảnh hoặc mặt nạ)
1. I ← giải mã (nhận dạng định dạng theo nội dung tệp; ảnh RAW được hiện thành sRGB),
       kiểm tra số điểm ảnh ≤ 64 MP, xoay theo EXIF, ảnh có alpha được trải lên nền trắng
2. X ← thu nhỏ I về 1024×1024 (SIMD; trên cường độ tuyến tính nếu chọn --linear),
       chuẩn hóa theo trung bình và độ lệch chuẩn ImageNet, tensor 1×3×1024×1024
3. M ← BiRefNet_lite(X)            // ONNX Runtime, GPU nếu có, ngược lại CPU
       nếu M là logit: M ← sigmoid(M); M ← làm tròn về 0..255
4. α ← phóng M về kích thước của I; tinh chỉnh α bằng bảng tra (8 → 0, 247 → 255)
5. nếu đầu ra là mặt nạ: kết quả ← α
   ngược lại: F ← khử viền màu(I, α) với bán kính cạnh/40 rồi cạnh/600
             kết quả ← RGBA(F, α) hoặc F·α + màu_nền·(1 − α)
6. mã hóa PNG (nén nhanh), trả về kèm thời gian từng bước
```

### 3.3.1. Giải mã và kiểm tra đầu vào

Định dạng được nhận dạng từ nội dung tệp chứ không theo đuôi tên tệp, nên tệp PNG bị đổi tên thành .jpg vẫn đọc được, còn tệp giả mạo bị từ chối với mã lỗi 422. Trước khi giải mã, chương trình đọc kích thước trong phần đầu tệp và từ chối ảnh vượt 64 MP (mã 413), đồng thời giới hạn bộ nhớ cấp phát của bộ giải mã ở 1 GB, nên một tệp nhỏ khai báo kích thước khổng lồ không thể làm cạn RAM. Hướng xoay EXIF được áp dụng ngay sau giải mã.

Tệp không thuộc các định dạng thông thường được thử đọc như ảnh RAW bằng thư viện rawloader [29] (CR2, NEF, ARW, DNG, PEF, ORF, RW2, RAF…). rawloader chỉ trả về dữ liệu cảm biến (mỗi điểm một giá trị theo lưới lọc màu CFA) cùng thông số của máy ảnh; phần hiện ảnh do đề tài tự viết, chạy song song theo từng dải 32 hàng gồm bốn bước: (1) trừ mức đen, chia cho khoảng tới mức trắng, nhân hệ số cân bằng trắng của máy ảnh và cắt ở 1; (2) nội suy màu (demosaic): mỗi màu còn thiếu là trung bình các điểm cùng màu trong cửa sổ 3×3, tức nội suy song tuyến tính với lưới Bayer nhưng không giả định kiểu lưới; (3) đổi sang sRGB tuyến tính bằng ma trận 3×3 là nghịch đảo giả của ma trận màu của máy ảnh (`xyz_to_cam`) nhân ma trận sRGB → XYZ, hàng được chuẩn hóa để trắng vẫn là trắng; (4) mã hóa gamma bằng bảng tra (mục 2.4) và xoay theo hướng ghi trong tệp. rawloader có thể panic khi gặp tệp hỏng; mọi lời gọi được bọc trong `catch_unwind` để chuyển thành lỗi 422 thông thường. Vì rawloader dùng giấy phép LGPL-2.1, chức năng này nằm sau feature `raw` của Cargo: bản build tắt feature không chứa mã LGPL nào, và `cargo deny` chỉ cho phép ngoại lệ giấy phép này với đúng crate rawloader.

### 3.3.2. Tiền xử lý

Ảnh được thu nhỏ trực tiếp về 1024×1024 (kéo giãn, không giữ tỷ lệ), đúng như cách BiRefNet được huấn luyện. Bước chuẩn hóa được gộp thành một phép nhân và một phép cộng cho mỗi giá trị, với hệ số tính sẵn cho từng kênh, và ghi thẳng vào ba mặt phẳng của tensor NCHW.

### 3.3.3. Suy luận trên CPU và GPU

Mô hình được nạp một lần khi khởi động và dùng chung cho mọi yêu cầu. Khi được yêu cầu dùng GPU, chương trình thử tạo phiên chạy với CUDA; nếu thất bại thì tự chuyển sang CPU và ghi cảnh báo. Trên CPU, chương trình tắt vùng nhớ đệm (arena) của ONNX Runtime: tốc độ gần như không đổi nhưng RAM đỉnh giảm khoảng 1 GB.

GPU của máy thực nghiệm (RTX 3060 Laptop, driver 517.48) chỉ hỗ trợ tới CUDA 11.7, trong khi ONNX Runtime 1.31 đi kèm ort cần CUDA 13. Thay vì cập nhật driver, đề tài bật chế độ `load-dynamic` của ort: tệp thực thi nạp ONNX Runtime lúc chạy từ biến `ORT_DYLIB_PATH`, nên dùng được bản chính thức 1.18.1 cho CUDA 11.8 kèm cuDNN 8.9, chạy được trên driver 517. Bộ nhớ GPU được cấp phát theo đúng kích thước yêu cầu để vừa với 6 GB; vì bản FP32 vẫn chiếm gần hết 6 GB, khi chạy GPU chương trình mặc định dùng bản FP16 (mục 4.4).

### 3.3.4. Hậu xử lý và mã hóa kết quả

Mặt nạ được phóng về kích thước gốc và tinh chỉnh bằng bảng tra (mục 2.5). Khử viền màu là bước tốn thời gian nhất của hậu xử lý. Phiên bản đầu làm đúng theo công thức: lọc từng kênh, theo hàng rồi theo cột, mỗi phép ghi ra một mặt phẳng số thực cỡ cả ảnh; mỗi điểm ảnh bị đọc ghi khoảng 600 byte qua RAM, nên bước này bị giới hạn bởi băng thông bộ nhớ và hầu như không nhanh thêm khi tăng số luồng (mục 4.7).

Phiên bản hiện tại gộp mỗi lượt (một bán kính) thành một lần quét ảnh. Ảnh được chia thành các dải dọc, mỗi luồng rayon một dải; trong dải, chương trình đi từ trên xuống và giữ tổng trượt theo cột của 7 đại lượng (F·α ba kênh, B·(1 − α) ba kênh và α). Khi một hàng vào cửa sổ dọc, trung bình theo hàng của nó được tính ngay bằng tổng tiền tố (prefix sum); khi một hàng rời cửa sổ, trung bình của nó được tính lại thay vì lưu, vì tính lại trong bộ nhớ đệm rẻ hơn đọc từ RAM. Phép chia và công thức hiệu chỉnh F nằm trong cùng vòng lặp; các tổng dùng số thực 64 bit. Kết quả lượt đầu (6 số thực mỗi điểm) được giữ trong các dải và lượt hai đọc thẳng từ đó. Lưu lượng bộ nhớ giảm còn khoảng 100 byte mỗi điểm ảnh; bước khử viền trên ảnh 16 MP nhanh hơn 6,2 lần (mục 4.6). Một test so kết quả với cách tính trực tiếp trên ảnh nhiễu ngẫu nhiên, với 1 và 4 luồng: chênh lệch không quá 1 mức màu.

Phép ghép RGBA và ghép lên nền màu chạy song song theo hàng; phép chia cho 255 được thay bằng phép dịch bit tương đương để trình biên dịch tự vector hóa. Kết quả được mã hóa PNG với mức nén nhanh (tệp lớn hơn 10 - 20% nhưng nhanh hơn nhiều lần); thời gian từng bước được trả về trong tiêu đề HTTP `x-matteforge-timings`.

## 3.4. Xử lý hàng loạt và giới hạn bộ nhớ

Hàm `process_batch` xử lý nhiều ảnh song song nhưng giới hạn số ảnh đang xử lý cùng lúc (mặc định một nửa số luồng CPU, tối đa 4), vì mỗi ảnh lớn chiếm vài trăm MB và số ảnh đồng thời quyết định RAM đỉnh; dòng lệnh đọc tệp theo từng nhóm nhỏ thay vì nạp cả thư mục. Giới hạn này được giữ bằng đúng chừng ấy luồng thường lần lượt lấy ảnh trong hàng đợi, còn các bước bên trong mỗi ảnh vẫn dùng bể luồng rayon chung với mọi nhân CPU. Phiên bản đầu dùng một bể rayon nhỏ cho cả lô, khiến các bước song song bên trong mỗi ảnh chỉ chạy trên một hai luồng (mục 4.6). Ở máy chủ, một semaphore với số giấy phép bằng số ảnh đồng thời được dùng chung cho mọi yêu cầu, nên hai người cùng gửi lô ảnh không làm RAM tăng gấp đôi. Ảnh lỗi không làm hỏng cả lô: các ảnh còn lại vẫn được trả về trong tệp zip, lỗi được ghi vào tệp `loi.txt`.

## 3.5. Máy chủ web và API

Máy chủ chỉ nghe ở địa chỉ 127.0.0.1 theo mặc định và xử lý ảnh hoàn toàn trong bộ nhớ, nên ảnh không rời khỏi máy và không bị ghi xuống đĩa. Các API `/api/remove`, `/api/mask` và `/api/batch` nhận ảnh dạng multipart và trả PNG hoặc tệp zip; `/api/health` cho biết mô hình và thiết bị đang dùng (danh sách đầy đủ ở Bảng PL.1, Phụ lục). Mỗi lỗi được trả về với mã HTTP phù hợp và thông báo tiếng Việt dạng JSON: tham số sai (400), tệp quá lớn (413), tệp hỏng hoặc không phải ảnh (422), mô hình chưa nạp (503). API nhận cả tệp RAW. Người dùng có thể chọn mô hình "Chất lượng cao" (đầu vào 1024) hoặc "Nhanh" (đầu vào 512); vì GPU 6 GB và RAM 8 GB không đủ giữ cả hai, máy chủ chỉ giữ một mô hình và giải phóng mô hình cũ trước khi nạp mô hình mới.

## 3.6. Giao diện chương trình

Giao diện web gồm hai trang (Hình 3.2, Hình 3.3). Trang "Một ảnh" cho phép kéo thả ảnh, xem kết quả bằng thanh trượt so sánh trước và sau trên nền ô bàn cờ, chọn nền trong suốt, trắng, đen hoặc màu bất kỳ (chỉ áp dụng khi tải về nên đổi màu không phải tách nền lại), tải ảnh kết quả hoặc mặt nạ. Trang "Hàng loạt" nhận nhiều ảnh, cho chọn nền, kiểu đầu ra và mô hình, hiển thị tiến độ và thời gian ước tính, rồi tải về một tệp zip. Góc trên hiển thị mô hình đã nạp và thiết bị đang dùng.

![Hình 3.2. Trang tách nền một ảnh với thanh trượt so sánh trước và sau](../report/figures/ui_single.png)

![Hình 3.3. Trang xử lý hàng loạt](../report/figures/ui_batch.png)

## 3.7. Chương trình dòng lệnh

Lệnh `matteforge run <thư mục vào> <thư mục ra>` xử lý cả thư mục ảnh, kể cả tệp RAW (tùy chọn `--bg`, `--mask`, `--jobs`, `--gpu`, `--model`, `--linear`, `--csv` để ghi thời gian từng ảnh). Lệnh `matteforge eval` tính IoU, MAE, F_β và maxF của một thư mục mặt nạ so với nhãn; lệnh `matteforge scaling` đo thông lượng các bước Rust theo số luồng, với mô hình được thay bằng một phép phân ngưỡng rẻ; lệnh `matteforge info` in trạng thái mô hình và thiết bị. Bản CPU là một tệp thực thi 37 MB đã liên kết sẵn ONNX Runtime, chỉ cần các thư viện hệ thống và tệp mô hình.

## 3.8. Thư viện Python

Mô tả gốc của đề tài nhấn mạnh việc dùng Rust để tăng tốc phần nút thắt của các hệ thống Python sẵn có mà không phải viết lại cả hệ thống. Crate `py` đóng gói lõi xử lý thành mô-đun Python `matteforge` bằng PyO3 [23] và rust-numpy [24], build thành tệp wheel bằng maturin [25]; Bảng 3.2 liệt kê các hàm.

Bảng 3.2. Các hàm của thư viện Python

| Hàm | Đầu vào | Đầu ra |
|---|---|---|
| `Engine(model, *, gpu, input_size, decontaminate, threads, linear)` | Đường dẫn mô hình ONNX | Đối tượng giữ mô hình đã nạp, dùng chung được cho nhiều luồng |
| `Engine.remove(image, background)`, `Engine.alpha(image)` | Ảnh (H, W, 3) uint8 | Ảnh RGBA hoặc RGB trên màu nền; mặt nạ (H, W) |
| `resize`, `upscale_alpha`, `decontaminate`, `compose`, `postprocess` | Ảnh, mặt nạ; `linear=True` | Từng bước của chuỗi xử lý, không cần mô hình |
| `decode(data, *, max_megapixels=64)`, `supports_raw()` | Nội dung tệp JPEG, PNG, WebP, RAW | Ảnh (H, W, 3) đã xoay theo EXIF |
| `set_parallel(enabled)` | Có / không | Bật tắt việc chia một lời gọi ra mọi nhân CPU |

Ba điểm thiết kế quyết định hiệu năng khi gọi từ Python:

- Không sao chép dữ liệu ảnh qua ranh giới hai ngôn ngữ: các hàm của `core` được viết tổng quát theo vùng nhớ điểm ảnh, nên mảng NumPy liền mạch được Rust đọc tại chỗ, và vùng nhớ Rust cấp cho kết quả được giao luôn cho mảng NumPy trả về. Test kiểm tra điều này bằng cách so địa chỉ vùng nhớ.
- Nhả GIL trong lúc tính: mọi hàm gọi `Python::detach` trước khi xử lý, nên nhiều luồng `ThreadPoolExecutor` chạy thực sự song song. Khi chương trình đã tự chia ảnh cho nhiều luồng, `set_parallel(False)` cho mỗi lời gọi chạy trên một lõi riêng thay vì cùng tranh bể luồng chung.
- Chạy được trên Python không GIL: CPython bản "free-threaded" (PEP 703 [26]) sẽ bật lại GIL nếu nạp một mô-đun không khai báo an toàn. Mô-đun `matteforge` khai báo `gil_used = false`, vì trình biên dịch Rust đã bảo đảm các kiểu dùng chung giữa luồng là `Send` và `Sync`. Thư viện được build theo ABI ổn định: wheel `abi3` cho CPython có GIL từ 3.10 và wheel `abi3t` (PEP 803 [27]) cho CPython từ 3.15, kể cả bản không GIL.

## 3.9. Kiểm thử và an toàn

Chương trình có 85 test tự động (chi tiết ở Bảng PL.2, Phụ lục): 40 test đơn vị của lõi xử lý (tensor, bảng tra, ghép ảnh so với công thức, khử viền một lần quét so với cách tính trực tiếp, chế độ tuyến tính, các thước đo, trường hợp biên như ảnh xoay EXIF, ảnh 1×1, tệp hỏng, tệp RAW rác), 9 test API, 4 test chất lượng cần mô hình (mặt nạ Rust so với PyTorch: IoU ≥ 0,99 và MAE ≤ 0,005), 8 test giao diện và 24 test của thư viện Python chạy trên cả CPython 3.14 và 3.15t. Các test cần mô hình hoặc ảnh DIS5K tự bỏ qua khi máy không có tệp, nên vẫn chạy được trên máy chủ CI. Mỗi lần đẩy mã lên GitHub, GitHub Actions chạy `cargo fmt`, `cargo clippy` (coi cảnh báo là lỗi), toàn bộ test, `cargo audit` (tra cơ sở dữ liệu lỗ hổng RustSec), `cargo deny` (giấy phép và nguồn của mọi thư viện phụ thuộc), build giao diện, và build thư viện Python rồi chạy pytest.

# CHƯƠNG 4. THỰC NGHIỆM VÀ ĐÁNH GIÁ

Chương này trả lời các câu hỏi đặt ra ở Bảng 1.3: mặt nạ có sát bản PyTorch gốc không, chất lượng trên bộ dữ liệu chuẩn ra sao, nên dùng biến thể mô hình nào, Rust nhanh hơn Python bao nhiêu, GPU giúp được gì, chương trình tăng tốc thế nào theo số luồng và RAM có ổn định khi xử lý hàng trăm ảnh không; sau đó là các phần của mô tả gốc: thư viện Python, không gian sáng tuyến tính, ảnh RAW và hồ sơ samply. Mỗi so sánh dùng cùng một tập ảnh cho mọi cách chạy; số liệu do kịch bản `scripts/experiments.sh` sinh ra và lưu ở thư mục `docs/results`.

## 4.1. Môi trường và dữ liệu thực nghiệm

Bảng 4.1. Môi trường thực nghiệm

| Thành phần | Cấu hình |
|---|---|
| CPU | AMD Ryzen 7 5800H, 8 nhân 16 luồng |
| GPU | NVIDIA GeForce RTX 3060 Laptop, 6 GB, driver 517.48 (tối đa CUDA 11.7) |
| RAM | 16 GB; WSL 2 được cấp 7,4 GB |
| Hệ điều hành | Windows 11; chương trình chạy trong Ubuntu 26.04 (WSL 2) |
| Rust | rustc 1.100.1, bản release (opt-level 3, thin LTO, codegen-units = 1) |
| ONNX Runtime | 1.31 (CPU, liên kết sẵn trong ort 2.0.0-rc.15); 1.18.1 bản CUDA 11.8 + cuDNN 8.9 (GPU, nạp lúc chạy) |
| Python (để so sánh) | Python 3.14.4, NumPy 2.5.5, Pillow 13.0.0, onnxruntime 1.32.0, rembg 2.0.98 |
| PyTorch (tham chiếu) | torch 2.16.0 bản CPU, transformers, mô hình ZhengPeng7/BiRefNet_lite |

Dữ liệu là bộ DIS5K [1]: tập kiểm định DIS-VD (470 ảnh) và bốn tập kiểm tra DIS-TE1 đến DIS-TE4 (mỗi tập 500 ảnh, độ phức tạp hình dạng tăng dần từ TE1 đến TE4), ảnh chụp thật phần lớn từ 2 đến 16 MP, mỗi ảnh có mặt nạ do người vẽ tay. Tập DIS-TR không dùng vì mô hình đã được huấn luyện trên đó. Các tập con luôn là những ảnh đầu tiên theo thứ tự tên tệp (Bảng 4.2).

Bảng 4.2. Dữ liệu dùng trong từng thí nghiệm

| Thí nghiệm | Dữ liệu | Số ảnh |
|---|---|---|
| Độ trung thực so với PyTorch (4.2) | 30 ảnh đầu của DIS-VD | 30 |
| Chất lượng trên DIS-TE (4.3) | Toàn bộ DIS-TE1..4 | 2.000 |
| Biến thể mô hình (4.4) | 100 ảnh đầu mỗi tập DIS-TE (bản ONNX chính thức: 25 ảnh) | 400 (100) |
| Thời gian cả chuỗi, CPU và GPU (4.5, 4.6) | 20 ảnh đầu của DIS-VD, trung bình 5 MP | 20 |
| Từng bước xử lý (4.5, 4.10) | Ảnh tổng hợp 4896×3264 (16 MP) | 1 |
| Số luồng (4.7) | 16 ảnh DIS-VD (102 MP); 5 ảnh cho suy luận | 16 / 5 |
| RAM khi chạy dài (4.8) | Ảnh thứ 101 đến 150 của mỗi tập DIS-TE | 200 |
| Không gian sáng tuyến tính (4.11) | Toàn bộ DIS-VD | 470 |
| Ảnh RAW (4.12) | Bốn tệp RAW mẫu (Canon, Sony, Pentax, Nikon) từ raw.pixls.us [30], CC0, 16 - 24 MP | 4 |

Các chỉ số (mục 2.1) được tính bằng lệnh `matteforge eval`: IoU và F_β tại ngưỡng 128, MAE trên toàn ảnh, maxF theo 256 ngưỡng với β² = 0,3 [10]. Thời gian lấy trung vị trên các ảnh; với GPU, ảnh đầu tiên bị loại vì gồm thời gian khởi động cuDNN. RAM là RSS của tiến trình, đọc từ `/proc/<pid>/status` hai lần mỗi giây.

## 4.2. Độ trung thực so với mô hình PyTorch gốc

Cùng 30 ảnh được chạy qua mô hình PyTorch gốc (tham chiếu), bản Python dùng onnxruntime, rembg và chương trình Rust trên CPU và GPU, rồi so mặt nạ của từng cách với mặt nạ PyTorch và với nhãn.

Bảng 4.3. Độ trung thực so với PyTorch gốc (30 ảnh DIS-VD, mô hình tự xuất 1024)

| Cách chạy | IoU so với PyTorch | MAE so với PyTorch | IoU so với nhãn | MAE so với nhãn | maxF so với nhãn |
|---|---|---|---|---|---|
| PyTorch gốc (tham chiếu) | 1 | 0 | 0,7871 | 0,0511 | 0,8697 |
| Python + onnxruntime | 1,0000 | 0,0007 | 0,7871 | 0,0508 | 0,8697 |
| rembg 2.0 (cùng mô hình) | 0,9849 | 0,0036 | 0,7862 | 0,0517 | 0,8699 |
| MatteForge-RS, CPU | 0,9897 | 0,0027 | **0,7904** | **0,0492** | **0,8727** |
| MatteForge-RS, GPU | 0,9898 | 0,0026 | 0,7903 | 0,0492 | 0,8726 |

Bản Python khớp PyTorch gần như tuyệt đối vì dùng đúng phép thu phóng của Pillow, xác nhận tệp ONNX tự xuất tương đương mô hình gốc. Chương trình Rust đạt IoU trung bình 0,990 so với PyTorch (trung vị 0,996; 26/30 ảnh từ 0,99 trở lên). Chênh lệch đến từ bộ lọc thu phóng của fast_image_resize [15] làm tròn khác Pillow một chút: phần lớn ảnh chỉ khác vài điểm ảnh viền, riêng ảnh khó (một chiếc nhẫn kim loại phản chiếu nền, IoU 0,84) mô hình nhạy với thay đổi nhỏ ở đầu vào. Khác biệt này không làm giảm chất lượng: so với nhãn, bản Rust còn nhỉnh hơn PyTorch ở cả ba chỉ số; CPU và GPU gần như trùng nhau. rembg lệch nhiều hơn vì thu phóng bằng Lanczos và chuẩn hóa ảnh, xác suất theo cách riêng [17]. IoU so với nhãn ở đây (0,79) thấp hơn trên DIS-TE vì 30 ảnh đầu DIS-VD có nhiều vật mảnh như dây, khung xe, trang sức; đây là mẫu để so các cách chạy chứ không để đánh giá mô hình.

## 4.3. Chất lượng trên toàn bộ DIS-TE

Bảng 4.4. Chất lượng mặt nạ trên toàn bộ DIS-TE (GPU, FP16)

| Tập | Số ảnh | IoU | MAE | F_β tại 0,5 | maxF |
|---|---|---|---|---|---|
| DIS-TE1 | 500 | 0,9307 | 0,0061 | 0,9621 | 0,9661 |
| DIS-TE2 | 499 | 0,9307 | 0,0091 | 0,9631 | 0,9665 |
| DIS-TE3 | 500 | 0,9182 | 0,0125 | 0,9577 | 0,9607 |
| DIS-TE4 | 500 | 0,8692 | 0,0244 | 0,9293 | 0,9338 |
| Cả bốn tập | 1.999 | 0,9122 | 0,0130 | | |

Với cấu hình mặc định (mô hình tự xuất 1024, FP16), chất lượng giảm dần từ TE1 đến TE4 đúng như thiết kế của bộ dữ liệu: TE4 gồm các chủ thể phức tạp nhất (lưới, khung, cây nhiều nhánh), nơi sai lệch nhỏ ở các thanh mảnh làm giảm IoU nhiều. Một ảnh của DIS-TE2 (8800×7467, 65,7 MP) bị từ chối đúng thiết kế vì vượt giới hạn 64 MP (mục 3.3.1); đây là ảnh duy nhất trong 2.000 ảnh bị từ chối.

## 4.4. So sánh các biến thể mô hình

Đề tài có bốn biến thể của BiRefNet_lite: bản ONNX chính thức, bản tự xuất 1024 (FP32), bản tự xuất 1024 chuyển sang FP16 [21] và bản tự xuất đầu vào 512. Bản chính thức không chạy được trên GPU 6 GB (hết bộ nhớ khi cấp phát một khối 822 MB trong chuỗi phép tính thay cho tích chập biến dạng, mục 2.3), nên được đo trên CPU với 25 ảnh đầu mỗi tập; ba bản còn lại chạy trên GPU với 100 ảnh đầu mỗi tập.

Bảng 4.5. Các biến thể mô hình trên DIS-TE1..4 (maxF từng tập, IoU trung bình bốn tập)

| Mô hình | Thiết bị | maxF TE1 | maxF TE2 | maxF TE3 | maxF TE4 | IoU | Suy luận (ms) | Bộ nhớ đỉnh |
|---|---|---|---|---|---|---|---|---|
| Tự xuất 1024, FP32 | GPU | 0,9619 | 0,9672 | 0,9593 | 0,9417 | 0,9160 | 1.850 - 2.280 | gần hết 6 GB VRAM |
| **Tự xuất 1024, FP16** | GPU | 0,9618 | 0,9670 | 0,9591 | 0,9415 | 0,9157 | **325** | 4,9 GB VRAM |
| Tự xuất 512 | GPU | 0,8172 | 0,8810 | 0,8093 | 0,8417 | 0,7576 | 135 | |
| Bản chính thức 1024\* | CPU | 0,9798 | 0,9741 | 0,9595 | 0,9460 | 0,9283 | 12.500 - 13.300 | 6,9 GB RAM |
| Tự xuất 1024, FP32 | CPU | | | | | | 5.300 | 2,95 GB RAM |

\* Chỉ 25 ảnh đầu mỗi tập, không so trực tiếp với các dòng khác. Trên cùng 99 ảnh mà bản chính thức đã chạy, IoU / MAE lần lượt là: bản chính thức 0,9281 / 0,0118; tự xuất FP32 0,9277 / 0,0119; tự xuất FP16 0,9275 / 0,0119; tự xuất 512 0,7993 / 0,0364.

![Hình 4.1. Chất lượng mặt nạ (maxF) của các biến thể theo độ phức tạp hình dạng](figures/variants_quality.png)

Có ba nhận xét. Thứ nhất, bản tự xuất cho chất lượng bằng bản chính thức (chênh IoU 0,0004 trên cùng 99 ảnh) nhưng nhanh hơn khoảng 2,5 lần, tốn chưa tới một nửa RAM trên CPU và chạy được trên GPU 6 GB, nên được chọn làm mặc định. Thứ hai, FP16 gần như không mất chất lượng (IoU thấp hơn 0,0003) trong khi suy luận trên GPU nhanh hơn khoảng 6 lần; một phần mức này do bản FP32 chiếm gần hết 6 GB khiến hệ thống phải dùng bộ nhớ dùng chung chậm hơn, nhưng với GPU 6 GB FP16 vẫn là lựa chọn đúng. Thứ ba, đầu vào 512 nhanh hơn FP16 khoảng 2,4 lần nhưng IoU giảm từ 0,92 xuống 0,76 - 0,80 vì các chi tiết mảnh hơn một điểm ảnh ở độ phân giải 512 bị mất; chế độ "Nhanh" chỉ phù hợp để xem trước. Mọi biến thể giảm chất lượng từ TE1 đến TE4 theo cùng xu hướng.

## 4.5. So sánh tốc độ Rust và Python

So sánh được làm ở hai mức. Ở mức từng bước, mỗi bước xử lý điểm ảnh được viết bằng Rust (fast_image_resize [15], rayon [16]) và bằng Python với Pillow, NumPy theo cách viết thông thường (thao tác trên cả mảng), đo trên cùng ảnh 16 MP; Rust đo bằng criterion, Python lấy trung vị 10 lần. Ở mức cả chuỗi, cùng 20 ảnh được tách nền bằng chương trình Rust, bằng bản Python `tools/py_pipeline.py` (cùng các bước, cùng mô hình) và bằng rembg [17] cấu hình dùng đúng mô hình tự xuất.

Bảng 4.6. Từng bước xử lý trên ảnh 16 MP (4896×3264), Rust so với Python

| Bước | Rust (ms) | Python, Pillow + NumPy (ms) | Rust nhanh hơn |
|---|---|---|---|
| Thu nhỏ 16 MP về 1024×1024 | 7,6 | 55,1 | 7,2 lần |
| Thu nhỏ và chuẩn hóa thành tensor | 9,4 | 97,2 | 10,3 lần |
| Phóng mặt nạ 1024 về 16 MP | 6,7 | 61,6 | 9,2 lần |
| Ghép RGBA (nền trong suốt) | 13,6 | 96,7 | 7,1 lần |
| Ghép lên nền trắng | 12,7 | 273,5 | 21,5 lần |
| Khử viền màu | 226,6 | 11.232 | 49,6 lần |

Rust nhanh hơn từ 7,1 đến 49,6 lần ở mọi bước, đạt chỉ tiêu của Bảng 1.3. Thu phóng dùng lệnh SIMD AVX2 và chạy nhiều luồng, trong khi Pillow chạy một luồng; ghép ảnh trong NumPy phải tạo nhiều mảng trung gian số thực, còn Rust làm trong một vòng lặp số nguyên được vector hóa; khử viền màu trong NumPy là chuỗi phép lọc hộp với nhiều mảng tạm trên một nhân, còn Rust gộp mỗi lượt vào một lần quét (mục 3.3.4) và chia cho mọi nhân.

Bảng 4.7. Thời gian cả chuỗi xử lý mỗi ảnh (20 ảnh DIS-VD, trung vị, ms)

| Cách chạy | Giải mã | Tiền xử lý | Suy luận | Hậu xử lý | Mã hóa PNG | Tổng |
|---|---|---|---|---|---|---|
| Python, CPU | 25 | 51 | 6.088 | 3.078 | 168 | 9.682 |
| **Rust, CPU** | 17 | 7 | 5.022 | 88 | 16 | **5.087** |
| Python, CPU, không khử viền\* | 24 | 50 | 6.149 | 71 | 406 | 6.739 |
| rembg, CPU, không khử viền | | | | | | 5.909 |
| Rust, CPU, không khử viền\* | 17 | 7 | 5.434 | 12 | 45 | 5.496 |
| Rust, CPU, mô hình 512 | 17 | 4 | 1.147 | 84 | 17 | 1.291 |
| Rust, GPU, FP32 | 18 | 6 | 1.903 | 80 | 16 | 2.025 |
| **Rust, GPU, FP16 (mặc định)** | 17 | 6 | 329 | 76 | 16 | **446** |
| Rust, GPU, mô hình 512 | 18 | 4 | 135 | 86 | 15 | 262 |

\* Đo ở một lượt chạy trước, cùng 20 ảnh; các dòng khác đo trong cùng một lượt.

![Hình 4.2. Thời gian tách nền một ảnh, cả chuỗi xử lý](figures/pipeline_time.png)

Trên CPU, suy luận chiếm gần 99% thời gian của bản Rust, nên lợi thế ở cả chuỗi nhỏ hơn ở từng bước: Rust mất 5,1 giây so với 9,7 giây của Python (nhanh hơn 1,9 lần), còn phần không phải suy luận chỉ mất 128 ms so với 3,3 giây (26 lần). Khi tắt khử viền, phần Python còn lại rất nhẹ nên khoảng cách thu hẹp (5,5 so với 6,7 giây; rembg 5,9 giây), vì mọi cách đều chủ yếu chờ cùng một thư viện C++ ONNX Runtime. Nói cách khác, Rust cho phép thêm bước khử viền màu, bước làm ảnh đẹp hơn rõ rệt (mục 4.9), với chi phí khoảng 75 ms trên ảnh 5 MP thay vì 3 giây. Chênh lệch thời gian suy luận giữa các dòng CPU đến từ phiên bản ONNX Runtime và nhiệt độ máy, không phải từ ngôn ngữ.

## 4.6. CPU và GPU

Với mô hình FP16 trên GPU, suy luận chỉ còn 329 ms và cả chuỗi 0,45 giây mỗi ảnh, nhanh hơn 11,4 lần so với bản Rust trên CPU và 21,7 lần so với bản Python trên CPU. Lúc này phần không phải suy luận (khoảng 115 ms) chiếm một phần tư thời gian, nên tốc độ của mã Rust quyết định trực tiếp trải nghiệm: nếu hậu xử lý chậm như Python (3 giây), GPU gần như không còn ý nghĩa.

Phần hậu xử lý được tối ưu qua hai đợt, mỗi đợt xuất phát từ một số đo bất thường. Đợt một: hậu xử lý trong chuỗi chậm hơn 2,5 lần so với số đo riêng từng bước, do lỗi tổ chức luồng ở mục 3.4 (bước khử viền "song song" thực ra chỉ chạy trên một luồng); kèm hai tối ưu nhỏ cho phóng mặt nạ và ghép ảnh. Đợt hai: khử viền màu không nhanh thêm khi tăng số luồng (mục 4.7), dấu hiệu của giới hạn băng thông bộ nhớ, nên được viết lại thành một lần quét mỗi lượt (mục 3.3.4).

Bảng 4.8. Tối ưu phần Rust qua hai đợt (thời gian, ms)

| Phép đo | Ban đầu | Sau đợt một | Sau đợt hai | Nhanh hơn ban đầu |
|---|---|---|---|---|
| Phóng mặt nạ, ảnh 16 MP | 24,4 | 6,8 | 6,7 | 3,6 lần |
| Ghép RGBA, ảnh 16 MP | 42,2 | 14,4 | 13,6 | 3,1 lần |
| Khử viền màu, ảnh 16 MP | 1.405 | 1.390 | 227 | 6,2 lần |
| Hậu xử lý trong chuỗi, CPU (trung vị 20 ảnh) | 753 | 391 | 88 | 8,6 lần |
| Hậu xử lý trong chuỗi, GPU FP16 | 951 | 517 | 76 | 12,5 lần |
| Cả chuỗi xử lý, GPU FP16 | 1.370 | 880 | 446 | 3,1 lần |

Suốt các phép đo, GPU chỉ chạy ở khoảng 975 MHz và 25 - 40 W (đọc bằng `nvidia-smi`), thấp hơn nhiều so với khả năng của RTX 3060 Laptop, nên các số GPU là cận trên.

## 4.7. Tăng tốc theo số luồng

Phần mã Rust (giải mã, thu phóng, khử viền, ghép, mã hóa PNG, với mô hình thay bằng một phép phân ngưỡng rẻ) được chạy trên 16 ảnh với bể luồng từ 1 đến 16 luồng; phần suy luận được đo theo số luồng nội bộ của ONNX Runtime.

Bảng 4.9. Tăng tốc theo số luồng (CPU 8 nhân, 16 luồng)

| Số luồng | Các bước Rust: thời gian (s) | Các bước Rust: tăng tốc | Suy luận: ms/ảnh | Suy luận: tăng tốc |
|---|---|---|---|---|
| 1 | 8,93 | 1,00 | 14.484 | 1,00 |
| 2 | 5,08 | 1,76 | 8.241 | 1,76 |
| 4 | 2,99 | 2,99 | 5.936 | 2,44 |
| 8 | 2,03 | 4,41 | 5.214 | 2,78 |
| 16 | 2,22 | 4,02 | 5.329 | 2,72 |

![Hình 4.3. Tăng tốc theo số luồng so với lý tưởng](figures/scaling.png)

Các bước Rust tăng tốc gần tuyến tính tới 4 luồng và đạt 4,41 lần với 8 luồng. Trước khi viết lại bước khử viền màu, cùng phép đo cho 23,3 giây với 1 luồng và bão hòa ở 3,3 lần: bước này đọc ghi khoảng 600 byte mỗi điểm ảnh nên các luồng tranh nhau băng thông RAM hai kênh; giảm xuống khoảng 100 byte mỗi điểm làm cả thời gian một luồng lẫn mức tăng tốc đều tốt hơn. Khoảng cách còn lại tới đường lý tưởng chủ yếu do phần cứng: 8 luồng cuối là luồng SMT dùng chung nhân, và CPU giảm xung nhịp khi mọi nhân cùng chạy. Một phép thử chỉ tính toán trên dữ liệu trong bộ nhớ đệm cũng chỉ đạt 6,2 lần với 8 luồng; đây là trần thực tế của máy, và các bước Rust đạt 71% trần đó. Suy luận ONNX Runtime bão hòa sớm hơn, ở khoảng 2,8 lần. Vì suy luận chiếm phần lớn thời gian trên CPU, chương trình mặc định xử lý đồng thời tối đa 4 ảnh để giữ RAM thấp.

## 4.8. Bộ nhớ khi xử lý 200 ảnh liên tiếp

200 ảnh DIS-TE (trung bình 8,3 MP, lớn nhất 30 MP) được xử lý liên tục bằng dòng lệnh với 2 ảnh đồng thời.

Bảng 4.10. RAM của tiến trình khi xử lý 200 ảnh liên tiếp

| Thiết bị | Thời gian | RSS đỉnh | Trung vị RSS từng phần tư thời gian | Đỉnh RSS từng phần tư thời gian |
|---|---|---|---|---|
| GPU (FP16) | 1,6 phút | 4.192 MB | 2.870 / 3.346 / 3.401 / 3.480 MB | 3.432 / 3.476 / 4.192 / 3.692 MB |
| CPU (FP32) | 18,2 phút | 4.198 MB | 2.278 / 2.201 / 2.093 / 2.039 MB | 3.951 / 4.036 / 4.198 / 4.181 MB |

![Hình 4.4. RSS của tiến trình khi xử lý 200 ảnh liên tiếp](figures/rss_200.png)

RAM dao động theo từng ảnh nhưng không tăng dần: đỉnh từng phần tư thời gian gần như không đổi, trung vị bản CPU còn giảm nhẹ. Trung vị bản GPU nhích lên vì ảnh ở nửa sau lớn hơn (9,9 so với 6,9 MP), không phải do rò rỉ; mức nền cao hơn (khoảng 2,8 GB) là do thư viện CUDA, cuDNN. RSS đỉnh bản CPU tăng từ 3,7 lên 4,2 GB so với trước khi viết lại bước khử viền, vì cách mới giữ kết quả lượt đầu (24 byte mỗi điểm ảnh) tới hết lượt hai; đây là cái giá của tốc độ nhanh hơn 6 lần. Cả hai đều nằm trong 7,4 GB của WSL. Chỉ tiêu "RAM không tăng vô hạn" đạt được nhờ ba cơ chế ở mục 3.4.

## 4.9. Kết quả minh họa

Hình 4.5 là kết quả trên ba ảnh DIS-VD với ba kiểu chủ thể: vật mềm có dây mảnh (túi treo), vật nhiều khe hở (ghế) và vật có phần trong suốt (chuồn chuồn). Hình 4.6 phóng to vùng viền khi ghép lên nền xanh: không khử viền, mép chủ thể còn mang màu nền cũ thành một đường viền sáng hoặc nâu; có khử viền, viền gần như biến mất. Ở cánh chuồn chuồn, mô hình coi cả phần cánh trong suốt là chủ thể (đúng theo nhãn) nên ảnh ghép vẫn giữ kết cấu đất nhìn qua cánh: đây là giới hạn chung của cách tách nền bằng mặt nạ.

![Hình 4.5. Kết quả tách nền: ảnh gốc, mặt nạ, nền trong suốt và ghép lên nền màu](../report/figures/samples.png)

![Hình 4.6. Vùng viền khi ghép lên nền mới: ảnh gốc, không khử viền màu và có khử viền màu](../report/figures/decontamination.png)

## 4.10. Thư viện Python

Thư viện Python (mục 3.8) được đo theo chỉ tiêu của mô tả gốc: các bước xử lý ảnh 16 MP gọi từ Python phải nhanh hơn nhiều so với Pillow/NumPy, và nhiều luồng Python (`ThreadPoolExecutor`) phải tăng tốc theo số lõi mà không bật lại GIL. Mọi phép đo chạy trên CPython 3.14 có GIL (wheel `abi3`) và CPython 3.15t không GIL (wheel `abi3t`) bằng `tools/bench_binding.py`.

Bảng 4.11. Các bước trên ảnh 16 MP gọi từ Python (trung vị, ms)

| Bước | Pillow/NumPy (3.14) | matteforge (3.14) | Nhanh hơn | Pillow/NumPy (3.15t) | matteforge (3.15t) | Nhanh hơn |
|---|---|---|---|---|---|---|
| Thu nhỏ về 1024×1024 | 63,2 | 8,4 | 7,5 | 54,5 | 8,3 | 6,6 |
| Phóng và chỉnh mặt nạ lên 16 MP | 92,6 | 13,4 | 6,9 | 70,3 | 12,7 | 5,5 |
| Ghép RGBA | 102,0 | 15,5 | 6,6 | 94,2 | 15,3 | 6,2 |
| Ghép lên nền trắng | 297,0 | 14,7 | 20,2 | 262,1 | 14,2 | 18,4 |
| Khử viền màu | 10.968 | 251 | 43,7 | 9.660 | 236 | 40,9 |
| **Chỉ tiêu: thu nhỏ + ánh xạ + ghép alpha** | 418,7 | 38,7 | **10,8** | 395,9 | 35,5 | **11,2** |

Thời gian gọi từ Python gần như bằng thời gian đo thẳng trong Rust (Bảng 4.6); một lời gọi qua ranh giới hai ngôn ngữ chỉ tốn khoảng 0,5 µs và ảnh không bị sao chép. Dòng "chỉ tiêu" đo đúng tổ hợp mô tả gốc yêu cầu như trong một lần tách nền thật: thu nhỏ ảnh 16 MP về 1024×1024, phóng mặt nạ lên 16 MP, ánh xạ alpha qua bảng tra (mục 2.5) và ghép lên nền trắng. matteforge nhanh hơn 10,8 lần (3.14) và 11,2 lần (3.15t), đạt chỉ tiêu ≥ 10 lần; ở chế độ tuyến tính là 16,9 lần (mục 4.11). Riêng thu phóng và ghép RGBA chỉ nhanh hơn 5,5 - 7,5 lần vì Pillow vốn đã là mã C tối ưu; ghép nền màu và khử viền nhanh hơn 18 - 44 lần vì NumPy tạo nhiều mảng trung gian.

Bảng 4.12 đo thông lượng khi chương trình Python tự chia 32 ảnh 2048×1536 cho nhiều luồng, mỗi ảnh qua toàn bộ hậu xử lý. Với matteforge, `set_parallel(False)` được bật để mỗi lời gọi chỉ dùng một lõi; mọi mức tăng tốc đều do các luồng Python chạy cùng lúc.

Bảng 4.12. Thông lượng theo số luồng Python (ảnh/giây, trong ngoặc là tăng tốc so với 1 luồng)

| Cấu hình | 1 luồng | 2 luồng | 4 luồng | 8 luồng | 16 luồng |
|---|---|---|---|---|---|
| matteforge, 3.14 (có GIL) | 4,05 (1,00) | 7,66 (1,89) | 13,53 (3,34) | 21,37 (5,27) | 26,04 (6,42) |
| matteforge, 3.15t (không GIL) | 4,06 (1,00) | 7,40 (1,82) | 13,14 (3,24) | 21,23 (5,23) | 25,51 (6,28) |
| Pillow/NumPy, 3.14 (có GIL) | 0,65 (1,00) | 0,96 (1,48) | 0,98 (1,51) | 0,86 (1,33) | 0,80 (1,23) |
| Pillow/NumPy, 3.15t (không GIL) | 0,69 (1,00) | 0,95 (1,37) | 0,99 (1,44) | 0,88 (1,28) | 0,83 (1,20) |

![Hình 4.7. Thông lượng và tăng tốc theo số luồng Python](figures/binding_threads.png)

Với matteforge, các luồng Python tăng tốc 3,2 - 3,3 lần với 4 luồng và 5,2 - 5,3 lần với 8 luồng (85% trần 6,2 lần của CPU, mục 4.7) trên cả hai trình thông dịch: vì lõi Rust nhả GIL trong lúc tính, CPython có GIL cũng chạy song song được như bản không GIL. Trên 3.15t, `sys._is_gil_enabled()` vẫn trả về `False` sau khi nạp mô-đun và chạy với `-W error` không gặp cảnh báo bật lại GIL nào. Bản Pillow/NumPy chỉ tăng tốc tối đa khoảng 1,5 lần rồi chậm lại, và bỏ GIL không giúp gì: NumPy vốn đã nhả GIL trong mỗi phép tính lớn, giới hạn nằm ở các mảng tạm cỡ cả ảnh khiến các luồng tranh nhau băng thông bộ nhớ. Ở mức tốt nhất, matteforge xử lý 26,0 ảnh/giây so với 0,99 ảnh/giây (gấp 26 lần). Tách nền cả ảnh qua `Engine.remove` (CPU, 20 ảnh DIS-VD) mất 5.370 ms mỗi ảnh, ngang chương trình dòng lệnh, so với 9,7 giây của bản Python thuần.

## 4.11. Không gian sáng tuyến tính

Về thời gian, ở chế độ tuyến tính matteforge ghép lên nền và khử viền gần như không chậm hơn chế độ sRGB (12,2 so với 14,7 ms; 244 so với 251 ms) vì đổi sang tuyến tính chỉ là một lần tra bảng; thu nhỏ chậm hơn khoảng 4 lần (32 so với 8 ms) vì phải thu phóng trên số nguyên 16 bit. Bản Python, dùng phép lũy thừa của NumPy và chế độ số thực của Pillow, chậm hơn nhiều so với chính nó ở chế độ sRGB, nên khoảng cách tăng lên 10,5 - 44 lần; tổ hợp chỉ tiêu nhanh hơn 16,9 lần (chi tiết ở Bảng PL.3, Phụ lục).

Về chất lượng, toàn bộ 470 ảnh DIS-VD được tách nền hai lần trên GPU, một lần thu nhỏ trên giá trị sRGB, một lần trên cường độ tuyến tính.

Bảng 4.13. Mặt nạ với tiền xử lý sRGB và tuyến tính (470 ảnh DIS-VD, GPU, FP16)

| Tiền xử lý | IoU | MAE | F_β tại 0,5 | maxF |
|---|---|---|---|---|
| sRGB (mặc định) | 0,7864 | 0,0431 | 0,8664 | 0,8688 |
| Tuyến tính | 0,7855 | 0,0432 | 0,8662 | 0,8682 |
| Tuyến tính so với sRGB (coi mặt nạ sRGB là nhãn) | 0,9841 | 0,0022 | 0,9926 | 0,9930 |

Hai cách cho mặt nạ gần như giống nhau (IoU giữa hai mặt nạ 0,984), sRGB nhỉnh hơn ở chữ số thứ tư. Điều này hợp lý vì BiRefNet được huấn luyện trên ảnh thu nhỏ theo giá trị sRGB. Vì vậy chương trình giữ sRGB làm mặc định; chế độ tuyến tính là tùy chọn cho bước ghép ảnh, nơi nó cho viền đúng ánh sáng hơn (trộn trắng và đen với α = 0,5 cho 188 thay vì 128).

## 4.12. Đọc ảnh RAW

Bốn tệp RAW mẫu được giải mã thành ảnh sRGB 8 bit bằng `matteforge.decode` và bằng rawpy 0.28 [31] (bọc LibRaw [32]) với cấu hình gần nhất: nội suy song tuyến tính, cân bằng trắng của máy ảnh, không tự tăng sáng. Thời gian là trung vị 3 lần chạy sau một lần làm nóng, gồm cả đọc tệp.

Bảng 4.14. Giải mã ảnh RAW: matteforge so với rawpy (LibRaw)

| Tệp | Máy ảnh, định dạng | MP | matteforge (ms) | rawpy (ms) | Nhanh hơn |
|---|---|---|---|---|---|
| 5G4A9394.CR2 | Canon EOS 5D Mark III, CR2 | 22,4 | 517 | 2.013 | 3,9 lần |
| _DSC1066.ARW | Sony ILCE-7M2, ARW | 24,2 | 423 | 853 | 2,0 lần |
| _MAR0543.DNG | Pentax K-5, DNG | 16,4 | 291 | 1.442 | 5,0 lần |
| lossless_compressed_14_bit.NEF | Nikon D750, NEF | 24,3 | 407 | 1.915 | 4,7 lần |

matteforge nhanh hơn rawpy 2,0 - 5,0 lần, phần lớn nhờ phần hiện ảnh chạy song song trên mọi nhân, còn LibRaw xử lý một luồng; đổi lại LibRaw làm nhiều việc hơn (tìm mức đen từ vùng che quang học, sửa điểm chết, nội suy tốt hơn), nên đây là so sánh tốc độ chứ không phải chất lượng hiện ảnh. Màu hai bên tương tự, ảnh của matteforge sáng hơn một chút do cách chuẩn hóa mức trắng. Chương trình dòng lệnh tách nền cả bốn tệp không lỗi ở độ phân giải gốc, mỗi tệp khoảng 6,3 - 6,8 giây trên CPU; giải mã và hiện ảnh RAW chỉ chiếm 0,2 - 0,4 giây (Bảng PL.4, Phụ lục).

## 4.13. Hồ sơ thời gian chạy của Python và Rust (samply)

Mô tả gốc yêu cầu lập hồ sơ một chương trình Python gọi lõi Rust bằng samply [33]. Chương trình được đo (`tools/profile_job.py`, CPython 3.15t) đọc hai tệp RAW bằng `matteforge.decode`, tách nền mỗi ảnh bằng `Engine.remove` (CPU, mô hình 1024), rồi chạy hậu xử lý 8 lần trên 8 luồng `ThreadPoolExecutor`. samply lấy mẫu ngăn xếp của mọi luồng 1.000 lần mỗi giây qua perf_event của Linux; CPython chạy với `-X perf` để tên hàm Python đọc được, và thư viện được build kèm ký hiệu để thấy tên hàm Rust và C++. Công cụ `tools/profile_summary.py` gom các mẫu theo bước xử lý.

Bảng 4.15. Phân bố thời gian CPU theo bước (266.462 mẫu, mỗi mẫu 1 ms CPU của một luồng)

| Bước | Tỷ lệ |
|---|---|
| Suy luận ONNX Runtime | 78,1% |
| Khử viền màu | 17,8% |
| Hiện ảnh RAW (nội suy màu, ma trận màu) | 1,4% |
| Khác (hệ thống, chờ luồng) | 1,0% |
| Thu phóng (fast_image_resize) | 0,7% |
| Ghép alpha, chỉnh mặt nạ | 0,6% |
| Đọc tệp, NumPy, mã Python | 0,2% |
| Giải mã RAW (rawloader) | 0,1% |

Các hàm tốn thời gian nhất là nhân ma trận của ONNX Runtime (21,3%), toán tử GridSample (9,6%, chính là tích chập biến dạng đã viết lại ở mục 2.3) và tích chập (8,4%); trong mã Rust, nóng nhất là hàm `row_means` của bước khử viền màu. Hồ sơ cho ba kết luận: mã Python gần như không tốn thời gian (0,2%), chương trình Python chỉ điều phối và các luồng chạy song song thật sự; trên CPU muốn nhanh hơn phải giảm thời gian suy luận (78%) bằng GPU hoặc mô hình nhỏ hơn; trong phần Rust, hướng tối ưu tiếp theo là chỉ khử viền ở dải viền của mặt nạ (0 < α < 1) thay vì trên toàn ảnh.

## 4.14. Đánh giá theo chỉ tiêu nghiệm thu

Bảng 4.16. Kết quả theo chỉ tiêu nghiệm thu

| Chỉ tiêu | Mục tiêu | Kết quả | Đánh giá |
|---|---|---|---|
| Chất lượng mặt nạ | IoU, MAE sát bản PyTorch gốc | IoU 0,990 (trung vị 0,996), MAE 0,0027 so với PyTorch; toàn bộ DIS-TE: IoU 0,912 | Đạt |
| Tốc độ thu phóng, ghép alpha | Nhanh hơn rõ rệt so với PIL (16 MP) | Nhanh hơn 7,1 - 21,5 lần; khử viền màu 49,6 lần | Đạt |
| Thời gian cả chuỗi | Ghi số đo trên CPU và GPU | CPU 5,1 s/ảnh (Python 9,7 s); GPU 0,45 s/ảnh 5 MP | Đạt |
| Xử lý hàng loạt | Tăng tốc gần tuyến tính tới một ngưỡng | 2,99 lần với 4 luồng, 4,41 lần với 8 (trần CPU 6,2) | Đạt |
| RAM đỉnh | Không tăng vô hạn | 200 ảnh: đỉnh 4,2 GB, không tăng theo thời gian | Đạt |
| An toàn, độ bền | Không sập khi gặp tệp hỏng; audit sạch | Tệp hỏng, cắt cụt, giả mạo, quá lớn đều trả lỗi đúng; cargo-audit, cargo-deny đạt | Đạt |
| Thu phóng + ánh xạ + ghép (mô tả gốc) | Nhanh hơn PIL ≥ 10 lần | 10,8 lần (3.14), 11,2 lần (3.15t); tuyến tính 16,9 lần | Đạt |
| Đa luồng Python (mô tả gốc) | Tăng tốc theo số lõi, không bật lại GIL | 5,2 - 5,3 lần với 8 luồng; GIL vẫn tắt trên 3.15t | Đạt |
| Thu phóng tuyến tính (mô tả gốc) | Giữ đúng không gian màu tuyến tính | Chế độ `linear` cho thu phóng, khử viền, ghép | Đạt |
| Ảnh RAW (mô tả gốc, tùy chọn) | Đọc RAW, nội suy màu song song | Nhanh hơn rawpy 2,0 - 5,0 lần; tách nền 4/4 tệp mẫu | Đạt |
| Hồ sơ Python + Rust (mô tả gốc) | Lập hồ sơ bằng samply | 266 nghìn mẫu, chia theo bước (mục 4.13) | Đạt |
| CLI (mô tả gốc) | Nhị phân tự chứa, gọn | Một tệp 37 MB đã gồm ONNX Runtime | Đạt |

## 4.15. Hạn chế

- Mọi phép đo thực hiện trên một máy xách tay trong WSL 2; GPU chỉ chạy ở khoảng 975 MHz, 25 - 40 W nên thời gian trên GPU là cận trên.
- Bản ONNX chính thức chỉ được đo trên 25 ảnh mỗi tập; chất lượng chỉ được đánh giá trên DIS5K (chủ yếu đồ vật), chưa đánh giá riêng ảnh chân dung có tóc (P3M-10k).
- Mô hình 512 mất nhiều chất lượng; chưa thử chạy theo ô (chia ảnh lớn thành nhiều ô 1024).
- Phần hiện ảnh RAW còn đơn giản (không có đường cong tông màu, giảm nhiễu); giao diện web chưa cho chọn tệp RAW; rawloader đã ngừng phát triển và dùng giấy phép LGPL-2.1 nên chức năng này để ở feature riêng.
- Chưa có hàng đợi công việc; thư viện Python mới được kiểm thử trên Linux, và một `Engine` dùng chung giữa các luồng chỉ song song phần xử lý ảnh, các lần suy luận đi lần lượt.

# KẾT LUẬN VÀ HƯỚNG PHÁT TRIỂN

Đề tài đã xây dựng MatteForge-RS, chương trình tách nền ảnh độ phân giải cao viết bằng Rust, gồm máy chủ web có giao diện kéo thả, chương trình dòng lệnh xử lý cả thư mục ảnh và thư viện Python. Chuỗi xử lý hoàn chỉnh từ giải mã (cả ảnh RAW, xoay theo EXIF, kiểm tra tệp hỏng), thu nhỏ bằng SIMD, suy luận BiRefNet_lite qua ONNX Runtime trên CPU hoặc GPU, đến phóng mặt nạ, khử viền màu và ghép kênh alpha ở đúng độ phân giải gốc.

Các kết quả chính:

- Tự xuất lại mô hình sang ONNX, thay tích chập biến dạng bằng `grid_sample`, cho mô hình tương đương bản PyTorch, chất lượng bằng bản ONNX chính thức nhưng nhanh hơn khoảng 2,5 lần và chạy được trên GPU 6 GB.
- Mặt nạ của chương trình sát bản PyTorch gốc (IoU trung vị 0,996); trên 2.000 ảnh DIS-TE đạt IoU 0,912 và maxF từ 0,934 đến 0,967.
- Các bước xử lý ảnh viết bằng Rust nhanh hơn Pillow, NumPy 7,1 - 49,6 lần trên ảnh 16 MP; tổ hợp thu phóng, ánh xạ và ghép alpha nhanh hơn 10,8 - 11,2 lần. Cả chuỗi trên CPU nhanh hơn bản Python 1,9 lần; trên GPU chỉ còn 0,45 giây mỗi ảnh 5 MP.
- Thư viện Python (PyO3) đọc mảng NumPy tại chỗ, nhả GIL, chạy được trên CPython không GIL; nhiều luồng Python tăng tốc 5,3 lần với 8 luồng, trong khi Pillow/NumPy chỉ được 1,5 lần.
- Đọc ảnh RAW nhanh hơn rawpy 2,0 - 5,0 lần; có chế độ không gian sáng tuyến tính; xử lý hàng trăm ảnh liên tiếp với RAM ổn định, không sập khi gặp tệp hỏng; 85 test tự động và kiểm tra chuỗi cung ứng trên GitHub Actions.

Qua đề tài, có thể rút ra rằng với bài toán dùng mô hình học sâu, phần quyết định trải nghiệm không chỉ là mô hình: cách xuất mô hình làm thời gian suy luận thay đổi 2,5 lần, FP16 thay đổi 6 lần trên GPU, một lỗi tổ chức luồng làm hậu xử lý chậm 2 - 3 lần, và cách đọc ghi bộ nhớ của một bước lọc ảnh quyết định nó có tăng tốc theo số nhân hay không. Đo cẩn thận trên cùng dữ liệu cho từng thay đổi là cách để biết thay đổi nào thực sự có ích.

Hướng phát triển tiếp theo: chạy theo ô cho ảnh rất lớn để giữ chi tiết sợi tóc, dây mảnh; chỉ khử viền màu ở dải viền của mặt nạ; đánh giá trên ảnh chân dung (P3M-10k); hiện ảnh RAW tốt hơn và cho chọn tệp RAW trên giao diện; phát hành thư viện Python cho Windows và macOS.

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

[28] IEC 61966-2-1:1999, Multimedia systems and equipment - Colour measurement and management - Part 2-1: Colour management - Default RGB colour space - sRGB, International Electrotechnical Commission, 1999.

[29] P. Côrte-Real, rawloader: Rust library to extract the raw data and some metadata from digital camera images, https://github.com/pedrocr/rawloader.

[30] raw.pixls.us: kho tệp RAW mẫu của nhiều máy ảnh, phát hành theo giấy phép CC0, https://raw.pixls.us.

[31] rawpy: RAW image processing for Python, a wrapper for LibRaw, https://github.com/letmaik/rawpy.

[32] LibRaw: thư viện đọc và xử lý ảnh RAW của máy ảnh số, https://www.libraw.org.

[33] M. Stange, samply: command-line sampling profiler for macOS, Linux and Windows, https://github.com/mstange/samply.

# PHỤ LỤC

Bảng PL.1. Các API của máy chủ

| Phương thức | Đường dẫn | Dữ liệu gửi (multipart) | Kết quả |
|---|---|---|---|
| GET | / | | Trang giao diện (nhúng trong tệp thực thi) |
| GET | /api/health | | Trạng thái: mô hình, thiết bị (CPU/GPU), danh sách mô hình |
| POST | /api/remove | `image`, `bg` (transparent hoặc #rrggbb), `model` | PNG đã tách nền |
| POST | /api/mask | `image`, `model` | PNG mặt nạ đen trắng |
| POST | /api/batch | nhiều `images`, `bg`, `output` (cutout hoặc mask), `model` | Tệp zip kèm `loi.txt` nếu có ảnh lỗi |

Bảng PL.2. Các nhóm kiểm thử

| Nhóm | Nội dung | Số test |
|---|---|---|
| Đơn vị, lõi xử lý | Kích thước và khoảng giá trị của tensor; bảng tra alpha; ghép RGBA và ghép nền màu trên ảnh nhỏ tự tạo (so với công thức từng điểm); khử viền màu một lần quét so với cách tính trực tiếp theo công thức (1 và 4 luồng); khử viền màu xóa được ánh màu nền, cả ở chế độ tuyến tính; bảng đổi sRGB ↔ tuyến tính; thu nhỏ tuyến tính giữ đúng màu phẳng và làm sáng sọc đen trắng; ghép tuyến tính đúng công thức; sigmoid; IoU, MAE, F_β; xử lý hàng loạt giữ đúng thứ tự; ảnh mượn từ vùng nhớ ngoài và ảnh do Rust sở hữu cho kết quả giống hệt | 40 |
| Trường hợp biên | Ảnh xoay theo EXIF (tự tạo tệp JPEG có thẻ Orientation), ảnh xám, ảnh có kênh alpha, ảnh 1×1, 1×2000, 3000×2, ảnh quá lớn, tệp hỏng và tệp bị cắt cụt, tệp PNG đổi đuôi; dữ liệu rác đưa vào bộ đọc RAW trả lỗi chứ không panic; hiện được bốn tệp RAW mẫu (bỏ qua nếu máy không có tệp mẫu) | (trong số trên) |
| API | Thiếu tệp, màu nền sai, tệp hỏng, tệp quá giới hạn, mô hình chưa nạp, đường dẫn API không tồn tại, tên tệp tiếng Việt, đổi mô hình | 9 |
| Chất lượng (cần mô hình) | Mặt nạ Rust so với PyTorch: IoU ≥ 0,99 và MAE ≤ 0,005; ảnh không có chủ thể rõ (ảnh phẳng, ảnh nhiễu) không gây lỗi; nạp lại mô hình nhiều lần trong một tiến trình; mặt nạ của ảnh truyền dạng mảng trùng mặt nạ của cùng ảnh truyền dạng tệp | 4 |
| Giao diện | Chuyển màu, tên tệp tải về, tham số nền, ước lượng thời gian | 8 |
| Thư viện Python (pytest, chạy trên 3.14 và 3.15t) | Mảng liền mạch được đọc tại chỗ (so địa chỉ vùng nhớ), mảng cắt lát, thứ tự Fortran, RGBA cho cùng kết quả; mảng kết quả dùng vùng nhớ Rust; ghép alpha khớp công thức NumPy; đầu vào sai ra `ValueError` hoặc `TypeError`; gọi từ 8 luồng cho kết quả giống gọi tuần tự; GIL vẫn tắt sau khi nạp mô-đun trên 3.15t; `Engine` dùng chung giữa các luồng; chế độ tuyến tính khớp công thức; `decode` đọc PNG, từ chối dữ liệu rác và đọc được tệp RAW mẫu | 24 |

Bảng PL.3. Chế độ tuyến tính: các bước trên ảnh 16 MP gọi từ Python (trung vị, ms)

| Bước | Pillow/NumPy (3.14) | matteforge (3.14) | Nhanh hơn | Pillow/NumPy (3.15t) | matteforge (3.15t) | Nhanh hơn |
|---|---|---|---|---|---|---|
| Thu nhỏ về 1024×1024 | 366,7 | 32,1 | 11,4 | 349,5 | 33,2 | 10,5 |
| Ghép lên nền trắng | 526,7 | 12,2 | 43,2 | 523,7 | 13,2 | 39,7 |
| Khử viền màu | 10.668 | 244 | 43,8 | 9.608 | 230 | 41,8 |
| **Chỉ tiêu: thu nhỏ + ánh xạ + ghép alpha** | 969,0 | 57,3 | **16,9** | 959,7 | 56,9 | **16,9** |

Bảng PL.4. Tách nền ảnh RAW bằng chương trình dòng lệnh (CPU, mô hình 1024, nền trắng, ms)

| Tệp | Kích thước | Giải mã | Tiền xử lý | Suy luận | Hậu xử lý | Mã hóa PNG | Tổng |
|---|---|---|---|---|---|---|---|
| 5G4A9394.CR2 | 5794×3868 | 379 | 15 | 5.436 | 480 | 42 | 6.352 |
| _DSC1066.ARW | 6022×4024 | 220 | 13 | 5.426 | 626 | 15 | 6.299 |
| _MAR0543.DNG | 4992×3284 | 232 | 14 | 5.795 | 358 | 39 | 6.437 |
| lossless_compressed_14_bit.NEF | 6032×4032 | 328 | 16 | 5.742 | 630 | 59 | 6.774 |

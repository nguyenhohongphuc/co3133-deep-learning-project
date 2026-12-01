# Ablation: che từng modality trên checkpoint simple fusion (seed 42)

Tạo bởi `scripts/a3_ablation_mask.py`. Không train lại: cùng một checkpoint, chỉ thay đổi đầu vào của head.

## Thiết kế thí nghiệm

- **Giả thuyết:** cả hai modality đều đóng góp vào dự đoán của fusion, trong đó title đóng góp nhiều hơn (text-only mạnh hơn image-only ở M2: test macro-F1 0.9357 so với 0.9061). Vì vậy che title sẽ làm macro-F1 giảm nhiều hơn che ảnh.
- **Yếu tố thay đổi:** modality nào được giữ: (a) cả hai, (b) che ảnh, (c) che title. Che ở mức embedding: vector của modality bị che thay bằng vector 0 trước khi nối và đưa vào head (lý do ở đầu script).
- **Yếu tố cố định:** checkpoint (epoch tốt nhất theo val macro-F1), trọng số encoder và head, split train/validation/test, tiền xử lý ảnh (letterbox 224, normalize ImageNet), tokenizer và max_length 96, batch size 32, seed 44, AMP bật, cùng hàm tính metric.
- **Metric:** accuracy, macro-F1 (chính), F1 theo lớp, số item chuyển đúng→sai và sai→đúng so với (a), thời gian suy luận (gồm đọc dữ liệu).
- **Tiêu chí kết luận (đặt trước khi chạy):** một modality được coi là có đóng góp nếu che nó làm macro-F1 test giảm ít nhất 1 điểm phần trăm so với (a); modality nào làm giảm nhiều hơn là modality fusion dựa vào nhiều hơn. Kết quả trên validation dùng để xem xu hướng có nhất quán không.

## Đối chiếu cấu hình (a) với số đã lưu

| Split | Đã lưu (acc / macro-F1) | Chạy lại (acc / macro-F1) | Khớp |
|---|---|---|---|
| test | 0.937912 / 0.946331 | 0.937912 / 0.946331 | có |
| validation | 0.978363 / 0.981362 | 0.978363 / 0.981362 | có |

## Kết quả

| Cấu hình | Split | Accuracy | Macro-F1 | Δ macro-F1 so với (a) | Đúng→sai | Sai→đúng | Thời gian (s) | ms/mẫu |
|---|---|---|---|---|---|---|---|---|
| full | validation | 0.9784 | 0.9814 | +0.00 | 0 | 0 | 4.8 | 4.48 |
| mask_image | validation | 0.8815 | 0.8832 | -9.82 | 109 | 6 | 3.0 | 2.86 |
| mask_title | validation | 0.9050 | 0.9129 | -6.84 | 83 | 5 | 4.2 | 3.91 |
| full | test | 0.9379 | 0.9463 | +0.00 | 0 | 0 | 4.6 | 4.37 |
| mask_image | test | 0.8645 | 0.8744 | -7.19 | 100 | 22 | 3.2 | 3.05 |
| mask_title | test | 0.8561 | 0.8685 | -7.78 | 100 | 13 | 4.2 | 3.99 |

F1 theo lớp (test):

| Lớp | (a) đầy đủ | (b) che ảnh | (c) che title |
|---|---|---|---|
| BOOT | 0.918 | 0.543 | 0.778 |
| CHAIR | 0.927 | 0.889 | 0.874 |
| FINEEARRING | 1.000 | 0.986 | 0.947 |
| FINENECKLACEBRACELETANKLET | 0.979 | 0.947 | 0.950 |
| FINERING | 0.978 | 0.966 | 0.956 |
| HANDBAG | 1.000 | 0.970 | 0.993 |
| RUG | 1.000 | 1.000 | 0.964 |
| SANDAL | 0.846 | 0.681 | 0.629 |
| SHOES | 0.815 | 0.720 | 0.574 |
| SOFA | 0.909 | 0.880 | 0.821 |
| TABLE | 0.993 | 0.936 | 0.960 |
| WALL_ART | 0.992 | 0.974 | 0.975 |

## Kết luận theo tiêu chí

- Che ảnh: macro-F1 test giảm 7.19 điểm (≥ 1 điểm): modality này có đóng góp.
- Che title: macro-F1 test giảm 7.78 điểm (≥ 1 điểm): modality này có đóng góp.
- Fusion dựa vào modality nào nhiều hơn: trên test, che title làm giảm nhiều hơn (che ảnh −7.19, che title −7.78 điểm); trên validation, che ảnh làm giảm nhiều hơn (che ảnh −9.82, che title −6.84 điểm). Hai split cho thứ tự NGƯỢC nhau, nên với một seed chưa kết luận được fusion dựa vào modality nào nhiều hơn; giả thuyết 'title đóng góp nhiều hơn' chỉ được test ủng hộ, validation thì không.

So với model đơn modality đã train riêng (test macro-F1): image-only 0.9198, text-only 0.9404. Fusion che title (chỉ còn ảnh) đạt 0.8685, che ảnh (chỉ còn title) đạt 0.8744, đều thấp hơn model đơn modality tương ứng. Head của fusion chưa từng thấy vector 0 khi train, nên kết quả che đo mức fusion phụ thuộc vào từng modality, không phải fusion có thể thay một model đơn modality khi thiếu dữ liệu. (Nguồn số đơn modality: `D:\course_hcmut\hk261\Deep Learning and Its Applications\Assignment\outputs\a3_image_matched_seed44\test_metrics.json`, `D:\course_hcmut\hk261\Deep Learning and Its Applications\Assignment\outputs\a3_text_only_seed44\evaluation_best_test\metrics.json`.)

Môi trường: cuda (NVIDIA GeForce RTX 4060 Laptop GPU), torch 2.14.1+cu126, checkpoint epoch 11. Cấu hình full khớp đúng từng bit với số đã lưu trên cả hai split. Thời gian đo sau một batch làm nóng GPU, gồm cả đọc và tiền xử lý dữ liệu của DataLoader (workers = 0); ở cấu hình che, encoder bị che không chạy. Mỗi lần chạy script là một checkpoint (một seed); khoảng dao động giữa các seed cần tổng hợp nhiều lần chạy.

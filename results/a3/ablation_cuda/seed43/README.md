# Ablation: che từng modality trên checkpoint simple fusion (seed 42)

Tạo bởi `scripts/a3_ablation_mask.py`. Không train lại: cùng một checkpoint, chỉ thay đổi đầu vào của head.

## Thiết kế thí nghiệm

- **Giả thuyết:** cả hai modality đều đóng góp vào dự đoán của fusion, trong đó title đóng góp nhiều hơn (text-only mạnh hơn image-only ở M2: test macro-F1 0.9357 so với 0.9061). Vì vậy che title sẽ làm macro-F1 giảm nhiều hơn che ảnh.
- **Yếu tố thay đổi:** modality nào được giữ: (a) cả hai, (b) che ảnh, (c) che title. Che ở mức embedding: vector của modality bị che thay bằng vector 0 trước khi nối và đưa vào head (lý do ở đầu script).
- **Yếu tố cố định:** checkpoint (epoch tốt nhất theo val macro-F1), trọng số encoder và head, split train/validation/test, tiền xử lý ảnh (letterbox 224, normalize ImageNet), tokenizer và max_length 96, batch size 32, seed 43, AMP bật, cùng hàm tính metric.
- **Metric:** accuracy, macro-F1 (chính), F1 theo lớp, số item chuyển đúng→sai và sai→đúng so với (a), thời gian suy luận (gồm đọc dữ liệu).
- **Tiêu chí kết luận (đặt trước khi chạy):** một modality được coi là có đóng góp nếu che nó làm macro-F1 test giảm ít nhất 1 điểm phần trăm so với (a); modality nào làm giảm nhiều hơn là modality fusion dựa vào nhiều hơn. Kết quả trên validation dùng để xem xu hướng có nhất quán không.

## Đối chiếu cấu hình (a) với số đã lưu

| Split | Đã lưu (acc / macro-F1) | Chạy lại (acc / macro-F1) | Khớp |
|---|---|---|---|
| test | 0.938852 / 0.946834 | 0.938852 / 0.946834 | có |
| validation | 0.974600 / 0.978102 | 0.974600 / 0.978102 | có |

## Kết quả

| Cấu hình | Split | Accuracy | Macro-F1 | Δ macro-F1 so với (a) | Đúng→sai | Sai→đúng | Thời gian (s) | ms/mẫu |
|---|---|---|---|---|---|---|---|---|
| full | validation | 0.9746 | 0.9781 | +0.00 | 0 | 0 | 4.4 | 4.14 |
| mask_image | validation | 0.8805 | 0.8829 | -9.52 | 107 | 7 | 3.1 | 2.91 |
| mask_title | validation | 0.8993 | 0.9065 | -7.16 | 88 | 8 | 4.1 | 3.84 |
| full | test | 0.9389 | 0.9468 | +0.00 | 0 | 0 | 4.1 | 3.83 |
| mask_image | test | 0.8758 | 0.8872 | -5.96 | 91 | 24 | 3.7 | 3.44 |
| mask_title | test | 0.8768 | 0.8862 | -6.06 | 83 | 17 | 4.5 | 4.24 |

F1 theo lớp (test):

| Lớp | (a) đầy đủ | (b) che ảnh | (c) che title |
|---|---|---|---|
| BOOT | 0.907 | 0.607 | 0.831 |
| CHAIR | 0.932 | 0.866 | 0.904 |
| FINEEARRING | 0.993 | 1.000 | 0.954 |
| FINENECKLACEBRACELETANKLET | 0.968 | 0.946 | 0.950 |
| FINERING | 0.972 | 0.950 | 0.951 |
| HANDBAG | 1.000 | 0.993 | 1.000 |
| RUG | 1.000 | 1.000 | 0.970 |
| SANDAL | 0.865 | 0.812 | 0.653 |
| SHOES | 0.827 | 0.710 | 0.658 |
| SOFA | 0.912 | 0.866 | 0.846 |
| TABLE | 0.993 | 0.930 | 0.935 |
| WALL_ART | 0.992 | 0.966 | 0.983 |

## Kết luận theo tiêu chí

- Che ảnh: macro-F1 test giảm 5.96 điểm (≥ 1 điểm): modality này có đóng góp.
- Che title: macro-F1 test giảm 6.06 điểm (≥ 1 điểm): modality này có đóng góp.
- Fusion dựa vào modality nào nhiều hơn: trên test, che title làm giảm nhiều hơn (che ảnh −5.96, che title −6.06 điểm); trên validation, che ảnh làm giảm nhiều hơn (che ảnh −9.52, che title −7.16 điểm). Hai split cho thứ tự NGƯỢC nhau, nên với một seed chưa kết luận được fusion dựa vào modality nào nhiều hơn; giả thuyết 'title đóng góp nhiều hơn' chỉ được test ủng hộ, validation thì không.

So với model đơn modality đã train riêng (test macro-F1): image-only 0.9165, text-only 0.9444. Fusion che title (chỉ còn ảnh) đạt 0.8862, che ảnh (chỉ còn title) đạt 0.8872, đều thấp hơn model đơn modality tương ứng. Head của fusion chưa từng thấy vector 0 khi train, nên kết quả che đo mức fusion phụ thuộc vào từng modality, không phải fusion có thể thay một model đơn modality khi thiếu dữ liệu. (Nguồn số đơn modality: `D:\course_hcmut\hk261\Deep Learning and Its Applications\Assignment\outputs\a3_image_matched_seed43\test_metrics.json`, `D:\course_hcmut\hk261\Deep Learning and Its Applications\Assignment\outputs\a3_text_only_seed43\evaluation_best_test\metrics.json`.)

Môi trường: cuda (NVIDIA GeForce RTX 4060 Laptop GPU), torch 2.14.1+cu126, checkpoint epoch 9. Cấu hình full khớp đúng từng bit với số đã lưu trên cả hai split. Thời gian đo sau một batch làm nóng GPU, gồm cả đọc và tiền xử lý dữ liệu của DataLoader (workers = 0); ở cấu hình che, encoder bị che không chạy. Mỗi lần chạy script là một checkpoint (một seed); khoảng dao động giữa các seed cần tổng hợp nhiều lần chạy.

# Ablation: che từng modality trên checkpoint simple fusion (seed 42)

Tạo bởi `scripts/a3_ablation_mask.py`. Không train lại: cùng một checkpoint, chỉ thay đổi đầu vào của head.

## Thiết kế thí nghiệm

- **Giả thuyết:** cả hai modality đều đóng góp vào dự đoán của fusion, trong đó title đóng góp nhiều hơn (text-only mạnh hơn image-only ở M2: test macro-F1 0.9357 so với 0.9061). Vì vậy che title sẽ làm macro-F1 giảm nhiều hơn che ảnh.
- **Yếu tố thay đổi:** modality nào được giữ: (a) cả hai, (b) che ảnh, (c) che title. Che ở mức embedding: vector của modality bị che thay bằng vector 0 trước khi nối và đưa vào head (lý do ở đầu script).
- **Yếu tố cố định:** checkpoint (epoch tốt nhất theo val macro-F1), trọng số encoder và head, split train/validation/test, tiền xử lý ảnh (letterbox 224, normalize ImageNet), tokenizer và max_length 96, batch size 32, seed 42, AMP bật, cùng hàm tính metric.
- **Metric:** accuracy, macro-F1 (chính), F1 theo lớp, số item chuyển đúng→sai và sai→đúng so với (a), thời gian suy luận (gồm đọc dữ liệu).
- **Tiêu chí kết luận (đặt trước khi chạy):** một modality được coi là có đóng góp nếu che nó làm macro-F1 test giảm ít nhất 1 điểm phần trăm so với (a); modality nào làm giảm nhiều hơn là modality fusion dựa vào nhiều hơn. Kết quả trên validation dùng để xem xu hướng có nhất quán không.

## Đối chiếu cấu hình (a) với số đã lưu

| Split | Đã lưu (acc / macro-F1) | Chạy lại (acc / macro-F1) | Khớp |
|---|---|---|---|
| test | 0.939793 / 0.947423 | 0.939793 / 0.947423 | có |
| validation | 0.981185 / 0.984061 | 0.981185 / 0.984061 | có |

## Kết quả

| Cấu hình | Split | Accuracy | Macro-F1 | Δ macro-F1 so với (a) | Đúng→sai | Sai→đúng | Thời gian (s) | ms/mẫu |
|---|---|---|---|---|---|---|---|---|
| full | validation | 0.9812 | 0.9841 | +0.00 | 0 | 0 | 2.9 | 2.75 |
| mask_image | validation | 0.8918 | 0.9005 | -8.36 | 103 | 8 | 1.9 | 1.76 |
| mask_title | validation | 0.9200 | 0.9252 | -5.89 | 68 | 3 | 2.6 | 2.45 |
| full | test | 0.9398 | 0.9474 | +0.00 | 0 | 0 | 2.8 | 2.68 |
| mask_image | test | 0.8730 | 0.8859 | -6.16 | 91 | 20 | 1.9 | 1.75 |
| mask_title | test | 0.8589 | 0.8707 | -7.67 | 97 | 11 | 2.7 | 2.53 |

F1 theo lớp (test):

| Lớp | (a) đầy đủ | (b) che ảnh | (c) che title |
|---|---|---|---|
| BOOT | 0.923 | 0.648 | 0.847 |
| CHAIR | 0.935 | 0.883 | 0.839 |
| FINEEARRING | 0.993 | 1.000 | 0.960 |
| FINENECKLACEBRACELETANKLET | 0.979 | 0.917 | 0.950 |
| FINERING | 0.983 | 0.925 | 0.967 |
| HANDBAG | 1.000 | 0.971 | 0.958 |
| RUG | 0.994 | 1.000 | 0.964 |
| SANDAL | 0.840 | 0.795 | 0.630 |
| SHOES | 0.824 | 0.703 | 0.609 |
| SOFA | 0.913 | 0.871 | 0.793 |
| TABLE | 0.993 | 0.952 | 0.947 |
| WALL_ART | 0.992 | 0.966 | 0.983 |

## Kết luận theo tiêu chí

- Che ảnh: macro-F1 test giảm 6.16 điểm (≥ 1 điểm): modality này có đóng góp.
- Che title: macro-F1 test giảm 7.67 điểm (≥ 1 điểm): modality này có đóng góp.
- Fusion dựa vào modality nào nhiều hơn: trên test, che title làm giảm nhiều hơn (che ảnh −6.16, che title −7.67 điểm); trên validation, che ảnh làm giảm nhiều hơn (che ảnh −8.36, che title −5.89 điểm). Hai split cho thứ tự NGƯỢC nhau, nên với một seed chưa kết luận được fusion dựa vào modality nào nhiều hơn; giả thuyết 'title đóng góp nhiều hơn' chỉ được test ủng hộ, validation thì không.

So với model đơn modality đã train riêng (test macro-F1): image-only 0.9061, text-only 0.9357. Fusion che title (chỉ còn ảnh) đạt 0.8707, che ảnh (chỉ còn title) đạt 0.8859, đều thấp hơn model đơn modality tương ứng. Điều này phù hợp với hạn chế đã nêu: head của fusion chưa từng thấy vector 0 khi train, nên kết quả che đo mức fusion phụ thuộc vào từng modality, không phải fusion có thể thay một model đơn modality khi thiếu dữ liệu.

Môi trường: cuda (NVIDIA GeForce RTX 4060 Laptop GPU), torch 2.14.1+cu126, checkpoint epoch 8. Macro-F1 validation chạy lại lệch 1 bit cuối (~1e-16) so với số lưu lúc train, vì bản cũ lấy trung bình bằng torch.mean còn engine.py dùng numpy.mean như sklearn; accuracy bằng đúng. Thời gian đo sau một batch làm nóng GPU, gồm cả đọc và tiền xử lý dữ liệu của DataLoader (workers = 0); ở cấu hình che, encoder bị che không chạy. Chỉ một seed nên chưa có khoảng dao động giữa các lần train.

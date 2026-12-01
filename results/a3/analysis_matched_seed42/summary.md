# A3: modality bổ trợ / mâu thuẫn và error analysis (tập test, seed 42)

Tạo bởi `scripts/a3_modality_analysis.py` từ dự đoán test đã lưu của 3 model; 1063 item test.
Phân tích sau khi đã chốt cấu hình, không dùng để chọn model.

## Đối chiếu số đã lưu

| Model | Accuracy | Macro-F1 | Khớp số đã lưu |
|---|---|---|---|
| image | 0.9106 | 0.9208 | có |
| text | 0.9247 | 0.9357 | có |
| fusion | 0.9483 | 0.9547 | có |

## Tám tổ hợp đúng/sai (ảnh, title, fusion)

Tập test có 1063 item nhưng chỉ 859 ảnh khác nhau (biến thể sản phẩm dùng chung ảnh), nên cột 'Số ảnh' cho biết một nhóm thực chất gồm bao nhiêu ảnh.

| Ảnh | Title | Fusion | Nhóm | Số item | % | Số ảnh |
|---|---|---|---|---|---|---|
| ✓ | ✓ | ✓ | Cả ảnh và title đúng, fusion đúng | 916 | 86.17 | 768 |
| ✓ | ✓ | ✗ | Cả ảnh và title đúng, fusion sai | 10 | 0.94 | 6 |
| ✓ | ✗ | ✓ | Bổ trợ: chỉ ảnh đúng, fusion đúng | 35 | 3.29 | 21 |
| ✓ | ✗ | ✗ | Mâu thuẫn: chỉ ảnh đúng, fusion sai | 7 | 0.66 | 5 |
| ✗ | ✓ | ✓ | Bổ trợ: chỉ title đúng, fusion đúng | 52 | 4.89 | 32 |
| ✗ | ✓ | ✗ | Mâu thuẫn: chỉ title đúng, fusion sai | 5 | 0.47 | 4 |
| ✗ | ✗ | ✓ | Cả ảnh và title sai, fusion đúng | 5 | 0.47 | 5 |
| ✗ | ✗ | ✗ | Cả ba đều sai | 33 | 3.1 | 29 |

## Bổ trợ

- So với text-only: fusion sửa đúng 40 item, làm sai 15 item (ròng +25).
- So với image-only: fusion sửa đúng 57 item, làm sai 17 item (ròng +40).
- Có ít nhất một model đơn modality đúng: 1025 / 1063 (accuracy 0.9643); fusion đạt 0.9483.

## Mâu thuẫn (ảnh và title dự đoán khác nhau)

- 100 item (9.41%). Fusion theo ảnh 39, theo title 59, khác cả hai 2; accuracy của fusion trên nhóm này 88.0%.
- Trong 99 item chỉ một modality đúng, fusion chọn đúng 87 (87.88%). Để so sánh: chọn theo model đơn modality tự tin hơn thì đúng 84 (84.85%).
- Khi ảnh và title đồng ý (963 item), dự đoán chung đúng 96.16%; fusion đi ngược lại 14 lần.
- Độ tự tin trung bình của fusion: đúng 0.9927, sai 0.9415; khi mâu thuẫn 0.9412, khi đồng ý 0.9951.

## Nhóm lỗi của fusion

Fusion sai 55 item, trên 42 ảnh khác nhau. Năm nhóm dưới đây rời nhau và cộng lại đủ số lỗi. Cột cuối cho biết dự đoán sai của fusion trùng với model nào: cả hai (ảnh và title cùng đoán lớp đó), chỉ ảnh, chỉ title, hay không trùng model nào.

| Nhóm | Định nghĩa | Số item | Số ảnh | Fusion đoán trùng với |
|---|---|---|---|---|
| A. Cả ba sai, cùng một lớp | Ảnh, title và fusion đều sai và cùng đoán một lớp. | 33 | 29 | cả hai 33 |
| B. Cả ba sai, không cùng một lớp | Ảnh, title và fusion đều sai, nhưng ít nhất hai model đoán lớp khác nhau. | 0 | 0 |  |
| C. Chỉ ảnh đúng, fusion sai | Image-only đúng, text-only sai, fusion sai. | 7 | 5 | title 7 |
| D. Chỉ title đúng, fusion sai | Text-only đúng, image-only sai, fusion sai. | 5 | 4 | ảnh 4, không model nào 1 |
| E. Ảnh và title đều đúng, fusion sai | Image-only và text-only đều đúng (nên cùng một lớp), fusion sai. | 10 | 6 | không model nào 10 |
| **Tổng** | | **55** | **42** | |

Cộng cột 'Số ảnh' được 44, nhiều hơn 42 ảnh khác nhau, vì có ảnh dùng chung cho nhiều biến thể sản phẩm mà các biến thể rơi vào nhóm khác nhau (title khác nhau nên text-only đúng ở biến thể này, sai ở biến thể kia).

Cặp nhầm nhiều nhất (thật → fusion): SHOES → SANDAL (13), SANDAL → SHOES (11), SHOES → BOOT (9), CHAIR → SOFA (9), BOOT → SHOES (4), FINERING → FINENECKLACEBRACELETANKLET (3), SOFA → CHAIR (3), FINENECKLACEBRACELETANKLET → FINEEARRING (1).

Item bị EDA đánh dấu cần xem lại nhãn: 21 trong tập test, 15 trong số 55 lỗi của fusion.

## Theo lớp

| Lớp | n | Acc ảnh | Acc title | Acc fusion | Fusion sửa (so với title) | Fusion làm sai (so với title) | Mâu thuẫn |
|---|---|---|---|---|---|---|---|
| BOOT | 91 | 1.000 | 0.769 | 0.956 | 19 | 2 | 21 |
| CHAIR | 125 | 0.864 | 0.888 | 0.928 | 5 | 0 | 9 |
| FINEEARRING | 72 | 1.000 | 1.000 | 1.000 | 0 | 0 | 0 |
| FINENECKLACEBRACELETANKLET | 94 | 0.957 | 0.989 | 0.989 | 1 | 1 | 5 |
| FINERING | 90 | 0.967 | 0.967 | 0.967 | 0 | 0 | 0 |
| HANDBAG | 68 | 1.000 | 1.000 | 1.000 | 0 | 0 | 0 |
| RUG | 82 | 1.000 | 1.000 | 1.000 | 0 | 0 | 0 |
| SANDAL | 85 | 0.776 | 0.953 | 0.871 | 0 | 7 | 21 |
| SHOES | 125 | 0.624 | 0.776 | 0.824 | 8 | 2 | 32 |
| SOFA | 97 | 0.969 | 0.938 | 0.959 | 4 | 2 | 7 |
| TABLE | 74 | 0.987 | 0.960 | 1.000 | 3 | 0 | 4 |
| WALL_ART | 60 | 0.983 | 1.000 | 0.983 | 0 | 1 | 1 |

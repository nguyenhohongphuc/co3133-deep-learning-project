# A3: modality bổ trợ / mâu thuẫn và error analysis (tập test, seed 42)

Tạo bởi `scripts/a3_modality_analysis.py` từ dự đoán test đã lưu của 3 model; 1063 item test.
Phân tích sau khi đã chốt cấu hình, không dùng để chọn model.

## Đối chiếu số đã lưu

| Model | Accuracy | Macro-F1 | Khớp số đã lưu |
|---|---|---|---|
| image | 0.8937 | 0.9061 | có |
| text | 0.9247 | 0.9357 | có |
| fusion | 0.9483 | 0.9547 | có |

## Tám tổ hợp đúng/sai (ảnh, title, fusion)

Tập test có 1063 item nhưng chỉ 859 ảnh khác nhau (biến thể sản phẩm dùng chung ảnh), nên cột 'Số ảnh' cho biết một nhóm thực chất gồm bao nhiêu ảnh.

| Ảnh | Title | Fusion | Nhóm | Số item | % | Số ảnh |
|---|---|---|---|---|---|---|
| ✓ | ✓ | ✓ | Cả ảnh và title đúng, fusion đúng | 913 | 85.89 | 769 |
| ✓ | ✓ | ✗ | Cả ảnh và title đúng, fusion sai | 4 | 0.38 | 4 |
| ✓ | ✗ | ✓ | Bổ trợ: chỉ ảnh đúng, fusion đúng | 29 | 2.73 | 21 |
| ✓ | ✗ | ✗ | Mâu thuẫn: chỉ ảnh đúng, fusion sai | 4 | 0.38 | 4 |
| ✗ | ✓ | ✓ | Bổ trợ: chỉ title đúng, fusion đúng | 55 | 5.17 | 31 |
| ✗ | ✓ | ✗ | Mâu thuẫn: chỉ title đúng, fusion sai | 11 | 1.03 | 6 |
| ✗ | ✗ | ✓ | Cả ảnh và title sai, fusion đúng | 11 | 1.03 | 5 |
| ✗ | ✗ | ✗ | Cả ba đều sai | 36 | 3.39 | 30 |

## Bổ trợ

- So với text-only: fusion sửa đúng 40 item, làm sai 15 item (ròng +25).
- So với image-only: fusion sửa đúng 66 item, làm sai 8 item (ròng +58).
- Có ít nhất một model đơn modality đúng: 1016 / 1063 (accuracy 0.9558); fusion đạt 0.9483.

## Mâu thuẫn (ảnh và title dự đoán khác nhau)

- 101 item (9.5%). Fusion theo ảnh 39, theo title 61, khác cả hai 1; accuracy của fusion trên nhóm này 83.17%.
- Trong 99 item chỉ một modality đúng, fusion chọn đúng 84 (84.85%). Để so sánh: chọn theo model đơn modality tự tin hơn thì đúng 86 (86.87%).
- Khi ảnh và title đồng ý (962 item), dự đoán chung đúng 95.32%; fusion đi ngược lại 15 lần.
- Độ tự tin trung bình của fusion: đúng 0.9927, sai 0.9415; khi mâu thuẫn 0.9428, khi đồng ý 0.995.

## Nhóm lỗi của fusion

Fusion sai 55 item, trên 42 ảnh khác nhau. Năm nhóm dưới đây rời nhau và cộng lại đủ số lỗi. Cột cuối cho biết dự đoán sai của fusion trùng với model nào: cả hai (ảnh và title cùng đoán lớp đó), chỉ ảnh, chỉ title, hay không trùng model nào.

| Nhóm | Định nghĩa | Số item | Số ảnh | Fusion đoán trùng với |
|---|---|---|---|---|
| A. Cả ba sai, cùng một lớp | Ảnh, title và fusion đều sai và cùng đoán một lớp. | 34 | 29 | cả hai 34 |
| B. Cả ba sai, không cùng một lớp | Ảnh, title và fusion đều sai, nhưng ít nhất hai model đoán lớp khác nhau. | 2 | 1 | title 2 |
| C. Chỉ ảnh đúng, fusion sai | Image-only đúng, text-only sai, fusion sai. | 4 | 4 | title 4 |
| D. Chỉ title đúng, fusion sai | Text-only đúng, image-only sai, fusion sai. | 11 | 6 | ảnh 10, không model nào 1 |
| E. Ảnh và title đều đúng, fusion sai | Image-only và text-only đều đúng (nên cùng một lớp), fusion sai. | 4 | 4 | không model nào 4 |
| **Tổng** | | **55** | **42** | |

Cộng cột 'Số ảnh' được 44, nhiều hơn 42 ảnh khác nhau, vì có ảnh dùng chung cho nhiều biến thể sản phẩm mà các biến thể rơi vào nhóm khác nhau (title khác nhau nên text-only đúng ở biến thể này, sai ở biến thể kia).

Cặp nhầm nhiều nhất (thật → fusion): SHOES → SANDAL (13), SANDAL → SHOES (11), SHOES → BOOT (9), CHAIR → SOFA (9), BOOT → SHOES (4), FINERING → FINENECKLACEBRACELETANKLET (3), SOFA → CHAIR (3), FINENECKLACEBRACELETANKLET → FINEEARRING (1).

Item bị EDA đánh dấu cần xem lại nhãn: 21 trong tập test, 15 trong số 55 lỗi của fusion.

## Theo lớp

| Lớp | n | Acc ảnh | Acc title | Acc fusion | Fusion sửa (so với title) | Fusion làm sai (so với title) | Mâu thuẫn |
|---|---|---|---|---|---|---|---|
| BOOT | 91 | 0.879 | 0.769 | 0.956 | 19 | 2 | 16 |
| CHAIR | 125 | 0.896 | 0.888 | 0.928 | 5 | 0 | 5 |
| FINEEARRING | 72 | 1.000 | 1.000 | 1.000 | 0 | 0 | 0 |
| FINENECKLACEBRACELETANKLET | 94 | 0.989 | 0.989 | 0.989 | 1 | 1 | 2 |
| FINERING | 90 | 0.978 | 0.967 | 0.967 | 0 | 0 | 1 |
| HANDBAG | 68 | 1.000 | 1.000 | 1.000 | 0 | 0 | 0 |
| RUG | 82 | 0.988 | 1.000 | 1.000 | 0 | 0 | 1 |
| SANDAL | 85 | 0.565 | 0.953 | 0.871 | 0 | 7 | 35 |
| SHOES | 125 | 0.712 | 0.776 | 0.824 | 8 | 2 | 24 |
| SOFA | 97 | 0.917 | 0.938 | 0.959 | 4 | 2 | 10 |
| TABLE | 74 | 0.973 | 0.960 | 1.000 | 3 | 0 | 5 |
| WALL_ART | 60 | 0.967 | 1.000 | 0.983 | 0 | 1 | 2 |

# A3: modality bổ trợ / mâu thuẫn và error analysis (tập test, seed 42)

Tạo bởi `scripts/a3_modality_analysis.py` từ dự đoán test đã lưu của 3 model; 1063 item test.
Phân tích sau khi đã chốt cấu hình, không dùng để chọn model.

## Đối chiếu số đã lưu

| Model | Accuracy | Macro-F1 | Khớp số đã lưu |
|---|---|---|---|
| image | 0.8937 | 0.9061 | có |
| text | 0.9247 | 0.9357 | có |
| fusion | 0.9398 | 0.9474 | có |

## Tám tổ hợp đúng/sai (ảnh, title, fusion)

Tập test có 1063 item nhưng chỉ 859 ảnh khác nhau (biến thể sản phẩm dùng chung ảnh), nên cột 'Số ảnh' cho biết một nhóm thực chất gồm bao nhiêu ảnh.

| Ảnh | Title | Fusion | Nhóm | Số item | % | Số ảnh |
|---|---|---|---|---|---|---|
| ✓ | ✓ | ✓ | Cả ảnh và title đúng, fusion đúng | 906 | 85.23 | 765 |
| ✓ | ✓ | ✗ | Cả ảnh và title đúng, fusion sai | 11 | 1.03 | 8 |
| ✓ | ✗ | ✓ | Bổ trợ: chỉ ảnh đúng, fusion đúng | 26 | 2.45 | 18 |
| ✓ | ✗ | ✗ | Mâu thuẫn: chỉ ảnh đúng, fusion sai | 7 | 0.66 | 7 |
| ✗ | ✓ | ✓ | Bổ trợ: chỉ title đúng, fusion đúng | 54 | 5.08 | 30 |
| ✗ | ✓ | ✗ | Mâu thuẫn: chỉ title đúng, fusion sai | 12 | 1.13 | 6 |
| ✗ | ✗ | ✓ | Cả ảnh và title sai, fusion đúng | 13 | 1.22 | 7 |
| ✗ | ✗ | ✗ | Cả ba đều sai | 34 | 3.2 | 29 |

## Bổ trợ

- So với text-only: fusion sửa đúng 39 item, làm sai 23 item (ròng +16).
- So với image-only: fusion sửa đúng 67 item, làm sai 18 item (ròng +49).
- Có ít nhất một model đơn modality đúng: 1016 / 1063 (accuracy 0.9558); fusion đạt 0.9398.

## Mâu thuẫn (ảnh và title dự đoán khác nhau)

- 101 item (9.5%). Fusion theo ảnh 37, theo title 63, khác cả hai 1; accuracy của fusion trên nhóm này 79.21%.
- Trong 99 item chỉ một modality đúng, fusion chọn đúng 80 (80.81%). Để so sánh: chọn theo model đơn modality tự tin hơn thì đúng 86 (86.87%).
- Khi ảnh và title đồng ý (962 item), dự đoán chung đúng 95.32%; fusion đi ngược lại 24 lần.
- Độ tự tin trung bình của fusion: đúng 0.9906, sai 0.9122; khi mâu thuẫn 0.9437, khi đồng ý 0.9903.

## Nhóm lỗi của fusion

Fusion sai 64 item, trên 48 ảnh khác nhau. Năm nhóm dưới đây rời nhau và cộng lại đủ số lỗi. Cột cuối cho biết dự đoán sai của fusion trùng với model nào: cả hai (ảnh và title cùng đoán lớp đó), chỉ ảnh, chỉ title, hay không trùng model nào.

| Nhóm | Định nghĩa | Số item | Số ảnh | Fusion đoán trùng với |
|---|---|---|---|---|
| A. Cả ba sai, cùng một lớp | Ảnh, title và fusion đều sai và cùng đoán một lớp. | 32 | 28 | cả hai 32 |
| B. Cả ba sai, không cùng một lớp | Ảnh, title và fusion đều sai, nhưng ít nhất hai model đoán lớp khác nhau. | 2 | 1 | title 2 |
| C. Chỉ ảnh đúng, fusion sai | Image-only đúng, text-only sai, fusion sai. | 7 | 7 | title 7 |
| D. Chỉ title đúng, fusion sai | Text-only đúng, image-only sai, fusion sai. | 12 | 6 | ảnh 11, không model nào 1 |
| E. Ảnh và title đều đúng, fusion sai | Image-only và text-only đều đúng (nên cùng một lớp), fusion sai. | 11 | 8 | không model nào 11 |
| **Tổng** | | **64** | **48** | |

Cộng cột 'Số ảnh' được 50, nhiều hơn 48 ảnh khác nhau, vì có ảnh dùng chung cho nhiều biến thể sản phẩm mà các biến thể rơi vào nhóm khác nhau (title khác nhau nên text-only đúng ở biến thể này, sai ở biến thể kia).

Cặp nhầm nhiều nhất (thật → fusion): SHOES → BOOT (14), SANDAL → SHOES (14), SHOES → SANDAL (13), CHAIR → SOFA (9), SOFA → CHAIR (7), FINERING → FINENECKLACEBRACELETANKLET (3), FINENECKLACEBRACELETANKLET → FINEEARRING (1), BOOT → SHOES (1).

Item bị EDA đánh dấu cần xem lại nhãn: 21 trong tập test, 15 trong số 64 lỗi của fusion.

## Theo lớp

| Lớp | n | Acc ảnh | Acc title | Acc fusion | Fusion sửa (so với title) | Fusion làm sai (so với title) | Mâu thuẫn |
|---|---|---|---|---|---|---|---|
| BOOT | 91 | 0.879 | 0.769 | 0.989 | 21 | 1 | 16 |
| CHAIR | 125 | 0.896 | 0.888 | 0.928 | 5 | 0 | 5 |
| FINEEARRING | 72 | 1.000 | 1.000 | 1.000 | 0 | 0 | 0 |
| FINENECKLACEBRACELETANKLET | 94 | 0.989 | 0.989 | 0.989 | 1 | 1 | 2 |
| FINERING | 90 | 0.978 | 0.967 | 0.967 | 0 | 0 | 1 |
| HANDBAG | 68 | 1.000 | 1.000 | 1.000 | 0 | 0 | 0 |
| RUG | 82 | 0.988 | 1.000 | 1.000 | 0 | 0 | 1 |
| SANDAL | 85 | 0.565 | 0.953 | 0.835 | 0 | 10 | 35 |
| SHOES | 125 | 0.712 | 0.776 | 0.784 | 6 | 5 | 24 |
| SOFA | 97 | 0.917 | 0.938 | 0.917 | 3 | 5 | 10 |
| TABLE | 74 | 0.973 | 0.960 | 1.000 | 3 | 0 | 5 |
| WALL_ART | 60 | 0.967 | 1.000 | 0.983 | 0 | 1 | 2 |

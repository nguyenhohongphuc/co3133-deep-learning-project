# A3: modality bổ trợ / mâu thuẫn và error analysis (tập test, seed 42)

Tạo bởi `scripts/a3_modality_analysis.py` từ dự đoán test đã lưu của 3 model; 1063 item test.
Phân tích sau khi đã chốt cấu hình, không dùng để chọn model.

## Đối chiếu số đã lưu

| Model | Accuracy | Macro-F1 | Khớp số đã lưu |
|---|---|---|---|
| image | 0.8937 | 0.9061 | có |
| text | 0.9247 | 0.9357 | có |
| fusion | 0.9351 | 0.9436 | có |

## Tám tổ hợp đúng/sai (ảnh, title, fusion)

Tập test có 1063 item nhưng chỉ 859 ảnh khác nhau (biến thể sản phẩm dùng chung ảnh), nên cột 'Số ảnh' cho biết một nhóm thực chất gồm bao nhiêu ảnh.

| Ảnh | Title | Fusion | Nhóm | Số item | % | Số ảnh |
|---|---|---|---|---|---|---|
| ✓ | ✓ | ✓ | Cả ảnh và title đúng, fusion đúng | 908 | 85.42 | 766 |
| ✓ | ✓ | ✗ | Cả ảnh và title đúng, fusion sai | 9 | 0.85 | 7 |
| ✓ | ✗ | ✓ | Bổ trợ: chỉ ảnh đúng, fusion đúng | 26 | 2.45 | 18 |
| ✓ | ✗ | ✗ | Mâu thuẫn: chỉ ảnh đúng, fusion sai | 7 | 0.66 | 6 |
| ✗ | ✓ | ✓ | Bổ trợ: chỉ title đúng, fusion đúng | 52 | 4.89 | 29 |
| ✗ | ✓ | ✗ | Mâu thuẫn: chỉ title đúng, fusion sai | 14 | 1.32 | 8 |
| ✗ | ✗ | ✓ | Cả ảnh và title sai, fusion đúng | 8 | 0.75 | 2 |
| ✗ | ✗ | ✗ | Cả ba đều sai | 39 | 3.67 | 33 |

## Bổ trợ

- So với text-only: fusion sửa đúng 34 item, làm sai 23 item (ròng +11).
- So với image-only: fusion sửa đúng 60 item, làm sai 16 item (ròng +44).
- Có ít nhất một model đơn modality đúng: 1016 / 1063 (accuracy 0.9558); fusion đạt 0.9351.

## Mâu thuẫn (ảnh và title dự đoán khác nhau)

- 101 item (9.5%). Fusion theo ảnh 39, theo title 59, khác cả hai 3; accuracy của fusion trên nhóm này 77.23%.
- Trong 99 item chỉ một modality đúng, fusion chọn đúng 78 (78.79%). Để so sánh: chọn theo model đơn modality tự tin hơn thì đúng 86 (86.87%).
- Khi ảnh và title đồng ý (962 item), dự đoán chung đúng 95.32%; fusion đi ngược lại 17 lần.
- Độ tự tin trung bình của fusion: đúng 0.9965, sai 0.8882; khi mâu thuẫn 0.9537, khi đồng ý 0.9933.

## Nhóm lỗi của fusion

Fusion sai 69 item, trên 53 ảnh khác nhau. Năm nhóm dưới đây rời nhau và cộng lại đủ số lỗi. Cột cuối cho biết dự đoán sai của fusion trùng với model nào: cả hai (ảnh và title cùng đoán lớp đó), chỉ ảnh, chỉ title, hay không trùng model nào.

| Nhóm | Định nghĩa | Số item | Số ảnh | Fusion đoán trùng với |
|---|---|---|---|---|
| A. Cả ba sai, cùng một lớp | Ảnh, title và fusion đều sai và cùng đoán một lớp. | 37 | 32 | cả hai 37 |
| B. Cả ba sai, không cùng một lớp | Ảnh, title và fusion đều sai, nhưng ít nhất hai model đoán lớp khác nhau. | 2 | 1 | title 2 |
| C. Chỉ ảnh đúng, fusion sai | Image-only đúng, text-only sai, fusion sai. | 7 | 6 | title 5, không model nào 2 |
| D. Chỉ title đúng, fusion sai | Text-only đúng, image-only sai, fusion sai. | 14 | 8 | ảnh 13, không model nào 1 |
| E. Ảnh và title đều đúng, fusion sai | Image-only và text-only đều đúng (nên cùng một lớp), fusion sai. | 9 | 7 | không model nào 9 |
| **Tổng** | | **69** | **53** | |

Cộng cột 'Số ảnh' được 54, nhiều hơn 53 ảnh khác nhau, vì có ảnh dùng chung cho nhiều biến thể sản phẩm mà các biến thể rơi vào nhóm khác nhau (title khác nhau nên text-only đúng ở biến thể này, sai ở biến thể kia).

Cặp nhầm nhiều nhất (thật → fusion): SHOES → SANDAL (17), SANDAL → SHOES (13), SHOES → BOOT (12), CHAIR → SOFA (11), SOFA → CHAIR (6), BOOT → SHOES (4), FINERING → FINENECKLACEBRACELETANKLET (3), FINENECKLACEBRACELETANKLET → FINEEARRING (1).

Item bị EDA đánh dấu cần xem lại nhãn: 21 trong tập test, 16 trong số 69 lỗi của fusion.

## Theo lớp

| Lớp | n | Acc ảnh | Acc title | Acc fusion | Fusion sửa (so với title) | Fusion làm sai (so với title) | Mâu thuẫn |
|---|---|---|---|---|---|---|---|
| BOOT | 91 | 0.879 | 0.769 | 0.956 | 18 | 1 | 16 |
| CHAIR | 125 | 0.896 | 0.888 | 0.912 | 3 | 0 | 5 |
| FINEEARRING | 72 | 1.000 | 1.000 | 1.000 | 0 | 0 | 0 |
| FINENECKLACEBRACELETANKLET | 94 | 0.989 | 0.989 | 0.989 | 1 | 1 | 2 |
| FINERING | 90 | 0.978 | 0.967 | 0.967 | 0 | 0 | 1 |
| HANDBAG | 68 | 1.000 | 1.000 | 1.000 | 0 | 0 | 0 |
| RUG | 82 | 0.988 | 1.000 | 1.000 | 0 | 0 | 1 |
| SANDAL | 85 | 0.565 | 0.953 | 0.847 | 0 | 9 | 35 |
| SHOES | 125 | 0.712 | 0.776 | 0.768 | 6 | 7 | 24 |
| SOFA | 97 | 0.917 | 0.938 | 0.928 | 3 | 4 | 10 |
| TABLE | 74 | 0.973 | 0.960 | 1.000 | 3 | 0 | 5 |
| WALL_ART | 60 | 0.967 | 1.000 | 0.983 | 0 | 1 | 2 |

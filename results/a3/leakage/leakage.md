## Kiểm tra leakage

Tạo bởi `scripts/a3_data_checks.py`; số liệu chi tiết trong `results/a3/leakage/`.

**Đơn vị chia split: nhóm (`group_id`), không phải item.** `scripts/a3_prepare_abo.py` nối hai item vào cùng một nhóm (lấy bao đóng bắc cầu) nếu chúng có chung một trong 5 thứ sau, rồi đưa cả nhóm vào cùng một split:
1. `image_id` của ảnh chính;
2. hash điểm ảnh sau khi giải mã (`pixel_sha256`);
3. title giống hệt sau khi chuẩn hoá (không phân biệt hoa thường);
4. cùng brand và model_number (model_number dài ít nhất 5 ký tự, bỏ các giá trị như "default", "unknown");
5. pHash cách nhau ≤ 4 bit (Hamming).

Số nhóm: train 4,181, validation 550, test 555.

**Trùng lặp chính xác giữa các split** (số giá trị xuất hiện ở cả hai split):

| Cột | train ∩ validation | train ∩ test | validation ∩ test |
|---|---|---|---|
| `item_id` | 0 | 0 | 0 |
| `image_id` | 0 | 0 | 0 |
| `group_id` | 0 | 0 | 0 |
| `phash` | 0 | 0 | 0 |
| `image_sha256` | 0 | 0 | 0 |
| `pixel_sha256` | 0 | 0 | 0 |
| `image_path` | 0 | 0 | 0 |
| `title_normalized` | 0 | 0 | 0 |

Tất cả bằng 0: không có leakage theo các quy tắc gộp nhóm.

**Vùng xám (ảnh gần giống nhưng ngoài ngưỡng gộp nhóm).** Khoảng cách pHash nhỏ nhất giữa hai split:

| Cặp split | Khoảng cách nhỏ nhất (bit) | Số cặp ≤ 4 bit | Số cặp ≤ 6 bit |
|---|---|---|---|
| train–validation | 6 | 0 | 348 |
| train–test | 6 | 0 | 354 |
| validation–test | 6 | 0 | 69 |

- 116 item test (10.9%) và 143 item validation (13.5%) có ít nhất một ảnh train cách ≤ 6 bit.
- Ảnh train gần nhất cùng lớp với item đó: 87.1% (test), 95.1% (validation).
- Xem bằng mắt: phần lớn là **sản phẩm khác nhau nhưng chụp cùng kiểu** (nền trắng, cùng góc, cùng brand); một số là **biến thể của cùng một mẫu** (ví dụ mặt dây chuyền và hoa tai cùng mẫu, chỉ khác màu đá Peridot / Citrine). Ví dụ: `results/a3/leakage/pair_variant_pendant_peridot_citrine.png`, `results/a3/leakage/pair_variant_earring_peridot_citrine.png`, `results/a3/leakage/pair_same_brand_laptop_bag.png`, `results/a3/leakage/pair_same_style_boots.png` (gộp: `results/a3/leakage/pairs.png`).

**Kiểm tra độ nhạy:** bỏ 116 item test vùng xám (còn 947 item), tính lại trên dự đoán test đã lưu (3 seed, mean ± std):

| Model | Accuracy (đủ test) | Accuracy (bỏ vùng xám) | Macro-F1 (đủ test) | Macro-F1 (bỏ vùng xám) | Δ macro-F1 |
|---|---|---|---|---|---|
| Image-only matched | 0.9091 ± 0.0020 | 0.9043 ± 0.0022 | 0.9190 ± 0.0023 | 0.9172 ± 0.0022 | -0.18 điểm |
| Text-only | 0.9301 ± 0.0052 | 0.9285 ± 0.0068 | 0.9401 ± 0.0044 | 0.9392 ± 0.0064 | -0.09 điểm |
| Simple fusion (CUDA) | 0.9417 ± 0.0057 | 0.9405 ± 0.0067 | 0.9493 ± 0.0047 | 0.9491 ± 0.0056 | -0.02 điểm |
| Gated (vector, λ = 0.3) | 0.9379 ± 0.0028 | 0.9366 ± 0.0032 | 0.9461 ± 0.0026 | 0.9461 ± 0.0029 | -0.01 điểm |

Thứ tự theo macro-F1 trung bình — đủ test: Simple fusion (CUDA) > Gated (vector, λ = 0.3) > Text-only > Image-only matched; bỏ vùng xám: Simple fusion (CUDA) > Gated (vector, λ = 0.3) > Text-only > Image-only matched. Simple fusion hơn text-only ở cả 3 seed: có (đủ test), có (bỏ vùng xám); hơn image-only matched ở cả 3 seed: có / có.

**Kết luận:** thứ tự các model không đổi khi bỏ vùng xám, nên kết luận chính không thay đổi. Đây là hạn chế cần nêu: test có một ít ảnh gần giống ảnh train, chủ yếu ảnh hưởng tới model dùng ảnh.

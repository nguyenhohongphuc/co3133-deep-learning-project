## Thiếu modality theo split

Tạo bởi `scripts/a3_data_checks.py` từ `data/processed/abo/{train,validation,test}.csv` (ảnh kiểm tra tồn tại trên đĩa).

| Split | Số item | Thiếu ảnh | Thiếu title | Title rỗng |
|---|---|---|---|---|
| train | 8501 | 0 (0.00%) | 0 (0.00%) | 0 (0.00%) |
| validation | 1063 | 0 (0.00%) | 0 (0.00%) | 0 (0.00%) |
| test | 1063 | 0 (0.00%) | 0 (0.00%) | 0 (0.00%) |

Cả ba split không có item nào thiếu modality, vì bước làm sạch (`scripts/a3_prepare_abo.py`) đã loại các bản ghi thiếu ảnh hoặc title **trước khi** chia split. Số bản ghi bị loại vì lý do liên quan tới modality, tính trên toàn bộ 147,702 bản ghi listing gốc (mọi loại sản phẩm, chưa lọc 12 lớp; `data/processed/abo/excluded.csv`):

| Lý do loại | Số bản ghi |
|---|---|
| `missing_english_title` | 24,968 |
| `empty_or_invalid_title` | 1 |
| `missing_main_image_id` | 460 |
| `image_id_missing_from_archive_metadata` | 0 |
| `corrupt_or_unreadable_image` | 0 |
| `image_short_side_below_32px` | 0 |

Vì vậy mô hình không được kiểm tra với trường hợp thiếu một modality lúc suy luận; ablation che modality (`results/a3/ablation*`) là cách gần nhất để ước lượng hành vi đó.

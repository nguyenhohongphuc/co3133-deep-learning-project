# A3: tổng kết kết quả

Cập nhật: 2026-12-01 19:45:20. Tạo bởi `scripts/a3_final_summary.py` (chỉ đọc file kết quả đã lưu). Các lần chạy bổ sung do `scripts/a3_final_queue.sh` chạy, nhật ký ở `results/a3/final/runs.tsv` và `results/a3/final/logs/`.

Mọi số là trên tập test (1063 item), checkpoint chọn theo val macro-F1. Mean ± độ lệch chuẩn mẫu qua seed 42, 43, 44. Cấu hình gated (vector, λ = 0.3) được chọn chỉ theo validation (`results/a3/gated/selection.json`); fixed gate dùng cùng λ.

## Bảng chính (cùng máy CUDA, 3 seed)

| Model | Test accuracy | Test macro-F1 | Val macro-F1 |
|---|---|---|---|
| Image-only matched | 0.9091 ± 0.0020 (n=3) | 0.9190 ± 0.0023 (n=3) | 0.9468 ± 0.0027 (n=3) |
| Text-only | 0.9301 ± 0.0052 (n=3) | 0.9401 ± 0.0044 (n=3) | 0.9691 ± 0.0004 (n=3) |
| Simple fusion (CUDA) | 0.9417 ± 0.0057 (n=3) | 0.9493 ± 0.0047 (n=3) | 0.9806 ± 0.0022 (n=3) |
| Fixed gate (g = 0.5, λ = 0.3) | 0.9401 ± 0.0038 (n=3) | 0.9484 ± 0.0036 (n=3) | 0.9830 ± 0.0012 (n=3) |
| Gated (vector, λ = 0.3) | 0.9379 ± 0.0028 (n=3) | 0.9461 ± 0.0026 (n=3) | 0.9796 ± 0.0013 (n=3) |

## So sánh theo cặp cùng seed (test macro-F1)

Δ = model A − model B trên cùng seed, tính bằng điểm phần trăm macro-F1. Tiêu chí kết luận "A hơn B": Δ dương ở **cả 3 seed**; nếu dấu không nhất quán thì không kết luận được (chênh lệch nằm trong dao động giữa các seed).

| A − B | Seed 42 | Seed 43 | Seed 44 | Mean ± std | A hơn ở cả 3 seed? |
|---|---|---|---|---|---|
| Simple fusion (CUDA) − Text-only | +1.90 | +0.25 | +0.59 | +0.91 ± 0.87 | **có** |
| Simple fusion (CUDA) − Image-only matched | +3.39 | +3.04 | +2.65 | +3.02 ± 0.37 | **có** |
| Gated (vector, λ = 0.3) − Simple fusion (CUDA) | -1.10 | -0.09 | +0.25 | -0.31 ± 0.70 | không (dấu đổi giữa các seed) |
| Fixed gate (g = 0.5, λ = 0.3) − Simple fusion (CUDA) | -1.02 | +0.22 | +0.54 | -0.09 ± 0.82 | không (dấu đổi giữa các seed) |
| Gated (vector, λ = 0.3) − Fixed gate (g = 0.5, λ = 0.3) | -0.09 | -0.31 | -0.29 | -0.23 ± 0.12 | không (B hơn ở cả 3 seed) |

### Từng seed

| Model | Seed | Test accuracy | Test macro-F1 | Val macro-F1 | Epoch tốt nhất / đã chạy | Máy | Thư mục |
|---|---|---|---|---|---|---|---|
| Image-only matched | 42 | 0.9106 | 0.9208 | 0.9437 | 5 / 9 | NVIDIA GeForce RTX 4060 Laptop GPU | `outputs/a3_image_matched_seed42` |
| Image-only matched | 43 | 0.9069 | 0.9165 | 0.9488 | 7 / 11 | NVIDIA GeForce RTX 4060 Laptop GPU | `outputs/a3_image_matched_seed43` |
| Image-only matched | 44 | 0.9097 | 0.9198 | 0.9479 | 7 / 11 | NVIDIA GeForce RTX 4060 Laptop GPU | `outputs/a3_image_matched_seed44` |
| Text-only | 42 | 0.9247 | 0.9357 | 0.9686 | 9 / 13 | suy ra CUDA RTX 4060 (train lại cho kết quả trùng từng bit) | `results/a3/text_only_seed42` |
| Text-only | 43 | 0.9351 | 0.9444 | 0.9694 | 11 / 15 | CUDA RTX 4060 (hàng chờ scripts/a3_final_queue.sh) | `outputs/a3_text_only_seed43` |
| Text-only | 44 | 0.9304 | 0.9404 | 0.9693 | 7 / 11 | CUDA RTX 4060 (hàng chờ scripts/a3_final_queue.sh) | `outputs/a3_text_only_seed44` |
| Simple fusion (CUDA) | 42 | 0.9483 | 0.9547 | 0.9824 | 12 / 15 | cuda | `outputs/a3_fusion/concat_seed42_cuda` |
| Simple fusion (CUDA) | 43 | 0.9389 | 0.9468 | 0.9781 | 9 / 13 | cuda | `outputs/a3_fusion/concat_seed43_cuda` |
| Simple fusion (CUDA) | 44 | 0.9379 | 0.9463 | 0.9814 | 11 / 15 | cuda | `outputs/a3_fusion/concat_seed44_cuda` |
| Fixed gate (g = 0.5, λ = 0.3) | 42 | 0.9360 | 0.9445 | 0.9817 | 11 / 15 | cuda | `outputs/a3_fusion/gated_fixed_lam0.3_seed42` |
| Fixed gate (g = 0.5, λ = 0.3) | 43 | 0.9407 | 0.9490 | 0.9832 | 11 / 15 | cuda | `outputs/a3_fusion/gated_fixed_lam0.3_seed43` |
| Fixed gate (g = 0.5, λ = 0.3) | 44 | 0.9436 | 0.9517 | 0.9840 | 11 / 15 | cuda | `outputs/a3_fusion/gated_fixed_lam0.3_seed44` |
| Gated (vector, λ = 0.3) | 42 | 0.9351 | 0.9436 | 0.9783 | 14 / 15 | cuda | `outputs/a3_fusion/gated_vector_lam0.3_seed42` |
| Gated (vector, λ = 0.3) | 43 | 0.9379 | 0.9459 | 0.9799 | 11 / 15 | cuda | `outputs/a3_fusion/gated_vector_lam0.3_seed43` |
| Gated (vector, λ = 0.3) | 44 | 0.9407 | 0.9488 | 0.9808 | 11 / 15 | cuda | `outputs/a3_fusion/gated_vector_lam0.3_seed44` |

## Ablation che modality trên simple fusion CUDA (3 seed)

Tạo bởi `scripts/a3_ablation_mask.py` cho từng checkpoint `outputs/a3_fusion/concat_seed{42,43,44}_cuda/best.pt`, kết quả ở `results/a3/ablation_cuda/seed{42,43,44}/`. Che ở mức embedding (vector của modality bị che thay bằng 0), không train lại. Bản cũ trên checkpoint MPS giữ nguyên ở `results/a3/ablation/`.

Cấu hình (a) đầy đủ so với số đã lưu: seed 42 khớp, seed 43 khớp, seed 44 khớp.

| Split | Δ macro-F1 khi che ảnh | Δ macro-F1 khi che title | Δ accuracy khi che ảnh | Δ accuracy khi che title | Che modality nào giảm nhiều hơn (số seed) |
|---|---|---|---|---|---|
| validation | -9.57 ± 0.23 | -6.64 ± 0.65 | -9.38 ± 0.33 | -7.06 ± 0.66 | che ảnh: 3/3, che title: 0/3 |
| test | -6.55 ± 0.62 | -7.16 ± 0.96 | -6.87 ± 0.52 | -7.46 ± 1.09 | che ảnh: 0/3, che title: 3/3 |

Δ tính bằng điểm phần trăm so với cấu hình (a) của cùng checkpoint, mean ± std qua 3 seed. Từng seed:

| Seed | Split | Δ macro-F1 che ảnh | Δ macro-F1 che title |
|---|---|---|---|
| 42 | validation | -9.38 | -5.91 |
| 42 | test | -6.50 | -7.65 |
| 43 | validation | -9.52 | -7.16 |
| 43 | test | -5.96 | -6.06 |
| 44 | validation | -9.82 | -6.84 |
| 44 | test | -7.19 | -7.78 |

## Bảng tham khảo (không dùng để so sánh chính)

| Model | Seed | Test accuracy | Test macro-F1 | Val macro-F1 | Máy | Ghi chú |
|---|---|---|---|---|---|---|
| Image-only full fine-tune (cũ) | 42 | 0.8937 | 0.9061 | 0.9652 | NVIDIA GeForce RTX 4060 Laptop GPU | công thức train khác fusion (bảng dưới); `results/a3_image_only/resnet50` |
| Simple fusion MPS | 42 | 0.9398 | 0.9474 | 0.9841 | mps (AMP tắt) | checkpoint dùng cho `results/a3/analysis/` và `results/a3/ablation/`; `outputs/a3_fusion/concat_seed42` |

## Thiết kế thí nghiệm

Mọi thí nghiệm dùng cùng split nhóm (`data/processed/abo`, 8501 / 1063 / 1063), checkpoint chọn theo val macro-F1, test chỉ
chạy sau khi đã chốt cấu hình. Metric chính: macro-F1 trên test (12 lớp, lớp không cân bằng); metric phụ: accuracy.

**E1. Fusion so với model đơn modality (bảng chính).**
- Giả thuyết: kết hợp ảnh và title cho macro-F1 cao hơn từng modality riêng lẻ.
- Yếu tố thay đổi: đầu vào (chỉ ảnh / chỉ title / cả hai) và head tương ứng.
- Yếu tố cố định: encoder pretrained (ResNet-50 IMAGENET1K_V2, DistilBERT base uncased), tiền xử lý ảnh, tokenizer và
  max_length 96, công thức train (head trước 2 epoch, mở layer4 / 2 block cuối, AdamW 1e-3 / 2e-5, wd 0.01, cosine theo batch,
  clip 1.0, patience 4, tối đa 15 epoch), batch 32, seed 42/43/44, cùng máy CUDA. Khác biệt nhỏ còn lại ghi ở mục
  "So sánh cách train".
- Metric: test macro-F1 (accuracy phụ), mean ± std 3 seed và Δ theo cặp cùng seed.
- Tiêu chí kết luận: fusion hơn nếu Δ dương ở cả 3 seed.

**E2. Improved fusion (gated) so với simple fusion, tách 2 bước.**
- Giả thuyết: gate học được (trọng số ảnh/title theo từng item) cùng 2 đầu phân loại phụ giúp fusion tốt hơn concat.
- Yếu tố thay đổi: bước 1 simple → fixed gate (thêm phép chiếu 256 chiều + 2 đầu phụ, λ = 0.3, g cố định 0.5); bước 2
  fixed → learned gate (vector, MLP trên [p_img; p_txt; conf_img; conf_txt]).
- Yếu tố cố định: như E1 (encoder, split, tiền xử lý, optimizer, số epoch, seed, máy). λ và kiểu gate chọn chỉ theo val trên
  lưới λ ∈ {0.3, 1.0} × gate ∈ {scalar, vector} (seed 42).
- Metric: test macro-F1, Δ theo cặp cùng seed; thêm phân bố g trên test (`results/a3/gated/`).
- Tiêu chí kết luận: một bước có tác dụng nếu Δ dương ở cả 3 seed.

**E3. Ablation che modality.**
- Giả thuyết: cả hai modality đều đóng góp vào dự đoán của simple fusion.
- Yếu tố thay đổi: đầu vào lúc suy luận (đủ / che ảnh / che title; che bằng vector 0 ở mức embedding).
- Yếu tố cố định: cùng checkpoint, không train lại; cùng split, tiền xử lý, batch, AMP.
- Metric: Δ macro-F1 và Δ accuracy so với cấu hình đủ, trên val và test, mean ± std 3 seed.
- Tiêu chí kết luận: một modality "có đóng góp" nếu che nó làm giảm macro-F1 ở cả 3 seed trên cả val và test;
  "fusion dựa vào modality X nhiều hơn" chỉ khi thứ tự mức giảm giống nhau trên cả val và test.

**E4. Image-only matched so với image-only fine-tune toàn bộ (tham khảo).**
- Mục đích: có model ảnh train cùng công thức với fusion cho E1, không phải tìm model ảnh tốt nhất.
- Yếu tố thay đổi: công thức train (mục "So sánh cách train"). Cố định: backbone, head, tiền xử lý, split.
- Hạn chế: bản cũ chỉ có seed 42, nên không kết luận công thức nào tốt hơn.

**E5. Phân tích modality bổ trợ / mâu thuẫn (post-hoc).**
- Câu hỏi: khi ảnh và title cho dự đoán khác nhau, fusion chọn đúng bao nhiêu; lỗi của fusion thuộc nhóm nào.
- Dữ liệu: dự đoán test đã lưu (seed 42) của image-only matched, text-only và simple fusion CUDA; không dùng để chọn model.

**E6. Độ nhạy với vùng xám pHash.**
- Câu hỏi: kết luận E1 có đổi khi bỏ các item test có ảnh train gần giống (pHash ≤ 6 bit)?
- Tiêu chí: kết luận giữ nguyên nếu thứ tự các model và kết quả "hơn ở cả 3 seed" không đổi.

## So sánh cách train

| | Image-only cũ (tham khảo) | **Image-only matched** | Text-only | Simple fusion (CUDA) |
|---|---|---|---|---|
| Config | `configs/a3_image_only.yaml` | `configs/a3_image_only_matched.yaml` | `configs/a3_text_only.yaml` | `configs/a3_fusion.yaml` |
| Encoder (pretrained) | ResNet-50 IMAGENET1K_V2 | ResNet-50 IMAGENET1K_V2 | DistilBERT base uncased, mean pooling có mask | ResNet-50 IMAGENET1K_V2 + DistilBERT (cùng `TextEncoder`) |
| Head | Dropout(0.2) → Linear(2048→12) | Dropout(0.2) → Linear(2048→12) | Dropout(0.1) → Linear(768→12) | Linear(2816→256) → GELU → Dropout(0.2) → Linear(256→12) |
| Epoch 1–2 | ⚠️ train toàn bộ model | chỉ head | chỉ head | chỉ head |
| Từ epoch 3 mở | (toàn bộ từ đầu) | layer4 | 2 block cuối DistilBERT | layer4 + 2 block cuối DistilBERT |
| Luôn đóng băng | — | conv1–layer3 | embedding + 4 block đầu | conv1–layer3; embedding + 4 block đầu |
| Phần đóng băng khi train | (không có) | eval (BN giữ thống kê) | ⚠️ train (dropout trong block đóng băng vẫn bật) | eval (BN giữ thống kê, dropout tắt) |
| LR head / encoder | ⚠️ 1e-4 chung | 1e-3 / 2e-5 | 1e-3 / 2e-5 | 1e-3 / 2e-5 |
| Optimizer, weight decay | AdamW, ⚠️ 1e-4 | AdamW, 0.01 | AdamW, 0.01 | AdamW, 0.01 |
| Scheduler | ⚠️ cosine theo epoch | cosine theo batch, warmup 0 | cosine theo batch, warmup 0 | cosine theo batch, warmup 0 |
| Bỏ bước scheduler khi AMP overflow | — | có | — (không có AMP) | có |
| Grad clip | ⚠️ không | 1.0 | 1.0 | 1.0 |
| Batch train / eval | 32 / 32 | 32 / 32 | 32 / ⚠️ 128 (chỉ ảnh hưởng tốc độ) | 32 / 32 |
| Epoch tối đa, patience | 15, ⚠️ không dừng sớm | 15, 4 | 15, 4 | 15, 4 |
| Chọn checkpoint | val macro-F1 cao nhất | val macro-F1 cao nhất | val macro-F1 cao nhất | val macro-F1 cao nhất |
| AMP | fp16 (CUDA) | fp16 (CUDA) | ⚠️ không, fp32 | fp16 (CUDA) |
| RNG xáo trộn train | `Generator` riêng (seed) | `Generator` riêng (seed) | ⚠️ RNG chung của torch | `Generator` riêng (seed) |
| DataLoader workers | 0 | 0 | 0 | 0 |
| Máy train | CUDA RTX 4060 Laptop | CUDA RTX 4060 Laptop | seed 42: suy ra CUDA RTX 4060 (train lại cho kết quả trùng từng bit); seed 43, 44: CUDA RTX 4060 | CUDA RTX 4060 Laptop |
| Seed | 42 | 42, 43, 44 | 42, 43, 44 | 42, 43, 44 |
| Tiền xử lý ảnh | Letterbox 224 nền trắng + ImageNet normalize; train: lật ngang 0.5, RandomAffine(5°, dịch 3%, scale 0.95–1.05) | giống | — | giống (cùng hàm `image_transform`) |
| Title | — | — | tokenizer DistilBERT, max_length 96, truncation, pad theo câu dài nhất batch | giống text-only |
| Số tham số | 23,5 triệu | 23,5 triệu | 66,4 triệu | 90,6 triệu |

⚠️ = khác với công thức chung của fusion.

**Khác biệt nhỏ còn lại giữa text-only và fusion** (text-only không sửa code theo quyết định):
1. Head: Dropout(0.1) → Linear so với lớp ẩn 256 + GELU + Dropout(0.2) của fusion (khác biệt do kiến trúc).
2. AMP: text-only train fp32, fusion fp16 trên CUDA; vì vậy text-only cũng không có bước bỏ scheduler khi overflow.
3. Dropout trong các block DistilBERT đã đóng băng vẫn bật ở text-only (`model.train()` cho cả model), còn fusion để phần đóng băng ở eval.
4. RNG xáo trộn: text-only dùng RNG chung của torch, fusion dùng `Generator` riêng theo seed (chỉ đổi thứ tự batch, không đổi công thức).
5. Batch khi đánh giá 128 (chỉ ảnh hưởng tốc độ, không đổi kết quả ngoài sai số số học).

**Khác biệt còn lại giữa image-only matched và nhánh ảnh của fusion:** head (Dropout → Linear so với head chung 2816→256→12 của fusion), và LR head 1e-3 chỉ áp cho `fc`.

## Môi trường

Các lần chạy CUDA dùng torch build cu126 (CUDA 12.6), Python 3.10.21, conda env `co3133`; phiên bản ghim trong `a3_requirements.txt`. GPU: NVIDIA GeForce RTX 4060 Laptop GPU (8 GB).

| Model | Máy | torch | torchvision | transformers | Độ chính xác số khi train | Nguồn |
|---|---|---|---|---|---|---|
| Image-only matched (seed 42–44) | CUDA, NVIDIA GeForce RTX 4060 Laptop GPU | 2.14.1+cu126 | 0.29.1+cu126 | — (không dùng) | fp16 (AMP) | `run_config.json` của từng lần chạy |
| Image-only cũ (tham khảo) | CUDA, NVIDIA GeForce RTX 4060 Laptop GPU | 2.7.1+cu118 | 0.22.1+cu118 | — (không dùng) | fp16 (AMP) | `results/a3_image_only/resnet50/run_config.json` (env cũ của thành viên train) |
| Text-only seed 42 | suy ra CUDA RTX 4060 (train lại cho kết quả trùng từng bit) | không ghi lại | — | không ghi lại | fp32 (code không có AMP) | lần chạy gốc không lưu môi trường |
| Text-only seed 43, 44 | CUDA, NVIDIA GeForce RTX 4060 Laptop GPU | 2.14.1+cu126 | — | 5.20.2 | fp32 (code không có AMP) | cùng env `co3133` với hàng chờ (`results/a3/final/queue.log`) |
| Simple fusion CUDA (seed 42–44) | CUDA, NVIDIA GeForce RTX 4060 Laptop GPU | 2.14.1+cu126 | 0.29.1+cu126 | 5.20.2 | fp16 (AMP) | `outputs/a3_fusion/<run>/run_config.json` |
| Fixed gate (seed 42–44) | CUDA, NVIDIA GeForce RTX 4060 Laptop GPU | 2.14.1+cu126 | 0.29.1+cu126 | 5.20.2 | fp16 (AMP) | `outputs/a3_fusion/<run>/run_config.json` |
| Gated vector (seed 42–44) | CUDA, NVIDIA GeForce RTX 4060 Laptop GPU | 2.14.1+cu126 | 0.29.1+cu126 | 5.20.2 | fp16 (AMP) | `outputs/a3_fusion/<run>/run_config.json` |
| Simple fusion MPS (tham khảo) | Apple mps | 2.8.0 | 0.23.0 | 4.57.6 | fp32 (AMP chỉ bật trên CUDA) | `outputs/a3_fusion/concat_seed42/run_config.json` |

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

## Thời gian suy luận (test, seed 42)

Tạo bởi `scripts/a3_inference_time.py` trên NVIDIA GeForce RTX 4060 Laptop GPU, torch 2.14.1+cu126. Đầu-cuối: đi hết 1063 item test, batch 32, workers 0, gồm đọc ảnh, tiền xử lý, tokenize và forward; 1 batch làm nóng, trung vị của 3 lần. Forward thuần: một batch 32 cố định, không tính đọc dữ liệu.

| Model | AMP fp16 | Tham số | Đầu-cuối (s) | Đầu-cuối (ms/mẫu) | Forward thuần (ms/mẫu) |
|---|---|---|---|---|---|
| Image-only matched | có | 23,532,620 | 2.84 | 2.67 | 0.883 |
| Text-only | không (fp32) | 66,372,108 | 0.51 | 0.48 | 0.472 |
| Simple fusion (CUDA) | có | 90,595,148 | 3.89 | 3.66 | 1.306 |
| Gated (vector, λ = 0.3) | có | 90,678,820 | 3.87 | 3.64 | 1.370 |

Text-only không mở file ảnh nên thời gian đầu-cuối nhỏ hơn hẳn; phần lớn thời gian của image-only và fusion là đọc và tiền xử lý ảnh trên CPU (workers 0).

## Đường cong train (seed 42)

Tạo bởi `scripts/a3_plot_curves.py` từ history lưu lúc train. Vạch chấm dọc: hết giai đoạn chỉ train head (sau epoch 2); vòng tròn đen: epoch có val macro-F1 cao nhất (checkpoint được chọn).

| Model | Hình | Epoch đã chạy | Epoch tốt nhất (val macro-F1) | Val macro-F1 tốt nhất | Epoch val loss thấp nhất | Val loss thấp nhất | Val loss tại epoch tốt nhất | Train loss cuối |
|---|---|---|---|---|---|---|---|---|
| Image-only matched | `results/a3/curves/curves_image_matched.png` | 9 | 5 | 0.9437 | 3 | 0.2263 | 0.2503 | 0.0267 |
| Text-only | `results/a3/curves/curves_text_only.png` | 13 | 9 | 0.9686 | 7 | 0.1292 | 0.1536 | 0.0238 |
| Simple fusion (CUDA) | `results/a3/curves/curves_simple_fusion_cuda.png` | 15 | 12 | 0.9824 | 4 | 0.1147 | 0.1725 | 0.0006 |
| Gated (vector, λ = 0.3) | `results/a3/curves/curves_gated_vector.png` | 15 | 14 | 0.9783 | 3 | 0.1427 | 0.2136 | 0.0014 |

So sánh chung: `results/a3/curves/val_macro_f1_all.png`.

Nhận xét: train loss giảm liên tục về gần 0. Val loss thấp nhất ngay sau khi mở fine-tune (epoch 3–4 với image-only matched, simple fusion và gated; epoch 7 với text-only) rồi tăng dần, trong khi val macro-F1 vẫn tăng nhẹ hoặc đi ngang. Tức là model ngày càng tự tin quá mức trên các item đoán sai (overfit theo loss) dù số item đoán đúng không giảm. Checkpoint được chọn theo val macro-F1 nên nằm sau điểm val loss thấp nhất; nếu chọn theo val loss thì sẽ dừng sớm hơn. Early stopping (patience 4) đã dừng image-only matched (epoch 9) và text-only (epoch 13); hai model fusion chạy đủ 15 epoch.

## Phân tích modality (test, seed 42)

Bản mới dùng image-only matched + text-only + simple fusion CUDA. Bản cũ giữ nguyên để đối chiếu.

| Bộ model | Thư mục | Accuracy ảnh / title / fusion | Item ảnh và title mâu thuẫn | Fusion đúng trên item mâu thuẫn | Fusion chọn đúng khi chỉ một modality đúng | Fusion theo ảnh / theo title | Nhóm lỗi E |
|---|---|---|---|---|---|---|---|
| Mới: image matched + text + fusion CUDA | `results/a3/analysis_matched_seed42` | 0.9106 / 0.9247 / 0.9483 | 100 (9.41%) | 88.0% | 87/99 (87.88%) | 39 / 59 | 10 |
| Cũ: image full fine-tune + text + fusion MPS | `results/a3/analysis` | 0.8937 / 0.9247 / 0.9398 | 101 (9.5%) | 79.21% | 80/99 (80.81%) | 37 / 63 | 11 |
| Image cũ + text + fusion CUDA | `results/a3/gated/analysis_simple_seed42_cuda` | 0.8937 / 0.9247 / 0.9483 | 101 (9.5%) | 83.17% | 84/99 (84.85%) | 39 / 61 | 4 |

Nhóm lỗi E: ảnh và title đều đúng nhưng fusion sai. Số item trong nhóm phụ thuộc model ảnh dùng để phân tích (image-only matched đúng nhiều item hơn bản cũ, nên nhiều item rơi vào nhóm "cả hai đúng" hơn). Chi tiết từng bộ trong `summary.md` của thư mục tương ứng.

## Hạn chế

- **Vùng xám pHash:** khoảng 11% item test có ảnh train cách ≤ 6 bit pHash (ngoài ngưỡng gộp nhóm 4 bit); phần lớn là sản phẩm khác nhau chụp cùng kiểu, một số là biến thể cùng mẫu. Bỏ các item này không đổi kết luận (mục Kiểm tra leakage).
- **3 seed:** đủ để xem dấu của Δ có nhất quán không, chưa đủ cho kiểm định thống kê; chênh lệch dưới khoảng 0,5 điểm macro-F1 nằm trong dao động giữa các seed.
- **Khác biệt cách train còn lại** giữa text-only và fusion (AMP, dropout của block đóng băng, head): mục So sánh cách train.
- **Không có item thiếu modality** trong split; ablation che modality là ước lượng gần nhất, và head chưa từng thấy vector 0 khi train.
- **Phân tích modality và ablation cũ** (`results/a3/analysis/`, `results/a3/ablation/`) dùng checkpoint MPS; bản mới trên CUDA ở `results/a3/analysis_matched_seed42/` và `results/a3/ablation_cuda/`.
- **Text-only seed 42** không lưu môi trường lúc train; máy train được suy ra từ việc train lại cho kết quả trùng từng bit.

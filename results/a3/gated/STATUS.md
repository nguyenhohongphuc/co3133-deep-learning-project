# A3: improved fusion (gated) — trạng thái hàng chờ

Cập nhật: 2026-12-01 03:12:26. Tạo bởi `scripts/a3_gated_status.py` từ hàng chờ `scripts/a3_gated_queue.sh`.

Mọi lần train ở đây chạy trên **cùng máy (CUDA, RTX 4060 Laptop GPU, AMP bật)**. Simple fusion được train lại trên máy này (`concat_seed42_cuda`) làm mốc chính. Lưu ý: phân tích modality trong `results/a3/analysis/` và ablation che modality trong `results/a3/ablation/` dùng **checkpoint simple fusion cũ train trên Apple MPS** (`outputs/a3_fusion/concat_seed42`, checkpoint tải từ Drive `a3_fusion_checkponits/best.pt`), không phải các lần chạy trong file này.

Chọn cấu hình gated **chỉ theo val macro-F1** của lưới λ ∈ {0.3, 1.0} × gate ∈ {scalar, vector} (seed 42); tập test chỉ được chạy sau khi đã chọn.

## Các lần chạy

| Bước | Lần chạy | Loại | Trạng thái | Thời gian (phút) | Log |
|---|---|---|---|---|---|
| 1 | concat_seed42_cuda | train | ok | 9.6 | `results/a3/gated/logs/train_concat_seed42_cuda.log` |
| 2 | gated_scalar_lam0.3_seed42 | train | ok | 8.4 | `results/a3/gated/logs/train_gated_scalar_lam0.3_seed42.log` |
| 2 | gated_scalar_lam1.0_seed42 | train | ok | 8.9 | `results/a3/gated/logs/train_gated_scalar_lam1.0_seed42.log` |
| 2 | gated_vector_lam0.3_seed42 | train | ok | 8.9 | `results/a3/gated/logs/train_gated_vector_lam0.3_seed42.log` |
| 2 | gated_vector_lam1.0_seed42 | train | ok | 8.9 | `results/a3/gated/logs/train_gated_vector_lam1.0_seed42.log` |
| 4 | gated_fixed_lam0.3_seed42 | train | ok | 8.8 | `results/a3/gated/logs/train_gated_fixed_lam0.3_seed42.log` |
| 5 | concat_seed42_cuda | test | ok | 0.3 | `results/a3/gated/logs/test_concat_seed42_cuda.log` |
| 5 | gated_vector_lam0.3_seed42 | test | ok | 0.3 | `results/a3/gated/logs/test_gated_vector_lam0.3_seed42.log` |
| 5 | gated_fixed_lam0.3_seed42 | test | ok | 0.3 | `results/a3/gated/logs/test_gated_fixed_lam0.3_seed42.log` |
| 5 | simple_seed42_cuda | analysis | ok | 0.1 | `results/a3/gated/logs/analysis_simple_seed42_cuda.log` |
| 5 | gated_seed42 | analysis | ok | 0.1 | `results/a3/gated/logs/analysis_gated_seed42.log` |
| 5 | gated_seed42 | gate | ok | 0.1 | `results/a3/gated/logs/gate_gated_seed42.log` |
| 6 | concat_seed43_cuda | train | ok | 8.6 | `results/a3/gated/logs/train_concat_seed43_cuda.log` |
| 6 | concat_seed43_cuda | test | ok | 0.5 | `results/a3/gated/logs/test_concat_seed43_cuda.log` |
| 6 | gated_vector_lam0.3_seed43 | train | ok | 9.0 | `results/a3/gated/logs/train_gated_vector_lam0.3_seed43.log` |
| 6 | gated_vector_lam0.3_seed43 | test | ok | 0.3 | `results/a3/gated/logs/test_gated_vector_lam0.3_seed43.log` |
| 7 | concat_seed44_cuda | train | ok | 8.8 | `results/a3/gated/logs/train_concat_seed44_cuda.log` |
| 7 | concat_seed44_cuda | test | ok | 0.3 | `results/a3/gated/logs/test_concat_seed44_cuda.log` |
| 7 | gated_vector_lam0.3_seed44 | train | ok | 8.9 | `results/a3/gated/logs/train_gated_vector_lam0.3_seed44.log` |
| 7 | gated_vector_lam0.3_seed44 | test | ok | 0.3 | `results/a3/gated/logs/test_gated_vector_lam0.3_seed44.log` |

## Validation (checkpoint tốt nhất theo val macro-F1)

| Lần chạy | Cấu hình | Seed | Val accuracy | Val macro-F1 | Epoch tốt nhất / đã chạy | Thời gian train (phút) | Tham số |
|---|---|---|---|---|---|---|---|
| concat_seed42_cuda | simple (concat) | 42 | 0.9793 | 0.9824 | 12 / 15 | 9.4 | 90,595,148 |
| gated_scalar_lam0.3_seed42 | gated scalar, λ=0.3 | 42 | 0.9398 | 0.9456 | 10 / 14 | 8.1 | 90,662,245 |
| gated_scalar_lam1.0_seed42 | gated scalar, λ=1.0 | 42 | 0.9426 | 0.9483 | 12 / 15 | 8.7 | 90,662,245 |
| gated_vector_lam0.3_seed42 | gated vector, λ=0.3 | 42 | 0.9746 | 0.9783 | 14 / 15 | 8.6 | 90,678,820 |
| gated_vector_lam1.0_seed42 | gated vector, λ=1.0 | 42 | 0.9727 | 0.9765 | 14 / 15 | 8.7 | 90,678,820 |
| gated_fixed_lam0.3_seed42 | gated fixed, λ=0.3 | 42 | 0.9784 | 0.9817 | 11 / 15 | 8.5 | 90,629,220 |
| concat_seed43_cuda | simple (concat) | 43 | 0.9746 | 0.9781 | 9 / 13 | 8.3 | 90,595,148 |
| gated_vector_lam0.3_seed43 | gated vector, λ=0.3 | 43 | 0.9765 | 0.9799 | 11 / 15 | 8.7 | 90,678,820 |
| concat_seed44_cuda | simple (concat) | 44 | 0.9784 | 0.9814 | 11 / 15 | 8.5 | 90,595,148 |
| gated_vector_lam0.3_seed44 | gated vector, λ=0.3 | 44 | 0.9774 | 0.9808 | 11 / 15 | 8.6 | 90,678,820 |

**Cấu hình gated được chọn theo val:** `gated_vector_lam0.3_seed42` (gate vector, λ=0.3, val macro-F1 0.9783). Fixed gate (ablation) dùng cùng λ.

## Test

| Lần chạy | Cấu hình | Test accuracy | Test macro-F1 | Thời gian suy luận (s) | ms/mẫu | Gate trung bình |
|---|---|---|---|---|---|---|
| concat_seed42_cuda | simple (concat) | 0.9483 | 0.9547 | 3.7 | 3.44 | — |
| gated_vector_lam0.3_seed42 | gated vector, λ=0.3 | 0.9351 | 0.9436 | 3.3 | 3.11 | 0.687 |
| gated_fixed_lam0.3_seed42 | gated fixed, λ=0.3 | 0.9360 | 0.9445 | 3.3 | 3.14 | 0.500 |
| concat_seed43_cuda | simple (concat) | 0.9389 | 0.9468 | 9.4 | 8.81 | — |
| gated_vector_lam0.3_seed43 | gated vector, λ=0.3 | 0.9379 | 0.9459 | 3.6 | 3.37 | 0.678 |
| concat_seed44_cuda | simple (concat) | 0.9379 | 0.9463 | 3.6 | 3.37 | — |
| gated_vector_lam0.3_seed44 | gated vector, λ=0.3 | 0.9407 | 0.9488 | 3.6 | 3.40 | 0.671 |

## So sánh theo 2 bước (test, seed 42)

1. Simple → fixed gate (tác dụng của 2 đầu phụ và phép chiếu, gate cố định 0.5): -1.02 điểm macro-F1, -1.22 điểm accuracy.
2. Fixed gate → learned gate (tác dụng của gate học được): -0.09 điểm macro-F1, -0.09 điểm accuracy.
Tổng simple → learned gate: -1.10 điểm macro-F1, -1.32 điểm accuracy.
Chỉ một seed cho bước 1 (fixed gate chỉ chạy seed 42), nên chênh lệch nhỏ cần đọc cùng bảng nhiều seed dưới đây.

## Nhiều seed (test, mean ± độ lệch chuẩn mẫu)

| Model | Accuracy | Macro-F1 | Các lần chạy |
|---|---|---|---|
| Simple fusion | 0.9417 ± 0.0057 (n=3) | 0.9493 ± 0.0047 (n=3) | concat_seed42_cuda, concat_seed43_cuda, concat_seed44_cuda |
| Gated (vector, λ=0.3) | 0.9379 ± 0.0028 (n=3) | 0.9461 ± 0.0026 (n=3) | gated_vector_lam0.3_seed42, gated_vector_lam0.3_seed43, gated_vector_lam0.3_seed44 |

## Phân bố gate (gated_vector_lam0.3_seed42, tập test)

Nguồn: `outputs/a3_fusion/gated_vector_lam0.3_seed42/evaluation_best_test/predictions.csv`. g là trọng số dành cho ảnh (1 − g cho title); gate vector lấy trung bình theo chiều. Histogram: `results/a3/gated/gate_histogram.png`.

- Toàn bộ 1063 item: trung bình 0.687 ± 0.052, trung vị 0.694, khoảng 10–90% [0.615, 0.754], min 0.507, max 0.778; 100.0% item có g > 0.5 (nghiêng về ảnh).
- Fusion đúng: g trung bình 0.687 (n=994); fusion sai: 0.678 (n=69).

| Lớp | n | g trung bình | Độ lệch chuẩn | % g > 0.5 |
|---|---|---|---|---|
| BOOT | 91 | 0.651 | 0.011 | 100.0 |
| CHAIR | 125 | 0.660 | 0.024 | 100.0 |
| FINEEARRING | 72 | 0.703 | 0.017 | 100.0 |
| FINENECKLACEBRACELETANKLET | 94 | 0.751 | 0.014 | 100.0 |
| FINERING | 90 | 0.755 | 0.010 | 100.0 |
| HANDBAG | 68 | 0.581 | 0.020 | 100.0 |
| RUG | 82 | 0.721 | 0.006 | 100.0 |
| SANDAL | 85 | 0.700 | 0.011 | 100.0 |
| SHOES | 125 | 0.670 | 0.021 | 100.0 |
| SOFA | 97 | 0.624 | 0.029 | 100.0 |
| TABLE | 74 | 0.710 | 0.028 | 100.0 |
| WALL_ART | 60 | 0.734 | 0.011 | 100.0 |

g theo nhóm của phân tích modality (nhóm đúng/sai ảnh, title, fusion; và đồng ý/mâu thuẫn):

| Nhóm | n | g trung bình |
|---|---|---|
| (ảnh và title mâu thuẫn) | 101 | 0.682 |
| (ảnh và title đồng ý) | 962 | 0.687 |
| all_wrong | 39 | 0.679 |
| both_correct | 908 | 0.688 |
| both_correct_fusion_wrong | 9 | 0.664 |
| fusion_only | 8 | 0.665 |
| image_rescue | 26 | 0.660 |
| image_right_fusion_wrong | 7 | 0.685 |
| text_rescue | 52 | 0.690 |
| text_right_fusion_wrong | 14 | 0.682 |

Trên các item ảnh và title mâu thuẫn, g trung bình theo việc fusion đoán trùng với ai:

| Fusion đoán trùng với | n | g trung bình |
|---|---|---|
| image | 39 | 0.666 |
| neither | 3 | 0.696 |
| text | 59 | 0.691 |

- Phân tích modality `simple_seed42_cuda` (`results/a3/gated/analysis_simple_seed42_cuda/summary.md`): trên 101 item ảnh và title mâu thuẫn, fusion đúng 83.17%, chọn đúng 84.85% khi chỉ một modality đúng; nhóm lỗi E (ảnh và title đều đúng, fusion sai): 4 item.
- Phân tích modality `gated_seed42` (`results/a3/gated/analysis_gated_seed42/summary.md`): trên 101 item ảnh và title mâu thuẫn, fusion đúng 77.23%, chọn đúng 78.79% khi chỉ một modality đúng; nhóm lỗi E (ảnh và title đều đúng, fusion sai): 9 item.

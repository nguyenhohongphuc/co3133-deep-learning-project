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

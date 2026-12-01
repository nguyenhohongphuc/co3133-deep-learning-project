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

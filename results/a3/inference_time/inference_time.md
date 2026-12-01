## Thời gian suy luận (test, seed 42)

Tạo bởi `scripts/a3_inference_time.py` trên NVIDIA GeForce RTX 4060 Laptop GPU, torch 2.14.1+cu126. Đầu-cuối: đi hết 1063 item test, batch 32, workers 0, gồm đọc ảnh, tiền xử lý, tokenize và forward; 1 batch làm nóng, trung vị của 3 lần. Forward thuần: một batch 32 cố định, không tính đọc dữ liệu.

| Model | AMP fp16 | Tham số | Đầu-cuối (s) | Đầu-cuối (ms/mẫu) | Forward thuần (ms/mẫu) |
|---|---|---|---|---|---|
| Image-only matched | có | 23,532,620 | 2.84 | 2.67 | 0.883 |
| Text-only | không (fp32) | 66,372,108 | 0.51 | 0.48 | 0.472 |
| Simple fusion (CUDA) | có | 90,595,148 | 3.89 | 3.66 | 1.306 |
| Gated (vector, λ = 0.3) | có | 90,678,820 | 3.87 | 3.64 | 1.370 |

Text-only không mở file ảnh nên thời gian đầu-cuối nhỏ hơn hẳn; phần lớn thời gian của image-only và fusion là đọc và tiền xử lý ảnh trên CPU (workers 0).

# A3 — Refactor data loader và tiện ích train (nhánh `refactor-a3`)

Ghi lại quá trình dọn code trùng lặp của A3, gồm ba đợt:

- **Đợt 1 (mục 1–4):** gộp phần đọc dữ liệu về `src/a3/data.py`.
- **Đợt 2 (mục 7):** gộp các hàm tiện ích khi train/evaluate về `src/a3/engine.py`, tách phần test của text-only ra script riêng, sửa script phụ và dọn dẹp.
- **Đợt 3 (mục 8):** chuyển image-only vào cấu trúc chung (`src/a3/models/`, `src/a3/image_engine.py`, `scripts/`, `configs/`, `notebooks/`), bỏ thư mục code `src/a3_image_only/`.

Mục 5 (cấu trúc) và mục 6 (cách dùng) mô tả trạng thái **sau cả ba đợt**.

Thời gian: 29–30/11/2026. Nhánh: `refactor-a3`, tách từ `988f6f0` (tag `a3-draft`, code nộp Draft A3 M2).
Các commit chưa được push.

## 1. Vì sao refactor

Trước refactor, ba model của A3 đọc dữ liệu bằng ba bản code khác nhau:

| Bản | Ai dùng | Đặc điểm |
|---|---|---|
| `src/a3/data.py` | text-only | `load_split` (kiểm tra cột, số dòng, nhãn, leakage `item_id`/`group_id`), `ABODataset` trả dict, `TextCollator`. Transform ảnh `PadToSquare` + ColorJitter **không model nào dùng**. |
| `src/a3/fusion_data.py` | fusion, test | Gọi `load_split` rồi kiểm tra thêm (labels.json, title rỗng, ảnh tồn tại, leakage `image_id`/sha256/title). Có `Letterbox`, `image_transform`, `repo_path`, `split_fingerprint`. |
| `src/a3_image_only/dataset.py` | image-only, 3 notebook | Viết lại từ đầu bằng pandas, có `Letterbox` riêng, `resolve_image`, leakage 8 cột. Mẫu trả về tuple `(x, label, index)`. Import phẳng (`from utils import ...`), đường dẫn ảnh ghi cứng `D:\HK261\...`. |

Hệ quả: cùng một kiểm tra và cùng một transform bị viết 2–3 lần; docstring của `data.py` ghi "cả ba model dùng cùng một transform" nhưng thực tế không đúng.

## 2. Nguyên tắc

1. **Không đổi dữ liệu đưa vào model.** Tensor ảnh, thứ tự dòng, nhãn phải giống hệt bản cũ. Gặp chỗ khác nhau ảnh hưởng tới dữ liệu thì dừng lại hỏi nhóm trước khi làm.
2. **Có lưới an toàn trước khi sửa** (bước 0), và sau **mỗi** bước chạy lại 3 kiểm tra:
   1. `python -m scripts.a3_check_data_equivalence` — dữ liệu ra phải giống bản tham chiếu (chênh 0) và digest giống mốc;
   2. `python -m unittest tests.test_a3_fusion -v` — 6 test pass (env `co3133` chưa có `pytest`; cùng các TestCase đó);
   3. `python -m src.a3.data` — batch text-only chạy được, kể cả khi trỏ `--image-root` vào thư mục rỗng (text-only không mở ảnh).
3. **Mỗi bước một commit**, chỉ `git add` đúng file của bước đó.

Chuẩn bị: để so tensor cần ảnh thật, nên đã tải đúng 8.739 ảnh mà các split dùng vào `data/raw/abo/images/small/` bằng hàm `download_images` của `scripts/a3_download_abo.py` (không chạy `a3_prepare_abo.py`, vì script đó ghi đè file split chung). Trên Python 3.10 hàm này lỗi "Invalid source path" khi nhiều luồng cùng tạo thư mục; cách tránh là tạo sẵn các thư mục con trước khi tải.

## 3. Các bước

Mốc digest của dữ liệu: `9255b2095dd2609715f704b1f39c013dc3b06f5b494babb4196da92c86f56548`. Digest này giữ nguyên qua mọi bước.

| Bước | Commit | Đã đổi gì | Vì sao không đổi kết quả |
|---|---|---|---|
| 0 | `efd1d4a` | Thêm `scripts/a3_check_data_equivalence.py`: so loader của `src/a3` với loader image-only (id, nhãn, title, đường dẫn ảnh, tensor không augment của toàn bộ 10.627 dòng, 200 mẫu train có augment cùng seed) và tính digest sha256. | Chỉ thêm script kiểm tra, không sửa loader. |
| A | `9922b89` | Chép nguyên văn `Letterbox` và `image_transform` từ `fusion_data.py` sang `data.py`. Xoá `PadToSquare`, `build_image_transform`, `PAD_COLOR`, `TRAIN_COLOR_JITTER`, dòng TODO; sửa docstring. `ABODataset` mặc định dùng `image_transform(train=False)`. | Không model nào dùng transform bị xoá: fusion truyền `image_transform` tường minh, text-only không mở ảnh. Đã `diff` đoạn chép: giống từng byte. |
| B | `e6c8322` | Chuyển `REPO`, `repo_path`, `split_fingerprint` sang `data.py`; thêm `resolve_image` (từ image-only) và tham số `images_dir=None` cho `ABODataset`. | `images_dir=None` thì đường dẫn vẫn là `image_root / image_path` như cũ, nên config và checkpoint fusion (`image_root: .`) không bị ảnh hưởng. Fingerprint tính lại khớp với `outputs/a3_fusion/concat_seed42/run_config.json`. |
| C | `721f403` | Gộp mọi kiểm tra vào `load_split` (chi tiết ở mục 4). Thêm `load_labels`, `LEAKAGE_COLUMNS`, tham số `check_images=False`. | Kiểm tra chỉ báo lỗi khi dữ liệu sai, không sửa hay sắp xếp lại dòng nào. Split thật qua hết mọi kiểm tra. |
| D | `d4abfd8` | `fusion_data.py` thành file trung gian: chỉ import lại từ `data.py`, giữ nguyên các tên đang dùng. `load_fusion_splits` chỉ gọi `load_split(..., check_images=...)` rồi trả `(splits, labels)`. | Fusion dùng đúng các hàm/class định nghĩa trong `data.py` thay vì bản chép. |
| E | (không commit) | Yêu cầu thêm `src/a3/data.py` vào `source_sha256` của `scripts/a3_train_fusion.py`: đã có sẵn. | — |
| F | `bbb8b0b` | Script so sánh lấy loader image-only gốc thẳng từ tag `a3-draft` bằng `git show` (tham số `--ref-rev`). | Chỉ đổi chỗ lấy bản tham chiếu, để mốc vẫn cố định khi thư mục `src/a3_image_only/` bị sửa. |
| G | `ed4aa98` | Image-only dùng `src/a3/data.py`: `dataset.py` chỉ còn phần nối (DataFrame cho evaluate/notebook, `make_loader` = `ABODataset` + `image_transform` + `TextCollator(tokenizer=None)`); batch là dict; `engine`/`evaluate` theo `item_id` thay vì số thứ tự dòng; import tuyệt đối (`src.a3_image_only.*`); `Config.image_root` mặc định `data/raw/abo/images/small`; `image_transform` thêm `size=224`; sửa dòng import trong 3 notebook và lệnh chạy trong README. | DataFrame, toàn bộ batch test và 20 batch train đầu (shuffle + augment, cùng seed như `train.py`) giống hệt bản gốc. Chạy train + evaluate bằng code cũ và code mới (CPU, ResNet-18 khởi tạo ngẫu nhiên, 96/48/64 ảnh, 2 epoch): history, trọng số `best.pt`/`last.pt`, trạng thái RNG, metric và 4 file CSV kết quả giống hệt. |
| H | `7aa11b9` | Xoá `fusion_data.py`. `load_fusion_splits`, `make_dataset`, `make_collator` chuyển sang `fusion_engine.py`; các script, test, script so sánh import thẳng từ `src.a3.data`. `a3_train_fusion.py` bỏ file đã xoá khỏi `source_sha256`. | Ba hàm giữ nguyên chữ ký và thân hàm; ba kiểm tra như các bước trước. |

## 4. Các kiểm tra trong `load_split` sau khi gộp

`load_split(split_dir, *, image_root=".", images_dir=None, check_images=False)`

- Từng split: đủ cột bắt buộc (thêm `image_id`), các cột bắt buộc không rỗng, đúng số dòng cố định (8501/1063/1063), cột `split` khớp tên file, không trùng `item_id` trong cùng split, có đủ 12 lớp.
- Nhãn: nằm trong [0, 12), mỗi `product_type` chỉ ứng với một label, khớp `labels.json` (12 nhãn liên tục).
- Leakage giữa các split theo `item_id`, `group_id`, `image_id`, `image_path`, `image_sha256`, `pixel_sha256`, `phash`, `title` (title không phân biệt hoa thường). Cột nào không có trong CSV thì bỏ qua. **`image_id` trùng trong cùng một split vẫn được phép** (nhóm cố ý giữ: 1455/229/204 dòng).
- `check_images=True`: đường dẫn ảnh không trỏ ra ngoài thư mục ảnh, file tồn tại; thiếu thì báo số file và vài ví dụ.

Đã thử làm hỏng bản sao của split theo 15 cách (title rỗng, nhãn lệch `labels.json`, thiếu lớp, trùng `item_id`, leakage theo title khác hoa thường / phash / sha256 / image_path, thiếu ảnh, đường dẫn trỏ ra ngoài…): cả 15 đều được báo đúng, và trường hợp `image_id` trùng trong cùng split được cho qua.

Khác với trước (không ảnh hưởng tensor):

- Kiểm tra "đường dẫn ảnh trỏ ra ngoài" chỉ chạy khi `check_images=True`; trước đây `load_fusion_splits` luôn chạy. Train/evaluate fusion dùng mặc định `True` nên vẫn được kiểm tra.
- `image_id` và các mã sha256 so chính xác; trước đây fusion so không phân biệt hoa thường. ID của ABO có phân biệt hoa thường.
- Image-only giờ cũng bị kiểm tra số dòng cố định.

## 5. Cấu trúc sau refactor (sau cả ba đợt)

```
src/a3/data.py                 # loader chung: load_split, load_labels, ABODataset, TextCollator,
                               # Letterbox, image_transform, repo_path, split_fingerprint, resolve_image
src/a3/engine.py               # dùng chung: read_config, seed, device, ghi file/checkpoint atomic,
                               # confusion_matrix, classification_metrics, accuracy_macro_f1
src/a3/image_engine.py         # image-only: read_image_config, settings, load_splits, make_loader, run_epoch
src/a3/fusion_engine.py        # fusion: read_config, load_fusion_splits, make_loader, run_epoch, checkpoint
src/a3/models/image_only.py    # build_image_model (ResNet + Dropout + Linear)
src/a3/models/text_only.py     # TextEncoder, TextClassifier
src/a3/models/fusion.py        # FusionClassifier
configs/a3_image_only.yaml     # configs/a3_text_only.yaml, configs/a3_fusion.yaml
scripts/a3_train_image.py      scripts/a3_evaluate_image.py
scripts/a3_train_text.py       scripts/a3_evaluate_text.py     # train chỉ train; evaluate bắt buộc --split
scripts/a3_train_fusion.py     scripts/a3_evaluate_fusion.py
scripts/a3_overfit32.py        scripts/a3_token_lengths.py     # đọc split qua load_split, đường dẫn từ config
scripts/a3_check_data_equivalence.py   # lưới an toàn, tham chiếu = tag a3-draft
notebooks/a3_image_only_0{1,2,3}_*.ipynb
tests/test_a3_engine.py        tests/test_a3_fusion.py
src/a3_image_only/README.md    # chỉ còn README (nguồn dữ liệu, đoạn AI disclosure)
```

Đã xoá: `src/a3/fusion_data.py`, `src/a3/trainer.py`, `src/a3_image_only/*.py` (gồm `model.py`, `utils.py`, `config.py`, `dataset.py`, `engine.py`, `train.py`, `evaluate.py`, `__init__.py`).

## 6. Cần biết khi dùng

Chạy mọi lệnh từ thư mục gốc repo, trong env `co3133`.

- **Image-only** (lệnh `python train.py` trong `src/a3_image_only/` và `python -m src.a3_image_only.*` không còn):
  ```
  python -m scripts.a3_train_image configs/a3_image_only.yaml --workers 4 [--resume]
  python -m scripts.a3_evaluate_image configs/a3_image_only.yaml [--output-dir <thư mục chứa best.pt>]
  ```
  Đổi đường dẫn bằng `--image-root`, `--split-dir`, `--output-dir` hoặc sửa YAML. `evaluate` ghi kết quả vào chính `output_dir`, nên khi đánh giá một `best.pt` lấy từ máy khác thì đặt nó ở thư mục riêng, không trỏ vào `results/a3_image_only/resnet50` (sẽ ghi đè kết quả đã commit).
  `--resume` từ một `last.pt` cũ có đường dẫn khác sẽ bị từ chối (config phải giống hệt).
- **Text-only:**
  ```
  python -m scripts.a3_train_text configs/a3_text_only.yaml
  python -m scripts.a3_evaluate_text results/a3/text_only_seed42/best.pt --split validation|test
  ```
- **Fusion:** như trước (`scripts/a3_train_fusion.py`, `scripts/a3_evaluate_fusion.py`).
- Notebook image-only nằm ở `notebooks/`; tự tìm gốc repo nên mở từ đâu cũng được.
- Kiểm tra lại toàn bộ (cần git và ảnh):
  ```
  python -m scripts.a3_check_data_equivalence
  python -m unittest tests.test_a3_engine tests.test_a3_fusion -v
  python -m src.a3.data
  ```

## 7. Đợt 2: `src/a3/engine.py`, text-only, script phụ, dọn dẹp

### 7.1. Quyết định của nhóm trước khi làm

- **Giữ nguyên cách train của từng model.** Không gộp `run_epoch`; không đổi optimizer, learning rate, scheduler, AMP, grad clip, freeze/unfreeze của model nào. Ba model đang train theo ba cách khác nhau (bảng dưới), đây là thiết kế thí nghiệm chứ không phải code trùng; việc thống nhất để so sánh có kiểm soát sẽ quyết định riêng.
- Xoá `src/a3/trainer.py` (rỗng) và `text_emb_*.npy`; giữ `text_logits_*.npy`, `ids_*.csv`.
- Chưa xoá `src/a3_image_only/utils.py`, `engine.py`.
- Giữ `TextClassifier.freeze_encoder` / `unfreeze_last` (giao diện chung của nhóm); script text-only gọi hai hàm này.
- Đồng ý dời `outputs/` và `results/a3_image_only/` về `results/a3/runs/<model>_seed<N>/`, nhưng **làm sau khi chạy xong thí nghiệm Final**.
- **Macro-F1 lấy trung bình bằng `numpy.mean`** (khớp sklearn từng bit). Xem mục 7.3.

| | Image-only | Text-only | Fusion |
|---|---|---|---|
| Optimizer | AdamW, lr 1e-4, wd 1e-4 | head 1e-3, 2 layer cuối BERT 2e-5, wd 0.01 | head 1e-3, ResNet + BERT 2e-5, wd 0.01 |
| Phần được train | Toàn bộ ResNet-50 từ epoch 1 | 2 epoch chỉ head, sau đó mở 2 layer cuối BERT | 2 epoch chỉ head, sau đó mở layer4 ResNet + 2 layer cuối BERT |
| Scheduler | Cosine theo epoch | Cosine theo batch | Cosine theo batch, bỏ bước khi AMP tràn số |
| Grad clip / AMP | Không / có | 1.0 / không | 1.0 / có |
| Dừng sớm | Không (chạy đủ 15 epoch, lấy best) | Patience 4 | Patience 4 |

### 7.2. Các bước

Sau mỗi bước chạy lại: `python -m scripts.a3_check_data_equivalence` (digest vẫn `9255b209…`), `python -m unittest tests.test_a3_fusion -v` (6 test), `python -m unittest tests.test_a3_engine -v` (8 test), `python -m src.a3.data` (text-only không cần ảnh). Tất cả đều đạt ở mọi bước.

| Bước | Commit | Đã đổi gì | Kiểm tra riêng |
|---|---|---|---|
| 1 | `a941508` | Thêm `src/a3/engine.py`: `seed_all`, `seed_worker`, `choose_device` (cuda > mps > cpu), `to_device`, `write_json` / `write_csv` / `save_checkpoint` ghi qua file tạm rồi đổi tên (atomic), `confusion_matrix`, `classification_metrics` (accuracy, macro-F1, precision/recall/F1 từng lớp, confusion matrix). Thêm `tests/test_a3_engine.py`. | Metric khớp sklearn từng bit trên 300 bộ dự đoán ngẫu nhiên (có lớp vắng). Trên dự đoán test thật đã lưu của fusion, image-only, text-only: ra đúng accuracy / macro-F1 đã lưu. Thử thay bằng `torch.mean` thì test báo lỗi, tức test đủ nhạy. |
| 2 | `a676b49` | `scripts/a3_train_text.py` dùng `engine.py`, gọi `model.freeze_encoder()` / `model.unfreeze_last(n)`, không chạy test nữa; `best.pt` lưu thêm config, labels, fingerprint split, epoch, `best_val_f1`; ghi `training_summary.json` thay cho `result.json`. Thêm `scripts/a3_evaluate_text.py` (bắt buộc `--split validation\|test`). | Train lại seed 42: 13 epoch, `log.csv` và trọng số `best.pt` **giống hệt từng bit** lần chạy script cũ trên cùng máy; test acc 0.9247412982126059, macro-F1 0.9356515136144798, **đúng bằng** `result.json` đã commit; logits test giống từng bit. Script evaluate mới chạy với `best.pt` cũ cũng ra đúng các số đó. |
| 3 | `24b65ab` | `scripts/a3_overfit32.py`, `scripts/a3_token_lengths.py` đọc split qua `load_split`, lấy thư mục dữ liệu, tokenizer, revision, `max_length`, seed, thư mục kết quả từ `configs/a3_text_only.yaml`. Hằng số của phép thử giữ nguyên (overfit: 32 mẫu, lr 1e-4, 100 bước; token_lengths: ngưỡng `--max-length` mặc định 64). | `overfit32`: dãy loss/acc giống hệt bản cũ. `token_lengths`: bảng giống từng byte `results/a3/tables/a3_token_lengths.csv`, hình giống từng pixel, nội dung in ra giống hệt. |
| 4 | `4f79029` | `fusion_engine.py` bỏ bản riêng của các hàm tiện ích, import từ `engine.py` và cung cấp lại cùng tên (script, test không phải sửa); `save_checkpoint` của fusion giữ nội dung riêng nhưng ghi qua `engine.save_checkpoint`. Image-only lấy `seed_all`, `seed_worker`, `write_json`, `save_checkpoint` từ `engine.py`; `utils.py` chỉ còn `metrics()` (tính bằng engine, vẫn chỉ trả `accuracy`, `macro_f1`). Image-only thêm `--image-root`, `--split-dir`, `--output-dir`. | Chạy train + evaluate image-only bằng code `a3-draft` và code mới (CPU, ResNet-18 khởi tạo ngẫu nhiên, 96/48/64 ảnh, 2 epoch): history, trọng số, trạng thái RNG, metric, 4 file CSV giống hệt. Test train/evaluate của fusion pass. |
| 5 | `18b0a18` | `a3_requirements.txt` lấy phiên bản từ `pip freeze` của `co3133` (Python 3.10.21, torch 2.14.1 / torchvision 0.29.1 bản CUDA 12.6), thêm pandas, scikit-learn, tqdm và các gói của transformers, bỏ `reportlab`. `.gitignore` thêm `*.npy`. README: Python 3.10 / `co3133`, bỏ lệnh gọi `scripts/a3_export_proposal.py` (không tồn tại). `image_transform` dùng `IMAGE_SIZE`, `IMAGENET_MEAN`, `IMAGENET_STD`. Xoá cục bộ `src/a3/trainer.py` và `text_emb_*.npy` (chưa được track nên không nằm trong commit). | Digest dữ liệu không đổi. `pip install --dry-run` trên `co3133`: cả 13 gói đã đúng phiên bản. |
| 6 | `fead8de` | Bỏ import không dùng: `Config` trong `train.py`/`evaluate.py` của image-only (sót lại sau bước 4), cùng `time`, `numpy`, `defaultdict` thừa có sẵn từ trước. Dọn khoảng 1 GB file tạm của các lần chạy so sánh (ngoài repo). | Train + evaluate image-only cũ và mới vẫn giống hệt; các kiểm tra chung đều đạt. |

### 7.3. Khác biệt cần biết (không đổi kết quả đã nộp)

- **Macro-F1 của fusion:** cách cũ lấy trung bình bằng `torch.mean`, nay dùng `numpy.mean` như sklearn. Hai cách cộng theo thứ tự khác nhau nên lệch 1 bit cuối (~1e-16) ở khoảng 51% bộ dự đoán. Số test đã lưu của fusion vẫn khớp; các lần chạy sau có thể lệch ở bit cuối. Chọn epoch tốt nhất chỉ đổi nếu hai epoch cách nhau dưới 1e-16.
- **File JSON của image-only** giờ có thêm dấu xuống dòng ở cuối; nội dung giống hệt.
- **Text-only tách train và test:**
  ```
  python -m scripts.a3_train_text configs/a3_text_only.yaml
  python -m scripts.a3_evaluate_text results/a3/text_only_seed42/best.pt --split test
  ```
  Kết quả evaluate nằm trong `evaluation_best_<split>/`: `metrics.json`, `per_class.csv`, `predictions.csv` (có `item_id`), `errors.csv`, `confusion_matrix.csv` / `.png`, `text_logits_<split>.npy`, `ids_<split>.csv`; thêm `--export-features` để xuất embedding 768 chiều.
- DataLoader train của text-only vẫn xáo trộn bằng RNG chung của torch (không thêm `generator`), để giữ đúng thứ tự batch như trước.

## 8. Đợt 3: chuyển image-only vào cấu trúc chung

Yêu cầu: giữ nguyên cách train của image-only (optimizer, lr, scheduler, AMP, không freeze). Làm theo hai giai đoạn, dừng lại chờ nhóm đồng ý giữa hai giai đoạn và trước khi xoá thư mục.

### 8.1. Các bước

Sau mỗi bước chạy lại: `python -m scripts.a3_check_data_equivalence` (tensor chênh 0, digest như mốc), `python -m unittest tests.test_a3_engine tests.test_a3_fusion -v`. Tất cả đều đạt ở mọi bước.

| Bước | Commit | Đã đổi gì | Kiểm tra riêng |
|---|---|---|---|
| 1 | `08a7c7c` | `src/a3_image_only/model.py` (thực ra là hàm `build_model`, không phải class) dời sang `src/a3/models/image_only.py` thành `build_image_model(backbone, num_classes, dropout, pretrained)`. Vẫn trả về đúng model ResNet của torchvision (không bọc thêm lớp) để tên trọng số giữ nguyên (`fc.1.weight`…) và checkpoint cũ load được với `strict=True`. Notebook 01 sửa import. | (i) Hàm cũ và mới với cùng seed, ResNet-50/18, trọng số ngẫu nhiên và ImageNet: tên, shape, giá trị trọng số giống nhau, load chéo `strict=True` được. (ii) `best.pt` ResNet-50 do code `a3-draft` train, code mới load `strict=True` rồi evaluate: `test_metrics.json` và 4 file CSV giống từng byte kết quả code cũ đã lưu. (iii) Train + evaluate ResNet-50 cũ và mới (CPU, 96/48/64 ảnh, 2 epoch): giống hệt. |
| 2 | `e0ec420` | `metrics()` (hàm duy nhất còn trong `src/a3_image_only/utils.py`) chuyển vào `engine.py` thành `accuracy_macro_f1`, vẫn chỉ trả `accuracy` và `macro_f1` để cột `history.csv` không đổi; xoá `utils.py`. Thêm test so với công thức sklearn cũ. | Chạy lại (ii) và (iii): giống hệt. |
| 3 | (không sửa) | Chỉ rà soát. Việc dùng `ABODataset`/`image_transform`, batch dạng dict, ghép dự đoán theo `item_id` đã xong từ đợt 1 (`ed4aa98`). Không còn chỗ nào thật sự cần sửa. | — |
| 4 | `0cc9154` | Thêm `configs/a3_image_only.yaml` (giá trị y như dataclass `Config` cũ), `src/a3/image_engine.py` (`read_image_config`, `settings`, `load_splits`, `make_loader`, `run_epoch` dời từ `src/a3_image_only/`, chỉ đổi `cfg.x` thành `cfg[...]`), `scripts/a3_train_image.py`, `scripts/a3_evaluate_image.py`. Thêm `read_config` chung vào `engine.py` (`read_config` của fusion có kiểm tra riêng cho fusion nên không dùng được). `settings(cfg)` dựng lại config dạng phẳng với đúng khoá và thứ tự cũ để `run_config.json` và checkpoint giữ định dạng, `best.pt` cũ vẫn qua được kiểm tra của evaluate. File cũ trong `src/a3_image_only/` để nguyên tới bước 6. | Code `a3-draft` so với script mới, ResNet-50, cùng seed, 96/48/64 ảnh, 2 epoch, **trên CPU và trên GPU có AMP**: history, trọng số, trạng thái RNG, metric, 4 file CSV giống hệt. `best.pt` của code cũ evaluate bằng script mới: giống hệt. `run_config.json`: cùng khoá, cùng thứ tự. |
| 5 | `931ab5d` | Dời 3 notebook sang `notebooks/a3_image_only_01_data_verification.ipynb`, `…_02_training.ipynb`, `…_03_evaluation.ipynb` (`git mv`). Chỉ sửa source các cell import hoặc dùng `cfg` (nhóm đồng ý sửa thêm các dòng `cfg`, vì bỏ `Config` thì không thể chỉ sửa import). | **Không chạy lại notebook.** So từng cell với commit trước: output (02: 37, 03: 6), `execution_count`, id, metadata giống hệt; các tên được import đều tồn tại. |
| 6 | `7d2bcb3` | Sau khi nhóm đồng ý: xoá 6 file `.py` cũ trong `src/a3_image_only/`; **giữ `README.md`** (đoạn ghi nguồn dữ liệu ABO và đoạn "AI disclosure" để nguyên cho tới khi nhóm tổng hợp phần sử dụng AI), thêm ghi chú code đã chuyển đi đâu. | Train + evaluate ResNet-50 cũ và mới vẫn giống hệt; các kiểm tra chung đều đạt. |

### 8.2. Cần biết

- **Chưa kiểm tra được với checkpoint image-only thật**: `best.pt` không có trên máy này (bị `.gitignore`, nằm ở máy người train). Các kiểm tra ở bảng trên dùng checkpoint do code `a3-draft` train ra. Khi có `best.pt` (hoặc danh sách key), chạy `python -m scripts.a3_evaluate_image configs/a3_image_only.yaml --output-dir <thư mục riêng chứa best.pt>` rồi so với `results/a3_image_only/resnet50/test_metrics.json` (acc 0.8936970837253058, macro-F1 0.9061128227301559). ResNet-50 của `build_image_model` có 320 tensor trọng số.
- `run_config.json` và checkpoint image-only mới ghi `split_dir` là đường dẫn cụ thể; bản cũ ghi `None` (tự dò thư mục). `evaluate` chỉ so `backbone`, `dropout`, `image_size` nên vẫn đọc được checkpoint cũ.
- `docs/assignments/assignment-3.html:64` có link "code" trỏ vào `tree/main/src/a3_image_only`; sau khi merge thư mục này chỉ còn README. Chưa sửa vì không đụng `docs/` trong đợt này.

## 9. Việc còn lại

- Vòng train vẫn mỗi model một bản (`src/a3/image_engine.run_epoch`, `src/a3/fusion_engine.run_epoch`, vòng lặp trong `scripts/a3_train_text.py`), do cố ý giữ cách train riêng (mục 7.1).
- So sánh image-only với fusion hiện chưa phải so sánh có kiểm soát (cách train khác nhau, bảng ở mục 7.1).
- Đánh giá `best.pt` image-only thật khi nhận được (mục 8.2).
- Dời kết quả về `results/a3/runs/<model>_seed<N>/` sau khi chạy xong thí nghiệm Final; khi đó sửa link trên `docs/assignments/assignment-3.html` (gồm cả link "code" của image-only) và lệnh trong `README.md`.
- Tổng hợp phần sử dụng AI (`AI_USAGE.md`, đoạn "AI disclosure" trong `src/a3_image_only/README.md`); sau đó quyết định có xoá hẳn `src/a3_image_only/` không.
- Kết quả fusion cũ lưu `source_sha256` của các file trước refactor; báo cáo nên dẫn tag `a3-draft` khi nói về code đã tạo ra kết quả đó.

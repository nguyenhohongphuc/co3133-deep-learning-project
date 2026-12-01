"""Tổng hợp kết quả cuối của A3 thành results/a3/FINAL_SUMMARY.md.

Chỉ đọc file kết quả đã lưu (không chạy model): test/val của mọi lần chạy, bảng 3 seed (mean ± độ lệch chuẩn mẫu),
bảng tham khảo, bảng so sánh cách train, và phân tích modality. Thiếu file nào thì ô đó để "—".
    python -m scripts.a3_final_summary
"""
from __future__ import annotations

import csv
import json
import statistics
from datetime import datetime
from pathlib import Path

from src.a3.data import repo_path

OUT = repo_path("results/a3/FINAL_SUMMARY.md")
SEEDS = (42, 43, 44)
FUSION = "outputs/a3_fusion"


def read_json(path):
    path = repo_path(path)
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else None


def read_rows(path):
    path = repo_path(path)
    if not path.is_file():
        return []
    with path.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def image_run(d):
    """Image-only (cũ hoặc matched): test_metrics.json + history.csv."""
    test, hist = read_json(f"{d}/test_metrics.json"), read_rows(f"{d}/history.csv")
    rc = read_json(f"{d}/run_config.json") or {}
    val = max((float(r["val_macro_f1"]) for r in hist), default=None)
    return {"acc": test and test["accuracy"], "f1": test and test["macro_f1"], "val_f1": val,
            "epochs": len(hist) or None, "best_epoch": test and test.get("checkpoint_epoch"),
            "device": rc.get("gpu") or rc.get("device"), "src": d}


def text_run(seed):
    if seed == 42:   # lần chạy gốc, đã commit
        r = read_json("results/a3/text_only_seed42/result.json")
        log = read_rows("results/a3/text_only_seed42/log.csv")
        return {"acc": r and r["test_acc"], "f1": r and r["test_f1"], "val_f1": r and r["best_val_f1"],
                "epochs": len(log) or None, "best_epoch": r and r["best_epoch"],
                "device": "suy ra CUDA RTX 4060 (train lại cho kết quả trùng từng bit)",
                "src": "results/a3/text_only_seed42"}
    d = f"outputs/a3_text_only_seed{seed}"
    test, summ = read_json(f"{d}/evaluation_best_test/metrics.json"), read_json(f"{d}/training_summary.json")
    return {"acc": test and test["accuracy"], "f1": test and test["macro_f1"], "val_f1": summ and summ["best_val_f1"],
            "epochs": summ and summ["epochs_completed"], "best_epoch": summ and summ["best_epoch"],
            "device": "CUDA RTX 4060 (hàng chờ scripts/a3_final_queue.sh)" if summ else None, "src": d}


def fusion_run(name):
    d = f"{FUSION}/{name}"
    test, summ, rc = (read_json(f"{d}/evaluation_best_test/metrics.json"), read_json(f"{d}/training_summary.json"),
                      read_json(f"{d}/run_config.json") or {})
    return {"acc": test and test["accuracy"], "f1": test and test["macro_f1"],
            "val_f1": summ and summ["best_val_macro_f1"], "epochs": summ and summ["epochs_completed"],
            "best_epoch": test and test.get("checkpoint_epoch"), "device": rc.get("device"), "src": d}


MAIN = [
    ("Image-only matched", lambda s: image_run(f"outputs/a3_image_matched_seed{s}")),
    ("Text-only", text_run),
    ("Simple fusion (CUDA)", lambda s: fusion_run(f"concat_seed{s}_cuda")),
    ("Fixed gate (g = 0.5, λ = 0.3)", lambda s: fusion_run(f"gated_fixed_lam0.3_seed{s}")),
    ("Gated (vector, λ = 0.3)", lambda s: fusion_run(f"gated_vector_lam0.3_seed{s}")),
]


def mean_std(values):
    values = [v for v in values if v is not None]
    if not values:
        return "—"
    if len(values) == 1:
        return f"{values[0]:.4f} (n=1)"
    return f"{statistics.mean(values):.4f} ± {statistics.stdev(values):.4f} (n={len(values)})"


def fmt(x):
    return "—" if x is None else f"{x:.4f}"


TRAINING_TABLE = """| | Image-only cũ (tham khảo) | **Image-only matched** | Text-only | Simple fusion (CUDA) |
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

**Khác biệt còn lại giữa image-only matched và nhánh ảnh của fusion:** head (Dropout → Linear so với head chung 2816→256→12 của fusion), và LR head 1e-3 chỉ áp cho `fc`."""


def analysis_line(label, path):
    s = read_json(f"{path}/summary.json")
    if not s:
        return f"| {label} | `{path}` | chưa có | | | | | |"
    c, mc = s["conflict"], s["metrics_check"]
    e = next((g for g in s["fusion_error_groups"] if g["code"] == "E"), None)
    return (f"| {label} | `{path}` | {mc['image']['accuracy']:.4f} / {mc['text']['accuracy']:.4f} / "
            f"{mc['fusion']['accuracy']:.4f} | {c['n_conflict']} ({c['percent_conflict']}%) | "
            f"{c['fusion_accuracy_on_conflict']}% | {c['fusion_picks_the_right_one']}/{c['n_exactly_one_right']} "
            f"({c['fusion_picks_the_right_one_percent']}%) | {c['fusion_follows']['image']} / {c['fusion_follows']['text']} | "
            f"{e['items'] if e else '—'} |")


PAIRS = [  # (A, B): Δ = A − B
    ("Simple fusion (CUDA)", "Text-only"),
    ("Simple fusion (CUDA)", "Image-only matched"),
    ("Gated (vector, λ = 0.3)", "Simple fusion (CUDA)"),
    ("Fixed gate (g = 0.5, λ = 0.3)", "Simple fusion (CUDA)"),
    ("Gated (vector, λ = 0.3)", "Fixed gate (g = 0.5, λ = 0.3)"),
]


def paired_table(runs):
    lines = ["## So sánh theo cặp cùng seed (test macro-F1)", "",
             "Δ = model A − model B trên cùng seed, tính bằng điểm phần trăm macro-F1. Tiêu chí kết luận \"A hơn B\": Δ dương ở "
             "**cả 3 seed**; nếu dấu không nhất quán thì không kết luận được (chênh lệch nằm trong dao động giữa các seed).", "",
             "| A − B | Seed 42 | Seed 43 | Seed 44 | Mean ± std | A hơn ở cả 3 seed? |", "|---|---|---|---|---|---|"]
    for a, b in PAIRS:
        d = [None if runs[a][s]["f1"] is None or runs[b][s]["f1"] is None else 100 * (runs[a][s]["f1"] - runs[b][s]["f1"])
             for s in SEEDS]
        ok = [x for x in d if x is not None]
        verdict = "—" if len(ok) < 3 else ("**có**" if all(x > 0 for x in ok) else
                                           ("không (B hơn ở cả 3 seed)" if all(x < 0 for x in ok) else "không (dấu đổi giữa các seed)"))
        ms = "—" if len(ok) < 2 else f"{statistics.mean(ok):+.2f} ± {statistics.stdev(ok):.2f}"
        lines.append(f"| {a} − {b} | " + " | ".join("—" if x is None else f"{x:+.2f}" for x in d) + f" | {ms} | {verdict} |")
    return lines


def ablation_table():
    rows = {}
    for s in SEEDS:
        for r in read_rows(f"results/a3/ablation_cuda/seed{s}/ablation_table.csv"):
            rows[(s, r["config"], r["split"])] = r
    check = {s: (read_json(f"results/a3/ablation_cuda/seed{s}/ablation_results.json") or {}).get("check_full_vs_stored", {})
             for s in SEEDS}
    lines = ["## Ablation che modality trên simple fusion CUDA (3 seed)", "",
             "Tạo bởi `scripts/a3_ablation_mask.py` cho từng checkpoint `outputs/a3_fusion/concat_seed{42,43,44}_cuda/best.pt`, "
             "kết quả ở `results/a3/ablation_cuda/seed{42,43,44}/`. Che ở mức embedding (vector của modality bị che thay bằng 0), "
             "không train lại. Bản cũ trên checkpoint MPS giữ nguyên ở `results/a3/ablation/`.", "",
             "Cấu hình (a) đầy đủ so với số đã lưu: " + ", ".join(
                 f"seed {s} {'khớp' if c and all(v['matches'] for v in c.values()) else 'CHƯA KIỂM TRA / LỆCH'}"
                 for s, c in check.items()) + ".", "",
             "| Split | Δ macro-F1 khi che ảnh | Δ macro-F1 khi che title | Δ accuracy khi che ảnh | Δ accuracy khi che title | "
             "Che modality nào giảm nhiều hơn (số seed) |", "|---|---|---|---|---|---|"]
    for split in ("validation", "test"):
        if not all((s, "mask_image", split) in rows for s in SEEDS):
            lines.append(f"| {split} | — | — | — | — | — |")
            continue
        g = lambda c, k: [100 * float(rows[(s, c, split)][k]) for s in SEEDS]
        img, txt = g("mask_image", "delta_macro_f1"), g("mask_title", "delta_macro_f1")
        more_img = sum(i < t for i, t in zip(img, txt))
        ms = lambda v: f"{statistics.mean(v):+.2f} ± {statistics.stdev(v):.2f}"
        lines.append(f"| {split} | {ms(img)} | {ms(txt)} | {ms(g('mask_image', 'delta_accuracy'))} | "
                     f"{ms(g('mask_title', 'delta_accuracy'))} | che ảnh: {more_img}/3, che title: {3 - more_img}/3 |")
    lines += ["", "Δ tính bằng điểm phần trăm so với cấu hình (a) của cùng checkpoint, mean ± std qua 3 seed. Từng seed:", "",
              "| Seed | Split | Δ macro-F1 che ảnh | Δ macro-F1 che title |", "|---|---|---|---|"]
    for s in SEEDS:
        for split in ("validation", "test"):
            if (s, "mask_image", split) in rows:
                lines.append(f"| {s} | {split} | {100 * float(rows[(s, 'mask_image', split)]['delta_macro_f1']):+.2f} | "
                             f"{100 * float(rows[(s, 'mask_title', split)]['delta_macro_f1']):+.2f} |")
    return lines


def environment_table():
    def fusion_env(name):
        rc = read_json(f"{FUSION}/{name}/run_config.json") or {}
        v = rc.get("versions", {})
        return rc.get("device"), v.get("torch"), v.get("torchvision"), v.get("transformers")
    im = read_json("outputs/a3_image_matched_seed42/run_config.json") or {}
    old = read_json("results/a3_image_only/resnet50/run_config.json") or {}
    _, t_cuda, tv_cuda, tr_cuda = fusion_env("concat_seed42_cuda")
    rows = [
        ("Image-only matched (seed 42–44)", f"CUDA, {im.get('gpu', '—')}", im.get("torch"), im.get("torchvision"),
         "— (không dùng)", "fp16 (AMP)", "`run_config.json` của từng lần chạy"),
        ("Image-only cũ (tham khảo)", f"CUDA, {old.get('gpu', '—')}", old.get("torch"), old.get("torchvision"),
         "— (không dùng)", "fp16 (AMP)", "`results/a3_image_only/resnet50/run_config.json` (env cũ của thành viên train)"),
        ("Text-only seed 42", "suy ra CUDA RTX 4060 (train lại cho kết quả trùng từng bit)", "không ghi lại", "—",
         "không ghi lại", "fp32 (code không có AMP)", "lần chạy gốc không lưu môi trường"),
        ("Text-only seed 43, 44", "CUDA, NVIDIA GeForce RTX 4060 Laptop GPU", t_cuda, "—", tr_cuda,
         "fp32 (code không có AMP)", "cùng env `co3133` với hàng chờ (`results/a3/final/queue.log`)"),
    ]
    for label, name in (("Simple fusion CUDA (seed 42–44)", "concat_seed42_cuda"),
                        ("Fixed gate (seed 42–44)", "gated_fixed_lam0.3_seed42"),
                        ("Gated vector (seed 42–44)", "gated_vector_lam0.3_seed42")):
        dev, t, tv, tr = fusion_env(name)
        rows.append((label, "CUDA, NVIDIA GeForce RTX 4060 Laptop GPU" if dev == "cuda" else dev, t, tv, tr, "fp16 (AMP)",
                     f"`{FUSION}/<run>/run_config.json`"))
    dev, t, tv, tr = fusion_env("concat_seed42")
    rows.append(("Simple fusion MPS (tham khảo)", f"Apple {dev}", t, tv, tr, "fp32 (AMP chỉ bật trên CUDA)",
                 f"`{FUSION}/concat_seed42/run_config.json`"))
    return ["## Môi trường", "",
            "Các lần chạy CUDA dùng torch build cu126 (CUDA 12.6), Python 3.10.21, conda env `co3133`; phiên bản ghim trong "
            "`a3_requirements.txt`. GPU: NVIDIA GeForce RTX 4060 Laptop GPU (8 GB).", "",
            "| Model | Máy | torch | torchvision | transformers | Độ chính xác số khi train | Nguồn |", "|---|---|---|---|---|---|---|",
            *[f"| {r[0]} | {r[1]} | {r[2] or '—'} | {r[3] or '—'} | {r[4] or '—'} | {r[5]} | {r[6]} |" for r in rows]]


EXPERIMENTS = """## Thiết kế thí nghiệm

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
- Tiêu chí: kết luận giữ nguyên nếu thứ tự các model và kết quả "hơn ở cả 3 seed" không đổi."""


def include(path, fallback):
    p = repo_path(path)
    return p.read_text(encoding="utf-8").rstrip().split("\n") if p.is_file() else [fallback]


def main():
    runs = {label: {s: get(s) for s in SEEDS} for label, get in MAIN}
    lines = [
        "# A3: tổng kết kết quả", "",
        f"Cập nhật: {datetime.now():%Y-%m-%d %H:%M:%S}. Tạo bởi `scripts/a3_final_summary.py` (chỉ đọc file kết quả đã lưu). "
        "Các lần chạy bổ sung do `scripts/a3_final_queue.sh` chạy, nhật ký ở `results/a3/final/runs.tsv` và `results/a3/final/logs/`.", "",
        "Mọi số là trên tập test (1063 item), checkpoint chọn theo val macro-F1. Mean ± độ lệch chuẩn mẫu qua seed 42, 43, 44. "
        "Cấu hình gated (vector, λ = 0.3) được chọn chỉ theo validation (`results/a3/gated/selection.json`); "
        "fixed gate dùng cùng λ.", "",
        "## Bảng chính (cùng máy CUDA, 3 seed)", "",
        "| Model | Test accuracy | Test macro-F1 | Val macro-F1 |", "|---|---|---|---|",
    ]
    for label, by_seed in runs.items():
        r = by_seed.values()
        lines.append(f"| {label} | {mean_std([x['acc'] for x in r])} | {mean_std([x['f1'] for x in r])} | "
                     f"{mean_std([x['val_f1'] for x in r])} |")
    lines += [""] + paired_table(runs)
    lines += ["", "### Từng seed", "",
              "| Model | Seed | Test accuracy | Test macro-F1 | Val macro-F1 | Epoch tốt nhất / đã chạy | Máy | Thư mục |",
              "|---|---|---|---|---|---|---|---|"]
    for label, by_seed in runs.items():
        for s, x in by_seed.items():
            lines.append(f"| {label} | {s} | {fmt(x['acc'])} | {fmt(x['f1'])} | {fmt(x['val_f1'])} | "
                         f"{x['best_epoch'] or '—'} / {x['epochs'] or '—'} | {x['device'] or '—'} | `{x['src']}` |")

    lines += [""] + ablation_table()
    old_img, mps = image_run("results/a3_image_only/resnet50"), fusion_run("concat_seed42")
    mps_rc = read_json(f"{FUSION}/concat_seed42/run_config.json") or {}
    lines += ["", "## Bảng tham khảo (không dùng để so sánh chính)", "",
              "| Model | Seed | Test accuracy | Test macro-F1 | Val macro-F1 | Máy | Ghi chú |", "|---|---|---|---|---|---|---|",
              f"| Image-only full fine-tune (cũ) | 42 | {fmt(old_img['acc'])} | {fmt(old_img['f1'])} | {fmt(old_img['val_f1'])} | "
              f"{old_img['device'] or '—'} | công thức train khác fusion (bảng dưới); `results/a3_image_only/resnet50` |",
              f"| Simple fusion MPS | 42 | {fmt(mps['acc'])} | {fmt(mps['f1'])} | {fmt(mps['val_f1'])} | "
              f"{mps_rc.get('device', '—')} (AMP tắt) | checkpoint dùng cho `results/a3/analysis/` và `results/a3/ablation/`; "
              f"`{FUSION}/concat_seed42` |", "",
              EXPERIMENTS, "",
              "## So sánh cách train", "", TRAINING_TABLE, "", *environment_table(), "",
              *include("results/a3/leakage/leakage.md", "## Kiểm tra leakage — chưa chạy `scripts/a3_data_checks.py`."), "",
              *include("results/a3/data_checks/missing_modality.md", "## Thiếu modality — chưa chạy `scripts/a3_data_checks.py`."), "",
              *include("results/a3/inference_time/inference_time.md", "## Thời gian suy luận — chưa chạy `scripts/a3_inference_time.py`."), "",
              *include("results/a3/curves/curves.md", "## Đường cong train — chưa chạy `scripts/a3_plot_curves.py`."), "",
              "## Phân tích modality (test, seed 42)", "",
              "Bản mới dùng image-only matched + text-only + simple fusion CUDA. Bản cũ giữ nguyên để đối chiếu.", "",
              "| Bộ model | Thư mục | Accuracy ảnh / title / fusion | Item ảnh và title mâu thuẫn | Fusion đúng trên item mâu thuẫn | "
              "Fusion chọn đúng khi chỉ một modality đúng | Fusion theo ảnh / theo title | Nhóm lỗi E |",
              "|---|---|---|---|---|---|---|---|",
              analysis_line("Mới: image matched + text + fusion CUDA", "results/a3/analysis_matched_seed42"),
              analysis_line("Cũ: image full fine-tune + text + fusion MPS", "results/a3/analysis"),
              analysis_line("Image cũ + text + fusion CUDA", "results/a3/gated/analysis_simple_seed42_cuda"),
              "", "Nhóm lỗi E: ảnh và title đều đúng nhưng fusion sai. Số item trong nhóm phụ thuộc model ảnh dùng để phân tích "
              "(image-only matched đúng nhiều item hơn bản cũ, nên nhiều item rơi vào nhóm \"cả hai đúng\" hơn). "
              "Chi tiết từng bộ trong `summary.md` của thư mục tương ứng.", "",
              "## Hạn chế", "",
              "- **Vùng xám pHash:** khoảng 11% item test có ảnh train cách ≤ 6 bit pHash (ngoài ngưỡng gộp nhóm 4 bit); phần lớn là "
              "sản phẩm khác nhau chụp cùng kiểu, một số là biến thể cùng mẫu. Bỏ các item này không đổi kết luận (mục Kiểm tra leakage).",
              "- **3 seed:** đủ để xem dấu của Δ có nhất quán không, chưa đủ cho kiểm định thống kê; chênh lệch dưới khoảng 0,5 điểm "
              "macro-F1 nằm trong dao động giữa các seed.",
              "- **Khác biệt cách train còn lại** giữa text-only và fusion (AMP, dropout của block đóng băng, head): mục So sánh cách train.",
              "- **Không có item thiếu modality** trong split; ablation che modality là ước lượng gần nhất, và head chưa từng thấy "
              "vector 0 khi train.",
              "- **Phân tích modality và ablation cũ** (`results/a3/analysis/`, `results/a3/ablation/`) dùng checkpoint MPS; bản mới "
              "trên CUDA ở `results/a3/analysis_matched_seed42/` và `results/a3/ablation_cuda/`.",
              "- **Text-only seed 42** không lưu môi trường lúc train; máy train được suy ra từ việc train lại cho kết quả trùng từng bit."]
    OUT.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(OUT.read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()

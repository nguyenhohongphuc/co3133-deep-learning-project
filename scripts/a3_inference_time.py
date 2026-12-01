"""Đo thời gian suy luận trên tập test của image-only matched, text-only, simple fusion và gated, CÙNG một cách đo.

Cách đo giống thời gian lưu trong evaluation_best_test/metrics.json của fusion (scripts/a3_evaluate_fusion.py):
đi hết DataLoader của tập test, batch 32, workers 0, gồm cả đọc ảnh, tiền xử lý ảnh, tokenize title và forward;
chỉ khác là có 1 batch làm nóng GPU trước khi bấm giờ và lặp REPEATS lần lấy trung vị (để tránh trường hợp máy bận như
concat_seed43_cuda). Mỗi model dùng độ chính xác số như lúc evaluate của chính nó: image-only và fusion bật AMP fp16
trên CUDA (theo config), text-only chạy fp32 (code text-only không có AMP). Đo thêm forward thuần trên một batch cố định
(5 lần làm nóng, 20 lần đo), không tính đọc dữ liệu.
    python -m scripts.a3_inference_time
Ghi results/a3/inference_time/inference_time.{csv,json,md}.
"""
from __future__ import annotations

import argparse
import statistics
import time

import torch
from transformers import AutoTokenizer

from src.a3.data import TextCollator, load_split, repo_path
from src.a3.engine import choose_device, seed_all, to_device, write_csv, write_json

REPEATS = 3
BATCH = 32


def sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize()


def image_model(run):
    from src.a3.image_engine import load_splits, make_loader, read_image_config
    from src.a3.models.image_only import build_image_model
    cfg = read_image_config("configs/a3_image_only_matched.yaml", output_dir=run, workers=0)
    ck = torch.load(repo_path(run) / "best.pt", map_location="cpu", weights_only=False)
    frames, labels = load_splits(cfg)
    model = build_image_model(cfg["model"]["backbone"], len(labels), cfg["model"]["dropout"], pretrained=False)
    model.load_state_dict(ck["model"], strict=True)
    loader = lambda device: make_loader(cfg, frames["test"], False, device)
    return model, loader, (lambda m, b: m(b["images"])), cfg["train"]["amp"], len(frames["test"])


def text_model(run):
    from scripts.a3_evaluate_text import load_text_checkpoint
    from scripts.a3_train_text import make_loader
    from src.a3.models.text_only import TextClassifier
    state, cfg, _ = load_text_checkpoint(repo_path(run) / "best.pt")
    rows = load_split(cfg["data"]["dir"])["test"]
    tok = AutoTokenizer.from_pretrained(cfg["model"]["name"], revision=cfg["model"]["revision"])
    model = TextClassifier(cfg["model"]["name"], num_classes=12, dropout=cfg["model"]["dropout"], revision=cfg["model"]["revision"])
    model.load_state_dict(state, strict=True)
    loader = lambda device: make_loader(rows, TextCollator(tok, max_length=cfg["data"]["max_length"]), batch_size=BATCH)
    return model, loader, (lambda m, b: m(b)), False, len(rows)


def fusion_model(run):
    from src.a3.fusion_engine import load_checkpoint, load_fusion_splits, make_loader
    path = repo_path(run) / "best.pt"
    model, ck = load_checkpoint(path)
    cfg = ck["config"]
    splits, _ = load_fusion_splits(cfg)
    tok = AutoTokenizer.from_pretrained(path.parent / "tokenizer", local_files_only=True)
    loader = lambda device: make_loader(cfg, splits["test"], tok, device)
    return model, loader, (lambda m, b: m(b)), cfg["train"]["amp"], len(splits["test"])


MODELS = [
    ("Image-only matched", "outputs/a3_image_matched_seed42", image_model),
    ("Text-only", "results/a3/text_only_seed42", text_model),
    ("Simple fusion (CUDA)", "outputs/a3_fusion/concat_seed42_cuda", fusion_model),
    ("Gated (vector, λ = 0.3)", "outputs/a3_fusion/gated_vector_lam0.3_seed42", fusion_model),
]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--device", default="auto")
    args = ap.parse_args()
    device = choose_device(args.device)
    out = repo_path("results/a3/inference_time")
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for label, run, build in MODELS:
        seed_all(42)
        model, make, forward, amp, n = build(run)
        model.to(device).eval()
        enabled = amp and device.type == "cuda"
        ctx = lambda: torch.autocast(device_type=device.type, dtype=torch.float16, enabled=enabled)
        loader = make(device)
        first = to_device(next(iter(loader)), device)
        with torch.inference_mode(), ctx():
            forward(model, first)                       # làm nóng
        totals = []
        for _ in range(REPEATS):
            sync(device); t = time.perf_counter(); count = 0
            with torch.inference_mode(), ctx():
                for batch in loader:
                    batch = to_device(batch, device)
                    forward(model, batch)
                    count += len(batch["labels"])
            sync(device); totals.append(time.perf_counter() - t)
            assert count == n
        with torch.inference_mode(), ctx():
            for _ in range(5):
                forward(model, first)
            sync(device); t = time.perf_counter()
            for _ in range(20):
                forward(model, first)
            sync(device); fwd = (time.perf_counter() - t) / (20 * len(first["labels"]))
        sec = statistics.median(totals)
        rows.append({"model": label, "checkpoint": f"{run}/best.pt", "samples": n, "batch_size": BATCH, "amp_fp16": enabled,
                     "end_to_end_seconds_median": sec, "end_to_end_seconds_all": totals,
                     "end_to_end_ms_per_sample": 1000 * sec / n, "forward_ms_per_sample": 1000 * fwd,
                     "parameters": sum(p.numel() for p in model.parameters())})
        print(rows[-1], flush=True)
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()
    env = {"device": str(device), "gpu": torch.cuda.get_device_name(0) if device.type == "cuda" else None,
           "torch": torch.__version__, "repeats": REPEATS, "workers": 0}
    write_csv(out / "inference_time.csv", [{k: v for k, v in r.items() if k != "end_to_end_seconds_all"} for r in rows])
    write_json(out / "inference_time.json", {"environment": env, "rows": rows})
    md = ["## Thời gian suy luận (test, seed 42)", "",
          f"Tạo bởi `scripts/a3_inference_time.py` trên {env['gpu'] or env['device']}, torch {env['torch']}. "
          f"Đầu-cuối: đi hết {rows[0]['samples']} item test, batch {BATCH}, workers 0, gồm đọc ảnh, tiền xử lý, tokenize "
          f"và forward; 1 batch làm nóng, trung vị của {REPEATS} lần. Forward thuần: một batch {BATCH} cố định, không tính đọc dữ liệu.", "",
          "| Model | AMP fp16 | Tham số | Đầu-cuối (s) | Đầu-cuối (ms/mẫu) | Forward thuần (ms/mẫu) |", "|---|---|---|---|---|---|",
          *[f"| {r['model']} | {'có' if r['amp_fp16'] else 'không (fp32)'} | {r['parameters']:,} | {r['end_to_end_seconds_median']:.2f} | "
            f"{r['end_to_end_ms_per_sample']:.2f} | {r['forward_ms_per_sample']:.3f} |" for r in rows],
          "", "Text-only không mở file ảnh nên thời gian đầu-cuối nhỏ hơn hẳn; phần lớn thời gian của image-only và fusion là "
          "đọc và tiền xử lý ảnh trên CPU (workers 0)."]
    (out / "inference_time.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md))


if __name__ == "__main__":
    main()
